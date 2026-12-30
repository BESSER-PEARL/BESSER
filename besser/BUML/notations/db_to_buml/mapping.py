"""Map a :class:`SchemaSnapshot` to a B-UML :class:`DomainModel`, deterministically.

The rules (ported from the editor's first database import):

* A table becomes a class, a column an attribute typed by the matching primitive type, and
  the column of a single-column primary key its ``is_id`` attribute.
* A column of an enumerated type is typed by an :class:`Enumeration` (one per named database
  type, else one per column), and a server default naming one of its values becomes the
  attribute's default literal.
* A foreign key becomes a binary association. Its columns are not attributes (unless they are
  part of the primary key). The end on the referencing class is ``0..1`` when every key column
  is nullable, else ``1..1``; the end on the referenced class is ``0..1`` when the key columns
  are unique (one-to-one), else ``0..*``.
* A link table (exactly two foreign keys and no other column) becomes a many-to-many
  association instead of a class.

Every element gets an id derived from its source (``db:table:orders``,
``db:column:orders:customer_id``, ``db:fk:orders:customer_id``), so a later read of the same
schema gives the same ids and a re-sync matches elements by id. The ids use only the
characters the editor keeps (``[A-Za-z0-9_:-]``, at most 128).

What the model cannot hold (a fixed column length, a composite primary key, an index, an ON DELETE
action, a view, a renamed identifier) is not dropped silently: each is a :class:`Deviation` of the
result, naming the element it concerns and where it was read.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from besser.BUML.metamodel.structural import (
    UNLIMITED_MAX_MULTIPLICITY, BinaryAssociation, BooleanType, Class, Constraint, DataType, DateTimeType, DateType,
    DomainModel, Element, Enumeration, EnumerationLiteral, FloatType, IntegerType, Metadata, Multiplicity,
    Property, StringType, TimeDeltaType, TimeType,
)
from besser.BUML.notations.db_to_buml.snapshot import (
    CheckInfo, ColumnInfo, ForeignKeyInfo, SchemaSnapshot, SourceRef, TableInfo,
)
from besser.BUML.notations.db_to_buml.check_ocl import check_to_ocl
from besser.utilities.identifiers import sanitize_identifier

__all__ = ["Deviation", "DeviationKind", "Provenance", "Recovery", "Rule", "snapshot_to_buml", "map_column_type",
           "element_id"]

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "db_model"
# The editor drops a longer element id; see converters/element_ids.py.
MAX_ELEMENT_ID_LENGTH = 128
# Hex digits of the hash that keeps an id unique when characters are replaced or it is cut.
_ID_HASH_LENGTH = 8
_ID_SAFE = re.compile(r"[A-Za-z0-9_-]+")
_ID_UNSAFE_CHAR = re.compile(r"[^A-Za-z0-9_-]")


# The SQL dialects whose generator writes an enumeration column as a plain string column: the others declare the
# enumeration in the database (MySQL's inline ENUM, PostgreSQL's CREATE TYPE ... AS ENUM).
_ENUM_AS_STRING_DIALECTS = frozenset({"sqlite"})

COMMENT_NOT_WRITTEN = "The comment is held by the model as a description, but the SQL generator does not write it."


class DeviationKind:
    """What a :class:`Deviation` is about."""
    TYPE_DETAIL = "type_detail"          # length, precision, UNSIGNED, collation
    TYPE_FALLBACK = "type_fallback"      # an unknown or binary/JSON type typed as a string
    DEFAULT = "default"                  # a server default that is not a value (an expression, a foreign key's)
    COMPOSITE_KEY = "composite_key"      # a primary key of several columns: no is_id attribute
    NO_PRIMARY_KEY = "no_primary_key"
    UNIQUE = "unique"                    # a unique constraint not read as a one-to-one key
    INDEX = "index"
    CHECK = "check"
    FK_ACTION = "fk_action"              # ON DELETE / ON UPDATE
    FK_SKIPPED = "fk_skipped"            # a foreign key to a table that is not a class
    VIEW = "view"
    RENAMED = "renamed"                  # an identifier B-UML does not accept, renamed
    GENERATED_NAME = "generated_name"    # a table or column the generators would name differently
    COMMENT = "comment"                  # a comment the model holds as a description and the generators do not write
    NOT_READ = "not_read"                # a statement of the dump the reader does not understand (a trigger, a procedure)
    FK_TARGET = "fk_target"              # a foreign key to a column that is not the referenced table's key
    NULLABLE_LOST = "nullable_lost"      # a nullable column the model can only hold as mandatory (a unique attribute)


class DeviationLimit:
    """Which part of BESSER lacks what a :class:`Deviation` is about."""
    MODEL = "model"          # B-UML cannot hold it
    GENERATOR = "generator"  # the model can hold it (or could), the generators do not write it


# The usual limit of each kind. A kind missing here is undecided (for example a unique constraint, which
# ``Property.is_external_id`` might hold): its deviations say nothing rather than guess.
_LIMIT_BY_KIND = {
    DeviationKind.TYPE_DETAIL: DeviationLimit.MODEL, DeviationKind.TYPE_FALLBACK: DeviationLimit.MODEL,
    DeviationKind.COMPOSITE_KEY: DeviationLimit.MODEL,
    DeviationKind.NO_PRIMARY_KEY: DeviationLimit.MODEL, DeviationKind.INDEX: DeviationLimit.MODEL,
    DeviationKind.FK_ACTION: DeviationLimit.MODEL, DeviationKind.FK_SKIPPED: DeviationLimit.MODEL,
    DeviationKind.FK_TARGET: DeviationLimit.MODEL, DeviationKind.VIEW: DeviationLimit.MODEL, DeviationKind.RENAMED: DeviationLimit.MODEL,
    DeviationKind.NULLABLE_LOST: DeviationLimit.MODEL,
    DeviationKind.DEFAULT: DeviationLimit.MODEL, DeviationKind.COMMENT: DeviationLimit.GENERATOR,
    DeviationKind.GENERATED_NAME: DeviationLimit.GENERATOR,
}


class Rule:
    """The mapping rules, the evidence of the trace links they make."""
    SCHEMA = "db_to_buml:schema->model"
    TABLE = "db_to_buml:table->class"
    COLUMN = "db_to_buml:column->attribute"
    ENUM = "db_to_buml:enum_column->enumeration"
    ENUM_VALUE = "db_to_buml:enum_value->literal"
    FK = "db_to_buml:fk->association"
    FK_END = "db_to_buml:fk->association_end"
    FK_COLUMN = "db_to_buml:fk_column->association_end"
    LINK_TABLE = "db_to_buml:link_table->association"
    LINK_COLUMN = "db_to_buml:link_column->association_end"
    CHECK = "db_to_buml:check->constraint"


@dataclass(frozen=True)
class Deviation:
    """Something of the source the model does not hold.

    Attributes:
        kind: A :class:`DeviationKind` value.
        source: Where it was read.
        detail: What deviates, for a person.
        element_id: The id of the recovered element it concerns (None when nothing was recovered).
        limit: A :class:`DeviationLimit` value: which part of BESSER lacks it (None when undecided).
    """
    kind: str
    source: SourceRef
    detail: str
    element_id: Optional[str] = None
    limit: Optional[str] = None


@dataclass(frozen=True, eq=False)
class Provenance:
    """``element`` was recovered from ``source`` by ``rule`` (a :class:`Rule` value)."""
    source: SourceRef
    element: Element
    rule: str


@dataclass(frozen=True)
class Recovery:
    """A mapped schema: the model, what it deviates in and where each element came from."""
    model: DomainModel
    deviations: Tuple[Deviation, ...]
    provenance: Tuple[Provenance, ...]


# ---------------------------------------------------------------------------------------------
# Ids, names, types
# ---------------------------------------------------------------------------------------------

def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:_ID_HASH_LENGTH]


def _id_part(text: str) -> str:
    if _ID_SAFE.fullmatch(text):
        return text
    return f"{_ID_UNSAFE_CHAR.sub('_', text)}-{_hash(text)}"


def element_id(kind: str, *parts: str) -> str:
    """The id of a recovered element: ``db:<kind>:<part>:...``, editor-safe and at most 128 characters.

    A part with other characters than ``[A-Za-z0-9_-]`` has them replaced and a hash of the
    original appended, so two different names never share an id.
    """
    value = ":".join(("db", kind, *(_id_part(part) for part in parts)))
    if len(value) > MAX_ELEMENT_ID_LENGTH:
        value = f"{value[:MAX_ELEMENT_ID_LENGTH - _ID_HASH_LENGTH - 1]}-{_hash(value)}"
    return value


_TYPE_MAPPING: Dict[str, DataType] = {
    "string": StringType, "varchar": StringType, "char": StringType, "text": StringType,
    "character varying": StringType, "character": StringType, "nvarchar": StringType, "nchar": StringType,
    "longtext": StringType, "mediumtext": StringType, "tinytext": StringType, "clob": StringType,
    "int": IntegerType, "integer": IntegerType, "smallint": IntegerType, "bigint": IntegerType,
    "tinyint": IntegerType, "mediumint": IntegerType, "serial": IntegerType, "bigserial": IntegerType,
    "year": IntegerType,
    "float": FloatType, "real": FloatType, "double": FloatType, "double precision": FloatType,
    "numeric": FloatType, "decimal": FloatType,
    "bool": BooleanType, "boolean": BooleanType,
    "date": DateType, "time": TimeType, "interval": TimeDeltaType, "timedelta": TimeDeltaType,
    "timestamp": DateTimeType, "timestamp without time zone": DateTimeType,
    "timestamp with time zone": DateTimeType, "datetime": DateTimeType,
}
# Typed as a string, which keeps the value but not what the database knows of it.
_STRING_STAND_INS = frozenset({
    "json", "jsonb", "uuid", "xml", "set", "blob", "tinyblob", "mediumblob", "longblob", "binary", "varbinary",
    "bytea",
})
_TYPE_MODIFIERS = frozenset({"unsigned", "signed", "zerofill"})
# Integers of another width than B-UML's one integer: the value is kept, the range is not.
_INTEGER_WIDTHS = frozenset({"tinyint", "smallint", "mediumint", "bigint"})
_TYPE_ARGUMENTS = re.compile(r"\([^)]*\)")
# The types written with a length: ``VARCHAR(50)``, ``CHAR(20)``. A fixed-length type is held as a string of at
# most that length, which is not what the database stores.
_VARIABLE_LENGTH_TYPES = frozenset({"varchar", "character varying", "nvarchar"})
_FIXED_LENGTH_TYPES = frozenset({"char", "character", "nchar"})
# A column's character set and collation, which MySQL's reader writes after the type: no model holds them.
_TEXT_OPTIONS = re.compile(r"\b(?:character set|charset|collate)\s+\w+")
_LENGTH_ARGUMENT = re.compile(r"\((\d+)\)")
# What the metamodel in use holds of a column type. It is read from ``Property``, so a metamodel that gains the
# field is picked up with no change here, and one without it keeps the length as a deviation.
_PROPERTY_FIELDS = inspect.signature(Property.__init__).parameters
MODEL_HOLDS_LENGTH = "max_length" in _PROPERTY_FIELDS
MODEL_HOLDS_DECIMAL = {"precision", "scale"} <= set(_PROPERTY_FIELDS)
_DECIMAL_TYPES = frozenset({"decimal", "numeric"})
_DECIMAL_ARGUMENTS = re.compile(r"\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\)")
# Arguments that say nothing a B-UML type would hold (an INT display width).
_ARGUMENT_FREE_TYPES = (IntegerType, BooleanType)


@dataclass(frozen=True)
class TypeMapping:
    """The B-UML type of a column type, and what of the column type it does not hold."""
    type: DataType
    deviation_kind: Optional[str] = None
    max_length: Optional[int] = None  # the length of a VARCHAR(n) or CHAR(n), when the model holds one
    precision: Optional[int] = None   # the digits of a DECIMAL(p, s), when the model holds them
    scale: Optional[int] = None


def _column_length(base: str, arguments: Sequence[str]) -> Optional[int]:
    """The length of a column type written with one (``VARCHAR(50)`` gives 50), None for any other."""
    if base not in _VARIABLE_LENGTH_TYPES | _FIXED_LENGTH_TYPES or len(arguments) != 1:
        return None
    found = _LENGTH_ARGUMENT.fullmatch(arguments[0])
    length = int(found.group(1)) if found else 0
    return length if length >= 1 else None


def _decimal_digits(base: str, arguments: Sequence[str]) -> Optional[Tuple[int, int]]:
    """The (precision, scale) of ``DECIMAL(10, 2)`` or ``NUMERIC(10)`` (scale 0), None for any other type text."""
    if base not in _DECIMAL_TYPES or len(arguments) != 1:
        return None
    found = _DECIMAL_ARGUMENTS.fullmatch(arguments[0])
    if found is None:
        return None
    precision, scale = int(found.group(1)), int(found.group(2) or 0)
    return (precision, scale) if 1 <= precision and scale <= precision else None


def map_column_type(type_text: str, holds_length: bool = MODEL_HOLDS_LENGTH,
                    holds_decimal: bool = MODEL_HOLDS_DECIMAL) -> TypeMapping:
    """The primitive type of the database column type ``type_text`` (``VARCHAR(50)``, ``INT UNSIGNED``).

    MySQL's ``TINYINT(1)``, which is what its ``BOOLEAN`` is, maps to a boolean. A type it
    does not know maps to a string. With ``holds_length`` (the metamodel has ``Property.max_length``) the length
    of a string type is returned and is no deviation, unless the type is a fixed-length one. With ``holds_decimal``
    (``Property.precision`` and ``scale``) the digits of a ``DECIMAL(p, s)`` are returned the same way.
    """
    text = type_text.strip().lower()
    text, text_options = _TEXT_OPTIONS.subn(" ", text)
    arguments = _TYPE_ARGUMENTS.findall(text)
    words = _TYPE_ARGUMENTS.sub(" ", text).split()
    base_words = [word for word in words if word not in _TYPE_MODIFIERS]
    base = " ".join(base_words)
    if base in ("tinyint", "bool", "boolean") and arguments in ([], ["(1)"]) and base_words == words:
        if base == "tinyint" and not arguments:
            return TypeMapping(IntegerType, DeviationKind.TYPE_DETAIL)  # the 8-bit range is not held
        return TypeMapping(BooleanType)
    first = base_words[0] if base_words else ""
    if base in _STRING_STAND_INS or first in _STRING_STAND_INS:
        return TypeMapping(StringType, DeviationKind.TYPE_FALLBACK)
    mapped = _TYPE_MAPPING.get(base) or _TYPE_MAPPING.get(first)
    if mapped is None:
        return TypeMapping(StringType, DeviationKind.TYPE_FALLBACK)
    exact = base in _TYPE_MAPPING and base_words == words and base not in _INTEGER_WIDTHS
    length = _column_length(base, arguments) if holds_length and exact else None
    if length is not None:
        detail_lost = base in _FIXED_LENGTH_TYPES or text_options
        return TypeMapping(mapped, DeviationKind.TYPE_DETAIL if detail_lost else None, length)
    digits = _decimal_digits(base, arguments) if holds_decimal else None
    if digits is not None:
        detail_lost = base_words != words or text_options  # UNSIGNED, a collation
        return TypeMapping(mapped, DeviationKind.TYPE_DETAIL if detail_lost else None, None, *digits)
    if not exact or text_options or (arguments and mapped not in _ARGUMENT_FREE_TYPES):
        return TypeMapping(mapped, DeviationKind.TYPE_DETAIL)
    return TypeMapping(mapped)


def _clean_default(raw: Optional[str]) -> Optional[str]:
    """A server default as a bare value: ``'active'::student_status`` and ``'active'`` give ``active``."""
    if raw is None:
        return None
    value = raw.strip().split("::", 1)[0].strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        value = value[1:-1]
    return value or None


_NULL_DEFAULT = "null"
_BOOLEAN_DEFAULTS = {"1": True, "true": True, "t": True, "b'1'": True, "0": False, "false": False, "f": False,
                     "b'0'": False}
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_WHOLE_NUMBER = re.compile(r"[+-]?\d+")
_TEMPORAL_DEFAULTS = {DateType: date, DateTimeType: datetime, TimeType: time}


_QUOTED_DEFAULT = re.compile(r"""(?:'((?:[^']|'')*)'|"((?:[^"]|"")*)")(?:::[\w .\[\]]+)?""", re.DOTALL)


def _default_literal(raw: str) -> Tuple[str, bool]:
    """A server default as ``(text, quoted)``: ``('active'::status)`` gives ``("active", True)``, ``(0)`` gives
    ``("0", False)``. Parentheses around the value, a cast after it and the quotes are taken off."""
    value = raw.strip()
    while value.startswith("(") and value.endswith(")") and value.count("(") == value.count(")"):
        value = value[1:-1].strip()
    found = _QUOTED_DEFAULT.fullmatch(value)
    if found is None:
        return value, False
    single = found.group(1) is not None
    return (found.group(1).replace("''", "'") if single else found.group(2).replace('""', '"')), True


def default_value_of(raw: str, prop_type: DataType) -> Tuple[Any, Optional[str]]:
    """The attribute default a server default stands for, as ``(value, None)``; ``(None, reason)`` when the
    model cannot hold it (an expression such as ``CURRENT_TIMESTAMP``, or a text that is no value of the type).

    The value is typed as the generators read it: a bool, an int, a float, the ISO text of a date or time, a string.
    """
    text, quoted = _default_literal(raw)
    if not quoted and text.lower() == _NULL_DEFAULT:
        return None, "NULL is no default"
    if prop_type is StringType:
        return (text, None) if quoted else (None, "it is an expression, not a value")
    if prop_type is BooleanType:
        held = _BOOLEAN_DEFAULTS.get(text.lower())
        return (held, None) if held is not None else (None, "it is no boolean value")
    if prop_type is IntegerType:
        return (int(text), None) if _WHOLE_NUMBER.fullmatch(text) else (None, "it is no whole number")
    if prop_type is FloatType:
        return (float(text), None) if _NUMBER.fullmatch(text) else (None, "it is no number")
    python_type = _TEMPORAL_DEFAULTS.get(prop_type)
    if python_type is not None and quoted:
        try:
            python_type.fromisoformat(text)
            return text, None
        except ValueError:
            pass
    return None, "it is an expression or a value the model cannot hold for this type"


def _role_from_columns(columns: Sequence[str], fallback: str) -> str:
    """A role name from a key column (``customer_id`` gives ``customer``), else ``fallback``."""
    if len(columns) == 1:
        stem = columns[0].lower()
        if stem.endswith("_id"):
            stem = stem[:-3]
        elif stem.endswith("id") and len(stem) > 2:
            stem = stem[:-2]
        stem = stem.strip("_")
        if stem:
            return stem
    return fallback.lower()


def _unique_name(base: str, used: Set[str]) -> str:
    """``base``, or ``base_2``, ``base_3``, ... when taken; recorded in ``used``."""
    name, counter = base, 2
    while name in used:
        name, counter = f"{base}_{counter}", counter + 1
    used.add(name)
    return name


# ---------------------------------------------------------------------------------------------
# The mapping
# ---------------------------------------------------------------------------------------------

class _Mapper:
    """One mapping of one snapshot: collects the model, the deviations and the provenance."""

    def __init__(self, snapshot: SchemaSnapshot, target_dialect: str = "sqlite"):
        self.snapshot = snapshot
        self.target_dialect = target_dialect
        self.deviations: List[Deviation] = []
        self.provenance: List[Provenance] = []
        self.classes: Dict[str, Class] = {}
        self.enumerations: Dict[str, Enumeration] = {}
        self.associations: List[BinaryAssociation] = []
        self.type_names: Set[str] = set()
        self.association_names: Set[str] = set()
        self.constraint_names: Set[str] = set()
        self.constraints: List[Constraint] = []
        self.member_names: Dict[str, Set[str]] = {}
        self.tables: Dict[str, TableInfo] = {table.name: table for table in snapshot.tables}

    # -- helpers --------------------------------------------------------------------------

    def deviate(self, kind: str, source: SourceRef, detail: str, element: Optional[Element] = None,
             limit: Optional[str] = None):
        self.deviations.append(Deviation(kind, source, detail, element.id if element is not None else None,
                                limit or _LIMIT_BY_KIND.get(kind)))

    def traced(self, element: Element, source: SourceRef, rule: str) -> Element:
        self.provenance.append(Provenance(source, element, rule))
        return element

    def name(self, text: str, source: SourceRef) -> str:
        """``text`` as a B-UML name; a change is a :attr:`DeviationKind.RENAMED` deviation."""
        name = sanitize_identifier(text, ascii_only=True)
        if name != text:
            self.deviate(DeviationKind.RENAMED, source, f"{text!r} is named {name!r}.")
        return name

    # -- tables -----------------------------------------------------------------------------

    def run(self, model_name: Optional[str]) -> Recovery:
        tables = self.snapshot.tables
        link_tables = {table.name for table in tables if _is_link_table(table)}
        for table in tables:
            if table.name not in link_tables:
                self.table_class(table)
        for table in tables:
            if table.name not in link_tables:
                for fk in table.foreign_keys:
                    self.fk_association(table, fk, link_tables)
        for table in tables:
            if table.name in link_tables:
                self.link_association(table)
        for view in self.snapshot.views:
            self.deviate(DeviationKind.VIEW, view, f"View {view.object!r} is not mapped.")
        for statement in self.snapshot.unread:
            self.deviate(DeviationKind.NOT_READ, statement,
                      f"The statement {statement.object!r} is not read, so what it defines is not in the model.")

        source = self.snapshot.source
        name = model_name or (self.name(self.snapshot.schema, source) if self.snapshot.schema else DEFAULT_MODEL_NAME)
        model = DomainModel(name=name, types=set(self.classes.values()) | set(self.enumerations.values()),
                            associations=set(self.associations),
                            constraints=set(self.constraints))
        model.id = element_id("schema", self.snapshot.schema or DEFAULT_MODEL_NAME)
        self.traced(model, source, Rule.SCHEMA)
        if self.deviations:
            logger.warning("The model recovered from %s does not hold %d item(s) of the schema (%s); "
                           "they are listed as deviations.", source.uri, len(self.deviations),
                           ", ".join(sorted({deviation.kind for deviation in self.deviations})))
        return Recovery(model, tuple(self.deviations), tuple(self.provenance))

    def table_class(self, table: TableInfo):
        fk_columns = {column for fk in table.foreign_keys for column in fk.columns}
        single_pk = table.primary_key[0] if len(table.primary_key) == 1 else None
        cls = Class(name=_unique_name(self.name(table.name, table.source), self.type_names),
                    metadata=Metadata(description=table.comment) if table.comment else None,
                    id=element_id("table", table.name))
        self.traced(cls, table.source, Rule.TABLE)
        if cls.name.lower() != table.name:
            self.deviate(DeviationKind.GENERATED_NAME, table.source,
                      f"The SQL generator names the table of a class in lower case ({cls.name.lower()!r}), "
                      f"not {table.name!r}.", cls)
        members: Set[str] = set()
        attributes: Dict[str, Property] = {}
        natural_key, key_unique = self.natural_key(table, fk_columns)
        for column in table.columns:
            # A foreign key column is the association. Kept as an attribute too, the generators would
            # define the column twice (the model's validation warns), even when it is the primary key.
            if column.name in fk_columns:
                self.foreign_key_column_deviations(column, cls)
                continue
            prop = self.attribute(table, column, is_id=column.name == single_pk, used=members,
                                  is_external_id=column.name in natural_key)
            cls.add_attribute(prop)
            attributes[column.name] = prop
        if len(table.primary_key) > 1:
            if natural_key.issuperset(table.primary_key):
                self.deviate(DeviationKind.COMPOSITE_KEY, table.source,
                          f"Primary key ({', '.join(table.primary_key)}) is held as external ids (unique together): "
                          f"the SQL generator gives the table its own `id` primary key and writes them as a UNIQUE "
                          f"constraint.", cls, DeviationLimit.GENERATOR)
            else:
                self.deviate(DeviationKind.COMPOSITE_KEY, table.source,
                          f"Primary key ({', '.join(table.primary_key)}) has several columns, and a foreign key "
                          f"column among them cannot be an external id: the SQL generator gives the table its own "
                          f"`id` primary key, and nothing keeps ({', '.join(table.primary_key)}) unique.", cls)
        elif not table.primary_key:
            self.deviate(DeviationKind.NO_PRIMARY_KEY, table.source, f"Table {table.name!r} has no primary key.", cls)
        if table.comment:
            self.deviate(DeviationKind.COMMENT, table.source, COMMENT_NOT_WRITTEN, cls)
        for unique in table.unique_constraints:
            if key_unique is unique:
                continue
            if not any(fk.columns == unique.columns for fk in table.foreign_keys):
                self.deviate(DeviationKind.UNIQUE, unique.source, self.unique_detail(table, unique, natural_key), cls)
        for index in table.indexes:
            self.deviate(DeviationKind.INDEX, index.source, f"Index ({', '.join(index.columns)}) is not held by the model.",
                      cls)
        for check in table.checks:
            self.check_constraint(table, check, cls, attributes)
        self.classes[table.name] = cls
        self.member_names[table.name] = members

    def check_constraint(self, table: TableInfo, check: CheckInfo, cls: Class, attributes: Dict[str, Property]):
        """A simple CHECK becomes an OCL invariant of the class; any other stays a deviation."""
        translated = check_to_ocl(check.sqltext, {name: prop.type.name for name, prop in attributes.items()},
                                  {name: prop.name for name, prop in attributes.items()})
        if translated.body is None:
            self.deviate(DeviationKind.CHECK, check.source,
                         f"Check {check.sqltext} is not held by the model: {translated.reason}.", cls)
            return
        name = _unique_name(self.name(check.name or f"{table.name}_check", check.source), self.constraint_names)
        constraint = Constraint(name=name, context=cls, language="OCL",
                                expression=f"context {cls.name} inv {name}: {translated.body}")
        constraint.id = element_id("check", table.name, name)
        self.constraints.append(constraint)
        self.traced(constraint, check.source, Rule.CHECK)

    def natural_key(self, table: TableInfo, fk_columns: Set[str]):
        """The columns held as external ids, and the unique constraint they come from (None for the primary key).

        A class's external ids form one key (unique together), so only one key is held: the primary key when it
        has several columns, else the only unique constraint. A key is held when none of its columns is nullable
        (an external id is mandatory) or a foreign key column (that column is the association).
        """
        columns = {column.name: column for column in table.columns}
        candidates = [(None, table.primary_key)] if len(table.primary_key) > 1 else []
        candidates += [(unique, unique.columns) for unique in table.unique_constraints
                       if not any(fk.columns == unique.columns for fk in table.foreign_keys)]
        if len(candidates) != 1:
            return set(), None
        unique, key = candidates[0]
        if any(name in fk_columns or name not in columns or columns[name].nullable for name in key):
            return set(), None
        return set(key), unique

    @staticmethod
    def unique_detail(table: TableInfo, unique, natural_key: Set[str]) -> str:
        nullable = [c.name for c in table.columns if c.name in unique.columns and c.nullable]
        if nullable:
            return (f"Unique ({', '.join(unique.columns)}) is not held by the model: an external id is mandatory, "
                    f"and {', '.join(nullable)} accepts NULL.")
        foreign = [c for fk in table.foreign_keys for c in fk.columns if c in unique.columns]
        if foreign:
            return (f"Unique ({', '.join(unique.columns)}) is not held by the model: {', '.join(foreign)} is a foreign "
                    f"key column, which cannot be an external id.")
        return f"Unique ({', '.join(unique.columns)}) is not held by the model: the class has another key."

    def foreign_key_column_deviations(self, column: ColumnInfo, cls: Class):
        """What a foreign key column held besides the key: the generators write the column from the association."""
        mapping = map_column_type(column.type)
        if mapping.deviation_kind is not None:
            self.deviate(mapping.deviation_kind, column.source,
                      f"{column.type} is written by the SQL generator with the type of the referenced id, so its detail is not kept.",
                      cls, DeviationLimit.GENERATOR)
        if column.default is not None and column.default.strip().upper() != "NULL":
            self.deviate(DeviationKind.DEFAULT, column.source,
                         f"Server default {column.default} of a foreign key column is not held by the model.", cls)
        if column.comment:
            self.deviate(DeviationKind.COMMENT, column.source, COMMENT_NOT_WRITTEN, cls)

    def attribute(self, table: TableInfo, column: ColumnInfo, is_id: bool, used: Set[str],
                  is_external_id: bool = False) -> Property:
        enumeration = self.enumeration(table, column) if column.enum_values else None
        default_value, deviations = None, []
        if enumeration is not None:
            prop_type = enumeration
            cleaned = _clean_default(column.default)
            default_value = cleaned if cleaned in {lit.name for lit in enumeration.literals} else None  # the member name: what the generators read
            if self.target_dialect in _ENUM_AS_STRING_DIALECTS:
                deviations.append((DeviationKind.TYPE_DETAIL, f"{column.type} is written by the SQL generator as a string "
                                                     f"column: the database no longer rejects a value outside the "
                                                     f"enumeration.", DeviationLimit.GENERATOR))
            if cleaned is not None and default_value is None:
                deviations.append((DeviationKind.DEFAULT, f"Default {column.default} is not a value of {enumeration.name}.",
                               DeviationLimit.MODEL))
        else:
            mapping = map_column_type(column.type)
            prop_type = mapping.type
            if mapping.deviation_kind is not None:
                held = ""
                if mapping.max_length:
                    held = f"; its length {mapping.max_length} is kept, the rest of its detail is not"
                elif mapping.precision:
                    held = "; its precision and scale are kept, the rest of its detail is not"
                deviations.append((mapping.deviation_kind, f"{column.type} is typed {prop_type.name}{held}.", None))
            if column.default is not None and column.default.strip().upper() != "NULL":
                default_value, reason = default_value_of(column.default, prop_type)
                if reason is not None:
                    deviations.append((DeviationKind.DEFAULT,
                                       f"Server default {column.default} is not held by the model: {reason}.", None))
        prop = Property(
            name=_unique_name(self.name(column.name, column.source), used), type=prop_type,
            is_id=is_id, is_external_id=is_external_id, is_optional=column.nullable and not is_id and not is_external_id,
            default_value=default_value,
            metadata=Metadata(description=column.comment) if column.comment else None,
            id=element_id("column", table.name, column.name),
            **({"max_length": mapping.max_length} if enumeration is None and mapping.max_length else {}),
            **({"precision": mapping.precision, "scale": mapping.scale} if enumeration is None and mapping.precision else {}),
        )
        if column.comment:
            deviations.append((DeviationKind.COMMENT, COMMENT_NOT_WRITTEN, None))
        for kind, detail, limit in deviations:
            self.deviate(kind, column.source, detail, prop, limit)
        return self.traced(prop, column.source, Rule.COLUMN)

    def enumeration(self, table: TableInfo, column: ColumnInfo) -> Enumeration:
        """The enumeration typing ``column``: shared by a named database type, else the column's own."""
        key = column.enum_name or f"{table.name}.{column.name}"
        enumeration = self.enumerations.get(key)
        if enumeration is None:
            display = column.enum_name or f"{table.name}_{column.name}"
            id_parts = (column.enum_name,) if column.enum_name else (table.name, column.name)
            enumeration = Enumeration(name=_unique_name(self.name(display, column.source), self.type_names),
                                      id=element_id("enum", *id_parts))
            literals, seen = [], set()
            for value in column.enum_values:
                name = self.name(value, column.source)
                if name in seen:
                    continue
                seen.add(name)
                literal = EnumerationLiteral(name=name, owner=enumeration,
                                             id=element_id("literal", *id_parts, value))
                literals.append(self.traced(literal, column.source, Rule.ENUM_VALUE))
            enumeration.literals = set(literals)
            # The database's value order, which the editor converter renders in.
            enumeration._ordered_literals = literals
            self.enumerations[key] = enumeration
        return self.traced(enumeration, column.source, Rule.ENUM)

    # -- associations -----------------------------------------------------------------------

    def fk_association(self, table: TableInfo, fk: ForeignKeyInfo, link_tables: Set[str]):
        target_table = fk.referred_table
        source_class = self.classes[table.name]
        if target_table in link_tables or target_table not in self.classes:
            self.deviate(DeviationKind.FK_SKIPPED, fk.source,
                      f"Foreign key ({', '.join(fk.columns)}) references {target_table!r}, which is not a class.",
                      source_class)
            return
        target_class = self.classes[target_table]
        by_name = {column.name: column for column in table.columns}
        nullable = all(by_name[c].nullable if c in by_name else True for c in fk.columns)
        unique = _columns_unique(table, fk.columns)
        fk_id = element_id("fk", table.name, *fk.columns)
        end_id = ("fk_end", table.name, *fk.columns)

        role = _role_from_columns(fk.columns, target_table)
        # The end typed by the referenced class lives on the referencing class, and back.
        to_target = Property(
            name=_unique_name(self.name(role, fk.source), self.member_names[table.name]), type=target_class,
            multiplicity=Multiplicity(0, 1) if nullable else Multiplicity(1, 1), id=element_id(*end_id, "ref"))
        to_source = Property(
            name=_unique_name(self.name(f"{table.name.lower()}_list", fk.source), self.member_names[target_table]),
            type=source_class,
            multiplicity=Multiplicity(0, 1) if unique else Multiplicity(0, UNLIMITED_MAX_MULTIPLICITY),
            id=element_id(*end_id, "back"))
        base = f"{table.name}_{'_'.join(fk.columns) or target_table}_{target_table}_fk"
        association = BinaryAssociation(
            name=_unique_name(self.name(base, fk.source), self.association_names), ends={to_target, to_source},
            id=fk_id)
        self.associations.append(self.traced(association, fk.source, Rule.FK))
        self.traced(to_target, fk.source, Rule.FK_END)
        self.traced(to_source, fk.source, Rule.FK_END)
        for column in fk.columns:
            if column in by_name:
                self.traced(to_target, by_name[column].source, Rule.FK_COLUMN)
        self.generated_foreign_key(fk, to_target.name, target_table, association)
        actions = [f"ON {verb} {action}" for verb, action in (("DELETE", fk.on_delete), ("UPDATE", fk.on_update))
                   if action]
        if actions:
            self.deviate(DeviationKind.FK_ACTION, fk.source, f"{' '.join(actions)} is not held by the model.", association)

    def generated_foreign_key(self, fk: ForeignKeyInfo, end_name: str, target_table: str, association):
        """Record how the generators' foreign key column differs from ``fk``.

        They name it after the association end plus ``_id``, make it one column, and point it at the
        referenced table's id (``structural_utils.get_foreign_keys`` and the SQLAlchemy template).
        """
        generated = f"{end_name}_id"
        if len(fk.columns) > 1:
            self.deviate(DeviationKind.GENERATED_NAME, fk.source,
                      f"Foreign key ({', '.join(fk.columns)}) has several columns: the SQL generator writes the one "
                      f"column {generated!r} to the id of {target_table!r}, so they are not kept.", association)
        elif fk.columns and fk.columns[0] != generated:
            self.deviate(DeviationKind.GENERATED_NAME, fk.source,
                      f"The SQL generator names a foreign key column after the association end plus '_id' "
                      f"({generated!r}), so it has no column {fk.columns[0]!r}: a migration from this database "
                      f"would rename the column.", association)
        key = self.tables[target_table].primary_key
        if len(fk.columns) == 1 and tuple(fk.referred_columns) != key:
            self.deviate(DeviationKind.FK_TARGET, fk.source,
                      f"Foreign key {fk.columns[0]!r} references {target_table}.{', '.join(fk.referred_columns)}, "
                      f"which is not the primary key: the SQL generator's column references the id of {target_table!r}.",
                      association)

    def link_association(self, table: TableInfo):
        fk_a, fk_b = table.foreign_keys
        table_a, table_b = fk_a.referred_table, fk_b.referred_table
        if table_a not in self.classes or table_b not in self.classes:
            self.deviate(DeviationKind.FK_SKIPPED, table.source,
                      f"Link table {table.name!r} references a table that is not a class.")
            return
        class_a, class_b = self.classes[table_a], self.classes[table_b]
        role_a = _role_from_columns(fk_a.columns, table_a)
        role_b = _role_from_columns(fk_b.columns, table_b)
        many = Multiplicity(0, UNLIMITED_MAX_MULTIPLICITY)
        link_id = element_id("link", table.name)
        on_a = Property(name=_unique_name(self.name(role_b, table.source), self.member_names[table_a]), type=class_b,
                        multiplicity=many, id=element_id("link_end", table.name, "a"))
        on_b = Property(name=_unique_name(self.name(role_a, table.source), self.member_names[table_b]), type=class_a,
                        multiplicity=many, id=element_id("link_end", table.name, "b"))
        # Named as the link table, so a generated link table keeps its name; "_m2m" only avoids a class of that name.
        base = table.name if table.name not in self.type_names else f"{table.name}_m2m"
        association = BinaryAssociation(
            name=_unique_name(self.name(base, table.source), self.association_names),
            ends={on_a, on_b}, id=link_id)
        self.associations.append(self.traced(association, table.source, Rule.LINK_TABLE))
        self.traced(on_a, fk_b.source, Rule.LINK_COLUMN)
        self.traced(on_b, fk_a.source, Rule.LINK_COLUMN)
        if association.name.lower() != table.name:
            self.deviate(DeviationKind.GENERATED_NAME, table.source,
                      f"The SQL generator names a link table after the association in lower case "
                      f"({association.name.lower()!r}), not {table.name!r}.", association)
        for fk, end in ((fk_a, on_b), (fk_b, on_a)):  # the end typed by the table the key references
            if len(fk.columns) != 1 or fk.columns[0] != end.name:
                self.deviate(DeviationKind.GENERATED_NAME, fk.source,
                          f"The SQL generator names a link table's columns after the association ends ({end.name!r}), "
                          f"so it has no column ({', '.join(fk.columns)}): a migration from this database "
                          f"would rename the column.", association)
        for column in table.columns:
            self.traced(association, column.source, Rule.LINK_COLUMN)
            self.foreign_key_column_deviations(column, association)  # a link column's type detail goes with the table
        for fk in (fk_a, fk_b):
            actions = [f"ON {verb} {action}" for verb, action in (("DELETE", fk.on_delete), ("UPDATE", fk.on_update))
                       if action]
            if actions:
                self.deviate(DeviationKind.FK_ACTION, fk.source, f"{' '.join(actions)} is not held by the model.", association)


def _is_link_table(table: TableInfo) -> bool:
    """A table of exactly two foreign keys and no other column: a many-to-many link."""
    if len(table.foreign_keys) != 2:
        return False
    fk_columns = {column for fk in table.foreign_keys for column in fk.columns}
    return all(column.name in fk_columns for column in table.columns)


def _columns_unique(table: TableInfo, columns: Iterable[str]) -> bool:
    """True when ``columns`` are a unique constraint or the whole primary key (a one-to-one key)."""
    wanted = set(columns)
    if any(set(unique.columns) == wanted for unique in table.unique_constraints):
        return True
    return bool(table.primary_key) and set(table.primary_key) == wanted


def snapshot_to_buml(snapshot: SchemaSnapshot, model_name: Optional[str] = None,
                     target_dialect: str = "sqlite") -> Recovery:
    """Map ``snapshot`` to a domain model (named ``model_name``, else after the schema).

    ``target_dialect`` is the SQL dialect the model will be generated for: a deviation that depends on it (an
    enumeration column written as a string) is reported for that dialect only.
    """
    return _Mapper(snapshot, target_dialect).run(model_name)
