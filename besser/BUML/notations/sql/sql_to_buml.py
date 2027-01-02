"""A class diagram from the tables of a SQL script.

A table becomes a class, or what it stands for: the many-to-many association of a join table, an association class
when the join table has columns of its own, a subclass when its key is that of another table under the same name.
A foreign key becomes an association. What the model has no place for is named in the messages, never guessed.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, datetime, time

from sqlglot import exp

from besser.BUML.metamodel.structural import (
    AnyType, AssociationClass, BinaryAssociation, BooleanType, Class, Constraint, DateTimeType, DateType, DomainModel,
    Enumeration, EnumerationLiteral, FloatType, Generalization, IntegerType, Metadata, Multiplicity, Property,
    StringType, TimeDeltaType, TimeType, Type, UNLIMITED_MAX_MULTIPLICITY, fits_decimal,
)
from besser.BUML.notations.unique_rule import unique_rule
from besser.utilities.identifiers import sanitize_identifier

from .script import CHECKS, Column, ForeignKey, Script, Table, key_of, read_script

_Kind = exp.DataType.Type
_DATE_TIMES = exp.DataType.TEMPORAL_TYPES - {_Kind.DATE, _Kind.DATE32, _Kind.TIME, _Kind.TIMETZ}
#: The types a comment names that BESSER writes beside a list, "object" for any value.
_VALUES = {"object": AnyType, **{type_.name: type_ for type_ in (
    BooleanType, DateTimeType, DateType, FloatType, IntegerType, StringType, TimeDeltaType, TimeType)}}
_DECIMALS = {_Kind.DECIMAL, _Kind.BIGDECIMAL, _Kind.UDECIMAL}

_AS_TEXT = "Types the model does not have became text"
_DIGITS = "Precisions and scales were left out, a model has from 0 digits after the point up to the precision"
_DEFAULTS = "Defaults and values the database computes were left out"
_LONG_DEFAULTS = "Defaults with more digits than their column were left out"
_KEYS = "Keys the database numbers are not attributes, the generated app has its own id"
_KEYS_TOGETHER = "Rules that several columns are unique together were left out"
_KEY_ALONE = "Rules that one column is unique were left out, OCL cannot read the name of the column or its table"
_OF_PARENT = "Columns were left out, the table they extend has one of the same name"
_RENAMED = "Names were changed, a model has letters, digits and _ only"
_LITERALS = "Values were renamed to be names of a model"
#: The column that tells the subclasses apart in the tables BESSER generates.
_SUBCLASS_COLUMN = "type_spec"
_CASCADES = "Deletes that cascade to other objects were left out"


def read_sql(text: str, name: str = "ImportedModel") -> tuple[DomainModel, list[str]]:
    """Read the tables of a SQL script as a B-UML model. The script is parsed, never executed.

    PostgreSQL, MySQL, SQLite, SQL Server and Oracle scripts are read; the dialect is found from the script.

    Args:
        text (str): The script, such as the output of ``pg_dump --schema-only``.
        name (str): The name of the model.

    Returns:
        The B-UML model, and a message for each kind of thing of the script that is not in it or was read
        as something else.

    Raises:
        SQLImportError: The text is no SQL, or creates no table.
    """
    builder = _ModelBuilder(read_script(text))
    return builder.build(name), builder.left_out.messages()


class _Names:
    """Names that differ in more than case: files, tables and routes of the generated code are lower case."""

    def __init__(self) -> None:
        self._taken: set[str] = set()

    def __contains__(self, name: str) -> bool:
        return name.lower() in self._taken

    def take(self, name: str) -> str:
        candidate, number = name, 2
        while candidate.lower() in self._taken:
            candidate, number = f"{name}{number}", number + 1
        self._taken.add(candidate.lower())
        return candidate


class _ModelBuilder:
    def __init__(self, script: Script):
        self.script = script
        self.left_out = script.left_out
        self.types = _Names()
        self.association_names = _Names()
        self.classes: dict[int, Class] = {}  # id(table) -> its class
        self.members: dict[int, _Names] = {}  # id(table) -> the names of its class, shared by a hierarchy
        self.parent: dict[int, Table] = {}
        self.attributes: dict[int, Property] = {}  # id(column) -> its attribute
        self.enumerations: dict[str, Enumeration] = {}  # the types of the script, by name
        self.literals: dict[Enumeration, dict[str, str]] = {}  # {value of the script: name of the literal}
        self.associations: list[BinaryAssociation] = []
        self.unique: list[tuple[Class, Property, str]] = []  # what is unique on its own, and how the script calls it

    def build(self, name: str) -> DomainModel:
        tables = self.script.tables
        references = {id(table): self._references(table) for table in tables}
        referenced = {id(target) for links in references.values() for _, target in links}
        joins = [table for table in tables
                 if id(table) not in referenced and self._is_join(table, references[id(table)])]
        entities = [table for table in tables if table not in joins]

        generalizations = []
        for table in entities:
            class_name = self._type_name(table.name, table.schema)
            self.classes[id(table)] = Class(class_name, metadata=_description(table))
        for table in entities:
            for parent in self._parents(table, references[id(table)]):
                if table is not parent and table not in self._ancestors(parent) and id(table) not in self.parent:
                    self.parent[id(table)] = parent
                    generalizations.append(Generalization(self.classes[id(parent)], self.classes[id(table)]))
        for table in entities:
            root = (self._ancestors(table) or [table])[-1]
            self.members[id(table)] = self.members.setdefault(id(root), _Names())
        # Parents first: an attribute a parent has is not repeated in its subclasses.
        for table in sorted(entities, key=lambda table: len(self._ancestors(table))):
            self._add_attributes(table, references[id(table)])
        for table in entities:
            self._links(table, references[id(table)])
        link_classes = [self._join(table, references[id(table)]) for table in joins]

        types: list[Type] = [*self.classes.values(), *filter(None, link_classes)]
        model = DomainModel(sanitize_identifier(name, strip_underscores=True, empty="ImportedModel"),
                            types={*types, *self.literals}, associations=set(self.associations),
                            generalizations=set(generalizations))
        model.constraints = self._unique_rules(model)
        return model

    # -- how the tables relate ---------------------------------------------------------------------------------

    def _references(self, table: Table) -> list[tuple[ForeignKey, Table]]:
        """The foreign keys to tables of the script; each set of columns is one link."""
        found, seen = [], set()
        for key in table.foreign_keys:
            target = self.script.find(key.target, near=table.schema)
            if target is None:
                self.left_out.add("Links to tables that are not in the script stay plain attributes",
                                  f"{_shown(table, key.columns)} to {key.target.name}")
            elif tuple(key.columns) not in seen:
                seen.add(tuple(key.columns))
                found.append((key, target))
        return found

    def _ancestors(self, table: Table) -> list[Table]:
        found = []
        while id(table) in self.parent:
            table = self.parent[id(table)]
            found.append(table)
        return found

    def _parents(self, table: Table, references: list[tuple[ForeignKey, Table]]) -> list[Table]:
        """The table this one extends: by ``INHERITS``, or because its key is the parent's key, by the same name."""
        parents = [parent for reference in table.parents
                   if (parent := self.script.find(reference, near=table.schema)) and id(parent) in self.classes]
        return parents + [target for key, target in references if self._extends(table, key, target)]

    @staticmethod
    def _extends(table: Table, key: ForeignKey, target: Table) -> bool:
        return (bool(table.primary) and set(key.columns) == set(table.primary)
                and key.columns == (key.target_columns or target.primary))

    def _is_join(self, table: Table, references: list[tuple[ForeignKey, Table]]) -> bool:
        """Whether the rows only say which object of one table goes with which of another, once each."""
        if len(references) != 2:
            return False
        first, second = (set(key.columns) for key, _ in references)
        both = first | second
        if first & second or not all(table.columns[name].required or name in table.primary for name in both):
            return False
        others = set(table.columns) - both
        return (set(table.primary) == both or any(set(columns) == both for columns in table.uniques)
                or not table.primary and not others)

    # -- classes -----------------------------------------------------------------------------------------------

    def _type_name(self, name: str, prefix: str = "") -> str:
        """``order_items`` -> ``OrderItems``; the schema tells two tables with one name apart."""
        wanted = _class_name(name)
        taken = self.types.take(wanted)
        if taken == wanted or not prefix:
            return taken
        return self.types.take(_class_name(prefix) + wanted)

    def _member_name(self, table: Table, wanted: str, original: str = "") -> str:
        name = self.members[id(table)].take(wanted)
        if original and name != original:
            self.left_out.add(_RENAMED, f"{table.name}.{original} ({name})")
        return name

    def _add_attributes(self, table: Table, references: list[tuple[ForeignKey, Table]]) -> None:
        cls = self.classes[id(table)]
        in_links = {name for key, _ in references for name in key.columns}
        inherited = {name for ancestor in self._ancestors(table) for name in ancestor.columns}
        numbered = self._numbered_key(table)
        if numbered and (numbered.name.lower() != "id" or self._type(table, numbered)[0] is not IntegerType):
            self.left_out.add(_KEYS, f"{table.name}.{numbered.name}")
        is_parent = table in self.parent.values()
        for key, column in table.columns.items():
            if key in in_links or column is numbered or is_parent and key == _SUBCLASS_COLUMN:
                continue
            if key in inherited:  # a model has the name once in a hierarchy
                if not self._is_merged(table, column):
                    self.left_out.add(_OF_PARENT, f"{table.name}.{column.name}")
                continue
            cls.add_attribute(self._attribute(table, column, cls))
        self._natural_key(table, cls, references)
        self._checks(table, cls)

    def _is_merged(self, table: Table, column: Column) -> bool:
        """Whether an inherited column says what the parent's says: ``INHERITS`` makes one column of the two."""
        key = key_of(column.name)
        same = next(ancestor.columns[key] for ancestor in self._ancestors(table) if key in ancestor.columns)
        return bool(table.parents) and (column.type, column.required, column.default) \
            == (same.type, same.required, same.default)

    def _numbered_key(self, table: Table) -> Column | None:
        """The key the database gives a new row. It is no attribute: the generated code has an ``id`` like it."""
        if len(table.primary) != 1:
            return None
        column = table.columns.get(table.primary[0])
        computed = column is not None and (column.numbered or column.default is not None
                                           and _literal(column.default) is None)
        plain_id = column is not None and column.name.lower() == "id" and _is_integer(column.type)
        return column if computed or plain_id else None

    def _attribute(self, table: Table, column: Column, cls: Class) -> Property:
        wanted = _identifier(column.name)
        is_key = table.primary == [key_of(column.name)]
        if wanted.lower() == "id" and not is_key:
            wanted = f"{_role(table.name)}_id"  # generated code keeps ``id`` for the key
        type_, size = self._type(table, column)
        attribute = Property(
            self._member_name(table, wanted, column.name), type_, owner=cls, is_id=is_key,
            is_optional=not column.required and key_of(column.name) not in table.primary,
            is_derived=column.computed, metadata=_metadata(column.comment), **size,
        )
        if column.several:
            attribute.multiplicity = Multiplicity(1 if column.required else 0, UNLIMITED_MAX_MULTIPLICITY)
        if column.computed:
            self.left_out.add(_DEFAULTS, f"{table.name}.{column.name}")
        elif column.default is not None and not isinstance(_bare(column.default), exp.Null) and not is_key:
            default = self._default(column.default, type_)
            if default is None:
                self.left_out.add(_DEFAULTS, f"{table.name}.{column.name}")
            elif attribute.precision and not fits_decimal(default, attribute.precision, attribute.scale):
                self.left_out.add(_LONG_DEFAULTS, f"{table.name}.{column.name} ({default})")
            else:
                attribute.default_value = default
        self.attributes[id(column)] = attribute
        return attribute

    def _attribute_of(self, table: Table, name: str) -> Property | None:
        return self.attributes.get(id(table.columns.get(name)))

    def _type(self, table: Table, column: Column) -> tuple[Type, dict[str, int]]:
        """The type of an attribute, and the maximum length of a text or the digits of a number, as ``Property`` takes
        them."""
        if column.several and (column.several[1] or column.several[0] in _VALUES):
            name, literals = column.several
            return self._enumeration(name, literals, shared=True) if literals else _VALUES[name], {}
        kind = column.type
        if not isinstance(kind, exp.DataType):
            if kind is None:  # SQLite: any value
                return StringType, {}
            self.left_out.add(_AS_TEXT, f"{table.name}.{column.name} ({kind.sql()})")
            return StringType, {}
        if kind.this in (_Kind.ENUM, _Kind.ENUM8, _Kind.ENUM16):
            values = [literal.name for literal in kind.expressions if isinstance(literal, exp.Literal)]
            return self._enumeration(f"{table.name}_{column.name}", values), {}
        if kind.this == _Kind.USERDEFINED:
            declared = str(kind.args.get("kind") or "").replace('"', "").split(".")[-1]
            if key_of(declared) in self.script.enumerations:
                return self._enumeration(*self.script.enumerations[key_of(declared)], shared=True), {}
        size = [parameter.this.name for parameter in kind.expressions if isinstance(parameter, exp.DataTypeParam)]
        type_ = _primitive(kind, size)
        if type_ is None:
            shown = str(kind.args["kind"]) if kind.args.get("kind") else kind.sql(dialect=self.script.dialect)
            self.left_out.add(_AS_TEXT, f"{table.name}.{column.name} ({shown})")
            return StringType, {}
        if type_ is StringType and size and size[0].isdigit() and int(size[0]) > 0:
            return type_, {"max_length": int(size[0])}
        if type_ is FloatType and kind.this in _DECIMALS and len(size) == 2:
            if all(number.isdigit() for number in size) and int(size[1]) <= int(size[0]):
                return type_, {"precision": int(size[0]), "scale": int(size[1])}
            self.left_out.add(_DIGITS, f"{table.name}.{column.name} ({', '.join(size)})")
        return type_, {}

    def _enumeration(self, name: str, values: list[str], shared: bool = False) -> Enumeration:
        """The enumeration of ``values``; a ``shared`` one is a type of the script that several columns have."""
        if shared and key_of(name) in self.enumerations:
            return self.enumerations[key_of(name)]
        names, literals = _Names(), {}
        for value in dict.fromkeys(values):
            literals[value] = names.take(_identifier(value, empty="empty"))
            if literals[value] != value:
                self.left_out.add(_LITERALS, f"'{value}' ({literals[value]})")
        enumeration = Enumeration(self._type_name(name),
                                  {EnumerationLiteral(literal) for literal in literals.values()})
        self.literals[enumeration] = literals
        if shared:
            self.enumerations[key_of(name)] = enumeration
        return enumeration

    def _default(self, default: exp.Expression, type_: Type):
        """The value of a default as the attribute holds it; None when it is no value of its type."""
        value = _literal(default)
        if value is None:
            return None
        if isinstance(type_, Enumeration):
            return self.literals[type_].get(value)
        try:
            if type_ is IntegerType:
                return int(value)
            if type_ is FloatType:
                return float(value)
            if type_ is BooleanType:
                return {"1": True, "true": True, "t": True, "0": False, "false": False, "f": False}[value.lower()]
            if type_ in (DateType, DateTimeType, TimeType):
                {DateType: date, DateTimeType: datetime, TimeType: time}[type_].fromisoformat(value)
            return value
        except (KeyError, ValueError):
            return None

    # -- keys and conditions -----------------------------------------------------------------------------------

    def _natural_key(self, table: Table, cls: Class, references: list[tuple[ForeignKey, Table]]) -> None:
        """The columns that tell the rows apart beside a numbered key: one set is the class's external id;
        of several, the single attributes become ``isUnique`` rules."""
        # A key that is a link says one object at most: that is in the multiplicity of the association.
        links = [set(key.columns) for key, _ in references]
        keys = [columns for columns in dict.fromkeys(tuple(key) for key in (table.primary, *table.uniques) if key)
                if set(columns) not in links and (len(columns) > 1 or list(columns) != table.primary)]
        only = len(keys) == 1
        for columns in keys:
            attributes = [self._attribute_of(table, name) for name in columns]
            if None in attributes:
                self.left_out.add(_KEYS_TOGETHER, _shown(table, columns))
            elif only and not any(attribute.is_optional for attribute in attributes):
                for attribute in attributes:
                    attribute.is_external_id = True
            elif len(columns) == 1:
                self.unique.append((cls, attributes[0], _shown(table, columns)))
            else:
                self.left_out.add(_KEYS_TOGETHER, _shown(table, columns))

    def _unique_rules(self, model: DomainModel) -> set[Constraint]:
        """An ``isUnique`` rule for each attribute that is unique on its own."""
        rules = set()
        for cls, attribute, shown in self.unique:
            rule = unique_rule(model, cls, attribute)
            if rule is not None:
                rules.add(rule)
            else:
                self.left_out.add(_KEY_ALONE, shown)
        return rules

    def _checks(self, table: Table, cls: Class) -> None:
        """A list of allowed values becomes an enumeration, limits of a number its range."""
        for check in table.checks:
            for part in _conjuncts(check):
                if not (self._allowed_values(table, part) or self._range(table, part)):
                    self.left_out.add(CHECKS, f"{table.name} ({part.sql(dialect=self.script.dialect)})")

    def _allowed_values(self, table: Table, condition: exp.Expression) -> bool:
        name, values = _listed_values(condition)
        column = table.columns.get(name)
        attribute = self._attribute_of(table, name)
        if attribute is None or not values:
            return False
        texts = [_literal(value) for value in values]
        if None in texts or len(texts) < 2:
            return False
        if attribute.type is IntegerType and set(texts) == {"0", "1"}:
            attribute.type = BooleanType
        elif attribute.type is StringType:
            attribute.max_length = None
            attribute.type = self._enumeration(f"{table.name}_{column.name}", texts)
        else:
            return attribute.type is BooleanType and set(texts) == {"0", "1"}
        if column.default is not None:
            attribute.default_value = self._default(column.default, attribute.type)
        return True

    def _range(self, table: Table, condition: exp.Expression) -> bool:
        limits = _limits(condition)
        attribute = self._attribute_of(table, limits[0]) if limits else None
        if attribute is None or attribute.type not in (IntegerType, FloatType):
            return False
        whole = attribute.type is IntegerType
        for bound, value, strict in limits[1]:
            if strict and not whole:
                return False  # a range of the model includes its bounds
            number = float(value) if not whole else int(float(value)) if float(value).is_integer() else None
            if number is None:
                return False
            if strict:
                number += 1 if bound == "min" else -1
            try:
                setattr(attribute, f"{bound}_value", number)
            except ValueError:  # the script contradicts itself
                return False
        return True

    # -- associations ------------------------------------------------------------------------------------------

    def _links(self, table: Table, references: list[tuple[ForeignKey, Table]]) -> None:
        cls, parent = self.classes[id(table)], self.parent.get(id(table))
        links = [(key, target) for key, target in references
                 if not (target is parent and self._extends(table, key, target))]
        required = {id(key): all(table.columns[name].required or name in table.primary for name in key.columns)
                    for key, _ in links}
        # What cannot be without another object, and goes with it, is a part of it: at most of one whole.
        wholes = [key for key, target in links if target is not table and required[id(key)]
                  and (key.cascades or set(key.columns) <= set(table.primary))]
        for key, target in links:
            is_part = len(wholes) == 1 and wholes[0] is key
            if key.cascades and not is_part:
                self.left_out.add(_CASCADES, _shown(table, key.columns))
            role = _end_name(table, key, target)
            one = any(set(columns) == set(key.columns) for columns in [table.primary, *table.uniques])
            rows = _role(table.name) if one else _plural(_role(table.name))
            if sum(other is target for _, other in links) > 1 or target is table or rows in self.members[id(target)]:
                rows = f"{role}_{rows}"
            self.associations.append(BinaryAssociation(
                self.association_names.take(f"{cls.name}_{role}"), {
                    Property(self._member_name(table, role), self.classes[id(target)], is_composite=is_part,
                             multiplicity=Multiplicity(1 if required[id(key)] else 0, 1)),
                    Property(self._member_name(target, rows), cls,
                             multiplicity=Multiplicity(0, 1 if one else UNLIMITED_MAX_MULTIPLICITY)),
                }))

    def _join(self, table: Table, references: list[tuple[ForeignKey, Table]]) -> AssociationClass | None:
        """The association a join table stores; an association class when the table has columns of its own."""
        (first, one), (second, other) = references
        ends = [Property(name, self.classes[id(target)], multiplicity=Multiplicity(0, UNLIMITED_MAX_MULTIPLICITY))
                for name, target in ((self._member_name(other, _plural(_end_name(table, first, one))), one),
                                     (self._member_name(one, _plural(_end_name(table, second, other))), other))]
        association = BinaryAssociation(self.association_names.take(_identifier(table.name)), set(ends))
        self.associations.append(association)
        numbered, in_links = self._numbered_key(table), {*first.columns, *second.columns}
        if all(name in in_links or column is numbered for name, column in table.columns.items()):
            return None
        cls = AssociationClass(self._type_name(table.name, table.schema), set(), association,
                               metadata=_description(table))
        self.classes[id(table)] = cls
        self.members[id(table)] = _Names()
        for end in ends:
            self.members[id(table)].take(end.name)
        table.primary, table.uniques = [], [columns for columns in table.uniques if set(columns) != in_links]
        for name, column in table.columns.items():
            if name not in in_links and column is not numbered:
                cls.add_attribute(self._attribute(table, column, cls))
        self._natural_key(table, cls, references)
        self._checks(table, cls)
        return cls


# -- names -----------------------------------------------------------------------------------------------------


def _identifier(name: str, empty: str = "column") -> str:
    """The name as a model takes it, unchanged when it is one already."""
    return name if name.isidentifier() else sanitize_identifier(
        name.strip(), collapse_underscores=True, strip_underscores=True, empty=empty)


def _class_name(name: str) -> str:
    words = _identifier(name.lower() if name.isupper() else name, empty="Table").split("_")
    joined = "".join(word[0].upper() + word[1:] for word in words if word) or "Table"
    return joined if joined[0].isidentifier() else f"_{joined}"


def _role(name: str) -> str:
    """The name of an association end from that of a table or column: ``OrderLine`` -> ``orderLine``."""
    name = _identifier(name)
    return name.lower() if name.isupper() or "_" in name else name[0].lower() + name[1:]


def _shown(table: Table, columns: Iterable[str]) -> str:
    """Columns as the script writes them: ``orders.customer_id``, ``flight (number, day)``."""
    names = [table.columns[name].name if name in table.columns else name for name in columns]
    return f"{table.name}.{names[0]}" if len(names) == 1 else f"{table.name} ({', '.join(names)})"


def _plural(role: str) -> str:
    return role if role.endswith("s") else f"{role}s"


def _end_name(table: Table, key: ForeignKey, target: Table) -> str:
    """What a foreign key calls the object it points to: ``owner_id`` and ``ownerId`` -> ``owner``.

    A key over several columns, a single letter, or a name that only repeats the target's key says nothing: then the
    target's name."""
    if len(key.columns) != 1:
        return _role(target.name)
    name = table.columns[key.columns[0]].name
    target_key = (key.target_columns or target.primary or [""])[0]
    for suffix in (target_key, "id"):
        head, tail = name[:len(name) - len(suffix)], name[len(name) - len(suffix):]
        starts_a_word = not head[-1:].isalnum() or tail[0].isupper() and not head.isupper()
        if suffix and key_of(tail) == suffix and head.strip("_ -") and starts_a_word:
            return _role(head.strip("_ -"))
    return _role(target.name if key_of(name) == target_key or len(name) == 1 else name)


# -- types and values --------------------------------------------------------------------------------------------


def _primitive(kind: exp.DataType, size: list[str]) -> Type | None:
    """The primitive type for a type of a column; None when the model has none like it."""
    is_flag = kind.this == _Kind.BIT and size in ([], ["1"]) or kind.this == _Kind.TINYINT and size == ["1"]
    if kind.this == _Kind.BOOLEAN or is_flag:
        return BooleanType
    if _is_integer(kind):
        return IntegerType
    if kind.this in exp.DataType.REAL_TYPES:
        return FloatType
    if kind.this in exp.DataType.TEXT_TYPES:
        return StringType
    if kind.this in (_Kind.DATE, _Kind.DATE32):
        return DateType
    if kind.this in (_Kind.TIME, _Kind.TIMETZ):
        return TimeType
    if kind.this in _DATE_TIMES:
        return DateTimeType
    return TimeDeltaType if kind.this == _Kind.INTERVAL else None


def _is_integer(kind: exp.Expression | None) -> bool:
    if not isinstance(kind, exp.DataType) or kind.this == _Kind.BIT:
        return False
    if kind.this in _DECIMALS:  # NUMBER(10) and NUMERIC(10, 0) have no decimals
        size = [parameter.name for parameter in kind.expressions]
        return len(size) == 1 or size[1:] == ["0"]
    return kind.this in exp.DataType.INTEGER_TYPES | {_Kind.SERIAL, _Kind.BIGSERIAL, _Kind.SMALLSERIAL, _Kind.YEAR}


def _bare(value: exp.Expression) -> exp.Expression:
    """The value without the brackets and type casts a dump writes around it."""
    while isinstance(value, (exp.Paren, exp.Cast)):
        value = value.this
    return value


def _literal(value: exp.Expression) -> str | None:
    """The text of a constant; None for anything that has to be computed."""
    value = _bare(value)
    if isinstance(value, exp.Neg):
        number = _literal(value.this)
        return None if number is None else f"-{number}"
    if isinstance(value, exp.Boolean):
        return "true" if value.this else "false"
    return value.name if isinstance(value, (exp.Literal, exp.BitString, exp.National)) else None


def _conjuncts(condition: exp.Expression) -> Iterable[exp.Expression]:
    condition = _bare(condition)
    return condition.flatten() if isinstance(condition, exp.And) else [condition]


def _listed_values(condition: exp.Expression) -> tuple[str, list[exp.Expression]]:
    """The column and the values of ``a IN (...)``, however a database writes it back: ``a = ANY (ARRAY[...])`` or
    ``a = 'x' OR a = 'y'``. No values when the condition is another one."""
    condition = _bare(condition)
    column = _bare(condition.this) if isinstance(condition.this, exp.Expression) else None
    if isinstance(condition, exp.Or):
        parts = [_listed_values(part) for part in condition.flatten() if not isinstance(_bare(part), exp.Is)]
        names = {name for name, _ in parts}
        if len(names) == 1 and all(values for _, values in parts):
            return names.pop(), [value for _, values in parts for value in values]
    elif isinstance(column, exp.Column):
        if isinstance(condition, exp.In):
            return key_of(column.name), condition.expressions
        if isinstance(condition, exp.EQ):
            value = _bare(condition.expression)
            listed = _bare(value.this) if isinstance(value, exp.Any) else None
            return key_of(column.name), listed.expressions if isinstance(listed, exp.Array) else [value]
    return "", []


def _limits(condition: exp.Expression) -> tuple[str, list[tuple[str, str, bool]]] | None:
    """The column a condition limits, and the limits as ``("min" or "max", number, whether it is excluded)``."""
    condition = _bare(condition)
    if isinstance(condition, exp.Between):
        column, limits = condition.this, [("min", condition.args["low"], False), ("max", condition.args["high"], False)]
    elif isinstance(condition, (exp.GT, exp.GTE, exp.LT, exp.LTE)):
        column, value = condition.this, condition.expression
        bound = "min" if isinstance(condition, (exp.GT, exp.GTE)) else "max"
        if not isinstance(_bare(column), exp.Column):  # 0 < price
            column, value, bound = value, column, {"min": "max", "max": "min"}[bound]
        limits = [(bound, value, isinstance(condition, (exp.GT, exp.LT)))]
    else:
        return None
    column = _bare(column)
    numbers = [(bound, _literal(value), strict) for bound, value, strict in limits]
    if not isinstance(column, exp.Column) or not all(_is_number(number) for _, number, _ in numbers):
        return None
    return key_of(column.name), numbers


def _is_number(text: str | None) -> bool:
    try:
        return text is not None and float(text) not in (float("inf"), float("-inf"))
    except ValueError:
        return False


# -- comments --------------------------------------------------------------------------------------------------


def _metadata(description: str) -> Metadata | None:
    return Metadata(description=description) if description else None


def _description(table: Table) -> Metadata | None:
    """The comment of the table, and below it those of its columns: a diagram shows descriptions of classes only."""
    lines = [table.comment, *(f"{column.name}: {column.comment}" for column in table.columns.values()
                              if column.comment)]
    return _metadata("\n".join(line for line in lines if line))
