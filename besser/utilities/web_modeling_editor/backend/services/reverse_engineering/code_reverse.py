"""Read an existing code repository: its stack, and a domain model from its data classes.

Used when someone opens a GitHub repo BESSER did not create. The model is a
proposal the user accepts or edits on the canvas, so this reads only what code
states plainly and never runs it: Python sources are parsed with ``ast``.

Recognised data classes, in order of preference (the first kind found wins,
because API schemas usually restate the ORM models):

- SQLAlchemy models (``Column(...)`` / ``mapped_column(...)`` / ``Mapped[...]``),
- Django models (``models.Model`` subclasses),
- Pydantic models and dataclasses.

Foreign keys, ``relationship(...)`` and secondary tables become associations,
named after the code's own relationships; ``enum.Enum`` classes become
enumerations. Import aliases (``Integer as Integer_``) are resolved first, since
BESSER's own generators write them. A class counts as a model when its bases
lead to a model base anywhere in the repo, and the fields of abstract bases and
mixins move into the classes that extend them. A text's maximum length is kept
(``String(80)``, ``CharField(max_length=80)``, ``Field(max_length=80)``), but not
the 255 that BESSER's generators write for a text without one. So are the digits of
a number (``Numeric(10, 2)``, ``DecimalField(max_digits=10, decimal_places=2)``). A key the database
or the server assigns is no attribute: the generated code has its own ``id``. What
the model has no place for is named in ``CodeAnalysis.left_out``. Stacks other than
Python are reported but contribute no model.
"""

import ast
import json
import logging
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from typing import Optional

from besser.BUML.metamodel.structural import (
    BinaryAssociation,
    BooleanType,
    Class,
    DateTimeType,
    DateType,
    DomainModel,
    Enumeration,
    EnumerationLiteral,
    FloatType,
    Generalization,
    IntegerType,
    Multiplicity,
    Property,
    StringType,
    TimeType,
    UNLIMITED_MAX_MULTIPLICITY,
    fits_decimal,
)

from besser.BUML.notations.unique_rule import unique_rule
from besser.generators.default_literals import python_default

logger = logging.getLogger(__name__)

_SKIPPED_DIRS = {
    "node_modules", ".git", "__pycache__", "venv", ".venv", "env", "dist", "build", "site-packages",
    "migrations", "tests", "test", "buml", ".agent-trace",
}
# Bounds so a large repository cannot stall the import.
_MAX_PY_FILES = 2000
_MAX_FILE_BYTES = 512 * 1024

_TYPE_BY_NAME = {
    "int": IntegerType, "integer": IntegerType, "biginteger": IntegerType, "smallinteger": IntegerType,
    "integerfield": IntegerType, "bigintegerfield": IntegerType, "smallintegerfield": IntegerType,
    "positiveintegerfield": IntegerType, "positivesmallintegerfield": IntegerType,
    "positivebigintegerfield": IntegerType, "smallautofield": IntegerType, "autofield": IntegerType,
    "bigautofield": IntegerType,
    "float": FloatType, "numeric": FloatType, "decimal": FloatType, "floatfield": FloatType,
    "decimalfield": FloatType, "real": FloatType,
    "bool": BooleanType, "boolean": BooleanType, "booleanfield": BooleanType,
    "date": DateType, "datefield": DateType,
    "datetime": DateTimeType, "datetimefield": DateTimeType, "timestamp": DateTimeType,
    "time": TimeType, "timefield": TimeType,
}

# The column and field types whose length is that of a text (a Django TextField's is only its form's).
_ORM_TEXT_TYPES = {"String", "Unicode", "VARCHAR", "NVARCHAR", "CHAR", "NCHAR"}
# The column types with a precision and a scale; ``_Decimal`` is that of BESSER's own code.
_ORM_DECIMAL_TYPES = {"Numeric", "NUMERIC", "DECIMAL", "_Decimal"}
_DJANGO_TEXT_FIELDS = {"CharField", "SlugField", "EmailField", "URLField"}
# The types a text is the right reading of, in lower case; another without a type of the model is named as such.
_TEXTS = {"str", "text", "unicodetext", "clob", "textfield", "emailstr",
          *(name.lower() for name in _ORM_TEXT_TYPES | _DJANGO_TEXT_FIELDS)}
_SCHEMA_LENGTH_CALLS = {"Field", "constr", "StringConstraints"}
# What BESSER's Django fields and SQLAlchemy keys get, as they need a length, when the model has none.
_DEFAULT_LENGTH = 255

_ORM_FIELD_CALLS = {"Column", "mapped_column"}
_ROUTE_DECORATORS = {"get", "post", "put", "patch", "delete", "route", "websocket"}
# The generated backend stamps these itself.
_STAMPED = {"createdat", "updatedat"}
_LISTED = 8  # the elements a message of what was left out names before "and N more"

# What the code states and the model has no place for.
_CHECKS = "check constraints were left out"
_UNIQUE_TOGETHER = "unique constraints over several columns were left out"
_UNIQUE_ALONE = "unique columns were left out, OCL cannot read the name of the column or its class"
_KEY_LISTS = "links to a class the code does not name were read as lists of keys"
_SAME_NAME = "classes were left out, another class of the same name was read"
_NO_FIELDS = "classes without fields of their own were left out"
_DEFAULTS = "defaults that are computed, not a value, were left out"
_LONG_DEFAULTS = "defaults with more digits than their attribute were left out"
_CASCADES = "deletes that cascade to other objects were left out"
_AS_TEXT = "types the model does not have became text"
_FORMATS = "validators, formats and numbers of decimals were left out"
_KEYS = "keys the server assigns were left out, the generated code has its own 'id'"
_METHODS = "properties and methods were left out"
_ROUTES = "routes were left out"
_VALUES = "the values of enumeration literals were left out"
_UNREAD = "files that cannot be read were left out"

_ENUM_BASES = {"Enum", "IntEnum", "StrEnum", "enum.Enum", "enum.IntEnum", "enum.StrEnum",
               "TextChoices", "IntegerChoices", "models.TextChoices", "models.IntegerChoices"}
_DJANGO_RELATIONS = {"ForeignKey", "OneToOneField", "ManyToManyField"}
_DJANGO_BASES = {"models.Model", "Model", "AbstractBaseUser", "AbstractUser"}
_SCHEMA_BASES = {"BaseModel", "SQLModel"}
# The types that hold several values, and those the model has none for.
_LISTS = {"List", "list", "Sequence", "Set", "set", "FrozenSet", "frozenset"}
_NO_LISTS = {"Dict", "dict", "Mapping", "MutableMapping", "DefaultDict", "defaultdict", "OrderedDict", "Tuple", "tuple"}
# What BESSER's Pydantic classes write after a list of keys: its name need not tell the class it refers to.
_KEY_LIST_MARK = "# N:M Relationship"
# A schema field holding a list of these is a list of keys (``authors: List[int]``), named after the class.
_KEY_TYPES = {"int", "UUID"}
# Fields Django's auth base classes declare for their subclasses.
_DJANGO_AUTH_FIELDS = {
    "AbstractBaseUser": (("password", "CharField"), ("last_login", "DateTimeField")),
    "AbstractUser": (("username", "CharField"), ("first_name", "CharField"), ("last_name", "CharField"),
                     ("email", "EmailField"), ("password", "CharField"), ("last_login", "DateTimeField"),
                     ("date_joined", "DateTimeField")),
}

SCHEMA_MODEL_SOURCE = "Pydantic models and dataclasses"


@dataclass
class CodeAnalysis:
    """What the repository holds, as shown to the user before they accept the model."""
    stack: list[str] = field(default_factory=list)
    model_source: Optional[str] = None  # "SQLAlchemy models", "Django models", ...
    source_files: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    ai: bool = False  # True when an LLM proposed the model (ai_reverse), not this exact reader
    # Relationships read from the code that the model could not take, as "Source -> Target".
    skipped_relationships: list[str] = field(default_factory=list)
    # What the exact reader read and the model has no place for, a message per kind.
    left_out: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "stack": self.stack, "model_source": self.model_source,
            "source_files": self.source_files, "entities": self.entities, "ai": self.ai,
            "skipped_relationships": self.skipped_relationships, "left_out": self.left_out,
        }


@dataclass
class _Field:
    name: str
    type_name: str
    is_id: bool = False
    optional: bool = False
    target: Optional[str] = None  # class or table this field refers to
    many: bool = False
    one: bool = False  # one-to-one: at most one object on the other end
    back: Optional[str] = None  # the code's name for the other end (Django ``related_name``)
    max_length: Optional[int] = None  # of a text
    digits: Optional[tuple[int, int]] = None  # the precision and scale of a number
    default: Optional[ast.expr] = None
    unique: bool = False
    numbered: bool = False  # a key the database assigns, when it is an integer
    cascades: bool = False  # deleted with the object it refers to
    checked: bool = False  # by a validator, or the format its type has (EmailField)
    items: tuple[int, int] = (0, UNLIMITED_MAX_MULTIPLICITY)  # the fewest and the most values of a list
    around: Optional[str] = None  # what the model has no type for and holds the field's type: ``Dict``, a list of lists
    is_column: bool = False  # of a table: a list in it holds values, not the keys of other objects
    many_to_many: bool = False  # a list of keys that BESSER's own code marks as one end of a link


@dataclass
class _Entity:
    name: str
    table: Optional[str]
    fields: list[_Field]
    source: str
    bases: tuple = ()
    abstract: bool = False  # Django ``Meta.abstract``, a SQLAlchemy mixin or ``__abstract__``
    left_out: list = field(default_factory=list)  # (kind, what) of the class itself


@dataclass
class _Relation:
    """``owner.name = relationship(target, ...)``: names one end of an association."""
    owner: str
    name: str
    target: str
    foreign_keys: frozenset = frozenset()  # "Owner.column"
    secondary: Optional[str] = None
    other: Optional[str] = None  # the name of the other end: ``back_populates`` or ``backref``
    to_one: bool = False  # ``remote_side``: the end a self link's key refers to
    cascades: bool = False  # deleting the owner deletes the targets
    whole: bool = False  # ... which cannot be without it: "all, delete-orphan"


@dataclass
class _Module:
    """What the repo's Python files declare besides their data classes."""
    enums: dict = field(default_factory=dict)  # name -> literal names
    relations: list = field(default_factory=list)
    secondaries: dict = field(default_factory=dict)  # variable -> referenced tables
    bases: dict = field(default_factory=dict)  # class name -> base names
    fk_helpers: set = field(default_factory=set)  # functions returning a foreign-key Column
    routes: list = field(default_factory=list)  # "POST /rooms"
    values: list = field(default_factory=list)  # "Priority.LOW" of LOW = "low"


def analyze_repository(root: str) -> tuple[CodeAnalysis, Optional[DomainModel]]:
    """The stack of the repo at ``root`` and a domain model of its data classes (None when there are none)."""
    analysis = CodeAnalysis(stack=_detect_stack(root))
    candidates: dict[str, list[_Entity]] = {"sqlalchemy": [], "django": [], "schema": []}
    module = _Module()
    # Two passes: base classes and column helpers are often declared in another file.
    trees = []
    unread: dict[str, list[str]] = {}  # why -> the files, with the line
    for path in _python_files(root, unread):
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                text = fh.read()
            tree = ast.parse(text, filename=path)
        except (SyntaxError, ValueError) as exc:
            line = f":{exc.lineno}" if getattr(exc, "lineno", None) else ""
            unread.setdefault(str(getattr(exc, "msg", exc)), []).append(f"{_shown(path, root)}{line}")
            continue
        tree = _Unalias(_import_aliases(tree)).visit(tree)
        _read_module(tree, module)
        trees.append((_shown(path, root), tree))
        if _KEY_LIST_MARK in text:
            lines = text.split("\n")
            for node in ast.walk(tree):
                if isinstance(node, ast.AnnAssign):
                    node.marked = _KEY_LIST_MARK in lines[node.end_lineno - 1]
    if unread:  # all of them, not _listed: each can hold classes that the model misses
        named = "; ".join(f"{', '.join(files)} ({why})" for why, files in unread.items())
        analysis.left_out.append(f"{_UNREAD}: {named}")
        logger.warning("%s", analysis.left_out[0])
    for rel, tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                kind, entity = _read_class(node, rel, module)
                if entity is not None:
                    candidates.setdefault(kind, []).append(entity)
    unplaced = _place_without_fields(candidates.pop("without fields", []), candidates)

    for kind, label in (("sqlalchemy", "SQLAlchemy models"), ("django", "Django models"),
                        ("schema", SCHEMA_MODEL_SOURCE)):
        read = _dedupe(candidates[kind])
        entities = _with_inherited_fields(read)
        if entities:
            analysis.model_source = label
            analysis.source_files = sorted({e.source for e in entities})
            left_out: dict[str, list[str]] = {}
            for what, where in (entry for entity in read for entry in entity.left_out):
                left_out.setdefault(what, []).append(where)
            model = _build_model(entities, module, left_out)
            for what, where in ((_VALUES, module.values), (_ROUTES, module.routes)):
                if where:
                    left_out[what] = where
            # All of them, not _listed: each is a class the model misses.
            kept = {id(e) for e in read}
            for what, missing in ((_SAME_NAME, [e for e in candidates[kind] if id(e) not in kept]),
                                  (_NO_FIELDS, unplaced.get(kind, []))):
                if missing:
                    analysis.left_out.append(f"{what}: " + ", ".join(f"{e.name} ({e.source})" for e in missing))
            analysis.left_out += [f"{what}: {_listed(where)}" for what, where in left_out.items()]
            if any(e.table and e.table != e.name.lower() for e in read):
                analysis.left_out.append("table names were left out: the generated code makes a new database")
            analysis.entities = sorted(c.name for c in model.get_classes())
            return analysis, model
    return analysis, None


def _listed(names: list[str]) -> str:
    more = f" and {len(names) - _LISTED} more" if len(names) > _LISTED else ""
    return ", ".join(names[:_LISTED]) + more


def _shown(path: str, root: str) -> str:
    return os.path.relpath(path, root).replace(os.sep, "/")


def _python_files(root: str, unread: dict[str, list[str]]):
    """The Python files of ``root`` to read; one that is too large is named in ``unread``."""
    count = 0
    for current, dirs, files in os.walk(root):
        # Sorted: os.walk follows the filesystem's order, and the cap must keep the same files everywhere.
        dirs[:] = sorted(d for d in dirs if d not in _SKIPPED_DIRS and not d.startswith("."))
        for name in sorted(files):
            path = os.path.join(current, name)
            if name.endswith(".py"):
                if os.path.getsize(path) > _MAX_FILE_BYTES:
                    unread.setdefault(f"larger than {_MAX_FILE_BYTES // 1024} KB", []).append(_shown(path, root))
                    continue
                count += 1
                if count > _MAX_PY_FILES:
                    logger.warning("Read only the first %d Python files of %s", _MAX_PY_FILES, root)
                    return
                yield path


def _detect_stack(root: str) -> list[str]:
    found: list[str] = []

    def add(name: str) -> None:
        if name not in found:
            found.append(name)

    for current, dirs, files in os.walk(root):
        # Sorted: os.walk follows the filesystem's order, which only Windows sorts.
        dirs[:] = sorted(d for d in dirs if d not in _SKIPPED_DIRS and not d.startswith("."))
        files.sort()
        depth =os.path.relpath(current, root).count(os.sep)
        if depth > 3:
            dirs[:] = []
        if "manage.py" in files:
            add("Django")
        if "pubspec.yaml" in files:
            add("Flutter")
        if "pom.xml" in files or "build.gradle" in files or "build.gradle.kts" in files:
            add("Java / Kotlin")
        if "go.mod" in files:
            add("Go")
        if "Cargo.toml" in files:
            add("Rust")
        if "package.json" in files:
            for framework in _js_frameworks(os.path.join(current, "package.json")):
                add(framework)
        for name in files:
            if name.endswith(".py") and depth <= 2:
                text = _head(os.path.join(current, name))
                if "FastAPI(" in text:
                    add("FastAPI")
                if "Flask(" in text:
                    add("Flask")
    return found


def _js_frameworks(package_json: str) -> list[str]:
    try:
        with open(package_json, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return []
    deps = {**(data.get("dependencies") or {}), **(data.get("devDependencies") or {})}
    labels = (("next", "Next.js"), ("react", "React"), ("vue", "Vue"), ("@angular/core", "Angular"),
              ("svelte", "Svelte"), ("express", "Express"))
    return [label for dep, label in labels if dep in deps]


def _head(path: str, size: int = 65536) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(size)
    except OSError:
        return ""


# --------------------------------------------------------------------------
# Reading one class
# --------------------------------------------------------------------------


def _base_names(node: ast.ClassDef) -> set[str]:
    names = set()
    for base in node.bases:
        if isinstance(base, ast.Name):
            names.add(base.id)
        elif isinstance(base, ast.Attribute):
            names.add(base.attr)
            if isinstance(base.value, ast.Name):
                names.add(f"{base.value.id}.{base.attr}")
    return names


def _simple_base_names(node: ast.ClassDef) -> tuple:
    """``(TimestampedModel, Model)`` for ``class X(TimestampedModel, models.Model)``, in order."""
    return tuple(b.id if isinstance(b, ast.Name) else b.attr for b in node.bases
                 if isinstance(b, (ast.Name, ast.Attribute)))


def _derives_from(bases: set[str], roots: set[str], module: _Module) -> bool:
    """True when one of ``bases``, or a class they extend anywhere in the repo, is in ``roots``."""
    seen, todo = set(), list(bases)
    while todo:
        base = todo.pop()
        if base in roots:
            return True
        if base not in seen:
            seen.add(base)
            todo.extend(module.bases.get(base, ()))
    return False


def _type_name(node) -> Optional[str]:
    """``Integer`` / ``db.Integer`` -> "Integer"."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _call_name(node) -> Optional[str]:
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute):
            return func.attr
    return None


def _kw(call: ast.Call, name: str):
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    return None


def _is_true(node) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _const_str(node) -> Optional[str]:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _length(node) -> Optional[int]:
    """A length written as a number."""
    value = node.value if isinstance(node, ast.Constant) else None
    return value if type(value) is int and value > 0 else None


def _digits(precision, scale) -> Optional[tuple[int, int]]:
    """A precision and a scale written as numbers that the model can have."""
    most, after = _length(precision), scale.value if isinstance(scale, ast.Constant) else None
    return (most, after) if most and type(after) is int and 0 <= after <= most else None


def _strings(node) -> list[str]:
    """The texts of a list or tuple of texts."""
    return [text for item in getattr(node, "elts", ()) if (text := _const_str(item))]


def _import_aliases(tree: ast.Module) -> dict[str, str]:
    """``from sqlalchemy import Integer as Integer_`` -> {"Integer_": "Integer"}."""
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.asname and alias.asname != alias.name:
                    aliases[alias.asname] = alias.name.split(".")[-1]
    return aliases


class _Unalias(ast.NodeTransformer):
    """Rewrites aliased names to the names they were imported as."""

    def __init__(self, aliases: dict[str, str]):
        self.aliases = aliases

    def visit_Name(self, node: ast.Name) -> ast.Name:
        if node.id in self.aliases:
            node.id = self.aliases[node.id]
        return node


def _read_module(tree: ast.Module, module: _Module) -> None:
    """Class bases, enums (also Django choices nested in a model), relationships declared outside
    their class, secondary (many-to-many) tables, and helpers such as ``reference_col('users')``
    that return a foreign-key column."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            module.bases[node.name] = _simple_base_names(node)
            if _base_names(node) & _ENUM_BASES:
                literals = [t.id for s in node.body if isinstance(s, ast.Assign)
                            for t in s.targets if isinstance(t, ast.Name) and not t.id.startswith("_")]
                if literals:
                    module.enums[node.name] = literals
                    module.values += [
                        f"{node.name}.{t.id}" for s in node.body if isinstance(s, ast.Assign) for t in s.targets
                        if isinstance(t, ast.Name) and t.id in literals and _const_str(s.value) not in (None, t.id)]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for call in node.decorator_list:
                path = _const_str(call.args[0]) if isinstance(call, ast.Call) and call.args else None
                if path is not None and isinstance(call.func, ast.Attribute) and call.func.attr in _ROUTE_DECORATORS:
                    module.routes.append(f"{'' if call.func.attr == 'route' else call.func.attr.upper()} {path}".strip())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and any(
                isinstance(s, ast.Return) and _call_name(s.value) in _ORM_FIELD_CALLS
                and any(_call_name(c) == "ForeignKey" for c in ast.walk(s.value))
                for s in ast.walk(node)):
            module.fk_helpers.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Attribute) \
                and isinstance(node.target.value, ast.Name):
            relation = _relation(node.target.value.id, node.target.attr, node.value, node.annotation)
            if relation is not None:
                module.relations.append(relation)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and _call_name(node.value) == "Table":
            tables = [(_const_str(c.args[0]) or "").split(".")[0] for col in node.value.args
                      if _call_name(col) == "Column" for c in col.args if _call_name(c) == "ForeignKey" and c.args]
            if len(tables) == 2 and all(tables):
                module.secondaries[node.targets[0].id] = tables


def _relation(owner: str, name: str, value, annotation=None) -> Optional[_Relation]:
    if not _is_relationship(value):
        return None
    if value.args:
        target = _const_str(value.args[0]) or _type_name(value.args[0])
    else:  # friends: Mapped[list["Friend"]] = relationship()
        target = _unwrap_annotation(annotation)[0]
    if not target:
        return None
    keys = _kw(value, "foreign_keys")
    columns = frozenset(
        f"{k.value.id}.{k.attr}" for k in (keys.elts if isinstance(keys, (ast.List, ast.Tuple)) else [keys])
        if isinstance(k, ast.Attribute) and isinstance(k.value, ast.Name)
    )
    secondary = _kw(value, "secondary")
    backref = _kw(value, "backref")
    if _call_name(backref) == "backref" and backref.args:
        backref = backref.args[0]  # backref('profile', uselist=False)
    cascade = {word.strip() for word in (_const_str(_kw(value, "cascade")) or "").split(",")}
    return _Relation(owner, name, target.split(".")[-1], columns,
                     secondary.id if isinstance(secondary, ast.Name) else _const_str(secondary),
                     _const_str(backref) or _const_str(_kw(value, "back_populates")),
                     to_one=_kw(value, "remote_side") is not None,
                     cascades=bool(cascade & {"all", "delete"}), whole="delete-orphan" in cascade)


def _is_abstract(node: ast.ClassDef) -> bool:
    """Django ``class Meta: abstract = True`` or SQLAlchemy ``__abstract__ = True``."""
    for statement in node.body:
        if isinstance(statement, ast.ClassDef) and statement.name == "Meta":
            if any(isinstance(s, ast.Assign) and any(getattr(t, "id", None) == "abstract" for t in s.targets)
                   and _is_true(s.value) for s in statement.body):
                return True
        elif isinstance(statement, ast.Assign) and any(getattr(t, "id", None) == "__abstract__"
                                                       for t in statement.targets):
            return _is_true(statement.value)
    return False


def _is_proxy(node: ast.ClassDef) -> bool:
    """Django ``class Meta: proxy = True``: another way to work with the table of its base, not a table."""
    return any(isinstance(meta, ast.ClassDef) and meta.name == "Meta" and any(
        isinstance(s, ast.Assign) and any(getattr(t, "id", None) == "proxy" for t in s.targets) and _is_true(s.value)
        for s in meta.body) for meta in node.body)


def _uniques(node: ast.ClassDef) -> list[list[str]]:
    """The column names of each unique constraint the class declares beside its columns."""
    found = []
    for part in ast.walk(node):
        if _call_name(part) == "UniqueConstraint":  # SQLAlchemy names columns, Django ``fields=[...]``
            found.append(_strings(_kw(part, "fields")) or [text for arg in part.args if (text := _const_str(arg))])
            if _kw(part, "condition") is not None:
                found[-1].append("on a condition")
        elif isinstance(part, ast.Assign) and any(getattr(t, "id", None) == "unique_together" for t in part.targets):
            found += [_strings(part.value)] if _strings(part.value) else \
                [_strings(item) for item in getattr(part.value, "elts", ())]
    return [names for names in found if names]


def _class_left_out(node: ast.ClassDef) -> list[tuple[str, str]]:
    """What the class states besides its fields, as ``(kind, what)``."""
    left_out = [(_UNIQUE_TOGETHER, f"{node.name} ({', '.join(names)})") for names in _uniques(node) if len(names) > 1]
    for call in ast.walk(node):
        if _call_name(call) == "CheckConstraint":
            said = (_const_str(call.args[0]) if call.args else None) or _const_str(_kw(call, "name"))
            left_out.append((_CHECKS, f"{node.name} ({said})" if said else node.name))
    left_out += [(_METHODS, f"{node.name}.{method.name}") for method in node.body
                 if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) and not method.name.startswith("__")]
    return left_out


def _read_class(node: ast.ClassDef, source: str, module: _Module) -> tuple[str, Optional[_Entity]]:
    bases = _base_names(node)
    is_django = _derives_from(bases, _DJANGO_BASES, module)
    decorators = {d.id if isinstance(d, ast.Name) else _call_name(d) for d in node.decorator_list}
    table = None
    orm_fields: list[_Field] = []
    annotated: list[_Field] = []
    django_fields: list[_Field] = []
    discriminator = None  # the column SQLAlchemy stores the subclass in, not domain data

    for statement in node.body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
            name, value = statement.targets[0].id, statement.value
            if name == "__tablename__":
                table = _const_str(value)
            elif name == "__mapper_args__" and isinstance(value, ast.Dict):
                on = next((v for k, v in zip(value.keys, value.values) if _const_str(k) == "polymorphic_on"), None)
                discriminator = _const_str(on) or (on.id if isinstance(on, ast.Name) else None)
            elif _call_name(value) in _ORM_FIELD_CALLS:
                orm_fields.append(_orm_field(name, value, None))
            elif _call_name(value) in module.fk_helpers and value.args and _const_str(value.args[0]):
                nullable = _kw(value, "nullable")
                orm_fields.append(_Field(name=name, type_name="int", target=_const_str(value.args[0]).split(".")[0],
                                         optional=isinstance(nullable, ast.Constant) and nullable.value is True))
            elif _is_relationship(value):
                relation = _relation(node.name, name, value)
                if relation is not None:
                    module.relations.append(relation)
            elif is_django and isinstance(value, ast.Call) and (
                    isinstance(value.func, ast.Attribute) or _call_name(value) == "_DecimalField"):
                django = _django_field(name, value, node.name)
                if django is not None:
                    django_fields.append(django)
        elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            name = statement.target.id
            if name.startswith("_") or name == "model_config":
                continue
            if statement.value is not None and _call_name(statement.value) in _ORM_FIELD_CALLS:
                orm_fields.append(_orm_field(name, statement.value, statement.annotation))
            elif _is_relationship(statement.value):
                relation = _relation(node.name, name, statement.value, statement.annotation)
                if relation is not None:
                    module.relations.append(relation)
            elif _is_mapped(statement.annotation):
                # SQLAlchemy 2.0: a bare ``year: Mapped[int]`` is a column too.
                orm_fields.append(_annotated_field(name, statement.annotation))
            else:
                annotated.append(_annotated_field(name, statement.annotation, statement.value))
                annotated[-1].many_to_many = getattr(statement, "marked", False)

    own_bases = _simple_base_names(node)
    left_out = _class_left_out(node)
    alone = {names[0] for names in _uniques(node) if len(names) == 1}
    for f in (*orm_fields, *django_fields):
        f.unique = f.unique or f.name in alone
        f.one = f.one or (f.unique and f.target is not None)
    orm_fields = [f for f in orm_fields if f.name != discriminator]
    if orm_fields:
        # A class with columns but no table that others extend is a mixin (``SurrogatePK``).
        return "sqlalchemy", _Entity(node.name, table, orm_fields, source, own_bases,
                                     _is_abstract(node) or table is None, left_out)
    if is_django:
        for base in own_bases:
            django_fields += [_Field(name=n, type_name=t) for n, t in _DJANGO_AUTH_FIELDS.get(base, ())]
    if django_fields and is_django:
        return "django", _Entity(node.name, None, django_fields, source, own_bases, _is_abstract(node), left_out)
    if annotated and (_derives_from(bases, _SCHEMA_BASES, module) or "dataclass" in decorators):
        for f in annotated:
            # The number an object is known by, as in a table: the generated code has its own.
            f.is_id = f.numbered = f.name == "id" and f.type_name == "int" and not f.many and not f.around
        return "schema", _Entity(node.name, None, annotated, source, own_bases, left_out=left_out)
    if annotated or _is_proxy(node):
        return "schema", None
    return "without fields", _Entity(node.name, table, [], source, own_bases, _is_abstract(node), left_out)


def _is_mapped(annotation) -> bool:
    """``Mapped[...]`` or ``orm.Mapped[...]``."""
    if not isinstance(annotation, ast.Subscript):
        return False
    outer = annotation.value
    return (outer.id if isinstance(outer, ast.Name) else getattr(outer, "attr", "")) == "Mapped"


def _is_relationship(value) -> bool:
    return _call_name(value) in {"relationship", "Relationship"}


def _orm_field(name: str, call: ast.Call, annotation) -> _Field:
    type_name, target, max_length, cascades = "str", None, None, False
    digits, states_digits = None, False
    held = _annotated_field(name, annotation)  # a list: Mapped[list[str]] = mapped_column(JSON)
    is_id = _is_true(_kw(call, "primary_key"))
    increment = _kw(call, "autoincrement")
    numbered = _is_true(increment) or (increment is None and name.lower().endswith(("id", "pk")))
    unique = _is_true(_kw(call, "unique"))
    for arg in call.args:
        while _call_name(arg) == "with_variant" and isinstance(arg.func, ast.Attribute):
            arg = arg.func.value  # String(80).with_variant(Text(), "mysql")
        if _call_name(arg) == "ForeignKey" and arg.args:
            ref = _const_str(arg.args[0]) or ""
            target = ref.split(".")[0] or None
            cascades = (_const_str(_kw(arg, "ondelete")) or "").upper() == "CASCADE"
        elif _call_name(arg) in ("Identity", "Sequence"):
            numbered = True
        elif _type_name(arg):
            type_name = _type_name(arg)  # Integer, db.Integer
        elif _call_name(arg) == "Enum" and arg.args and isinstance(arg.args[0], ast.Name):
            type_name = arg.args[0].id  # Enum(Priority)
        elif isinstance(arg, ast.Call) and _type_name(arg.func):
            type_name = _type_name(arg.func)  # String(80), db.String(80)
            if held.many and any(_call_name(part) == "_Several" for part in ast.walk(arg)) \
                    and not _is_true(_kw(call, "nullable")):
                held.items = (1, held.items[1])  # BESSER's own column of several values: at least one of them
            if type_name in _ORM_TEXT_TYPES:
                max_length = _length(arg.args[0] if arg.args else _kw(arg, "length"))
                if (is_id or unique) and max_length == _DEFAULT_LENGTH:
                    max_length = None
            if type_name in _ORM_DECIMAL_TYPES:
                precision, scale = [*arg.args, None, None][:2]
                precision, scale = precision or _kw(arg, "precision"), scale or _kw(arg, "scale")
                states_digits = precision is not None
                digits = _digits(precision, scale or ast.Constant(0))  # NUMERIC(5) has none after the point
    nullable = _kw(call, "nullable")
    if annotation is not None:
        # Typed mapping: the annotation decides (Mapped[Optional[int]] is nullable)
        # unless the column names a precise type (Integer, Date, Enum(...)).
        inner, optional = _unwrap_annotation(annotation)
        if inner and type_name.lower() not in _TYPE_BY_NAME and not target:
            type_name = inner
    else:
        # A bare Column is nullable unless it is the primary key.
        optional = not is_id
    if isinstance(nullable, ast.Constant) and isinstance(nullable.value, bool):
        optional = nullable.value
    return _Field(name=name, type_name=type_name, is_id=is_id, optional=optional and not is_id, target=target,
                  max_length=max_length, default=_kw(call, "default") or _kw(call, "server_default"), unique=unique,
                  numbered=numbered, cascades=cascades, many=held.many, items=held.items, around=held.around,
                  is_column=True, digits=digits, checked=states_digits and digits is None)


def _django_field(name: str, call: ast.Call, owner: str) -> Optional[_Field]:
    kind = call.func.attr if isinstance(call.func, ast.Attribute) else "DecimalField"  # _DecimalField of BESSER's code
    if not kind or not kind.endswith("Field") and kind not in _DJANGO_RELATIONS:
        return None
    optional = _is_true(_kw(call, "null")) or _is_true(_kw(call, "blank"))
    if kind in _DJANGO_RELATIONS:
        ref = call.args[0] if call.args else _kw(call, "to")
        target = ref.id if isinstance(ref, ast.Name) else (_const_str(ref) or "").split(".")[-1] or None
        return _Field(name=name, type_name=kind, optional=optional, target=owner if target == "self" else target,
                      many=kind == "ManyToManyField", one=kind == "OneToOneField",
                      back=_const_str(_kw(call, "related_name")), unique=_is_true(_kw(call, "unique")),
                      cascades=_type_name(_kw(call, "on_delete")) == "CASCADE")
    max_length = _length(_kw(call, "max_length")) if kind in _DJANGO_TEXT_FIELDS else None
    digits = _digits(_kw(call, "max_digits"), _kw(call, "decimal_places")) if kind == "DecimalField" else None
    choices = _kw(call, "choices")
    if isinstance(choices, ast.Attribute) and choices.attr == "choices" and isinstance(choices.value, ast.Name):
        kind = choices.value.id  # choices=Genre.choices: the field holds a Genre
    return _Field(name=name, type_name=kind, is_id=_is_true(_kw(call, "primary_key")), optional=optional,
                  max_length=None if max_length == _DEFAULT_LENGTH else max_length,
                  default=_kw(call, "default") or _kw(call, "auto_now") or _kw(call, "auto_now_add"),
                  unique=_is_true(_kw(call, "unique")), numbered=kind.endswith("AutoField"),
                  digits=digits, checked=kind in {"EmailField", "URLField"} or kind == "DecimalField" and digits is None
                  or _kw(call, "validators") is not None)


def _layers(annotation) -> Iterator[Optional[ast.expr]]:
    """``annotation`` and the types inside it, from the outside in: ``Optional[list[Room]]``, ``list[Room]``, ``Room``;
    of ``Room | None``, ``Room``. One written in quotes, wherever it is, counts as what it states."""
    node = annotation
    while True:
        while _const_str(node) is not None:
            try:
                node = ast.parse(node.value.strip(), mode="eval").body
            except (SyntaxError, ValueError):
                break
        yield node
        if isinstance(node, ast.Subscript):
            node = node.slice.elts[0] if isinstance(node.slice, ast.Tuple) and node.slice.elts else node.slice
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):  # int | None
            node = node.left
        else:
            return


def _outer_name(node) -> str:
    """``List`` of ``List[Room]`` and ``typing.List[Room]``; empty for a type that holds no other."""
    return (_type_name(node.value) or "") if isinstance(node, ast.Subscript) else ""


def _unwrap_annotation(annotation) -> tuple[Optional[str], bool]:
    """``Mapped[Optional[int]]`` -> ("int", True); ``List[Room]`` -> ("Room", False)."""
    *around, node = _layers(annotation)
    optional = any(isinstance(layer, ast.BinOp) or _outer_name(layer) == "Optional" for layer in around)
    return _type_name(node) or _const_str(node), optional


def _is_list(node) -> bool:
    """``list[str]``, and ``tuple[str, ...]``: a tuple of any length."""
    parts = getattr(node.slice, "elts", []) if isinstance(node, ast.Subscript) else []
    return _outer_name(node) in _LISTS or _outer_name(node) in {"Tuple", "tuple"} and len(parts) == 2 \
        and isinstance(parts[1], ast.Constant) and parts[1].value is ...


def _is_empty_list(node) -> bool:
    """The default of a list without a value: ``[]``, ``list``, ``lambda: []``, the ``_empty_list`` of BESSER's code."""
    node = node.body if isinstance(node, ast.Lambda) else node
    return isinstance(node, (ast.List, ast.Tuple)) and not node.elts \
        or (_type_name(node) or _call_name(node)) in {"list", "set", "frozenset", "tuple", "_empty_list"}


def _annotated_field(name: str, annotation, value=None) -> _Field:
    layers = list(_layers(annotation))
    lists = [layer for layer in layers if _is_list(layer)]
    others = [_outer_name(layer) for layer in layers if _outer_name(layer) in _NO_LISTS and layer not in lists]
    type_name, optional = _unwrap_annotation(annotation)
    # ``= Field(max_length=80)``, ``Annotated[str, Field(max_length=80)]``, ``constr(max_length=80)``: around a list,
    # it is how many items it holds.
    calls = [call for part in (value, layers[0]) if part is not None
             for call in ast.walk(part) if _call_name(call) in _SCHEMA_LENGTH_CALLS]
    of_items = [call for call in calls if not lists or call in list(ast.walk(lists[0]))]

    def length(among: list[ast.Call], limit: str) -> Optional[int]:
        return next(filter(None, (_length(_kw(call, limit)) for call in among)), None)

    of_list = [call for call in calls if call not in of_items]
    stated = [(_kw(call, "max_digits"), _kw(call, "decimal_places")) for call in of_items]
    stated += [call.args for part in layers[:1] if part is not None for call in ast.walk(part)
               if _call_name(call) == "_fits_decimal" and len(call.args) == 2]  # what BESSER's Pydantic classes write
    stated = [pair for pair in stated if any(pair)]
    digits = next(filter(None, (_digits(*pair) for pair in stated)), None)
    most = min(length(of_list, "max_length") or UNLIMITED_MAX_MULTIPLICITY, UNLIMITED_MAX_MULTIPLICITY)
    return _Field(name=name, type_name=type_name or "str", optional=optional, many=bool(lists),
                  max_length=length(of_items, "max_length"), default=_schema_default(value),
                  digits=digits, checked=bool(stated) and digits is None,
                  items=(min(length(of_list, "min_length") or 0, most), most),
                  around=next(iter(others), _outer_name(lists[0]) if len(lists) > 1 else None))


def _schema_default(value) -> Optional[ast.expr]:
    """The default of ``= 3``, ``= Field(3)``, ``= Field(default=3)`` or ``= field(default_factory=list)``."""
    if _call_name(value) not in ("Field", "field"):
        return value
    default = _kw(value, "default") or _kw(value, "default_factory") or (value.args[0] if value.args else None)
    return None if isinstance(default, ast.Constant) and default.value is ... else default


def _default_value(node: ast.expr, kind):
    """The default ``node`` states for an attribute of type ``kind``; None when it is not a value."""
    if _call_name(node) in ("text", "Decimal") and node.args:  # server_default=text("0"), text("'EU'")
        sql = _const_str(node.args[0]) or ""
        value = sql[1:-1] if sql[:1] == "'" == sql[-1:] else None if kind is StringType else sql
    elif isinstance(node, ast.Attribute):  # Priority.LOW, Priority.LOW.value
        value = _type_name(node.value) if node.attr == "value" else node.attr
        return value if isinstance(kind, Enumeration) and value in {lit.name for lit in kind.literals} else None
    else:
        try:
            value = ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError):
            return None
    if isinstance(kind, Enumeration):
        return value if value in [lit.name for lit in kind.literals] else None
    if kind not in (StringType, IntegerType, FloatType, BooleanType) \
            or not isinstance(value, str if kind is StringType else (str, int, float)):
        return None
    try:
        return ast.literal_eval(python_default(value, kind.name))
    except ValueError:  # no value of the type, or a number without a literal, such as infinity
        return None


def _dedupe(entities: list[_Entity]) -> list[_Entity]:
    seen: dict[str, _Entity] = {}
    for entity in entities:
        if entity.name not in seen or len(entity.fields) > len(seen[entity.name].fields):
            seen[entity.name] = entity
    return list(seen.values())


def _place_without_fields(classes: list[_Entity], candidates: dict[str, list[_Entity]]) -> dict[str, list[_Entity]]:
    """Adds the classes that only have the fields of their bases to the tables among ``candidates``: ``class
    Status(Base, NamedMixin)``, ``class Genre(Named): pass``. Returns the others that extend a data class, by its kind.

    A base is the class of that name in the same file, else the only kind of data class that has the name."""
    declared = {(e.source, e.name) for found in (classes, *candidates.values()) for e in found}
    named: dict[str, list[tuple[str, _Entity]]] = {}  # the data classes of each name, with their kinds
    for kind, found in candidates.items():
        for e in found:
            named.setdefault(e.name, []).append((kind, e))
    others: dict[str, list[_Entity]] = {}
    count = -1
    while count != len(classes):  # a base can be such a class itself
        count, waiting, others = len(classes), classes, {}
        classes = []
        for entity in waiting:
            bases = [(kind, e) for name in entity.bases for kind, e in named.get(name, ())
                     if e.source == entity.source or (entity.source, name) not in declared]
            kinds = {kind for kind, _ in bases}
            if len(kinds) == 1 and kinds <= {"sqlalchemy", "django"}:
                kind = kinds.pop()
                # Without a table, and with no base that has one, it is a mixin of mixins.
                entity.abstract |= kind == "sqlalchemy" and not entity.table and all(e.abstract for _, e in bases)
                candidates[kind].append(entity)
                named.setdefault(entity.name, []).append((kind, entity))
                continue
            classes.append(entity)
            for kind in kinds or ({"sqlalchemy"} if entity.table else ()):
                others.setdefault(kind, []).append(entity)
    return others


def _with_inherited_fields(entities: list[_Entity]) -> list[_Entity]:
    """Abstract bases and mixins that other entities extend are dropped; their fields move into the subclasses."""
    by_name = {e.name: e for e in entities}
    parents = {b for e in entities for b in e.bases if b in by_name and by_name[b].abstract}

    def fields(entity: _Entity, seen: frozenset) -> list[_Field]:
        own = list(entity.fields)
        names = {f.name for f in own}
        for base in entity.bases:
            if base in parents and base not in seen:
                for inherited in fields(by_name[base], seen | {base}):
                    if inherited.name not in names:
                        own.append(inherited)
                        names.add(inherited.name)
        return own

    return [replace(e, fields=fields(e, frozenset({e.name}))) for e in entities if e.name not in parents]


# --------------------------------------------------------------------------
# Building the B-UML model
# --------------------------------------------------------------------------


def _build_model(entities: list[_Entity], module: _Module, left_out: dict[str, list[str]]) -> DomainModel:
    """The model of the classes; what of their fields it has no place for is added to ``left_out``."""
    classes = {e.name: Class(name=e.name) for e in entities}
    enums = {name: Enumeration(name=name, literals={EnumerationLiteral(name=lit) for lit in literals})
             for name, literals in module.enums.items() if name not in classes}
    by_table = {e.table: e.name for e in entities if e.table}
    by_lower = {name.lower(): name for name in classes}
    parents = {e.name: [b for b in e.bases if b in classes and b != e.name] for e in entities}
    generalizations = {Generalization(general=classes[p], specific=classes[child])
                       for child, ps in parents.items() for p in ps}

    def ancestors(name: str) -> set[str]:
        found, todo = set(), list(parents[name])
        while todo:
            parent = todo.pop()
            if parent not in found:
                found.add(parent)
                todo.extend(parents[parent])
        return found

    # One namespace per inheritance family: an end may not repeat a name anywhere in the hierarchy.
    family = {name: name for name in classes}
    for child, ps in parents.items():
        for parent in ps:
            family[_root(family, child)] = _root(family, parent)
    names_by_family: dict[str, set[str]] = {}
    # Names already taken on each class: an end may not repeat an attribute or another end.
    used = {name: names_by_family.setdefault(_root(family, name), set()) for name in classes}
    declared = {e.name: {f.name for f in e.fields} for e in entities}
    links: list[tuple[_Entity, _Field, str]] = []

    def resolve(target: Optional[str]) -> Optional[str]:
        if not target:
            return None
        return by_table.get(target) or by_lower.get(target.lower()) or by_lower.get(target.lower().rstrip("s"))

    def relation(owner: str, target: str, column: Optional[str] = None,
                 secondary: Optional[str] = None) -> Optional[_Relation]:
        """The ``relationship(...)`` on ``owner`` that reaches ``target`` over this link, when it is unambiguous."""
        options = [r for r in module.relations if r.owner == owner and resolve(r.target) == target]
        if secondary is not None:
            options = [r for r in options if r.secondary == secondary]
        elif column is not None:
            exact = [r for r in options if column in r.foreign_keys]
            options = exact or [r for r in options if not r.foreign_keys and not r.secondary]
        return options[0] if len(options) == 1 else None

    def names(there: Optional[_Relation], back_here: Optional[_Relation]) -> tuple[Optional[str], Optional[str]]:
        """Both ends' names from the relationships declared on either side (each can name the far one too)."""
        return ((there.name if there else None) or (back_here.other if back_here else None),
                (back_here.name if back_here else None) or (there.other if there else None))

    def unique(owner: str, name: str) -> str:
        candidate, n = name, 2
        while candidate in used[owner]:
            candidate, n = f"{name}{n}", n + 1
        used[owner].add(candidate)
        return candidate

    _pair_key_lists(entities, lambda f: f.type_name if f.type_name in classes else resolve(f.name.removesuffix("_ids")))
    unique_columns = []
    for entity in entities:
        owner = classes[entity.name]
        inherited = set().union(*(declared[a] for a in ancestors(entity.name)))
        own = []
        for f in entity.fields:
            target = resolve(f.target) or (resolve(f.type_name) if f.type_name in classes else None)
            if not target and f.many and not f.is_column and (f.type_name in _KEY_TYPES or f.many_to_many):
                target = resolve(f.name.removesuffix("_ids"))
            if f.name in inherited or (f.is_id and target in parents[entity.name]):
                continue  # declared by a parent, or the key joining a subclass table to its parent's
            if target and target in classes:
                links.append((entity, f, target))
                continue
            kind = StringType if f.around else \
                enums.get(f.type_name) or _TYPE_BY_NAME.get(f.type_name.lower(), StringType)
            if f.many_to_many:
                left_out.setdefault(_KEY_LISTS, []).append(f"{entity.name}.{f.name}")
            used[entity.name].add(f.name)
            own.append((f, kind))
        # A class has one id, so the columns of a composite primary key become its external ids.
        composite = sum(f.is_id for f in entity.fields) > 1
        for f, kind in own:
            default = None if f.default is None or f.is_id or f.many else _default_value(f.default, kind)
            computed = default is None and f.default is not None and not (
                isinstance(f.default, ast.Constant) and f.default.value is None
                or f.many and _is_empty_list(f.default))
            # ``_new_str_id``: BESSER's own code writes it for a text ``id`` of the model.
            if f.is_id and not composite and (f.numbered and kind is IntegerType
                                              or computed and _type_name(f.default) != "_new_str_id"):
                if f.name != "id" or kind is not IntegerType:
                    left_out.setdefault(_KEYS, []).append(f"{entity.name}.{f.name}")
                continue
            if kind is StringType and (f.around or f.type_name and f.type_name.lower() not in _TEXTS):
                left_out.setdefault(_AS_TEXT, []).append(f"{entity.name}.{f.name} ({f.around or f.type_name})")
            if f.checked:
                left_out.setdefault(_FORMATS, []).append(f"{entity.name}.{f.name}")
            if computed and not f.is_id and f.name.replace("_", "").lower() not in _STAMPED:
                left_out.setdefault(_DEFAULTS, []).append(f"{entity.name}.{f.name}")
            digits = f.digits if kind is FloatType and not f.around else None
            if digits and default is not None and not fits_decimal(default, *digits):
                left_out.setdefault(_LONG_DEFAULTS, []).append(f"{entity.name}.{f.name} ({default})")
                default = None
            least, most = f.items if f.many else (1, 1)
            attribute = Property(
                name=f.name, type=kind, owner=owner, is_id=f.is_id and not composite,
                is_external_id=f.is_id and composite,
                multiplicity=Multiplicity(0 if f.optional else least, most),
                max_length=f.max_length if kind is StringType and not f.around else None,
                default_value=default,
                **(dict(zip(("precision", "scale"), digits)) if digits else {}),
            )
            owner.add_attribute(attribute)
            if f.unique and not f.is_id:
                unique_columns.append((owner, attribute))

    def multiplicity(f: _Field) -> Multiplicity:
        return Multiplicity(0, UNLIMITED_MAX_MULTIPLICITY) if f.many else Multiplicity(0 if f.optional else 1, 1)

    # Schema classes state both sides of a link (``Library.books`` and ``Book.library``): pair the two
    # fields when each is the only one pointing back at the other's class.
    typed = [i for i, (_, f, _) in enumerate(links) if not f.target]
    facing = {i: [j for j in typed if j != i and links[j][0].name == links[i][2] and links[j][2] == links[i][0].name]
              for i in typed}
    partner = {i: js[0] for i, js in facing.items() if len(js) == 1 and facing[js[0]] == [i]}

    associations = []
    for i, (entity, f, target) in enumerate(links):
        source, column = entity.name, f"{entity.name}.{f.name}"
        if i in partner:
            if partner[i] > i:
                other = links[partner[i]][1]
                associations.append(BinaryAssociation(name=f"{source}_{f.name}", ends={
                    Property(name=unique(source, f.name), type=classes[target], multiplicity=multiplicity(f)),
                    Property(name=unique(target, other.name), type=classes[source], multiplicity=multiplicity(other)),
                }))
            continue
        if target == source:
            # A self link declares both ends on one class over the same key: ``mentor`` and ``mentees``.
            ends = [r for r in module.relations if r.owner == source and resolve(r.target) == source
                    and (column in r.foreign_keys or not r.foreign_keys and not r.secondary)]
            there = next((r for r in ends if r.name == f.name.removesuffix("_id")), None) \
                or next((r for r in ends if r.to_one), None)
            others = [r for r in ends if r is not there]
            back_here = others[0] if len(others) == 1 else None
        else:
            there, back_here = relation(source, target, column), relation(target, source, column)
        forward, back = names(there, back_here)
        # The parts of a whole go with it: ``comments = relationship(cascade="all, delete-orphan")``.
        whole = back_here is not None and back_here.whole and not f.many
        if not whole and (f.cascades or back_here is not None and back_here.cascades):
            left_out.setdefault(_CASCADES, []).append(column)
        forward = forward or f.name.removesuffix("_id") or target.lower()
        back = back or f.back or (source.lower() if f.one else f"{source.lower()}_set" if f.many
                                  else f"{source.lower()}s")
        associations.append(BinaryAssociation(name=f"{source}_{f.name}", ends={
            Property(name=unique(source, forward), type=classes[target], multiplicity=multiplicity(f),
                     is_composite=whole),
            Property(name=unique(target, back), type=classes[source],
                     multiplicity=Multiplicity(0, 1 if f.one else UNLIMITED_MAX_MULTIPLICITY)),
        }))
    for table_var, (left, right) in module.secondaries.items():
        a, b = resolve(left), resolve(right)
        if not (a and b):
            continue
        # A table joining a class to itself is a self many-to-many (followers).
        to_b, to_a = names(relation(a, b, secondary=table_var),
                           relation(b, a, secondary=table_var) if a != b else None)
        to_b, to_a = to_b or f"{b.lower()}s", to_a or f"{a.lower()}s"
        associations.append(BinaryAssociation(name=f"{a}_{b}", ends={
            Property(name=unique(a, to_b), type=classes[b], multiplicity=Multiplicity(0, UNLIMITED_MAX_MULTIPLICITY)),
            Property(name=unique(b, to_a), type=classes[a], multiplicity=Multiplicity(0, UNLIMITED_MAX_MULTIPLICITY)),
        }))

    model = DomainModel(name="ImportedModel", types=set(classes.values()) | set(enums.values()),
                        generalizations=generalizations)
    rules = [(unique_rule(model, owner, attribute), attribute) for owner, attribute in unique_columns]
    model.constraints = {rule for rule, _ in rules if rule is not None}
    unnamed = [f"{attribute.owner.name}.{attribute.name}" for rule, attribute in rules if rule is None]
    if unnamed:
        left_out[_UNIQUE_ALONE] = unnamed
    # Two links between the same classes (two association tables, two foreign
    # keys) share a default name; the second one gets a numbered name.
    taken: set[str] = set()
    for association in associations:
        name, n = association.name, 2
        while name in taken:
            name, n = f"{association.name}_{n}", n + 1
        if name != association.name:
            logger.info("Code reading: association %s renamed to %s, its name was taken", association.name, name)
            association.name = name
        taken.add(name)
        model.add_association(association)
    return model


def _pair_key_lists(entities: list[_Entity], named: Callable[[_Field], Optional[str]]) -> None:
    """Gives a key list whose name tells no class (``writtenBy: List[int]  # N:M Relationship``) the class at the other
    end, where only one is possible: both classes of a many-to-many write their end of it. ``named``: the class a name
    tells."""
    ends = [(entity.name, f, named(f)) for entity in entities for f in entity.fields if f.many_to_many]
    linked = {(owner, target) for owner, _, target in ends}
    unnamed = [(owner, f) for owner, f, target in ends if target is None]
    left = []
    for owner, f in unnamed:
        facing = [other for other, _, target in ends if target == owner and (owner, other) not in linked]
        if not facing:
            left.append((owner, f))
        elif len(facing) == 1 and [other for other, _ in unnamed].count(owner) == 1:
            f.type_name = facing[0]
    if len(left) == 2:
        (one, its), (other, others) = left
        its.type_name, others.type_name = other, one


def _root(family: dict[str, str], name: str) -> str:
    while family[name] != name:
        name = family[name]
    return name
