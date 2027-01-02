"""Does the FastAPI backend follow the model change of a modify run?

Deterministic, no LLM (#659). After Phase 2 of a modify run whose class model
changed, the generated backend's ``sql_alchemy.py`` (ORM classes) and
``pydantic_classes.py`` (``<Class>Create`` schemas) are parsed with ``ast`` and
checked against the changed attributes only:

* a removed (or renamed-away) attribute still defined on its class;
* an added (or renamed-to) attribute missing;
* a changed primitive type still declared as the OLD type;
* a changed optionality the code still contradicts (ORM: now optional but
  NOT NULL; schema: now optional but required, or now required but Optional).

Only unambiguous findings: non-primitive types, relationships, primary keys
and inherited definitions are not judged. Classes missing from a file are
logged; an app without these files (another stack) returns ``None`` so the
caller can report the check as not run. Findings start with
``model conformance:`` and are Phase 3 blockers.

The other direction, ``model_drift``: what the ORM code (and, for optionality,
the ``Create`` schemas) has that the model lacks, recorded in every recipe (G38,
#648), not a finding.
"""

from __future__ import annotations

import ast
import logging
import os
import re

from besser.utilities.workspace_fs import read_plain_text, walk_plain
from besser.spec_driven_agent.model_serializer import association_ends, multiplicity_label
from besser.spec_driven_agent.planning.model_change import match_classes
from besser.spec_driven_agent.state.checkpoint import _SNAPSHOT_DIR

_ORM_FILE = "sql_alchemy.py"
_SCHEMA_FILE = "pydantic_classes.py"
_SKIP_DIRS = {"node_modules", ".git", "__pycache__", _SNAPSHOT_DIR, ".venv", "venv"}

# Python annotation / SQLAlchemy column type -> B-UML primitive type.
_ANNOTATION_TYPES = {
    "str": "str", "int": "int", "float": "float", "bool": "bool",
    "date": "date", "dt_date": "date", "datetime": "datetime", "dt_datetime": "datetime",
    "time": "time", "dt_time": "time", "timedelta": "timedelta", "dt_timedelta": "timedelta",
}
_COLUMN_TYPES = {
    "String": "str", "Text": "str", "Unicode": "str", "UnicodeText": "str", "VARCHAR": "str",
    "Integer": "int", "BigInteger": "int", "SmallInteger": "int",
    "Float": "float", "Double": "float", "Boolean": "bool",
    "Date": "date", "DateTime": "datetime", "Time": "time", "Interval": "timedelta",
}
_COLUMN_CALLS = {"mapped_column", "Column", "column_property"}
_SERVER_OWNED = {"id", "createdat", "updatedat"}

logger = logging.getLogger(__name__)


def _name(node) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        return _name(node.func)
    if isinstance(node, ast.Subscript):
        return _name(node.value)
    return None


def _bare(name: str | None) -> str | None:
    """``Mapped_`` / ``Optional_`` / ``Integer_`` are the generator's aliases."""
    return name[:-1] if name and name.endswith("_") and len(name) > 1 else name


def _column_type(node) -> str | None:
    """B-UML type a column type expression names, read through ``.with_variant(...)``."""
    while isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "with_variant":
        node = node.func.value
    return _COLUMN_TYPES.get(_bare(_name(node)) or "")


def _parsed(node):
    """A string annotation (``Mapped["Optional[str]"]``) as the expression it names."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            return ast.parse(node.value, mode="eval").body
        except SyntaxError:
            return node
    return node


def _unwrap_optional(node) -> tuple[object, bool]:
    """``(inner annotation, is optional)`` for ``Optional[X]``, ``Union[X, None]``, ``X | None``."""
    node = _parsed(node)
    if isinstance(node, ast.Subscript) and _bare(_name(node.value)) == "Optional":
        return node.slice, True
    if isinstance(node, ast.Subscript) and _bare(_name(node.value)) == "Union":
        items = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        rest = [i for i in items if not (isinstance(i, ast.Constant) and i.value is None)]
        if len(rest) == 1 and len(rest) < len(items):
            return rest[0], True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        for keep, drop in ((node.left, node.right), (node.right, node.left)):
            if isinstance(drop, ast.Constant) and drop.value is None:
                return keep, True
    return node, False


class _Field:
    def __init__(self, annotation, value):
        self.annotation = annotation
        self.value = value

    @property
    def is_relationship(self) -> bool:
        return isinstance(self.value, ast.Call) and _name(self.value.func) == "relationship"

    def mapped_annotation(self):
        """The annotation inside ``Mapped[...]``, or ``None`` without one."""
        node = _parsed(self.annotation)
        if isinstance(node, ast.Subscript) and _bare(_name(node.value)) == "Mapped":
            return node.slice
        return None

    def column_call(self):
        call = self.value
        if isinstance(call, ast.Call) and _bare(_name(call.func)) in _COLUMN_CALLS:
            return call
        return None

    @property
    def column_name(self) -> str | None:
        """The name a column call gives its column (``mapped_column("metadata", Text)``), else None."""
        call = self.column_call()
        first = call.args[0] if call is not None and call.args else None
        return first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else None

    def column_type_arg(self):
        """The column call's type argument: its first positional one after an explicit column name."""
        call = self.column_call()
        args = call.args[1:] if self.column_name is not None else call.args if call is not None else []
        return args[0] if args else None

    def _keyword(self, name: str):
        call = self.column_call()
        return next((k.value for k in (call.keywords if call is not None else ())
                     if k.arg == name), None)

    @property
    def is_primary_key(self) -> bool:
        return self._keyword("primary_key") is not None

    @property
    def has_default(self) -> bool:
        """A column's ``default`` / ``server_default`` (not ``None``), or a schema field's default value
        (``Field(...)`` without a default is required)."""
        call = self.column_call()
        if call is not None:
            return any(not (isinstance(value, ast.Constant) and value.value is None)
                       for value in (self._keyword("default"), self._keyword("server_default")) if value is not None)
        if isinstance(self.value, ast.Call) and _bare(_name(self.value.func)) == "Field":
            first = self.value.args[0] if self.value.args else None
            return (any(k.arg in ("default", "default_factory") for k in self.value.keywords)
                    or (first is not None and not (isinstance(first, ast.Constant) and first.value is Ellipsis)))
        return self.value is not None

    @property
    def is_not_null(self) -> bool:
        """SQLAlchemy's rule: an explicit ``nullable`` decides, else a
        ``Mapped[X]`` annotation without Optional; a bare ``Column()`` or
        ``mapped_column()`` is nullable."""
        nullable = self._keyword("nullable")
        if isinstance(nullable, ast.Constant) and isinstance(nullable.value, bool):
            return not nullable.value
        annotation = self.mapped_annotation()
        return annotation is not None and not _unwrap_optional(annotation)[1]


class _Module:
    """Classes of one parsed file: their fields, methods and base class names."""

    def __init__(self, tree: ast.Module):
        self.fields: dict[str, dict[str, _Field]] = {}
        self.methods: dict[str, set[str]] = {}
        self.bases: dict[str, list[str]] = {}
        self.outside: dict[str, set[str]] = {}  # ``Class.attr = ...`` at module level
        self.outside_fields: dict[str, dict[str, _Field]] = {}  # the same, with their values
        # Per class, an explicit column name -> the attribute mapping it (``metadata_ =
        # mapped_column("metadata", ...)``: the generator suffixes a name SQLAlchemy reserves).
        self.column_names: dict[str, dict[str, str]] = {}
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                fields, methods = {}, set()
                for item in node.body:
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        fields[item.target.id] = _Field(item.annotation, item.value)
                    elif (isinstance(item, ast.Assign) and len(item.targets) == 1
                          and isinstance(item.targets[0], ast.Name)):
                        fields[item.targets[0].id] = _Field(None, item.value)
                    elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        methods.add(item.name)
                self.fields[node.name] = fields
                self.column_names[node.name] = {
                    field.column_name: name for name, field in fields.items()
                    if field.column_name not in (None, name) and field.column_name not in fields}
                self.methods[node.name] = methods
                self.bases[node.name] = [b for b in (_name(base) for base in node.bases) if b]
            targets = (node.targets if isinstance(node, ast.Assign)
                       else [node.target] if isinstance(node, ast.AnnAssign) else [])
            for target in targets:
                if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
                    self.outside.setdefault(target.value.id, set()).add(target.attr)
                    field = _Field(getattr(node, "annotation", None), node.value)
                    self.outside_fields.setdefault(target.value.id, {})[target.attr] = field
                    if field.column_name not in (None, target.attr):
                        self.column_names.setdefault(target.value.id, {}).setdefault(field.column_name, target.attr)

    def lineage(self, cls: str) -> list[str]:
        """``cls`` and its ancestors defined in this file."""
        seen, todo = [], [cls]
        while todo:
            name = todo.pop(0)
            if name in self.fields and name not in seen:
                seen.append(name)
                todo.extend(self.bases.get(name, []))
        return seen

    def defines(self, cls: str, attr: str) -> bool:
        """``attr`` reachable on ``cls`` in any form: field, method, inherited, set outside, or a
        column of that name mapped under another attribute name."""
        return any(attr in self.fields[c] or attr in self.methods[c] or attr in self.outside.get(c, ())
                   or attr in self.column_names.get(c, {}) for c in self.lineage(cls))

    def field(self, cls: str, attr: str) -> _Field | None:
        """The field of ``cls`` named ``attr``, or the one mapping a column named ``attr``."""
        fields = self.fields[cls]
        return fields.get(attr) or fields.get(self.column_names.get(cls, {}).get(attr, ""))

    def model_name(self, cls: str, attr: str) -> str:
        """The name the model gives the field ``attr`` of ``cls``: its explicit column name, if any."""
        field = self.fields[cls].get(attr)
        name = field.column_name if field is not None else None
        return name if name is not None and self.column_names.get(cls, {}).get(name) == attr else attr


def _parse(path: str, workspace: str) -> _Module | None:
    text = read_plain_text(path, root=workspace)
    if text is None:
        return None
    try:
        return _Module(ast.parse(text))
    except SyntaxError:
        return None  # the syntax check reports it


def _declaration(field: _Field) -> dict:
    """What a field declares, whatever way it is written: its type, optionality, default and call arguments."""
    column, inner = field.column_call(), field.mapped_annotation()
    inner, optional = _unwrap_optional(field.annotation if inner is None else inner)
    type_arg = field.column_type_arg()
    declared = {
        "optional": not field.is_not_null if column is not None else optional,
        "type": _ANNOTATION_TYPES.get(_bare(_name(inner)) or "") or (inner is not None and ast.unparse(inner)),
        "column": _column_type(type_arg) if type_arg is not None else None,
    }
    if isinstance(field.value, ast.Call):
        declared.update({k.arg: ast.unparse(k.value) for k in field.value.keywords if k.arg != "nullable"})
    elif field.value is not None:
        declared["default"] = ast.unparse(field.value)
    return declared


def follows_change(old: str, new: str, current: str) -> bool | None:
    """Whether the classes of ``current`` have the fields as the change from ``old`` to ``new`` left them.

    The three are one generated Python file: two outputs of the generator, and the app's. A field that
    is only a relationship may have another name in the app. None when the change touches no field."""
    def fields(module: _Module) -> dict:
        return {(cls, name): field for group in (module.fields, module.outside_fields)
                for cls, members in group.items() for name, field in members.items()}

    try:
        before, after, now = (fields(_Module(ast.parse(text))) for text in (old, new, current))
    except SyntaxError:
        return None
    changed = False
    for key in before.keys() | after.keys():
        was, wanted = (_declaration(side[key]) if key in side else None for side in (before, after))
        if was == wanted:
            continue
        changed = True
        if wanted is None:
            if key in now:
                return False
        elif key not in now:
            if was is not None or not after[key].is_relationship:
                return False
        elif was is not None:
            has = _declaration(now[key])
            if any(has.get(part) != wanted.get(part) for part in was.keys() | wanted.keys()
                   if was.get(part) != wanted.get(part)):
                return False
    return True if changed else None


def _files(workspace: str, name: str) -> list[str]:
    found = []
    for root, dirs, files in walk_plain(workspace):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        if name in files:
            found.append(os.path.join(root, name))
    return sorted(found)


def _end_names(summary: dict) -> dict[str, set[str]]:
    """Association end names per owning class (``Owner.end[..]``)."""
    out: dict[str, set[str]] = {}
    for entry in (summary.get("associations") or {}).values():
        for owner, end in re.findall(r"(\w+)\.(\w+)\[", str(entry.get("ends", ""))):
            out.setdefault(owner, set()).add(end)
    return out


def _attribute_checks(base: dict, new: dict):
    """Yield ``(class, rule, attribute, old entry, new entry, detail)`` per changed attribute.

    Rules: ``removed`` (old entry, detail = new name when renamed), ``added``,
    ``type`` and ``optional``. Only classes present in both models.
    """
    old_c, new_c = base.get("classes") or {}, new.get("classes") or {}
    ends = _end_names(new)
    for old_cls, cls, pairs in match_classes(old_c, new_c):
        before = old_c[old_cls].get("attributes") or {}
        after = new_c[cls].get("attributes") or {}
        renamed = {o: n for o, n in pairs if o != n}
        kept = {n for o, n in pairs if o == n}
        in_use = set(after) | ends.get(cls, set())
        for name in sorted(set(before) - {o for o, _ in pairs} | set(renamed)):
            if name not in in_use:
                yield cls, "removed", name, before[name], None, renamed.get(name)
        for name in sorted(set(after) - kept):
            yield cls, "added", name, None, after[name], None
        for old, cur in pairs:
            b, a = before[old], after[cur]
            if b.get("type") != a.get("type") and b.get("type") and a.get("type"):
                yield cls, "type", cur, b, a, None
            if "optional" in b and "optional" in a and b["optional"] != a["optional"]:
                yield cls, "optional", cur, b, a, None


def _orm_findings(module: _Module, rel: str, checks, missing: set) -> list[str]:
    issues = []
    for cls, rule, attr, old, new, renamed in checks:
        if cls not in module.fields:
            missing.add(f"{cls} in {rel}")
            continue
        field = module.field(cls, attr)
        if rule == "removed":
            # The generator's own surrogate key, not the user's attribute.
            surrogate = attr.lower() == "id" and field is not None and field.is_primary_key
            if field is not None and not field.is_relationship and not surrogate:
                how = f"renamed to {cls}.{renamed}" if renamed else "removed"
                issues.append(
                    f"model conformance: {cls}.{attr} was {how} in the class diagram, but "
                    f"{rel} still defines {attr} on {cls}. Update the database model, the API "
                    "schemas and the UI to the current model.")
        elif rule == "added":
            if not module.defines(cls, attr):
                issues.append(
                    f"model conformance: {cls}.{attr} was added to the class diagram, but {rel} "
                    f"does not define it on {cls}. Add the column, then the API schemas and the UI.")
        elif field is not None and not field.is_relationship:
            call = field.column_call()
            if rule == "type":
                was, now = old["type"], new["type"]
                if was not in _COLUMN_TYPES.values() or now not in _COLUMN_TYPES.values():
                    continue
                inner = field.mapped_annotation()
                inner = _unwrap_optional(inner)[0] if inner is not None else None
                declared = _ANNOTATION_TYPES.get(_bare(_name(inner)) or "")
                type_arg = field.column_type_arg()
                column = _column_type(type_arg) if type_arg is not None else None
                if was in (declared, column):
                    issues.append(
                        f"model conformance: {cls}.{attr} changed type {was} -> {now} in the "
                        f"class diagram, but {rel} still declares it as {was} on {cls}.")
            elif (rule == "optional" and new["optional"] and call is not None
                  and not field.is_primary_key and field.is_not_null):
                issues.append(
                    f"model conformance: {cls}.{attr} is now optional in the class diagram, "
                    f"but {rel} still declares it NOT NULL on {cls} (use Optional and "
                    "nullable=True).")
    return issues


def _schema_findings(module: _Module, rel: str, checks, missing: set) -> list[str]:
    issues = []
    for cls, rule, attr, old, new, renamed in checks:
        schema = f"{cls}Create"
        if schema not in module.fields:
            missing.add(f"{schema} in {rel}")
            continue
        field = module.fields[schema].get(attr)
        if rule == "removed":
            if field is not None:
                how = f"renamed to {cls}.{renamed}" if renamed else "removed"
                issues.append(
                    f"model conformance: {cls}.{attr} was {how} in the class diagram, but "
                    f"{rel} still has the field {attr} in {schema}.")
        elif rule == "added":
            server_owned = new.get("derived") or attr.lower().replace("_", "") in _SERVER_OWNED
            if not server_owned and not module.defines(schema, attr):
                issues.append(
                    f"model conformance: {cls}.{attr} was added to the class diagram, but "
                    f"{rel} has no field {attr} in {schema}, so the API cannot set it.")
        elif field is not None and field.annotation is not None and not new.get("derived"):
            inner, optional = _unwrap_optional(field.annotation)
            if rule == "type":
                was, now = old["type"], new["type"]
                if (was in _COLUMN_TYPES.values() and now in _COLUMN_TYPES.values()
                        and _ANNOTATION_TYPES.get(_name(inner) or "") == was):
                    issues.append(
                        f"model conformance: {cls}.{attr} changed type {was} -> {now} in the "
                        f"class diagram, but {rel} still declares it as {was} in {schema}.")
            elif rule == "optional":
                if new["optional"] and not optional and field.value is None:
                    issues.append(
                        f"model conformance: {cls}.{attr} is now optional in the class diagram, "
                        f"but {rel} still requires it in {schema}.")
                elif not new["optional"] and optional:
                    issues.append(
                        f"model conformance: {cls}.{attr} is now required in the class diagram, "
                        f"but {rel} still declares it Optional in {schema}.")
    return issues


def _class_rename_findings(module: _Module, rel: str, renames, schema: bool) -> list[str]:
    """A renamed class whose code still carries only the old name."""
    suffix = "Create" if schema else ""
    return [
        f"model conformance: class {old} was renamed to {new} in the class diagram, but "
        f"{rel} still defines {old}{suffix}, not {new}{suffix}."
        for old, new in renames
        if f"{new}{suffix}" not in module.fields and f"{old}{suffix}" in module.fields
    ]


_ENUM_BASES = {"Enum", "IntEnum", "StrEnum"}


def _foreign_key(field: _Field) -> bool:
    call = field.column_call()
    return call is not None and any(_bare(_name(arg)) == "ForeignKey" for arg in call.args)


def _discriminator(fields: dict[str, _Field]) -> str | None:
    """The column ``__mapper_args__`` names as ``polymorphic_on`` (the generator's ``type_spec``)."""
    args = fields.get("__mapper_args__")
    if args is None or not isinstance(args.value, ast.Dict):
        return None
    for key, value in zip(args.value.keys, args.value.values):
        if isinstance(key, ast.Constant) and key.value == "polymorphic_on" and isinstance(value, ast.Constant):
            return value.value
    return None


def _code_model(module: _Module) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """``(mapped classes with their columns, enumerations with their literals)`` of an ORM file.

    A column is a ``Mapped`` or column field of the class itself, not a relationship, a foreign
    key, the surrogate ``id`` key or the polymorphic discriminator."""
    declarative = {c for c, bases in module.bases.items() if "DeclarativeBase" in bases}
    classes, enumerations = {}, {}
    for cls, fields in module.fields.items():
        if any(_bare(base) in _ENUM_BASES for base in module.bases[cls]):
            enumerations[cls] = {name for name in fields if not name.startswith("_")}
            continue
        mapped = "__tablename__" in fields or any(
            declarative & set(module.bases[c]) for c in module.lineage(cls))
        if cls in declarative or not mapped:
            continue
        skip = {"id", _discriminator(fields)}
        classes[cls] = {
            name for name, field in fields.items()
            if not name.startswith("_") and name not in skip and not field.is_relationship
            and not _foreign_key(field)
            and (field.column_call() is not None or field.mapped_annotation() is not None)}
    return classes, enumerations


def _links(module: _Module, cls: str) -> set[str]:
    """The association ends the ORM code gives ``cls``: its relationships, in the class body or set at
    module level (where the generator writes them), and its foreign-key columns (``<end>_id``, read
    as ``<end>``), not the joined-table key ``id``."""
    links = {name for name, field in {**module.fields[cls], **module.outside_fields.get(cls, {})}.items()
             if field.is_relationship}
    links |= {name[:-3] if name.endswith("_id") else name for name, field in module.fields[cls].items()
              if name != "id" and _foreign_key(field)}
    return links


def _model_ends(domain_model) -> dict[str, set[str]]:
    """The association ends each class of ``domain_model`` may carry in the generated ORM code: those it
    and its parents reach, an association class's own (its association's ends), and the generator's
    ``<association class>s`` collection on each class an association class links. An end Python cannot
    name as the model does counts under both names (``from`` and ``from_``)."""
    from besser.BUML.metamodel.structural import AssociationClass
    from besser.generators.python_names import link_rows_names, python_safe_model

    safe_model, model_names = python_safe_model(domain_model)
    if model_names:
        renamed = _model_ends(safe_model)
        given = {name: {model_names.get(end, end) for end in class_ends} for name, class_ends in renamed.items()}
        return {name: class_ends | given[name] for name, class_ends in renamed.items()}
    link_rows = link_rows_names(domain_model)
    ends = {cls.name: {end.name for end in cls.all_association_ends()} for cls in domain_model.get_classes()}
    for cls in domain_model.get_classes():
        if isinstance(cls, AssociationClass):
            ends[cls.name] |= {end.name for end in cls.association.ends}
            for end in cls.association.ends:
                ends.setdefault(end.type.name, set()).add(link_rows[cls.name, end.name])
    return ends


def _without_default(attribute) -> bool:
    """Required as the generators read it, and not a timestamp the server stamps: not optional, no default."""
    return (not attribute.is_optional and attribute.default_value is None
            and attribute.name.lower().replace("_", "") not in _SERVER_OWNED)


def _optionality_drift(module: _Module, cls: str, model_cls) -> set[str]:
    """``Class.attribute (optional)`` or ``(required)`` of each column of ``cls`` whose nullability the
    model's attribute contradicts, or that has a default where the attribute is required without one.
    The generator makes a column nullable exactly when the attribute is optional and defaults it only
    to the model's default, except an identifier, a derived attribute and a server-owned timestamp, so
    those, relationships, foreign keys and ``column_property`` are not judged."""
    own = {a.name: a for a in model_cls.attributes if not (a.is_id or a.is_derived)}
    found = set()
    for name, field in module.fields[cls].items():
        attribute, call = own.get(name) or own.get(module.model_name(cls, name)), field.column_call()
        if (attribute is None or field.is_relationship or _foreign_key(field) or field.is_primary_key
                or (call is None and field.mapped_annotation() is None)
                or (call is not None and _bare(_name(call.func)) == "column_property")):
            continue
        nullable = not field.is_not_null
        if nullable != bool(attribute.is_optional):
            found.add(f"{cls}.{attribute.name} ({'optional' if nullable else 'required'})")
        elif _without_default(attribute) and call is not None and field.has_default:
            found.add(f"{cls}.{attribute.name} (optional)")
    return found


def _schema_optionality_drift(module: _Module, model_cls, ends: set[str]) -> set[str]:
    """The same for the fields of ``<Class>Create`` (and an association class's ``<Class>LinkCreate``)
    in ``pydantic_classes.py``: one ``Optional`` or with a default where the attribute is required
    without a default is ``(optional)``; one required where the attribute is optional, ``(required)``.
    Not judged: an identifier, a derived attribute, a server-owned field, an attribute with a default
    and one named like an association end of the class (``ends``: the generator's field is the end's)."""
    own = {a.name: a for a in model_cls.attributes if not (a.is_id or a.is_derived) and a.default_value is None
           and a.name.lower().replace("_", "") not in _SERVER_OWNED and a.name not in ends}
    found = set()
    for schema in (f"{model_cls.name}Create", f"{model_cls.name}LinkCreate"):
        for name, field in module.fields.get(schema, {}).items():
            attribute = own.get(name)
            if attribute is None or field.annotation is None:
                continue
            optional = _unwrap_optional(field.annotation)[1] or field.has_default
            if optional != bool(attribute.is_optional):
                found.add(f"{model_cls.name}.{name} ({'optional' if optional else 'required'})")
    return found


def model_drift(workspace: str, domain_model) -> dict | None:
    """What the app's ORM code (``sql_alchemy.py``) has that ``domain_model`` lacks, by element:
    ``classes``, ``attributes`` (``Class.attribute``, also a column named after an association end),
    ``enumerations``, ``literals`` (``Enumeration.LITERAL``), ``associations`` (``Class.end``: a relationship or foreign key of a
    class of the model that names no association end of it) and ``optionality`` (``Class.attribute
    (optional)`` or ``(required)``: a column whose nullability the attribute contradicts, a default on a
    column or a ``Create`` schema field (``pydantic_classes.py``) of an attribute required without one,
    or a schema field whose optionality the attribute contradicts), each sorted.
    A regeneration from the model would drop or change them. Not compared: an end's multiplicity
    (:func:`links_drawn_otherwise`) and navigability, a derived flag (no ORM column shows it) and anything outside ``sql_alchemy.py`` but
    the schemas' optionality.
    ``None`` when the workspace has no readable ORM file (another stack), so nothing was compared.
    """
    model_classes = {c.name: c for c in domain_model.get_classes()}
    model_enums = {e.name: {lit.name for lit in e.literals} for e in domain_model.get_enumerations()}
    model_ends = _model_ends(domain_model)
    drift = {"classes": set(), "attributes": set(), "enumerations": set(), "literals": set(),
             "associations": set(), "optionality": set()}
    checked = False
    for path in _files(workspace, _ORM_FILE):
        module = _parse(path, workspace)
        if module is None:
            continue
        checked = True
        classes, enumerations = _code_model(module)
        for cls, columns in classes.items():
            if cls not in model_classes:
                drift["classes"].add(cls)
                continue
            # A column named after an association end is a value where the model has a link: drift too.
            known = {a.name for a in model_classes[cls].all_attributes()}
            # A column mapped under another attribute name (``metadata_ = mapped_column("metadata")``)
            # answers to either name.
            drift["attributes"].update(f"{cls}.{name}" for name in columns
                                       if name not in known and module.model_name(cls, name) not in known)
            drift["associations"].update(f"{cls}.{name}" for name in _links(module, cls) - model_ends[cls])
            drift["optionality"] |= _optionality_drift(module, cls, model_classes[cls])
        for enum, literals in enumerations.items():
            if enum not in model_enums:
                drift["enumerations"].add(enum)
            else:
                drift["literals"].update(f"{enum}.{name}" for name in literals - model_enums[enum])
    if checked:
        for path in _files(workspace, _SCHEMA_FILE):
            module = _parse(path, workspace)
            for model_cls in model_classes.values() if module is not None else ():
                drift["optionality"] |= _schema_optionality_drift(module, model_cls, model_ends[model_cls.name])
    return {key: sorted(names) for key, names in drift.items()} if checked else None


def model_elements_not_in_code(workspace: str, domain_model) -> dict | None:
    """What ``domain_model`` has that the app's ORM code (``sql_alchemy.py``) no longer has, by
    element: ``classes``, ``attributes`` (``Class.attribute``, of a class the code has) and
    ``associations`` (by name, between classes the code has, when no end of it is reachable in the
    code from the class at its other end as a relationship or foreign key), each sorted. ``None`` as for :func:`model_drift`."""
    from besser.generators.python_names import python_safe_model

    modules = [module for module in map(lambda path: _parse(path, workspace), _files(workspace, _ORM_FILE))
               if module is not None]
    if not modules:
        return None

    def defines(cls: str, attr: str) -> bool:
        return any(cls in module.fields and module.defines(cls, attr) for module in modules)

    def links(cls: str, end: str) -> bool:
        """A relationship or foreign key for ``end``: a plain column of that name is a value, not the link."""
        return any({end, in_python.get(end)} & _links(module, c) for module in modules for c in module.lineage(cls))

    # The name of a member Python cannot name as the model does (from: from_).
    in_python = {name: python_name for python_name, name in python_safe_model(domain_model)[1].items()}
    in_code = {cls for module in modules for cls in module.fields}
    missing = {"classes": set(), "attributes": set(), "associations": set()}
    for cls in domain_model.get_classes():
        if cls.name not in in_code:
            missing["classes"].add(cls.name)
            continue
        missing["attributes"].update(f"{cls.name}.{attr.name}" for attr in cls.attributes
                                     if not defines(cls.name, attr.name))
    for association in domain_model.associations:
        ends = list(association.ends)
        if len(ends) != 2 or not all(end.type.name in in_code for end in ends):
            continue
        # Each end is reached from the class at the other end: as a relationship or its key column.
        if not any(links(other.type.name, end.name) for end, other in (ends, ends[::-1])):
            missing["associations"].add(association.name)
    return {key: sorted(names) for key, names in missing.items()}


_COLLECTIONS = {"List", "list", "Set", "set", "Sequence", "Collection"}


def _holds_many(field: _Field) -> bool | None:
    """Whether a relationship is a collection; None when its annotation does not say."""
    for keyword in field.value.keywords:
        if keyword.arg == "uselist" and isinstance(keyword.value, ast.Constant):
            return bool(keyword.value.value)
    inner = field.mapped_annotation()
    if inner is None:
        return None
    return _bare(_name(_unwrap_optional(inner)[0])) in _COLLECTIONS


def _relationship_target(field: _Field) -> str | None:
    target = field.value.args[0] if field.value.args else None
    return target.value if isinstance(target, ast.Constant) and isinstance(target.value, str) else _name(target)


def links_drawn_otherwise(workspace: str, domain_model) -> list[tuple[str, str]]:
    """``(association, what differs)`` of each binary association of which the app's ORM code
    (``sql_alchemy.py``) holds one record at an end drawn with several, or several at one drawn with one.

    An end the code no longer has is compared with the relationship written in its place: the only one
    of that class to the same target that no end of the model names (``Topic.course`` for a drawn
    ``Topic.courses``). An end that cannot be read is not judged."""
    from besser.generators.python_names import python_safe_model

    in_python = {name: python_name for python_name, name in python_safe_model(domain_model)[1].items()}
    ends_of = _model_ends(domain_model)
    found: dict[str, list[str]] = {}
    for module in filter(None, (_parse(path, workspace) for path in _files(workspace, _ORM_FILE))):
        relationships = {cls: {name: field for name, field in {**fields, **module.outside_fields.get(cls, {})}.items()
                               if field.is_relationship} for cls, fields in module.fields.items()}
        for association in sorted(domain_model.associations, key=lambda a: a.name):
            for holder, end in association_ends(association) if len(association.ends) == 2 else ():
                names = {end.name, in_python.get(end.name, end.name)}
                field = next((relationships[cls][name] for cls in module.lineage(holder) for name in names
                              if name in relationships[cls]), None)
                if field is None:
                    others = [other for name, other in relationships.get(holder, {}).items()
                              if name not in ends_of[holder] and _relationship_target(other) == end.type.name]
                    field = others[0] if len(others) == 1 else None
                many = _holds_many(field) if field is not None else None
                if many is not None and many != (end.multiplicity.max > 1):
                    found.setdefault(association.name, []).append(
                        f"it gives each {holder} {'several' if end.multiplicity.max > 1 else 'at most one'} "
                        f"{end.type.name} ({end.name}, {multiplicity_label(end.multiplicity)}), and the app's code "
                        f"{'several' if many else 'only one'}")
    return [(name, "; ".join(differences)) for name, differences in found.items()]


def model_conformance_issues(workspace: str, base: dict, new: dict) -> list[str] | None:
    """Findings for the attribute changes between two ``model_summary`` dicts.

    Empty when no attribute changed; ``None`` when the workspace has neither
    file (another stack), so nothing was checked.
    """
    checks = list(_attribute_checks(base, new))
    renames = [(o, n) for o, n, _ in match_classes(base.get("classes") or {},
                                                  new.get("classes") or {}) if o != n]
    if not checks and not renames:
        return []
    issues, missing, found = [], set(), False
    for name, findings in ((_ORM_FILE, _orm_findings), (_SCHEMA_FILE, _schema_findings)):
        for path in _files(workspace, name):
            found = True
            module = _parse(path, workspace)
            if module is not None:
                rel = os.path.relpath(path, workspace).replace("\\", "/")
                issues.extend(_class_rename_findings(module, rel, renames, name == _SCHEMA_FILE))
                issues.extend(findings(module, rel, checks, missing))
    if missing:
        logger.warning("Model conformance: not checked, class not found: %s",
                       ", ".join(sorted(missing)))
    return issues if found else None
