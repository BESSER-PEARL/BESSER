"""Names of a model that the generated Python cannot use as they are.

A model names its elements for people: an email has a ``from``, a school a class ``Class``, a survey an
answer ``None``. The generated backend must start and keep those names in its routes, its JSON and its
tables, so only the Python identifiers change, by one rule: a trailing underscore (``from_``), or more
while the name is taken.

- :func:`python_safe_model`: attributes and association ends, renamed in a copy of the model. The API
  reads them under the model's name (a Pydantic alias) and answers with it (``main_api.py``).
- :func:`router_modules`, :func:`join_table_names`, :func:`link_rows_names`: modules, join tables and the
  lists of link records, whose names derive from a class or an association.
- :func:`require_usable_names`: refuses the few names left, saying what to rename.

What the templates themselves define or import (``Depends``, ``query``) gives way to the model's classes
in ``template_names.py``.
"""

from __future__ import annotations

import copy
import keyword
import re
from collections.abc import Iterable

from besser.BUML.metamodel.structural import AssociationClass, Class, DomainModel, Enumeration, Property

#: Members of Pydantic's ``BaseModel`` a field cannot be named after (2.0 to 2.12).
PYDANTIC_RESERVED_NAMES = frozenset({
    "model_computed_fields", "model_config", "model_construct", "model_copy", "model_dump", "model_dump_json",
    "model_extra", "model_fields", "model_fields_set", "model_json_schema", "model_parametrized_name",
    "model_post_init", "model_rebuild", "model_validate", "model_validate_json", "model_validate_strings",
})
#: Variables of the generated ``/search/`` route, whose parameters are named after attributes.
_SEARCH_VARIABLES = frozenset({"database", "query"})
_SEARCHABLE_TYPES = frozenset({"str", "string", "int", "integer", "float", "bool", "boolean"})

#: Class and enumeration names the backend cannot work around: the generated modules import these from
#: each other, or the API shows them (the query parameters ``skip``, ``limit`` and ``detailed``).
_BACKEND_NAMES = frozenset({"router", "app", "engine", "relationship", "skip", "limit", "detailed"})
_PRIMITIVE_TYPES = frozenset({"int", "str", "float", "bool", "date", "datetime", "time", "timedelta"})
_CREATE_SUFFIXES = ("Create", "Update", "LinkCreate")


class UnusableNameError(ValueError):
    """A model name the generated backend cannot use; the message says what to rename."""


def _free(name: str, taken: Iterable[str]) -> str:
    """``name`` with a trailing underscore, or more while that name is taken."""
    candidate = name + "_"
    while candidate in taken:
        candidate += "_"
    return candidate


def attribute_type_names(model: DomainModel) -> set[str]:
    """The names of the types the model's attributes have."""
    return {attribute.type.name for cls in model.get_classes() for attribute in cls.attributes}


def annotated_type_names(model: DomainModel) -> set[str]:
    """``attribute_type_names``, and the types of the methods' parameters and results."""
    methods = [method for cls in model.get_classes() for method in cls.methods]
    types = [method.type for method in methods] + [param.type for method in methods for param in method.parameters]
    return attribute_type_names(model) | {type_.name for type_ in types if type_ is not None}


# ── attributes and association ends ────────────────────────────────────────


def python_safe_model(model: DomainModel, api: bool = True) -> tuple[DomainModel, dict[str, str]]:
    """``model`` with every attribute and association end named so that generated Python can use it.

    Args:
        model: The model; never modified.
        api: Also rename what only the API layer cannot use (Pydantic's own names, a leading underscore,
            the variables of the search route). False for ``sql_alchemy.py`` on its own.

    Returns:
        ``model`` itself and ``{}`` when every name is usable; otherwise a renamed copy, and
        ``{Python name: model name}`` for each renamed member and each key derived from a renamed end
        (``class__id``: ``class_id``).
    """
    renames = _member_renames(model, api)
    if not renames:
        return model, {}
    safe = copy.deepcopy(model)
    for cls in safe.get_classes():
        for attribute in cls.attributes:
            attribute.name = renames.get(attribute.name, attribute.name)
    ends = [end for association in safe.associations for end in association.ends]
    renamed_ends = {end.name for end in ends if end.name in renames}
    for end in ends:
        end.name = renames.get(end.name, end.name)
    _rename_in_code(safe, renames)
    model_names = {python_name: name for name, python_name in renames.items()}
    for name in renamed_ends:
        for suffix in ("_id", "_ids", "_links", "_count"):
            model_names[renames[name] + suffix] = name + suffix
    return safe, model_names


def _member_renames(model: DomainModel, api: bool) -> dict[str, str]:
    classes = model.get_classes()
    attributes = [attribute for cls in classes for attribute in cls.attributes]
    ends = [end for association in model.associations for end in association.ends]
    unusable = {member.name for member in [*attributes, *ends] if _is_unusable(member.name, api)}
    unusable |= {name for cls in classes for name in _hiding_an_enumeration(cls)}
    if api:
        unusable |= {attribute.name for attribute in attributes if _breaks_its_route(attribute)}
        # .insert().values(self=...) writes the row of a many-to-many association.
        unusable |= {end.name for end in ends if end.name == "self"
                     and all(other.multiplicity.max > 1 for other in end.owner.ends)}
    if not unusable:
        return {}
    taken = {member.name for member in [*attributes, *ends]} | {type_.name for type_ in model.types}
    taken |= {f"{end.name}_id" for end in ends} | {cls.name.lower() for cls in classes}
    renames = {}
    for name in sorted(unusable):
        # Pydantic keeps a name with a leading underscore out of the schema.
        renames[name] = _free(name.lstrip("_") or "field", taken)
        taken.add(renames[name])
    return renames


def _is_unusable(name: str, api: bool) -> bool:
    if keyword.iskeyword(name) or name.startswith("__"):
        return True
    return api and (name.startswith("_") or name in PYDANTIC_RESERVED_NAMES)


def _hiding_an_enumeration(cls: Class) -> set[str]:
    """Attributes of ``cls`` named like an enumeration that the class still needs once they are defined.

    In a class body ``status: Optional[status] = None`` leaves ``status`` set to None for the annotations
    after it, and Python binds the default before it reads the annotation of the attribute itself.
    """
    found = set()
    for attribute in cls.attributes:
        typed = {other for other in cls.attributes
                 if isinstance(other.type, Enumeration) and other.type.name == attribute.name}
        if typed - {attribute} or (typed and has_schema_default(attribute)):
            found.add(attribute.name)
    return found


def has_schema_default(attribute: Property) -> bool:
    """Whether the ``<Class>Create`` field of ``attribute`` is written with a default value."""
    return (attribute.is_optional and not attribute.is_id) or attribute.default_value is not None


def _breaks_its_route(attribute: Property) -> bool:
    """``Book(self=...)`` cannot be called, and a ``/search/`` parameter must not hide what the route uses."""
    if attribute.name == "self":
        return True
    if attribute.type.name not in _SEARCHABLE_TYPES:
        return False
    searched = {attribute.owner.name} | {cls.name for cls in attribute.owner.all_specializations()}
    return attribute.name in _SEARCH_VARIABLES | searched


def _rename_in_code(model: DomainModel, renames: dict[str, str]) -> None:
    """Follow the renames in the OCL constraints and method bodies: ``self.from`` reads ``self.from_``."""
    names = "|".join(re.escape(name) for name in sorted(renames, key=len, reverse=True))
    member = re.compile(rf"(?<=\.)({names})\b(?!\s*\()|(?<=isUnique\()({names})(?=\))")

    def renamed(text: str) -> str:
        return member.sub(lambda match: renames[match.group(0)], text)

    for constraint in model.constraints:
        constraint.expression = renamed(constraint.expression)
    for cls in model.get_classes():
        for method in cls.methods:
            if method.code:
                method.code = renamed(method.code)


# ── names derived from a class or an association ───────────────────────────


def router_modules(model: DomainModel) -> dict[str, str]:
    """The module in ``routers/`` of each class: its lower-case name, ``return_`` for a class ``Return``.

    The routes keep the class's name (``/return/``). A class also gives way to the ``<class>_methods``
    module of another one.
    """
    classes = sorted(model.get_classes(), key=lambda cls: cls.name)
    lowered = {cls.name.lower() for cls in classes}
    taken = {f"{cls.name.lower()}_methods" for cls in classes if cls.methods}
    modules = {}
    for cls in classes:
        name = cls.name.lower()
        if keyword.iskeyword(name) or name in taken:
            name = _free(name, taken | lowered)
        taken.add(name)
        modules[cls.name] = name
    return modules


#: Lower-case names the backend's modules define or import where they use a join table. A table variable
#: gives way to them; tests/generators/backend/test_boot_gate.py fails when one is missing.
_TABLE_VARIABLES_TAKEN = frozenset({
    "any", "association", "assoc", "bool", "conflict", "count", "current", "database", "detailed", "dict",
    "engine", "enum", "existing", "float", "getattr", "id", "int", "isinstance", "item", "item_data", "item_dict",
    "joinedload", "len", "limit", "link", "link_dict", "link_row", "link_target", "link_attrs", "list", "logger",
    "logging", "mapped_column", "missing", "os", "query", "related_dict", "related_obj", "relationship", "result",
    "router", "sa_inspect", "set", "setattr", "skip", "sorted", "str", "total", "get_db", "integrity_error_detail",
    "column_property", "create_engine", "response_data", "x",
})
_LOCAL_PREFIXES = ("db", "create", "bulk_create", "update", "delete", "bulk_delete", "get", "get_all", "get_count",
                   "get_paginated", "search", "deleted", "related", "existing", "new", "incoming", "add", "remove")
_LOCAL_SUFFIXES = ("data", "id", "ids", "list", "obj", "dict", "payload", "target", "links", "link_rows",
                   "delete_conflict")


def join_table_names(model: DomainModel) -> dict[str, tuple[str, str]]:
    """``(variable, table)`` of each association's join table, by association name.

    Both are the association's lower-case name. The variable gives way to Python's keywords and to what
    the generated modules define; the table to a class's table and to another join table.
    """
    lowered = {cls.name.lower() for cls in model.get_classes()}
    ends = {end.name for association in model.associations for end in association.ends}
    owners = "|".join(re.escape(name) for name in sorted(lowered | ends))
    local = re.compile(rf"(?:{'|'.join(_LOCAL_PREFIXES)})_(?:related_)?(?:{owners})(?:_\w+)?"
                       rf"|(?:{owners})_(?:{'|'.join(_LOCAL_SUFFIXES)})")
    taken = lowered | {type_.name for type_ in model.types}
    names = {}
    for association in sorted(model.associations, key=lambda association: association.name):
        lower = association.name.lower()
        table = _free(lower, taken) if lower in taken else lower
        variable = table
        if (keyword.iskeyword(variable) or variable.startswith("_") or variable in _TABLE_VARIABLES_TAKEN
                or local.fullmatch(variable)):
            variable = _free(variable.lstrip("_") or "table", taken | _TABLE_VARIABLES_TAKEN)
        names[association.name] = (variable, table)
        if all(end.multiplicity.max > 1 for end in association.ends):
            taken = taken | {table, variable}
    return names


def link_rows_names(model: DomainModel) -> dict[str, str]:
    """The attribute that lists the records of each association class on the classes it links.

    The lower-case name and an ``s`` (``sales``), unless that is a keyword (``A``: ``as``) or a linked
    class has a member of that name.
    """
    names = {}
    for cls in model.get_classes():
        if isinstance(cls, AssociationClass):
            members = {member.name for end in cls.association.ends for linked in (end.type, *end.type.all_parents())
                       for member in (*linked.attributes, *linked.association_ends())}
            name = f"{cls.name.lower()}s"
            names[cls.name] = _free(name, members) if keyword.iskeyword(name) or name in members else name
    return names


# ── names refused ──────────────────────────────────────────────────────────


def require_usable_names(model: DomainModel) -> None:
    """Refuse to generate a backend from ``model`` while it holds a name no generated code can work around.

    Raises:
        UnusableNameError: With every such name and what to rename, one per line.
    """
    problems = [*_unusable_type_names(model), *_unusable_literals(model), *_ends_named_id(model)]
    if problems:
        raise UnusableNameError("Cannot generate a backend that starts from this model:\n" + "\n".join(problems))


def _unusable_type_names(model: DomainModel) -> list[str]:
    problems = []
    types = {type_.name for type_ in model.types}
    # "int": the keys of the classes without an identifier.
    attribute_types = attribute_type_names(model) | {"int"}
    by_lower: dict[str, str] = {}
    for cls in sorted(model.get_classes(), key=lambda cls: cls.name):
        other = by_lower.setdefault(cls.name.lower(), cls.name)
        if other != cls.name:
            problems.append(f"Classes '{other}' and '{cls.name}' differ only in case: both would be the route "
                            f"/{cls.name.lower()}/ and the table '{cls.name.lower()}'. Rename one of them.")
        for suffix in _CREATE_SUFFIXES:
            if cls.name + suffix in types:
                problems.append(f"'{cls.name}{suffix}' is the name of the generated request schema of class "
                                f"'{cls.name}'. Rename '{cls.name}{suffix}'.")
    for type_ in sorted(model.types, key=lambda type_: type_.name):
        name = type_.name
        kind = "Class" if isinstance(type_, Class) else "Enumeration"
        if not isinstance(type_, (Class, Enumeration)):
            continue
        if keyword.iskeyword(name):
            reason = "is a Python keyword"
        elif name in (_BACKEND_NAMES if isinstance(type_, Class) else {"relationship"}):
            reason = "is a name the generated backend uses itself"
        elif name in _PRIMITIVE_TYPES & attribute_types:
            reason = "is a primitive type of the model's attributes"
        elif isinstance(type_, Enumeration) and name == "id" and name in attribute_types:
            reason = "is the name of the primary key of every class"
        else:
            continue
        suggestion = name.capitalize() if name.capitalize() not in types | {"None", "True", "False"} else name + "_"
        problems.append(f"{kind} '{name}' {reason}. Rename it, e.g. '{suggestion}'.")
    return problems


def _unusable_literals(model: DomainModel) -> list[str]:
    """Literals Python's ``enum`` keeps for itself: ``mro`` and names like ``_value_`` and ``__init__``."""
    return [f"Literal '{literal.name}' of enumeration '{enum.name}' is a name Python enumerations reserve. "
            f"Rename it, e.g. '{literal.name.strip('_').upper() or 'OTHER'}'."
            for enum in sorted(model.get_enumerations(), key=lambda enum: enum.name)
            for literal in sorted(enum.literals, key=lambda literal: literal.name)
            if literal.name == "mro" or re.fullmatch(r"_[^_].*_|__.+__", literal.name)]


def _ends_named_id(model: DomainModel) -> list[str]:
    """Ends called ``id`` on a class whose primary key is ``id``: the record has one member per name."""
    problems = []
    for association in sorted(model.associations, key=lambda association: association.name):
        for end in association.ends:
            holder = end.opposite_end().type if len(association.ends) == 2 else None
            if end.name != "id" or holder is None:
                continue
            key = next((attribute.name for attribute in holder.attributes if attribute.is_id), "id")
            if key == "id":
                problems.append(f"Association end 'id' of association '{association.name}' takes the name of the "
                                f"primary key of class '{holder.name}'. Rename it, e.g. '{end.type.name.lower()}'.")
    return problems
