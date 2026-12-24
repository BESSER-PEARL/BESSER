"""Names of a model that the generated Python cannot use as they are.

A model names its elements for people: an email has a ``from``, a school a class ``Class``, a survey an
answer ``None``. The generated backend must start and keep those names in its routes, its JSON and its
tables, so only the Python identifiers change, by one rule: a trailing underscore (``from_``), or more
while the name is taken.

- :func:`python_safe_model`: attributes and association ends, renamed in a copy of the model. The API
  reads them under the model's name (a Pydantic alias) and answers with it (``main_api.py``).
- :func:`router_modules`, :func:`join_table_names`, :func:`link_rows_names`: modules, join tables and the
  lists of link records, whose names derive from a class or an association.
- :func:`require_usable_model`: refuses the few names left, saying what to rename.

What the templates themselves define or import (``Depends``, ``query``) gives way to the model's classes
in ``template_names.py``.
"""

from __future__ import annotations

import builtins
import copy
import keyword
import logging
import re
from collections.abc import Iterable

from jinja2 import Environment

from besser.BUML.metamodel.structural import (
    Association, AssociationClass, Class, DomainModel, Enumeration, Method, Property,
)
from besser.generators.structural_utils import (
    get_deferred_fk_associations, get_foreign_keys, get_pk_py_types, get_table_keys,
)
from besser.utilities import sort_by_timestamp

logger = logging.getLogger(__name__)

#: Members of Pydantic's ``BaseModel`` a field cannot be named after (2.0 to 2.12).
PYDANTIC_RESERVED_NAMES = frozenset({
    "model_computed_fields", "model_config", "model_construct", "model_copy", "model_dump", "model_dump_json",
    "model_extra", "model_fields", "model_fields_set", "model_json_schema", "model_parametrized_name",
    "model_post_init", "model_rebuild", "model_validate", "model_validate_json", "model_validate_strings",
})
#: Parameters of the generated routes: a client sends them by these names.
_API_PARAMETERS = frozenset({"skip", "limit", "detailed", "params"})
#: Variables of the generated ``/search/`` route, whose parameters are named after attributes.
_SEARCH_VARIABLES = frozenset({"database", "query"})
_SEARCHABLE_TYPES = frozenset({"str", "string", "int", "integer", "float", "bool", "boolean"})
#: Primitive types the templates recognise by name, which would take an enumeration for one.
_MATCHED_BY_NAME = _SEARCHABLE_TYPES | {"any"}

#: What ``sql_alchemy.py`` writes a default of the database with.
_SERVER_DEFAULT_NAMES = frozenset({"_text", "_sa_true", "_sa_false", "_sa_literal", "_sa_Grouping"})
#: Names ``sql_alchemy.py`` uses after it defined the model's enumerations, join tables and classes, and
#: ``super``, which Python only recognises under that name.
_USED_NAMES = frozenset({
    "super",
    "relationship", "mapped_column", "create_engine", "getattr", "AbstractConcreteBase", "DATABASE_URL",
    "dt_date", "dt_datetime", "dt_time", "dt_timedelta", "_CheckConstraint", "_UniqueConstraint",
    "_configure_sqlite_engine", "_new_str_id", "_sa_and", "_sa_column", "_sa_event", "_uuid4",
}) | _SERVER_DEFAULT_NAMES
#: Attributes the generated modules read from each other: ``book_router.router``, ``main_api:app``.
_MODULE_ATTRIBUTES = frozenset({"router", "app", "engine"})
#: What a template keeps under its own name although a class has it (see ``template_names.py``): arguments,
#: which hide the class only where it is not used; names other files or a client use; and types that only
#: annotate, for which any class does.
KEPT_NAMES = _MODULE_ATTRIBUTES | _API_PARAMETERS | {"self", "cls", "v", "Session", "Request"}
#: What the body of a generated Pydantic class uses.
_SCHEMA_NAMES = frozenset({"Any", "Field", "List", "Optional", "Set", "Union", "classmethod", "field_validator",
                           "model_validator"})
_KEY_TYPES = frozenset({"int", "str", "float"})
_BUILTIN_TYPES = _KEY_TYPES | {"bool"}
_PRIMITIVE_TYPES = _BUILTIN_TYPES | {"date", "datetime", "time", "timedelta"}
#: Variables a join table gives way to.
_TABLE_VARIABLES_TAKEN = (KEPT_NAMES | _USED_NAMES | _BUILTIN_TYPES | {"object", "enum", "os", "keys", "rows_by_key"})
_CREATE_SUFFIXES = ("Create", "Update", "LinkCreate")


class UnusableModelError(ValueError):
    """A valid model no backend that starts can be generated from; the message says what to change."""


def free_name(name: str, taken: Iterable[str]) -> str:
    """``name`` with a trailing underscore, or more while that name is taken.

    Never ``class__``: the generated Python class keeps a member in ``self.__<name>``, and ``self.__class__`` is
    the class of every object. No other keyword gives a name that Python uses on every object.
    """
    candidate = name + "_"
    while candidate in taken or candidate == "class__":
        candidate += "_"
    return candidate


def is_reserved_word(name: str) -> bool:
    """Whether Python cannot assign to ``name``."""
    return keyword.iskeyword(name) or name == "__debug__"


def attribute_type_names(model: DomainModel) -> set[str]:
    """The names of the primitive types the model's attributes have."""
    return {attribute.type.name for cls in model.get_classes() for attribute in cls.attributes
            if not isinstance(attribute.type, Enumeration)}


def annotated_type_names(model: DomainModel) -> set[str]:
    """``attribute_type_names``, and the types of the methods' parameters and results."""
    methods = [method for cls in model.get_classes() for method in cls.methods]
    types = [method.type for method in methods] + [param.type for method in methods for param in method.parameters]
    return attribute_type_names(model) | {type_.name for type_ in types if type_ is not None}


# ── attributes and association ends ────────────────────────────────────────


def python_safe_model(model: DomainModel, api: bool = True) -> tuple[DomainModel, dict[str, str]]:
    """``model`` with every attribute and association end named so that generated Python can use it.

    What the model says twice is left out as well (``without_repetitions``).

    Args:
        model: The model; never modified.
        api: Also rename what only the API layer cannot use (Pydantic's own names, a leading underscore,
            the variables of the search route). False for ``sql_alchemy.py`` on its own.

    Returns:
        ``model`` itself and ``{}`` when every name is usable; otherwise a renamed copy, and
        ``{Python name: model name}`` for each renamed member and each key derived from a renamed end
        (``class__id``: ``class_id``).
    """
    model = without_repetitions(model)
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


def without_repetitions(model: DomainModel) -> DomainModel:
    """``model`` without what another element of it already says. Returns ``model`` itself when there is none.

    - An attribute that repeats a foreign key, such as ``owner_id`` beside an end ``owner``: the association
      gives the class that column, and the API answers it under that name. An identifier is not left out:
      ``require_usable_model`` refuses it.
    - A generalization to an ancestor of another parent, which Python cannot order in the bases of a class.
    """
    attributes = {(cls.name, attribute.name) for cls, attribute, _ in _foreign_key_attributes(model)
                  if not attribute.is_id}
    generalizations = {(link.general.name, link.specific.name) for link in model.generalizations
                       if any(link.general in parent.all_parents() for parent in link.specific.parents())}
    if not attributes and not generalizations:
        return model
    for owner, name in sorted(attributes):
        logger.warning("Attribute '%s.%s' is left out: the association end '%s' gives the class that column.",
                       owner, name, name.removesuffix("_id"))
    reduced = copy.deepcopy(model)
    for cls in reduced.get_classes():
        cls.attributes = {attribute for attribute in cls.attributes if (cls.name, attribute.name) not in attributes}
    for link in [link for link in reduced.generalizations
                 if (link.general.name, link.specific.name) in generalizations]:
        reduced.remove_generalization(link)
    return reduced


def with_own_members_in_links(model: DomainModel) -> DomainModel:
    """``model`` with the attributes and invariants an association class inherits written in the class itself,
    for the generators of tables and of the backend.

    The table of a link class extends no other table, so an abstract parent without one only gives it columns.
    A link class with another parent, or with two identifiers, is left as it is: ``_unusable_inheritance``
    refuses it. Returns ``model`` itself when there is nothing to do.
    """
    tableless = _tableless_classes(model)

    def takes_over(cls: Class) -> bool:
        parents = cls.parents()
        identifiers = [attribute for owner in (cls, *parents) for attribute in owner.attributes if attribute.is_id]
        return (isinstance(cls, AssociationClass) and bool(parents) and len(identifiers) < 2
                and all(parent.name in tableless for parent in parents))

    if not any(map(takes_over, model.get_classes())):
        return model
    merged = copy.deepcopy(model)
    for cls in sorted(filter(takes_over, merged.get_classes()), key=lambda cls: cls.name):
        for parent in sorted(cls.parents(), key=lambda parent: parent.name):
            names = {attribute.name for attribute in cls.attributes}
            cls.attributes |= {copy.copy(attribute) for attribute in parent.attributes if attribute.name not in names}
            inherited = {copy.copy(rule) for rule in merged.constraints if rule.context is parent}
            for rule in inherited:
                rule.context = cls
                rule.name = free_name(f"{cls.name}_{rule.name}", {other.name for other in merged.constraints})
                rule.expression = re.sub(rf"(\bcontext\s+){re.escape(parent.name)}\b", rf"\g<1>{cls.name}",
                                         rule.expression, count=1)
            merged.constraints |= inherited
        for link in [link for link in merged.generalizations if link.specific is cls]:
            merged.remove_generalization(link)
    return merged


def with_required_ends_navigable(model: DomainModel) -> DomainModel:
    """``model`` with the ends a new record must name made navigable. Returns ``model`` itself when there is none.

    A class that holds the foreign key of a mandatory end cannot be created without it, whatever the direction
    the model gives the association, so the backend reads and writes that end like a navigable one. The key left
    nullable to break a cycle is not demanded: neither class could then be stored first.
    """
    fkeys, deferred = get_foreign_keys(model), get_deferred_fk_associations(model)
    required = {(association.name, end.name) for association in model.associations for end in association.ends
                if not end.is_navigable and end.multiplicity.min > 0 and association.name not in deferred
                and fkeys.get(association.name, ["", ""])[1] == end.name}
    if not required:
        return model
    served = copy.deepcopy(model)
    for association in served.associations:
        for end in association.ends:
            if (association.name, end.name) in required:
                end.is_navigable = True
    return served


def _foreign_key_attributes(model: DomainModel) -> list[tuple[Class, Property, str]]:
    """Each attribute named like a foreign-key column its class has or inherits, with that class and the
    association end."""
    return [(cls, attribute, end) for holder, end in _foreign_keys(model)
            for cls in (holder, *sorted(holder.all_specializations(), key=lambda cls: cls.name))
            for attribute in cls.attributes if attribute.name == f"{end}_id"]


def _foreign_keys(model: DomainModel) -> list[tuple[Class, str]]:
    """The class that holds each foreign key and the association end the column ``<end>_id`` is named after."""
    classes = {cls.name: cls for cls in model.get_classes()}
    linked = {cls.association.name: cls for cls in classes.values() if isinstance(cls, AssociationClass)}
    keys = [(cls, end.name) for cls in linked.values() for end in cls.association.ends]
    keys += [(classes[holder], end) for association, (holder, end) in get_foreign_keys(model).items()
             if association not in linked and holder in classes]
    return keys


def _member_renames(model: DomainModel, api: bool) -> dict[str, str]:
    # Imported here: that module imports this one.
    from besser.generators.sql_alchemy.sql_alchemy_generator import SQLAlchemyGenerator

    classes = model.get_classes()
    attributes = [attribute for cls in classes for attribute in cls.attributes]
    ends = [end for association in model.associations for end in association.ends]
    unusable = {member.name for member in [*attributes, *ends] if _is_unusable(member.name, api)}
    # sql_alchemy.py uses these in the body of a class, after its columns.
    unusable |= {attribute.name for attribute in attributes} & (
        SQLAlchemyGenerator.RESERVED_NAMES | _SERVER_DEFAULT_NAMES | {"mapped_column"})
    key_types = _KEY_TYPES | set(get_pk_py_types(model).values())
    unusable |= {name for cls in classes for name in _hiding_a_type(cls, key_types)}
    if api:
        unusable |= {attribute.name for attribute in attributes if _breaks_its_schema_or_route(attribute)}
        # Their fields have a default too, and follow each other in the body of the schema.
        unusable |= {end.name for end in ends} & (_SCHEMA_NAMES | key_types)
        # FastAPI tries dict(record), which reads ``keys`` and so loads that relationship into the answer.
        unusable |= {end.name for end in ends if end.name == "keys"}
        # .insert().values(self=...) writes the row of a many-to-many association.
        unusable |= {end.name for end in ends if end.name == "self"
                     and all(other.multiplicity.max > 1 for other in end.owner.ends)}
    if not unusable:
        return {}
    taken = {member.name for member in [*attributes, *ends]} | {type_.name for type_ in model.types}
    taken |= {f"{end.name}_id" for end in ends} | {cls.name.lower() for cls in classes}
    taken |= SQLAlchemyGenerator.RESERVED_NAMES
    renames = {}
    for name in sorted(unusable):
        # Pydantic keeps a name with a leading underscore out of the schema.
        renames[name] = free_name(name.strip("_") or "field", taken)
        taken.add(renames[name])
    return renames


def _is_unusable(name: str, api: bool) -> bool:
    if is_reserved_word(name) or name.startswith("__"):
        return True
    return api and (name.startswith("_") or name in PYDANTIC_RESERVED_NAMES)


def _hiding_a_type(cls: Class, key_types: Iterable[str]) -> set[str]:
    """Attributes of ``cls`` named like a type the class still needs once they are defined, ``key_types``
    among them: the keys of its association ends follow its attributes.

    In a class body ``date: Optional[date] = None`` leaves ``date`` set to None for the annotations after
    it, and Python binds the default before it reads the annotation of the attribute itself.
    """
    found = set()
    for attribute in cls.attributes:
        typed = [other for other in cls.attributes if getattr(other.type, "name", None) == attribute.name]
        others = [other for other in typed if other is not attribute]
        if any(isinstance(other.type, Enumeration) for other in typed):
            hides = others or has_schema_default(attribute)
        elif has_schema_default(attribute):
            hides = typed or attribute.name in key_types
        else:
            hides = attribute.name in _BUILTIN_TYPES and any(other.is_optional for other in others)
        if hides:
            found.add(attribute.name)
    return found


def has_schema_default(attribute: Property) -> bool:
    """Whether the ``<Class>Create`` field of ``attribute`` is written with a default value."""
    return (attribute.is_optional and not attribute.is_id) or attribute.default_value is not None


def _breaks_its_schema_or_route(attribute: Property) -> bool:
    """``Book(self=...)`` cannot be called, a field with a default hides what the schema's body uses after
    it, and a ``/search/`` parameter what the route uses."""
    if attribute.name == "self" or (attribute.name in _SCHEMA_NAMES and has_schema_default(attribute)):
        return True
    if getattr(attribute.type, "name", None) not in _SEARCHABLE_TYPES:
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
        if is_reserved_word(name) or name in taken:
            name = free_name(name, taken | lowered)
        taken.add(name)
        modules[cls.name] = name
    return modules


_LOCAL_PREFIXES = ("db", "create", "bulk_create", "update", "delete", "bulk_delete", "get", "get_all", "get_count",
                   "get_paginated", "search", "deleted", "related", "existing", "new", "incoming", "add", "remove")
_LOCAL_SUFFIXES = ("data", "id", "ids", "list", "obj", "dict", "payload", "target", "links", "link_rows",
                   "delete_conflict")


def join_table_names(model: DomainModel) -> dict[str, tuple[str, str]]:
    """``(variable, table)`` of each association's join table, by association name.

    Both are the association's lower-case name. The variable gives way to Python's keywords and builtins (a
    method body sees it) and to what the generated modules define; the table to a class's table and to another
    join table.
    """
    lowered = {cls.name.lower() for cls in model.get_classes()}
    ends = {end.name for association in model.associations for end in association.ends}
    owners = "|".join(re.escape(name) for name in sorted(lowered | ends))
    local = re.compile(rf"(?:{'|'.join(_LOCAL_PREFIXES)})_(?:related_)?(?:{owners})(?:_\w+)?"
                       rf"|(?:{owners})_(?:{'|'.join(_LOCAL_SUFFIXES)})")
    taken = lowered | {type_.name for type_ in (*model.get_classes(), *model.get_enumerations())}
    names = {}
    for association in sorted(model.associations, key=lambda association: association.name):
        lower = association.name.lower()
        table = free_name(lower, taken) if lower in taken else lower
        variable = table
        if (is_reserved_word(variable) or hasattr(builtins, variable) or variable.startswith("_")
                or variable in _TABLE_VARIABLES_TAKEN or local.fullmatch(variable)):
            variable = free_name(variable.lstrip("_") or "table", taken | _TABLE_VARIABLES_TAKEN)
        names[association.name] = (variable, table)
        if all(end.multiplicity.max > 1 for end in association.ends):
            taken = taken | {table, variable}
    return names


def share_objects(association: Association) -> bool:
    """Whether one object can be at two of the ends: the class of an end is, or is a parent of, a class at another."""
    holders = [{end.type, *end.type.all_specializations()} for end in association.ends]
    return len(set().union(*holders)) < sum(map(len, holders))


def link_rows_names(model: DomainModel) -> dict[tuple[str, str], str]:
    """The attribute that lists the records of an association class on each class it links, by the names of the
    association class and of the end the listing object is at.

    The lower-case name and an ``s`` (``sales``), unless that is a keyword (``A``: ``as``) or a linked
    class has a member of that name. An object that can be at both ends has a list for each:
    ``requirements_as_prerequisite``.
    """
    names = {}
    for cls in model.get_classes():
        if isinstance(cls, AssociationClass):
            members = {member.name for end in cls.association.ends for linked in (end.type, *end.type.all_parents())
                       for member in (*linked.attributes, *linked.association_ends())}
            name = f"{cls.name.lower()}s"
            shared = share_objects(cls.association)
            for end in cls.association.ends:
                own = f"{name}_as_{end.name}" if shared else name
                names[cls.name, end.name] = free_name(own, members) if is_reserved_word(own) or own in members else own
    return names


def register_table_names(env: Environment, model: DomainModel) -> None:
    """The filters ``table_variable`` and ``table_name`` (of an association) and ``link_rows`` (of an
    association class, with the end of the object that has the list): ``sql_alchemy.py`` and the routers must
    agree on them."""
    tables = join_table_names(model)
    env.filters["table_variable"] = lambda association: tables[association][0]
    env.filters["table_name"] = lambda association: tables[association][1]
    link_rows = link_rows_names(model)
    env.filters["link_rows"] = lambda association_class, end: link_rows[association_class, end]


#: What a method's route uses between reading the parameters and returning the result.
_METHOD_ROUTE_NAMES = frozenset({"database", "params", "io", "sys", "wrapper", "str", "hasattr", "isinstance",
                                 "HTTPException", "method_record_param", "method_enum_param",
                                 "method_timedelta_param"})


def parameter_variables(method: Method, types: Iterable[str]) -> dict[str, str]:
    """The variable a method's route reads each parameter into, by parameter name.

    The name itself, unless it is a keyword or hides something the route needs: what it uses itself, or
    one of ``types``, the names of the model's classes and enumerations.
    """
    names = {parameter.name for parameter in method.parameters}
    taken = _METHOD_ROUTE_NAMES | set(types)
    return {name: free_name(name, taken | names) if name in taken or is_reserved_word(name) else name
            for name in names}


def discriminator_name(cls: Class) -> str:
    """The column that names the subclass of each record of ``cls``, an abstract class without a table:
    ``type``, unless an attribute of ``cls`` or of a subclass has that name."""
    names = {attribute.name.lower() for owner in (cls, *cls.all_specializations()) for attribute in owner.attributes}
    return free_name("type", names) if "type" in names else "type"


def generated_names(model: DomainModel) -> set[str]:
    """The names a router gets from the model: what it imports from ``sql_alchemy.py`` and
    ``pydantic_classes.py``, and its route functions that can be called like something the templates use
    (``get_db`` for a class ``Db``)."""
    names = {type_.name for type_ in (*model.get_classes(), *model.get_enumerations())}
    names |= {f"{cls.name}Create" for cls in model.get_classes()}
    names |= {f"{cls.name}LinkCreate" for cls in model.get_classes() if isinstance(cls, AssociationClass)}
    names |= {f"get_{cls.name.lower()}" for cls in model.get_classes()}
    # Local variables of the link routes, one per end.
    names |= {f"{end.name}_target" for association in model.associations for end in association.ends}
    return names | {variable for variable, _ in join_table_names(model).values()}


# ── names refused ──────────────────────────────────────────────────────────


def require_usable_model(model: DomainModel) -> None:
    """Refuse to generate a backend from ``model`` while it holds something no generated code can work around.

    Raises:
        UnusableModelError: With every such element and what to rename or change, one per line.
    """
    problems = dict.fromkeys([*_unusable_type_names(model), *_unusable_literals(model), *_unusable_members(model),
                              *_unusable_inheritance(model)])
    if problems:
        raise UnusableModelError("Cannot generate a backend that starts from this model:\n" + "\n".join(problems))


def require_mappable_inheritance(model: DomainModel, tables_only: bool = False) -> None:
    """Refuse to generate tables for a class whose table cannot extend that of its parents.

    With ``tables_only`` the classes are not mapped to the tables, and one with several abstract parents is accepted:
    its table has the columns of them all.

    Raises:
        UnusableModelError: With every such class and what to change, one per line.
    """
    problems = _unusable_inheritance(model, tables_only)
    if problems:
        raise UnusableModelError("Cannot generate tables for this model:\n" + "\n".join(problems))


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
    # Both are defined in sql_alchemy.py; a router also uses each class beside its own parameters.
    unusable = {"Enumeration": _USED_NAMES, "Class": _USED_NAMES | _MODULE_ATTRIBUTES | _API_PARAMETERS}
    for type_ in sorted(model.types, key=lambda type_: type_.name):
        name = type_.name
        kind = "Class" if isinstance(type_, Class) else "Enumeration"
        if not isinstance(type_, (Class, Enumeration)):
            continue
        if is_reserved_word(name):
            reason = "is a Python keyword"
        elif name in unusable[kind]:
            reason = "is a name the generated backend uses itself"
        elif name in _PRIMITIVE_TYPES & attribute_types or (kind == "Enumeration" and name in _MATCHED_BY_NAME):
            reason = "is the name of a primitive type"
        elif name.startswith("__"):
            reason = "starts with two underscores, which Python keeps private to a class"
        elif name == "id" and any(attribute.type is type_ for cls in model.get_classes() for attribute in cls.attributes):
            reason = "is the name of the primary key of every class"
        else:
            continue
        suggestion = name.strip("_").capitalize()
        if suggestion in types or is_reserved_word(suggestion):
            suggestion += "Type"
        problems.append(f"{kind} '{name}' {reason}. Rename it, e.g. '{suggestion}'.")
    return problems


def _unusable_literals(model: DomainModel) -> list[str]:
    """Literals Python's ``enum`` keeps for itself: ``mro`` and names like ``_value_`` and ``__init__``."""
    return [f"Literal '{literal.name}' of enumeration '{enum.name}' is a name Python enumerations reserve. "
            f"Rename it, e.g. '{literal.name.strip('_').upper() or 'OTHER'}'."
            for enum in sorted(model.get_enumerations(), key=lambda enum: enum.name)
            for literal in sorted(enum.literals, key=lambda literal: literal.name)
            if literal.name == "mro" or re.fullmatch(r"_[^_].*_|__.+__", literal.name)]


def _unusable_members(model: DomainModel) -> list[str]:
    """Members that would be the same column or the same key of a record as another one."""
    problems = [f"Identifier '{attribute.name}' of class '{cls.name}' is also the foreign key of its association "
                f"end '{end}'. Rename the identifier." for cls, attribute, end in _foreign_key_attributes(model)
                if attribute.is_id]
    problems += [f"Association end '{end}_id' of class '{cls.name}' is also the foreign key of its association end "
                 f"'{end}'. Rename one of them." for cls, end in _foreign_keys(model)
                 if any(other.name == f"{end}_id" for other in cls.association_ends())]
    problems += [f"Attribute '{end}_id' of class '{ancestor.name}' is also the foreign key of association end '{end}' "
                 f"of its subclass '{cls.name}'. Rename the attribute." for cls, end in _foreign_keys(model)
                 for ancestor in sorted(cls.all_parents(), key=lambda ancestor: ancestor.name)
                 if any(attribute.name == f"{end}_id" for attribute in ancestor.attributes)]
    tableless = _tableless_classes(model)
    for cls in sorted(model.get_classes(), key=lambda cls: cls.name):
        by_lower: dict[str, str] = {}
        # The table of a class also has the columns of a parent without one.
        owners = [cls, *(parent for parent in cls.parents() if parent.name in tableless)]
        for name in sorted(attribute.name for owner in owners for attribute in owner.attributes):
            other = by_lower.setdefault(name.lower(), name)
            if other != name:
                problems.append(f"Attributes '{other}' and '{name}' of class '{cls.name}' differ only in case, and "
                                "a database does not tell such columns apart. Rename one of them.")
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


def _unusable_inheritance(model: DomainModel, tables_only: bool = False) -> list[str]:
    """Classes whose table cannot extend that of their parents."""
    model = without_repetitions(with_own_members_in_links(model))
    tableless = _tableless_classes(model)
    table_keys, key_types = get_table_keys(model), get_pk_py_types(model)
    problems = []
    for cls in sorted(model.get_classes(), key=lambda cls: cls.name):
        parents = sorted(parent.name for parent in cls.parents())
        with_table = [name for name in parents if name not in tableless]
        links = sorted(parent.name for parent in cls.parents() if isinstance(parent, AssociationClass))
        if parents and isinstance(cls, AssociationClass) and not links:
            problems.append(f"Association class '{cls.name}' specializes '{with_table[0]}', which has a table of its "
                            f"own that the table of a link cannot extend. Remove that generalization and give "
                            f"'{cls.name}' the attributes it needs, or make '{with_table[0]}' an abstract class "
                            "without parents and association ends." if with_table else
                            f"Association class '{cls.name}' has more than one identifier with those of "
                            f"{' and '.join(repr(name) for name in parents)}. Keep one of them.")
            continue
        if len(with_table) > 1 or len(parents) - len(with_table) > 1 and not tables_only:
            problems.append(f"Class '{cls.name}' specializes {' and '.join(repr(name) for name in parents)}, and its "
                            "table can only extend one of them. Keep one generalization and make the others "
                            "associations.")
        column, key_type = table_keys[with_table[0]] if with_table else ("", "")
        # An ``id`` of the same type is not a second key: it is the one the parent with a table gives.
        keyed = [(parent.name, attribute.name) for parent in sorted(cls.parents(), key=lambda parent: parent.name)
                 for attribute in sort_by_timestamp(parent.attributes)
                 if parent.name in tableless and (attribute.is_id or attribute.name == "id")
                 and (attribute.name, key_types.get(parent.name, "int") if attribute.is_id else key_type)
                 != (column, key_type)]
        if with_table and keyed:
            problems.append(f"Class '{cls.name}' specializes '{keyed[0][0]}', which declares the identifier "
                            f"'{keyed[0][1]}', and '{with_table[0]}', whose table already gives it a key. Keep one "
                            "generalization, or remove that identifier.")
        if links:
            problems.append(f"Class '{cls.name}' specializes the association class '{links[0]}', whose records belong "
                            "to the two objects they link. Remove that generalization.")
        if any(cls.specializations()) and cls.name not in tableless:
            problems += [f"Attribute 'type_spec' of class '{owner.name}' takes the name of the column that tells the "
                         f"subclasses of '{cls.name}' apart. Rename it, e.g. 'kind'."
                         for owner in sorted((cls, *cls.all_specializations()), key=lambda owner: owner.name)
                         if any(attribute.name.lower() == "type_spec" for attribute in owner.attributes)]
        if with_table and any(attribute.name == "id" for attribute in cls.attributes):
            problems.append(f"Attribute 'id' of class '{cls.name}' takes the name of the key the class inherits from "
                            f"'{with_table[0]}'. Rename it, e.g. '{cls.name.lower()}_code', or delete it.")
    return problems


def _tableless_classes(model: DomainModel) -> set[str]:
    # Imported here: that module imports this one.
    from besser.generators.sql_alchemy.sql_alchemy_generator import SQLAlchemyGenerator

    return set(SQLAlchemyGenerator(model).get_concrete_table_inheritance())
