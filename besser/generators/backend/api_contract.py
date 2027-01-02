"""The generated FastAPI backend's API as data.

``build_api_contract`` lists every route ``generate_modular_api`` renders (``router.py.j2``,
``router_methods.py.j2`` and ``main_api.py.j2``) with what it reads and returns: path and query
parameters, the body keys the ``<Class>Create`` schema accepts, and the JSON each route sends
back, including its wrappers. ``BackendGenerator`` writes it as ``api_contract.json`` and
``API.md``; the React generator renders its typed API client from the same dictionary, so the
contract and the client cannot disagree.

Types are named as in the model: ``int``, ``float``, ``str``, ``bool``, ``date``, ``datetime``,
``time``, ``timedelta``, ``any``, an enumeration name (listed under ``enums``) or a class name
(a record, as listed under ``entities``). The routes are the templates' own rules restated;
``tests/generators/backend/test_api_contract.py`` checks them against the routes, request
schemas and columns of generated apps.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from besser.BUML.metamodel.structural import AssociationClass, Class, DomainModel, Enumeration, Property
from besser.generators.backend.api_generator import (
    clean_method_name, get_pk_names, is_class_level, method_route_code, sent_parameters,
)
from besser.generators.backend.list_queries import list_queries, list_query
from besser.generators.backend.nn_methods import collect_nn_modules
from besser.generators.backend.route_choice import RouteChoice
from besser.generators.python_names import (
    discriminator_name, python_safe_model, with_own_members_in_links, with_required_ends_navigable,
)
from besser.generators.structural_utils import (
    end_key,
    get_deferred_fk_associations,
    get_demanded_ends,
    get_foreign_keys,
    get_pk_py_types,
    get_table_keys,
    is_many_valued,
    is_password_field,
    is_secret_attribute,
    is_server_owned_attribute,
    is_shadowed_by_association_end,
    is_tableless,
    key_attribute,
    path_parameters,
)
from besser.utilities.utils import sort_by_timestamp

logger = logging.getLogger(__name__)

#: Version of the contract's own layout; bumped when a key changes meaning.
API_CONTRACT_VERSION = 2

#: Environment variable the generated frontend reads the backend's address from. Without it the frontend calls
#: this port of the host its page was opened on: a fixed ``localhost`` is the phone on a phone.
BASE_URL_ENV = "VITE_API_URL"
API_PORT = 8000

ALL_HTTP_METHODS = ("GET", "POST", "PUT", "DELETE")

# Attribute types that make a /search/ route; it and /paginated/ also filter by enumerations and dates (router.py.j2, lists).
_SEARCH_TYPES = {"str": "str", "string": "str", "int": "int", "integer": "int", "float": "float",
                 "bool": "bool", "boolean": "bool"}
# The most records one page of /paginated/ holds; a larger limit answers 422 (Limit in router.py.j2).
PAGE_LIMIT = 1000
# Parameters of /paginated/ that keep their name when an attribute has it.
_PAGE_PARAMETERS = {"skip", "limit", "detailed", "sort"}
# Method parameter types read as values (router_methods.py.j2); an enumeration is too, any other is a class.
_PLAIN_PARAM_TYPES = {"str", "int", "float", "bool", "date", "datetime", "time", "timedelta", "any"}

ERROR_SHAPES = [
    {"status": "4xx/5xx raised by a route",
     "body": {"error": "str", "message": "str | object", "detail": "str | object"}},
    {"status": "422 request validation",
     "body": {"detail": "[{loc: (str | int)[], msg: str, type: str}]"}},
    {"status": "500 unhandled exception", "body": "text: Internal Server Error"},
]


def _field(name: str, type_name: str, *, many: bool = False, nullable: bool = False,
           required: Optional[bool] = None, link: Optional[str] = None) -> dict:
    field = {"name": name, "type": type_name, "many": many, "nullable": nullable}
    if required is not None:
        field["required"] = required
    if link:
        field["link"] = link
    return field


def _sorted_ends(association) -> list:
    return sorted(association.ends, key=lambda end: end.name)


def _is_dated(attribute: Property) -> bool:
    return attribute.type.name in ("date", "datetime") and not isinstance(attribute.type, Enumeration)


def _filter_query(attribute: Property, cls: Class, list_search: bool) -> List[dict]:
    """The query parameters that filter the lists of ``cls`` by ``attribute``: its value, for a date also a range,
    with ``list_search`` for a number too. One of several values is asked for by itself, never as a range."""
    type_name = _SEARCH_TYPES.get(attribute.type.name, attribute.type.name)
    query = [{"name": attribute.name, "type": type_name, "default": None,
              "match": "contains" if type_name == "str" else "equals"}]
    if not is_many_valued(attribute) and (
            _is_dated(attribute) or (list_search and type_name in ("int", "float"))):
        names = {other.name for other in cls.all_attributes()}
        query += [{"name": f"{attribute.name}_{bound}", "type": type_name, "default": None, "match": bound}
                  for bound in ("from", "to") if f"{attribute.name}_{bound}" not in names]
    return query


class _Relations:
    """A class's associations as ``router.py.j2`` classifies them (its ``ns`` lists)."""

    def __init__(self, cls: Class, fkeys: dict, assoc_by_association: dict):
        self.one = []            # end_name_one: (target, min, end name, association name)
        self.many = []           # end_name_multiple: (near class, target, near end, far end, table, far min, far max, near min)
        self.one_to_many = []    # (target, near end, far end, near min, self association)
        self.links = []          # assoc_links: (near class, target, near end, far end, association class, far min, far max, near min)
        self.reverse_one = []    # (end holding the column, end without it, class)
        for owner in [cls] + sorted(cls.all_parents(), key=lambda c: c.name):
            for association in sorted(owner.associations, key=lambda a: a.name):
                if len(association.ends) == 2:
                    self._add(owner, association, fkeys, assoc_by_association)
        targets = [x[1] for x in self.many]
        # Key of an N:M end in "<name>_ids": the target class, or the end when that is ambiguous.
        self.many_name = {
            x[3]: x[3] if x[1] == cls.name or targets.count(x[1]) > 1 else x[1].lower() for x in self.many
        }

    def _add(self, owner: Class, association, fkeys: dict, assoc_by_association: dict) -> None:
        ends = _sorted_ends(association)
        if ends[0].type.name == ends[1].type.name:
            far_first = ends[0].multiplicity.max > 1 or (
                ends[1].multiplicity.max <= 1 and fkeys[association.name][1] == ends[0].name)
            end1, end2 = (ends[1], ends[0]) if far_first else (ends[0], ends[1])
        else:
            end1 = next(end for end in ends if end.type.name == owner.name)
            end2 = next(end for end in ends if end.type.name != owner.name)
        name1, name2 = end1.type.name, end2.type.name
        # The schema of a class linked to itself has a field for both ends
        if not end2.is_navigable and not (name1 == name2 and end1.is_navigable):
            return
        max1, max2 = end1.multiplicity.max, end2.multiplicity.max
        if association.name in assoc_by_association:
            if end2.is_navigable:
                self.links.append((name1, name2, end1.name, end2.name, assoc_by_association[association.name],
                                   end2.multiplicity.min, max2, end1.multiplicity.min))
            if name1 == name2 and end1.is_navigable:
                self.links.append((name1, name2, end2.name, end1.name, assoc_by_association[association.name],
                                   end1.multiplicity.min, max1, end2.multiplicity.min))
        elif max1 > 1 and max2 > 1:
            table = association.name.lower()
            if end2.is_navigable:
                self.many.append((name1, name2, end1.name, end2.name, table, end2.multiplicity.min, max2,
                                  end1.multiplicity.min))
            if name1 == name2 and end1.is_navigable:
                self.many.append((name1, name2, end2.name, end1.name, table, end1.multiplicity.min, max1,
                                  end2.multiplicity.min))
        elif max1 == 1 and max2 > 1:
            self.one_to_many.append((name2, end1.name, end2.name, end1.multiplicity.min, name1 == name2))
        elif max1 > 1 and max2 == 1:
            self.one.append((name2, end2.multiplicity.min, end2.name, association.name))
        elif max1 == 1 and max2 == 1:
            self.one.append((name2, end2.multiplicity.min, end2.name, association.name))
            if name1 == name2 and end1.is_navigable:
                self.reverse_one.append((end2.name, end1.name, name1))

    @property
    def wraps_writes(self) -> bool:
        """POST and PUT answer ``{<class>: record, <end>_ids: [...]}`` instead of the record."""
        return bool(self.many or self.one_to_many or self.links)


class _ContractBuilder:
    def __init__(self, model: DomainModel, http_methods, list_search: bool = False, uniform_responses: bool = False,
                 choice: Optional[RouteChoice] = None):
        methods = tuple(http_methods or ALL_HTTP_METHODS)
        self.choice = choice or RouteChoice(frozenset(methods), methods)
        self.list_search = list_search
        self.uniform_responses = uniform_responses
        model = with_required_ends_navigable(with_own_members_in_links(model))
        self.model = model
        self.http_methods = set(self.choice.core_methods)
        self.classes = sorted(model.get_classes(), key=lambda c: c.name)
        self.fkeys = get_foreign_keys(model)
        self.deferred = get_deferred_fk_associations(model)
        self.demanded = get_demanded_ends(model)
        self.pk_types = get_pk_py_types(model)
        self.table_keys = get_table_keys(model)
        self.assoc_classes = {cls.name: cls for cls in self.classes if isinstance(cls, AssociationClass)}
        self.assoc_by_association = {cls.association.name: cls.name for cls in self.assoc_classes.values()}
        self.pk_names = get_pk_names(model)
        # Classes whose key is one of their attributes; the others get a surrogate `id` column.
        self.declared_ids = {cls.name for cls in self.classes if key_attribute(cls)}
        self.concrete_parents = {cls.name for cls in self.classes if is_tableless(cls)}
        self.referenced_links = {
            end.type.name for association in model.associations for end in association.ends
            if end.type.name in self.assoc_classes and end.type.association is not association
        }
        self.nn_modules = collect_nn_modules(model)
        # The routes run the code that reads the renamed members (self.from_).
        self.code_model, _ = python_safe_model(model)

    # -- shared facts -------------------------------------------------------------------------

    def _path_params(self, *keys) -> List[dict]:
        """The path parameters of one route, for each ``(argument of its handler, class it identifies)``."""
        return [{"name": name, "type": self.pk_type(class_name)}
                for name, (_, class_name) in zip(path_parameters(*(argument for argument, _ in keys)), keys)]

    def pk_type(self, class_name: str) -> str:
        return self.pk_types.get(class_name, "int")

    # -- records as the backend returns them (SQLAlchemy columns) -------------------------------

    def _own_columns(self, cls: Class) -> List[dict]:
        columns = []
        if cls.name in self.assoc_classes:
            if cls.name not in self.declared_ids and cls.name in self.referenced_links:
                columns.append(_field("id", "int"))
            for end in _sorted_ends(cls.association):
                columns.append(_field(f"{end.name}_id", self.pk_type(end.type.name)))
            for end in sorted(cls.association_ends(), key=lambda e: e.name):
                association = end.owner
                if (len(association.ends) == 2 and association.name != cls.association.name
                        and self.fkeys.get(association.name) == [cls.name, end.name]):
                    columns.append(_field(f"{end.name}_id", self.pk_type(end.type.name),
                                          nullable=end.multiplicity.min == 0))
            columns.extend(self._attribute_columns(cls))
            return columns
        table_parents = [p for p in cls.parents() if p.name not in self.concrete_parents]
        if table_parents:
            columns.append(_field("id", self.table_keys[sorted(table_parents, key=lambda p: p.name)[0].name][1]))
        elif cls.name not in self.declared_ids:
            columns.append(_field("id", "int"))
        columns.extend(self._attribute_columns(cls))
        for end in sorted(cls.association_ends(), key=lambda e: e.name):
            association = end.owner
            if (len(association.ends) == 2 and association.name not in self.assoc_by_association
                    and self.fkeys.get(association.name) == [cls.name, end.name]):
                columns.append(_field(f"{end.name}_id", self.pk_type(end.type.name),
                                      nullable=association.name in self.deferred or end.multiplicity.min == 0))
        if cls.specializations() and cls.name not in self.concrete_parents:
            columns.append(_field("type_spec", "str"))
        return columns

    def _attribute_columns(self, cls: Class) -> List[dict]:
        # A password column is stored but never returned: main_api.py's response class drops it.
        return [
            _field(attribute.name, attribute.type.name, many=is_many_valued(attribute),
                   nullable=attribute.is_optional and not attribute.is_id and not is_many_valued(attribute))
            for attribute in sorted(cls.attributes, key=lambda a: a.name)
            if not is_shadowed_by_association_end(attribute) and not is_password_field(attribute.name, attribute.type.name)
        ]

    def read_fields(self, cls: Class) -> List[dict]:
        """The keys of a record: its own columns and those of the classes it inherits from."""
        fields: Dict[str, dict] = {}
        for owner in [cls] + sorted(cls.all_parents(), key=lambda c: c.name):
            for column in self._own_columns(owner):
                fields.setdefault(column["name"], column)
        if cls.name in self.concrete_parents:
            # The class each record of an abstract root without a table belongs to.
            name = discriminator_name(cls)
            fields.setdefault(name, _field(name, "str"))
        return list(fields.values())

    # -- request bodies (the <Class>Create schema) ----------------------------------------------

    def write_fields(self, cls: Class) -> List[dict]:
        """The keys ``<Class>Create`` accepts, the parents' first (pydantic inheritance)."""
        fields: Dict[str, dict] = {}
        for owner in sorted(cls.all_parents(), key=lambda c: c.name) + [cls]:
            for field in self._own_write_fields(owner):
                fields[field["name"]] = field
        return list(fields.values())

    def _own_write_fields(self, cls: Class) -> List[dict]:
        fields = []
        inherited = {attribute.name for attribute in cls.inherited_attributes()} if cls.parents() else set()
        for attribute in sorted(cls.attributes, key=lambda a: a.name):
            if (attribute.name in inherited or is_server_owned_attribute(attribute)
                    or is_shadowed_by_association_end(attribute)):
                continue
            optional = attribute.is_optional and not attribute.is_id
            many = is_many_valued(attribute)
            fields.append(_field(attribute.name, attribute.type.name, many=many, nullable=optional and not many,
                                 required=not optional and attribute.default_value is None))
        if cls.name in self.assoc_classes:
            for end in _sorted_ends(cls.association):
                fields.append(_field(end.name, self.pk_type(end.type.name), required=True))
        for association in sorted(cls.associations, key=lambda a: a.name):
            if len(association.ends) == 2:
                fields.extend(self._association_write_fields(cls, association))
        return fields

    def _demands(self, end) -> bool:
        """Whether a request must name a record at ``end``."""
        return end_key(end) in self.demanded

    def _association_write_fields(self, cls: Class, association) -> List[dict]:
        ends = _sorted_ends(association)
        link_class = self.assoc_by_association.get(association.name)
        if link_class:
            fields = []
            for end in ends:
                if end.opposite_end().type.name != cls.name:
                    continue
                pk = self.pk_type(end.type.name)
                if end.multiplicity.max > 1:
                    fields.append(_field(end.name, pk, many=True, link=link_class,
                                         nullable=not self._demands(end), required=self._demands(end)))
                else:
                    fields.append(_field(end.name, pk, link=link_class, nullable=True, required=False))
            return fields
        has_fk = self.fkeys.get(association.name, [""])[0] == cls.name
        to_itself = ends[0].type.name == ends[1].type.name
        if to_itself:
            pairs = [(ends[(i + 1) % 2], ends[i]) for i in range(2)]
        else:
            near = next((end for end in ends if end.type.name == cls.name), None)
            far = next((end for end in ends if end.type.name != cls.name), None)
            if near is None or far is None or not far.is_navigable:
                return []
            pairs = [(near, far)]
        fields = []
        for near, far in pairs:
            pk = self.pk_type(far.type.name)
            to_many, from_many = far.multiplicity.max > 1, near.multiplicity.max > 1
            required = self._demands(far)
            if from_many and to_many:
                fields.append(_field(far.name, pk, many=True, nullable=not required, required=required))
            elif from_many and has_fk:
                fields.append(_field(far.name, pk, nullable=not required, required=required))
            elif to_many:
                fields.append(_field(far.name, pk, many=True, nullable=True, required=False))
            elif not from_many and (has_fk or to_itself):
                fields.append(_field(far.name, pk, nullable=not required, required=required))
        return fields

    # -- routes ---------------------------------------------------------------------------------

    def entity(self, cls: Class, relations: _Relations) -> dict:
        is_link = cls.name in self.assoc_classes
        if is_link:
            ends = _sorted_ends(cls.association)
            key = self._path_params(*((f"{end.name}_id", end.type.name) for end in ends))
            for part, end in zip(key, ends):
                if part["name"] != f"{end.name}_id":  # the parameter is ASCII, the record's key is the model's
                    part["field"] = f"{end.name}_id"
        else:
            key = self._path_params((f"{cls.name.lower()}_id", cls.name))
        return {
            "name": cls.name,
            "path": f"/{cls.name.lower()}/",
            "primary_key": self.pk_names[cls.name],
            "id_type": self.pk_type(cls.name),
            "key": key,
            "abstract": cls.is_abstract,
            "read_only": cls.is_read_only,
            "association_class": is_link,
            "read": self.read_fields(cls),
            "write": self.write_fields(cls),
            "detailed": self._detailed_fields(cls, relations),
            "record_ids": [] if is_link else self._record_ids(cls, relations),
        }

    def _detailed_fields(self, cls: Class, relations: _Relations) -> List[dict]:
        """Keys ``GET /<class>/?detailed=true`` adds to each record (none when it adds nothing)."""
        linked = _sorted_ends(cls.association) if cls.name in self.assoc_classes else []
        if not (linked or relations.one or relations.many or relations.one_to_many or relations.links):
            return []
        fields = [_field(end.name, end.type.name, nullable=True) for end in linked]
        fields += [_field(x[2], x[0], nullable=True) for x in relations.one]
        fields += [_field(x[1], x[0], nullable=True) for x in relations.one_to_many if x[4]]
        fields += [_field(x[1], x[2], nullable=True) for x in relations.reverse_one]
        fields += [_field(x[3], x[1], many=True) for x in relations.many]
        fields += [_field(x[2], x[0], many=True) for x in relations.one_to_many]
        for x in relations.links:
            fields.append(_field(f"{x[3]}_links", x[4], many=True))
            fields.append(_field(x[3], x[1], many=True))
        unique: Dict[str, dict] = {}
        for field in fields:
            unique[field["name"]] = field
        return list(unique.values())

    def _record_ids(self, cls: Class, relations: _Relations) -> List[dict]:
        """The lists of ids that GET by id (and wrapped writes) send next to the record: each as ``<end>_ids``, and under
        the name that the end is sent with, unless the answer has another value under it."""
        ids = [_field(f"{relations.many_name[x[3]]}_ids", self.pk_type(x[1]), many=True) for x in relations.many]
        ids += [_field(f"{x[3]}_ids", self.pk_type(x[1]), many=True) for x in relations.links]
        ids += [_field(f"{x[2]}_ids", self.pk_type(x[0]), many=True) for x in relations.one_to_many]
        ends = [(x[3], x[1]) for x in relations.many] + [(x[3], x[1]) for x in relations.links if x[6] > 1]
        ends += [(x[2], x[0]) for x in relations.one_to_many]
        taken = {cls.name.lower(), *(field["name"] for field in ids)}
        return [_field(name, self.pk_type(target), many=True) for name, target in ends if name not in taken] + ids

    def routes(self, cls: Class, relations: _Relations) -> List[dict]:
        name, lower = cls.name, cls.name.lower()
        base = f"/{lower}/"
        is_link = name in self.assoc_classes
        if is_link:
            key_params = self._path_params(*((f"{end.name}_id", end.type.name) for end in _sorted_ends(cls.association)))
            record_path = base + "".join("{" + p["name"] + "}/" for p in key_params)
        else:
            key_params = self._path_params((f"{lower}_id", name))
            record_path = f"{base}{{{key_params[0]['name']}}}/"
        wrapped = {"kind": "wrapped_record", "entity": name, "key": lower}
        flat = {"kind": "record", "entity": name}
        write_response = wrapped if (relations.wraps_writes or self.uniform_responses) and not is_link else flat
        body = {"kind": "create", "entity": name}
        kind = self._kind_query(cls)
        routes = []

        def add(op, method, path, response, *, path_params=(), query=(), request=None, group="crud", extra=None):
            route = {"entity": name, "group": group, "op": op, "method": method, "path": path,
                     "path_params": list(path_params), "query": list(query), "body": request,
                     "response": response}
            route.update(extra or {})
            if self.choice.serves(route):
                routes.append(route)

        if "GET" in self.http_methods:
            detailed = [{"name": "detailed", "type": "bool", "default": False}] if self._detailed_fields(cls, relations) else []
            add("list", "GET", base, {"kind": "records", "entity": name,
                                      "detailed": "records_detailed" if detailed else None},
                query=[*detailed, {"name": "skip", "type": "int", "default": 0, "min": 0},
                       {"name": "limit", "type": "int", "default": None, "min": 1, "max": PAGE_LIMIT},
                       *([] if is_link else [{"name": "ids", "type": key_params[0]["type"], "default": None, "match": "ids"}])])
            add("count", "GET", f"{base}count/", {"kind": "count"})
            filters = self._filter_attributes(cls)
            filter_query = [query for attribute in filters for query in _filter_query(attribute, cls, self.list_search)]
            if (self.list_search and any(query["match"] == "contains" for query in filter_query)
                    and all(attribute.name != "search" for attribute in cls.all_attributes())):
                filter_query.append({"name": "search", "type": "str", "default": None, "match": "any text"})
            page = {"kind": "page", "entity": name}
            if self.uniform_responses and not is_link:
                page["detailed"] = "wrapped_record"
            add("page", "GET", f"{base}paginated/", page,
                query=[{"name": "skip", "type": "int", "default": 0, "min": 0},
                       {"name": "limit", "type": "int", "default": 100, "min": 1, "max": PAGE_LIMIT},
                       {"name": "detailed", "type": "bool", "default": False},
                       {"name": "sort", "type": "str", "default": None, "match": "sort"},
                       *(query for query in filter_query if query["name"] not in _PAGE_PARAMETERS)])
            if any(attribute.type.name in _SEARCH_TYPES for attribute in filters):
                add("search", "GET", f"{base}search/", {"kind": "records", "entity": name},
                    query=filter_query)
            for declared in list_queries(cls):
                add(clean_method_name(declared.name), "GET", declared.path, declared.response(self.model, cls),
                    query=filter_query, group="query")
            add("get", "GET", record_path, flat if is_link else wrapped, path_params=key_params, query=kind)
        if "POST" in self.http_methods and not cls.is_abstract:
            add("create", "POST", base, write_response, request=body)
        if "POST" in self.http_methods and not is_link and not cls.is_abstract:
            add("bulkCreate", "POST", f"{base}bulk/", {"kind": "bulk_create", "id_type": self.pk_type(name)},
                request={"kind": "create_list", "entity": name})
        if "DELETE" in self.http_methods and not is_link and not cls.is_read_only:
            add("bulkDelete", "DELETE", f"{base}bulk/", {"kind": "bulk_delete", "id_type": self.pk_type(name)},
                query=kind, request={"kind": "id_list", "type": self.pk_type(name)})
        if cls.is_read_only:
            return routes
        if "PUT" in self.http_methods:
            # With a password, PUT takes <Class>Update: the Create keys, the password ignored (see router.py.j2).
            unchanged = [field["name"] for field in self.write_fields(cls)
                         if is_password_field(field["name"], field["type"])]
            update_body = {"kind": "update", "entity": name, "unchanged": unchanged} if unchanged else body
            add("update", "PUT", record_path, write_response, path_params=key_params, query=kind,
                request=update_body)
        if "DELETE" in self.http_methods:
            add("delete", "DELETE", record_path, flat, path_params=key_params, query=kind)
        routes.extend(self.relationship_routes(cls, relations))
        return routes

    def relationship_routes(self, cls: Class, relations: _Relations) -> List[dict]:
        """The routes under ``/x/{x_id}/<end>/``: the records at a to-many end, and adding and removing
        a link of a many-to-many end. Every class has them but a read-only one (the caller's check)."""
        name, lower = cls.name, cls.name.lower()
        base = f"/{lower}/"
        routes = []

        def add(op, method, path, response, *, path_params=(), request=None, extra=None):
            route = {"entity": name, "group": "relation", "op": op, "method": method, "path": path,
                     "path_params": list(path_params), "query": [], "body": request, "response": response}
            route.update(extra or {})
            if self.choice.serves(route):
                routes.append(route)

        own_id = self._path_params((f"{lower}_id", name))
        record_path = f"{base}{{{own_id[0]['name']}}}/"
        for x in relations.many:
            related = f"related_{x[1].lower()}_id" if lower == x[1].lower() else f"{x[1].lower()}_id"
            params = self._path_params((f"{lower}_id", name), (related, x[1]))
            item_path = f"{record_path}{x[3]}/{{{params[1]['name']}}}/"
            extra = {"end": x[3], "target": x[1]}
            add("add", "POST", item_path, {"kind": "message"}, path_params=params, extra=extra)
            add("remove", "DELETE", item_path, {"kind": "message"}, path_params=params, extra=extra)
            add("list", "GET", f"{record_path}{x[3]}/",
                {"kind": "related", "entity": x[1], "key": x[3], "owner_key": f"{lower}_id"},
                path_params=own_id, extra=extra)
        for x in relations.links:
            related = f"related_{x[1].lower()}_id" if lower == x[1].lower() else f"{x[1].lower()}_id"
            params = self._path_params((f"{lower}_id", name), (related, x[1]))
            item_path = f"{record_path}{x[3]}/{{{params[1]['name']}}}/"
            extra = {"end": x[3], "target": x[1], "link": x[4]}
            add("add", "POST", item_path, {"kind": "message"}, path_params=params,
                request={"kind": "link_attributes", "entity": x[4]}, extra=extra)
            add("remove", "DELETE", item_path, {"kind": "message"}, path_params=params, extra=extra)
            add("list", "GET", f"{record_path}{x[3]}/",
                {"kind": "related", "entity": x[1], "key": x[3], "owner_key": f"{lower}_id",
                 "links_key": f"{x[3]}_links", "link_entity": x[4]},
                path_params=own_id, extra=extra)
        for x in relations.one_to_many:
            add("list", "GET", f"{record_path}{x[2]}/",
                {"kind": "related", "entity": x[0], "key": x[2], "owner_key": f"{lower}_id"},
                path_params=own_id, extra={"end": x[2], "target": x[0]})
        return routes

    def _kind_query(self, cls: Class) -> List[dict]:
        """The query parameter of the routes by id of an abstract class whose subclasses number their records
        themselves: which of them is meant, as its records name it. Needed (409) when several have the id."""
        if cls.name not in self.concrete_parents or not cls.specializations():
            return []
        return [{"name": discriminator_name(cls), "type": "str", "default": None, "match": "class"}]

    def _filter_attributes(self, cls: Class) -> List[Property]:
        params = []
        for owner in sorted(cls.all_parents(), key=lambda c: c.name) + [cls]:
            for attribute in sorted(owner.attributes, key=lambda a: a.name):
                if ((attribute.type.name in _SEARCH_TYPES or _is_dated(attribute)
                     or isinstance(attribute.type, Enumeration))
                        and not is_secret_attribute(attribute)
                        and not is_password_field(attribute.name, attribute.type.name)
                        and not attribute.is_derived
                        and not is_shadowed_by_association_end(attribute)):
                    params.append(attribute)
        return params

    def method_routes(self, cls: Class) -> List[dict]:
        if "POST" not in self.http_methods:
            return []
        name, lower = cls.name, cls.name.lower()
        routes = []
        for method in sorted(getattr(cls, "methods", None) or (), key=lambda m: m.name):
            if list_query(cls, method):
                continue
            method_name = clean_method_name(method.name)
            code = self._method_code(cls, method)
            class_level = bool(code) and is_class_level(code)
            implemented = code is None or bool(code)
            response = method_response(cls, class_level)
            params = [self._method_param(parameter) for parameter in sort_by_timestamp(sent_parameters(method))]
            route = {"entity": name, "group": "method", "op": method_name, "method": "POST",
                     "query": [], "parameters": params,
                     "implemented": implemented, "class_level": class_level}
            if class_level:
                route.update(path=f"/{lower}/methods/{method_name}/", path_params=[],
                             body={"kind": "method_params"} if params else None, response=response)
            else:
                own_id = self._path_params((f"{lower}_id", name))
                route.update(path=f"/{lower}/{{{own_id[0]['name']}}}/methods/{method_name}/",
                             path_params=own_id, query=self._kind_query(cls),
                             body={"kind": "method_params"}, response=response)
            routes.append(route)
        return routes

    def _method_code(self, cls: Class, method) -> Optional[str]:
        """The method's route body, or None for a BAL body that does not parse (routed per instance).

        The backend generator refuses such a body (``parse_bal`` raises), so no route serves it
        until the body is fixed; every BAL body that parses is an instance route.
        """
        try:
            if self.code_model is not self.model:
                cls = self.code_model.get_class_by_name(cls.name)
                method = next(coded for coded in cls.methods if coded.name == method.name)
            return method_route_code(self.code_model, cls, method, self.nn_modules)
        except Exception as exc:  # parse_bal and bal_to_rest raise no common base class
            if method.implementation_type.name != "BAL":
                raise
            logger.warning("BAL body of %s.%s does not parse (%s); its route is listed per instance",
                           cls.name, method.name, exc)
            return None

    def _method_param(self, parameter) -> dict:
        type_name = parameter.type.name
        # The route reads each parameter with params.get(...), so none is enforced.
        param = {"name": parameter.name, "type": type_name, "required": False}
        if parameter.default_value is not None:
            param["default"] = str(parameter.default_value)
        if type_name not in _PLAIN_PARAM_TYPES:
            if isinstance(parameter.type, Enumeration):
                param["enum"] = True
            else:
                # The route loads the record by this id (get_<class>), so callers send the id.
                param["type"] = self.pk_type(type_name)
                param["record"] = type_name
        return param

    def build(self) -> dict:
        entities, routes = [], []
        for cls in self.classes:
            relations = _Relations(cls, self.fkeys, self.assoc_by_association)
            entities.append(self.entity(cls, relations))
            routes.extend(self.routes(cls, relations))
            routes.extend(self.method_routes(cls))
        routes.extend(self.system_routes())
        return {
            "contract_version": API_CONTRACT_VERSION,
            "model": self.model.name,
            "base_url": {"env": BASE_URL_ENV, "default": f"http://<host the page was opened on>:{API_PORT}",
                         "port": API_PORT},
            "trailing_slash": True,
            "errors": ERROR_SHAPES,
            "enums": {
                enum.name: [literal.name for literal in sort_by_timestamp(enum.literals)]
                for enum in sorted(self.model.get_enumerations(), key=lambda e: e.name)
            },
            "links": {
                cls.name: {
                    "target": sorted({self.pk_type(end.type.name) for end in cls.association.ends}),
                    "attributes": [
                        _field(attribute.name, attribute.type.name, nullable=attribute.is_optional,
                               required=not attribute.is_optional)
                        for attribute in sort_by_timestamp(cls.attributes)
                        if not is_server_owned_attribute(attribute)
                    ],
                }
                for cls in self.assoc_classes.values()
            },
            "entities": entities,
            "routes": routes,
        }

    def system_routes(self) -> List[dict]:
        return [
            {"entity": None, "group": "system", "op": op, "method": "GET", "path": path, "path_params": [],
             "query": [], "body": None, "response": {"kind": kind}}
            for op, path, kind in (("root", "/", "info"), ("health", "/health", "health"),
                                   ("statistics", "/statistics", "statistics"))
        ]


def build_api_contract(model: DomainModel, http_methods=None, list_search: bool = False,
                       uniform_responses: bool = False, choice: Optional[RouteChoice] = None,
                       accounts: bool = False, sign_in_providers: bool = False) -> dict:
    """The routes ``BackendGenerator`` generates for ``model``, with their parameters and shapes.

    Args:
        model: The domain model the backend is generated from.
        http_methods: The HTTP methods the backend was generated with (default: all four).
        list_search: Whether the backend was generated with ``list_search``.
        uniform_responses: Whether the backend was generated with ``uniform_responses``.
        choice: The routes it was generated with, when options leave some out; it stands for ``http_methods`` then.
        accounts: Whether people sign in: the routes under ``/auth/`` are listed too.
        sign_in_providers: Whether they can with an OpenID provider.
    """
    contract = _ContractBuilder(model, http_methods, list_search, uniform_responses, choice).build()
    if accounts:
        contract["routes"] += _sign_in_routes(sign_in_providers)
    return contract


def _sign_in_routes(providers: bool) -> List[dict]:
    """The routes of ``accounts.py.j2`` and, with ``providers``, of ``sign_in_providers.py.j2``."""
    account = [("id", "int"), ("username", "str"), ("role", '"administrator" | "member"')]
    account += [("provider_only", "bool")] if providers else []
    listed = [*account, ("waiting", "bool")] + (
        [("email", "str | null"), ("email_used", "bool")] if providers else [])
    invitation = [("invitation", "str"), ("expires_at", "str")]
    session = [("access_token", "str"), ("token_type", '"bearer"'), ("expires_at", "str"), ("account", keys_text(account))]
    credentials, role = [_field("username", "str", required=True), _field("password", "str", required=True)], [
        _field("role", "str", required=False)]
    token = [_field("token", "str", required=True)]
    passwords = [_field(name, "str", required=True) for name in ("current_password", "new_password")]
    new_values = [_field(name, "str", nullable=True, required=False) for name in ("role", "password")]
    routes = [
        ("status", "GET", "/status", None, "object", [("sign_up_open", "bool")]),
        ("signUp", "POST", "/sign-up", [*credentials, _field("setup_code", "str", required=False)], "object", session),
        ("signIn", "POST", "/sign-in", credentials, "object", session),
        ("signOut", "POST", "/sign-out", None, "nothing", None),
        ("account", "GET", "/account", None, "object", account),
        ("changePassword", "POST", "/password", passwords, "nothing", None),
        ("invitation", "POST", "/invitation", token, "object", [("username", "str")]),
        ("acceptInvitation", "POST", "/invitation/accept", token + credentials[1:], "object", session),
        ("listAccounts", "GET", "/accounts", None, "objects", listed),
        ("addAccount", "POST", "/accounts", [credentials[0], _field("password", "str", nullable=True, required=False), *role],
         "object", account + [(name, f"{type_} | null") for name, type_ in invitation]),
        ("inviteAgain", "POST", "/accounts/{account_id}/invitation", None, "object", invitation),
        ("changeAccount", "PUT", "/accounts/{account_id}", new_values, "object", account),
        ("removeAccount", "DELETE", "/accounts/{account_id}", None, "nothing", None),
    ]
    if providers:
        email = [_field("email", "str", required=True)]
        exchange = [_field(name, "str", required=True) for name in ("code", "verifier")]
        routes += [
            ("addAccountByEmail", "POST", "/accounts/by-email", email + role, "object", listed),
            ("changeEmail", "PUT", "/accounts/{account_id}/email", email, "object", listed),
            ("providers", "GET", "/providers", None, "objects", [("id", "str"), ("label", "str"), ("start", "str"),
                                                                   ("app_url", "str")]),
            ("providersToSetUp", "GET", "/providers/to-set-up", None, "objects",
             [("id", "str"), ("label", "str"), ("missing", "str[]"), ("redirect_address", "str")]),
            ("startSignIn", "GET", "/providers/{provider_id}/start", None, "redirect", None),
            ("signInCallback", "GET", "/providers/{provider_id}/callback", None, "redirect", None),
            ("exchange", "POST", "/exchange", exchange, "object", session),
        ]
    queries = {"startSignIn": ("challenge",), "signInCallback": ("state", "code", "error")}
    return [
        {"entity": None, "group": "auth", "op": op, "method": method, "path": f"/auth{path}",
         "path_params": [{"name": name, "type": "int" if name == "account_id" else "str"}
                         for name in ("account_id", "provider_id") if f"{{{name}}}" in path],
         "query": [{"name": name, "type": "str", "default": ""} for name in queries.get(op, ())],
         "body": {"kind": "fields", "fields": fields} if fields else None,
         "response": {"kind": kind, **({"keys": [{"name": key, "type": type_} for key, type_ in keys]} if keys else {})}}
        for op, method, path, fields, kind, keys in routes
    ]


def relationship_routes(cls: Class, model: DomainModel, http_methods=None,
                        choice: Optional[RouteChoice] = None) -> List[dict]:
    """The relationship routes of ``cls`` alone, as the contract of ``model`` lists them: none for a
    read-only class."""
    if cls.is_read_only:
        return []
    builder = _ContractBuilder(model, http_methods, choice=choice)
    return builder.relationship_routes(cls, _Relations(cls, builder.fkeys, builder.assoc_by_association))


def class_routes(cls: Class, model: DomainModel, http_methods=None,
                 uniform_responses: bool = False, choice: Optional[RouteChoice] = None) -> tuple[List[dict], List[dict]]:
    """The routes of ``cls`` alone as the contract of ``model`` has them, without those of its methods, and the
    ``<end>_ids`` lists beside a wrapped record (``record_ids`` of the contract's entity)."""
    builder = _ContractBuilder(model, http_methods, uniform_responses=uniform_responses, choice=choice)
    relations = _Relations(cls, builder.fkeys, builder.assoc_by_association)
    return builder.routes(cls, relations), builder.entity(cls, relations)["record_ids"]


def method_response(cls: Class, class_level: bool) -> dict:
    """What the route of a method of ``cls`` answers."""
    if class_level:
        return {"kind": "method_result", "result": "any", "owner_key": "class"}
    return {"kind": "method_result", "result": "str", "owner_key": f"{cls.name.lower()}_id"}


def response_keys(response: dict, record_ids: List[dict]) -> Optional[List[tuple]]:
    """Each key of an answer of the contract with the type of its value, or None for an answer that is a record or a
    list of them. ``API.md`` and ``besser info --class`` both show these. ``record_ids``: those of the record's class."""
    kind, entity = response["kind"], response.get("entity")
    if kind == "wrapped_record":
        return [(response["key"], entity), *((field["name"], f"{field['type']}[]") for field in record_ids)]
    if kind == "object":
        return [(key["name"], key["type"]) for key in response["keys"]]
    if kind == "count":
        return [("count", "int")]
    if kind == "page":
        return [("total", "int"), ("skip", "int"), ("limit", "int"), ("data", f"{entity}[]")]
    if kind == "related":
        keys = [(response["owner_key"], "id"), (f"{response['key']}_count", "int"), (response["key"], f"{entity}[]")]
        if response.get("links_key"):
            keys.append((response["links_key"], f"{response['link_entity']}[]"))
        return keys
    if kind == "message":
        return [("message", "str")]
    if kind == "bulk_create":
        return [("created_count", "int"), ("created_ids", f"{response['id_type']}[]"), ("message", "str")]
    if kind == "bulk_delete":
        return [("deleted_count", "int"), ("not_found", f"{response['id_type']}[]"), ("message", "str")]
    if kind == "method_result":
        return [(response["owner_key"], "..."), ("method", "str"), ("status", '"executed"'), ("result", "..."),
                ("output", "str | null")]
    return None


def keys_text(keys: List[tuple]) -> str:
    """``response_keys`` as one object: ``{"count": int}``."""
    return "{" + ", ".join(f'"{key}": {value}' for key, value in keys) + "}"


# -- API.md ---------------------------------------------------------------------------------------

def _value_type(field: dict, enums: dict) -> str:
    type_name = field["type"]
    if type_name in enums:
        type_name = " | ".join(f'"{literal}"' for literal in enums[type_name])
        if field.get("many"):
            type_name = f"({type_name})"
    if field.get("link"):
        type_name = f"{type_name} or {field['link']} link"
    return type_name + ("[]" if field.get("many") else "")


def _body_keys(fields: List[dict], enums: dict) -> str:
    parts = []
    for field in fields:
        flags = "required" if field.get("required") else "optional"
        if field.get("nullable"):
            flags += ", nullable"
        parts.append(f"`{field['name']}` ({_value_type(field, enums)}, {flags})")
    return ", ".join(parts) or "none"


def _record_keys(fields: List[dict], enums: dict) -> str:
    return ", ".join(
        f"`{field['name']}` {_value_type(field, enums)}{' | null' if field.get('nullable') else ''}"
        for field in fields
    )


def _response_text(response: dict, entities: dict) -> str:
    kind = response["kind"]
    entity = response.get("entity")
    if kind == "records":
        text = f"`{entity}[]` (a JSON array)"
        if response.get("detailed"):
            text += "; with `?detailed=true` each record also carries its relations (see the class)"
        return text
    if kind == "record":
        return f"`{entity}` record"
    keys = response_keys(response, entities[entity]["record_ids"] if kind == "wrapped_record" else [])
    if keys is not None:
        text = f"`{keys_text(keys)}`"
        if kind == "wrapped_record":
            text += f' (the record is under `"{response["key"]}"`)'
        elif kind == "page":
            when = "`detailed=true`" if response.get("detailed") else "`detailed=true` and relations"
            text += f"; with {when} each item of `data` is shaped like GET by id"
        elif kind == "method_result":
            result = "str | null (the return value converted with str())" if response["result"] == "str" else "any"
            text += f"; `result` is {result}"
        return text
    return {"info": '`{"name": str, "version": str, "status": str}`',
            "health": '`{"status": str, "timestamp": str, "database": str}`',
            "statistics": '`{"<class>_count": int, ..., "total_entities": int}`',
            "csv": f"a CSV file: {', '.join(response.get('columns', ()))}",
            "nothing": "nothing (204)", "redirect": "a redirect of the browser",
            "objects": "a JSON array, each "
                       f"`{keys_text([(key['name'], key['type']) for key in response.get('keys', ())])}`"}[kind]


def _body_text(body: Optional[dict], route: dict, contract: dict) -> str:
    if body is None:
        return ""
    kind = body["kind"]
    if kind == "create":
        return f"body `{body['entity']}Create`"
    if kind == "update":
        return f"body `{body['entity']}Update`"
    if kind == "fields":
        return f"body {_body_keys(body['fields'], contract['enums'])}"
    if kind == "create_list":
        return f"body `{body['entity']}Create[]` (a JSON array)"
    if kind == "id_list":
        return f"body `{body['type']}[]` (a JSON array of ids)"
    if kind == "link_attributes":
        attributes = contract["links"][body["entity"]]["attributes"]
        return f"body (optional) {_body_keys(attributes, contract['enums'])}"
    params = ", ".join(
        f"`{p['name']}` ({p.get('record', '') + ' id' if p.get('record') else _value_type(p, contract['enums'])}"
        f"{', default ' + p['default'] if 'default' in p else ''})"
        for p in route["parameters"]
    )
    return (f'body `{{"params": {{...}}}}` with {params}, each optional (the route does not require them; '
            'a number or bool of another type answers 422)')


def render_api_markdown(contract: dict, title: str) -> str:
    """``API.md``: the contract as a compact reference for people and coding agents, headed ``title`` (Markdown)."""
    enums = contract["enums"]
    entities = {entity["name"]: entity for entity in contract["entities"]}
    base = contract["base_url"]
    if "port" in base:
        base_url = [
            f"- Base URL: `{base['env']}`, else port {base['port']} of the host the page was opened on (not a fixed",
            "  `localhost`: on a phone that is the phone). Paths end with `/` except `/health` and `/statistics`.",
        ]
    else:  # a saved version-1 contract: its frontend falls back to the fixed address it states
        base_url = [f"- Base URL: `{base['env']}` (default `{base['default']}`). Paths end with `/` except `/health` and"
                    " `/statistics`."]
    lines = [
        f"# {title}",
        "",
        "Generated from the domain model, like `api_contract.json` (the same facts, machine-readable) and the",
        "frontend's typed client `src/api/generated/client.ts`. Regenerating the backend rewrites this file.",
        "",
        *base_url,
        "- A relation is WRITTEN by its end name holding ids (`project: 3`, `tags: [1, 2]`) and READ back as a",
        "  foreign-key column (`project_id`) on the record that holds it; lists of related records come from the",
        "  relation routes or `?detailed=true`.",
        "- PUT never changes an identifier, also an inherited one: it keeps the stored value and answers 200.",
        "- Errors: a route's own error is `{\"error\": str, \"message\": str | object, \"detail\": str | object}`"
        " (show `detail`);",
        "  request validation (422) is `{\"detail\": [{\"loc\": [..., field], \"msg\": str, \"type\": str}]}`;",
        "  an unexpected failure is a plain-text 500 `Internal Server Error`.",
        "",
    ]
    if enums:
        lines.append("## Enumerations")
        lines.append("")
        lines.extend(f"- `{name}`: " + " | ".join(f'"{literal}"' for literal in literals)
                     for name, literals in enums.items())
        lines.append("")
    routes_by_entity: Dict[Optional[str], List[dict]] = {}
    for route in contract["routes"]:
        routes_by_entity.setdefault(route["entity"], []).append(route)
    for entity in contract["entities"]:
        name = entity["name"]
        key = ", ".join(f"`{part['name']}` ({part['type']})" for part in entity["key"])
        lines += [f"## {name}", ""]
        notes = [n for n, on in (("abstract: no create", entity["abstract"]),
                                 ("read-only: no update, delete or relation routes", entity["read_only"]),
                                 ("association class: addressed by both ends", entity["association_class"])) if on]
        lines.append(f"- Primary key `{entity['primary_key']}` ({entity['id_type']}); path parameter {key}."
                     + (f" {'; '.join(notes).capitalize()}." if notes else ""))
        lines.append(f"- Record (what reads return): {_record_keys(entity['read'], enums)}")
        kept = ", ".join(f"`{field['name']}`" for field in entity["write"] if is_password_field(field["name"], field["type"]))
        put = (f"POST body; PUT takes `{name}Update`, the same keys but {kept}, which it may leave out and never "
               f"changes; PUT replaces every other attribute" if kept else "POST and PUT body; PUT replaces every attribute")
        lines.append(f"- `{name}Create` ({put} and each to-one relation whose key the record holds, and keeps any other "
                     f"relation it leaves out): {_body_keys(entity['write'], enums)}")
        if entity["detailed"]:
            lines.append(f"- `?detailed=true` adds: {_record_keys(entity['detailed'], enums)}")
        lines.append("")
        for route in routes_by_entity.get(name, []):
            lines.append(_route_line(route, contract, entities))
        lines.append("")
    for heading, group in (("System", "system"), ("Sign-in", "auth")):
        listed = [route for route in routes_by_entity.get(None, []) if route["group"] == group]
        if listed:
            lines += [*([""] if group == "auth" else []), f"## {heading}", ""]
            lines += ["Every other route but those of System needs `Authorization: Bearer <access_token>`.", ""] if (
                group == "auth") else []
            lines += [_route_line(route, contract, entities) for route in listed]
    return "\n".join(lines) + "\n"


def _route_line(route: dict, contract: dict, entities: dict) -> str:
    parts = [f"- `{route['method']} {route['path']}`"]
    query = ", ".join(
        f"`{q['name']}` {q['type']}" + (f" = {_json_literal(q['default'])}" if q.get("default") is not None else "")
        + (f" ({q['min']} to {q['max']})" if "max" in q else "")
        + {"contains": " (substring match)", "any text": " (substring match in any text attribute)",
           "ids": " (repeated: only these records)", "from": " (or later)", "to": " (or earlier)",
           "sort": " (attributes, comma-separated, `-` before one for descending)",
           "class": " (the record's class, needed when several have the id: 409)"}.get(q.get("match"), "")
        for q in route["query"]
    )
    if query:
        parts.append(f"query {query}")
    body = _body_text(route["body"], route, contract)
    if body:
        parts.append(body)
    if route["group"] == "method" and not route["implemented"]:
        parts.append("answers 501 until implemented")
    return "; ".join(parts) + f" -> {_response_text(route['response'], entities)}"


def _json_literal(value) -> str:
    return "true" if value is True else "false" if value is False else str(value)
