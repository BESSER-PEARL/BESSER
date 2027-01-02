"""The REST routes the backend generator writes for each class, without generating it.

``besser info`` lists them so that a coding agent can call the generated API without reading it.
They follow the conditions of ``templates/router.py.j2`` and ``templates/router_methods.py.j2``: an association
class is addressed by the ids of its two ends and has no bulk routes, a read-only class has no update or delete
routes, an abstract class no route that creates, and ``/search/`` exists only when the class or a parent has an
attribute it filters on. The relationship routes under ``/x/{x_id}/<end>/`` are those of the API contract (``api_contract.py``).
The generator's ``http_methods`` and ``extra_routes`` (a ``RouteChoice``) leave routes out.
``tests/generators/backend/test_endpoints.py`` checks each one against the generated routers.
"""

from __future__ import annotations

from typing import Collection

from besser.BUML.metamodel.structural import AssociationClass, Class, DomainModel, Method, Property
from besser.generators.backend.api_contract import (
    class_routes, keys_text, method_response, relationship_routes, response_keys,
)
from besser.generators.backend.api_generator import clean_method_name, is_class_level
from besser.generators.backend.list_queries import ListQuery, list_queries
from besser.generators.backend.route_choice import RouteChoice
from besser.generators.rest_api.rest_api_generator import BACKEND_HTTP_METHODS
from besser.generators.structural_utils import (
    get_pk_py_types, is_password_field, is_secret_attribute, is_shadowed_by_association_end, path_parameters,
)

# The attribute types ``/search/`` filters on, as ``router.py.j2`` names them.
SEARCHABLE_TYPES = ("str", "string", "int", "integer", "float", "bool", "boolean")


def searchable_attributes(cls: Class) -> list[Property]:
    """The attributes for which ``router.py.j2`` writes a ``/search/`` route: own or inherited primitive ones, but no
    stored secret or password, no derived one and none an association end stands for.
    The type is read leniently: ``besser info`` describes invalid models too."""
    return [attribute for owner in (cls, *cls.all_parents()) for attribute in owner.attributes
            if getattr(attribute.type, "name", None) in SEARCHABLE_TYPES and not is_secret_attribute(attribute)
            and not is_password_field(attribute.name, attribute.type.name)
            and not attribute.is_derived and not is_shadowed_by_association_end(attribute)]


def _item_path(cls: Class, pk_types: dict[str, str]) -> str:
    """The path of one instance: its id, or for an association class the ids of its two ends, sorted by
    end name, with ``:int`` when the end's class has an integer primary key."""
    path = f"/{cls.name.lower()}/"
    if not isinstance(cls, AssociationClass):
        return f"{path}{{{path_parameters(f'{cls.name.lower()}_id')[0]}}}/"
    ends = sorted(cls.association.ends, key=lambda end: end.name)
    segments = [f"{{{name}{':int' if pk_types.get(getattr(end.type, 'name', None), 'int') == 'int' else ''}}}"
                for end, name in zip(ends, path_parameters(*(f"{end.name}_id" for end in ends)))]
    return f"{path}{'/'.join(segments)}/"


def _runs_on_class(method: Method) -> bool:
    """Whether the route of ``method`` has no record id: only Python code can say so (see ``method_route_code``)."""
    return method.implementation_type.name == "CODE" and is_class_level(method.code)


def _ordinary_methods(cls: Class, queries: list[ListQuery]) -> list[Method]:
    """The methods with a route of their own: all but those that declare the addresses ``queries``."""
    declared = {query.name for query in queries}
    return sorted((method for method in cls.methods if method.name not in declared), key=lambda method: method.name)


def class_endpoints(cls: Class, model: DomainModel,
                    http_methods: Collection[str] | None = None, choice: RouteChoice | None = None) -> list[str]:
    """The method and path of each create, read, update, delete, bulk, count, paginated, search,
    relationship and method route the backend generator writes for ``cls`` of ``model`` with ``http_methods``
    (None: all), or those of ``choice``, which stands for them."""
    http_methods = choice.core_methods if choice else http_methods or BACKEND_HTTP_METHODS
    path = f"/{cls.name.lower()}/"
    item = _item_path(cls, get_pk_py_types(model))
    creates = [] if cls.is_abstract else [f"POST {path}"]
    routes = [*creates, f"GET {path}", f"GET {item}"]
    if not cls.is_read_only:
        routes += [f"PUT {item}", f"DELETE {item}"]
    if not isinstance(cls, AssociationClass):
        routes += [f"{create}bulk/" for create in creates]
        routes += [] if cls.is_read_only else [f"DELETE {path}bulk/"]
    routes += [f"GET {path}count/", f"GET {path}paginated/"]
    if searchable_attributes(cls):
        routes.append(f"GET {path}search/")
    if choice:
        extra = {"bulk": "bulkCreate", "paginated": "page"}
        routes = [f"{method} {asked}" for method, asked in (route.split(" ", 1) for route in routes) if choice.serves(
            {"group": "crud", "op": extra.get(asked[len(path):].strip("/")), "method": method, "path": asked})]
    routes = [route for route in routes if choice or route.partition(" ")[0] in http_methods]
    queries = list_queries(cls)
    routes += [f"GET {query.path}" for query in queries if "GET" in http_methods]
    routes += [f"{route['method']} {route['path']}" for route in relationship_routes(cls, model, http_methods, choice)]
    for method in _ordinary_methods(cls, queries) if "POST" in http_methods else ():
        target = path if _runs_on_class(method) else item
        routes.append(f"POST {target}methods/{clean_method_name(method.name)}/")
    return routes


def class_answers(cls: Class, model: DomainModel, http_methods: Collection[str] | None = None,
                  uniform_responses: bool = False, choice: RouteChoice | None = None) -> list[str]:
    """What each route of ``cls`` answers, with the keys the API contract has for it (``response_keys``), routes with the
    same answer together: ``POST /book/, PUT /book/{book_id}/: {"book": object, "author_ids": [...]}``.

    ``<end>`` stands for each to-many end, except one linked over an association class: its answer has the links too, so it
    is named. A method without code is left out: its route answers 501."""
    routes, record_ids = class_routes(cls, model, http_methods, uniform_responses, choice)
    records = {type_.name for type_ in model.get_classes()}

    def shown(value: str) -> str:
        if value in records:
            return "object"
        if value.endswith("[]"):
            return "[object, ...]" if value[:-2] in records else "[...]"
        return value

    asked: dict[str, list[str]] = {}

    def add(route: str, response: dict, end: str | None = None) -> None:
        keys = response_keys(response, record_ids)
        if response["kind"] == "csv":
            answer = f"CSV of {', '.join(response['columns'])}"
        elif response["kind"] == "objects":
            answer = f"[{keys_text([(key['name'], key['type']) for key in response['keys']])}, ...]"
        elif keys is None:
            answer = "[object, ...]" if response["kind"] == "records" else "the object itself"
        else:
            answer = keys_text([(f"<end>{key[len(end):]}" if end and key in (end, f"{end}_count") else key, shown(value))
                                for key, value in keys])
        if route not in asked.setdefault(answer, []):
            asked[answer].append(route)

    for route in routes:
        path, end = route["path"], route.get("end")
        if route["group"] == "relation" and not route["response"].get("links_key"):
            own = path[:path.index("}/") + 2]
            path = f"{own}<end>/" if route["op"] == "list" else f"{own}<end>/{{id}}/"
        else:
            end = None
        add(f"{route['method']} {path}", route["response"], end)
    for method in _ordinary_methods(cls, list_queries(cls)) if "POST" in (choice.core_methods if choice else http_methods or BACKEND_HTTP_METHODS) else ():
        kind = method.implementation_type.name
        if kind == "NEURAL_NETWORK" or (kind in ("CODE", "BAL") and method.code):
            class_level = _runs_on_class(method)
            target = f"/{cls.name.lower()}/" if class_level else _item_path(cls, get_pk_py_types(model))
            add(f"POST {target}methods/<method>/", method_response(cls, class_level))
    return [f"{', '.join(texts)}: {answer}" for answer, texts in asked.items()]
