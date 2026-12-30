"""The REST routes the backend generator writes for each class, without generating it.

``besser info`` lists them so that a coding agent can call the generated API without reading it.
They follow the conditions of ``templates/router.py.j2`` and ``templates/router_methods.py.j2``: an association
class is addressed by the ids of its two ends and has no bulk routes, a read-only class has no update or delete
routes, an abstract class no route that creates, and ``/search/`` exists only when the class or a parent has an
attribute it filters on. The relationship routes under ``/x/{x_id}/<end>/`` are those of the API contract (``api_contract.py``).
The generator's ``http_methods`` leave out the routes of the other methods, except that the relationship routes are always there.
``tests/generators/backend/test_endpoints.py`` checks each one against the generated routers.
"""

from __future__ import annotations

from typing import Collection

from besser.BUML.metamodel.structural import AssociationClass, Class, DomainModel, Property
from besser.generators.backend.api_contract import record_routes, relationship_routes
from besser.generators.backend.api_generator import clean_method_name, is_class_level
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


def class_endpoints(cls: Class, model: DomainModel,
                    http_methods: Collection[str] | None = None) -> list[str]:
    """The method and path of each create, read, update, delete, bulk, count, paginated, search,
    relationship and method route the backend generator writes for ``cls`` of ``model`` with ``http_methods``
    (None: all)."""
    http_methods = http_methods or BACKEND_HTTP_METHODS
    path = f"/{cls.name.lower()}/"
    item = _item_path(cls, get_pk_py_types(model))
    creates = [] if cls.is_abstract else [f"POST {path}"]
    routes = [*creates, f"GET {path}", f"GET {item}"]
    if not cls.is_read_only:
        routes += [f"PUT {item}", f"DELETE {item}"]
    if not isinstance(cls, AssociationClass):
        routes += [*(f"{create}bulk/" for create in creates), f"DELETE {path}bulk/"]
    routes += [f"GET {path}count/", f"GET {path}paginated/"]
    if searchable_attributes(cls):
        routes.append(f"GET {path}search/")
    routes = [route for route in routes if route.partition(" ")[0] in http_methods]
    routes += [f"{route['method']} {route['path']}" for route in relationship_routes(cls, model)]
    for method in sorted(cls.methods, key=lambda method: method.name) if "POST" in http_methods else ():
        target = path if is_class_level(getattr(method, "code", "") or "") else item
        routes.append(f"POST {target}methods/{clean_method_name(method.name)}/")
    return routes


def class_answers(cls: Class, model: DomainModel, http_methods: Collection[str] | None = None,
                  uniform_responses: bool = False) -> list[str]:
    """What the routes that list, create, read and update the records of ``cls`` answer, as the API contract has it,
    routes with the same answer together: ``POST /book/, PUT /book/{book_id}/: {"book": object, "author_ids": [...]}``."""
    routes, ids = record_routes(cls, model, http_methods, uniform_responses)
    wrapped = ", ".join([f'"{cls.name.lower()}": object', *(f'"{name}": [...]' for name in ids)])
    asked: dict[str, list[str]] = {}
    for route in routes:
        response, path = route["response"], route["path"]
        if response["kind"] == "related":  # one line for all ends
            end = response["key"]
            path = f"{path[:-len(end) - 1]}<end>/"
            answer = f'{{"{response["owner_key"]}": id, "<end>_count": int, "<end>": [object, ...]}}'
        else:
            answer = {"wrapped_record": f"{{{wrapped}}}", "records": "[object, ...]"}.get(
                response["kind"], "the object itself")
        text = f"{route['method']} {path}"
        if text not in asked.setdefault(answer, []):
            asked[answer].append(text)
    return [f"{', '.join(texts)}: {answer}" for answer, texts in asked.items()]
