"""The REST routes the backend generator writes for each class, without generating it.

``besser info`` lists them so that a coding agent can call the generated API without reading it.
They follow the conditions of ``templates/router.py.j2`` and ``templates/router_methods.py.j2``,
with every HTTP method enabled (the generator's default): an association class is addressed by the
ids of its two ends and has no bulk routes, a read-only class has no update or delete routes, and
``/search/`` exists only when the class or a parent has an attribute of a primitive type. A class whose
subclasses number their records separately has no route that takes an id. The
relationship routes under ``/x/{x_id}/<end>/`` are those of the API contract (``api_contract.py``).
``tests/generators/backend/test_endpoints.py`` checks each one against the generated routers.
"""

from __future__ import annotations

from besser.BUML.metamodel.structural import AssociationClass, Class, DomainModel
from besser.generators.backend.api_contract import relationship_routes
from besser.generators.backend.api_generator import clean_method_name, is_class_level
from besser.generators.structural_utils import get_pk_py_types, ids_repeat_between_subclasses, path_parameters

# The attribute types ``/search/`` filters on, as ``router.py.j2`` names them.
SEARCHABLE_TYPES = ("str", "string", "int", "integer", "float", "bool", "boolean")


def _is_searchable(cls: Class) -> bool:
    """Whether ``router.py.j2`` writes a ``/search/`` route: an own or inherited primitive attribute.
    The type is read leniently: ``besser info`` describes invalid models too."""
    return any(getattr(attribute.type, "name", None) in SEARCHABLE_TYPES
               for owner in (cls, *cls.all_parents()) for attribute in owner.attributes)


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


def class_endpoints(cls: Class, model: DomainModel) -> list[str]:
    """The method and path of each create, read, update, delete, bulk, count, paginated, search,
    relationship and method route the backend generator writes for ``cls`` of ``model``."""
    path = f"/{cls.name.lower()}/"
    item = _item_path(cls, get_pk_py_types(model))
    by_id = not ids_repeat_between_subclasses(cls)
    routes = [f"POST {path}", f"GET {path}"]
    if by_id:
        routes.append(f"GET {item}")
    if by_id and not cls.is_read_only:
        routes += [f"PUT {item}", f"DELETE {item}"]
    if not isinstance(cls, AssociationClass):
        routes.append(f"POST {path}bulk/")
        if by_id:
            routes.append(f"DELETE {path}bulk/")
    routes += [f"GET {path}count/", f"GET {path}paginated/"]
    if _is_searchable(cls):
        routes.append(f"GET {path}search/")
    routes += [f"{route['method']} {route['path']}" for route in relationship_routes(cls, model)]
    for method in sorted(cls.methods, key=lambda method: method.name):
        class_level = is_class_level(getattr(method, "code", "") or "")
        if class_level or by_id:
            routes.append(f"POST {path if class_level else item}methods/{clean_method_name(method.name)}/")
    return routes

