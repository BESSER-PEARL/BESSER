"""The extra addresses of a class's list that the model declares: its records as a CSV file, or a count, sum, average
and share for each value of a field.

Each is a method of the class, so every editor and generator of the model keeps it. Its docstring has the address, under
``/<class>/`` unless it starts with a slash, and what it answers; its body the columns::

    def export(self):
        \"\"\"GET export/ as csv\"\"\"
        return {"number": self.number, "customer": self.customer.name}

    def summary(self):
        \"\"\"GET summary/ as summary\"\"\"
        return {"status": self.status, "total": self.total}

A summary has a row for each value of its first column and measures the second one, if it has one. Any other method is an
ordinary one (``router_methods.py.j2``). ``besser model add-export`` and ``add-summary`` write these.
"""

from __future__ import annotations

import ast
import copy
import logging
import re
from typing import NamedTuple, Optional

from besser.BUML.metamodel.structural import AssociationClass, Class, DomainModel, Method, Property
from besser.generators.structural_utils import (
    get_pk_py_types, is_many_valued, is_password_field, is_secret_attribute, is_shadowed_by_association_end,
)

logger = logging.getLogger(__name__)

_ADDRESS = re.compile(r"GET (\S+) as (csv|summary)")
#: What a summary row says of each group, besides the value it is for.
SUMMARY_KEYS = ("count", "sum", "average", "share")


class Column(NamedTuple):
    """One column: an attribute of the record, or of the one record that ``end`` leads to. ``attribute`` is None for the
    ``id`` of a class without a key of its own."""

    label: str
    end: Optional[Property]
    attribute: Optional[Property]


class ListQuery(NamedTuple):
    """A declared address of a class's list."""

    name: str
    kind: str
    path: str
    columns: list[Column]

    def response(self, model: DomainModel, cls: Class) -> dict:
        """What the address answers, as the API contract says it."""
        if self.kind == "csv":
            return {"kind": "csv", "columns": [column.label for column in self.columns]}
        group, *measured = self.columns
        holder = group.end.type if group.end else cls
        keys = [(group.label, group.attribute.type.name if group.attribute else get_pk_py_types(model).get(holder.name, "int")),
                ("count", "int"), *((("sum", "float"), ("average", "float")) if measured else ()), ("share", "float")]
        return {"kind": "objects", "keys": [{"name": name, "type": type_name} for name, type_name in keys]}


def is_hidden(attribute: Property) -> bool:
    """Whether no list answers the attribute, or none filters by it: a password or another stored secret."""
    return is_password_field(attribute.name, attribute.type.name) or is_secret_attribute(attribute)


def to_one_ends(cls: Class) -> list[Property]:
    """The association ends that lead from a record of ``cls`` to one other record."""
    ends = [end for end in cls.all_association_ends() if end.multiplicity.max == 1 and end.is_navigable]
    return sorted([*ends, *(cls.association.ends if isinstance(cls, AssociationClass) else ())], key=lambda end: end.name)


def column_at(cls: Class, label: str, path: str) -> Optional[Column]:
    """The column that shows ``path`` (``total``, ``customer.name``, ``id``), or None when it leads to no value."""
    first, _, rest = path.partition(".")
    end = next((end for end in to_one_ends(cls) if end.name == first), None) if rest else None
    if rest and end is None:
        return None
    shown, name = (end.type, rest) if end else (cls, first)
    attribute = next((found for found in shown.all_attributes() if found.name == name
                      and not is_shadowed_by_association_end(found)), None)
    own_key = any(found.is_id for found in shown.all_attributes()) or isinstance(shown, AssociationClass)
    return Column(label, end, attribute) if attribute is not None or (name == "id" and not own_key) else None


def query_code(name: str, address: str, kind: str, paths: dict[str, str]) -> str:
    """The code of the method that declares the address, with the columns ``{label: path}``."""
    shown = ", ".join(f"{_text(label)}: self.{path}" for label, path in paths.items())
    return f'def {name}(self):\n    """GET {address} as {kind}"""\n    return {{{shown}}}\n'


def _text(label: str) -> str:
    return '"' + label.replace("\\", "\\\\").replace('"', '\\"') + '"'


def declared(method: Method) -> Optional[tuple[str, str, dict[str, str]]]:
    """The address, kind and ``{label: path}`` a method declares; None for an ordinary method."""
    if not method.code or method.implementation_type.name != "CODE" or " as " not in method.code:
        return None
    try:
        function, = ast.parse(method.code).body
        address = _ADDRESS.fullmatch(ast.get_docstring(function) or "")
        _, answer = function.body
        paths = {key.value: ast.unparse(value) for key, value in zip(answer.value.keys, answer.value.values)}
    except (SyntaxError, ValueError, TypeError, AttributeError):
        return None
    if address is None or not paths or not all(
            isinstance(label, str) and re.fullmatch(r"self(\.\w+){1,2}", path) for label, path in paths.items()):
        return None
    return address[1], address[2], {label: path.removeprefix("self.") for label, path in paths.items()}


def renamed_query(method: Method, element: object, new: str) -> Optional[str]:
    """The code of ``method`` once ``element`` of its model is called ``new``; None when it declares no address."""
    found = declared(method)
    if found is None:
        return None
    address, kind, paths = found
    renamed = {}
    for label, path in paths.items():
        column = column_at(method.owner, label, path)
        members = [member for member in (column.end, column.attribute) if member is not None] if column else []
        renamed[new if label == getattr(element, "name", None) and element in members else label] = ".".join(
            new if member is element else member.name for member in members) or path
    return query_code(new if method is element else method.name, address, kind, renamed)


def list_query(cls: Class, method: Method, warn: bool = False) -> Optional[ListQuery]:
    """The address ``method`` of ``cls`` declares; None for an ordinary method. A password or another secret is no
    column. ``warn``: log what is left out."""
    found = declared(method)
    if found is None:
        return None
    address, kind, paths = found
    columns = [column_at(cls, label, path) for label, path in paths.items()]
    problem = next((f"it reads self.{path}, which leads to no value" for column, path in zip(columns, paths.values())
                    if column is None), None)
    hidden = [column for column in columns if column and column.attribute is not None and is_hidden(column.attribute)]
    if not problem and kind == "summary":
        problem = summary_problem(columns)
    elif not problem:
        columns = [column for column in columns if column not in hidden]
        problem = None if columns else "it has no column that may be shown"
    if warn and (problem or hidden):
        logger.warning("%s.%s: %s", cls.name, method.name, f"{problem}, so it is no address but an ordinary method"
                       if problem else f"{', '.join(column.label for column in hidden)} is left out, a stored secret")
    path = address if address.startswith("/") else f"/{cls.name.lower()}/{address}"
    return None if problem else ListQuery(method.name, kind, path, columns)


def summary_problem(columns: list[Column]) -> Optional[str]:
    """Why ``columns`` make no summary, or None when they do."""
    group, measured = columns[0], columns[1:]
    for column in columns:
        if column.attribute is not None and is_hidden(column.attribute):
            return f"{column.label} is a stored secret"
        if column.attribute is not None and is_many_valued(column.attribute):
            return f"{column.label} holds several values"
    if group.label in SUMMARY_KEYS:
        return f"each row has a '{group.label}' of its own"
    if len(measured) > 1:
        return "it measures more than one column"
    if measured and (measured[0].end or getattr(measured[0].attribute, "type", None) is None
                     or measured[0].attribute.type.name not in ("int", "integer", "float")):
        return f"{measured[0].label} is no number of the class"
    return None


def list_queries(cls: Class, warn: bool = False) -> list[ListQuery]:
    """The addresses the methods of ``cls`` declare, by name."""
    found = [list_query(cls, method, warn) for method in sorted(cls.methods, key=lambda method: method.name)]
    return [query for query in found if query]


def without_list_queries(model: DomainModel) -> DomainModel:
    """``model`` with its ordinary methods only: itself, or a copy when a method declares an address."""
    if not any(list_queries(cls) for cls in model.get_classes()):
        return model
    model = copy.deepcopy(model)
    for cls in model.get_classes():
        cls.methods = {method for method in cls.methods if list_query(cls, method) is None}
    return model
