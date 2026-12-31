"""Helpers for reading the v4 ``{nodes[], edges[]}`` wire shape.

The v4 React-Flow wire shape is a flat list of nodes and edges (see
``docs/source/migrations/uml-v4-shape.md``). These helpers read a single
v4 node and never mutate their input.
"""

from __future__ import annotations

from besser.BUML.metamodel.structural import Metadata
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError

# The editor's sticky notes and the edges that tie them to an element; the second names are the legacy ones.
COMMENT_NODE_TYPES = ("comment", "Comments")
COMMENT_LINK_TYPES = ("CommentLink", "Link")

_ROWS, _OBJECT, _TEXT, _KEY = "a list of objects", "an object", "text", "text or a number"
_ANY = ""  # anything: only what it holds is checked
#: What the fields that hold the structure of a class or object diagram are in its JSON.
_DIAGRAM_SHAPES = {
    "title": _TEXT, "model": _OBJECT, "nodes": _ROWS, "edges": _ROWS, "data": _OBJECT, "position": _OBJECT,
    "attributes": _ROWS, "methods": _ROWS, "parameters": _ANY, "id": _KEY, "name": _TEXT,
    "stereotype": _TEXT, "sourceRole": _TEXT, "targetRole": _TEXT, "classId": _KEY, "attributeId": _KEY,
    "associationId": _KEY, "associationEnd": _TEXT,
}
#: The same of the pages of a GUI diagram.
GUI_SHAPES = {
    "pages": _ROWS, "frames": _ROWS, "component": _OBJECT, "components": "a list or text", "attributes": _OBJECT,
    "styles": _ROWS, "name": _KEY,
}


def node_data(node: dict) -> dict:
    """Return the ``data`` dict of a node (always a dict, never ``None``)."""
    data = node.get("data")
    return data if isinstance(data, dict) else {}


def append_description(element, text: str) -> None:
    """Add ``text`` as a line of its own to the description in the metadata of ``element``."""
    if not element.metadata:
        element.metadata = Metadata(description=text)
    else:
        element.metadata.description = "\n".join(filter(None, (element.metadata.description, text)))


def apply_comments(nodes: list, edges: list, model, elements_by_id: dict) -> None:
    """Keep the sticky notes of a diagram as descriptions: a note linked to elements (``elements_by_id``, by node
    id) on each of them, any other on ``model``."""
    texts = {node.get("id"): node_data(node).get("name") for node in nodes if node.get("type") in COMMENT_NODE_TYPES}
    linked: dict = {}
    for edge in edges:
        if edge.get("type") in COMMENT_LINK_TYPES:
            for note, element in ((edge.get("source"), edge.get("target")), (edge.get("target"), edge.get("source"))):
                if note in texts and element in elements_by_id:
                    linked.setdefault(note, []).append(elements_by_id[element])
    for note, text in texts.items():
        if text:
            for element in linked.get(note) or [model]:
                append_description(element, text)


def node_bounds(node: dict) -> dict:
    """Reconstruct the v3-style ``{x, y, width, height}`` bounds for a node.

    Some converters still want bounds for layout-preserving round-trips;
    this helper makes the v3 shape available without re-encoding logic
    everywhere.
    """
    pos = node.get("position") or {}
    width = node.get("width", 0)
    height = node.get("height", 0)
    measured = node.get("measured") or {}
    return {
        "x": pos.get("x", 0),
        "y": pos.get("y", 0),
        "width": width or measured.get("width", 0),
        "height": height or measured.get("height", 0),
    }


def absolute_bounds(node: dict, nodes_by_id: dict) -> dict:
    """``node_bounds`` with the position made absolute.

    A v4 ``position`` is relative to the ``parentId`` node, so the ancestors'
    positions are added (cycle-safe). Converters stash absolute bounds in the
    metamodel ``layout``, as v3 and diagram-interchange formats do.
    """
    bounds = node_bounds(node)
    seen = {node.get("id")}
    parent = nodes_by_id.get(node.get("parentId"))
    while parent is not None and parent.get("id") not in seen:
        seen.add(parent.get("id"))
        position = parent.get("position") or {}
        bounds["x"] += position.get("x", 0)
        bounds["y"] += position.get("y", 0)
        parent = nodes_by_id.get(parent.get("parentId"))
    return bounds


def edge_layout(edge: dict) -> dict:
    """Opaque layout stash for an edge: id, absolute points, handles, routing flag."""
    data = edge.get("data") if isinstance(edge.get("data"), dict) else {}
    return {
        "id": edge.get("id"),
        "points": data.get("points") or [],
        "source_direction": edge.get("sourceHandle"),
        "target_direction": edge.get("targetHandle"),
        "isManuallyLayouted": data.get("isManuallyLayouted", False),
    }


def node_layout(node: dict, nodes_by_id: dict) -> dict:
    """Opaque layout stash for a node of a Component / Deployment diagram.

    ``id``, ``parentId``, absolute ``bounds``, the stereotype header flag as
    ``displayStereotype`` (the key v8.1 ``.py`` exports already use) and colours.
    """
    data = node_data(node)
    layout = {
        "id": node.get("id"),
        "parentId": node.get("parentId"),
        "bounds": absolute_bounds(node, nodes_by_id),
    }
    header = data.get("isComponentSubsystemHeaderShown", data.get("isComponentHeaderShown"))
    if header is not None:
        layout["displayStereotype"] = bool(header)
    for style_key in ("fillColor", "strokeColor", "textColor", "highlight"):
        if style_key in data:
            layout[style_key] = data[style_key]
    if data.get("shownTags"):
        layout["shown_tags"] = list(data["shownTags"])
    return layout


def reject_wrong_shapes(value: object, shapes: dict[str, str], owner: str = "the diagram", ids: tuple = ()) -> None:
    """Raise ``ConversionError`` for a field of ``value`` that is not what ``shapes`` says, naming the field and
    the element it belongs to. An empty value passes: the converters read it as an absent one."""
    if isinstance(value, list):
        for item in value:
            reject_wrong_shapes(item, shapes, owner, ids)
    if not isinstance(value, dict):
        return
    name, own_id = value.get("name"), value.get("id")
    if isinstance(own_id, str):
        owner, ids = f"the element '{own_id}'", (own_id, *ids)
    if isinstance(name, str) and name:
        owner = f"'{name}'"
    for key, shape in shapes.items():
        field = value.get(key)
        if not field:
            continue
        fits = {
            _ANY: True, _ROWS: isinstance(field, list) and all(isinstance(item, dict) for item in field),
            _OBJECT: isinstance(field, dict), _TEXT: isinstance(field, str), _KEY: isinstance(field, (str, int, float)),
        }.get(shape, isinstance(field, (list, str)))
        if not fits:
            raise ConversionError(f"'{key}' of {owner} has to be {shape} in the JSON of the diagram.", ids)
        reject_wrong_shapes(field, shapes, owner, ids)


def reject_unreadable_model(json_data: object, diagram_type: str) -> None:
    """Raise ``ConversionError`` for a legacy v3 or malformed diagram, which
    would otherwise convert to an empty or broken model."""
    # Lazy: the validators package imports modules that import the converters.
    from besser.utilities.web_modeling_editor.backend.services.validators.legacy_format import (
        ensure_diagram_not_legacy,
    )
    if isinstance(json_data, dict):
        title = json_data.get("title") if isinstance(json_data.get("title"), str) else None
        ensure_diagram_not_legacy(json_data.get("model"), diagram_type=diagram_type, title=title)
        if diagram_type in ("ClassDiagram", "ObjectDiagram"):
            reject_wrong_shapes(json_data, _DIAGRAM_SHAPES)
