"""Reject diagrams saved in the legacy v3 editor format.

The JSON -> B-UML converters read only the v4 (React Flow) wire shape,
``{version: '4.x', nodes: [...], edges: [...]}`` (see
``docs/source/migrations/uml-v4-shape.md``). A v3 payload
(``{version: '3.x', elements: {...}, relationships: {...}}``) walks no node
array, so without this guard it converts to an *empty* model and every
endpoint answers 200 with empty code or ``isValid: true``.

The current editor upgrades v3 diagrams on load, so a v3 payload reaching the
backend means a stale client or a hand-made request. It is rejected with a
:class:`LegacyDiagramFormatError` (a ``ConversionError``, so HTTP 400).

GUI (GrapesJS), quantum-circuit and Knowledge Graph diagrams keep their own
formats and are never treated as legacy UML.
"""

from typing import Any, Iterable, Mapping, Optional

from besser.utilities.web_modeling_editor.backend.services.exceptions import (
    ConversionError,
    LegacyDiagramFormatError,
)

# Diagram types whose model is not the UML nodes/edges shape.
NON_UML_DIAGRAM_TYPES = frozenset(
    {"GUINoCodeDiagram", "QuantumCircuitDiagram", "KnowledgeGraphDiagram"}
)

LEGACY_V3_HINT = (
    "open it in the current BESSER web editor (which upgrades it to the v4 "
    "format automatically) and retry, or re-export it from there. If the "
    "editor tab was open before the upgrade, reload the page."
)


def _is_non_uml(model: Mapping[str, Any], diagram_type: Optional[str]) -> bool:
    """The project bucket / ``diagram_type`` decides when one is given, so a
    model cannot exempt itself by its own ``type``; ``model['type']`` is used
    only without one."""
    if diagram_type:
        return diagram_type in NON_UML_DIAGRAM_TYPES
    return model.get("type") in NON_UML_DIAGRAM_TYPES


def _is_empty_v3_stub(model: Mapping[str, Any]) -> bool:
    """A v3 model that declares ``elements`` / ``relationships`` maps (version ``3.x``) but
    holds neither: an empty diagram, which the project converter drops."""
    version = model.get("version")
    if not (isinstance(version, str) and version.strip().startswith("3.")):
        return False
    if "elements" not in model and "relationships" not in model:
        return False
    return not model.get("elements") and not model.get("relationships")


def is_legacy_v3_model(model: Any, diagram_type: Optional[str] = None) -> bool:
    """Return True when ``model`` is a UML diagram in the legacy v3 shape.

    ``nodes`` content decides first: a model with a non-empty ``nodes`` list is
    v4 whatever its ``version`` says (the editor reads it the same way).
    Otherwise a model is legacy when its ``elements`` / ``relationships`` maps
    are populated, when it declares a UML ``type`` and a ``version`` starting
    with ``"3."``, or when it has those maps and no ``nodes`` key. GUI,
    quantum and Knowledge Graph diagrams are never legacy; the version rule
    also needs a ``type`` because GrapesJS GUI models carry their own,
    unrelated ``version`` and no ``type``.
    """
    if not isinstance(model, Mapping):
        return False
    if _is_non_uml(model, diagram_type):
        return False
    nodes = model.get("nodes")
    if isinstance(nodes, list) and nodes:
        return False
    if model.get("elements") or model.get("relationships"):
        return True
    if _is_empty_v3_stub(model):
        # No content to convert: the converters drop an empty diagram anyway.
        return False
    model_type = model.get("type")
    version = model.get("version")
    if (
        isinstance(model_type, str) and model_type
        and isinstance(version, str) and version.strip().startswith("3.")
    ):
        return True
    if "nodes" in model:
        return False
    return "elements" in model or "relationships" in model


def ensure_v4_shape(
    model: Any,
    diagram_type: Optional[str] = None,
    title: Optional[str] = None,
) -> None:
    """Raise :class:`ConversionError` (HTTP 400) when a UML model's ``nodes`` /
    ``edges`` are not lists of objects with a string ``id`` and an object
    ``data``, or an edge's ``source`` / ``target`` is not a string. The
    converters assume this shape and would otherwise fail with a 500."""
    if not isinstance(model, Mapping):
        return
    if _is_non_uml(model, diagram_type):
        return
    what = f"Diagram '{title}'" if title else "The diagram"
    for key in ("nodes", "edges"):
        if key not in model:
            continue
        items = model[key]
        if items is None:
            continue  # null is an empty list (the processors read ``or []``)
        if not isinstance(items, list):
            raise ConversionError(f"{what} is malformed: '{key}' must be a list.")
        for item in items:
            if not isinstance(item, Mapping) or not isinstance(item.get("id"), str):
                raise ConversionError(
                    f"{what} is malformed: every entry of '{key}' must be an object with a string 'id'."
                )
            if item.get("data") is not None and not isinstance(item["data"], Mapping):
                raise ConversionError(f"{what} is malformed: {key[:-1]} '{item['id']}' has a non-object 'data'.")
            if key == "edges" and not all(
                isinstance(item.get(end), str) for end in ("source", "target") if item.get(end) is not None
            ):
                raise ConversionError(f"{what} is malformed: edge '{item['id']}' has a non-string source or target.")


def legacy_v3_message(
    model: Mapping[str, Any],
    diagram_type: Optional[str] = None,
    title: Optional[str] = None,
) -> str:
    """Build the user-facing rejection message for a legacy v3 model."""
    dtype = model.get("type") or diagram_type
    what = "This diagram"
    if title and dtype:
        what = f"Diagram '{title}' ({dtype})"
    elif title:
        what = f"Diagram '{title}'"
    elif dtype:
        what = f"This {dtype}"
    version = model.get("version")
    version_note = f" (version {version})" if isinstance(version, str) and version else ""
    return f"{what} uses the legacy v3 editor format{version_note}, which this backend no longer reads; {LEGACY_V3_HINT}"


def ensure_not_legacy_model(
    model: Any,
    diagram_type: Optional[str] = None,
    title: Optional[str] = None,
) -> None:
    """Raise :class:`LegacyDiagramFormatError` if ``model`` is a legacy v3 UML model."""
    if is_legacy_v3_model(model, diagram_type):
        raise LegacyDiagramFormatError(legacy_v3_message(model, diagram_type, title))


def ensure_not_legacy_payload(
    payload: Any,
    diagram_type: Optional[str] = None,
    title: Optional[str] = None,
) -> None:
    """Check a model nested in a request config, given bare or wrapped as
    ``{title, model: <model>}`` (the converters unwrap the same way)."""
    while isinstance(payload, Mapping):
        ensure_not_legacy_model(payload, diagram_type, title)
        payload = payload.get("model")


def _as_diagram_list(value: Any) -> Iterable[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, Mapping):
        return [value]
    return []


def ensure_project_not_legacy(diagrams: Any) -> None:
    """Check every diagram of a raw project ``diagrams`` map.

    Accepts both the multi-diagram (``{type: [diagram, ...]}``) and the old
    single-diagram (``{type: diagram}``) layouts. Each entry is a
    ``{title, model, ...}`` dict; entries that are not dicts are ignored.
    """
    if not isinstance(diagrams, Mapping):
        return
    for diagram_type, value in diagrams.items():
        for diagram in _as_diagram_list(value):
            if not isinstance(diagram, Mapping):
                continue
            title = diagram.get("title") if isinstance(diagram.get("title"), str) else None
            ensure_diagram_not_legacy(
                diagram.get("model"),
                diagram_type=diagram_type,
                title=title,
                reference=diagram.get("referenceDiagramData"),
            )


def ensure_diagram_not_legacy(
    model: Any,
    diagram_type: Optional[str] = None,
    title: Optional[str] = None,
    reference: Any = None,
) -> None:
    """Check one diagram: its model (legacy format and v4 shape), the model's
    embedded ``referenceDiagramData`` (object diagrams) and a sibling ``reference``."""
    ensure_not_legacy_model(model, diagram_type, title)
    ensure_v4_shape(model, diagram_type, title)
    if isinstance(model, Mapping):
        ensure_not_legacy_reference(model.get("referenceDiagramData"), title)
    ensure_not_legacy_reference(reference, title)


def ensure_not_legacy_reference(reference: Any, title: Optional[str] = None) -> None:
    """Check a ``referenceDiagramData`` payload (a bare model or a ``{model}`` wrapper)."""
    if not isinstance(reference, Mapping):
        return
    inner = reference.get("model")
    model = inner if isinstance(inner, Mapping) else reference
    ref_title = reference.get("title") if isinstance(reference.get("title"), str) else None
    if ref_title is None and title:
        ref_title = f"reference of {title}"
    ensure_not_legacy_model(model, None, ref_title)


def project_holds_legacy_diagrams(document: Any) -> bool:
    """True when a stored model file (a V2 export envelope ``{project: {...}}`` or a bare
    project) holds a UML diagram in the legacy v3 format, e.g. a ``buml/diagrams.json``
    pushed by an editor release before the React Flow one.

    The check never raises: a document that is not a project, or is malformed, is not legacy.
    """
    if not isinstance(document, Mapping):
        return False
    inner = document.get("project")
    project = inner if isinstance(inner, Mapping) else document
    try:
        ensure_project_not_legacy(project.get("diagrams"))
    except LegacyDiagramFormatError:
        return True
    except Exception:  # malformed v4 (ConversionError) or anything unexpected: not legacy
        return False
    return False
