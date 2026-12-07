"""Component diagram conversion: ComponentModel -> WME JSON.

``component_object_to_json`` is a pure metamodel-object -> JSON walk, the
inverse of ``json_to_buml.component_diagram_processor``.
``component_buml_to_json(content)`` loads a BUML file produced by
``component_model_to_code`` and converts the model it defines.
"""

import logging
from typing import Optional

from besser.BUML.metamodel.uml_component import (
    AgentCategory,
    AgenticComponent,
    AgenticComponentModel,
    AgenticEdge,
    AgenticEdgeKind,
    CollaborationDirection,
    Component,
    ComponentDependency,
    ComponentModel,
    Database,
    Interface,
    InterfaceProvided,
    InterfaceRequired,
    LLM,
    Locality,
    RAG,
    Skill,
    Subsystem,
    Tool,
    validate_agentic_edges,
)
from besser.BUML.metamodel.uml_component._stereotypes import tokenise_component_stereotype
from besser.utilities.utils import sort_by_timestamp
from besser.utilities.web_modeling_editor.backend.services.converters.component_legacy import (
    drop_legacy_reverse_collaborations,
    legacy_edge_successor,
)
from besser.utilities.web_modeling_editor.backend.services.converters.stereotype_tokens import (
    format_agentic_edge_stereotype,
    format_component_stereotype,
    format_component_subtype_stereotype,
    validate_component_role_tokens,
)
from besser.utilities.web_modeling_editor.backend.services.converters.element_ids import element_id_taker
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json._safe_buml_loader import (
    safe_load_buml,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import (
    ConversionError,
)

logger = logging.getLogger(__name__)


def component_object_to_json(model: ComponentModel) -> dict:
    """Convert a ``ComponentModel`` into a WME Component diagram (JSON dict).

    Args:
        model: The ``ComponentModel`` to convert.

    Returns:
        dict: WME ``UMLModel`` envelope with ``elements`` and ``relationships``.
    """
    if not isinstance(model, ComponentModel):
        raise ConversionError(
            f"component_object_to_json expects a ComponentModel, "
            f"got {type(model).__name__}."
        )

    errors = validate_agentic_edges(model, raise_exception=False)
    if errors:
        raise ConversionError("\n".join(errors))

    elements: dict = {}
    relationships: dict = {}
    id_map: dict = {}

    take_id = element_id_taker()

    def id_for(obj) -> str:
        if obj not in id_map:
            id_map[obj] = take_id(obj)
        return id_map[obj]

    # Every component, including those reachable only through a Subsystem.
    components = sort_by_timestamp(model.all_components())
    interfaces = sort_by_timestamp(model.interfaces)
    model_relationships = sort_by_timestamp(model.relationships)

    # Pre-mint ids in deterministic order so element / relationship ordering
    # in the output is stable.
    for c in components:
        id_for(c)
    for iface in interfaces:
        id_for(iface)
    for rel in model_relationships:
        id_for(rel)

    for component in components:
        elements[id_for(component)] = _emit_component_entry(component, id_for)

    # Interfaces (free-standing — Component-diagram model holds them at root)
    for interface in interfaces:
        elements[id_for(interface)] = _emit_interface_entry(interface, id_for)

    for rel in model_relationships:
        relationships[id_for(rel)] = _emit_relationship_entry(rel, id_for)

    size = _compute_size(elements)

    return {
        "version": "3.0.0",
        "type": "ComponentDiagram",
        "size": size,
        "interactive": {"elements": {}, "relationships": {}},
        "elements": elements,
        "relationships": relationships,
        "assessments": {},
    }


def _emit_component_entry(component: Component, id_for) -> dict:
    """Emit a Component / Subsystem / Skill / Tool node entry."""
    layout = component.layout or {}
    if isinstance(component, Subsystem):
        wme_type = layout.get("wme_type") or "Subsystem"
    else:
        wme_type = layout.get("wme_type") or "Component"
    bounds = layout.get("bounds") or _default_component_bounds(wme_type)
    entry = {
        "id": id_for(component),
        "name": component.name,
        "type": wme_type,
        "owner": id_for(component.parent) if component.parent is not None else None,
        "bounds": bounds,
    }
    # Skill/Tool/LLM/Database/RAG get the subtype-promotion token in front;
    # the editor's «subsystem» / «component» defaults ride along as free-form
    # stereotypes.
    if isinstance(component, Subsystem):
        stereotype = format_component_stereotype(component)
    else:
        stereotype = format_component_subtype_stereotype(component)
    if isinstance(component, AgenticComponent):
        try:
            validate_component_role_tokens(tokenise_component_stereotype(stereotype))
        except ValueError as exc:
            raise ConversionError(f"Component '{component.name}': {exc}") from exc
    if stereotype:
        entry["stereotype"] = stereotype
        entry["displayStereotype"] = bool(layout.get("displayStereotype", True))
    if wme_type == "Component":
        # The editor's Component element carries the cross-diagram links.
        entry["realizes"] = list(component.realizes)
        entry["processModelRefs"] = list(component.process_model_refs)
        if component.agent_model_ref is not None:
            entry["agentModelRef"] = component.agent_model_ref
    return entry


def _emit_interface_entry(interface: Interface, id_for) -> dict:
    """Emit a ComponentInterface entry."""
    layout = interface.layout or {}
    wme_type = layout.get("wme_type") or "ComponentInterface"
    bounds = layout.get("bounds") or {"x": 0, "y": 0, "width": 20, "height": 20}
    return {
        "id": id_for(interface),
        "name": interface.name,
        "type": wme_type,
        "owner": layout.get("owner"),
        "bounds": bounds,
    }


def _emit_relationship_entry(rel, id_for) -> dict:
    """Emit one relationship entry.

    Raises:
        ConversionError: for a relationship class with no editor mapping.
    """
    layout = rel.layout or {}
    bounds = layout.get("bounds") or {"x": 0, "y": 0, "width": 1, "height": 1}
    path = layout.get("path") or [{"x": 0, "y": 0}, {"x": 1, "y": 0}]
    source = {
        "element": id_for(rel.source),
        "direction": layout.get("source_direction") or "Right",
    }
    target = {
        "element": id_for(rel.target),
        "direction": layout.get("target_direction") or "Left",
    }
    is_manually_layouted = bool(layout.get("isManuallyLayouted", False))

    if isinstance(rel, InterfaceProvided):
        wme_type = "ComponentInterfaceProvided"
        stereotype = " ".join(rel.stereotypes)
    elif isinstance(rel, InterfaceRequired):
        wme_type = "ComponentInterfaceRequired"
        stereotype = " ".join(rel.stereotypes)
    elif isinstance(rel, AgenticEdge):
        wme_type = "ComponentDependency"
        stereotype = format_agentic_edge_stereotype(rel.kind, rel.stereotypes)
    elif isinstance(rel, ComponentDependency):
        wme_type = "ComponentDependency"
        stereotype = " ".join(rel.stereotypes)
    else:
        raise ConversionError(
            f"Component relationship class {type(rel).__name__} has no editor mapping."
        )

    entry = {
        "id": id_for(rel),
        "name": rel.name or "",
        "type": wme_type,
        "owner": layout.get("owner"),
        "bounds": bounds,
        "path": path,
        "source": source,
        "target": target,
        "isManuallyLayouted": is_manually_layouted,
    }
    if stereotype:
        entry["stereotype"] = stereotype
    if isinstance(rel, AgenticEdge):
        if rel.interface_binding is not None:
            required, provided = rel.interface_binding
            entry["interfaceBinding"] = {"required": id_for(required), "provided": id_for(provided)}
        if rel.collaboration_direction is not None:
            entry["collaborationDirection"] = rel.collaboration_direction.value
    return entry


def _default_component_bounds(wme_type: str) -> dict:
    """Return a placeholder bounds dict for freshly-built (no-layout) elements."""
    if wme_type == "Subsystem":
        return {"x": 0, "y": 0, "width": 200, "height": 120}
    return {"x": 0, "y": 0, "width": 160, "height": 100}


def _compute_size(elements: dict) -> dict:
    """Compute the diagram bounding box (min 800x600) from all element bounds."""
    max_x = 800
    max_y = 600
    for entry in elements.values():
        bounds = entry.get("bounds") or {}
        right = (bounds.get("x") or 0) + (bounds.get("width") or 0)
        bottom = (bounds.get("y") or 0) + (bounds.get("height") or 0)
        if right > max_x:
            max_x = right
        if bottom > max_y:
            max_y = bottom
    return {"width": int(max_x), "height": int(max_y)}


def component_buml_to_json(content: str, warnings: Optional[list] = None) -> dict:
    """Convert Component BUML source into a WME Component diagram (JSON).

    Strip generated imports, then load the source with the restricted BUML
    loader and an explicit allowlist of Component metamodel names. Find the
    resulting ``ComponentModel`` and delegate to ``component_object_to_json``.
    A file saved with the profile before 8.11 is read as the JSON importer
    reads one (see ``_legacy_profile_names``); each change is reported in
    ``warnings`` when given.

    Syntax, name, attribute, type, and value errors, including rejected AST constructs,
    become ``ConversionError``. Unexpected exceptions propagate to the
    endpoint's error handler.
    """
    warnings = warnings if warnings is not None else []
    allowed_names = {
        "AgentCategory": AgentCategory,
        "AgenticComponent": AgenticComponent,
        **_legacy_profile_names(warnings),
        "CollaborationDirection": CollaborationDirection,
        "Component": Component,
        "ComponentDependency": ComponentDependency,
        "ComponentModel": ComponentModel,
        "Database": Database,
        "Interface": Interface,
        "InterfaceProvided": InterfaceProvided,
        "InterfaceRequired": InterfaceRequired,
        "LLM": LLM,
        "Locality": Locality,
        "RAG": RAG,
        "Skill": Skill,
        "Subsystem": Subsystem,
        "Tool": Tool,
    }
    try:
        namespace = safe_load_buml(
            content,
            allowed_names,
        )
    except (SyntaxError, NameError, AttributeError, TypeError, ValueError) as exc:
        raise ConversionError(
            f"Component BUML file failed to execute: {exc}"
        ) from exc

    model = _find_component_model(namespace)
    if model is None:
        raise ConversionError(
            "Component BUML file produced no ComponentModel — expected "
            "a top-level variable (`component_model = ComponentModel(...)` "
            "is the convention emitted by `component_model_to_code`)."
        )
    relationships = sort_by_timestamp(model.relationships)
    for dropped in set(relationships) - set(drop_legacy_reverse_collaborations(relationships, warnings)):
        model.remove_relationship(dropped)
    return component_object_to_json(model)


# Kinds of the profile before 8.11, written as ``AgenticEdgeKind.HAS`` and so on.
_RETIRED_EDGE_KINDS = ("has", "delegates", "revises", "granted", "implements")
_OLDER_PROFILE = "saved with an older Component profile"


class _RetiredPermission:
    """A ``Permission(...)`` of the profile before 8.11: accepted, never part of the model."""

    def __init__(self, name: str = "", scope: str = "", **_ignored):
        self.name = name or scope


def _legacy_profile_names(warnings: list) -> dict:
    """Loader names that read a Component file saved with the profile before 8.11.

    ``AgenticEdgeKind`` also answers the retired kinds. ``AgenticEdge`` turns
    one into its successor where the endpoints fit (``legacy_edge_successor``,
    shared with the JSON importer), and otherwise into a plain
    ``ComponentDependency`` that keeps the kind as its stereotype. Permissions
    (``Permission(...)``, ``permissions=``, ``add_permission``) are dropped, as
    is a GRANTED edge to one. Each change is logged and added to ``warnings``.
    Current files load unchanged.
    """
    def report(message: str) -> None:
        logger.warning("Component B-UML import: %s", message)
        warnings.append(f"{message} ({_OLDER_PROFILE})")

    def permission(*args, **kwargs) -> _RetiredPermission:
        retired = _RetiredPermission(*args, **kwargs)
        report(f"Dropped the permission {retired.name!r}: permissions were removed from the profile")
        return retired

    def agentic_edge(source, target, kind, *, permissions=None, **kwargs):
        label = f"{source.name!r} -> {target.name!r}"
        if permissions:
            report(f"Dropped the permissions of the dependency {label}")
        if kind not in _RETIRED_EDGE_KINDS:
            return AgenticEdge(source, target, kind, **kwargs)
        if isinstance(target, _RetiredPermission):
            report(f"Dropped the {kind.upper()} dependency {label}: permissions were removed from the profile")
            return target  # takes the edge's layout; add_relationship skips it
        successor = legacy_edge_successor(kind, source, target)
        if successor is not None:
            report(f"Read the retired kind {kind.upper()} of {label} as {successor.name}")
            return AgenticEdge(source, target, successor, **kwargs)
        report(f"Kept the retired kind {kind.upper()} of {label} as a plain dependency «{kind}»")
        stereotypes = [kind, *(kwargs.pop("stereotypes", None) or [])]
        return ComponentDependency(source, target, stereotypes=stereotypes, **kwargs)

    class LegacyAgenticComponentModel(AgenticComponentModel):
        def __init__(self, *args, permissions=None, **kwargs):  # permissions: reported by Permission(...)
            super().__init__(*args, **kwargs)

        def add_permission(self, _permission) -> None:
            """Reported when the Permission was built."""

        def add_relationship(self, relationship) -> None:
            if not isinstance(relationship, _RetiredPermission):
                super().add_relationship(relationship)

    edge_kinds = {kind.name: kind for kind in AgenticEdgeKind}
    edge_kinds.update({kind.upper(): kind for kind in _RETIRED_EDGE_KINDS})
    return {
        "AgenticComponentModel": LegacyAgenticComponentModel,
        "AgenticEdge": agentic_edge,
        # A class, so an unknown kind still reads "type object 'AgenticEdgeKind' has no attribute ...".
        "AgenticEdgeKind": type("AgenticEdgeKind", (), edge_kinds),
        "Permission": permission,
    }


def _find_component_model(namespace: dict):
    """Return the ComponentModel from the exec'd namespace, preferring
    the conventional ``component_model`` variable name; fall back to any
    ComponentModel instance in the namespace."""
    candidate = namespace.get("component_model")
    if isinstance(candidate, ComponentModel):
        return candidate
    for value in namespace.values():
        if isinstance(value, ComponentModel):
            return value
    return None
