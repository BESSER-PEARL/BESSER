"""Component diagram conversion: ComponentModel -> v4 WME JSON (``{nodes, edges}``).

``component_object_to_json`` is a pure metamodel-object -> JSON walk, the
inverse of ``json_to_buml.component_diagram_processor``.
``component_buml_to_json(content)`` loads a BUML file produced by
``component_model_to_code`` and converts the model it defines.
Wire shape: ``docs/source/migrations/uml-v4-shape.md`` (ComponentDiagram).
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
from besser.BUML.metamodel.structural import Metadata
from besser.BUML.metamodel.uml_component._stereotypes import tokenise_component_stereotype
from besser.utilities.utils import sort_by_timestamp
from besser.utilities.web_modeling_editor.backend.constants.constants import (
    COMPONENT_REQUIRED_INTERFACE_EDGE_TYPES,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json._node_builders import (
    add_comments,
    envelope_size,
    layout_unplaced_nodes,
    make_positions_parent_relative,
    node_from_layout,
    parents_first,
    stereotyped_edge,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json._safe_buml_loader import (
    safe_load_buml,
)
from besser.utilities.web_modeling_editor.backend.services.converters.component_legacy import (
    drop_legacy_reverse_collaborations,
    legacy_edge_successor,
)
from besser.utilities.web_modeling_editor.backend.services.converters.element_ids import element_id_taker
from besser.utilities.web_modeling_editor.backend.services.converters.minted_values import new_id
from besser.utilities.web_modeling_editor.backend.services.converters.stereotype_tokens import (
    format_agentic_edge_stereotype,
    format_component_stereotype,
    format_component_subtype_stereotype,
    validate_component_role_tokens,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import (
    ConversionError,
)

logger = logging.getLogger(__name__)

_DEFAULT_SIZE = {
    "component": (160, 100),
    "componentSubsystem": (200, 120),
    "componentInterface": (20, 20),
}


def component_object_to_json(model: ComponentModel) -> dict:
    """Convert a ``ComponentModel`` into a v4 WME Component diagram (JSON dict).

    Args:
        model: The ``ComponentModel`` to convert.

    Returns:
        dict: v4 ``UMLModel`` envelope with ``nodes`` and ``edges``.
    """
    if not isinstance(model, ComponentModel):
        raise ConversionError(
            f"component_object_to_json expects a ComponentModel, "
            f"got {type(model).__name__}."
        )

    errors = validate_agentic_edges(model, raise_exception=False)
    if errors:
        raise ConversionError("\n".join(errors))

    id_map: dict = {}
    take_id = element_id_taker()

    def id_for(obj) -> str:
        if obj not in id_map:
            id_map[obj] = take_id(obj)
        return id_map[obj]

    # Every component, including those reachable only through a Subsystem.
    components = sort_by_timestamp(model.all_components())
    interfaces = sort_by_timestamp(model.interfaces)
    for element in (*components, *interfaces):
        id_for(element)

    nodes = [_component_node(c, id_for) for c in components]
    emitted_ids = {node["id"] for node in nodes}
    nodes += [_interface_node(i, id_for, emitted_ids) for i in interfaces]
    nodes = parents_first(nodes)

    placed_ids = {id_for(e) for e in (*components, *interfaces) if (e.layout or {}).get("bounds")}
    make_positions_parent_relative(nodes, placed_ids)
    layout_unplaced_nodes(nodes, placed_ids)

    edges = [_relationship_edge(rel, id_for) for rel in sort_by_timestamp(model.relationships)]

    add_comments(nodes, edges, model, {node_id: obj for obj, node_id in id_map.items()}, new_id)
    return {
        "version": "4.0.0",
        "type": "ComponentDiagram",
        "title": model.name or "",
        "size": envelope_size(nodes),
        "nodes": nodes,
        "edges": edges,
        "interactive": {"elements": {}, "relationships": {}},
        "assessments": {},
    }


def _with_tags(data: dict, element) -> dict:
    """``data`` plus the element's tagged values under ``tags`` (omitted when it has none)."""
    if element.tags:
        data["tags"] = element.tags
    return data


def _component_node(component: Component, id_for) -> dict:
    """Emit a ``component`` / ``componentSubsystem`` node."""
    header = bool((component.layout or {}).get("displayStereotype", True))
    parent_id = id_for(component.parent) if component.parent is not None else None
    if isinstance(component, Subsystem):
        data = {
            "name": component.name,
            "stereotype": format_component_stereotype(component),
            "isComponentSubsystemHeaderShown": header,
        }
        _with_tags(data, component)
        return node_from_layout(component, id_for(component), "componentSubsystem", data, parent_id,
                                _DEFAULT_SIZE["componentSubsystem"])
    # Skill/Tool/LLM/Database/RAG get the subtype-promotion token in front.
    stereotype = format_component_subtype_stereotype(component)
    if isinstance(component, AgenticComponent):
        try:
            validate_component_role_tokens(tokenise_component_stereotype(stereotype))
        except ValueError as exc:
            raise ConversionError(f"Component '{component.name}': {exc}") from exc
    data = {
        "name": component.name,
        "stereotype": stereotype,
        "isComponentHeaderShown": header,
        "realizes": list(component.realizes),
        "processModelRefs": list(component.process_model_refs),
    }
    if component.agent_model_ref is not None:
        data["agentModelRef"] = component.agent_model_ref
    _with_tags(data, component)
    return node_from_layout(component, id_for(component), "component", data, parent_id,
                            _DEFAULT_SIZE["component"])


def _interface_node(interface: Interface, id_for, emitted_ids: set) -> dict:
    """Emit a ``componentInterface`` node; its drawn parent comes from the layout."""
    layout = interface.layout or {}
    parent_id = layout.get("parentId", layout.get("owner"))
    return node_from_layout(
        interface, id_for(interface), "componentInterface", _with_tags({"name": interface.name}, interface),
        parent_id if parent_id in emitted_ids else None, _DEFAULT_SIZE["componentInterface"],
    )


def _relationship_edge(rel, id_for) -> dict:
    """Emit one edge.

    Raises:
        ConversionError: for a relationship class with no editor mapping.
    """
    layout = rel.layout or {}
    if isinstance(rel, InterfaceProvided):
        edge_type = "ComponentProvidedInterface"
        stereotype = " ".join(rel.stereotypes)
    elif isinstance(rel, InterfaceRequired):
        stashed = layout.get("type")
        edge_type = stashed if stashed in COMPONENT_REQUIRED_INTERFACE_EDGE_TYPES else "ComponentRequiredInterface"
        stereotype = " ".join(rel.stereotypes)
    elif isinstance(rel, AgenticEdge):
        edge_type = "ComponentDependency"
        stereotype = format_agentic_edge_stereotype(rel.kind, rel.stereotypes)
    elif isinstance(rel, ComponentDependency):
        edge_type = "ComponentDependency"
        stereotype = " ".join(rel.stereotypes)
    else:
        raise ConversionError(
            f"Component relationship class {type(rel).__name__} has no editor mapping."
        )
    edge = stereotyped_edge(rel, id_for, edge_type, stereotype)
    if isinstance(rel, AgenticEdge):
        if rel.interface_binding is not None:
            required, provided = rel.interface_binding
            edge["data"]["interfaceBinding"] = {"required": id_for(required), "provided": id_for(provided)}
        if rel.collaboration_direction is not None:
            edge["data"]["collaborationDirection"] = rel.collaboration_direction.value
    return edge


def component_buml_to_json(content: str, warnings: Optional[list] = None) -> dict:
    """Convert Component BUML source into a v4 WME Component diagram (JSON).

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
        "Metadata": Metadata,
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
