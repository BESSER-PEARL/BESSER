"""Component diagram processing: v4 WME JSON (``{nodes, edges}``) -> ComponentModel.

Three-pass walk (nodes, containment via ``parentId``, edges) with a layout side
channel, agentic-profile token resolution, and ``AgenticEdge`` dispatch on the
``ComponentDependency`` edge type. Wire shape: ``docs/source/migrations/uml-v4-shape.md``
(ComponentDiagram).

Element or relationship data the metamodel rejects raises ``ConversionError``;
unknown element types and dangling ordinary UML relationships are logged and
skipped. An agentic dependency must identify both components.
"""

import logging
from typing import Optional

from besser.BUML.metamodel.uml_component import (
    AgenticComponent,
    AgenticComponentModel,
    AgenticEdge,
    AgenticEdgeKind,
    CollaborationDirection,
    Component,
    ComponentDependency,
    ComponentElement,
    ComponentModel,
    ComponentRelationship,
    Database,
    Interface,
    InterfaceProvided,
    InterfaceRequired,
    LLM,
    RAG,
    Skill,
    Subsystem,
    Tool,
)
from besser.BUML.metamodel.uml_component._stereotypes import tokenise_component_stereotype
from besser.utilities.web_modeling_editor.backend.constants.constants import (
    COMPONENT_REQUIRED_INTERFACE_EDGE_TYPES,
)
from besser.utilities.web_modeling_editor.backend.services.converters.component_legacy import (
    LEGACY_EDGE_KINDS,
    drop_legacy_reverse_collaborations,
    legacy_edge_successor,
)
from besser.utilities.web_modeling_editor.backend.services.converters.element_ids import EditorIds
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml._node_helpers import (
    COMMENT_LINK_TYPES,
    COMMENT_NODE_TYPES,
    apply_comments,
    edge_layout,
    node_data,
    node_layout,
)
from besser.utilities.web_modeling_editor.backend.services.converters.stereotype_tokens import (
    _PERMISSION_SUFFIX,
    agentic_edge_extra_tokens,
    apply_component_stereotype_tokens,
    parse_agentic_edge_kind,
    parse_component_node_subtype,
    stereotype_has_agentic_tokens,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import (
    ConversionError,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml._node_helpers import (
    reject_unreadable_model,
)

logger = logging.getLogger(__name__)

# Component subtype class-name (from parse_component_node_subtype) → class.
# Mirrors COMPONENT_SUBTYPE_TOKENS values; llm/db/rag are Tool subclasses.
_COMPONENT_SUBTYPE_CLASSES = {
    "Skill": Skill,
    "Tool": Tool,
    "LLM": LLM,
    "Database": Database,
    "RAG": RAG,
}


def process_component_diagram(json_data: dict) -> ComponentModel:
    """Convert a v4 WME Component diagram into a ``ComponentModel``.

    Args:
        json_data: ``{"title": <str>, "model": {"nodes": [...], "edges": [...]}}``.

    Returns:
        ComponentModel: an ``AgenticComponentModel`` when the diagram carries any
        agentic element, a plain ``ComponentModel`` otherwise.

    Raises:
        ConversionError: structural failures (missing ``model``, an element or
            edge the metamodel rejects, a containment cycle).
    """
    reject_unreadable_model(json_data, "ComponentDiagram")
    if not isinstance(json_data, dict):
        raise ConversionError(
            f"Component diagram payload must be a dict, "
            f"got {type(json_data).__name__}."
        )
    model_data = json_data.get("model")
    if not isinstance(model_data, dict):
        raise ConversionError("Component diagram JSON is missing the 'model' key.")
    nodes = [n for n in (model_data.get("nodes") or []) if isinstance(n, dict)]
    edges = [e for e in (model_data.get("edges") or []) if isinstance(e, dict)]
    name = json_data.get("title") or "Generated_Component_Model"

    editor_ids = EditorIds()
    drawn_nodes, drawn_edges = nodes, edges
    nodes = [n for n in nodes if n.get("type") not in COMMENT_NODE_TYPES]
    edges = [e for e in edges if e.get("type") not in COMMENT_LINK_TYPES]
    objects_by_id = _build_nodes(nodes, editor_ids)
    _reconstruct_containment(nodes, objects_by_id)
    relationships_set = set(_build_relationships(edges, objects_by_id, editor_ids))

    components = {obj for obj in objects_by_id.values() if isinstance(obj, Component)}
    interfaces = {obj for obj in objects_by_id.values() if isinstance(obj, Interface)}
    # Skill / Tool count as agentic-notation vocabulary.
    is_agentic = any(isinstance(c, (AgenticComponent, Skill, Tool)) for c in components)
    model_type = AgenticComponentModel if is_agentic else ComponentModel
    model = model_type(name=name, components=components, interfaces=interfaces, relationships=relationships_set)
    apply_comments(drawn_nodes, drawn_edges, model, objects_by_id)
    return model


def _build_nodes(nodes: list, editor_ids: EditorIds) -> dict:
    """Pass 1 — create every element object, indexed by node id."""
    nodes_by_id = {n.get("id"): n for n in nodes if n.get("id")}
    objects_by_id: dict = {}
    for node in nodes:
        node_id = node.get("id")
        try:
            obj = _build_component_node(node_id, node.get("type"), node_data(node))
        except (TypeError, ValueError) as exc:
            raise ConversionError(
                f"Could not build Component element '{node_id}': {exc}"
            ) from exc
        if obj is None:
            continue
        obj.layout = node_layout(node, nodes_by_id)
        editor_ids.assign(obj, node_id)
        objects_by_id[node_id] = obj
    return objects_by_id


def _build_component_node(node_id: str, node_type: str, data: dict) -> Optional[ComponentElement]:
    """Build a Component / Subsystem / Skill / Tool / Interface from a v4 node.

    Returns ``None`` when the node type is unknown (logs a warning).
    """
    element = _build_untagged_component_node(node_id, node_type, data)
    if element is not None and isinstance(data.get("tags"), dict):
        element.tags = data["tags"]
    return element


def _build_untagged_component_node(node_id: str, node_type: str, data: dict) -> Optional[ComponentElement]:
    name = data.get("name") or ""
    stereotype = data.get("stereotype") or ""

    if node_type == "componentInterface":
        return Interface(name=name)

    if node_type == "componentSubsystem":
        subsystem = Subsystem(name=name)
        apply_component_stereotype_tokens(subsystem, stereotype)
        return subsystem

    if node_type == "component":
        subtype = parse_component_node_subtype(stereotype)
        if subtype is not None:
            # skill/tool/llm/db/rag → the matching Component subclass.
            obj = _COMPONENT_SUBTYPE_CLASSES[subtype](name=name)
        elif stereotype_has_agentic_tokens(stereotype):
            # An agent-category token promotes a bare Component to AgenticComponent.
            obj = AgenticComponent(name=name)
        else:
            obj = Component(name=name)
        apply_component_stereotype_tokens(obj, stereotype)
        # Cross-diagram refs, read as the editor wrote them: realizes -> Class
        # ids, processModelRefs -> BPMN diagram ids, agentModelRef -> the Agent
        # diagram id. Resolved at project level.
        obj.realizes = data.get("realizes") or []
        obj.process_model_refs = data.get("processModelRefs") or []
        obj.agent_model_ref = data.get("agentModelRef") or None
        return obj

    logger.warning(
        "Component element %s has unknown type %r; skipping.", node_id, node_type,
    )
    return None


def _reconstruct_containment(nodes: list, objects_by_id: dict) -> None:
    """Pass 2 — turn ``parentId`` pointers into ``Subsystem.add_child`` calls.

    Valid containment is *Component -> Subsystem*; any other shape (an
    Interface drawn inside a Subsystem, a dangling parent) is logged and the
    element stays top-level. A containment cycle raises ``ConversionError``.
    """
    for node in nodes:
        node_id = node.get("id")
        child = objects_by_id.get(node_id)
        parent_id = node.get("parentId")
        if child is None or not parent_id:
            continue
        parent = objects_by_id.get(parent_id)
        if parent is None:
            logger.warning(
                "Component element %s references unknown parent %s; treating as root.",
                node_id, parent_id,
            )
            continue
        if not isinstance(parent, Subsystem):
            logger.warning(
                "Component element %s parent %s is %s, not Subsystem; treating as root.",
                node_id, parent_id, type(parent).__name__,
            )
            continue
        if not isinstance(child, Component):
            # The metamodel places Interfaces on the model root; the drawn
            # parent survives in the layout only.
            logger.warning(
                "Component element %s of type %s cannot be a child of "
                "Subsystem %s; staying at root.",
                node_id, type(child).__name__, parent_id,
            )
            continue
        try:
            parent.add_child(child)
        except ValueError as exc:
            raise ConversionError(
                f"Component element '{node_id}' cannot be nested in '{parent_id}': {exc}"
            ) from exc


def _build_relationships(edges: list, objects_by_id: dict, editor_ids: EditorIds) -> list:
    """Pass 3: build relationships after all referenced elements exist."""
    out: list = []
    dangling_ownership = []
    for edge in edges:
        edge_id = edge.get("id")
        try:
            obj = _build_component_relationship(edge, objects_by_id)
        except (TypeError, ValueError) as exc:
            raise ConversionError(
                f"Could not build Component relationship '{edge_id}': {exc}"
            ) from exc
        if obj is None:
            if _is_interface_edge(edge.get("type")):
                dangling_ownership.append(edge)
            continue
        layout = edge_layout(edge)
        layout["type"] = edge.get("type")
        obj.layout = layout
        editor_ids.assign(obj, edge_id)
        out.append(obj)
    if dangling_ownership:
        # Skipping one of these links could turn an ambiguous dependency into shorthand.
        capabilities = [rel for rel in out if isinstance(rel, AgenticEdge)
                        and rel.kind in (AgenticEdgeKind.KNOWS, AgenticEdgeKind.USES)]
        owners = {(True, rel.target) for rel in capabilities}
        owners.update((False, rel.source) for rel in capabilities)
        for edge in dangling_ownership:
            owner = objects_by_id.get(edge.get("source"))
            if (edge.get("type") == "ComponentProvidedInterface", owner) in owners:
                raise ConversionError(f"Component relationship '{edge.get('id')}' on '{owner.name}' "
                                      f"references missing capability interface '{edge.get('target')}'.")
    return drop_legacy_reverse_collaborations(out)


def _is_interface_edge(edge_type) -> bool:
    return edge_type == "ComponentProvidedInterface" or edge_type in COMPONENT_REQUIRED_INTERFACE_EDGE_TYPES


def _build_component_relationship(edge: dict, objects_by_id: dict) -> Optional[ComponentRelationship]:
    """Build one relationship object from a v4 edge.

    Branches on the edge ``type`` and (for ``ComponentDependency``) on the
    agentic-edge kind in ``data.stereotype``. A plain relationship keeps its
    stereotype (e.g. «use») verbatim in ``stereotypes``; an AgenticEdge keeps
    the tokens besides its kind. ``data.interfaceBinding`` and
    ``data.collaborationDirection`` set the AgenticEdge's binding and direction.
    """
    edge_id = edge.get("id")
    edge_type = edge.get("type")
    data = edge.get("data") if isinstance(edge.get("data"), dict) else {}
    name = data.get("name") or data.get("label") or ""
    stereotype = data.get("stereotype") or ""
    if not isinstance(stereotype, str):
        raise TypeError("stereotype must be a string.")
    if edge_type == "ComponentDependency":
        stereotype = _migrate_legacy_edge_kind(edge_id, stereotype, edge, objects_by_id)
    free_form = stereotype.split()
    kind = parse_agentic_edge_kind(stereotype) if edge_type == "ComponentDependency" else None
    if kind is not None and _PERMISSION_SUFFIX.search(stereotype):
        # Permissions were retired; the editor strips the suffix when it loads the edge.
        logger.warning("Component relationship %s: dropping the retired permission suffix from %r.",
                       edge_id, stereotype)
        stereotype = _PERMISSION_SUFFIX.sub(" ", stereotype)

    if "interfaceBinding" in data and kind is None:
        raise ValueError("interfaceBinding belongs on a KNOWS or USES dependency.")

    collaboration_direction = None
    if "collaborationDirection" in data:
        if kind is not AgenticEdgeKind.COLLABORATES:
            raise ValueError("collaborationDirection belongs on a COLLABORATES dependency.")
        try:
            collaboration_direction = CollaborationDirection(data["collaborationDirection"])
        except ValueError as exc:
            raise ValueError("collaborationDirection must be 'directed' or 'reciprocal'.") from exc

    source_id, target_id = edge.get("source"), edge.get("target")
    source, target = objects_by_id.get(source_id), objects_by_id.get(target_id)
    if source is None or target is None:
        detail = f"dangling endpoint(s) (source={source_id}, target={target_id})"
        if kind is not None:
            raise ValueError(detail)
        logger.warning("Component relationship %s has %s; skipping.", edge_id, detail)
        return None

    if edge_type == "ComponentProvidedInterface":
        return InterfaceProvided(source=source, target=target, name=name,
                                 stereotypes=free_form)
    if edge_type in COMPONENT_REQUIRED_INTERFACE_EDGE_TYPES:
        return InterfaceRequired(source=source, target=target, name=name,
                                 stereotypes=free_form)
    if edge_type == "ComponentDependency":
        if kind is None:
            return ComponentDependency(source=source, target=target, name=name,
                                       stereotypes=free_form)
        return AgenticEdge(
            source=source, target=target, kind=kind,
            name=name,
            stereotypes=agentic_edge_extra_tokens(stereotype, kind),
            interface_binding=(_resolve_interface_binding(data["interfaceBinding"], objects_by_id)
                               if "interfaceBinding" in data else None),
            collaboration_direction=collaboration_direction,
        )

    logger.warning(
        "Component relationship %s has unknown type %r; skipping.",
        edge_id, edge_type,
    )
    return None


def _migrate_legacy_edge_kind(edge_id: str, stereotype: str, edge: dict, objects_by_id: dict) -> str:
    """Rename a retired «has» / «revises» token whose endpoints fit its successor kind.

    «has» (agent -> skill) became «knows»; «revises» became «submits», which
    only goes from a solution to a supervision agent. Other retired tokens stay
    plain dependencies.
    """
    tokens = tokenise_component_stereotype(stereotype)
    legacy = next((token for token in tokens if token in LEGACY_EDGE_KINDS), None)
    if legacy is None or parse_agentic_edge_kind(stereotype) is not None:
        return stereotype
    source, target = objects_by_id.get(edge.get("source")), objects_by_id.get(edge.get("target"))
    successor = legacy_edge_successor(legacy, source, target)
    if successor is None:
        return stereotype
    logger.warning("Component relationship %s: reading the retired kind %r as %r.",
                   edge_id, legacy, successor.value)
    return " ".join(successor.value if token == legacy else token for token in tokens)


def _resolve_interface_binding(binding, objects_by_id: dict) -> tuple[Interface, Interface]:
    """Resolve the required and provided interface node IDs of a dependency."""
    if not isinstance(binding, dict):
        raise TypeError("interfaceBinding must be an object with required and provided interface IDs.")
    required_id = binding.get("required")
    provided_id = binding.get("provided")
    if not isinstance(required_id, str) or not isinstance(provided_id, str):
        raise TypeError("interfaceBinding must specify both required and provided interface IDs.")
    required = objects_by_id.get(required_id)
    provided = objects_by_id.get(provided_id)
    if not isinstance(required, Interface) or not isinstance(provided, Interface):
        raise ValueError("interfaceBinding required and provided IDs must refer to componentInterface nodes.")
    return required, provided
