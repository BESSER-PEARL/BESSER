"""Component diagram processing: WME JSON -> ComponentModel.

Three-pass walk (nodes, containment, relationships) with a layout side
channel, agentic-profile token resolution, and ``AgenticEdge`` dispatch on the
``ComponentDependency`` wire type.

Element or relationship data the metamodel rejects raises ``ConversionError``;
unknown element types and dangling ordinary UML relationships are logged and
skipped. An agentic dependency must identify both components.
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
from besser.utilities.web_modeling_editor.backend.services.converters.element_ids import EditorIds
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

# Retired agentic kinds with a successor (kept when the endpoints fit it).
_LEGACY_EDGE_KINDS = {"has": AgenticEdgeKind.KNOWS, "revises": AgenticEdgeKind.SUBMITS}


def process_component_diagram(json_data: dict) -> ComponentModel:
    """Convert a WME Component diagram (JSON) into a ``ComponentModel``.

    Args:
        json_data: ``{"title": <str>, "model": {...}}`` envelope.

    Returns:
        ComponentModel: assembled metamodel instance.

    Raises:
        ConversionError: structural failures (missing ``model``, unrecoverable
            element shape).
    """
    if not isinstance(json_data, dict):
        raise ConversionError(
            f"Component diagram payload must be a dict, "
            f"got {type(json_data).__name__}."
        )
    model_data = json_data.get("model")
    if not isinstance(model_data, dict):
        raise ConversionError("Component diagram JSON is missing the 'model' key.")
    elements = model_data.get("elements") or {}
    relationships = model_data.get("relationships") or {}
    name = json_data.get("title") or "Generated_Component_Model"

    editor_ids = EditorIds()
    nodes_by_id: dict = _build_nodes(elements, editor_ids)
    _reconstruct_containment(elements, nodes_by_id)
    relationships_set = set(_build_relationships(relationships, nodes_by_id, editor_ids))

    components = {obj for obj in nodes_by_id.values() if isinstance(obj, Component)}
    interfaces = {obj for obj in nodes_by_id.values() if isinstance(obj, Interface)}
    is_agentic = any(isinstance(c, (AgenticComponent, Skill, Tool)) for c in components)
    model_type = AgenticComponentModel if is_agentic else ComponentModel
    return model_type(name=name, components=components, interfaces=interfaces, relationships=relationships_set)


def _build_nodes(elements: dict, editor_ids: EditorIds) -> dict:
    """Pass 1 — create every element object, indexed by WME id."""
    nodes_by_id: dict = {}
    for elem_id, elem in elements.items():
        if not isinstance(elem, dict):
            raise ConversionError(
                f"Component element '{elem_id}' must be an object, "
                f"got {type(elem).__name__}."
            )
        try:
            obj = _build_component_node(elem_id, elem)
        except (TypeError, ValueError) as exc:
            raise ConversionError(
                f"Could not build Component element '{elem_id}': {exc}"
            ) from exc
        if obj is None:
            continue
        # Stash the layout side channel (opaque to the metamodel).
        obj.layout = {
            "id": elem_id,
            "owner": elem.get("owner"),
            "bounds": elem.get("bounds"),
            "displayStereotype": elem.get("displayStereotype", True),
            "wme_type": elem.get("type"),
        }
        editor_ids.assign(obj, elem_id)
        nodes_by_id[elem_id] = obj
    return nodes_by_id


def _build_component_node(elem_id: str, elem: dict) -> Optional[ComponentElement]:
    """Build a single Component / Subsystem / Skill / Tool / Interface from
    a WME element dict.

    Returns ``None`` when the element type is unknown (logs a warning).
    """
    elem_type = elem.get("type")
    name = elem.get("name") or ""
    stereotype = elem.get("stereotype") or ""

    if elem_type == "ComponentInterface":
        return Interface(name=name)

    if elem_type == "Subsystem":
        subsystem = Subsystem(name=name)
        apply_component_stereotype_tokens(subsystem, stereotype)
        return subsystem

    if elem_type == "Component":
        subtype = parse_component_node_subtype(stereotype)
        if subtype is not None:
            # skill/tool/llm/db/rag → the matching Component subclass.
            obj = _COMPONENT_SUBTYPE_CLASSES[subtype](name=name)
        elif stereotype_has_agentic_tokens(stereotype):
            # An agent-category token promotes a bare Component to
            # AgenticComponent.
            obj = AgenticComponent(name=name)
        else:
            obj = Component(name=name)
        apply_component_stereotype_tokens(obj, stereotype)
        # Cross-diagram refs, read as the editor wrote them: realizes -> Class
        # ids, processModelRefs -> BPMN diagram ids, agentModelRef -> the Agent
        # diagram id. Resolved at project level.
        obj.realizes = elem.get("realizes") or []
        obj.process_model_refs = elem.get("processModelRefs") or []
        obj.agent_model_ref = elem.get("agentModelRef")
        return obj

    logger.warning(
        "Component element %s has unknown type %r; skipping.", elem_id, elem_type,
    )
    return None


def _reconstruct_containment(elements: dict, nodes_by_id: dict) -> None:
    """Pass 2 — turn WME ``owner`` pointers into ``Subsystem.add_child`` calls.

    A WME element's ``owner`` references another element's id. For
    Component-diagram nodes, valid containment is *child -> Subsystem*; any
    other shape (component pointing to interface, dangling owner) is logged
    and the node stays top-level. A containment cycle raises
    ``ConversionError``.
    """
    for elem_id, elem in elements.items():
        child = nodes_by_id.get(elem_id)
        if child is None:
            continue
        owner_id = elem.get("owner")
        if not owner_id:
            continue
        parent = nodes_by_id.get(owner_id)
        if parent is None:
            logger.warning(
                "Component element %s references unknown owner %s; treating as root.",
                elem_id, owner_id,
            )
            continue
        if not isinstance(parent, Subsystem):
            logger.warning(
                "Component element %s owner %s is %s, not Subsystem; "
                "treating as root.",
                elem_id, owner_id, type(parent).__name__,
            )
            continue
        if not isinstance(child, Component):
            # Interfaces inside a Subsystem are not modelled (the metamodel
            # places Interfaces on the model root). Drop the containment
            # link; the Interface stays at root level.
            logger.warning(
                "Component element %s of type %s cannot be a child of "
                "Subsystem %s; staying at root.",
                elem_id, type(child).__name__, owner_id,
            )
            continue
        try:
            parent.add_child(child)
        except ValueError as exc:
            raise ConversionError(
                f"Component element '{elem_id}' cannot be nested in '{owner_id}': {exc}"
            ) from exc


def _build_relationships(relationships: dict, nodes_by_id: dict, editor_ids: EditorIds) -> list:
    """Pass 3: build relationships after all referenced elements exist."""
    out: list = []
    dangling_ownership = []
    for rel_id, rel in relationships.items():
        if not isinstance(rel, dict):
            raise ConversionError(
                f"Component relationship '{rel_id}' must be an object, "
                f"got {type(rel).__name__}."
            )
        try:
            obj = _build_component_relationship(rel_id, rel, nodes_by_id)
        except (TypeError, ValueError) as exc:
            raise ConversionError(
                f"Could not build Component relationship '{rel_id}': {exc}"
            ) from exc
        if obj is None:
            if rel.get("type") in ("ComponentInterfaceProvided", "ComponentInterfaceRequired"):
                dangling_ownership.append((rel_id, rel))
            continue
        obj.layout = {
            "id": rel_id,
            "owner": rel.get("owner"),
            "bounds": rel.get("bounds"),
            "path": rel.get("path"),
            "source_direction": (rel.get("source") or {}).get("direction"),
            "target_direction": (rel.get("target") or {}).get("direction"),
            "isManuallyLayouted": rel.get("isManuallyLayouted", False),
            "wme_type": rel.get("type"),
        }
        editor_ids.assign(obj, rel_id)
        out.append(obj)
    if dangling_ownership:
        # Skipping one of these links could turn an ambiguous dependency into shorthand.
        capabilities = [edge for edge in out if isinstance(edge, AgenticEdge)
                        and edge.kind in (AgenticEdgeKind.KNOWS, AgenticEdgeKind.USES)]
        owners = {("ComponentInterfaceProvided", edge.target) for edge in capabilities}
        owners.update(("ComponentInterfaceRequired", edge.source) for edge in capabilities)
        for rel_id, rel in dangling_ownership:
            owner = nodes_by_id.get((rel.get("source") or {}).get("element"))
            if (rel["type"], owner) in owners:
                target_id = (rel.get("target") or {}).get("element")
                raise ConversionError(f"Component relationship '{rel_id}' on '{owner.name}' "
                                      f"references missing capability interface '{target_id}'.")
    return _drop_legacy_reverse_collaborations(out)


def _drop_legacy_reverse_collaborations(relationships: list) -> list:
    """Keep one edge of a legacy two-way collaboration.

    Editors without a collaboration direction derived a two-way BPMN hand-off as
    two direction-less COLLABORATES edges; one direction-less edge is reciprocal.
    """
    kept, pairs = [], set()
    for rel in relationships:
        if (isinstance(rel, AgenticEdge) and rel.kind is AgenticEdgeKind.COLLABORATES
                and rel.collaboration_direction is None):
            if (rel.target, rel.source) in pairs:
                logger.warning(
                    "Component relationship %s repeats the legacy collaboration between %r and %r "
                    "in reverse; keeping one reciprocal collaboration.",
                    rel.layout.get("id"), rel.source.name, rel.target.name,
                )
                continue
            pairs.add((rel.source, rel.target))
        kept.append(rel)
    return kept


def _build_component_relationship(rel_id: str, rel: dict, nodes_by_id: dict) -> Optional[ComponentRelationship]:
    """Build one relationship object from a WME edge dict.

    Branches on ``rel["type"]`` and (for ``ComponentDependency``) on the
    agentic-edge kind extracted from the stereotype. A plain relationship keeps
    its stereotype (e.g. «use») verbatim in ``stereotypes``; an AgenticEdge
    keeps the tokens besides its kind.
    """
    rel_type = rel.get("type")
    name = rel.get("name") or ""
    stereotype = rel.get("stereotype") or ""
    if not isinstance(stereotype, str):
        raise TypeError("stereotype must be a string.")
    if rel_type == "ComponentDependency":
        stereotype = _migrate_legacy_edge_kind(rel_id, stereotype, rel, nodes_by_id)
    free_form = stereotype.split()
    kind = parse_agentic_edge_kind(stereotype) if rel_type == "ComponentDependency" else None
    if kind is not None and _PERMISSION_SUFFIX.search(stereotype):
        # Permissions were retired; the editor strips the suffix when it loads the edge.
        logger.warning("Component relationship %s: dropping the retired permission suffix from %r.",
                       rel_id, stereotype)
        stereotype = _PERMISSION_SUFFIX.sub(" ", stereotype)

    if "interfaceBinding" in rel and kind is None:
        raise ValueError("interfaceBinding belongs on a KNOWS or USES dependency.")

    collaboration_direction = None
    if "collaborationDirection" in rel:
        if kind is not AgenticEdgeKind.COLLABORATES:
            raise ValueError("collaborationDirection belongs on a COLLABORATES dependency.")
        try:
            collaboration_direction = CollaborationDirection(rel["collaborationDirection"])
        except ValueError as exc:
            raise ValueError("collaborationDirection must be 'directed' or 'reciprocal'.") from exc

    source_ref, target_ref = rel.get("source") or {}, rel.get("target") or {}
    if not isinstance(source_ref, dict) or not isinstance(target_ref, dict):
        raise TypeError("source and target must be objects with element IDs.")
    source_id, target_id = source_ref.get("element"), target_ref.get("element")
    source, target = nodes_by_id.get(source_id), nodes_by_id.get(target_id)
    if source is None or target is None:
        detail = f"dangling endpoint(s) (source={source_id}, target={target_id})"
        if kind is not None:
            raise ValueError(detail)
        logger.warning("Component relationship %s has %s; skipping.", rel_id, detail)
        return None

    if rel_type == "ComponentInterfaceProvided":
        return InterfaceProvided(source=source, target=target, name=name,
                                 stereotypes=free_form)
    if rel_type == "ComponentInterfaceRequired":
        return InterfaceRequired(source=source, target=target, name=name,
                                 stereotypes=free_form)
    if rel_type == "ComponentDependency":
        if kind is None:
            return ComponentDependency(source=source, target=target, name=name,
                                       stereotypes=free_form)
        return AgenticEdge(
            source=source, target=target, kind=kind,
            name=name,
            stereotypes=agentic_edge_extra_tokens(stereotype, kind),
            interface_binding=(_resolve_interface_binding(rel["interfaceBinding"], nodes_by_id)
                               if "interfaceBinding" in rel else None),
            collaboration_direction=collaboration_direction,
        )

    logger.warning(
        "Component relationship %s has unknown type %r; skipping.",
        rel_id, rel_type,
    )
    return None


def _migrate_legacy_edge_kind(rel_id: str, stereotype: str, rel: dict, nodes_by_id: dict) -> str:
    """Rename a retired «has» / «revises» token whose endpoints fit its successor kind.

    «has» (agent -> skill) became «knows»; «revises» became «submits», which
    only goes from a solution to a supervision agent. Other retired tokens stay
    plain dependencies.
    """
    tokens = tokenise_component_stereotype(stereotype)
    legacy = next((token for token in tokens if token in _LEGACY_EDGE_KINDS), None)
    source_ref, target_ref = rel.get("source"), rel.get("target")
    if legacy is None or parse_agentic_edge_kind(stereotype) is not None or not (
        isinstance(source_ref, dict) and isinstance(target_ref, dict)
    ):
        return stereotype
    source, target = nodes_by_id.get(source_ref.get("element")), nodes_by_id.get(target_ref.get("element"))
    successor = _LEGACY_EDGE_KINDS[legacy]
    if not isinstance(source, AgenticComponent):
        return stereotype
    if successor is AgenticEdgeKind.KNOWS and not isinstance(target, Skill):
        return stereotype
    if successor is AgenticEdgeKind.SUBMITS and not (
        isinstance(target, AgenticComponent)
        and (source.agent_category, target.agent_category) == (AgentCategory.SOLUTION, AgentCategory.SUPERVISION)
    ):
        return stereotype
    logger.warning("Component relationship %s: reading the retired kind %r as %r.",
                   rel_id, legacy, successor.value)
    return " ".join(successor.value if token == legacy else token for token in tokens)


def _resolve_interface_binding(binding, nodes_by_id: dict) -> tuple[Interface, Interface]:
    """Resolve the required and provided interface element IDs of a dependency."""
    if not isinstance(binding, dict):
        raise TypeError("interfaceBinding must be an object with required and provided interface IDs.")
    required_id = binding.get("required")
    provided_id = binding.get("provided")
    if not isinstance(required_id, str) or not isinstance(provided_id, str):
        raise TypeError("interfaceBinding must specify both required and provided interface IDs.")
    required = nodes_by_id.get(required_id)
    provided = nodes_by_id.get(provided_id)
    if not isinstance(required, Interface) or not isinstance(provided, Interface):
        raise ValueError("interfaceBinding required and provided IDs must refer to ComponentInterface elements.")
    return required, provided
