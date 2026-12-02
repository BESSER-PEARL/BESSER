"""Reading Component diagrams saved with the agentic profile before 8.11.

That profile also had the kinds ``has``, ``delegates``, ``revises``,
``granted`` and ``implements``, and permissions. The JSON and B-UML importers
read them the same way: «has» from an agent to a skill is «knows», «revises»
from a solution to a supervision agent is «submits», any other use of a retired
kind is a plain dependency that keeps the kind as its stereotype, and
permissions are dropped.
"""

import logging
from typing import Optional

from besser.BUML.metamodel.uml_component import (
    AgentCategory,
    AgenticComponent,
    AgenticEdge,
    AgenticEdgeKind,
    Skill,
)

logger = logging.getLogger(__name__)

# Retired agentic kinds with a successor (kept when the endpoints fit it).
LEGACY_EDGE_KINDS = {"has": AgenticEdgeKind.KNOWS, "revises": AgenticEdgeKind.SUBMITS}


def legacy_edge_successor(legacy: str, source, target) -> Optional[AgenticEdgeKind]:
    """The kind a retired ``legacy`` kind becomes between ``source`` and ``target``, or ``None``.

    «has» becomes «knows» only towards a Skill; «revises» becomes «submits» only
    from a solution to a supervision agent.
    """
    successor = LEGACY_EDGE_KINDS.get(legacy)
    if successor is None or not isinstance(source, AgenticComponent):
        return None
    if successor is AgenticEdgeKind.KNOWS:
        return successor if isinstance(target, Skill) else None
    roles_fit = isinstance(target, AgenticComponent) and (
        (source.agent_category, target.agent_category) == (AgentCategory.SOLUTION, AgentCategory.SUPERVISION)
    )
    return successor if roles_fit else None


def drop_legacy_reverse_collaborations(relationships: list, warnings: Optional[list] = None) -> list:
    """Keep one edge of a legacy two-way collaboration.

    Editors without a collaboration direction derived a two-way BPMN hand-off as
    two direction-less COLLABORATES edges; one direction-less edge is reciprocal.
    Each dropped edge is logged and, when given, reported in ``warnings``.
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
                if warnings is not None:
                    warnings.append(
                        f"Read the two collaborations between {rel.target.name!r} and {rel.source.name!r} "
                        "as one reciprocal collaboration (saved with an older Component profile)"
                    )
                continue
            pairs.add((rel.source, rel.target))
        kept.append(rel)
    return kept
