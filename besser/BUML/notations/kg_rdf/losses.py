"""What a knowledge graph holds that its RDF file does not.

RDF is triples: a node no edge reaches, two nodes with one IRI, or an edge label of its own have no place in it.
:func:`lost_in_rdf` compares a graph with the one read back from its file and names each such loss.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

from rdflib import BNode

from besser.BUML.metamodel.kg import (
    KGEdge,
    KGLiteral,
    KGNode,
    KGNodeConstraint,
    KGPropertyConstraint,
    KnowledgeGraph,
)
from besser.BUML.metamodel.kg.constants import CONSTRAINT_TARGET_CLASS, CONSTRAINT_TARGET_PROPERTY, RDF, SH_PROPERTY
from besser.BUML.metamodel.kg.iri import local_name
from besser.BUML.notations.kg_rdf._emit import DEFAULT_NAMESPACE, natural_key, predicate_for_edge, term_for_node

__all__ = ["lost_in_rdf"]

_CONSTRAINTS = (KGNodeConstraint, KGPropertyConstraint)
#: Links of a constraint node to what it constrains; an import draws them, and the node's type, anew.
_WIRING = (CONSTRAINT_TARGET_CLASS, CONSTRAINT_TARGET_PROPERTY, SH_PROPERTY)


def lost_in_rdf(kg: KnowledgeGraph, read_back: KnowledgeGraph) -> List[str]:
    """Name what ``kg`` holds and ``read_back``, the graph read from the RDF written of it, does not.

    Ids are not compared (an import names every node after its IRI or value), nor is what an import adds. Of the
    constraints only the kinds are: their values name nodes by id.
    """
    return (_lost_nodes(kg, read_back) + _lost_edges(kg, read_back) + _lost_constraints(kg, read_back)
            + _lost_axioms(kg, read_back))


def _kind(node: KGNode) -> str:
    return type(node).__name__


def _named(node: KGNode) -> str:
    return f"{_kind(node)} '{node.label or node.id}'"


def _shown(edge: KGEdge) -> str:
    source, target = (node.label or node.id for node in (edge.source, edge.target))
    return f"the edge '{source}' -{edge.label or local_name(edge.iri)}-> '{target}'"


def _lost_nodes(kg: KnowledgeGraph, read_back: KnowledgeGraph) -> List[str]:
    kept: Dict[Any, List[KGNode]] = {}
    linked = {node for edge in kg.edges for node in (edge.source, edge.target)}
    for node in read_back.nodes:
        kept.setdefault(term_for_node(node, DEFAULT_NAMESPACE), []).append(node)

    lost: List[str] = []
    seen: Dict[Any, KGNode] = {}
    for node in sorted(kg.nodes, key=lambda node: natural_key(node.id)):
        term = term_for_node(node, DEFAULT_NAMESPACE)
        found = kept.get(term, [])
        same_kind = [other for other in found if type(other) is type(node)]
        if not found or isinstance(term, BNode):
            if node not in linked and not isinstance(node, _CONSTRAINTS):  # else its edges tell
                lost.append(f"{_named(node)}, which no edge reaches")
        elif not same_kind:
            lost.append(f"the kind of {_named(node)}, which reads back as {' and '.join(map(_kind, found))}")
        elif not isinstance(node, KGLiteral) and seen.setdefault((type(node), term), node) is not node:
            lost.append(f"{_named(node)} (id '{node.id}'), which has the IRI of '{seen[type(node), term].id}'")
        else:
            lost += _lost_parts(node, same_kind[0])
    return lost


def _lost_parts(node: KGNode, found: KGNode) -> List[str]:
    lost = []
    if isinstance(node, KGLiteral) and node.value != found.value:
        lost.append(f"the value of {_named(node)}, which reads back as '{found.value}'")
    elif node.label and node.label != found.label and not isinstance(node, _CONSTRAINTS):
        lost.append(f"the label of {_named(node)}, which reads back as '{found.label}'")
    if not isinstance(node, _CONSTRAINTS):
        extra = [key for key, value in node.metadata.items() if found.get_metadata(key) != value]
        if extra:
            lost.append(f"the metadata {', '.join(sorted(extra))} of {_named(node)}")
    return lost


def _triple(edge: KGEdge) -> tuple:
    """The triple of ``edge``, with anonymous nodes alike: an import renames them."""
    source, target = (term_for_node(node, DEFAULT_NAMESPACE) for node in (edge.source, edge.target))
    return (None if isinstance(source, BNode) else source, predicate_for_edge(edge, DEFAULT_NAMESPACE),
            None if isinstance(target, BNode) else target)


def _lost_edges(kg: KnowledgeGraph, read_back: KnowledgeGraph) -> List[str]:
    kept = {_triple(edge): edge for edge in read_back.edges}
    lost = []
    for edge in sorted(kg.edges, key=lambda edge: natural_key(edge.id)):
        if edge.iri in _WIRING or (edge.iri == f"{RDF}type" and isinstance(edge.source, _CONSTRAINTS)):
            continue
        found = kept.get(_triple(edge))
        if isinstance(edge.source, KGLiteral):
            lost.append(f"{_shown(edge)}, which starts at a literal")
        elif found is None:
            lost.append(_shown(edge))
        elif edge.label and edge.label != found.label:
            lost.append(f"the label of {_shown(edge)}, which reads back as '{found.label}'")
    return lost


def _lost_constraints(kg: KnowledgeGraph, read_back: KnowledgeGraph) -> List[str]:
    def kinds(graph: KnowledgeGraph) -> Counter:
        return Counter(str(spec.get("kind")) for node in graph.nodes if isinstance(node, _CONSTRAINTS)
                       for spec in node.get_specs())

    return [f"{count} {kind} constraint{'s' if count > 1 else ''}"
            for kind, count in sorted((kinds(kg) - kinds(read_back)).items())]


def _lost_axioms(kg: KnowledgeGraph, read_back: KnowledgeGraph) -> List[str]:
    def signatures(graph: KnowledgeGraph) -> List[tuple]:
        terms = {node.id: term_for_node(node, DEFAULT_NAMESPACE) for node in graph.nodes}

        def shown(value: Any) -> Any:
            if isinstance(value, (list, tuple)):
                return tuple(map(shown, value))
            term = terms.get(value, value)
            return None if isinstance(term, BNode) else str(term)

        return [(type(axiom).__name__, *(shown(getattr(axiom, name)) for name in axiom.FIELDS)) for axiom in graph.axioms]

    kept = signatures(read_back)
    return [f"{axiom!r}" for axiom, signature in zip(kg.axioms, signatures(kg)) if signature not in kept]
