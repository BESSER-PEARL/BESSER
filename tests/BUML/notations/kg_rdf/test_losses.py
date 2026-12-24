"""A knowledge graph drawn by hand, written as RDF and read again, is the same graph, or what it lost is named.

The export wrote the edges only: the labels, the kinds and the unlinked nodes of the starter graph were gone from
its Turtle, with no word (``Person`` and ``wrote`` read back as individuals).
"""

from pathlib import Path

import pytest
import rdflib
from rdflib import OWL, RDF, RDFS, Literal
from rdflib.compare import isomorphic

from besser.BUML.metamodel.kg import (
    DisjointClassesAxiom,
    KGBlank,
    KGClass,
    KGEdge,
    KGIndividual,
    KGLiteral,
    KGNodeConstraint,
    KGProperty,
    KnowledgeGraph,
)
from besser.BUML.notations.kg_rdf import (
    knowledge_graph_to_rdf,
    lost_in_rdf,
    owl_file_to_knowledge_graph,
    serialize_knowledge_graph,
)

EX = rdflib.Namespace("http://ex.org/")
XSD_INTEGER = str(rdflib.XSD.integer)
_NOTATIONS = Path(__file__).parents[1]


def _read_back(kg, folder, fmt="turtle", vocab="both"):
    path = folder / ("graph.ttl" if fmt == "turtle" else "graph.owl")
    path.write_text(serialize_knowledge_graph(kg, fmt=fmt, vocab=vocab), encoding="utf-8")
    return owl_file_to_knowledge_graph(str(path))


def _library():
    person = KGClass(id="Person", label="Person", iri=str(EX.Person))
    author = KGClass(id="Author", label="A writer", iri=str(EX.Author))
    book = KGClass(id="Book", label="Book", iri=str(EX.Book))
    wrote = KGProperty(id="wrote", label="wrote", iri=str(EX.wrote))
    pages = KGProperty(id="pages", label="pages", iri=str(EX.pages))
    title = KGProperty(id="title", label="title", iri=str(EX.title))
    integer = KGClass(id="integer", label="integer", iri=XSD_INTEGER)
    austen = KGIndividual(id="austen", label="Jane Austen", iri=str(EX.austen))
    alone = KGIndividual(id="alone", label="Alone", iri=str(EX.alone))
    count = KGLiteral(id="count", value="474", datatype=XSD_INTEGER)
    return KnowledgeGraph(
        name="Library", nodes={person, author, book, wrote, pages, title, integer, austen, alone, count}, edges={
            KGEdge(id="e1", source=author, target=person, label="subClassOf", iri=str(RDFS.subClassOf)),
            KGEdge(id="e2", source=wrote, target=book, label="range", iri=str(RDFS.range)),
            KGEdge(id="e3", source=pages, target=integer, label="range", iri=str(RDFS.range)),
            KGEdge(id="e4", source=austen, target=author, label="type", iri=str(RDF.type)),
            KGEdge(id="e5", source=austen, target=count, label="pages", iri=str(EX.pages)),
        })


@pytest.mark.parametrize("fmt", ["turtle", "xml"])
def test_kinds_labels_and_unlinked_nodes_are_read_back(fmt, tmp_path):
    kg = _library()
    read_back = _read_back(kg, tmp_path, fmt)

    def described(graph):
        return {(type(node), node.iri, node.label) for node in graph.nodes}

    assert described(kg) <= described(read_back)
    assert lost_in_rdf(kg, read_back) == []


def test_the_declarations_and_labels_of_a_graph_drawn_by_hand():
    g = knowledge_graph_to_rdf(_library())

    assert set(g.objects(EX.wrote, RDF.type)) == {OWL.ObjectProperty}
    assert set(g.objects(EX.pages, RDF.type)) == {OWL.DatatypeProperty}
    assert set(g.objects(EX.title, RDF.type)) == {RDF.Property}
    assert not list(g.objects(rdflib.XSD.integer, RDF.type))
    assert set(g.subjects(RDF.type, OWL.Class)) == {EX.Person, EX.Author, EX.Book}
    assert set(g.subject_objects(RDFS.label)) == {
        (EX.Author, Literal("A writer")), (EX.austen, Literal("Jane Austen")), (EX.alone, Literal("Alone")),
    }


def test_a_class_its_file_used_undeclared_stays_undeclared(tmp_path):
    path = tmp_path / "in.ttl"
    path.write_text(f"<{EX.emma}> a <{EX.Book}> .", encoding="utf-8")

    g = knowledge_graph_to_rdf(owl_file_to_knowledge_graph(str(path)))

    assert isomorphic(g, rdflib.Graph().parse(path))


def test_a_class_and_an_individual_of_one_iri_are_both_read_back(tmp_path):
    kg = KnowledgeGraph(name="Punned", nodes={KGClass(id="c", label="Eagle", iri=str(EX.Eagle)),
                                              KGIndividual(id="i", label="Eagle", iri=str(EX.Eagle))})
    assert lost_in_rdf(kg, _read_back(kg, tmp_path)) == []


def _graph(*nodes, edges=(), axioms=None):
    return KnowledgeGraph(name="Graph", nodes=set(nodes), edges=set(edges), axioms=axioms or [])


_A = KGIndividual(id="a", label="a", iri=str(EX.a))
_B = KGIndividual(id="b", label="b", iri=str(EX.b))
_FIVE = KGLiteral(id="five", value="005", datatype=XSD_INTEGER)
_C = KGClass(id="C", label="C", iri=str(EX.C))
_D = KGClass(id="D", label="D", iri=str(EX.D))


@pytest.mark.parametrize("kg, lost", [
    (_graph(_FIVE), "KGLiteral '005', which no edge reaches"),
    (_graph(KGBlank(id="blank")), "KGBlank 'blank', which no edge reaches"),
    (_graph(KGIndividual(id="1", label="Emma"), KGIndividual(id="2", label="Emma")),
     "KGIndividual 'Emma' (id '2'), which has the IRI of '1'"),
    (_graph(_A, _B, edges=[KGEdge(id="e", source=_A, target=_B, label="type", iri=str(RDF.type))]),
     "the kind of KGIndividual 'b', which reads back as KGClass"),
    (_graph(_A, _B, edges=[KGEdge(id="e", source=_A, target=_B, label="lives in", iri=str(EX.livesIn))]),
     "the label of the edge 'a' -lives in-> 'b', which reads back as 'livesIn'"),
    (_graph(_A, _FIVE, edges=[KGEdge(id="e", source=_A, target=_FIVE, label="n", iri=str(EX.n))]),
     "the value of KGLiteral '005', which reads back as '5'"),
    (_graph(_A, _FIVE, edges=[KGEdge(id="e", source=_FIVE, target=_A, label="n", iri=str(EX.n))]),
     "the edge '005' -n-> 'a', which starts at a literal"),
    (_graph(KGClass(id="C", label="C", iri=str(EX.C), metadata={"note": "x"})), "the metadata note of KGClass 'C'"),
    (_graph(_C, _D, axioms=[DisjointClassesAxiom(["C", "D"])]), "DisjointClassesAxiom(class_ids=['C', 'D'])"),
    # Read as a SHACL shape, as it is one too in a file of both vocabularies
    (_graph(_C, KGNodeConstraint(id="n", label="n", metadata={"constraintSpecs": [
        {"kind": "unionOf", "value": [str(EX.C)]}]})), "1 unionOf constraint"),
])
def test_what_rdf_has_no_place_for_is_named(kg, lost, tmp_path):
    assert lost in lost_in_rdf(kg, _read_back(kg, tmp_path))


def test_an_imported_ontology_loses_nothing(tmp_path):
    files = [path for path in _NOTATIONS.rglob("*.ttl") if path.name != "bibo-shapes.ttl"]
    assert files
    for path in files:
        kg = owl_file_to_knowledge_graph(str(path))
        assert lost_in_rdf(kg, _read_back(kg, tmp_path)) == [], path.name


def test_the_shape_links_the_export_leaves_out_are_named(tmp_path):
    kg = owl_file_to_knowledge_graph(str(next(_NOTATIONS.rglob("bibo-shapes.ttl"))))
    lost = lost_in_rdf(kg, _read_back(kg, tmp_path, vocab="shacl"))
    assert "the edge 'Journal-editor' -qualifiedMinCount-> '1'" in lost
