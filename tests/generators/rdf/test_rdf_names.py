"""The vocabulary is valid Turtle whatever the names of the model are."""

import warnings
from urllib.parse import unquote

import pytest
import rdflib
from rdflib import RDF, RDFS

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Enumeration, EnumerationLiteral, Generalization, Metadata, Multiplicity,
    Property, StringType,
)
from besser.generators.rdf import RDFGenerator

EX = "http://example.org/vocab#"


def _graph(tmp_path, model):
    RDFGenerator(model, output_dir=str(tmp_path)).generate()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return rdflib.Graph().parse(tmp_path / "vocabulary.ttl", format="turtle")


@pytest.mark.parametrize("name", [
    "Reader's", 'Book"Q', "a;b", "back\\slash", "50%", "a.b", "v1.", ".x", "1st", "line\nbreak", "a:b", "été"])
def test_names_survive_the_turtle_file(tmp_path, name):
    """A name was written as it is: an apostrophe or a quote made a file that no RDF tool can read, and a
    line break started a statement of its own."""
    parent, child = Class(f"P{name}"), Class(name, attributes={Property(f"f{name}", StringType)})
    status = Enumeration(f"E{name}", literals={EnumerationLiteral(f"l{name}")})
    child.attributes |= {Property(f"s{name}", status)}
    ends = {Property(f"a{name}", parent, multiplicity=Multiplicity(0, "*")), Property(f"b{name}", child)}
    graph = _graph(tmp_path, DomainModel("Library", types={parent, child, status}, associations={
        BinaryAssociation("link", ends)}, generalizations={Generalization(general=parent, specific=child)}))

    labels = {str(label): subject for subject, label in graph.subject_objects(RDFS.label)}
    classes, properties = {f"P{name}", name, f"E{name}"}, {f"f{name}", f"s{name}"}
    assert classes | properties | {f"l{name}"} <= set(labels)
    for label, subject in labels.items():
        assert unquote(str(subject)) == EX + label
    assert {str(graph.value(subject, RDFS.label)) for subject in graph.subjects(RDF.type, RDFS.Class)} == classes
    assert (labels[name], RDFS.subClassOf, labels[f"P{name}"]) in graph


def test_ordinary_names_are_written_as_they_are(tmp_path):
    _graph(tmp_path, DomainModel("Library", types={Class("Café"), Class("Book_2")}))
    text = (tmp_path / "vocabulary.ttl").read_text(encoding="utf-8")
    assert "ex:Café rdf:type" in text and "ex:Book_2 rdf:type" in text


def test_a_uri_cannot_end_its_brackets(tmp_path):
    """``metadata.uri`` is free text as well."""
    book = Class("Book", metadata=Metadata(uri="http://example.org/a book> . <x"))
    graph = _graph(tmp_path, DomainModel("Library", types={book}))
    assert list(map(str, graph.subjects(RDFS.label))) == ["http://example.org/a%20book%3E%20.%20%3Cx"]
