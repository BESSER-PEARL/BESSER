import os
from datetime import datetime

import pytest
from rdflib import Graph, Namespace, RDFS

from besser.generators.rdf import RDFGenerator
from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Multiplicity, Property, Enumeration, EnumerationLiteral,
)


@pytest.fixture
def domain_model(library_book_author_model):
    """Extend the shared Library-Book-Author model with an enumeration.

    The RDF generator tests need a MemberType enum on Author, so we add
    it on top of the shared fixture.
    """
    model = library_book_author_model

    # Add MemberType enumeration
    member_type = Enumeration(
        name="MemberType",
        literals={
            EnumerationLiteral(name="ADULT"),
            EnumerationLiteral(name="SENIOR"),
            EnumerationLiteral(name="STUDENT"),
            EnumerationLiteral(name="CHILD"),
        },
    )

    # Find the Author class and add the 'member' attribute
    author = next(t for t in model.types if t.name == "Author")
    member_prop = Property(name="member", type=member_type)
    author.attributes = author.attributes | {member_prop}

    # Add the enum to the model types
    model.types = model.types | {member_type}

    return model

def test_rdf_classes_exist(domain_model, tmpdir):
    output_dir = tmpdir.mkdir("output")
    generator = RDFGenerator(model=domain_model, output_dir=str(output_dir))
    generator.generate()

    output_file = os.path.join(str(output_dir), "vocabulary.ttl")
    assert os.path.isfile(output_file)

    with open(output_file, "r", encoding="utf-8") as f:
        rdf_code = f.read()

    # Check for class definitions
    assert "ex:Library rdf:type rdfs:Class" in rdf_code
    assert "ex:Book rdf:type rdfs:Class" in rdf_code
    assert "ex:Author rdf:type rdfs:Class" in rdf_code

def test_rdf_properties_exist(domain_model, tmpdir):
    output_dir = tmpdir.mkdir("output")
    generator = RDFGenerator(model=domain_model, output_dir=str(output_dir))
    generator.generate()

    output_file = os.path.join(str(output_dir), "vocabulary.ttl")
    assert os.path.isfile(output_file)

    with open(output_file, "r", encoding="utf-8") as f:
        rdf_code = f.read()

    # Check for property definitions
    assert "ex:name rdf:type rdf:Property" in rdf_code
    assert "ex:address rdf:type rdf:Property" in rdf_code
    assert "ex:title rdf:type rdf:Property" in rdf_code
    assert "ex:pages rdf:type rdf:Property" in rdf_code
    assert "ex:release rdf:type rdf:Property" in rdf_code
    assert "ex:email rdf:type rdf:Property" in rdf_code

def test_rdf_associations_exist(domain_model, tmpdir):
    output_dir = tmpdir.mkdir("output")
    generator = RDFGenerator(model=domain_model, output_dir=str(output_dir))
    generator.generate()

    output_file = os.path.join(str(output_dir), "vocabulary.ttl")
    assert os.path.isfile(output_file)

    with open(output_file, "r", encoding="utf-8") as f:
        rdf_code = f.read()

    # Check for association properties
    assert "ex:locatedIn rdf:type rdf:Property" in rdf_code or "ex:has rdf:type rdf:Property" in rdf_code
    assert "ex:writtenBy rdf:type rdf:Property" in rdf_code or "ex:publishes rdf:type rdf:Property" in rdf_code

def test_rdf_enumerations_exist(domain_model, tmpdir):
    output_dir = tmpdir.mkdir("output")
    generator = RDFGenerator(model=domain_model, output_dir=str(output_dir))
    generator.generate()

    output_file = os.path.join(str(output_dir), "vocabulary.ttl")
    assert os.path.isfile(output_file)

    with open(output_file, "r", encoding="utf-8") as f:
        rdf_code = f.read()

    # Check for enumeration class and literals
    assert "ex:MemberType rdf:type rdfs:Class" in rdf_code
    assert "ex:ADULT rdf:type ex:MemberType" in rdf_code
    assert "ex:SENIOR rdf:type ex:MemberType" in rdf_code
    assert "ex:STUDENT rdf:type ex:MemberType" in rdf_code
    assert "ex:CHILD rdf:type ex:MemberType" in rdf_code

def test_rdf_escapes_description_in_turtle_literal(domain_model, tmpdir):
    """A quote or line break in a description stays inside its rdfs:comment literal."""
    from besser.BUML.metamodel.structural import Metadata

    book = next(t for t in domain_model.types if t.name == "Book")
    book.metadata = Metadata(description='A "rare" book\nwith notes')
    RDFGenerator(model=domain_model, output_dir=str(tmpdir)).generate()

    with open(os.path.join(str(tmpdir), "vocabulary.ttl"), encoding="utf-8") as f:
        content = f.read()
    assert 'rdfs:comment "A \\"rare\\" book\\nwith notes"' in content


def test_a_property_points_from_its_class_to_its_type(tmp_path):
    """A one-to-many link pointed the other way, and an enumeration was a type of XML Schema."""
    status = Enumeration("Status", {EnumerationLiteral("OPEN")})
    team = Class("Team", attributes={Property("status", status)})
    player = Class("Player")
    team_end = Property("team", team, multiplicity=Multiplicity(0, 1), timestamp=datetime(2024, 1, 1))
    players = Property("players", player, multiplicity=Multiplicity(0, "*"), timestamp=datetime(2024, 1, 2))
    model = DomainModel("League", types={status, team, player},
                        associations={BinaryAssociation("plays", {team_end, players})})
    RDFGenerator(model, output_dir=str(tmp_path)).generate()
    graph = Graph().parse(tmp_path / "vocabulary.ttl")
    ex = Namespace("http://example.org/vocab#")
    assert (graph.value(ex.players, RDFS.domain), graph.value(ex.players, RDFS.range)) == (ex.Team, ex.Player)
    assert (graph.value(ex.status, RDFS.domain), graph.value(ex.status, RDFS.range)) == (ex.Team, ex.Status)
