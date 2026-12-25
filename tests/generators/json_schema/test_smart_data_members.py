"""The Smart Data schema and examples of a class have its inherited members, and the examples fit the schema."""

import json

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DateType, DomainModel, Generalization, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.json import JSONSchemaGenerator


@pytest.fixture
def car(tmp_path):
    """The folder of ``Car``, a ``Vehicle`` with many ``tags`` and one ``owner``, whose ``code`` is a number."""
    vehicle = Class("Vehicle", {Property("built", DateType), Property("code", StringType)})
    car = Class("Car", {Property("code", IntegerType)})
    person, tag = Class("Person"), Class("Tag")
    JSONSchemaGenerator(DomainModel("Fleet", types={vehicle, car, person, tag}, associations={
        BinaryAssociation("owns", {Property("owner", person, multiplicity=Multiplicity(1, 1)),
                                   Property("vehicles", vehicle, multiplicity=Multiplicity(0, "*"))}),
        BinaryAssociation("marks", {Property("tags", tag, multiplicity=Multiplicity(0, "*")),
                                    Property("marked", vehicle, multiplicity=Multiplicity(0, "*"))}),
    }, generalizations={Generalization(general=vehicle, specific=car)}), str(tmp_path), mode="smart_data").generate()
    return tmp_path / "Car"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_schema_has_the_inherited_members(car):
    members = _read(car / "schema.json")["allOf"][2]["properties"]
    assert set(members) == {"type", "built", "code", "owner", "tags"}
    assert members["code"]["type"] == "integer", "the attribute of the class itself replaces the inherited one"
    assert members["tags"]["type"] == "array" and members["owner"]["type"] == "string"


def test_the_example_fits_the_schema(car):
    jsonschema = pytest.importorskip("jsonschema")
    example = _read(car / "examples/example.json")
    jsonschema.validate(example, _read(car / "schema.json")["allOf"][2])
    assert example["tags"] == ["urn:ngsi-ld:tags:tags-01"]


def test_a_list_of_links_is_a_relationship(car):
    tags = ["urn:ngsi-ld:tags:tags-01"]
    assert _read(car / "examples/example-normalized.json")["tags"] == {"type": "Relationship", "value": tags}
    assert _read(car / "examples/example-normalized.jsonld")["tags"] == {"type": "Relationship", "object": tags}
