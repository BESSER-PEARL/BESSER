"""Two ``int`` types are the same type.

``PrimitiveDataType("int") == IntegerType`` was False. A model converted from an editor diagram, or
copied because it has a ``"..."`` class, does not hold the shared constants, so the smart-data JSON
Schema gave every attribute the type ``string`` and an object refused its value with
"attribute 'pages' expects int, but got int".
"""

import copy
import json

import pytest

from besser.BUML.metamodel.object import AttributeLink, DataValue
from besser.BUML.metamodel.structural import Class, DomainModel, FloatType, IntegerType, PrimitiveDataType, Property
from besser.generators.json import JSONSchemaGenerator
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.class_diagram_processor import (
    process_class_diagram,
)


def test_primitive_types_are_equal_by_name():
    integer = PrimitiveDataType("int")

    assert integer == IntegerType and hash(integer) == hash(IntegerType)
    assert copy.deepcopy(IntegerType) == IntegerType
    assert integer != FloatType
    assert integer != Class("int") and integer != "int"


def test_an_object_takes_a_value_of_an_equal_type():
    pages = Property("pages", PrimitiveDataType("int"))

    link = AttributeLink(attribute=pages, value=DataValue(classifier=IntegerType, value=3))

    assert link.value.value == 3


def _class_node(name, attributes):
    return {
        "id": name, "type": "class", "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
        "data": {"name": name, "methods": [], "attributes": [
            {"id": f"{name}-{attribute}", "name": attribute, "attributeType": type_name, "visibility": "public"}
            for attribute, type_name in attributes.items()
        ]},
    }


@pytest.mark.parametrize("hidden", [[], [_class_node("...", {})]], ids=["no placeholder", "with a placeholder"])
def test_smart_data_keeps_the_types_of_an_editor_diagram(tmp_path, hidden):
    book = _class_node("Book", {"pages": "int", "price": "float", "released": "date", "ok": "bool"})
    model = process_class_diagram({"title": "Shop", "model": {
        "version": "4.0.0", "type": "ClassDiagram", "nodes": [book, *hidden], "edges": [],
    }})

    JSONSchemaGenerator(model=model, output_dir=str(tmp_path), mode="smart_data").generate()

    [path] = tmp_path.rglob("schema.json")
    schema = json.loads(path.read_text(encoding="utf-8"))
    properties = {**schema.get("properties", {})}
    for part in schema.get("allOf", []):
        properties.update(part.get("properties", {}))
    assert {name: properties[name]["type"] for name in ("pages", "price", "released", "ok")} == {
        "pages": "integer", "price": "number", "released": "string", "ok": "boolean",
    }
    assert properties["released"]["format"] == "date"


def test_a_model_holds_one_type_per_primitive_name():
    model = DomainModel("Shop", types={Class("Book"), PrimitiveDataType("int")})

    assert [t.name for t in model.types].count("int") == 1
