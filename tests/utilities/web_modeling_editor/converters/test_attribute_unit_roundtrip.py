"""An attribute's ``unit`` survives JSON -> B-UML -> JSON and the B-UML ``.py`` export."""
from besser.utilities.buml_code_builder.domain_model_builder import domain_model_to_code
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.class_diagram_converter import (
    class_buml_to_json,
    parse_buml_content,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.class_diagram_processor import (
    process_class_diagram,
)


def _diagram(*rows: dict) -> dict:
    """A v4 class diagram with one ``Item`` class holding the given attribute rows."""
    attributes = [
        {"id": f"a{i}", "attributeType": "float", "visibility": "public", **row}
        for i, row in enumerate(rows)
    ]
    return {
        "title": "T",
        "model": {
            "version": "4.0.0",
            "type": "ClassDiagram",
            "nodes": [
                {"id": "c1", "type": "class",
                 "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
                 "data": {"name": "Item", "stereotype": None, "attributes": attributes, "methods": []}},
            ],
            "edges": [],
        },
    }


def _attributes(model):
    return {a.name: a for a in model.get_class_by_name("Item").attributes}


def _rows(model):
    nodes = class_buml_to_json(model)["nodes"]
    item = next(n for n in nodes if n["data"]["name"] == "Item")
    return {row["name"]: row for row in item["data"]["attributes"]}


def test_unit_is_read_from_the_attribute_row():
    model = process_class_diagram(_diagram({"name": "weight", "unit": "kg"}))
    assert _attributes(model)["weight"].unit == "kg"


def test_unit_round_trips():
    model = process_class_diagram(_diagram({"name": "weight", "unit": "kg"}, {"name": "price", "unit": "EUR"}))
    rows = _rows(model)
    assert rows["weight"]["unit"] == "kg"
    assert rows["price"]["unit"] == "EUR"

    again = _rows(process_class_diagram({"title": "T", "model": {
        "version": "4.0.0", "type": "ClassDiagram", **class_buml_to_json(model)}}))
    assert again["weight"]["unit"] == "kg"
    assert again["price"]["unit"] == "EUR"


def test_row_without_unit_has_none_and_writes_no_key():
    model = process_class_diagram(_diagram({"name": "weight"}))
    assert _attributes(model)["weight"].unit is None
    assert "unit" not in _rows(model)["weight"]


def test_blank_unit_reads_as_none():
    model = process_class_diagram(_diagram({"name": "weight", "unit": "   "}, {"name": "empty", "unit": ""}))
    attributes = _attributes(model)
    assert attributes["weight"].unit is None
    assert attributes["empty"].unit is None
    assert "unit" not in _rows(model)["weight"]


def test_non_text_unit_reads_as_none():
    model = process_class_diagram(_diagram({"name": "weight", "unit": 5}))
    assert _attributes(model)["weight"].unit is None


def test_unit_survives_the_python_export(tmp_path):
    model = process_class_diagram(_diagram({"name": "weight", "unit": "kg"}, {"name": "plain"}))
    path = tmp_path / "model.py"
    domain_model_to_code(model, str(path))
    reloaded = parse_buml_content(path.read_text(encoding="utf-8"))
    attributes = _attributes(reloaded)
    assert attributes["weight"].unit == "kg"
    assert attributes["plain"].unit is None
