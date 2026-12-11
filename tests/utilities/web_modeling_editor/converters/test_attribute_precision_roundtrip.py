"""An attribute's ``precision`` survives JSON -> B-UML -> JSON and the B-UML ``.py`` export."""
import pytest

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


def test_precision_is_read_from_the_attribute_row():
    model = process_class_diagram(_diagram({"name": "price", "precision": 2}))
    assert _attributes(model)["price"].precision == 2


def test_precision_round_trips_including_zero_and_with_unit():
    model = process_class_diagram(_diagram(
        {"name": "price", "precision": 2, "unit": "EUR"},
        {"name": "count", "precision": 0},
    ))
    rows = _rows(model)
    assert rows["price"]["precision"] == 2
    assert rows["price"]["unit"] == "EUR"
    assert rows["count"]["precision"] == 0

    again = _rows(process_class_diagram({"title": "T", "model": {
        "version": "4.0.0", "type": "ClassDiagram", **class_buml_to_json(model)}}))
    assert again["price"]["precision"] == 2
    assert again["price"]["unit"] == "EUR"
    assert again["count"]["precision"] == 0


def test_row_without_precision_has_none_and_writes_no_key():
    model = process_class_diagram(_diagram({"name": "price"}))
    assert _attributes(model)["price"].precision is None
    assert "precision" not in _rows(model)["price"]


@pytest.mark.parametrize("value", [True, "2", 2.5, None, [2]])
def test_non_int_precision_reads_as_none(value):
    model = process_class_diagram(_diagram({"name": "price", "precision": value}))
    assert _attributes(model)["price"].precision is None
    assert "precision" not in _rows(model)["price"]


def test_negative_precision_is_refused_and_points_at_the_attribute():
    # The setter's ValueError passes through ``errors_about``, which tags it with the editor element ids.
    with pytest.raises(ValueError) as error:
        process_class_diagram(_diagram({"name": "price", "precision": -1}))
    assert error.value.element_ids == ("a0", "c1")


def test_precision_survives_the_python_export(tmp_path):
    model = process_class_diagram(_diagram(
        {"name": "price", "precision": 2},
        {"name": "count", "precision": 0},
        {"name": "plain"},
    ))
    path = tmp_path / "model.py"
    domain_model_to_code(model, str(path))
    reloaded = parse_buml_content(path.read_text(encoding="utf-8"))
    attributes = _attributes(reloaded)
    assert attributes["price"].precision == 2
    assert attributes["count"].precision == 0
    assert attributes["plain"].precision is None
