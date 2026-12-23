"""Two ``inv`` under one ``context`` in an editor constraint give two constraints.

The conversion raised a ``TypeError`` that no caller expected, so ``/validate-diagram`` answered
"An unexpected error occurred during validation" and ``/generate-output`` 500, for any model.
"""

from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.class_diagram_converter import (
    class_buml_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.class_diagram_processor import (
    process_class_diagram,
)


def _diagram(expression):
    return {"title": "Bank", "model": {"version": "4.0.0", "type": "ClassDiagram", "edges": [], "nodes": [{
        "id": "account", "type": "class", "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
        "data": {
            "name": "Account", "methods": [],
            "attributes": [{"id": "n", "name": "n", "attributeType": "int", "visibility": "public"}],
            "oclConstraints": [{"id": "rule", "expression": expression}],
        },
    }]}}


def _rules(model):
    return {c.name: c.expression for c in model.constraints}


def test_each_invariant_is_kept_with_its_name_through_json():
    model = process_class_diagram(_diagram("context Account inv a: self.n > 0 inv b: self.n < 100"))

    expected = {"a": "context Account inv a: self.n > 0", "b": "context Account inv b: self.n < 100"}
    assert _rules(model) == expected
    assert not model.ocl_warnings

    again = process_class_diagram({"title": "Bank", "model": class_buml_to_json(model)})
    assert _rules(again) == expected


def test_a_bad_invariant_does_not_lose_the_other_one():
    model = process_class_diagram(_diagram("context Account inv a: self.missing > 0 inv b: self.n < 100"))

    assert _rules(model) == {"b": "context Account inv b: self.n < 100"}
    [warning] = model.ocl_warnings
    assert "'missing'" in warning


def test_unnamed_invariants_get_different_names():
    model = process_class_diagram(_diagram("context Account inv: self.n > 0 inv: self.n < 100"))

    assert len(_rules(model)) == 2
