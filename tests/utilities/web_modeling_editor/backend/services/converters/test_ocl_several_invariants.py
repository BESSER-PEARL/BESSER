"""Two ``inv`` under one ``context`` in an editor constraint give two constraints.

The conversion raised a ``TypeError`` that no caller expected, so ``/validate-diagram`` answered
"An unexpected error occurred during validation" and ``/generate-output`` 500, for any model.
"""

import pytest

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
            "attributes": [{"id": name, "name": name, "attributeType": kind, "visibility": "public"}
                           for name, kind in (("n", "int"), ("name", "str"))],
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


def _saved_and_loaded(expression):
    """``{name: (expression, description)}`` after the first conversion and after a save and reload."""
    first = process_class_diagram(_diagram(expression))
    second = process_class_diagram({"title": "Bank", "model": class_buml_to_json(first)})
    assert not first.ocl_warnings and not second.ocl_warnings
    return [{c.name: (c.expression, c.description) for c in model.constraints} for model in (first, second)]


@pytest.mark.parametrize("text", [
    "context Account\n-- why a\ninv a: self.n > 0\n-- why b\ninv b: self.n < 100",
    "-- why a\ncontext Account inv a: self.n > 0\n-- why b\ncontext Account inv b: self.n < 100",
    "context Account -- why a\r\ninv a: self.n > 0\r\n-- why b\r\ninv b: self.n < 100",
])
def test_a_comment_line_describes_the_invariant_below_it(text):
    """The first invariant got both descriptions, and a save and reload lost it: on the one line a
    rule is stored on, the comment above it commented it out."""
    first, second = _saved_and_loaded(text)

    assert first == second
    assert {name: description for name, (_, description) in first.items()} == {"a": "why a", "b": "why b"}
    assert first["b"][0] == "context Account inv b: self.n < 100 -- why b"


def test_a_comment_inside_a_rule_does_not_cut_it():
    """``and self.n < 9`` was lost, without a message, when the diagram was saved and loaded."""
    first, second = _saved_and_loaded("context Account inv a: self.n > 0 -- low\n and self.n < 9 -- high")

    assert first == second == {"a": ("context Account inv a: self.n > 0  and self.n < 9 -- low high", "low high")}


def test_the_word_context_and_a_double_minus_in_a_string_are_kept():
    """The text was cut at ``context`` in a comment and at ``--`` in a string."""
    first, second = _saved_and_loaded(
        "context Account inv a: self.name <> 'x--y' -- in this context\ncontext Account inv b: self.n < 100")

    assert first == second
    assert first["a"] == ("context Account inv a: self.name <> 'x--y' -- in this context", "in this context")
