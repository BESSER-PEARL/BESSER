"""Each input of a form edits the attribute it names, in whatever script the model is written.

Names were compared by their letters a to z and digits only. Of ``имя``, ``год`` and ``рост`` nothing was
left, so every input of the form was bound to the same attribute (a different one from run to run) and the
form could not save a record; ``été`` was taken for ``t``.
"""
import json

import pytest

from tests.generators.react.conftest import jsx_tag


def _form(names):
    return {"type": "gui-form", "tagName": "form",
            "attributes": {"id": "the-form", "data-gui-type": "Form", "data-source": "cls-Thing"},
            "components": [
                *({"tagName": "input", "type": "input", "attributes": {"name": name, "id": f"in-{index}", "type": "text"}}
                  for index, name in enumerate(names)),
                {"tagName": "button", "attributes": {"type": "submit"},
                 "components": [{"type": "textnode", "content": "Save"}]}]}


def _bound(build_app, attributes, inputs):
    """The attribute each input of the generated form sets, in the order of ``inputs``."""
    app = build_app({"Thing": [(name, "str") for name in attributes]}, {"Things": [_form(inputs)]})
    block = jsx_tag(app.page("Things"), "FormBlock")
    fields = json.JSONDecoder().raw_decode(block[block.index("fields={") + len("fields={"):])[0]
    return [field["field"] for field in fields]


@pytest.mark.parametrize("names", [
    ("имя", "год", "рост"),      # Cyrillic
    ("όνομα", "ηλικία"),         # Greek
    ("姓名", "年龄"),              # Chinese
    ("कि", "की"),                # Hindi: the two differ in a vowel sign, a combining mark
    ("été", "t"),                # only the accented letters differ
    ("start_date", "startDate"), # the exact name goes first
    ("nom", "age"),
])
def test_each_input_edits_the_attribute_it_names(build_app, names):
    assert _bound(build_app, names, names) == list(names)


def test_a_name_spelled_apart_still_finds_its_attribute(build_app):
    assert _bound(build_app, ("orderDate", "unit_price"), ("order-date", "UnitPrice")) == ["orderDate", "unit_price"]
