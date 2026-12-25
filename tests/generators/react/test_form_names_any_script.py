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


@pytest.mark.parametrize("field_setting", [
    {"data-field-name": "title"},
    {"data-field-name": "Title"},           # spelled with another case
    {"data-field-id": "attr-Thing-title"},  # what a rename leaves behind: the attribute is found by its id
])
def test_the_field_setting_goes_before_the_html_name(build_app, field_setting):
    """An input set to ``title`` whose html name is still that of another attribute, one that comes first
    in the class: the record got the typed title in its ``name`` column."""
    form = _form(("name", "isbn"))
    form["components"][0]["attributes"].update(field_setting)

    app = build_app({"Thing": [("name", "str"), ("title", "str"), ("isbn", "str")]}, {"Things": [form]})

    block = jsx_tag(app.page("Things"), "FormBlock")
    fields = json.JSONDecoder().raw_decode(block[block.index("fields={") + len("fields={"):])[0]
    assert [field["field"] for field in fields][:2] == ["title", "isbn"]  # the two inputs, as they stand
