"""A form gets a field for each attribute a new record cannot be saved without.

Someone drops the fields of a form one by one, or deletes one that looks unnecessary. The form for an Author
with only an e-mail field was generated as drawn: every submit was refused ("Name: please fill this in") on
a form that has no Name. A missing mandatory *relation* already got its choice of records.
"""
import json

from tests.generators.react.conftest import jsx_tag

CLASSES = {"Author": [
    ("name", "str"), ("email", "str", {"isOptional": True}), ("born", "date"), ("books", "int"),
    ("active", "bool"), ("country", "str", {"defaultValue": "LU"}), ("note", "str", {"isOptional": True}),
]}


def _form(*names, mode=None):
    attributes = {"id": "author-form", "data-gui-type": "Form", "data-source": "cls-Author"}
    if mode:
        attributes["data-mode"] = mode
    return {"type": "gui-form", "tagName": "form", "attributes": attributes, "components": [
        *({"tagName": "input", "type": "input", "attributes": {"name": name, "id": f"in-{name}", "type": "text"}}
          for name in names),
        {"tagName": "button", "attributes": {"type": "submit"}, "components": [{"type": "textnode", "content": "Save"}]},
    ]}


def _fields(page):
    block = jsx_tag(page, "FormBlock")
    start = block.index("fields={") + len("fields={")
    return {field["field"]: field for field in json.JSONDecoder().raw_decode(block[start:])[0]}


def test_a_form_without_a_mandatory_attribute_gets_a_field_for_it(build_app, caplog):
    with caplog.at_level("WARNING"):
        page = build_app(CLASSES, {"Authors": [_form("email")]}).page("Authors")

    # What a new author needs and the form did not ask for; not what is optional or has a default
    assert list(_fields(page)) == ["email", "name", "born", "books", "active"]
    assert "has no field for Author.name, which a new record needs" in caplog.text
    # Each with the control of its type, below the fields that were drawn
    for name, control in (("name", "text"), ("born", "date"), ("books", "number"), ("active", "checkbox")):
        assert f'type="{control}"' in jsx_tag(page, "input", f'id="{name}"')
    assert page.index('id="in-email"') < page.index('id="name"') < page.index('id="active"')


def test_a_form_that_asks_for_every_mandatory_attribute_is_generated_as_drawn(build_app, caplog):
    with caplog.at_level("WARNING"):
        page = build_app(CLASSES, {"Authors": [_form("name", "born", "books", "active")]}).page("Authors")

    assert list(_fields(page)) == ["name", "born", "books", "active"]
    assert "has no field for" not in caplog.text


def test_a_form_that_changes_a_record_gets_no_field(build_app):
    """An update sends back the stored value of what the form does not show."""
    page = build_app(CLASSES, {"Author": {"route_path": "/author", "record_class": "cls-Author",
                                          "components": [_form("email", mode="edit")]}}).page("Author")

    assert list(_fields(page)) == ["email"]
