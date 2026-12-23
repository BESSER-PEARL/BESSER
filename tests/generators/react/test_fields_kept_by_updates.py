"""What an update never changes (the key of a record, a password, the records of a link) is shown, not asked for.

The edit form and the edit dialog of a table offered such a field like any other one. The backend ignored what was
typed and answered 200, and the app said that it was saved.
"""
import json
import logging

import pytest

CLASSES = {
    "Book": [("isbn", "str", {"isId": True}), ("title", "str"), ("password", "str")],
    "Author": [("name", "str")],
    "Contract": [("share", "int")],
}
ASSOCIATIONS = [("writes", ("Author", "authors", "0..*"), ("Book", "books", "0..*"))]


def _field(name, kind="text", gui_type="Text"):
    return {"type": f"gui-input-{kind}", "tagName": "div", "components": [], "attributes": {
        "id": f"w-{name}", "data-gui-type": gui_type, "data-field-name": name}}


def _form(class_name, *fields, mode="edit"):
    return {"type": "gui-form", "tagName": "form", "components": list(fields), "attributes": {
        "id": "form", "data-gui-type": "Form", "data-source": f"cls-{class_name}", "data-mode": mode}}


def _table(class_name):
    return {"type": "table", "attributes": {"id": "table", "data-source": f"cls-{class_name}",
                                            "action-buttons": True, "columns": "[]"}}


@pytest.fixture
def app(build_app):
    def build(*components, cls="Book"):
        return build_app(CLASSES, {"Home": [], "Record": {
            "components": list(components), "record_class": f"cls-{cls}"}}, ASSOCIATIONS, {"writes": "Contract"})
    return build


def _form_columns(app, jsx):
    table = jsx(app.page("Record"), "TableBlock")
    options = json.JSONDecoder().raw_decode(table[table.index("options={") + len("options={"):])[0]
    return {column["field"]: column.get("fixed", False) for column in options["formColumns"]}


def test_an_edit_form_shows_the_key_without_letting_it_be_changed(app, caplog):
    fields = _field("isbn"), _field("title"), _field("password", "password", "Password")
    with caplog.at_level(logging.WARNING):
        source = app(_form("Book", *fields)).page("Record")

    fixed = source.split("<fieldset disabled")[1:]
    assert len(fixed) == 2
    assert ['id="isbn"' in fixed[0].split("</fieldset>")[0], 'id="password"' in fixed[1].split("</fieldset>")[0]] == [True, True]
    assert "required" not in fixed[0].split("</fieldset>")[0]
    assert "shows isbn without letting it be changed" in caplog.text
    # A new book needs both
    assert "<fieldset" not in app(_form("Book", *fields, mode="create")).page("Record")


def test_an_edit_form_of_a_link_shows_the_two_records_it_joins(app):
    source = app(_form("Contract", _field("share"), _field("books", "dropdown", "Dropdown")), cls="Contract").page("Record")
    (fixed,) = source.split("<fieldset disabled")[1:]
    assert "<LookupSelect" in fixed.split("</fieldset>")[0]


def test_the_edit_dialog_of_a_table_shows_them_only(app, jsx):
    built = app(_table("Book"))
    assert _form_columns(built, jsx) == {"isbn": True, "title": False, "password": True, "authors": False}
    assert _form_columns(app(_table("Contract"), cls="Contract"), jsx) == {"share": False, "authors": True, "books": True}

    dialog = built.file("components", "table", "TableComponent.tsx")
    assert dialog.count("if (col.readOnly || (col.fixed && modalMode === 'edit')) {") == 2
    # Its stored value is sent: the backend refuses an update without the key
    assert "if (col.readOnly) {" in dialog[dialog.index("const processedValues"):]


def test_the_fields_shown_only_are_those_the_backend_keeps(app, jsx):
    built = app(_table("Book"))
    with built.backend() as client:
        assert client.post("/book/", json={"isbn": "A1", "title": "Dune", "password": "x"}).status_code == 200
        answer = client.put("/book/A1/", json={"isbn": "B2", "title": "Emma", "password": "y"})
        assert answer.status_code == 200
        (book,) = client.get("/book/").json()
    assert (book["isbn"], book["title"], "password" in book) == ("A1", "Emma", False)
