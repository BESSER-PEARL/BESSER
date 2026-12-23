"""What the import of a GUI says about components whose class, attribute or setting is missing."""

import logging

import pytest

from besser.BUML.metamodel.gui import Form, Table
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram, process_gui_diagram


def _class(name, attributes, methods=()):
    return {"id": f"c-{name}", "type": "class", "data": {
        "name": name, "methods": list(methods),
        "attributes": [{"id": f"a-{name}-{original}", "name": current, "attributeType": "str"}
                       for original, current in attributes.items()],
    }}


CANCEL = {"id": "m-cancel", "name": "cancel", "code": "def cancel(self):\n    pass",
          "parameters": [{"id": "self", "name": "self", "parameterType": "str"}]}


def _import(components, **page):
    """The GUI of a library whose Book.release was renamed to published_on, and whose Author was deleted."""
    book = _class("Book", {"title": "title", "release": "published_on"}, [CANCEL])
    classes = {"title": "Library", "model": {"version": "4.0.0", "type": "ClassDiagram", "nodes": [book], "edges": []}}
    gui = {"pages": [{"id": "p", "name": "Books", "route_path": "/books", **page,
                      "frames": [{"component": {"type": "wrapper", "components": components}}]}], "styles": []}
    model = process_gui_diagram(gui, classes["model"], process_class_diagram(classes))
    return next(iter(next(iter(model.modules)).screens)).view_elements


def _table(source="c-Book", columns=(), **attributes):
    return {"type": "table", "attributes": {"id": "t", "chart-title": "Book list", "data-source": source,
                                            "columns": list(columns), **attributes}}


def _button(**attributes):
    return {"type": "action-button", "components": [{"type": "textnode", "content": "Cancel"}], "attributes": {
        "id": "b", "class": "action-button-component", "data-button-label": "Cancel", "data-action-type": "run-method",
        "data-method-class": "c-Book", "data-method": "m-cancel", **attributes}}


def _field(name, **attributes):
    return {"type": "gui-input-text", "tagName": "div", "attributes": {
        "id": f"f-{name}", "data-gui-type": "text", "data-label": name.title(), "data-field-name": name, **attributes}}


def _warnings(caplog):
    return [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]


def test_a_renamed_attribute_keeps_its_column_and_its_form_field():
    columns = [{"field": "release", "fieldId": "a-Book-release", "label": "Release", "columnType": "field"}]
    form = {"type": "gui-form", "tagName": "form", "attributes": {"id": "form", "data-gui-type": "Form", "data-source": "c-Book"},
            "components": [_field("title"), _field("release", **{"data-field-id": "a-Book-release"})]}
    elements = _import([_table(columns=columns), form])

    table = next(element for element in elements if isinstance(element, Table))
    assert [column.field.name for column in table.columns] == ["published_on"]
    bound = next(element for element in elements if isinstance(element, Form)).inputFields
    assert {field.data_binding.data_field.name for field in bound} == {"title", "published_on"}


def test_a_column_and_a_field_that_name_nothing_are_reported(caplog):
    form = {"type": "gui-form", "tagName": "form", "attributes": {"id": "form", "data-gui-type": "Form", "data-source": "c-Book"},
            "components": [_field("title"), _field("release")]}
    _import([_table(columns=[
        {"field": "release", "label": "Release", "columnType": "field"},
        {"field": "author", "label": "Author", "columnType": "lookup", "lookupEntity": "c-Author", "lookupField": "name"},
    ]), form])

    warnings = "\n".join(_warnings(caplog))
    assert "The column 'Release' of table 'Book list' is left out" in warnings
    assert "The column 'Author' of table 'Book list' is left out" in warnings
    assert "The field 'Release' of form" in warnings
    assert len(_warnings(caplog)) == 3


@pytest.mark.parametrize("component, name", [
    (_table(source="c-Author"), "Book list"),
    ({"type": "bar-chart", "attributes": {"id": "c", "chart-title": "Never bound", "series": '[{"name": "Series 1", "data": []}]'}}, "Never bound"),
    ({"type": "metric-card", "attributes": {"id": "m", "metric-title": "Total"}}, "Total"),
    ({"type": "map", "attributes": {"id": "map", "map-layers": '[{"name": "Shops", "data-source": "c-Book"}]'}}, "Shops"),
    (_button(**{"data-method": "m-gone", "data-instance-source": "t"}), "Cancel"),
], ids=["deleted class", "chart", "metric", "map", "deleted method"])
def test_a_component_that_does_nothing_is_reported(caplog, component, name):
    _import([component])
    assert any("Page 'Books'" in warning and name in warning for warning in _warnings(caplog)), _warnings(caplog)


def test_connected_components_are_not_reported(caplog):
    _import([_table(columns=[{"field": "title", "label": "Title", "columnType": "field"}]), _button()], record_class="c-Book")
    _import([_table(), _button(**{"data-instance-source": "t"})])
    _import([_button()])  # no table and no open record: the app asks for the record
    assert _warnings(caplog) == []


def test_an_emptied_table_title_stays_empty():
    assert _import([_table(**{"chart-title": ""})]).pop().title == ""
