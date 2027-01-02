"""A button whose table is gone works as one that never named a table.

The editor binds a button to the table of its page by the table's id. When that table is deleted and another
one dropped, the button kept the old id: in the app it stayed grey ("Select a row in the table first") or said
"The table for this action is not on this page", and nothing in the editor or the log said why.
"""
import os

from besser.generators.react import ReactGenerator
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram,
    process_gui_diagram,
)
from tests.generators.react.conftest import GeneratedApp, class_diagram, gui_json
from tests.generators.react.test_crud_buttons import _crud_button, _table

METHOD_CLASSES = {"Book": [("title", "str")]}


def _method_app(tmp_path, pages):
    """An app whose Book has a method ``discount``; ``pages`` may hold buttons that run it."""
    classes = class_diagram(METHOD_CLASSES)
    classes["nodes"][0]["data"]["methods"] = [{
        "id": "meth-discount", "name": "+ discount()", "visibility": "public", "code": "",
        "implementationType": "none"}]
    project_gui = gui_json(pages)
    domain = process_class_diagram({"title": "Domain", "model": classes})
    gui_model = process_gui_diagram(project_gui, classes, domain)
    ReactGenerator(model=domain, gui_model=gui_model, output_dir=str(tmp_path)).generate()
    return GeneratedApp(gui_model, os.path.join(str(tmp_path), "src"))


def _method_button(table):
    return {"type": "action-button", "tagName": "button", "button-label": "Discount", "action-type": "run-method",
            "method-class": "cls-Book", "method": "meth-discount", "instance-source": table,
            "attributes": {"id": "btn-discount"}}


def test_a_button_whose_table_was_replaced_works_on_the_table_that_is_there(tmp_path, jsx, caplog):
    with caplog.at_level("WARNING"):
        app = _method_app(tmp_path, {"Books": [
            _table("table-new"),
            _crud_button("delete", "Remove", table="table-old"),
            _method_button("table-old"),
        ]})
    page = app.page("Books")

    assert 'tableId="table-new"' in jsx(page, "CrudButton")
    assert "table-old" not in page  # the method button asks which book, as one that never had a table
    assert "instanceSourceTableId" not in jsx(page, "MethodButton")
    assert "works on the table 'table-old', which is not there" in caplog.text


def test_a_button_keeps_the_table_it_can_work_with(tmp_path, jsx, caplog):
    """A row is chosen on the page of the button; "create" alone opens the table of another page."""
    with caplog.at_level("WARNING"):
        app = _method_app(tmp_path, {
            "Home": [_crud_button("create", "Add a book", table="table-books")],
            "Books": [_table(), _method_button("table-books"), _crud_button("delete", "Remove", table="table-books")],
        })

    assert 'tableId="table-books"' in jsx(app.page("Home"), "CrudButton") and "targetPath" in jsx(app.page("Home"), "CrudButton")
    assert 'instanceSourceTableId="table-books"' in jsx(app.page("Books"), "MethodButton")
    assert 'tableId="table-books"' in jsx(app.page("Books"), "CrudButton")
    assert "which is not there" not in caplog.text


def test_a_table_of_another_page_is_no_table_to_choose_a_row_in(tmp_path, jsx, caplog):
    """Such a Delete button opened the other page and deleted nothing; a method button stayed grey."""
    with caplog.at_level("WARNING"):
        app = _method_app(tmp_path, {
            "Home": [_table("table-home"), _crud_button("delete", "Remove", table="table-books"),
                     _method_button("table-books")],
            "Books": [_table()],
        })
    home = app.page("Home")

    delete = jsx(home, "CrudButton")
    assert 'tableId="table-home"' in delete and "targetPath" not in delete
    assert "instanceSourceTableId" not in jsx(home, "MethodButton")
    assert caplog.text.count("works on the table 'table-books', which is not there") == 2
