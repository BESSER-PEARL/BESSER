"""Create/update/delete buttons of a GUI model must act in the generated app.

The editor's action button stores ``data-action-type`` = create|update|delete,
the entity's class *id* in ``data-entity-class`` and optionally the table in
``data-instance-source``. The processor parsed them, but resolved the action's
class by *name* (so it stayed unset) and the instance source by the element's
sanitized name (so ``table-books`` never matched ``table_books``); the React
generator then rendered a plain ``<button>`` with no click handler.
"""
import json

from besser.BUML.metamodel.gui import Button
from besser.BUML.metamodel.gui.dashboard import Table
from besser.BUML.metamodel.gui.events_actions import Create, Delete

CLASSES = {"Book": [("title", "str"), ("pages", "int")]}


def _table(table_id="table-books"):
    return {"type": "table", "attributes": {"id": table_id, "chart-title": "Books", "data-source": "cls-Book"}}


def _crud_button(action, label, table=None, confirm=False):
    attributes = {"id": f"btn-{action}", "button-label": label, "data-action-type": action,
                  "data-entity-class": "cls-Book"}
    if table:
        attributes["data-instance-source"] = table
    component = {"type": "action-button", "tagName": "button", "attributes": attributes,
                 "components": [{"type": "textnode", "content": label}]}
    if confirm:
        component["confirmation-required"] = "true"
        component["confirmation-message"] = "Delete this book?"
    return component


def _buttons(gui_model):
    found = {}

    def walk(elements):
        for element in elements:
            if isinstance(element, Button):
                found[element.component_id] = element
            walk(getattr(element, "view_elements", ()) or ())

    for module in gui_model.modules:
        for screen in module.screens:
            walk(screen.view_elements)
    return found


def test_the_processor_resolves_the_class_id_and_the_table(build_app):
    app = build_app(CLASSES, {"Books": [
        _table(), _crud_button("create", "New book"), _crud_button("delete", "Remove", table="table-books"),
    ]})
    buttons = _buttons(app.gui_model)

    create = buttons["btn-create"]
    action = next(iter(next(iter(create.events)).actions))
    assert isinstance(action, Create)
    assert action.target_class is not None and action.target_class.name == "Book"
    assert create.entity_class.name == "Book"

    delete = buttons["btn-delete"]
    assert isinstance(next(iter(next(iter(delete.events)).actions)), Delete)
    assert isinstance(delete.instance_source, Table)
    assert delete.instance_source.component_id == "table-books"


def test_crud_buttons_drive_the_bound_table(build_app, jsx):
    app = build_app(CLASSES, {"Books": [
        _table(),
        _crud_button("create", "New book"),
        _crud_button("update", "Edit", table="table-books"),
        _crud_button("delete", "Remove", table="table-books", confirm=True),
    ]})
    page = app.page("Books")

    assert 'import { CrudButton } from "../components/runtime/CrudButton";' in page
    create = jsx(page, "CrudButton", 'action="create"')
    assert 'tableId="table-books"' in create and 'label="New book"' in create
    assert "targetPath" not in create
    assert 'tableId="table-books"' in jsx(page, "CrudButton", 'action="update"')
    delete = jsx(page, "CrudButton", 'action="delete"')
    assert 'tableId="table-books"' in delete and 'confirmMessage="Delete this book?"' in delete
    assert "<button" not in page  # no inert button left

    # The table the buttons name posts/puts/deletes on the Book endpoint.
    table = jsx(page, "TableBlock")
    assert 'id="table-books"' in table and '"endpoint": "/book/"' in table


def test_the_runtime_wires_the_button_to_the_table_dialog_and_row(build_app):
    app = build_app(CLASSES, {"Books": [_table(), _crud_button("delete", "Remove", table="table-books")]})

    context = app.file("contexts", "TableContext.tsx")
    assert "runTableAction" in context and "registerTableActions" in context
    assert "const row = selectedRows[tableId];" in context

    table = app.file("components", "table", "TableComponent.tsx")
    assert "useEffect(() => registerTableActions(id, {" in table
    assert "remove: deleteRow," in table
    assert "await axios.delete(fullUrl);" in table

    button = app.file("components", "runtime", "CrudButton.tsx")
    assert "runTableAction(tableId, action, false, confirmed)" in button
    assert "crudQuestion(confirmMessage, record, removeQuestion)" in button


def _clicks(app, run_ts, ts_function, confirm_message, calls):
    """What happens at each of ``calls`` (table id, selected row, answer to the question) for a Delete button
    of the generated app: the real ``runTableAction`` and click handler, with a table that logs."""
    run_action = ts_function(app.file("contexts", "TableContext.tsx"), "  const runTableAction = (")
    handle_click = ts_function(app.file("components", "runtime", "CrudButton.tsx"), "  const handleClick = () => {")
    question = app.file("components", "runtime", "crudQuestion.ts").replace("export function", "function")
    return run_ts(
        "type TableActionName = string;\n"
        "const log: string[] = [];\n"
        "let selectedRows: Record<string, any> = {};\n"
        "const tableActions = { current: { books: { create: () => log.push('create'),"
        " edit: () => log.push('edit'), remove: () => log.push('remove'),"
        " describe: (row: any) => `book \"${row.title}\"`,"
        " removeQuestion: (row: any) => `Delete book \"${row.title}\"? This cannot be undone.` } }"
        " as Record<string, any> };\n"
        "const pendingActions = { current: {} as Record<string, any> };\n"
        + question + run_action
        + "\nlet answer = true;\n"
        "const window = { confirm: (message: string) => { log.push(message); return answer; } };\n"
        "const navigate = (_path: string) => log.push('navigate');\n"
        "let message: string | null = null;\n"
        "const setMessage = (next: string | null) => { message = next; };\n"
        "function click(tableId: string, row: any, reply: boolean) {\n"
        f"  const action = 'delete', confirmMessage: string | undefined = {json.dumps(confirm_message)};\n"
        "  const targetPath: string | undefined = undefined, entity: string | undefined = undefined;\n"
        "  const onOpenRecord = false, deleteOpenRecord = () => {};\n"
        "  log.length = 0; message = null; answer = reply; selectedRows = row ? { [tableId]: row } : {};\n"
        + handle_click
        + "\n  handleClick();\n  return { log: [...log], message };\n}\n"
        f"console.log(JSON.stringify([{', '.join(calls)}]));\n")


def test_delete_asks_for_confirmation_only_once_a_row_is_selected(build_app, run_ts, ts_function):
    """The prompt came first, so a user confirmed a delete and only then read
    "Select a row in the table first"."""
    app = build_app(CLASSES, {"Books": [_table(), _crud_button("delete", "Remove", table="table-books", confirm=True)]})

    nothing_selected, declined, confirmed, other_page = _clicks(app, run_ts, ts_function, "Delete this book?", [
        "click('books', null, true)", "click('books', { title: 'Dune' }, false)",
        "click('books', { title: 'Dune' }, true)", "click('other', null, true)"])

    assert nothing_selected == {"log": [], "message": "Select a row in the table first."}
    question = 'Delete this book?\n\nBook "Dune"'  # the model's own question, about the selected record, asked once
    assert declined == {"log": [question], "message": None}
    assert confirmed == {"log": [question, "remove"], "message": None}
    assert other_page == {"log": [], "message": "The table for this action is not on this page."}


def test_a_delete_button_without_a_question_of_its_own_asks_what_the_bin_icon_asks(build_app, run_ts, ts_function, jsx):
    """The editor has no "ask first" setting for a Delete button, so the app deleted the selected record at
    the click, while the bin icon of the same row asked."""
    app = build_app(CLASSES, {"Books": [_table(), _crud_button("delete", "Remove", table="table-books")]})
    assert "confirmMessage" not in jsx(app.page("Books"), "CrudButton")

    nothing_selected, declined, confirmed = _clicks(app, run_ts, ts_function, None, [
        "click('books', null, true)", "click('books', { title: 'Dune' }, false)",
        "click('books', { title: 'Dune' }, true)"])

    question = 'Delete book "Dune"? This cannot be undone.'
    assert nothing_selected == {"log": [], "message": "Select a row in the table first."}
    assert declined == {"log": [question], "message": None}  # nothing removed
    assert confirmed == {"log": [question, "remove"], "message": None}

    # The table's one question, for its bin icon and for the button; a table of related records takes off its list
    table = app.file("components", "table", "TableComponent.tsx")
    assert "if (window.confirm(removeQuestion(row))) {" in table and "    removeQuestion,\n  }));" in table
    ask = ts_function(table, "  const removeQuestion = (row: any): string => {")
    asked = run_ts(
        "const entityLabel = 'Book'; const describeRow = (row: any) => `book \"${row.title}\"`;\n"
        "function ask(relation: any) {\n" + ask + "\n  return removeQuestion({ title: 'Dune' });\n}\n"
        "console.log(JSON.stringify([ask(undefined), ask({ removePath: '/author/1/books/' })]));\n", "ask.ts")
    assert asked == [question, "Take this book off the list? The book itself is kept."]


def test_a_create_button_without_a_table_on_its_page_opens_the_table_page(build_app, jsx):
    app = build_app(CLASSES, {
        "Home": [_crud_button("create", "Add a book")],
        "Books": [_table()],
    })

    create = jsx(app.page("Home"), "CrudButton")
    assert 'tableId="table-books"' in create
    assert 'targetPath="/books"' in create


def test_a_create_button_does_not_go_to_a_record_page(build_app, jsx):
    """The route of a record page needs a record: the button ended on the start page."""
    app = build_app(CLASSES, {
        "Home": [_crud_button("create", "Add a book")],
        "Book details": {"route_path": "/book", "record_class": "cls-Book", "components": [_table("table-related")]},
        "Books": [_table()],
    })

    create = jsx(app.page("Home"), "CrudButton")
    assert 'tableId="table-books"' in create
    assert 'targetPath="/books"' in create


def test_a_button_without_an_action_is_reported(build_app, caplog):
    """A button with no action, method or target page still renders, and says so."""
    dead = {"tagName": "button", "attributes": {"id": "refresh", "type": "button"},
            "components": [{"type": "textnode", "content": "Refresh"}]}
    go = {"type": "button", "attributes": {"id": "go", "data-action-type": "navigate",
                                           "data-target-screen": "page-other"},
          "components": [{"type": "textnode", "content": "Open"}]}
    with caplog.at_level("WARNING", logger="besser.generators.react.page_builder"):
        app = build_app(CLASSES, {"Home": [dead, go], "Other": []})

    assert '<button id="refresh"' in app.page("Home")
    messages = [record.getMessage() for record in caplog.records]
    assert [m for m in messages if "has no action" in m] == [
        "Button 'Refresh' (refresh) has no action, method or target page: it is generated as a "
        "button that does nothing."
    ]
