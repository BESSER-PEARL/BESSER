"""A Delete button on the page of one record deletes that record.

The button acted through a table only. On a record page without a table of its class it was generated as a
plain button: a click sent nothing and said nothing, while a method button on the same page ran on the open
record.
"""
import json

CLASSES = {"Book": [("title", "str")], "Author": [("name", "str")]}


def _button(action, cls="Book", **flags):
    return {"type": "action-button", "tagName": "button", "components": [{"type": "textnode", "content": action}],
            "attributes": {"id": f"btn-{action}", "button-label": action.title(), "data-action-type": action,
                           "data-entity-class": f"cls-{cls}"}, **flags}


def _record_page(*components):
    return {"Book": {"route_path": "/book", "record_class": "cls-Book", "components": list(components)}}


def test_a_delete_button_on_a_record_page_works_on_the_open_record(build_app, jsx):
    page = build_app(CLASSES, _record_page(_button("delete"))).page("Book")

    delete = jsx(page, "CrudButton")
    assert 'action="delete"' in delete and "onOpenRecord={true}" in delete and 'entity="Book"' in delete
    assert "tableId" not in delete and "<button" not in page


def test_a_table_of_the_class_on_the_page_goes_first(build_app, jsx):
    table = {"type": "table", "attributes": {"id": "editions", "data-source": "cls-Book"}}
    page = build_app(CLASSES, _record_page(table, _button("delete"))).page("Book")

    delete = jsx(page, "CrudButton")
    assert 'tableId="editions"' in delete and "onOpenRecord" not in delete


def test_only_a_delete_of_the_class_of_the_page(build_app, caplog):
    """An edit dialog belongs to a table, and the page shows no author to delete."""
    with caplog.at_level("WARNING"):
        page = build_app(CLASSES, _record_page(_button("update"), _button("delete", "Author"))).page("Book")

    assert "CrudButton" not in page and page.count("<button") == 2
    assert caplog.text.count("does nothing") == 2


def test_the_open_record_is_deleted_after_a_question_and_the_page_is_left(build_app, run_ts, ts_function):
    app = build_app(CLASSES, _record_page(_button("delete")))
    delete = ts_function(app.file("components", "runtime", "CrudButton.tsx"), "  const deleteOpenRecord = () => {")
    question = app.file("components", "runtime", "crudQuestion.ts").replace("export function", "function")

    def click(record, answer=True, refusal=None, confirm_message=None, key="k3x9", list_page=None):
        return run_ts(
            question + "const log: string[] = [];\n"
            f"const open: any = {{ cls: 'Book', id: '7', query: '', record: {json.dumps(record)} }};\n"
            f"const entity = 'Book'; const confirmMessage: string | undefined = {json.dumps(confirm_message)};\n"
            f"const window = {{ confirm: (text: string) => {{ log.push(text); return {json.dumps(answer)}; }} }};\n"
            "const humanize = (text: string) => text; const errorText = (err: any) => String(err);\n"
            f"const key = {json.dumps(key)}; const targetPath: string | undefined = {json.dumps(list_page)} ?? undefined;\n"
            "const navigate = (to: number | string, how?: any) => log.push(`navigate ${to}${how?.replace ? ' instead' : ''}`);\n"
            "const notifyDataChanged = () => log.push('reload');\n"
            "const setMessage = (text: string | null) => log.push(`says: ${text}`);\n"
            "const apiRequest = (method: string, path: string) => { log.push(`${method} ${path}`);\n"
            f"  return {json.dumps(refusal)} ? Promise.reject({json.dumps(refusal)}) : Promise.resolve(null); }};\n"
            + delete + "\ndeleteOpenRecord();\nsetTimeout(() => console.log(JSON.stringify(log)), 0);\n")

    ask = "Delete this book? This cannot be undone."
    assert click({"id": 7}) == [ask, "DELETE /book/7/", "navigate -1", "reload"]
    assert click({"id": 7}, answer=False) == [ask]  # nothing sent
    assert click({"id": 7}, confirm_message="Really?") == ["Really?", "DELETE /book/7/", "navigate -1", "reload"]
    assert click({"id": 7}, refusal="An order needs this book") == [ask, "DELETE /book/7/", "says: An order needs this book"]
    assert click(None) == ["says: There is no book to delete here."]
    # Opened by its address, in a new tab: going back left the app, or stayed on the page of the deleted record
    assert click({"id": 7}, key="default", list_page="/books") == [ask, "DELETE /book/7/", "navigate /books instead", "reload"]
    assert click({"id": 7}, key="default") == [ask, "DELETE /book/7/", "navigate / instead", "reload"]


def test_the_button_knows_the_page_that_lists_the_class(build_app, jsx):
    table = {"type": "table", "attributes": {"id": "books", "data-source": "cls-Book"}}
    record = _record_page(_button("delete"))

    listed = build_app(CLASSES, {**record, "Shelf": [table]}).page("Book")
    assert 'targetPath="/shelf"' in jsx(listed, "CrudButton")
    # The table of a record page opens for one record only
    nested = {"Author": {"route_path": "/author", "record_class": "cls-Author", "components": [table]}}
    assert "targetPath" not in jsx(build_app(CLASSES, {**record, **nested}).page("Book"), "CrudButton")
