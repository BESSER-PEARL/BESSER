"""The URL a row's edit, delete and method buttons send names that row, whatever its key holds.

The key was put in the URL as it is, so the browser cut it at the first ``#``: Remove on the category
``F#`` sent ``DELETE /category/F`` and deleted another record.
"""

CLASSES = {"Category": [("name", "str", {"isId": True}), ("note", "str")]}
PAGES = {"Categories": [
    {"type": "table", "attributes": {"id": "categories", "data-source": "cls-Category", "action-buttons": "true"}},
]}


def _record_paths(app, run_ts, *calls):
    source = app.file("components", "runtime", "recordPath.ts")
    return run_ts(source + f"\nconsole.log(JSON.stringify([{', '.join(calls)}]));\n")


def test_a_key_is_encoded_in_the_url_of_its_row(build_app, run_ts, ts_function):
    app = build_app(CLASSES, PAGES)
    table = app.file("components", "table", "TableComponent.tsx")
    urls = run_ts("\n".join([
        app.file("components", "runtime", "recordPath.ts"),
        'const API_BASE_URL = "http://api"; const dataBinding: any = { row_key_fields: ["name"] };',
        'const rowKeyFields = ["name"]; const sent: string[] = [];',
        "const axios = { delete: async (url: string) => { sent.push(new URL(url).href); } };",
        "const setRowActionError = (_: string) => {}; const notifyDataChanged = () => {}, closeSaved = () => {};",
        'const getEndpoint = () => "/category/"; const relation: any = undefined; const rowTypeField = undefined;',
        ts_function(table, "  const getRowId = (row: any) => {"),
        ts_function(table, "  const deleteRow = async (row: any) => {"),
        'for (const name of ["F", "F#", "Q?x=1", "Zebra 1"]) await deleteRow({ name });',
        "console.log(JSON.stringify(sent));",
    ]), name="snippet.mts")

    assert urls == ["http://api/category/F/", "http://api/category/F%23/", "http://api/category/Q%3Fx%3D1/",
                    "http://api/category/Zebra%201/"]


def test_only_a_composite_key_has_several_segments(build_app, run_ts):
    paths = _record_paths(
        build_app(CLASSES, PAGES), run_ts,
        'recordPath({ room_id: "A#1", guest_id: 7 }, ["guest_id", "room_id"])',
        'recordPath({ name: "R/D" }, ["name"])', 'recordPath({ id: 0 })', 'recordPath({ id: 3 }, ["name"])',
        'recordPath({ note: "x", name: "" }, ["name"])',         'recordPath({ note: "x" }, ["name"]) ?? null', "recordPath(null) ?? null",
    )
    assert paths == ["7/A%231", "R%2FD", "0", "3", "", None, None]
