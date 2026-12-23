"""A question or a refusal about a record names it as a reader would, not by its class and key."""
import json

CLASSES = {
    "Customer": [("name", "str"), ("email", "str")],
    "PurchaseOrder": [("placed_on", "date"), ("total", "float"), ("address", "str")],
}
ASSOCIATIONS = [("places", ("Customer", "customer", "1"), ("PurchaseOrder", "orders", "0..*"))]
PAGES = {"Orders": [
    {"type": "table", "attributes": {"id": "orders", "data-source": "cls-PurchaseOrder", "action-buttons": "true"}},
]}
MODULES = ("components/runtime/humanize.ts", "components/runtime/recordName.ts")


def test_a_record_is_called_by_its_first_text(build_app, run_ts, ts_modules):
    app = build_app(CLASSES, PAGES, ASSOCIATIONS)
    names = run_ts(ts_modules(app, *MODULES) + """
console.log(JSON.stringify([
  recordName([{ value: "2026-01-02", type: "date" }, { value: 12.5, type: "float" }, { value: "Mill Lane 1", type: "str" }]),
  recordName([{ value: null }, { value: "  " }, { value: 7, type: "int" }]),
  recordName([{ value: null }]),
  recordName([{ value: "x".repeat(80), type: "str" }]).length,
  recordDetails([{ value: "Ada" }, { value: null }, { value: true, type: "bool" }]),
]));
""")
    assert names == ["Mill Lane 1", "7", "", 60, "Ada, Yes"]


def test_a_refusal_shows_names_instead_of_keys(build_app, run_ts, ts_modules):
    app = build_app(CLASSES, PAGES, ASSOCIATIONS)
    names = {"Customer 1": 'customer "Ada"', "PurchaseOrder 1": 'purchase order "Mill Lane"'}
    shown = run_ts(ts_modules(app, *MODULES) + f"""
const names = {json.dumps(names)};
console.log(JSON.stringify([
  nameRecords("Cannot delete Customer 1: PurchaseOrder 1 requires at least 1 customer", names),
  nameRecords("Cannot delete Customer 12: Customer 1-2 needs it", names),
  nameRecords("Cannot delete Customer 1", {{}}),
]));
""")
    assert shown == [
        'Cannot delete customer "Ada": purchase order "Mill Lane" requires at least 1 customer',
        "Cannot delete Customer 12: Customer 1-2 needs it",  # other records
        "Cannot delete Customer 1",
    ]


def test_the_delete_question_names_the_record(build_app, run_ts, ts_modules, ts_function):
    app = build_app(CLASSES, PAGES, ASSOCIATIONS)
    table = app.file("components", "table", "TableComponent.tsx")
    assert "window.confirm(`Delete ${describeRow(row)}? This cannot be undone.`)" in table
    assert "describe: describeRow," in table  # for a delete button elsewhere on the page

    questions = run_ts(ts_modules(app, *MODULES) + """
const entityLabel = humanize("PurchaseOrder");
const shownValues = (row: any) => [{ value: row.address, type: "str" }, { value: row.total, type: "float" }];
const normalizedRows: any[] = [{ address: "Mill Lane", total: 1 }, { address: "Mill Lane", total: 2 }, { address: "Quay 4" }, {}];
""" + ts_function(table, "  const describeRow = (") + "\nconsole.log(JSON.stringify(normalizedRows.map(describeRow)));\n")
    assert questions == [
        'purchase order "Mill Lane" (Mill Lane, 1)',  # two rows share the name: say which
        'purchase order "Mill Lane" (Mill Lane, 2)',
        'purchase order "Quay 4"',
        "this purchase order",
    ]


def test_a_refused_delete_goes_through_the_names(build_app):
    table = build_app(CLASSES, PAGES, ASSOCIATIONS).file("components", "table", "TableComponent.tsx")

    assert "nameRecords(detail, recordNames(row))" in table
