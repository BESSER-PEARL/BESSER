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
]));
""")
    assert names == ["Mill Lane 1", "7", "", 60]


def test_a_record_is_not_called_by_the_name_of_a_related_one(build_app, run_ts, ts_modules):
    """An order with only a date and a total was "Ada Lovelace", its customer: as if the customer were deleted."""
    names = run_ts(ts_modules(build_app(CLASSES, PAGES, ASSOCIATIONS), *MODULES) + """
const customer = { value: "Ada Lovelace", type: "str", related: true };
console.log(JSON.stringify([
  recordName([customer, { value: "2026-11-01", type: "date" }, { value: 12.5, type: "float" }]),
  recordName([customer, { value: true, type: "bool" }, { value: 12.5, type: "float" }]),
  recordName([customer, { value: true, type: "bool" }]),
]));
""")
    assert names == ["Nov 1, 2026", "12.5", ""]


def test_namesakes_are_told_apart_by_what_differs(build_app, run_ts, ts_modules):
    """The details repeated the name and listed every column."""
    details = run_ts(ts_modules(build_app(CLASSES, PAGES, ASSOCIATIONS), *MODULES) + """
const person = (name: string, email: string, vip: boolean, city: string) => [
  { value: name, label: "Name", type: "str" }, { value: vip, label: "Vip", type: "bool" },
  { value: city, label: "City", type: "str" }, { value: email, label: "Email", type: "str" }];
const ada = person("Ada", "ada@x.example", true, "Paris");
console.log(JSON.stringify([
  recordDetails(ada, [person("Ada", "ada2@x.example", true, "Paris")]),
  recordDetails(ada, [person("Ada", "ada@x.example", true, "Rome"), person("Ada", "ada@x.example", false, "Paris")]),
  recordDetails(ada, [ada]),
]));
""")
    assert details == ["Email: ada@x.example", "Vip: Yes, City: Paris", ""]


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
    begin = table.index("  const shownValues = (")
    shown_values = table[begin:table.index("}));\n", begin) + 5]

    questions = run_ts(ts_modules(app, *MODULES, "components/runtime/bindingData.ts", "components/table/tableData.ts") + """
const entityLabel = humanize("PurchaseOrder");
const columns: any[] = [
  { field: "customer", label: "Customer", columnType: "lookup", lookupField: "name", type: "str" },
  { field: "address", label: "Address", type: "str" }, { field: "total", label: "Total", type: "float" }];
const customer = { name: "Ada Lovelace" };
const normalizedRows: any[] = [
  { customer, address: "Mill Lane", total: 1 }, { customer, address: "Mill Lane", total: 2 }, { customer, address: "Quay 4" },
  { customer, address: null, total: 12.5 }, { customer }];
""" + shown_values + ts_function(table, "  const describeRow = (") + "\nconsole.log(JSON.stringify(normalizedRows.map(describeRow)));\n")
    assert questions == [
        'purchase order "Mill Lane" (Total: 1)',  # two rows share the name: say which
        'purchase order "Mill Lane" (Total: 2)',
        'purchase order "Quay 4"',
        'purchase order "12.5"',  # not "Ada Lovelace", its customer
        "this purchase order",
    ]


def test_a_refused_delete_goes_through_the_names(build_app):
    table = build_app(CLASSES, PAGES, ASSOCIATIONS).file("components", "table", "TableComponent.tsx")

    assert "nameRecords(detail, recordNames(row))" in table
