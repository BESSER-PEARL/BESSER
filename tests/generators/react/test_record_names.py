"""A question or a refusal about a record names it as a reader would, not by its class and key."""
import json
import re

import pytest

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


def test_a_record_is_not_called_by_its_status(build_app, run_ts, ts_modules):
    names = run_ts(ts_modules(build_app(CLASSES, PAGES, ASSOCIATIONS), *MODULES) + """
const status = { value: "OPEN", type: "enum" };
console.log(JSON.stringify([
  recordName([status, { value: "PT2H", type: "timedelta" }, { value: "Mill Lane 1", type: "str" }]),
  recordName([status, { value: 12.5, type: "float" }]),
  recordName([status]),
]));
""")
    assert names == ["Mill Lane 1", "12.5", ""]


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


@pytest.fixture
def ask(build_app, run_ts, ts_modules, ts_function):
    """What the table of a PurchaseOrder calls each of its rows in the delete question."""
    app = build_app(CLASSES, PAGES, ASSOCIATIONS)
    table = app.file("components", "table", "TableComponent.tsx")
    assert "window.confirm(`Delete ${describeRow(row)}? This cannot be undone.`)" in table
    assert "describe: describeRow," in table  # for a delete button elsewhere on the page
    begin = table.index("  const namingColumns = ")
    shown_values = table[begin:table.index("}));\n", begin) + 5]
    code = (ts_modules(app, *MODULES, "components/runtime/bindingData.ts", "components/table/tableData.ts")
            + 'const entityLabel = humanize("PurchaseOrder");\n')
    return lambda columns_and_rows: run_ts(
        code + columns_and_rows + shown_values + ts_function(table, "  const describeRow = (")
        + "\nconsole.log(JSON.stringify(normalizedRows.map(describeRow)));\n")


def test_the_delete_question_names_the_record(ask):
    questions = ask("""
const columns: any[] = [
  { field: "customer", label: "Customer", columnType: "lookup", lookupField: "name", type: "str" },
  { field: "address", label: "Address", type: "str" }, { field: "total", label: "Total", type: "float" }];
const resolvedOptions = { columns }, formColumns: any[] = [];
const customer = { name: "Ada Lovelace" };
const normalizedRows: any[] = [
  { customer, address: "Mill Lane", total: 1 }, { customer, address: "Mill Lane", total: 2 }, { customer, address: "Quay 4" },
  { customer, address: null, total: 12.5 }, { customer }];
""")
    assert questions == [
        'purchase order "Mill Lane" (Total: 1)',  # two rows share the name: say which
        'purchase order "Mill Lane" (Total: 2)',
        'purchase order "Quay 4"',
        'purchase order "12.5"',  # not "Ada Lovelace", its customer
        "this purchase order",
    ]


# A table without saved columns shows the API's fields, each typed "string"; its form knows what they are.
BARE_TABLE = """
const resolvedOptions = { columns: [] }, columns = ["status", "customer_id", "placed_on", "id", "address"].map(
  (field) => ({ field, label: humanize(field), type: "string" }));
const formColumns: any[] = [
  { field: "placed_on", label: "Placed on", type: "date" }, { field: "address", label: "Address", type: "str" },
  { field: "status", label: "Status", type: "enum" },
  { field: "customer", label: "Customer", columnType: "lookup", lookupField: "email", type: "str" }];
const order = (id: number, status: string, placed_on: string | null, address: string | null, email: string) =>
  ({ status, customer_id: id, placed_on, id, address, customer: { email } });
"""


def test_the_delete_question_names_the_record_of_a_table_without_saved_columns(ask):
    """It asked for "OPEN" (Customer id: 1): the status came first, and every field passed for a text."""
    questions = ask(BARE_TABLE + """
const normalizedRows: any[] = [
  order(1, "OPEN", "2026-11-01", "Mill Lane", "ada@x.example"), order(2, "OPEN", "2026-11-01", "Quay 4", "ada@x.example"),
  order(3, "PAID", "2026-11-01", "Quay 4", "bo@x.example"), order(4, "OPEN", "2026-11-04", null, "ada@x.example")];
""")
    assert questions == ['purchase order "Mill Lane"', 'purchase order "Quay 4" (Status: OPEN)',
                         'purchase order "Quay 4" (Status: PAID)', 'purchase order "Nov 4, 2026"']


def test_the_delete_question_tells_records_without_a_name_apart(ask):
    questions = ask(BARE_TABLE + """
const normalizedRows: any[] = [
  order(1, "OPEN", null, null, "ada@x.example"), order(2, "OPEN", null, null, "bo@x.example")];
""")
    assert questions == ["this purchase order (Customer: ada@x.example)", "this purchase order (Customer: bo@x.example)"]


def test_the_form_of_a_table_without_saved_columns_knows_the_types(build_app):
    page = build_app(CLASSES, PAGES, ASSOCIATIONS).page("Orders")

    assert '"columns":' not in page  # none are saved
    form = page[page.index('"formColumns":'):]
    assert re.search(r'"field": "placed_on",\s*"label": "placed_on",\s*"type": "date"', form)
    assert re.search(r'"column_type": "lookup",\s*"path": "customer"', form)


def test_a_refused_delete_goes_through_the_names(build_app):
    table = build_app(CLASSES, PAGES, ASSOCIATIONS).file("components", "table", "TableComponent.tsx")

    assert "nameRecords(detail, recordNames(row))" in table
