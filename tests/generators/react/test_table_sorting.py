"""A table sorts and filters by the value a cell shows.

Any text the browser could read as a date was compared as one: "Zebra 1" (January 2001) came before
"Apple 2" (February 2001). A relation column compared the related objects themselves, which are all
equal as text, so its sort arrow moved no row.
"""
import csv
import io
import json
import re

import pytest

CLASSES = {"Room": [("name", "str"), ("size", "float")], "Building": [("title", "str")]}
ASSOCIATIONS = [("houses", ("Building", "building", "0..1"), ("Room", "rooms", "0..*"))]
PAGES = {"Rooms": [{"type": "table", "attributes": {"id": "rooms", "data-source": "cls-Room"}}]}


@pytest.fixture
def table_data(build_app, run_ts, ts_modules):
    app = build_app(CLASSES, PAGES, ASSOCIATIONS)
    source = ts_modules(app, "components/runtime/humanize.ts", "components/runtime/bindingData.ts",
                        "components/table/tableData.ts")

    def run(script):
        return run_ts('const API_BASE_URL = ""; const apiUrl = (path: string) => path;\n' + source + "\n" + script)

    return run


def _sorted(table_data, values, column):
    """The values in ascending and in descending order."""
    rows = json.dumps([{"id": index, "v": value} for index, value in enumerate(values)])
    column = json.dumps({"field": "v", **column})
    return table_data(
        f"const rows = {rows}; const column = {column};\n"
        'console.log(JSON.stringify((["asc", "desc"] as const).map((direction) =>'
        " sortRows(rows, column, direction).map((row) => row.v ?? null))));")


@pytest.mark.parametrize("values, column, ascending", [
    (["Zebra 1", "Item 10", "apple 2", "Item 9", "R/D"], {"type": "str"},
     ["apple 2", "Item 9", "Item 10", "R/D", "Zebra 1"]),
    ([10, 9, -1.5, 0], {"type": "float"}, [-1.5, 0, 9, 10]),
    # Columns read from the rows carry the type "string" whatever they hold.
    ([10, 9, 100], {"type": "string"}, [9, 10, 100]),
    # Text that holds numbers was ordered 1.5 before 1.25 and -3 before -10.
    (["1.5", "1.25", "-3", None, "-10", "2"], {"type": "str"}, ["-10", "-3", "1.25", "1.5", "2", None]),
    (["900000000000000002", "900000000000000001"], {"type": "str"}, ["900000000000000001", "900000000000000002"]),
    (["10", "9a", "12b", "9"], {"type": "str"}, ["9", "9a", "10", "12b"]),
    (["2026-12-07", "2026-02-10", "1999-12-31"], {"type": "date"}, ["1999-12-31", "2026-02-10", "2026-12-07"]),
    (["2026-12-07T10:00:00+02:00", "2026-12-07T09:00:00+00:00"], {"type": "datetime"},
     ["2026-12-07T10:00:00+02:00", "2026-12-07T09:00:00+00:00"]),
    (["10:30:00", "09:15:00"], {"type": "time"}, ["09:15:00", "10:30:00"]),
    ([True, False], {"type": "bool"}, [False, True]),
])
def test_values_are_ordered_by_what_they_are(table_data, values, column, ascending):
    filled = [value for value in ascending if value is not None]
    empty = ascending[len(filled):]
    assert _sorted(table_data, values, column) == [filled + empty, filled[::-1] + empty]


def test_empty_values_come_last_in_both_directions(table_data):
    up, down = _sorted(table_data, ["", "b", None, "a"], {"type": "str"})

    assert (up[:2], down[:2]) == (["a", "b"], ["b", "a"])
    assert {*up[2:]} == {*down[2:]} == {"", None}


def test_a_relation_column_is_ordered_by_the_attribute_it_shows(table_data):
    rows = [
        {"id": 1, "building": {"title": "South"}, "tags": [{"t": "b"}, {"t": "a"}]},
        {"id": 2, "building": {"title": "North"}, "tags": []},
        {"id": 3, "building": None, "tags": [{"t": "a"}]},
    ]
    to_one = {"field": "building", "columnType": "lookup", "lookupField": "title", "type": "str"}
    to_many = {"field": "tags", "columnType": "lookup", "lookupField": "t", "type": "list"}
    ids = table_data(
        f"const rows = {json.dumps(rows)};\n"
        f"console.log(JSON.stringify([{json.dumps(to_one)}, {json.dumps(to_many)}].flatMap((column) =>"
        ' (["asc", "desc"] as const).map((direction) => sortRows(rows, column, direction).map((row) => row.id)))));')

    # A record without a related one is empty: last both ways.
    assert ids == [[2, 1, 3], [1, 2, 3], [3, 1, 2], [1, 3, 2]]


def test_a_column_filter_compares_values_not_guessed_dates(table_data):
    checks = {
        ("Zebra 1", "lt:Apple 2", "str"): False,
        ("Apple 1", "lt:Zebra 1", "str"): True,
        (10, "gt:9", "int"): True,
        (0, "eq:0", "int"): True,
        ("2026-12-07", "gte:2026-12-07", "date"): True,
        ("2026-12-07", "lt:2026-02-10", "date"): False,
        ("2026-12-07T12:33:28.649", "gt:2026-12-07T12:33", "datetime"): True,
        ("09:30:00", "eq:09:30", "time"): True,
        ("09:30:00", "gt:09:30", "time"): False,
        (True, "eq:true", "bool"): True,
        (False, "ne:true", "bool"): True,
        ("1.5", "gt:1.25", "str"): True,
        ("-3", "lt:-10", "str"): False,
        ("1.5", "eq:1.50", "str"): True,
        ("900000000000000002", "eq:900000000000000001", "str"): False,
        ("2026-12-07", "gt:2025", "date"): True,
        ("", "eq:0", "int"): False,
        (None, "ne:5", "int"): False,
        ("Research", "contains:sea", "str"): True,
        ("Research", "sea", "str"): True,
        ("OPEN", "equals:open", "enum"): True,
        ("a:b", "ends_with::b", "str"): True,
        ("", "empty", "str"): True,
        (0, "empty", "int"): False,
        (0, "not_empty", "int"): True,
    }
    results = table_data(f"console.log(JSON.stringify({json.dumps(list(checks))}"
                         ".map(([value, filter, type]: any) => matchesFilter(value, filter, type))));")

    assert dict(zip(checks, results)) == checks


def test_the_table_downloads_as_csv(table_data, build_app):
    """A generated app offered no way to take its records into a spreadsheet."""
    columns = [
        {"field": "name", "label": "Name", "type": "str"}, {"field": "price", "label": "Price", "type": "float"},
        {"field": "due", "label": "Due, on", "type": "datetime"}, {"field": "paid", "label": "Paid", "type": "bool"},
        {"field": "state", "label": "State", "type": "enum"},
        {"field": "building", "label": "Building", "type": "str", "columnType": "lookup", "lookupField": "title"},
    ]
    rows = [
        {"name": 'Zoé "Z", Lux\nCity', "price": -5.5, "due": "2026-12-07T12:33:28", "paid": True,
         "state": "inProgress", "building": {"title": "+South"}},
        {"name": "=1+2", "price": 0, "due": None, "paid": None, "state": None, "building": None},
        {"name": "-5", "price": None, "due": None, "paid": False, "state": "OPEN", "building": {"title": "@b"}},
    ]
    text = table_data(f"console.log(JSON.stringify(toCsv({json.dumps(rows)}, {json.dumps(columns)})));")

    assert text.startswith("\ufeff") and text.endswith("\r\n")
    assert list(csv.reader(io.StringIO(text[1:], newline=""))) == [
        ["Name", "Price", "Due, on", "Paid", "State", "Building"],
        ['Zoé "Z", Lux\nCity', "-5.5", "2026-12-07T12:33:28", "Yes", "In progress", "'+South"],
        ["'=1+2", "0", "", "", "", ""],
        ["-5", "", "", "No", "OPEN", "'@b"],
    ]
    # The file holds what the filters and the sort leave, on all pages.
    table = build_app(CLASSES, PAGES, ASSOCIATIONS).file("components", "table", "TableComponent.tsx")
    assert "new Blob([toCsv(sortedAndFilteredRows, columns)]" in table and "onClick={() => setCsvAsked(true)}" in table


def test_the_cells_the_filter_and_the_sort_read_one_value(build_app):
    app = build_app(CLASSES, PAGES, ASSOCIATIONS)
    table = re.sub(r"\s+", " ", app.file("components", "table", "TableComponent.tsx"))

    assert "const values = getCellValues(row, column).map((value, index) =>" in table
    assert "getCellText(row, column) : getCellValue(row, column), filterValue, column.type)" in table
    assert "sortRows(filteredRows, orderedBy, chosenOrder.direction)" in table
    assert "new Date(" not in table
