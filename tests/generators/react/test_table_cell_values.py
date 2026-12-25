"""A table shows a record's values the way a person reads them.

Its cells printed the API's raw values: a datetime as ISO text with microseconds
(``2026-12-07T12:33:28.649151``), a boolean as ``true``, an enumeration literal
as its identifier (``inProgress``), and the create/edit dialog and the column
filter listed the literals as identifiers too. The value kept for sorting,
filtering and sending to the API stays the raw one.
"""
import json
import re

from besser.BUML.metamodel.gui import DataBinding, GUIModel, Module, Screen
from besser.BUML.metamodel.gui.dashboard import FieldColumn, Table
from besser.BUML.metamodel.structural import (
    BooleanType, Class, DateTimeType, DateType, DomainModel, Enumeration, EnumerationLiteral, Property,
    StringType, TimeType,
)
from besser.generators.react import ReactGenerator


def _generate(tmp_path):
    status = Enumeration(name="OrderStatus", literals={
        EnumerationLiteral(name=name) for name in ("inProgress", "VIPHold", "shipped")})
    attributes = [
        Property(name="reference", type=StringType),
        Property(name="status", type=status),
        Property(name="placedAt", type=DateTimeType),
        Property(name="dueOn", type=DateType),
        Property(name="pickupTime", type=TimeType),
        Property(name="paid", type=BooleanType),
    ]
    order = Class(name="Order", attributes=set(attributes))
    table = Table(name="OrderTable", title="Orders",
                  columns=[FieldColumn(label=attr.name, field=attr) for attr in attributes],
                  data_binding=DataBinding(name="order_binding", domain_concept=order))
    screen = Screen(name="Orders", description="Orders", view_elements={table}, is_main_page=True)
    gui_model = GUIModel(name="OrdersApp", package="", versionCode="1", versionName="1.0",
                         modules={Module(name="M", screens={screen})}, description="Orders")
    generator = ReactGenerator(model=DomainModel(name="Orders", types={order, status}), gui_model=gui_model,
                               output_dir=str(tmp_path / "app"))
    generator.generate()
    return generator, tmp_path / "app" / "src" / "components"


def test_each_column_carries_the_type_of_its_attribute(tmp_path):
    generator, _ = _generate(tmp_path)
    payload = json.loads(generator._build_generation_context()["components_json"])
    table = next(node for page in payload["pages"] for node in page["components"] if node.get("chart"))

    types = {column["field"]: column["type"] for column in table["chart"]["columns"]}
    assert types == {"reference": "str", "status": "enum", "placedAt": "datetime", "dueOn": "date",
                     "pickupTime": "time", "paid": "bool"}


def test_enumeration_literals_read_as_words(tmp_path, run_ts):
    _, components = _generate(tmp_path)
    humanize = (components / "runtime" / "humanize.ts").read_text(encoding="utf-8")

    names = ["inProgress", "PCMember", "metaReviewer", "VIPHold", "on_hold", "OPEN", "customerID"]
    labels = run_ts(humanize + f"\nconsole.log(JSON.stringify({names!r}.map(humanize)));\n")
    # Camel, Pascal and snake case split into words; an all-capitals run stays one word.
    assert labels == ["In progress", "PC member", "Meta reviewer", "VIP hold", "On hold", "OPEN", "Customer ID"]


def test_a_value_is_formatted_by_the_type_of_its_attribute(tmp_path, run_ts, monkeypatch):
    # West of UTC, a date read as UTC midnight would show the day before.
    monkeypatch.setenv("TZ", "America/New_York")
    _, components = _generate(tmp_path)
    humanize = (components / "runtime" / "humanize.ts").read_text(encoding="utf-8")

    shown = run_ts(humanize + """
const fmt = (date: Date, options: Intl.DateTimeFormatOptions) => new Intl.DateTimeFormat(undefined, options).format(date);
console.log(JSON.stringify({
  datetime: formatValue("2026-12-07T12:33:28.649151", "datetime"),
  expectedDatetime: fmt(new Date(2026, 11, 7, 12, 33, 28), { dateStyle: "medium", timeStyle: "short" }),
  date: formatValue("2026-12-07", "date"),
  expectedDate: fmt(new Date(2026, 11, 7), { dateStyle: "medium" }),
  time: formatValue("12:33:28", "time"),
  expectedTime: fmt(new Date(1970, 0, 1, 12, 33, 28), { timeStyle: "short" }),
  yes: formatValue(true, "bool"),
  no: formatValue(false, "bool"),
  unset: formatValue(null, "bool"),
  literal: formatValue("inProgress", "enum"),
  text: formatValue("inProgress", "str"),
  notADate: formatValue("soon", "date"),
  number: formatValue(3, "int"),
}));
""")
    assert shown["datetime"] == shown["expectedDatetime"]
    assert "T12" not in shown["datetime"] and "649" not in shown["datetime"]
    assert shown["date"] == shown["expectedDate"]
    assert shown["time"] == shown["expectedTime"]
    # A boolean reads as yes or no, and one that is not set stays empty.
    assert (shown["yes"], shown["no"], shown["unset"]) == ("Yes", "No", "")
    assert shown["literal"] == "In progress"
    # Only an enumeration's value is a literal; text and unreadable values are shown as they are.
    assert (shown["text"], shown["notADate"], shown["number"]) == ("inProgress", "soon", "3")


def test_the_table_shows_formatted_values_and_keeps_the_raw_ones(tmp_path):
    _, components = _generate(tmp_path)
    table = (components / "table" / "TableComponent.tsx").read_text(encoding="utf-8")
    flat = re.sub(r"\s+", " ", table)

    assert "formatCellValue" not in table
    cell = flat[flat.index("const values = getCellValues(row, column).map("):]
    cell = cell[:cell.index("</td>")]
    assert "<FieldValue value={value} type={column.itemType ?? column.type} format={column.format} options={column.options} />" in cell
    # Column filters and sorting still compare the API's values.
    table_data = (components / "table" / "tableData.ts").read_text(encoding="utf-8")
    assert "format" not in table_data[table_data.index("const compareValues = "):table_data.index("export const searchRows")]

    # The dialog's enumeration selects send the literal and show its label.
    option = "<option key={option} value={option}> {humanize(option)} </option>"
    assert flat.count(option) == 2
    assert "<option key={option} value={option}> {option} </option>" not in flat


def test_the_column_filter_reads_like_the_cells(tmp_path):
    _, components = _generate(tmp_path)
    column_filter = (components / "table" / "ColumnFilter.tsx").read_text(encoding="utf-8")
    flat = re.sub(r"\s+", " ", column_filter)

    assert 'import { humanize } from "../runtime/humanize";' in column_filter
    assert "<option key={option} value={option}> {humanize(option)} </option>" in flat
    assert '<option value="true">Yes</option> <option value="false">No</option>' in flat


def test_a_relation_is_no_column_of_a_table_without_saved_columns(tmp_path, run_ts):
    """One project without an office was enough for a column with ``{"office_id":1,"title":"BESSER","id":1}``."""
    _, components = _generate(tmp_path)
    table = (components / "table" / "TableComponent.tsx").read_text(encoding="utf-8")
    begin = table.index("    const isRelated = (value: any)")
    end = table.index("  }, [normalizedRows, resolvedOptions.columns]);", begin)

    fields = run_ts(f"""
const humanize = (field: string) => field;
const columnsOf = (normalizedRows: any[]) => {{
{table[begin:end]}
}};
const office = {{ id: 1, title: "BESSER" }};
console.log(JSON.stringify([
  [{{ id: 1, name: "A", office_id: 1, office, tasks: [office], tags: [], people_links: [] }},
   {{ id: 2, name: null, office_id: null, office: null, tasks: [], tags: ["new"], people_links: [office] }}],
  [{{ id: 2, office: null }}, {{ id: 1, office }}],
].map((rows) => columnsOf(rows).map((column) => column.field))));
""")

    assert fields == [["id", "name", "office_id", "tags"], ["id"]]
