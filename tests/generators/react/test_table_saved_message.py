"""A table says that a record was saved and shows the record, and its form tells which links can wait.

A new record landed on another page of the table from the 6th record on, and the dialog closed without a word: it looked
as if nothing had been saved.
"""
import pytest

CLASSES = {"Customer": [("name", "str")], "PurchaseOrder": [("reference", "str")]}
PAGES = {"Customers": [
    {"type": "table", "attributes": {"id": "customers", "data-source": "cls-Customer", "action-buttons": "true"}},
]}
PLACES = [("places", ("Customer", "customer", "1"), ("PurchaseOrder", "orders", "1..*"))]


@pytest.fixture
def app(build_app):
    return build_app(CLASSES, PAGES, PLACES)


@pytest.fixture
def table(app):
    return app.file("components", "table", "TableComponent.tsx")


def _between(source, start, end):
    """The generated code from the line that begins with ``start`` to the end of ``end``."""
    begin = source.index(start)
    return source[begin:source.index(end, begin) + len(end)]


def test_a_save_names_the_record_and_what_is_still_to_add(app, table, run_ts, ts_function, ts_modules):
    helpers = ts_modules(app, "components/runtime/humanize.ts", "components/runtime/recordName.ts",
                         "components/runtime/recordPath.ts")
    messages = run_ts(f"""
{helpers}
{_between(table, "const getRowKey = ", chr(10) + "};" + chr(10))}
const dataBinding = {{ entity: "Customer" }}, entityLabel = "Customer", rowIdentity = ["id"];
let editRowData: any = null, resolvedOptions: any = {{ linksToAdd: [] }};
const formColumns: any[] = [{{ field: "name" }}, {{ field: "orders", entity: "PurchaseOrder", type: "list", deferred: true }}];
const shownValues = (row: any) => [{{ value: row.name, label: "Name", type: "str" }}];
let formValues: any, saved: any, unknownRelationshipFields: string[] = [];
const turnToRef: any = {{ current: undefined }};
const setRowActionError = () => {{}}, setSaved = (message: any) => {{ saved = message; }};
{ts_function(table, "  const linksLeft = (")}
{ts_function(table, "  const showSaved = (")}
const shown: any[] = [];
const save = (body: any, values: any) => {{
  formValues = values; showSaved(body, values); shown.push([saved.text, saved.rowKey ?? null, turnToRef.current ?? null]);
}};
save({{ customer: {{ id: 7, name: "Ada" }}, order_ids: [] }}, {{ name: "Ada", orders: [] }});
save({{ customer: {{ id: 7, name: "Ada" }}, order_ids: [3] }}, {{ name: "Ada", orders: ["3"] }});
save({{ id: 8, name: "Grace" }}, {{ name: "Grace", orders: ["4"] }});
save("", {{ name: "Joan", orders: ["4"] }});
save({{ id: 9, name: "" }}, {{ name: "", orders: ["4"] }});
unknownRelationshipFields = ["orders"]; save({{ id: 8, name: "Grace" }}, {{ name: "Grace", orders: [] }});
// Orders the form does not offer, as each belongs to a customer: a new one has none, a saved one what its row says
unknownRelationshipFields = []; formColumns.pop(); resolvedOptions = {{ linksToAdd: [{{ field: "orders", entity: "PurchaseOrder" }}] }};
save({{ customer: {{ id: 7, name: "Ada" }} }}, {{ name: "Ada" }});
for (const orders of [[], [{{ id: 3 }}], undefined]) {{
  editRowData = {{ id: 7, name: "Ada", orders }}; save({{ id: 7, name: "Ada L." }}, {{ name: "Ada L." }});
}}
editRowData = null; resolvedOptions = {{ linksToAdd: [{{ field: "referred_by", entity: "Customer" }}] }};
save({{ id: 7, name: "Ada" }}, {{ name: "Ada" }});
console.log(JSON.stringify(shown));
""")

    assert messages == [
        ['Customer "Ada" saved. Still to add: purchase order.', "[7]", "[7]"],
        ['Customer "Ada" saved.', "[7]", "[7]"],
        ['Customer "Grace" saved.', "[8]", "[8]"],  # an API that answers with the record alone
        ['Customer "Joan" saved.', None, None],  # an API that answers nothing: what was typed
        ["Customer saved.", "[9]", "[9]"],
        ['Customer "Grace" saved.', "[8]", "[8]"],  # its orders were not loaded: nothing is known to miss
        ['Customer "Ada" saved. Still to add: purchase order.', "[7]", "[7]"],
        ['Customer "Ada L." saved. Still to add: purchase order.', "[7]", "[7]"],
        ['Customer "Ada L." saved.', "[7]", "[7]"],
        ['Customer "Ada L." saved.', "[7]", "[7]"],
        ['Customer "Ada" saved. Still to add: referred by.', "[7]", "[7]"],  # not "customer"
    ]


def test_the_table_turns_to_the_page_of_the_saved_record(table, run_ts, ts_function):
    first_page = _between(table, "  useEffect(() => {\n    setCurrentPage(1);", "rowTotal]);\n")
    turn = _between(table, "  useEffect(() => {\n    if (turnToRef.current === undefined)", "[sortedAndFilteredRows]);\n")
    # Effects run in the order they are written: the one that goes back to the first page must not have the last word.
    assert table.index(first_page) < table.index(turn)
    pages = run_ts(f"""
{_between(table, "const getRowKey = ", chr(10) + "};" + chr(10))}
const rowIdentity = ["id"], pageSize = 5;
let effects: any[] = [], before: any[] = [], currentPage = 1;
const useEffect = (run: () => void, now: any[]) => effects.push([run, now]);
const setCurrentPage = (page: number) => {{ currentPage = page; }};
const turnToRef: any = {{ current: undefined }};
let filteredRows: any[] = [], sortedAndFilteredRows: any[] = [];
const show = (rows: any[]) => {{
  filteredRows = sortedAndFilteredRows = rows;
  effects = [];
  const rowTotal = filteredRows.length;
{first_page}
{turn}
  effects.forEach(([run, now], index) => {{
    if (!before[index] || now.some((value: any, at: number) => value !== before[index][at])) run();
  }});
  before = effects.map(([, now]) => now);
  return currentPage;
}};
const rows = (count: number) => Array.from({{ length: count }}, (_, index) => ({{ id: index + 1 }}));
const pages = [show(rows(6))];
turnToRef.current = "[7]"; pages.push(show(rows(7)));           // added: on the second page
currentPage = 1; pages.push(show(rows(7)));                     // turned back by hand: a later reload leaves it there
turnToRef.current = "[2]"; currentPage = 2; pages.push(show(rows(7)));  // edited, on the first page
turnToRef.current = "[12]"; pages.push(show(rows(3)));          // a filter hides it
pages.push(show(rows(12)));                                     // the filter is cleared
console.log(JSON.stringify(pages));
""")

    assert pages == [1, 2, 1, 1, 1, 3]


def test_the_message_says_why_the_record_is_not_among_the_rows(table, run_ts, ts_function):
    reasons = run_ts(f"""
{_between(table, "const getRowKey = ", chr(10) + "};" + chr(10))}
const rowIdentity = ["id"];
let saved: any, filteredRows: any[], normalizedRows: any[], searchText = "", part: any;
{ts_function(table, "  const savedIsHidden = (")}
const reason = (message: any, shown: any[], all: any[]) => {{
  saved = message; filteredRows = shown; normalizedRows = all; return savedIsHidden();
}};
const ada = {{ id: 7 }}, message = {{ text: "", rowKey: "[7]", loaded: true }};
console.log(JSON.stringify([
  reason(message, [ada], [ada]), reason(message, [], [ada]), reason(message, [], []),
  reason({{ ...message, loaded: false }}, [], []), reason({{ ...message, rowKey: undefined }}, [], []), reason(null, [], []),
  (searchText = "Bob", reason(message, [], [ada])),
  (part = {{ total: 900 }}, reason(message, [], [])),  // the first rows of a long list: the others are being loaded
]));
""")

    assert reasons == ["", "The filters hide it.", "This table does not show it.", "", "", "", "The search hides it.", ""]


def test_both_saves_say_so_in_colours_that_read(app, table, contrast):
    for request in ("const response = await axios.post(url, processedValues);",
                    "const response = await axios.put(fullUrl, processedValues);"):
        assert "showSaved(response.data, processedValues);" in _between(table, request, "} catch")
    message = _between(table, "ref={savedRef}", "</div>")
    assert 'role="status"' in message
    assert "var(--bsr-ok-surface, #dcfce7)" in message and "var(--bsr-ok, #166534)" in message
    assert contrast("#166534", "#dcfce7") >= 4.5
    # The row of the record is marked over the colours of the design, so its text and a phone's labels read on it.
    assert "data-saved={isSaved || undefined}" in table
    css = app.file("components", "table", "TableComponent.css")
    assert css.index('.table-row[aria-selected="true"]') < css.index(".table-row[data-saved]")
    assert "color-mix(in srgb, #22c55e 18%, var(--ds-surface, var(--bsr-surface, #ffffff)))" in css
    light, dark = "#d7f5e2", "#213f2c"  # that mix in a design without colours of its own
    for surface, colours in ((light, ("#1f2937", "#475569")), (dark, ("#ececec", "#b4b4b4"))):
        assert all(contrast(colour, surface) >= 4.5 for colour in colours)


def test_the_form_tells_a_link_that_can_wait_from_one_that_has_to_come_first(table, run_ts, ts_function):
    states = run_ts(f"""
const humanize = (name: string) => name === "PurchaseOrder" ? "Purchase order" : name;
let modalMode = "add", editRowData: any = null, lookupOptions: any = {{ purchaseorder: [], customer: [] }};
{ts_function(table, "  const isAsked = (")}
{_between(table, "  const canWait = (", ";" + chr(10))}
{ts_function(table, "  const noOptionsText = (")}
const orders: any = {{ field: "orders", path: "orders", relationshipKey: "orders", entity: "PurchaseOrder", type: "list", deferred: true }};
const customer: any = {{ field: "customer", path: "customer", entity: "Customer", type: "str", required: true }};
const waiting: any = {{ ...customer, required: false, deferred: true }}, optional: any = {{ ...customer, required: false }};
const state = (col: any) => [isAsked(col), canWait(col), noOptionsText(col)];
const states: any = {{ add: [orders, customer, optional].map(state) }};
modalMode = "edit";
states.unlinked = [[orders, {{ orders: [] }}], [waiting, {{ customer_id: null }}]].map(([col, row]) => {{ editRowData = row; return state(col); }});
states.linked = [[orders, {{ orders: [{{ id: 1 }}] }}], [waiting, {{ customer_id: 3 }}]].map(([col, row]) => {{ editRowData = row; return state(col); }});
states.options = [undefined, null, [{{ id: 1 }}]].map((loaded) => {{ lookupOptions = {{ customer: loaded }}; return noOptionsText(customer); }});
console.log(JSON.stringify(states));
""")

    assert states["add"] == [
        [False, True, "No purchase order yet."],
        [True, False, "No customer yet. Add one first."],
        [False, False, "No customer yet."],
    ]
    # A record that has the link keeps one, as the API demands: it can be changed, not removed.
    assert states["unlinked"] == [[False, True, "No purchase order yet."], [False, True, "No customer yet."]]
    assert [state[:2] for state in states["linked"]] == [[True, False], [True, False]]
    assert states["options"] == ["Loading...", "Could not load the choices for customer.", ""]
    assert "(can be added later)" in table and ", can be added later" in table
    assert "if (isAsked(col)) {" in table and "deferred: Boolean((col as any).deferred)," in table
