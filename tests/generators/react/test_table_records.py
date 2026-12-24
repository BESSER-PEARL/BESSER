"""What a table does with its records: formulas, formats, search, start order, row click, related records."""
import json
import os
import re

import pytest

from besser.generators.react import ReactGenerator
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram, process_gui_diagram
from tests.generators.react.conftest import class_diagram, gui_json

CLASSES = {
    "Shop": [("name", "str"), ("city", "str")],
    "Product": [("name", "str"), ("price", "float"), ("stock", "int")],
    "Tag": [("label", "str")],
}
ASSOCIATIONS = [
    ("sells", ("Shop", "shop", "1"), ("Product", "products", "0..*")),
    ("marks", ("Product", "items", "0..*"), ("Tag", "tags", "0..*")),
]
LOOKUP = {"columnType": "lookup", "field": "shop"}
COLUMNS = [
    {"columnType": "field", "field": "name", "label": "Name"},
    {"columnType": "field", "field": "price", "label": "Price", "format": "currency"},
    {**LOOKUP, "lookupField": "name", "label": "Shop"},
    {**LOOKUP, "lookupField": "city", "label": "City"},
    {"columnType": "expression", "label": "Total", "expression": "price * stock"},
]


def _table(component_id="products", **attributes):
    return {"type": "table", "attributes": {
        "id": component_id, "data-source": "cls-Product", "columns": COLUMNS,
        **{key.replace("_", "-"): value for key, value in attributes.items()}}}


def _function(source, start):
    """A top-level arrow function, up to the empty line after it."""
    begin = source.index(start)
    return source[begin:source.index("\n\n", begin) + 1]


@pytest.fixture
def values(build_app, run_ts, ts_modules):
    """Run a script against the modules that read, format, sort and search a table's values."""
    app = build_app(CLASSES, {"Products": [_table()]}, ASSOCIATIONS)
    source = ts_modules(app, "components/runtime/humanize.ts", "components/runtime/bindingData.ts",
                        "components/runtime/formula.ts", "components/table/tableData.ts")
    # formatField is in a .tsx file, which Node does not run
    field_value = app.file("components", "runtime", "FieldValue.tsx")
    formats = field_value[field_value.index("const NUMBER_FORMATS"):field_value.index("const BADGE_COLORS")]
    formats = formats.replace("export ", "")

    def run(expression):
        return run_ts('const API_BASE_URL = ""; const apiUrl = (path: string) => path; const APP_CURRENCY = "EUR";\n'
                      "type FieldFormat = string;\n" + source + "\n" + formats
                      + f"\nconsole.log(JSON.stringify({expression}));")

    return run


def test_a_formula_column_shows_the_result(values):
    """Its cells were empty: the app looked for an attribute called like the column."""
    formulas = {
        "price * stock": 41, "price*(stock+1)-0.5": 61, "-price / 4": -5.125, "0.1 + 0.2": 0.3, "2 - 3 - 4": -5,
        "12 / 2 / 3": 2, "größe + 1": 8, "missing * 2": None, "text + 1": None, "price /": None, "price; alert(1)": None,
        "constructor": None, "price / 0": None, "": None, "(price": None, "price stock": None, "quoted * 2": 6,
    }
    row = {"price": 20.5, "stock": 2, "größe": 7, "text": "a", "quoted": "3"}
    results = values(f"{json.dumps(list(formulas))}.map((formula: string) => evaluateFormula(formula, {json.dumps(row)}))")

    assert dict(zip(formulas, results)) == formulas


def test_the_app_calculates_the_formulas_the_editor_accepts(values):
    """The editor took "+price * 2", and the column was empty in the app. Its tests have a copy of the cases
    (packages/webapp/.../gui/__tests__/formula_cases.json)."""
    with open(os.path.join(os.path.dirname(__file__), "formula_cases.json"), encoding="utf-8") as handle:
        cases = json.load(handle)
    row = json.dumps({"cost": 12.5, "minutes": 30, "note": "a"})
    results = values(f"{json.dumps(cases)}.map((item: any) => evaluateFormula(item.formula, {row}) !== null)")

    assert {case["formula"]: result for case, result in zip(cases, results)} == {
        case["formula"]: case["ok"] for case in cases}


def test_a_formula_column_sorts_filters_and_exports(values):
    column = {"field": "Total", "label": "Total", "columnType": "expression", "expression": "price * stock", "type": "float"}
    rows = [{"id": 1, "price": 3, "stock": 3}, {"id": 2, "price": 10, "stock": 1}, {"id": 3, "price": None, "stock": 1}]
    script = (f"(() => {{ const rows = {json.dumps(rows)}; const column = {json.dumps(column)};"
              " return [sortRows(rows, column, 'desc').map((row) => row.id),"
              " rows.filter((row) => matchesFilter(getCellValue(row, column), 'gt:9', 'float')).map((row) => row.id),"
              " toCsv(rows, [column])]; })()")

    assert values(script) == [[2, 1, 3], [2], "\ufeffTotal\r\n9\r\n10\r\n\r\n"]


def test_two_columns_of_one_relation_are_told_apart(values):
    """Sorting or filtering "City" also marked "Shop": both had the relation as their key."""
    shop = {"field": "shop", "columnType": "lookup", "lookupField": "name"}
    city = {**shop, "lookupField": "city"}
    columns = json.dumps([{"field": "name"}, shop, city])

    assert values(f"[findColumn({columns}, columnKey({json.dumps(city)}))?.lookupField,"
                  # A filter preset by the name of the relation alone still finds a column
                  f" findColumn({columns}, 'shop')?.lookupField, findColumn({columns}, 'nothing') ?? null]"
                  ) == ["city", "name", None]


def test_the_search_reads_what_the_cells_show(values):
    rows = [{"id": 1, "price": 1234.5, "due": "2026-03-10", "shop": {"name": "North"}},
            {"id": 2, "price": 7, "due": None, "shop": None}]
    columns = [{"field": "price", "type": "float", "format": "currency"}, {"field": "due", "type": "date"},
               {"field": "shop", "columnType": "lookup", "lookupField": "name"}]
    # An amount is found as it is shown and as it is typed
    found = values(f"['1,234.50', '1234.5', ' NORTH ', 'Mar', '7', 'west', ''].map((text) => "
                   f"searchRows({json.dumps(rows)}, {json.dumps(columns)}, text).map((row) => row.id))")

    assert found == [[1], [1], [1], [1], [2], [], [1, 2]]


def test_the_values_of_several_related_records_are_formatted_one_by_one(values):
    """A column of the orders of a product read "2026-01-02T10:30:00, 2026-01-03T10:30:00"."""
    column = json.dumps({"field": "orders", "columnType": "lookup", "lookupField": "due", "type": "list", "itemType": "date"})
    row = json.dumps({"id": 1, "orders": [{"due": "2026-03-10"}, {"due": None}, {"due": "2026-04-01"}]})

    assert values(f"[getCellText({row}, {column}), searchRows([{row}], [{column}], 'apr').length,"
                  f" getCellText({{ id: 2 }}, {column})]") == ["Mar 10, 2026, Apr 1, 2026", 1, ""]


def test_a_relation_column_carries_the_type_of_its_attribute(build_app):
    columns = [{"columnType": "lookup", "field": "tags", "lookupField": "label", "label": "Tags"}, COLUMNS[2]]
    page = build_app(CLASSES, {"Products": [_table(columns=columns)]}, ASSOCIATIONS).page("Products")

    options = json.loads(re.search(r"options=\{(\{.*?\})\}", page, re.DOTALL).group(1))
    tags, shop = options["columns"]
    assert (tags["type"], tags["itemType"], shop["type"]) == ("list", "str", "str")
    assert "itemType" not in shop


def test_a_column_format_changes_what_is_shown(values):
    shown = values("[formatField(1234.5, 'float', 'currency'), formatField(1234.567, 'float', 'number'),"
                   " formatField(25, 'int', 'percent'), formatField(null, 'float', 'currency'),"
                   " formatField('n/a', 'str', 'number'), formatField(1234.5, 'float')]")

    assert shown == ["€1,234.50", "1,234.57", "25%", "", "n/a", "1234.5"]


def test_only_web_and_mail_addresses_become_links_and_pictures(values):
    texts = ["https://example.com/a", "mailto:ana@example.com", "ana@example.com", "javascript:alert(1)",
             "data:text/html,x", "example.com", " HTTP://X.LU ", "", None, 5]
    links, images = values(f"[linkTarget, imageSource].map((read) => {json.dumps(texts)}.map((text) => read(text) ?? null))")

    assert links == ["https://example.com/a", "mailto:ana@example.com", "mailto:ana@example.com", None, None, None,
                     "HTTP://X.LU", None, None, None]
    assert images == ["https://example.com/a", None, None, None, None, None, "HTTP://X.LU", None, None, None]


def test_the_currency_of_the_app_reaches_the_formats(build_app):
    app = build_app(CLASSES, {"Products": [_table()]}, ASSOCIATIONS)
    assert 'export const APP_CURRENCY = "USD";' in app.file("components", "runtime", "currency.ts")


def test_a_header_colour_the_user_chose_is_passed_on(build_app):
    """The app ignored it. #2c3e50 is no choice: the editor stored it on every table."""
    page = build_app(CLASSES, {"Products": [_table("a", chart_color="#fde68a"), _table("b", chart_color="#2c3e50"),
                                            _table("c")]}, ASSOCIATIONS).page("Products")
    assert page.count('"headerColor"') == 1 and '"headerColor": "#fde68a"' in page


def test_text_on_a_header_can_be_read(values):
    """The colour picker of the editor stores a half-transparent cream as rgba(), which got white text."""
    dark, light = "#0f172a", "#ffffff"
    expected = {"#fde68a": dark, "#ffffff": dark, "#1e293b": light, "#2563eb": light, "teal": light,
                "rgba(246,243,229,0.5)": dark, "rgba(0, 0, 0, 0.1)": dark, "rgba(30,41,59,0.9)": light}
    assert dict(zip(expected, values(f"{json.dumps(list(expected))}.map(textColorOn)"))) == expected


def test_a_row_opens_its_record_page(build_app, run_ts, ts_function):
    app = build_app(CLASSES, {
        "Products": [_table(row_screen="page:page-product")],
        "Product": {"record_class": "cls-Product", "components": []},
    }, ASSOCIATIONS)
    assert '"rowScreenPath": "/product"' in app.page("Products")
    table = app.file("components", "table", "TableComponent.tsx")
    paths = run_ts("\n".join([
        app.file("components", "runtime", "recordPath.ts"),
        "const resolveRowLink = (template: string, row: any) => template + row.id;",
        "const target = (resolvedOptions: any, rowKeyFields: string[], row: any, rowTypeField?: string) => {",
        ts_function(table, "  const rowTarget = "), "return rowTarget(row) ?? null; };",
        'console.log(JSON.stringify([target({ rowScreenPath: "/product" }, ["id"], { id: 7 }),'
        ' target({ rowScreenPath: "/product/" }, ["sku"], { sku: "A#1" }), target({}, ["id"], { id: 7 }),'
        ' target({ rowScreenPath: "/product", rowLink: "/own/" }, ["id"], { id: 7 }),'
        ' target({ rowScreenPath: "/person" }, ["id"], { id: 1, type: "Staff" }, "type")]));',
    ]), name="snippet.mts")
    assert paths == ["/product/7", "/product/A%231", None, "/own/7", "/person/1?type=Staff"]


def test_a_row_that_opens_a_page_can_still_be_selected_for_a_button(tmp_path):
    """A click on a row left the page, so a button that runs on the selected row could not be used."""
    classes = class_diagram(CLASSES, ASSOCIATIONS)
    classes["nodes"][1]["data"]["methods"] = [
        {"id": method, "name": method, "visibility": "public", "attributeType": "any", "implementationType": "code",
         "code": f"def {method}({parameter}):\n    return 1\n", "parameters": []}
        for method, parameter in (("ship", "self"), ("ship_all", "session"))]
    domain = process_class_diagram({"title": "Domain", "model": classes})

    def selects(button, **attributes):
        """Whether the table has a column to select a row in."""
        gui = gui_json({
            "Products": [_table(**attributes), {"type": "action-button", "attributes": {
                "id": "b", "data-instance-source": "products", **button}}],
            "Product": {"record_class": "cls-Product", "components": []},
        })
        ReactGenerator(model=domain, gui_model=process_gui_diagram(gui, classes, domain), output_dir=str(tmp_path)).generate()
        return '"selectRows": true' in (tmp_path / "src" / "pages" / "Products.tsx").read_text(encoding="utf-8")

    ship, ship_all = ({"data-action-type": "run-method", "data-method-class": "cls-Product", "data-method": method}
                      for method in ("ship", "ship_all"))
    delete, create = ({"data-action-type": action, "data-entity-class": "cls-Product"} for action in ("delete", "create"))
    opens = {"row_screen": "page:page-product"}
    assert selects(ship, **opens) and selects(delete, **opens)
    # A click selects the row, or no button needs one
    assert not selects(ship)
    assert not selects(ship_all, **opens) and not selects(create, **opens)


def _context(app, page_name):
    page = app.page(page_name)
    binding = page[page.index("dataBinding={") + len("dataBinding={"):]
    return json.JSONDecoder().raw_decode(binding)[0].get("context")


def _record_page(build_app, record_class, bound_class, end, associations=None):
    return _context(build_app(CLASSES, {"One": {"record_class": f"cls-{record_class}", "components": [
        {"type": "table", "attributes": {"id": "t", "data-source": f"cls-{bound_class}", "context-end": end}}]},
    }, associations or ASSOCIATIONS), "One")


def test_a_record_page_knows_how_to_find_the_related_records(build_app):
    assert _record_page(build_app, "Shop", "Product", "products") == {
        "list": "/shop/{shop_id}/products/", "end": "shop", "key": "id"}
    # Taking a tag off a product removes the link, not the tag
    assert _record_page(build_app, "Product", "Tag", "tags") == {
        "list": "/product/{product_id}/tags/", "remove": "/product/{product_id}/tags/", "end": "items", "key": "id"}
    # The one shop of a product: the backend has no list route for it
    context = _record_page(build_app, "Product", "Shop", "shop")
    assert {key: context.get(key) for key in ("list", "end", "single", "key")} == {
        "list": None, "end": "products", "single": True, "key": "id"}


def test_a_record_page_shows_the_links_of_an_association_class(build_app, caplog):
    """The courses of a student were listed without the grade: only the enrollment has it."""
    classes = {"Student": [("name", "str")], "Course": [("title", "str")], "Enrollment": [("grade", "float")]}
    page = {"record_class": "cls-Student", "components": [{"type": "table", "attributes": {
        "id": "t", "data-source": "cls-Enrollment", "context-end": "courses", "columns": [
            {"columnType": "lookup", "field": "courses", "lookupField": "title", "label": "Course"},
            {"columnType": "field", "field": "grade", "label": "Grade"}]}}]}
    app = build_app(classes, {"One": page}, [("takes", ("Student", "students", "0..*"), ("Course", "courses", "0..*"))],
                    link_classes={"takes": "Enrollment"})

    # Of all enrollments those whose student is the open one; none can be taken off without being deleted
    assert _context(app, "One") == {"end": "students", "key": "id"}
    assert '"label": "Course"' in app.page("One") and not caplog.records


def test_only_the_records_related_to_the_open_one_are_kept(build_app, run_ts):
    source = build_app(CLASSES, {"Products": [_table()]}, ASSOCIATIONS).file("components", "runtime", "useRecords.ts")
    functions = "\n".join(_function(source, f"export const {name} = ") for name in ("contextPath", "isRelatedTo"))
    kept, path = run_ts(
        "type RecordContext = any;\n" + functions + """
const rows = [{ id: 1, shop_id: 7 }, { id: 2, shop_id: 70 }, { id: 3, shop: { id: 7 } }, { id: 4, shop: [{ id: 1 }, { id: 7 }] },
              { id: 5, shop: null, shop_id: null }, { id: 6 }];
console.log(JSON.stringify([rows.filter((row) => isRelatedTo(row, { end: "shop", key: "id" }, "7")).map((row) => row.id),
                            contextPath("/shop/{shop_id}/products/", "A$&/1")]));""")
    assert kept == [1, 3, 4]
    assert path == "/shop/A%24%26%2F1/products/"


def test_a_column_that_is_left_out_is_reported(build_app, caplog):
    columns = [*COLUMNS, {"columnType": "field", "label": "Gone", "field": "weight"},
               {"columnType": "lookup", "label": "Owner", "field": "owner", "lookupField": "name"},
               {"columnType": "expression", "label": "Nothing", "expression": ""},
               {"columnType": "expression", "label": "Typo", "expression": "prise * stock"}]
    with caplog.at_level("WARNING"):
        page = build_app(CLASSES, {"Products": [_table(columns=columns)]}, ASSOCIATIONS).page("Products")
    messages = "\n".join(record.getMessage() for record in caplog.records)

    for text in ("'Gone' of table 'products' is left out: no attribute 'weight' (class Product)",
                 "'Owner' of table 'products' is left out: no association to 'owner' (class Product)",
                 "'Nothing' of table 'products' is left out: it has no formula (class Product)",
                 "formula of the column 'Typo' uses 'prise'"):
        assert messages.count(text) == 1
    assert '"label": "Typo"' in page and '"label": "Gone"' not in page and "'Total'" not in messages


def test_a_relation_column_added_by_hand_is_kept(build_app):
    """The editor stored only the class of the relation, not its end: the column was missing in the app."""
    column = {"columnType": "lookup", "label": "Shop", "field": "", "lookupEntity": "cls-Shop", "lookupField": ""}
    page = build_app(CLASSES, {"Products": [_table(columns=[column])]}, ASSOCIATIONS).page("Products")
    assert '"path": "shop"' in page


def test_a_failed_load_offers_to_try_again_and_keeps_the_title(build_app):
    app = build_app(CLASSES, {"Products": [_table()]}, ASSOCIATIONS)
    block = app.file("components", "runtime", "TableBlock.tsx")
    failed = block[block.index("if (failed || !rows) {"):]
    assert failed.index("{title && <h3") < failed.index("onRetry={failed ? retry : undefined}")
    # While the rows are loaded again the table stays: its page, search and open dialog are not lost
    assert "liveData" in block
    assert "if (!liveData) {" in app.file("components", "table", "TableComponent.tsx")


ENROLLED = {"Student": [("name", "str")], "Course": [("title", "str")], "Enrollment": [("grade", "int")],
            "Certificate": [("label", "str")]}
CERTIFIES = [("takes", ("Student", "students", "0..*"), ("Course", "courses", "0..*")),
             ("certifies", ("Enrollment", "enrollment", "1"), ("Certificate", "certificates", "0..*"))]


def test_the_page_of_a_link_lists_the_records_related_to_it(build_app, run_ts):
    """Its address has the keys of both records it joins; the routes and foreign keys use the id of the link itself."""
    app = build_app(ENROLLED, {
        "Home": [],
        "Enr": {"record_class": "cls-Enrollment", "components": [{"type": "table", "attributes": {
            "id": "t", "data-source": "cls-Certificate", "context-end": "certificates"}}]},
        "Cert": {"record_class": "cls-Certificate", "components": [{"type": "record-details", "attributes": {
            "id": "d", "data-source": "cls-Certificate"}}]},
    }, CERTIFIES, link_classes={"takes": "Enrollment"})
    context = _context(app, "Enr")
    assert context == {"list": "/enrollment/{enrollment_id}/certificates/", "end": "enrollment", "key": "id"}
    # The page of a certificate opens the page of its enrollment by both keys
    assert re.search(r'"key_fields": \[\s*"courses_id",\s*"students_id"\s*\]', app.page("Cert"))

    with app.backend() as client:
        student = client.post("/student/", json={"name": "Ada"}).json()
        course = client.post("/course/", json={"title": "Logic"}).json()
        client.post("/enrollment/", json={"grade": 1, "students": _id(student), "courses": _id(course)})
        (link,) = client.get("/enrollment/?detailed=true").json()
        assert client.post("/certificate/", json={"label": "A", "enrollment": link["id"]}).status_code == 200
        rows = client.get("/certificate/?detailed=true").json()

        # The runtime asks with the id of the loaded link, and compares the rows with it
        source = app.file("components", "runtime", "useRecords.ts")
        functions = "\n".join(_function(source, start) for start in (
            "const useOpenRecordKey = ", "export const contextPath = ", "export const isRelatedTo = "))
        path, related, key, unknown, plain = run_ts(f"""
type RecordContext = any;
let record: any = {json.dumps(link)}, address: any = {{ id: "1", id1: "1" }};
const useParams = () => address, useRecord = () => ({{ record }});
{functions}
const context = {json.dumps(context)}, key = useOpenRecordKey(context.key)!;
const found: any[] = [contextPath(context.list, key),
                      {json.dumps(rows)}.filter((row) => isRelatedTo(row, context, key)).length, key];
record = null;
found.push(useOpenRecordKey(context.key) ?? null);
address = {{ id: "A 1" }};
found.push(useOpenRecordKey("isbn"));
console.log(JSON.stringify(found));""")
        assert (related, key, unknown, plain) == (1, str(link["id"]), None, "A 1")
        assert client.get(path).json()["certificates_count"] == 1


def _id(answer):
    """The id of the record in the answer to a POST, which some classes wrap."""
    return answer["id"] if "id" in answer else next(value for value in answer.values() if isinstance(value, dict))["id"]


LIBRARY = {"Library": [("name", "str"), ("code", "str")], "Book": [("title", "str")],
           "Tag": [("word", "str", {"isId": True})], "City": [("name", "str")], "Store": [("room", "str")], "Loan": [("days", "int")]}
OWNS = [("owns", ("Library", "library", "0..1"), ("Book", "books", "0..*")),
        ("uses", ("Library", "libraries", "0..*"), ("Tag", "tags", "0..*")),
        ("stands", ("Library", "branches", "0..*"), ("City", "city", "0..1")),
        ("stores", ("Library", "library", "0..1"), ("Store", "store", "0..1"))]


@pytest.fixture
def library_page(build_app):
    def build(cls, end, **options):
        table = {"type": "table", "attributes": {"id": "t", "data-source": f"cls-{cls}", "context-end": end,
                                                 "action-buttons": True}}
        return build_app(LIBRARY, {"Home": [], "Lib": {"record_class": "cls-Library", "components": [table]}}, OWNS,
                         **options)
    return build


@pytest.mark.parametrize("cls, end, record", [
    ("Book", "books", {"title": "Dune"}), ("Tag", "tags", {"word": "C#"}), ("Store", "store", {"room": "A"})])
def test_a_record_added_on_a_record_page_is_linked_when_it_cannot_name_the_open_one(library_page, run_ts, cls, end, record):
    """A book has no field for its library when only the library knows its books: "Add" on the page of a library
    saved books of no library, which never came up in the list."""
    app = library_page(cls, end, one_way=("owns", "uses"))
    context = _context(app, "Lib")
    assert '"canCreate": false' not in app.page("Lib")

    block = app.file("components", "runtime", "TableBlock.tsx")
    assert "linkAdded: (answer: any) => linkAdded(savedRecord(answer, entity), context, recordKey, open)," in block
    script = _library_script(app, context, cls)
    with app.backend() as client:
        library = _id(client.post("/library/", json={"name": "Main", "code": "M"}).json())
        for value in ("1", "2"):  # The second one must not take the place of the first
            added = client.post(f"/{cls.lower()}/", json={key: text + value for key, text in record.items()}).json()
            (open_record,) = client.get("/library/?detailed=true").json()
            listed = client.get(f"/library/{library}/{end}/").json() if "list" in context else []
            for method, path, body in run_ts(script.replace("ADDED", json.dumps(added)).replace(
                    "OPEN", json.dumps(open_record)).replace("LISTED", json.dumps(listed))):
                assert client.request(method, path, json=body).status_code == 200, (method, path, body)
        (open_record,) = client.get("/library/?detailed=true").json()
    assert (open_record["name"], open_record["code"]) == ("Main", "M")
    related = open_record[end]
    assert len(related) == 2 if isinstance(related, list) else related["room"] == "A2"


def _library_script(app, context, cls):
    """Prints the writes the app sends after ADDED was saved on the page of OPEN, whose list route answers LISTED."""
    records = app.file("components", "runtime", "useRecords.ts")
    functions = "\n".join([
        _function(app.file("components", "runtime", "recordPath.ts"), "export const savedRecord = "),
        *(_function(records, f"export const {name} = ") for name in ("contextPath", "linkAdded")),
        re.sub(r"^export ", "", app.file("components", "runtime", "formData.ts"), flags=re.M),
        re.sub(r"^(import|export) .*from.*$|^export ", "", app.file("components", "runtime", "bindingData.ts"), flags=re.M)])
    return f"""type RecordContext = any; type OpenRecord = any;
const sent: any[] = [];
const apiRequest = async <T,>(method: string, path: string, options: any = {{}}): Promise<any> => {{
  if (method === "GET") return LISTED;
  sent.push([method, path, options.body]);
}};
{functions}
const record: any = OPEN;
await linkAdded(savedRecord(ADDED, "{cls}"), {json.dumps(context)}, String(record.id), {{ id: String(record.id), query: "", record }});
console.log(JSON.stringify(sent));"""


def test_a_table_adds_nothing_when_a_new_record_cannot_be_linked(library_page, caplog):
    """The dialog of a tag does not ask for the days of the loan that joins it to the library."""
    page = library_page("Tag", "tags", one_way=("uses",), link_classes={"uses": "Loan"}).page("Lib")

    assert '"canCreate": false' in page
    assert "adds no records of Tag: a new one could not be linked to the open Library" in caplog.text
    # A one-way relation to a single record has no list the table could show the new one in
    assert '"canCreate": false' in library_page("City", "city", one_way=("stands",)).page("Lib")
