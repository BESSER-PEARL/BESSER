"""An empty table says which records to add first.

A new order needs a customer. With no customer yet, the list of orders said "No order records yet. Add the first
one.", and only the dialog showed that there was nothing to choose. The table now names the classes a new record
needs a record of and that have none, each as a link to the page that lists them.
"""
import json
import re

from besser.generators.react import ReactGenerator
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram, process_gui_diagram
from tests.generators.react.conftest import class_diagram, gui_json

CLASSES = {"Customer": [("name", "str")], "Order": [("number", "str")], "Coupon": [("code", "str")]}
ASSOCIATIONS = [
    ("placed_by", ("Order", "orders", "0..*"), ("Customer", "customer", "1")),
    ("redeems", ("Order", "orders", "0..*"), ("Coupon", "coupon", "0..1")),
]


def _table(class_name, **attributes):
    return {"type": "table", "attributes": {"id": f"t-{class_name.lower()}", "chart-title": "", "action-buttons": True,
                                            "data-source": f"cls-{class_name}", **attributes}}


def _form_columns(page, table_id):
    """The form columns of the table ``table_id`` in a page's source, by field."""
    start = page.index(f'id="{table_id}"')
    options = page[page.index("options={", start) + len("options={"):]
    depth, end = 0, 0
    for end, char in enumerate(options):
        depth += {"{": 1, "}": -1}.get(char, 0)
        if depth == 0:
            break
    return {column["field"]: column for column in json.loads(options[:end + 1])["formColumns"]}


def test_a_required_link_names_the_page_that_lists_its_class(build_app):
    app = build_app(CLASSES, {
        "Orders": [_table("Order")],
        "Customers": {"components": [_table("Customer")], "route_path": "/clients"},
        "Coupons": [_table("Coupon")],
    }, ASSOCIATIONS)

    columns = _form_columns(app.page("Orders"), "t-order")

    assert (columns["customer"]["listPath"], columns["customer"]["listEntity"]) == ("/clients", "Customer")
    # A link that may be missing is no reason to go anywhere first
    assert "listPath" not in columns["coupon"] and "listPath" not in columns["number"]


def test_a_page_of_one_record_is_not_the_list_of_its_class(build_app):
    app = build_app(CLASSES, {
        "Orders": [_table("Order")],
        "Coupon": {"components": [_table("Customer")], "record_class": "cls-Coupon"},
    }, ASSOCIATIONS)

    assert "listPath" not in _form_columns(app.page("Orders"), "t-order")["customer"]


def test_the_hint_leads_to_a_page_where_the_records_can_be_added(build_app):
    """With customers and orders on "Home", the hint of the orders linked to the page it was on; with a "Dashboard"
    before the customers, to a table without an Add button."""
    app = build_app(CLASSES, {
        "Dashboard": [_table("Customer", id="t-read", **{"action-buttons": False})],
        "Home": [_table("Customer"), _table("Order")],
    }, ASSOCIATIONS)

    assert "listPath" not in _form_columns(app.page("Home"), "t-order")["customer"]

    app = build_app(CLASSES, {
        "Dashboard": [_table("Customer", id="t-read", **{"action-buttons": False})],
        "Home": [_table("Customer", id="t-here"), _table("Order")],
        "Clients": [_table("Customer")],
    }, ASSOCIATIONS)

    customer = _form_columns(app.page("Home"), "t-order")["customer"]
    assert (customer["listPath"], customer["listEntity"]) == ("/clients", "Customer")


def test_a_class_without_a_list_of_its_own_names_the_list_of_a_subclass(tmp_path):
    """A badge needs a person. Person is abstract and has no page: the hint said "add: person", which names nothing
    the app has. An employee is a person, so the list of employees is where to go."""
    classes = class_diagram({"Person": [("name", "str")], "Employee": [("salary", "float")], "Badge": [("code", "str")]},
                            [("held_by", ("Badge", "badges", "0..*"), ("Person", "holder", "1"))])
    classes["nodes"][0]["data"]["stereotype"] = "Abstract"
    classes["edges"].append({"id": "is-a", "type": "ClassInheritance", "source": "cls-Employee", "target": "cls-Person",
                             "data": {"points": []}})
    pages = gui_json({"Badges": [_table("Badge")], "Employees": [_table("Employee")]})
    domain = process_class_diagram({"title": "Domain", "model": classes})
    ReactGenerator(model=domain, gui_model=process_gui_diagram(pages, classes, domain), output_dir=str(tmp_path)).generate()

    holder = _form_columns((tmp_path / "src" / "pages" / "Badges.tsx").read_text(encoding="utf-8"), "t-badge")["holder"]

    assert (holder["entity"], holder["listPath"], holder["listEntity"]) == ("Person", "/employees", "Employee")


def test_the_empty_table_asks_only_for_classes_without_records(build_app):
    table = build_app(CLASSES, {"Orders": [_table("Order")]}, ASSOCIATIONS).file("components", "table", "TableComponent.tsx")

    needed = table[table.index("const neededFirst = useMemo("):table.index("const [missingFirst")]
    # Not the record the page is open for, nor a link that can wait, nor a link that may be missing
    for condition in ("col.required", "!col.deferred", "col.path !== relation?.end"):
        assert condition in needed
    asked = table[table.index("const [missingFirst"):table.index("const hasUnsavedChanges")]
    assert "fetchLookupOptions(col.entity!).then((found) => found.length === 0, () => false)" in asked
    empty = table[table.index("resolvedOptions.emptyText ||"):table.index("<SideScroll")]
    assert re.search(r'missingFirst\.length === 0 \? " Add the first one\." : ""', empty)
    assert "Before the first one, add: " in empty and "navigate(col.listPath!)" in empty


def test_an_empty_table_of_related_records_is_called_by_its_title(build_app, tmp_path, run_ts):
    """On the page of a manager, "Led teams" said "No team records yet" while the app had teams."""
    table = build_app(CLASSES, {"Orders": [_table("Order")]}, ASSOCIATIONS).file("components", "table", "TableComponent.tsx")
    subject = table[table.index("  const emptySubject ="):table.index(".trim();", table.index("  const emptySubject =")) + len(".trim();")]

    said = run_ts(
        "function say(relation: any, title: string, entityLabel: string) {\n" + subject + "\n  return emptySubject;\n}\n"
        'console.log(JSON.stringify([say({}, "Led teams", "Team"), say({}, "HTTP logs", "HTTPLog"), '
        'say(undefined, "Led teams", "Team"), say({}, "", "Team")]));'
    )

    assert said == ["led teams", "HTTP logs", "team records", "team records"]
    assert "`No ${emptySubject} yet." in table
