"""A record page opens at the address of one record, and what is on it works on that record."""
import json
import os
import re

import pytest

from besser.BUML.metamodel.gui import DataBinding, Form, GUIModel, InputField, InputFieldType, Module, Screen
from besser.BUML.metamodel.structural import Class, DomainModel, Generalization, IntegerType, Property, StringType
from besser.generators.react import ReactGenerator
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram, process_gui_diagram
from tests.generators.react.conftest import GeneratedApp, class_diagram, gui_json, jsx_tag

CLASSES = {"Order": [("number", "str"), ("placed", "date")], "Customer": [("name", "str")],
           "Tag": [("label", "str")], "Tagging": [("since", "date")]}
ASSOCIATIONS = [("places", ("Customer", "customer", "1"), ("Order", "orders", "0..*")),
                ("tagging", ("Order", "tagged", "0..*"), ("Tag", "tags", "0..*"))]


def _component(component_type, component_id, class_name, **attributes):
    return {"type": component_type, "attributes": {"id": component_id, "data-source": f"cls-{class_name}", **attributes}}


def _app(build_app, **pages):
    return build_app(CLASSES, {
        # First in the list, as an editor user can order them
        "Order details": {"route_path": "/order", "record_class": "cls-Order", "components": [
            _component("record-details", "details", "Order", fields=["number", "placed", "customer"])]},
        "Customer details": {"route_path": "/customer", "record_class": "cls-Customer", "components": [
            _component("record-details", "all", "Customer")]},
        "Plain order": {"route_path": "/plain-order", "record_class": "cls-Order", "components": [
            _component("record-details", "plain", "Order")]},
        "Tagging details": {"route_path": "/tagging", "record_class": "cls-Tagging", "components": [
            _component("record-details", "link", "Tagging")]},
        "Orders": {"route_path": "/orders", "components": [_component("table", "orders", "Order")]},
        **pages,
    }, ASSOCIATIONS, link_classes={"tagging": "Tagging"})


def test_the_address_of_a_record_page_carries_the_key_of_the_record(build_app):
    routes = _app(build_app).file("App.tsx")

    assert ('<Route path="/order/:id" element={<RecordProvider cls="Order" keyFields={["id"]}>'
            '<OrderDetails /></RecordProvider>} />') in routes
    # Both keys of a link
    assert 'path="/tagging/:id/:id1"' in routes and 'keyFields={["tagged_id", "tags_id"]}' in routes
    assert '<Route path="/orders" element={<Orders />} />' in routes
    # It cannot open without a record, so it is never where the app starts
    assert set(re.findall(r'Navigate to="([^"]*)"', routes)) == {"/orders"}


def test_the_page_of_a_class_with_an_accent_loads_its_record(build_app):
    """JSX attributes know no ``\\u`` escapes: the page asked the server for a class that does not exist."""
    app = build_app({"Café": [("name", "str")]}, {"Place": {"record_class": "cls-Café", "components": []}})

    assert '<RecordProvider cls="Café"' in app.file("App.tsx")


def test_the_details_name_the_record_and_lead_to_related_ones(build_app):
    app = _app(build_app)
    page = app.page("OrderDetails")
    assert '<RecordDetails id="details" entity="Order" titleField="number"' in page
    # The customer of an order has a page of its own
    assert '"screen_path": "/customer"' in page and '"lookup_field": "name"' in page
    assert 'titleField="name"' in app.page("CustomerDetails")
    # Without a choice of fields: all but the heading, and the records it belongs to
    names = {component: re.findall(r'"field": "(\w+)"', jsx_tag(app.page(page), "RecordDetails", component))
             for page, component in (("OrderDetails", "details"), ("PlainOrder", "plain"), ("TaggingDetails", "link"))}
    assert names["details"] == ["number", "placed", "customer"]
    assert names["plain"] == ["placed", "customer"]
    # A link is headed by its class: "since" is one of its fields
    assert sorted(names["link"]) == ["since", "tagged", "tags"]
    assert "useRecord" in app.file("components", "runtime", "RecordDetails.tsx")


def test_a_method_button_runs_on_the_open_record(tmp_path):
    """On a page of one order, a button for a method of Order needs no table to say which order."""
    classes = class_diagram({"Order": [("number", "str")], "Item": [("name", "str")]})
    for node in classes["nodes"]:
        node["data"]["methods"] = [
            {"id": f"ship-{node['id']}", "name": "ship", "visibility": "public", "code": "def ship(self):\n    return 1\n"}]

    def button(class_id, **attributes):
        return {"type": "action-button", "tagName": "button", "button-label": class_id, "action-type": "run-method",
                "method-class": class_id, "method": f"ship-{class_id}", "attributes": {"id": f"b-{class_id}"}, **attributes}

    table = {"type": "table", "attributes": {"id": "orders", "data-source": "cls-Order"}}
    gui = gui_json({"Record": {"record_class": "cls-Order", "components": [button("cls-Order"), button("cls-Item")]},
                    "Orders": [table, button("cls-Order", **{"instance-source": "orders"})]})
    domain = process_class_diagram({"title": "Domain", "model": classes})
    ReactGenerator(model=domain, gui_model=process_gui_diagram(gui, classes, domain), output_dir=str(tmp_path)).generate()
    app = GeneratedApp(None, str(tmp_path / "src"))

    own, other = (jsx_tag(app.page("Record"), "MethodButton", class_id) for class_id in ("cls-Order", "cls-Item"))
    assert "onOpenRecord={true}" in own and "isInstanceMethod={true}" in own
    assert "onOpenRecord" not in other
    # The table a button names is kept
    assert "onOpenRecord" not in jsx_tag(app.page("Orders"), "MethodButton")


def test_pages_without_a_record_need_no_record(build_app):
    app = build_app({"Order": [("number", "str")]}, {"Orders": [_component("table", "orders", "Order")]})
    assert "RecordProvider" not in app.file("App.tsx")
    assert not os.path.exists(os.path.join(app.src, "components", "runtime", "RecordDetails.tsx"))


BOOKS = {"Book": [("isbn", "str", {"isId": True}), ("title", "str")], "Library": [("name", "str")]}


def _text(tag, text, **attributes):
    return {"tagName": tag, "type": "link" if tag == "a" else tag, "attributes": attributes,
            "components": [{"type": "textnode", "content": text}]}


def _book_form(**attributes):
    return {"type": "gui-form", "tagName": "form", "attributes": {
        "id": "form", "data-gui-type": "Form", "data-source": "cls-Book", **attributes}, "components": [
        {"type": "gui-input-text", "tagName": "div", "components": [], "attributes": {
            "id": f"w-{name}", "data-gui-type": "Text", "data-field-name": name}} for name in ("isbn", "title")]}


def _books_app(build_app, *components, on="Start"):
    pages = {"Start": {"components": []}, "Book": {"record_class": "cls-Book", "components": []},
             "Edit": {"record_class": "cls-Book", "components": []},
             "Library": {"record_class": "cls-Library", "components": []}}
    pages[on]["components"] = list(components)
    return build_app(BOOKS, pages)


def _go(target, label="Go"):
    """A button, a link and an entry of a menu to one page."""
    return (_text("button", label, id="b", **{"data-action-type": "navigate", "target-screen": f"page:{target}"}),
            _text("a", label, id="a", href="#", **{"data-navigate-to": target}),
            {"tagName": "nav", "attributes": {"id": "n"}, "components": [
                {"tagName": "ul", "components": [{"tagName": "li", "components": [
                    _text("a", label, id="m", href=f"/{target.removeprefix('page-')}")]}]}]})


def test_what_leads_to_a_record_page_without_a_record_does_nothing_and_is_reported(build_app, caplog):
    """The app has no page at "/book": it went to the start page without a word."""
    page = _books_app(build_app, *_go("page-book")).page("Start")

    assert "/book" not in page and "navigate(" not in page
    assert caplog.text.count("'Go' leads to the page '/book', which shows one Book, but no Book is open") == 3
    assert "has no action" not in caplog.text


def test_the_pages_of_one_class_lead_to_each_other_with_the_open_record(build_app, caplog):
    page = _books_app(build_app, *_go("page-edit"), on="Book").page("Book")

    address = '"/edit/" + record.id + (record.query ?? "")'
    assert "const record = useRecord();" in page
    assert 'import { useRecord } from "../components/runtime/recordContext";' in page
    assert page.count(f"navigate({address})") == 3 and page.count(f"href={{{address}}}") == 2
    assert not caplog.records
    # A page of another record has none to open
    assert "navigate(" not in _books_app(build_app, *_go("page-library"), on="Book").page("Book")


@pytest.mark.parametrize("mode, on, target, record", [
    ("create", "Start", "book", "saved"), ("create", "Library", "library", "open"), ("edit", "Book", "edit", "open"),
    ("create", "Start", "library", None), ("create", "Library", "start", None)])
def test_a_form_opens_the_page_of_a_record_after_saving(build_app, caplog, mode, on, target, record):
    form = _book_form(**{"data-mode": mode, "data-success-screen": f"page:page-{target}"})
    block = jsx_tag(_books_app(build_app, form, on=on).page(on), "FormBlock")

    shown = target if record or target == "start" else None
    assert re.findall(r'successPath="/(\w+)"', block) == [name for name in (shown,) if name]
    assert re.findall(r'successRecord="(\w+)"', block) == [name for name in (record,) if name]
    assert ('keyFields={["isbn"]}' in re.sub(r"\s", "", block)) == (record == "saved")
    assert ("opens the page 'Library' after saving, which shows one Library" in caplog.text) == (shown is None)


def test_the_record_just_saved_is_found_in_the_answer(build_app, run_ts):
    app = _books_app(build_app)
    paths = app.file("components", "runtime", "recordPath.ts")
    with app.backend() as client:
        answer = client.post("/book/", json={"isbn": "A 1", "title": "Dune"}).json()
    # The answer names the record by its class when the class has to-many relations
    assert run_ts(f"""{paths}
const answer = {json.dumps(answer)};
console.log(JSON.stringify([answer, {{ book: answer, authors_ids: [] }}].map((one) =>
  recordPath(savedRecord(one, "Book"), ["isbn"]))));""") == ["A%201", "A%201"]

    form = app.file("components", "runtime", "FormBlock.tsx")
    assert "successRecord === \"saved\" ? `/${recordPath(saved, keyFields)}`" in form
    # The message comes first: the page to open can be the one that is open
    assert form.index("setStatus({ ok: true") < form.index("navigate(successPath + record)")


@pytest.mark.parametrize("is_abstract, own_key, query", [
    (False, False, None), (True, False, "?type=student"), (False, True, None), (True, True, "?type=student")])
def test_an_edit_form_of_a_parent_class_opens_and_saves_the_record_of_a_subclass(
        tmp_path, run_ts, is_abstract, own_key, query):
    """The form said "Open this page from a record to change it." on the page of the record."""
    name = Property("name", StringType)
    person = Class("Person", attributes={name}, is_abstract=is_abstract)
    student = Class("Student", attributes={
        Property("year", IntegerType), *([Property("matricule", StringType, is_id=True)] if own_key else [])})
    domain = DomainModel("School", types={person, student}, generalizations={Generalization(person, student)})
    form = Form(name="edit", description="", mode="edit", data_binding=DataBinding(domain_concept=person), inputFields={
        InputField(name="name", description="", field_type=InputFieldType.Text,
                   data_binding=DataBinding(domain_concept=person, data_field=name))})
    gui = GUIModel(name="G", package="", versionCode="1", versionName="1", description="", modules={Module("M", screens={
        Screen(name="Start", description="", view_elements=set(), is_main_page=True),
        Screen(name="Shown", description="", view_elements={form}, record_class=student)})})
    ReactGenerator(model=domain, gui_model=gui, output_dir=str(tmp_path)).generate()
    app = GeneratedApp(gui, str(tmp_path / "src"), domain=domain)

    open_as = re.search(r"openAs=\{(\{.*?\})\}", app.page("Shown"), re.S).group(1)
    block = app.file("components", "runtime", "FormBlock.tsx")
    chosen = block[block.index("  const open = "):block.index("  const [saving")]
    with app.backend() as client:
        saved = client.post("/student/", json={"name": "Ada", "year": 1, **({"matricule": "M 1"} if own_key else {})}).json()
        address = run_ts(f"""{app.file("components", "runtime", "recordPath.ts")}
const record = {json.dumps(saved)}, entity = "Person", openAs: any = {open_as};
const address = (cls: string) => {{
  const page: any = {{ cls, id: "of the student", query: "", record, status: "ready" }};
{chosen}  return [open.status, `/person/${{open.id}}/${{open.query}}`];
}};
console.log(JSON.stringify([address("Student"), address("Library")]));""")
        assert address[0] == ["ready", f"/person/{saved['id']}/{query or ''}"]
        # A page of another class still has no record for the form
        assert address[1][0] == "none"
        assert client.put(address[0][1], json={"name": "Grace"}).status_code == 200
        changed = client.get("/student/").json()[0]
        assert (changed["name"], changed["year"]) == ("Grace", 1)
