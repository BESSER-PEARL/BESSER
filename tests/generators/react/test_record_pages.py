"""A record page opens at the address of one record, and what is on it works on that record."""
import os
import re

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
