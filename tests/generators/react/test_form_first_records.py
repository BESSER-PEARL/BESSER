"""A form on a page lets the link that breaks a circle of required links wait, as the dialog of a table does.

A booking needs a guest to contact and a guest needs a booking to stay in: one of the two is saved first, without
the other (``structural_utils.get_deferred_ends``).
"""
import json

CLASSES = {"Booking": [("code", "str")], "Guest": [("name", "str")], "Customer": [("name", "str")],
           "PurchaseOrder": [("reference", "str")]}
ASSOCIATIONS = [
    ("contact", ("Booking", "bookings", "0..*"), ("Guest", "contact", "1")),
    ("stay", ("Guest", "guests", "0..*"), ("Booking", "stay", "1")),
    ("places", ("Customer", "customer", "1"), ("PurchaseOrder", "orders", "1..*")),
]


def _form(data_source, field):
    return {"tagName": "form", "attributes": {"id": "f", "data-source": data_source}, "components": [
        {"tagName": "input", "attributes": {"type": "text", "name": field}},
        {"tagName": "button", "attributes": {"type": "submit"}, "components": [{"type": "textnode", "content": "Add"}]},
    ]}


def _fields(page):
    return json.JSONDecoder().raw_decode(page[page.index("fields={") + len("fields={"):])[0]


def test_the_link_that_waits_is_offered_and_not_demanded(build_app, jsx):
    app = build_app(CLASSES, {"Guests": [_form("cls-Guest", "name")], "Bookings": [_form("cls-Booking", "code")]},
                    ASSOCIATIONS)

    guest = app.page("Guests")
    assert 'entity="Booking"' in jsx(guest, "LookupSelect") and "required" not in jsx(guest, "LookupSelect")
    assert '{"Stay"}<span' in guest and "(can be added later)</span>" in guest
    assert {"name": "stay", "field": "stay", "type": "int", "later": "booking"} in _fields(guest)
    # The other link of the circle is asked for as before
    booking = app.page("Bookings")
    assert "required={true}" in jsx(booking, "LookupSelect") and "can be added later" not in booking
    assert all("later" not in field for field in _fields(booking))


def test_a_form_takes_no_record_from_its_owner_either(build_app):
    """Every order has its customer: the form of another customer does not offer it (as test_table_writes.py)."""
    page = build_app(CLASSES, {"Customers": [_form("cls-Customer", "name")]}, ASSOCIATIONS).page("Customers")

    assert "Lookup" not in page and [field["field"] for field in _fields(page)] == ["name"]


def test_the_form_says_what_is_still_to_add(build_app, run_ts):
    block = build_app(CLASSES, {"Guests": [_form("cls-Guest", "name")]}, ASSOCIATIONS).file(
        "components", "runtime", "FormBlock.tsx")
    begin = block.index("const stillToAdd = (")
    said = run_ts(f"""
{block[begin:block.index(chr(10) + "};" + chr(10), begin) + 4]}
const fields: any[] = [{{ name: "name", field: "name" }}, {{ name: "stay", field: "stay", later: "booking" }},
                       {{ name: "rooms", field: "rooms", later: "room" }}];
console.log(JSON.stringify([
  stillToAdd(fields, {{ name: "Ada" }}), stillToAdd(fields, {{ name: "Ada", stay: 3, rooms: [] }}),
  stillToAdd(fields, {{ name: "Ada", stay: 3, rooms: [1] }}), stillToAdd(fields.slice(0, 1), {{}}),
]));
""")

    assert said == [" Still to add: booking, room.", " Still to add: room.", "", ""]
    assert "`${entity ? humanize(entity) : \"Record\"} saved.${stillToAdd(fields, payload)}`" in block


def _dropdown(name, label):
    """A dropdown as the editor's default screens write it: required, because the model says 1."""
    return {"type": "gui-input-dropdown", "classes": ["gui-input-field"], "attributes": {
        "data-gui-type": "Dropdown", "data-gui-component": "gui-input-dropdown", "data-label": label,
        "data-field-name": name, "data-required": "true"},
        "components": [{"type": "label", "components": [{"type": "textnode", "content": label}]},
                       {"tagName": "select", "attributes": {"id": f"{name}-select"}}],
        "field-name": name, "input-label": label, "required": True}


def _designed_form(mode, data_source="cls-Guest"):
    return {"type": "gui-form", "attributes": {"data-gui-type": "Form", "data-source": data_source, "data-mode": mode},
            "components": [_dropdown("stay", "Stay")]}


def test_a_designed_field_of_a_link_that_waits_is_not_demanded(build_app, jsx):
    """The default screens mark every link of 1 as required: the first guest could then never be changed on its
    page, and no guest be added through a form."""
    app = build_app(CLASSES, {
        "Guest": {"components": [_designed_form("edit")], "record_class": "cls-Guest"},
        "New": [_designed_form("create")],
    }, ASSOCIATIONS)

    new = app.page("New")
    assert "required" not in jsx(new, "LookupSelect") and "(can be added later)</span>" in new
    # A guest that has a booking keeps one, as the API demands
    guest = app.page("Guest")
    assert 'required={initial["stay"].length > 0}' in jsx(guest, "LookupSelect")
    assert '{initial["stay"].length > 0 && <span' in guest and "can be added later" not in guest
