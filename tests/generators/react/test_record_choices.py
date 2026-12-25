"""How a form offers the related records: every one the server asks for, in a dropdown a person can read."""
import json

from .conftest import class_diagram, gui_json
from besser.generators.react import ReactGenerator
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram, process_gui_diagram

CLASSES = {"Book": [("title", "str")], "Review": [("text", "str")], "Event": [("starts_at", "datetime")],
           "Reader": [("name", "str")], "Booking": [("note", "str")]}
REVIEWS = ("reviews", ("Review", "reviews", "0..*"), ("Book", "book", "1"))


def _form_columns(app, page):
    source = app.page(page)
    return json.JSONDecoder().raw_decode(source[source.index('"formColumns": ') + len('"formColumns": '):])[0]


def test_a_form_asks_for_a_mandatory_end_that_is_not_navigable(tmp_path):
    """A review could not be saved: the server answered 422 for the book, which no form asked for."""
    classes = class_diagram(CLASSES, [REVIEWS])
    next(edge for edge in classes["edges"] if edge["id"] == "rel-reviews")["data"].update(
        sourceNavigable=True, targetNavigable=False)
    domain = process_class_diagram({"title": "Domain", "model": classes})
    gui = gui_json({"Reviews": [
        {"type": "table", "attributes": {"id": "t", "data-source": "cls-Review"}},
        {"type": "gui-form", "tagName": "form", "attributes": {"id": "f", "data-gui-type": "Form", "data-source": "cls-Review"},
         "components": [
             {"type": "gui-input-text", "attributes": {"data-gui-type": "TextInput", "data-field-name": "text"}},
             {"type": "gui-input-dropdown", "attributes": {"data-gui-type": "Dropdown", "data-field-name": "book"}}]}]})
    ReactGenerator(model=domain, gui_model=process_gui_diagram(gui, classes, domain), output_dir=str(tmp_path)).generate()
    page = (tmp_path / "src" / "pages" / "Reviews.tsx").read_text(encoding="utf-8")

    columns = json.JSONDecoder().raw_decode(page[page.index('"formColumns": ') + len('"formColumns": '):])[0]
    book = next(column for column in columns if column["field"] == "book")
    assert (book["type"], book["required"]) == ("str", True)
    assert page.count("<LookupSelect") == 1 and 'name="book"' in page


def test_a_link_asks_for_one_record_of_each_class(build_app):
    app = build_app(CLASSES, {"Bookings": [{"type": "table", "attributes": {"id": "t", "data-source": "cls-Booking"}}]},
                    [("bookings", ("Reader", "participants", "0..*"), ("Event", "events", "0..*"))], {"bookings": "Booking"})
    columns = {column["field"]: column for column in _form_columns(app, "Bookings")}
    assert (columns["participants"]["label"], columns["events"]["label"]) == ("Reader", "Event")
    assert columns["events"]["lookup_type"] == "datetime"


def test_a_choice_is_shown_as_a_person_reads_it(build_app, run_ts, ts_modules):
    app = build_app(CLASSES, {"Books": [{"type": "table", "attributes": {"id": "t", "data-source": "cls-Book"}}]})
    source = ts_modules(app, "components/runtime/humanize.ts", "components/runtime/lookup.ts")
    label = source.index("export const lookupOptionValue")  # the label of a record without one is its key
    shown = run_ts(source[:source.index("export const fetchLookupOptions")] + source[label:] + '''
        console.log(JSON.stringify([lookupOptionLabel({ entity: "Event", lookupField: "at", lookupType: "datetime" }, { id: 1, at: "2027-01-01T18:00:00" }),
          lookupOptionLabel({ entity: "Event", lookupField: "n", lookupType: "int" }, { id: 1, n: 0 }),
          lookupOptionLabel({ entity: "Event", lookupField: "at" }, { id: 7 })]));''')
    assert "T18" not in shown[0] and "2027" in shown[0]
    assert shown[1:] == ["0", "ID: 7"]


def test_a_record_without_a_value_to_show_is_named_by_its_key(build_app, run_ts, ts_modules):
    """The fallback read ``pages``, ``stock`` and ``title`` of a demo, then ``id``: a supplier without an email was
    labelled by its stock, and a room keyed by its number "ID: undefined"."""
    app = build_app(CLASSES, {"Books": [{"type": "table", "attributes": {"id": "t", "data-source": "cls-Book"}}]})
    source = ts_modules(app, "components/runtime/humanize.ts", "components/runtime/lookup.ts")
    label = source.index("export const lookupOptionValue")
    shown = run_ts(source[:source.index("export const fetchLookupOptions")] + source[label:] + '''
        const supplier = { entity: "Supplier", lookupField: "email", lookupType: "str" };
        const room = { entity: "Room", lookupField: "note", lookupType: "str", targetField: "number", targetType: "str" };
        console.log(JSON.stringify([
          lookupOptionLabel(supplier, { id: 3, email: null, stock: 12, pages: 300, title: "x" }),
          lookupOptionLabel(room, { number: "101", note: "" }),
          lookupOptionLabel(room, { number: "101", note: "by the stairs" }),
          lookupOptionLabel(supplier, { email: null })]));''')
    assert shown == ["ID: 3", "ID: 101", "by the stairs", ""]


def test_every_single_choice_is_the_same_dropdown_with_a_search(build_app):
    app = build_app(CLASSES, {"Books": [{"type": "table", "attributes": {"id": "t", "data-source": "cls-Book"}}]})
    table, form, button = (app.file("components", *path) for path in (
        ("table", "TableComponent.tsx"), ("runtime", "LookupSelect.tsx"), ("MethodButton.tsx",)))
    assert (table.count("<SearchSelect"), form.count("<SearchSelect"), button.count("<SearchSelect")) == (1, 1, 2)
    assert "-- Select" not in table + form + button


def test_a_related_table_offers_no_second_record_and_no_error_without_a_record(build_app):
    app = build_app(CLASSES, {"Books": [{"type": "table", "attributes": {"id": "t", "data-source": "cls-Book"}}]})
    assert "!(relation?.single && tableData.length > 0)" in app.file("components", "table", "TableComponent.tsx")
    for block in ("TableBlock.tsx", "CardListBlock.tsx"):
        assert "if (gone) return null;" in app.file("components", "runtime", block)


def test_a_row_is_a_card_on_a_phone(build_app):
    """The last columns were cut off under the row buttons, and a text ended after 200 pixels."""
    app = build_app(CLASSES, {"Books": [{"type": "table", "attributes": {"id": "t", "data-source": "cls-Book"}}]})
    table, css = (app.file("components", "table", f"TableComponent.{kind}") for kind in ("tsx", "css"))
    assert "data-label={cellLabel(column.label)}" in table and "content: attr(data-label);" in css
    assert "textOverflow" not in table and "<LongText>" in table and "<SideScroll" in table
