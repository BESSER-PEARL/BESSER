"""What the templates get for record pages, record details, card lists, column formats and form results."""
import json

from besser.generators.react import ReactGenerator
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram

CLASSES = {"Author": [("name", "str")], "Book": [("title", "str"), ("price", "float")]}
WROTE = [("wrote", ("Author", "author", "1"), ("Book", "books", "0..*"))]


def _component(component_type, component_id, **attributes):
    return {"type": component_type,
            "attributes": {"id": component_id, **{key.replace("_", "-"): value for key, value in attributes.items()}}}


def _context(app):
    domain = process_class_diagram({"title": "Domain", "model": app.class_json})
    return ReactGenerator(model=domain, gui_model=app.gui_model)._build_generation_context()


def _nodes(app):
    """The serialized pages, and their components by id."""
    pages = {page["route_path"]: page for page in json.loads(_context(app)["components_json"])["pages"]}
    return pages, {node["id"]: node for page in pages.values() for node in page["components"]}


def _library(build_app):
    return build_app(CLASSES, {
        "Authors": [_component("table", "authors", data_source="cls-Author", row_screen="page:page-author",
                               sort_field="name", sort_direction="desc", searchable=False,
                               columns=[{"columnType": "field", "label": "Name", "field": "name", "format": "link"}])],
        "Author": {"record_class": "cls-Author", "components": [
            _component("record-details", "details", data_source="cls-Author", fields=["name", "books"]),
            _component("record-details", "all-details", data_source="cls-Book"),
            _component("card-list", "books", data_source="cls-Book", context_end="books", layout="list",
                       title_field="title", badge_field="price", sort_field="price", row_screen="page:page-authors"),
            _component("form", "edit", **{"data-source": "cls-Author", "data-mode": "edit",
                                          "data-success-screen": "page:page-authors",
                                          "data-success-message": "Saved"}),
        ]},
    }, WROTE)


def test_the_templates_get_the_new_values(build_app):
    app = _library(build_app)
    pages, nodes = _nodes(app)

    assert (pages["/author"]["record_class"], pages["/author"]["record_key_fields"]) == ("Author", ["id"])
    table = nodes["authors"]["chart"]
    assert (table["sortField"], table["sortDirection"], table["searchable"]) == ("name", "desc", False)
    assert table["rowScreenPath"] == "/author"
    assert table["columns"][0]["format"] == "link"
    assert [(field["column_type"], field["field"], field["type"]) for field in nodes["details"]["fields"]] == [
        ("field", "name", "str"), ("lookup", "books", "list")]
    # No field chosen: every attribute that is not already the heading, and each single related record
    assert [field["field"] for field in nodes["all-details"]["fields"]] == ["price", "author"]
    # The page a click would open shows no record, so there is nothing to open
    assert nodes["books"]["list"] == {
        "layout": "list", "titleField": "title", "badgeField": "price", "sortField": "price", "sortDirection": "asc",
        "fieldTypes": {"title": "str", "price": "float"}}
    assert nodes["books"]["data_binding"]["context_end"] == "books"
    assert (nodes["edit"]["mode"], nodes["edit"]["success_path"], nodes["edit"]["success_message"]) == (
        "edit", "/authors", "Saved")
    assert _context(app)["currency"] == "USD"


def test_a_record_starts_with_what_names_it_and_shows_no_password(build_app):
    """The page of a member had an empty "Password", that of a contact began with "Updated at"."""
    app = build_app({
        "Member": [("updated_at", "datetime"), ("email", "str"), ("password", "str"), ("name", "str")],
        "Session": [("starts_at", "datetime"), ("minutes", "int")],
        "Visit": [("note", "str")],
    }, {"Home": [_component("record-details", "member", data_source="cls-Member"),
                 _component("record-details", "session", data_source="cls-Session"),
                 _component("record-details", "visit", data_source="cls-Visit")]},
        [("visited", ("Session", "session", "1"), ("Visit", "visits", "0..*"))])
    nodes = _nodes(app)[1]

    assert (nodes["member"]["title_field"], [field["field"] for field in nodes["member"]["fields"]]) == (
        "name", ["email", "updated_at"])
    # A record named by a date reads as the date does in a table, in its heading and where another one refers to it
    details = app.file("components", "runtime", "RecordDetails.tsx")
    assert 'titleField="starts_at" titleType="datetime"' in app.page("Home")
    assert nodes["visit"]["fields"][0]["lookup_type"] == "datetime"
    assert 'formatValue(open.record[titleField ?? ""], titleType) || humanize(name)' in details
    assert 'formatValue(related[field.lookup_field ?? ""], field.lookup_type)' in details


def test_the_page_of_a_link_is_headed_by_its_class_and_starts_with_the_two_records(build_app):
    app = build_app(
        {"Student": [("name", "str")], "Course": [("title", "str")], "Enrollment": [("note", "str")]},
        {"Home": [_component("record-details", "link", data_source="cls-Enrollment")]},
        [("takes", ("Student", "students", "0..*"), ("Course", "courses", "0..*"))], {"takes": "Enrollment"})
    link = _nodes(app)[1]["link"]

    assert "title_field" not in link and "titleField" not in app.page("Home")
    assert [field["field"] for field in link["fields"]] == ["students", "courses", "note"]
    # An enrollment has one student, which its page called "Students"
    assert [field.get("label") for field in link["fields"]] == ["Student", "Course", None]


def test_the_two_records_of_one_class_that_a_link_joins_keep_their_roles_apart(build_app):
    app = build_app(
        {"Person": [("name", "str")], "Friendship": [("since", "date")]},
        {"Home": [_component("record-details", "link", data_source="cls-Friendship")]},
        [("knows", ("Person", "friend_of", "0..*"), ("Person", "friends", "0..*"))], {"knows": "Friendship"})
    assert [field.get("label") for field in _nodes(app)[1]["link"]["fields"]] == ["friend_of", "friends", None]


def test_the_new_components_do_not_carry_their_editor_settings(build_app, jsx):
    page = _library(build_app).page("Author")

    for tag, component_id in (("RecordDetails", "details"), ("CardListBlock", "books")):
        element = jsx(page, tag, f'id="{component_id}"')
        for setting in ("layout=", "data-source", "title-field"):
            assert setting not in element


def test_a_list_layout_is_not_read_as_a_css_layout(build_app):
    books = _component("card-list", "books", data_source="cls-Book", layout="list")
    books["style"] = {"color": "red"}

    assert _nodes(build_app(CLASSES, {"Books": [books]}))[1]["books"]["list"]["layout"] == "list"


def test_an_app_without_the_new_parts_gets_no_new_values(build_app):
    pages, nodes = _nodes(build_app(CLASSES, {"Books": [
        _component("table", "books", data_source="cls-Book",
                   columns=[{"columnType": "field", "label": "Title", "field": "title"}]),
        _component("form", "form", **{"data-source": "cls-Book"}),
    ]}))

    assert not {"record_class", "record_key_fields"} & set(pages["/books"])
    assert not {"searchable", "sortField", "sortDirection", "rowScreenPath"} & set(nodes["books"]["chart"])
    assert "format" not in nodes["books"]["chart"]["columns"][0]
    assert "context_end" not in nodes["books"]["data_binding"]
    assert not {"mode", "success_path", "success_message"} & set(nodes["form"])
