"""The records of a class as cards or rows, and the older data list."""
import json

CLASSES = {
    "Asset": [("code", "str")],
    "Book": [("title", "str"), ("price", "float"), ("released", "date"), ("cover", "str")],
}


def _card_list(**attributes):
    return {"type": "card-list", "attributes": {
        "id": "books", "data-source": "cls-Book", **{key.replace("_", "-"): value for key, value in attributes.items()}}}


def _list(page):
    return json.JSONDecoder().raw_decode(page[page.index("list={") + len("list={"):])[0]


def test_a_card_list_is_rendered_with_its_settings(build_app):
    """It was an empty element in the page."""
    app = build_app(CLASSES, {
        "Books": [_card_list(layout="list", title_field="attr-Book-title", subtitle_field="released", image_field="cover",
                             sort_field="price", sort_direction="desc", filter="price > 5", row_screen="page:page-book")],
        "Book": {"record_class": "cls-Book", "components": []},
    })
    page = app.page("Books")

    assert 'import { CardListBlock } from "../components/runtime/CardListBlock";' in page
    assert _list(page) == {
        "layout": "list", "titleField": "title", "subtitleField": "released", "imageField": "cover",
        "fieldTypes": {"title": "str", "released": "date", "cover": "str", "price": "float"},
        "sortField": "price", "sortDirection": "desc", "rowScreenPath": "/book"}
    assert '"filter_expression": "price > 5"' in page
    # It sorts with the table's rules, in an app that has no table
    assert "export const sortRows" in app.file("components", "table", "tableData.ts")


def test_a_card_list_without_a_title_shows_the_name_of_the_record(build_app):
    assert _list(build_app(CLASSES, {"Books": [_card_list()]}).page("Books"))["titleField"] == "title"


def test_a_data_list_shows_the_chosen_attributes_instead_of_json(build_app):
    """The class id the editor stores was not resolved, and each row was printed as JSON."""
    component = {"type": "data-list", "attributes": {"id": "books", "data-source": "cls-Book", "fields": "released,title"}}
    app = build_app(CLASSES, {"Books": [component]})
    page = app.page("Books")

    source = json.JSONDecoder().raw_decode(page[page.index("dataSources={") + len("dataSources={"):])[0][0]
    assert (source["domain"], source["fields"]) == ("Book", ["released", "title"])
    assert source["field_types"] == {"title": "str", "released": "date"}
    assert "JSON.stringify" not in app.file("components", "runtime", "DataListBlock.tsx")


def test_a_data_list_without_fields_shows_the_name_of_each_record(build_app):
    page = build_app(CLASSES, {"Books": [{"type": "data-list", "attributes": {"id": "b", "data-source": "Book"}}]}).page("Books")
    assert '"fields": ["title"]' in page


def test_a_picture_that_does_not_load_leaves_its_place_empty(build_app):
    """The address of a picture can stop answering: the card showed the browser's broken-image mark,
    where a record without a picture, and the canvas of the editor, show the empty place."""
    source = build_app(CLASSES, {"Books": [_card_list(image_field="cover")]}).file(
        "components", "runtime", "CardListBlock.tsx")

    assert "onError={(event) => { event.currentTarget.hidden = true; }}" in source
