"""A card list can have a search box, as a table has one: it is asked for, older card lists get none."""
import json

from besser.BUML.metamodel.gui import DataList
from besser.generators.react import ReactGenerator
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram

CLASSES = {"Product": [("name", "str"), ("price", "float"), ("status", "str")]}


def _cards(component_id, **settings):
    return {"type": "card-list", "attributes": {
        "id": component_id, "data-source": "cls-Product", "title-field": "name", "subtitle-field": "price", **settings}}


def _lists(app):
    domain = process_class_diagram({"title": "Domain", "model": app.class_json})
    context = ReactGenerator(model=domain, gui_model=app.gui_model)._build_generation_context()
    return {node["id"]: node["list"] for page in json.loads(context["components_json"])["pages"]
            for node in page["components"]}


def test_the_model_says_whether_a_list_has_a_search_box():
    assert DataList(name="L").searchable is False
    assert DataList(name="L", searchable=True).searchable is True
    assert DataList(name="L", searchable=1).searchable is True


def test_the_search_box_is_asked_for(build_app, jsx):
    app = build_app(CLASSES, {"Shop": [_cards("searched", searchable=True), _cards("as-text", searchable="true"),
                                       _cards("plain"), _cards("off", searchable=False)]})
    lists = _lists(app)

    assert (lists["searched"]["searchable"], lists["as-text"]["searchable"]) == (True, True)
    # A card list of an older project has no such key, and none is written for it
    assert "searchable" not in lists["plain"] and "searchable" not in lists["off"]
    page = app.page("Shop")
    assert '"searchable": true' in jsx(page, "CardListBlock", 'id="searched"')
    assert "searchable" not in jsx(page, "CardListBlock", 'id="plain"')


def test_the_search_looks_in_what_a_card_shows(build_app):
    """It uses the search of the tables, over the title, the text below it and the badge."""
    source = build_app(CLASSES, {"Shop": [_cards("searched", searchable=True)]}).file(
        "components", "runtime", "CardListBlock.tsx")

    assert 'import { searchRows, sortRows } from "../table/tableData";' in source
    assert "[list.titleField, list.subtitleField, list.badgeField]" in source
    assert "list.searchable ? searchRows(all, shown, searchText) : all" in source
    # Only a list that has records and asks for it draws the box
    assert "{list.searchable && all.length > 0 && (" in source


def test_the_search_box_has_a_look_of_its_own(build_app):
    """Its rule once stood in the middle of another one, and drew a box around the text of every card."""
    css = build_app(CLASSES, {"Shop": [_cards("searched", searchable=True)]}).file(
        "components", "runtime", "CardListBlock.css")

    assert "\n\n.card-list-search {\n" in css
    assert ".card-list-subtitle,\n.card-list-note {\n  color:" in css
