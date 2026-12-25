"""Record pages, record details, card lists, column formats, form results and the currency survive
editor JSON -> GUIModel -> Python code -> editor JSON -> GUIModel, and old projects gain nothing."""
import json
import logging

import pytest

from besser.BUML.metamodel.gui import DataBinding, DataList, GUIModel, Module, RecordDetails, Screen
from besser.utilities.buml_code_builder.gui_model_builder import gui_model_to_code
from besser.utilities.buml_code_builder.project_builder import project_to_code
from besser.utilities.web_modeling_editor.backend.models.project import ProjectInput
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram,
    process_gui_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.gui_diagram_converter import (
    _serialize_gui_model,
    gui_buml_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.project_converter import (
    project_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.project_converter import (
    json_to_buml_project,
)


def _class(name, *attributes):
    return {"id": f"cls-{name}", "type": "class", "position": {"x": 0, "y": 0}, "width": 200, "height": 100,
            "data": {"name": name, "methods": [],
                     "attributes": [{"id": f"attr-{name}-{attribute}", "name": attribute, "visibility": "public",
                                     "attributeType": "str"} for attribute in attributes]}}


def _edge(name, source, target, kind="ClassBidirectional", **data):
    return {"id": f"rel-{name}", "type": kind, "source": f"cls-{source}", "target": f"cls-{target}",
            "data": {"name": name, "sourceMultiplicity": "1", "targetMultiplicity": "0..*", **data}}


# Author inherits its name; Book and Article both have an end "author"; the ends to and from Publisher
# have no role; Book reaches Shelf twice; Category is linked to itself; a Stand is a link of Publisher and Shelf.
CLASS_DIAGRAM = {
    "version": "4.0.0", "type": "ClassDiagram", "title": "Domain",
    "nodes": [_class("Person", "name", "photo"), _class("Author", "pen_name"),
              _class("Book", "title", "price", "genre", "cover"), _class("Article", "headline"),
              _class("Publisher", "label"), _class("Shelf", "code"), _class("Category", "label"),
              _class("Stand", "rent")],
    "edges": [
        _edge("isa", "Author", "Person", kind="ClassInheritance"),
        _edge("wrote", "Author", "Book", sourceRole="author", targetRole="books"),
        _edge("articles", "Author", "Article", sourceRole="author", targetRole="articles"),
        _edge("published", "Publisher", "Book"),
        _edge("home", "Shelf", "Book", sourceRole="home", targetRole="kept"),
        _edge("lent", "Shelf", "Book", sourceRole="lent", targetRole="borrowed"),
        _edge("tree", "Category", "Category", sourceRole="parent", targetRole="children"),
        _edge("rents", "Publisher", "Shelf", sourceRole="tenants", targetRole="shelves", sourceMultiplicity="0..*"),
        {"id": "link", "type": "ClassLinkRel", "source": "rel-rents", "target": "cls-Stand", "data": {}},
    ],
}


def _component(component_type, component_id, **attributes):
    return {"type": component_type,
            "attributes": {"id": component_id, **{key.replace("_", "-"): value for key, value in attributes.items()}}}


def _page(page_id, *components, **keys):
    return {"id": page_id, "name": page_id.title(), "route_path": f"/{page_id}", **keys,
            "frames": [{"component": {"type": "wrapper", "attributes": {"id": page_id},
                                      "components": list(components)}}]}


PROJECT = {
    "currency": "EUR",
    "styles": [],
    "pages": [
        _page("authors",
              _component("table", "authors-table", data_source="cls-Author", row_screen="page:author",
                         sort_field="attr-Person-name", sort_direction="desc", searchable=False, columns=[
                             {"columnType": "field", "label": "Name", "field": "old name",
                              "fieldId": "attr-Person-name", "format": "badge"}])),
        _page("author",
              _component("record-details", "author-details", data_source="cls-Author", fields=[
                  {"field": "pen_name", "fieldId": "attr-Author-pen_name"}, {"field": "books"}, "attr-Person-name"]),
              _component("card-list", "author-books", data_source="cls-Book", layout="list", context_end="books",
                         title_field="attr-Book-title", subtitle_field="genre", badge_field="attr-Book-price",
                         image_field="attr-Book-cover", row_screen="page:book", sort_field="price",
                         sort_direction="desc", filter="genre = novel"),
              _component("metric-card", "author-count", data_source="cls-Article", context_end="articles"),
              record_class="cls-Author"),
        _page("book",
              _component("form", "book-form", **{"data-source": "cls-Book", "data-mode": "edit",
                                                 "data-success-screen": "page:welcome",
                                                 "data-success-message": 'Saved "it"'}),
              _component("table", "book-authors", data_source="cls-Author", context_end="author", columns=[
                  {"columnType": "lookup", "label": "Books", "field": "books", "lookupEntity": "cls-Book",
                   "lookupField": "old", "lookupFieldId": "attr-Book-price", "format": "currency"}]),
              record_class="Book"),
        _page("welcome", is_main_page=True),
    ],
}


def _domain(class_diagram=None):
    return process_class_diagram({"title": "Domain", "model": class_diagram or CLASS_DIAGRAM})


def _read(project, class_diagram=None):
    class_diagram = class_diagram or CLASS_DIAGRAM
    return process_gui_diagram(project, class_diagram, _domain(class_diagram))


def _screens(gui_model):
    return {screen.route_path: screen for module in gui_model.modules for screen in module.screens}


def _element(gui_model, component_id):
    return next(element for screen in _screens(gui_model).values() for element in screen.view_elements
                if element.component_id == component_id)


def _name(value):
    return value.name if value is not None else None


def _route(screen):
    return screen.route_path if screen is not None else None


def _facts(gui_model):
    """Everything the new parts say, by name, so models built from different domain models compare."""
    authors, details = _element(gui_model, "authors-table"), _element(gui_model, "author-details")
    cards, form = _element(gui_model, "author-books"), _element(gui_model, "book-form")
    book_authors = _element(gui_model, "book-authors")
    lookup = book_authors.columns[0]
    return {
        "currency": gui_model.currency,
        "pages": {path: (_name(screen.record_class), screen.is_main_page)
                  for path, screen in _screens(gui_model).items()},
        "table": (_route(authors.row_screen), _name(authors.sort_field), authors.sort_direction, authors.searchable),
        "column": (authors.columns[0].field.name, authors.columns[0].format),
        "lookup": (lookup.path.name, lookup.path.type.name, lookup.path.opposite_end().type.name,
                   lookup.field.name, lookup.format),
        "details": (_name(details.data_binding.domain_concept), [field.name for field in details.fields]),
        "cards": (type(cards), cards.layout, _name(cards.title_field), _name(cards.subtitle_field),
                  _name(cards.badge_field), _name(cards.image_field), _route(cards.row_screen),
                  _name(cards.sort_field), cards.sort_direction, cards.data_binding.filter_expression,
                  _name(cards.data_binding.context_end)),
        "metric": _name(_element(gui_model, "author-count").data_binding.context_end),
        "context": (book_authors.data_binding.context_end.name,
                    book_authors.data_binding.context_end.opposite_end().type.name),
        "form": (form.mode, _route(form.success_screen), form.success_message),
    }


EXPECTED = {
    "currency": "EUR",
    "pages": {"/authors": (None, False), "/author": ("Author", False), "/book": ("Book", False),
              "/welcome": (None, True)},
    "table": ("/author", "name", "desc", False),
    "column": ("name", "badge"),
    "lookup": ("books", "Book", "Author", "price", "currency"),
    "details": ("Author", ["pen_name", "books", "name"]),
    "cards": (DataList, "list", "title", "genre", "price", "cover", "/book", "price", "desc", "genre = novel",
              "books"),
    "metric": "articles",
    "context": ("author", "Book"),
    "form": ("edit", "/welcome", 'Saved "it"'),
}


def _project(gui):
    return json_to_buml_project(ProjectInput(id="p", type="BesserProject", name="p", createdAt="2026-12-23", diagrams={
        "ClassDiagram": [{"id": "domain", "title": "Domain", "model": CLASS_DIAGRAM}],
        "GUINoCodeDiagram": [{"id": "gui", "title": "GUI", "model": gui}],
    }))


def _through_python(project, tmp_path):
    """The GUI and class diagram after an export of ``project`` to Python code and an import of it."""
    path = tmp_path / "project.py"
    project_to_code(project, str(path))
    diagrams = project_to_json(path.read_text(encoding="utf-8"))["diagrams"]
    return tuple((entry[0] if isinstance(entry, list) else entry)["model"]
                 for entry in (diagrams["GUINoCodeDiagram"], diagrams["ClassDiagram"]))


def _forget_editor_settings(gui_model):
    """Leave only the ids: the raw editor attributes would carry the settings past a converter that drops them."""
    for screen in _screens(gui_model).values():
        for element in screen.view_elements:
            element.custom_attributes = {}
            element.component_type = None


def test_the_editor_json_is_read():
    assert _facts(_read(PROJECT)) == EXPECTED


@pytest.mark.parametrize("keep_editor_settings", [True, False])
def test_json_model_json(keep_editor_settings):
    gui_model = _read(PROJECT)
    if not keep_editor_settings:
        _forget_editor_settings(gui_model)

    assert _facts(_read(json.loads(json.dumps(_serialize_gui_model(gui_model))))) == EXPECTED


@pytest.mark.parametrize("keep_editor_settings", [True, False])
def test_json_model_python_json(keep_editor_settings, tmp_path):
    project = _project(PROJECT)
    if not keep_editor_settings:
        _forget_editor_settings(next(model for model in project.models if isinstance(model, GUIModel)))

    gui, class_diagram = _through_python(project, tmp_path)

    # The class diagram comes back with new attribute ids, so the old ones resolve nothing
    assert _facts(_read(gui, class_diagram)) == EXPECTED


def test_a_changed_model_wins_over_the_stored_editor_settings():
    gui_model = _read(PROJECT)
    table, cards = _element(gui_model, "authors-table"), _element(gui_model, "author-books")
    details, form = _element(gui_model, "author-details"), _element(gui_model, "book-form")
    table.row_screen = table.sort_field = None
    table.sort_direction, table.searchable = "asc", True
    table.columns[0].format = "auto"
    cards.layout, cards.title_field = "cards", cards.badge_field
    cards.badge_field = cards.data_binding.context_end = None
    details.fields = details.fields[:1]
    form.mode, form.success_screen, form.success_message = "create", None, None

    facts = _facts(_read(_serialize_gui_model(gui_model)))

    assert facts["table"] == (None, None, "asc", True)
    assert facts["column"] == ("name", "auto")
    assert facts["cards"][1:5] == ("cards", "price", "genre", None) and facts["cards"][-1] is None
    assert facts["details"] == ("Author", ["pen_name"])
    assert facts["form"] == ("create", None, None)


def test_columns_keep_the_attribute_id_beside_the_name():
    gui_model = _read(PROJECT)
    _forget_editor_settings(gui_model)

    pages = {page["route_path"]: page for page in _serialize_gui_model(gui_model)["pages"]}
    column = pages["/authors"]["frames"][0]["component"]["components"][0]["attributes"]["columns"][0]
    tables = {component["attributes"]["id"]: component["attributes"]
              for component in pages["/book"]["frames"][0]["component"]["components"]}
    lookup = tables["book-authors"]["columns"][0]

    assert (column["field"], column["fieldId"]) == ("name", "attr-Person-name")
    assert (lookup["lookupField"], lookup["lookupFieldId"]) == ("price", "attr-Book-price")


def test_a_model_written_in_python_reaches_the_editor():
    domain = _domain()
    book = domain.get_class_by_name("Book")
    title = next(attribute for attribute in book.attributes if attribute.name == "title")
    page = Screen(name="BookPage", description="Book", view_elements=set(), record_class=book)
    home = Screen(name="Home", description="Home", is_main_page=True, view_elements={
        DataList(name="Cards", data_binding=DataBinding(domain_concept=book), title_field=title, row_screen=page)})
    page.view_elements = {RecordDetails(name="Details", data_binding=DataBinding(domain_concept=book), fields=[title])}
    gui_model = GUIModel(name="G", package="", versionCode="1", versionName="1", description="",
                         modules={Module(name="M", screens={home, page})})

    pages = {entry["name"]: entry for entry in _serialize_gui_model(gui_model)["pages"]}
    card_list = pages["Home"]["frames"][0]["component"]["components"][0]
    details = pages["Book"]["frames"][0]["component"]["components"][0]

    assert pages["Home"]["is_main_page"] is True and "is_main_page" not in pages["Book"]
    assert pages["Book"]["record_class"] == "cls-Book" and "record_class" not in pages["Home"]
    assert card_list["type"] == "card-list"
    assert {key: card_list["attributes"][key] for key in ("data-source", "layout", "title-field", "row-screen")} == {
        "data-source": "cls-Book", "layout": "cards", "title-field": "attr-Book-title",
        "row-screen": f"page:{pages['Book']['id']}"}
    assert details["type"] == "record-details"
    assert details["attributes"]["fields"] == [{"field": "title", "fieldId": "attr-Book-title"}]


def test_a_gui_loaded_without_its_class_diagram_keeps_the_settings_that_need_none(tmp_path):
    # Column objects name the attributes directly, so a table with columns needs the class diagram
    project = {**PROJECT, "pages": [page for page in PROJECT["pages"] if page["id"] in ("author", "welcome")]}
    gui_model_to_code(_read(project), str(tmp_path / "gui.py"))

    loaded = gui_buml_to_json((tmp_path / "gui.py").read_text(encoding="utf-8"))

    pages = {page["route_path"]: page for page in loaded["pages"]}
    cards = pages["/author"]["frames"][0]["component"]["components"][1]
    assert loaded["currency"] == "EUR" and pages["/welcome"]["is_main_page"] is True
    assert (cards["type"], cards["attributes"]["layout"]) == ("card-list", "list")
    assert cards["attributes"]["title-field"] == "attr-Book-title"  # nothing to resolve it with: kept as stored


# ---------------------------------------------------------------------------
# References: ids first, then names
# ---------------------------------------------------------------------------
def _table_on_record_page(record_class, **attributes):
    page = _page("record", _component("table", "t", **attributes), record_class=record_class)
    return _element(_read({"pages": [page, _page("home")]}), "t")


context_ends = pytest.mark.parametrize("record_class, bound, reference, expected", [
    ("cls-Author", "cls-Book", "books", ("books", "wrote")),
    # An end without a role is named by the class it leads to, as in a lookup column
    ("cls-Publisher", "cls-Book", "Book", ("book", "published")),
    ("cls-Publisher", "cls-Book", "cls-Book", ("book", "published")),
    ("cls-Publisher", "cls-Book", "book", ("book", "published")),
    # Two associations between the same classes, and a class linked to itself
    ("cls-Shelf", "cls-Book", "borrowed", ("borrowed", "lent")),
    ("cls-Shelf", "cls-Book", "kept", ("kept", "home")),
    ("cls-Category", "cls-Category", "children", ("children", "tree")),
    ("cls-Category", "cls-Category", "parent", ("parent", "tree")),
    # The links of an association class, from either record they join
    ("cls-Publisher", "cls-Stand", "shelves", ("shelves", "rents")),
    ("cls-Shelf", "cls-Stand", "tenants", ("tenants", "rents")),
])


@context_ends
def test_the_context_end_is_found(record_class, bound, reference, expected):
    end = _table_on_record_page(record_class, data_source=bound, context_end=reference).data_binding.context_end

    assert (end.name, end.owner.name) == expected


@context_ends
def test_the_context_end_survives_python_code(record_class, bound, reference, expected, tmp_path):
    table = _component("table", "t", data_source=bound, context_end=reference)
    gui, class_diagram = _through_python(
        _project({"pages": [_page("record", table, record_class=record_class), _page("start")]}), tmp_path)

    end = _element(_read(gui, class_diagram), "t").data_binding.context_end
    stored = next(component["attributes"]["context-end"] for page in gui["pages"]
                  for component in page["frames"][0]["component"].get("components", []))
    edge = next(edge for edge in class_diagram["edges"] if edge["data"]["name"] == expected[1])

    assert (end.name, end.owner.name) == expected
    # The editor offers the ends by role: the stored text has to be one of them
    assert stored in (edge["data"]["sourceRole"], edge["data"]["targetRole"])


def test_a_class_is_reached_through_an_end_that_leads_to_its_parent():
    """A team has members who are persons; its record page lists the authors among them."""
    diagram = {"version": "4.0.0", "type": "ClassDiagram", "title": "Domain",
               "nodes": [_class("Person", "name"), _class("Author", "pen_name"), _class("Team", "title")],
               "edges": [_edge("isa", "Author", "Person", kind="ClassInheritance"),
                         _edge("member", "Team", "Person", sourceRole="team", targetRole="members")]}
    page = _page("record", _component("table", "t", data_source="cls-Author", context_end="members"),
                 record_class="cls-Team")

    end = _element(_read({"pages": [page, _page("home")]}, diagram), "t").data_binding.context_end

    assert (end.name, end.type.name) == ("members", "Person")


def test_a_field_named_twice_in_record_details_is_shown_once():
    page = _page("record", _component("record-details", "d", data_source="cls-Author", fields=[
        "pen_name", {"field": "pen_name", "fieldId": "attr-Author-pen_name"}, "books", "books"]),
        record_class="cls-Author")

    details = _element(_read({"pages": [page, _page("home")]}), "d")

    assert [field.name for field in details.fields] == ["pen_name", "books"]


def test_lookup_columns_follow_each_end_of_a_class_linked_to_itself():
    columns = [{"columnType": "lookup", "label": end, "field": end, "lookupEntity": "cls-Category", "lookupField": "label"}
               for end in ("children", "parent")]

    table = _table_on_record_page(None, data_source="cls-Category", columns=columns)

    assert [column.path.name for column in table.columns] == ["children", "parent"]


@pytest.mark.parametrize("reference", ["articles", "nothing"])
def test_a_lost_context_end_leaves_the_table_empty(reference, caplog):
    """After "books" was renamed, the page of an author listed the books of every author."""
    with caplog.at_level(logging.WARNING):
        table = _table_on_record_page("cls-Author", data_source="cls-Book", context_end=reference)

    assert table.data_binding is None
    assert reference in caplog.text and "stays empty" in caplog.text


def test_the_page_of_a_deleted_class_lists_no_records():
    """After "Author" was deleted, its page listed the books of every author."""
    assert _table_on_record_page("cls-Gone", data_source="cls-Book", context_end="books").data_binding is None


def test_a_context_end_counts_only_on_a_record_page(caplog):
    with caplog.at_level(logging.WARNING):
        binding = _table_on_record_page(None, data_source="cls-Book", context_end="books").data_binding

    assert (binding.domain_concept.name, binding.context_end) == ("Book", None)
    assert "all records are shown" in caplog.text


@pytest.mark.parametrize("reference", ["page:author", "author", "/author", "Author"])
def test_a_page_is_named_by_id_route_or_name(reference):
    project = {"pages": [_page("list", _component("table", "t", data_source="cls-Author", row_screen=reference)),
                         _page("author", record_class="cls-Author")]}

    assert _element(_read(project), "t").row_screen.route_path == "/author"


def test_an_attribute_named_like_a_key_of_the_diagram_is_found():
    """``title`` is also a key of the class diagram JSON, where ids were looked up first."""
    table = _table_on_record_page(None, data_source="cls-Book", sort_field="title")

    assert table.sort_field.name == "title"


def test_the_same_end_name_in_two_classes_stays_with_its_class_in_python_code(tmp_path):
    """``Book.author`` and ``Article.author``: the export named the end alone, so the import took either."""
    column = {"columnType": "lookup", "label": "Author", "field": "author", "lookupField": "pen_name"}
    project = {"pages": [_page("p", *(
        _component("table", f"t-{name}", data_source=f"cls-{name}", columns=[column]) for name in ("Book", "Article")))]}

    code = tmp_path / "gui.py"
    gui_model_to_code(_read(project), str(code))

    assert 'bind_association_end(domain_model, "author", "Book")' in code.read_text(encoding="utf-8")
    assert 'bind_association_end(domain_model, "author", "Article")' in code.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Bad values and defaults
# ---------------------------------------------------------------------------
def test_bad_values_give_the_defaults_and_a_warning(caplog):
    column = {"columnType": "field", "label": "Title", "field": "title", "format": "percentage"}
    project = {"currency": "euros", "pages": [
        _page("home",
              _component("table", "t", data_source="cls-Book", row_screen="page:gone", sort_field="gone",
                         sort_direction="up", columns=[column]),
              _component("card-list", "c", data_source="cls-Book", layout="mosaic", title_field="gone"),
              _component("record-details", "d", data_source="cls-Book", fields='[{"field": "gone"}, {"field": "title"}]'),
              _component("form", "f", **{"data-mode": "delete", "data-success-screen": "gone"}),
              record_class="cls-Gone")]}

    with caplog.at_level(logging.WARNING):
        gui_model = _read(project)

    table, cards, form = (_element(gui_model, component_id) for component_id in "tcf")
    assert gui_model.currency == "USD"
    assert _screens(gui_model)["/home"].record_class is None
    assert (table.row_screen, table.sort_field, table.sort_direction) == (None, None, "asc")
    assert table.columns[0].format == "auto"
    assert (cards.layout, cards.title_field) == ("cards", None)
    assert [field.name for field in _element(gui_model, "d").fields] == ["title"]
    assert (form.mode, form.success_screen) == ("create", None)
    for value in ("euros", "cls-Gone", "page:gone", "up", "percentage", "mosaic", "delete"):
        assert value in caplog.text


def test_components_without_a_class_are_kept_unbound():
    project = {"pages": [_page("home", _component("card-list", "c", layout="list"), _component("record-details", "d"))]}

    gui_model = _read(project)

    assert _element(gui_model, "c").data_binding is None and _element(gui_model, "d").data_binding is None
    components = _serialize_gui_model(gui_model)["pages"][0]["frames"][0]["component"]["components"]
    assert [component["type"] for component in components] == ["card-list", "record-details"]


@pytest.mark.parametrize("pages, start", [
    ([_page("a"), _page("b")], "/a"),
    ([_page("a"), _page("b", is_main_page=True)], "/b"),
    ([_page("a", record_class="cls-Book"), _page("b")], "/b"),
    # A record page needs a record to show: it cannot be where the app starts
    ([_page("a"), _page("b", is_main_page=True, record_class="cls-Book")], "/a"),
    ([_page("a", record_class="cls-Book")], "/a"),
])
def test_exactly_one_page_is_the_start_page(pages, start):
    screens = _screens(_read({"pages": pages}))

    assert [route for route, screen in screens.items() if screen.is_main_page] == [start]


def test_a_project_without_the_new_parts_gains_no_settings(tmp_path):
    project = {"styles": [], "pages": [_page(
        "home",
        _component("table", "t", data_source="cls-Book",
                   columns=[{"columnType": "field", "label": "Title", "field": "title"}]),
        _component("data-list", "l", data_source="Book"),
        _component("form", "f", **{"data-source": "cls-Book"}))]}
    gui_model = _read(project)
    new_keys = {"row-screen", "sort-field", "sort-direction", "searchable", "context-end", "layout", "fields",
                "data-mode", "data-success-screen", "data-success-message"}

    written = _serialize_gui_model(gui_model)
    components = written["pages"][0]["frames"][0]["component"]["components"]
    gui_code = tmp_path / "gui.py"
    gui_model_to_code(gui_model, str(gui_code))
    code = gui_code.read_text(encoding="utf-8").split("# Module:")[1]

    assert "currency" not in written and "record_class" not in written["pages"][0]
    assert [component["type"] for component in components] == ["table", "data-list", "form"]
    assert not [key for component in components for key in component["attributes"] if key in new_keys]
    assert "format" not in components[0]["attributes"]["columns"][0]
    for word in ("record_class", "row_screen", "sort_", "searchable", "context_end", "layout", "mode=", "success_",
                 "currency", "format="):
        assert word not in code
