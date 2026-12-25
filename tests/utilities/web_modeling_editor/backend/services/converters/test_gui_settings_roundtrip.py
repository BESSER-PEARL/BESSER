"""Editor project -> Python file -> editor project keeps every block with its settings.

The editor and the generators read the imported project like the one that was exported, so each test compares
the two, or what the React generator makes of them.
"""

import copy
import json
import os
import re
import tempfile

import pytest

from besser.BUML.metamodel.gui import Button, ButtonActionType, ButtonType, GUIModel, Module, Screen, Table, Text
from besser.BUML.metamodel.structural import DomainModel
from besser.generators.react.react import ReactGenerator
from besser.utilities.buml_code_builder.gui_model_builder import gui_model_to_code
from besser.utilities.buml_code_builder.project_builder import project_to_code
from besser.utilities.web_modeling_editor.backend.models import ProjectInput
from besser.utilities.web_modeling_editor.backend.services.converters import (
    gui_buml_to_json, json_to_buml_project, project_to_json,
)


def _class(name, attributes, methods=()):
    return {
        "id": f"cls-{name}", "type": "class", "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
        "data": {
            "name": name,
            "attributes": [{"id": f"{name}-{a}", "name": a, "attributeType": t, "visibility": "public"} for a, t in attributes],
            "methods": [{"id": f"{name}-{m}", "name": m, "visibility": "public", "parameters": [{"name": "self"}],
                         "implementationType": "code", "code": f"def {m}(self):\n    pass\n"} for m in methods],
        },
    }


def _association(name, source, target, source_role, target_role):
    return {
        "id": f"assoc-{name}", "source": f"cls-{source}", "target": f"cls-{target}", "type": "ClassBidirectional",
        "data": {"name": name, "sourceRole": source_role, "targetRole": target_role,
                 "sourceMultiplicity": "0..*", "targetMultiplicity": "0..1"},
    }


def _project(*pages, styles=()):
    level = _class("Level", [])
    level["data"].update(stereotype="Enumeration", attributes=[
        {"id": f"lvl-{name}", "name": name, "attributeType": "str", "visibility": "public"}
        for name in ("Low", "Medium", "High")
    ])
    attributes = [("title", "str"), ("type", "str"), ("version", "int"), ("edges", "int"), ("price", "float"),
                  ("2nd_author", "str"), ("level", "Level")]
    classes = {
        "id": "cd", "title": "Classes",
        "model": {
            "version": "4.0.0", "type": "ClassDiagram",
            "nodes": [_class("Book", attributes, ["sell", "print_all"]), _class("Library", [("name", "str")]), level],
            "edges": [_association("library", "Book", "Library", "books", "shelf"),
                      _association("2024_loans", "Book", "Library", "loans", "lender")],
        },
    }
    gui = {
        "id": "gui", "title": "GUI",
        "model": {
            "pages": [{"id": page_id, "name": name, "frames": [{"component": {"type": "wrapper", "components": components}}]}
                      for page_id, name, components in pages],
            "styles": list(styles), "assets": [], "symbols": [], "version": "0.21.13",
        },
    }
    return {"id": "p", "type": "Project", "name": "Demo", "createdAt": "2026-01-01T00:00:00Z",
            "diagrams": {"ClassDiagram": [classes], "GUINoCodeDiagram": [gui]}}


def _model(project):
    return json_to_buml_project(ProjectInput(**copy.deepcopy(project)))


def _python(project):
    path = os.path.join(tempfile.mkdtemp(), "project.py")
    project_to_code(_model(project), path)
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _import(code):
    warnings = []
    project = project_to_json(code, warnings)
    assert warnings == []
    return project


def _trip(project):
    return _import(_python(project))


def _gui(project):
    return project["diagrams"]["GUINoCodeDiagram"][0]["model"]


def _components(project, page=0):
    return _gui(project)["pages"][page]["frames"][0]["component"]["components"]


def _ids(project, class_name):
    """The ids of the attributes and methods of a class, by name."""
    data = next(n for n in project["diagrams"]["ClassDiagram"][0]["model"]["nodes"] if n["data"]["name"] == class_name)["data"]
    return {row["name"]: row["id"] for row in data["attributes"] + data["methods"]}


def _app(project, *paths):
    models = _model(project).models
    out = tempfile.mkdtemp()
    ReactGenerator(next(m for m in models if isinstance(m, DomainModel)), next(m for m in models if isinstance(m, GUIModel)),
                   output_dir=out).generate()
    source = os.path.join(out, "src")
    files = {}
    for folder, _, names in os.walk(source):
        for name in names:
            with open(os.path.join(folder, name), encoding="utf-8") as handle:
                files[os.path.relpath(os.path.join(folder, name), source)] = handle.read()
    return files


def _text(component):
    if component.get("type") == "textnode":
        return component["content"]
    return "".join(_text(child) for child in component.get("components") or [])


# --- names ---------------------------------------------------------------------------------------------------

def test_names_that_start_with_a_digit():
    field = {"type": "gui-input-text", "attributes": {"id": "f", "data-gui-type": "Text", "data-field-name": "2nd_author"}}
    project = _project(("2024-report", "2024 report", [field]))
    for _ in range(3):
        project = _trip(project)
        assert [page["id"] for page in _gui(project)["pages"]] == ["2024-report"]
        assert _components(project)[0]["attributes"]["data-field-name"] == "2nd_author"
    assert {edge["data"]["name"] for edge in project["diagrams"]["ClassDiagram"][0]["model"]["edges"]} == {"library", "2024_loans"}


def test_a_field_or_page_named_like_an_association_or_a_class():
    fields = [{"type": "gui-input-text", "attributes": {"id": name, "data-gui-type": "Text", "data-field-name": name}}
              for name in ("library", "Book")]
    project = _project(("library", "library", fields), ("Book", "Book", []))
    code = _python(project)
    # The GUI section gives none of the class section's variables another value
    assert len(re.findall(r"^library(?:: \w+)? = ", code, re.M)) == 1
    imported = _import(code)
    assert [page["id"] for page in _gui(imported)["pages"]] == ["library", "Book"]
    assert [c["attributes"]["data-field-name"] for c in _components(imported)] == ["library", "Book"]


def test_a_file_whose_gui_section_reuses_an_association_name_loads():
    """Older exports did; the section also sets attributes of the variable (its data binding)."""
    card = {"id": "m", "metric-title": "Top", "data-source": "cls-Book", "data-field": "Book-price"}
    code = _python(_project(("p", "P", [{"type": "metric-card", "attributes": card}])))
    section = code.index("GUI MODEL")
    older = code[:section] + re.sub(r"(?m)^m\b|(?<=\{)m(?=\})", "library", code[section:])
    assert "library.data_binding = m_binding" in older
    assert _components(_import(older))[0]["type"] == "metric-card"


@pytest.mark.parametrize("attribute", ["title", "type", "version", "edges"])
def test_a_chart_on_an_attribute_named_like_a_key_of_the_diagram(attribute):
    series = f'[{{"name": "S", "data-source": "cls-Book", "label-field": "Book-{attribute}", "data-field": "Book-price"}}]'
    project = _trip(_project(("p", "P", [{"type": "line-chart", "attributes": {"id": "c", "series": series}}])))
    assert f'"label-field": "{_ids(project, "Book")[attribute]}"' in _components(project)[0]["attributes"]["series"]
    again = _trip(project)
    assert f'"labelField": "{attribute}"' in "".join(_app(again).values()).replace("labelField:", '"labelField":') \
        or f'labelField="{attribute}"' in "".join(_app(again).values())


@pytest.mark.parametrize("name", ["bind_domain_class", "bind_domain_field", "bind_class_members", "bind_data_source",
                                  "bind_association_end", "build_data_binding", "DataBinding", "datetime"])
def test_a_page_or_component_named_like_a_name_the_file_uses(name):
    table = {"type": "table", "attributes": {"id": name, "data-source": "cls-Book"}}
    for project in (_project((name, name, [table])), _project(("p", "P", [{**table, "name": name}]))):
        page_id = _gui(project)["pages"][0]["id"]
        for _ in range(2):
            project = _trip(project)
            assert [page["id"] for page in _gui(project)["pages"]] == [page_id]
            assert _components(project)[0]["attributes"]["id"] == name


# --- components ----------------------------------------------------------------------------------------------

def test_a_link_keeps_its_text_and_not_its_title():
    link = {"type": "link", "attributes": {"id": "a", "href": "/book", "title": "Go to the books"},
            "components": [{"type": "textnode", "content": "Books"}]}
    assert _text(_components(_trip(_project(("p", "P", [link]))))[0]) == "Books"


RUN = {"id": "run", "button-label": "Sell", "data-action-type": "run-method", "data-method-class": "cls-Book",
       "data-method-name": "Book-sell", "data-instance-source": "books", "instance-method": "true",
       "data-confirmation": "true", "data-confirmation-message": "Sell it?"}


def _button_page(**attributes):
    table = {"type": "table", "attributes": {"id": "books", "data-source": "cls-Book"}}
    return _project(("p", "P", [table, {"type": "action-button", "attributes": {**RUN, **attributes}}]), ("q", "Q", []))


def test_a_button_that_runs_a_method():
    project = _button_page()
    imported = _trip(project)
    assert _components(imported)[1]["attributes"] == {**RUN, "data-method-name": _ids(imported, "Book")["sell"]}
    before, after = (next(text for name, text in _app(p).items() if name.endswith("P.tsx")) for p in (project, imported))
    assert "methods/sell/" in before
    assert re.search(r"<MethodButton[^>]*>", after)[0] == re.search(r"<MethodButton[^>]*>", before)[0]


def test_a_button_names_its_method_by_name():
    """A hand-written project: the name is enough, with the class by id or by name."""
    for method_class in ("cls-Book", "Book"):
        project = _button_page(**{"data-method-class": method_class, "data-method-name": "print_all"})
        button = next(e for m in _model(project).models if isinstance(m, GUIModel) for module in m.modules
                      for s in module.screens for e in s.view_elements if e.component_id == "run")
        assert button.method_btn.name == "print_all"


@pytest.mark.parametrize("component", [
    {"type": "action-button", "classes": ["shop-btn"], "attributes": {"id": "b", "type": "button"}, "style": {}},
    {"type": "action-button", "attributes": {"id": "b"}, "style": ""},
    {"tagName": "button", "classes": ["shop-btn"], "attributes": {"id": "b"}},
    {"type": "embedded-content", "attributes": {"id": "e", "src": "https://example.org/"}, "style": {}},
    {"type": "table", "classes": ["shop-table"], "attributes": {"id": "t", "data-source": "cls-Book"}, "style": {}},
    {"type": "bar-chart", "attributes": {"id": "c", "data-source": "cls-Book"}, "style": {}},
])
def test_a_component_without_a_style_does_not_get_the_look_of_its_block(component):
    """The editor gives a component without the key ``style`` the look of a new block."""
    project = _project(("p", "P", [component]))
    for _ in range(2):
        project = _trip(project)
        assert _components(project)[0]["style"] == {}


def test_a_button_of_a_hand_written_file_looks_like_the_block():
    code = _python(_project(("p", "P", [{"type": "action-button", "attributes": {"id": "b"}}])))
    assert "style" not in _components(_import(re.sub(r'component_type="[^"]*",?\s*', "", code)))[0]


def test_buttons_that_open_a_page_or_change_records():
    project = _project(("p", "P", [
        {"type": "action-button", "attributes": {"id": "go", "button-label": "Next", "data-action-type": "navigate",
                                                 "data-target-screen": "q", "target-screen": "page:q", "data-button-style": "danger"}},
        {"type": "action-button", "attributes": {"id": "new", "button-label": "Add", "data-action-type": "create",
                                                 "data-entity-class": "cls-Library"}},
    ]), ("q", "Q", []))
    for before, after in zip(_components(project), _components(_trip(project)), strict=True):
        assert {k: v for k, v in after["attributes"].items() if k in before["attributes"]} == before["attributes"]


FIELDS = {
    "gui-input-text": {"data-gui-type": "text", "data-gui-component": "gui-input-text", "data-placeholder": "e.g. Dune"},
    "gui-input-number": {"data-gui-type": "number", "data-gui-component": "gui-input-number", "data-min": "1", "data-max": "9.5"},
    "gui-input-slider": {"data-gui-type": "Slider", "data-min": "0", "data-max": "50", "data-step": "5"},
    "gui-input-dropdown": {"data-gui-type": "Dropdown", "data-options": "Low,High"},
    "gui-input-toggle": {"data-gui-type": "Toggle", "data-default-checked": "true"},
    "gui-input-checkbox-group": {"data-gui-type": "CheckboxGroup", "data-options": "a,b"},
    "gui-input-textarea": {"data-gui-type": "TextArea", "data-rows": "9"},
    "gui-input-rating": {"data-gui-type": "Rating", "data-max-stars": "7"},
    "gui-input-file": {"data-gui-type": "File", "data-accept": ".png", "data-multiple": "true"},
    "gui-input-datetime": {"data-gui-type": "datetime-local", "data-gui-component": "gui-input-datetime"},
}


def _form_project():
    fields = [{"type": kind, "attributes": {"id": f"f{i}", "data-label": f"Label {i}", "data-field-name": f"n{i}", **settings}}
              for i, (kind, settings) in enumerate(FIELDS.items())]
    form = {"type": "gui-form", "attributes": {"id": "form", "data-gui-type": "Form", "data-source": "cls-Book",
                                               "data-form-name": "newBook"}, "components": fields}
    return _project(("p", "P", [form]))


def _fields_by_id(project):
    return {c["attributes"]["id"]: c for c in _components(project)[0]["components"] if c.get("attributes", {}).get("id")}


@pytest.mark.parametrize("older_file", [False, True])
def test_form_fields_keep_their_block_and_settings(older_file):
    project = _form_project()
    code = _python(project)
    if older_file:  # exported before the type of a component was written
        code = re.sub(r'component_type="[^"]*",?\s*', "", code)
        assert "component_type" not in code
    imported = _import(code)
    assert _components(imported)[0]["type"] == "gui-form"
    before, after = _fields_by_id(project), _fields_by_id(imported)
    for key, field in before.items():
        # No other setting appears either: not a placeholder from the description, nor an HTML type
        assert after[key]["type"] == field["type"]
        assert after[key]["attributes"] == field["attributes"]
        assert "tagName" not in after[key]


def test_a_plain_input_stays_one():
    field = {"tagName": "input", "attributes": {"id": "i", "type": "email", "name": "mail", "placeholder": "you@example.org"}}
    imported = _components(_trip(_project(("p", "P", [field]))))[0]
    assert (imported.get("type", "input"), imported["tagName"]) == ("input", "input")
    assert {k: v for k, v in imported["attributes"].items() if not k.startswith("data-")} == field["attributes"]


def test_a_metric_card_and_its_aggregation():
    card = {"id": "m", "metric-title": "Top", "data-source": "cls-Book", "data-field": "Book-price", "aggregation": "max"}
    imported = _trip(_project(("p", "P", [{"type": "metric-card", "attributes": card}])))
    attributes = _components(imported)[0]["attributes"]
    assert attributes["data-field"] == _ids(imported, "Book")["price"]
    # The words of the editor's list: "maximum" would show as an empty choice
    assert attributes["aggregation"] == "max"


def test_the_model_wins_over_a_stored_binding():
    card = {"id": "m", "metric-title": "Top", "data-source": "cls-Book", "data-field": "Book-price"}
    code = _python(_project(("p", "P", [{"type": "metric-card", "attributes": card}])))
    imported = _import(code.replace('data_field="price"', 'data_field="version"'))
    assert _components(imported)[0]["attributes"]["data-field"] == _ids(imported, "Book")["version"]


@pytest.mark.parametrize("component, old, new, attribute", [
    ({"type": "gui-input-text", "attributes": {"data-gui-type": "Text", "data-label": "Old"}}, 'label="Old"', 'label="New"', "data-label"),
    ({"type": "gui-input-text", "attributes": {"data-gui-type": "Text", "data-placeholder": "Old"}},
     'placeholder="Old"', 'placeholder="New"', "data-placeholder"),
    ({"type": "gui-alert", "attributes": {"data-gui-type": "Alert", "data-content": "Old"}}, 'content="Old"', 'content="New"', "data-content"),
    ({"type": "gui-alert", "attributes": {"data-gui-type": "Alert", "data-title": "Old", "data-content": "Hi"}},
     'title="Old"', 'title="New"', "data-title"),
    ({"type": "table", "attributes": {"chart-title": "Old", "data-source": "cls-Book"}}, 'title="Old"', 'title="New"', "chart-title"),
    ({"type": "bar-chart", "attributes": {"chart-title": "Old"}}, 'title="Old"', 'title="New"', "chart-title"),
    ({"type": "metric-card", "attributes": {"metric-title": "Old", "data-source": "cls-Book"}},
     'metric_title="Old"', 'metric_title="New"', "metric-title"),
    ({"type": "image", "attributes": {"src": "Old", "alt": "A"}}, 'source="Old"', 'source="New"', "src"),
    ({"type": "image", "attributes": {"src": "a.png", "alt": "Old"}}, 'description="Old"', 'description="New"', "alt"),
    ({"type": "embedded-content", "attributes": {"src": "https://example.org/Old"}},
     'source="https://example.org/Old"', 'source="https://example.org/New"', "src"),
    ({"type": "link", "attributes": {"href": "https://example.org/Old"}, "content": "Go"},
     'url="https://example.org/Old"', 'url="https://example.org/New"', "href"),
    ({"type": "gui-input-slider", "attributes": {"data-gui-type": "Slider", "data-max": "50"}}, "max_value=50.0", "max_value=70.0", "data-max"),
])
def test_a_text_or_address_changed_in_the_file_is_imported(component, old, new, attribute):
    component["attributes"]["id"] = "c"
    code = _python(_project(("p", "P", [component])))
    assert code.count(old) == 1
    before, after = (_components(_import(text))[0]["attributes"] for text in (code, code.replace(old, new)))
    assert before == {**before, **component["attributes"]}
    assert after == {**before, attribute: before[attribute].replace("Old", "New").replace("50", "70")}


@pytest.mark.parametrize("component", [
    {"type": "link", "attributes": {"href": "/"}, "content": "Home"},
    {"type": "link", "attributes": {"href": "#", "data-navigate-to": "q"}, "content": "Other"},
    {"type": "gui-input-text", "attributes": {"data-gui-type": "Text", "data-label": "", "data-field-name": "title"}},
    {"type": "bar-chart", "attributes": {"chart-title": "", "data-source": "cls-Book"}},
    {"type": "metric-card", "attributes": {"metric-title": "", "data-source": "cls-Book"}},
    {"type": "map", "attributes": {"map-title": ""}},
    {"type": "gui-input-slider", "attributes": {"data-gui-type": "Slider", "data-min": "0.50", "data-max": "1e3"}},
])
def test_a_setting_nobody_changed_stays_as_it_is_stored(component):
    component["attributes"]["id"] = "c"
    attributes = _components(_trip(_project(("p", "P", [component]), ("q", "Q", []))))[0]["attributes"]
    assert attributes == {**attributes, **component["attributes"]}


def test_an_alert_with_only_a_text_on_the_canvas_has_no_icon_in_its_message():
    alert = {"type": "gui-alert", "attributes": {"id": "a", "data-gui-type": "Alert"}, "components": [{"components": [
        {"tagName": "span", "type": "text", "components": [{"type": "textnode", "content": "\u2139\ufe0f"}]},
        {"type": "text", "components": [{"type": "textnode", "content": "Closed on Monday"}]}]}]}
    assert _components(_trip(_project(("p", "P", [alert]))))[0]["attributes"]["data-content"] == "Closed on Monday"


@pytest.mark.parametrize("value, written", [(1234567.0, "1234567"), (0.1234567, "0.1234567"), (-3.0, "-3")])
def test_a_number_of_a_hand_written_file_is_not_rounded(value, written):
    slider = {"type": "gui-input-slider", "attributes": {"id": "s", "data-gui-type": "Slider", "data-max": "50"}}
    code = re.sub(r'"data-max": "50",?\s*', "", _python(_project(("p", "P", [slider]))))
    imported = _import(code.replace("max_value=50.0", f"max_value={value}"))
    assert _components(imported)[0]["attributes"]["data-max"] == written


def test_embedded_content():
    embed = {"type": "embedded-content", "attributes": {"id": "e", "src": "https://example.org/", "title": "Tour"}}
    project = _project(("p", "P", [embed]))
    imported = _components(_trip(project))[0]
    assert (imported["type"], imported["tagName"], imported["attributes"]) == ("embedded-content", "iframe", embed["attributes"])
    for app in (_app(project), _app(_trip(project))):
        # Without it the page in the frame, such as a video, cannot fill the screen
        assert re.search(r"<iframe [^>]*allowFullScreen", app["pages/P.tsx"])


# --- styles --------------------------------------------------------------------------------------------------

STYLE = {
    "display": "flex", "flex-direction": "column", "justify-content": "space-between", "align-items": "center", "gap": "8px",
    "flex": "1", "overflow": "auto", "width": "50%", "min-width": "100px", "max-width": "900px", "min-height": "40px",
    "padding": "4px", "padding-left": "12px", "margin": "0 auto", "margin-bottom": "20px",
    "font-family": "Georgia, serif", "font-size": "14px", "font-weight": "700", "letter-spacing": "0.05em", "text-transform": "uppercase",
    "line-height": "1.4", "text-align": "right", "color": "#112233", "background-color": "#ffffff",
    "border": "1px solid #ccc", "border-radius": "12px", "border-bottom": "2px solid red", "box-shadow": "0 1px 4px rgba(0,0,0,0.1)",
    "opacity": "0.8", "position": "relative", "top": "3px", "z-index": "0",
    "border-top-left-radius": "0", "object-fit": "cover", "aspect-ratio": "16 / 9", "row-gap": "4px", "column-gap": "6px",
    "float": "left", "outline": "1px dotted red", "grid-column": "span 2", "vertical-align": "middle",
}


def _styled(style):
    return _project(("p", "P", [{"tagName": "section", "attributes": {"id": "s"}, "components": []}]),
                    styles=[{"selectors": ["#s"], "style": style}])


def test_a_style_keeps_every_property():
    imported = _components(_trip(_styled(STYLE)))[0]["style"]
    assert imported == STYLE
    # A shorthand after its long form would undo it
    names = list(imported)
    assert names.index("padding") < names.index("padding-left") and names.index("border") < names.index("border-bottom")


@pytest.mark.parametrize("value", ["linear-gradient(90deg, #2563eb 0%, #1e40af 100%)", "url(paper.png)", "none"])
def test_a_background_that_is_no_color(value):
    assert _components(_trip(_styled({"background": value})))[0]["style"] == {"background": value}


# --- pages ---------------------------------------------------------------------------------------------------

def test_pages_keep_their_order_and_the_first_one_opens_first():
    names = ["zebra", "book", "author", *(f"page_{i}" for i in range(12))]
    project = _project(*((name, name, []) for name in names))
    router = _app(project)["App.tsx"]
    for _ in range(2):
        project = _trip(project)
        assert [page["id"] for page in _gui(project)["pages"]] == names
        assert [page["id"] for page in _gui(project)["pages"] if page.get("is_main_page")] == ["zebra"]
    assert _app(project)["App.tsx"] == router


def test_pages_of_an_older_file_start_with_the_main_page():
    code = _python(_project(*((name, name, []) for name in ("zebra", "book", "author"))))
    pages = _gui(_import(re.sub(r", display_order=\d+(?=\)\n)", "", code)))["pages"]
    assert pages[0]["id"] == "zebra"


def test_a_screen_has_a_timestamp():
    screen = Screen("a", "b", set())
    assert screen.visibility == "public"
    assert not isinstance(screen.timestamp, str)


def test_enumeration_values_keep_their_order():
    nodes = _trip(_project(("p", "P", [])))["diagrams"]["ClassDiagram"][0]["model"]["nodes"]
    level = next(node["data"] for node in nodes if node["data"]["name"] == "Level")
    assert [row["name"] for row in level["attributes"]] == ["Low", "Medium", "High"]


def test_a_gui_refers_to_its_own_class_diagram():
    """With two class diagrams the file has domain_model_1 and domain_model_2, and the GUI says which."""
    project = _project(("p", "P", [{"type": "table", "attributes": {"id": "t", "data-source": "cls-Book"}}]))
    books, = project["diagrams"]["ClassDiagram"]
    other = {"id": "other", "title": "Other", "model": {**books["model"], "nodes": [_class("Room", [("area", "int")])], "edges": []}}
    project["diagrams"]["ClassDiagram"] = [other, books]
    project["diagrams"]["GUINoCodeDiagram"][0]["references"] = {"ClassDiagram": "cd"}
    for _ in range(2):
        project = _trip(project)
        gui = project["diagrams"]["GUINoCodeDiagram"][0]
        assert gui["references"]["ClassDiagram"] == "cd"
        assert _components(project)[0]["attributes"]["data-source"] == "cls-Book"
        table = next(e for m in _model(project).models if isinstance(m, GUIModel) for module in m.modules
                     for s in module.screens for e in s.view_elements)
        assert table.data_binding.domain_concept.name == "Book"


def _anchor(text, **attributes):
    return {"tagName": "a", "attributes": {"id": f"to-{text}", **attributes}, "components": [{"type": "textnode", "content": text}]}


def _every_setting_project():
    """One page with components of each kind, and the page of one library, each with settings of its own."""
    shop = [
        {"tagName": "nav", "attributes": {"id": "bar"}, "components": [_anchor("Shop", href="/shop"), _anchor("Library", href="/lib")]},
        {"type": "menu", "tagName": "nav", "attributes": {"id": "menu"}, "components": [
            _anchor("Zoo", href="https://example.org/zoo"), _anchor("Shop", href="/shop")]},
        {"tagName": "a", "attributes": {"id": "cover", "href": "/lib"}, "components": [
            {"type": "image", "attributes": {"id": "img", "src": "https://example.org/a.png", "alt": "A cover"}}]},
        {"tagName": "div", "attributes": {"id": "mixed"}, "components": [
            {"type": "textnode", "content": "Read "}, {"tagName": "b", "type": "text", "attributes": {"id": "bold"},
                                                      "components": [{"type": "textnode", "content": "this"}]},
            {"type": "textnode", "content": " first"}]},
        {"type": "action-button", "attributes": {"id": "out", "button-label": "Help", "data-action-type": "navigate",
                                                 "target-screen": "custom", "target-url": "https://example.org/help"}},
        {"type": "table", "attributes": {
            "id": "books", "chart-title": "", "data-source": "cls-Book", "sort-field": "price", "sort-direction": "desc",
            "searchable": "false", "filter": "price > 3", "columns": [
                {"field": "price", "fieldId": "Book-price", "label": "Price", "columnType": "field", "format": "currency"},
                {"label": "Half", "columnType": "expression", "expression": "price / 2"}]}},
        {"type": "card-list", "attributes": {
            "id": "cards", "data-source": "cls-Library", "title-field": "name", "layout": "list", "row-screen": "page:lib"}},
        {"type": "pie-chart", "attributes": {"id": "pie", "chart-title": "Levels", "series": json.dumps([
            {"name": "s", "label": "Books", "color": "#111111", "palette": ["#111111", "#222222"],
             "data-source": "cls-Book", "label-field": "Book-level"}])}},
        {"type": "line-chart", "attributes": {"id": "line", "chart-title": "Prices", "series": json.dumps([
            {"name": "s", "label": "Price", "color": "#111111", "data-source": "cls-Book", "label-field": "Book-title",
             "data-field": "Book-price", "aggregation": "avg", "group-by": "month"}])}},
        {"type": "metric-card", "attributes": {"id": "metric", "metric-title": "Total", "data-source": "cls-Book",
                                               "data-field": "Book-price", "aggregation": "sum", "format": "currency"}},
        {"type": "map", "attributes": {"id": "map", "map-title": "Where", "map-zoom": 5, "fit-to-data": True}},
    ]
    library = [
        {"type": "record-details", "attributes": {"id": "details", "data-source": "cls-Library"}},
        {"type": "table", "attributes": {"id": "own", "data-source": "cls-Book", "context-end": "books"}},
        {"type": "gui-form", "tagName": "form", "attributes": {
            "id": "edit", "data-gui-type": "Form", "data-source": "cls-Library", "data-mode": "edit",
            "data-success-message": "Saved", "data-submit-label": "Keep"}, "components": [
                {"tagName": "h3", "type": "text", "attributes": {"id": "head"}, "components": [{"type": "textnode", "content": "Edit"}]},
                {"type": "gui-input-textarea", "tagName": "div", "attributes": {
                    "id": "name", "data-gui-type": "TextArea", "data-field-name": "name", "data-label": "Name", "data-rows": "4"}}]},
    ]
    project = _project(("shop", "Shop", shop), ("lib", "Lib", library), styles=[
        {"selectors": ["#mixed"], "style": {"display": "inline-grid", "justify-items": "end", "clip-path": "circle(40%)",
                                            "text-align": "justify", "border-top": "1px solid red"}},
        {"selectors": ["#img"], "style": {"object-fit": "cover", "width": "20%"}},
        {"selectors": ["#img"], "style": {"width": "90%"}, "mediaText": "(max-width: 600px)", "atRuleType": "media"},
    ])
    _gui(project)["pages"][1]["record_class"] = "cls-Library"
    project["diagrams"]["ClassDiagram"][0]["model"]["edges"].reverse()  # as the file writes them: by name
    return project


def test_an_app_made_after_a_python_export_is_the_same_app():
    project = _every_setting_project()
    before = _app(project)
    imported = _trip(project)
    after = _app(imported)

    ids = {f'"{old}"': f'"{_ids(imported, cls)[name]}"' for cls in ("Book", "Library") for name, old in _ids(project, cls).items()}
    for name, text in before.items():
        for old, new in ids.items():
            text = text.replace(old, new)
        assert after[name].splitlines() == text.splitlines(), name
    assert _python(imported).count("other_css=") == _python(project).count("other_css=") > 0


def test_a_button_of_a_hand_written_model_keeps_its_web_address():
    help_button = Button("help", "", "Help", ButtonType.TextButton, ButtonActionType.Navigate,
                         target_url="https://example.org/help")
    screen = Screen("shop", "Shop", {help_button}, is_main_page=True)
    path = os.path.join(tempfile.mkdtemp(), "gui.py")
    gui_model_to_code(GUIModel("Gui", "pkg", "1", "1", {Module("main", {screen})}, ""), path)
    with open(path, encoding="utf-8") as handle:
        button = gui_buml_to_json(handle.read())["pages"][0]["frames"][0]["component"]["components"][0]
    assert button["attributes"]["target-screen"] == "custom"
    assert button["attributes"]["target-url"] == "https://example.org/help"


def test_a_hand_written_text_and_table_are_the_same_after_every_trip():
    """The second trip gave a text the tag "div" and both an empty style."""
    screen = Screen("shop", "Shop", {Text("title", content="Shop"), Table("books", title="Books")},
                    is_main_page=True)
    path = os.path.join(tempfile.mkdtemp(), "gui.py")
    gui_model_to_code(GUIModel("Gui", "pkg", "1", "1", {Module("main", {screen})}, ""), path)
    with open(path, encoding="utf-8") as handle:
        first = gui_buml_to_json(handle.read())
    project = _project()
    project["diagrams"]["GUINoCodeDiagram"][0]["model"] = first

    def looks(model):
        parts = model["pages"][0]["frames"][0]["component"]["components"]
        return {part["type"]: (part.get("tagName"), part.get("style")) for part in parts}

    assert looks(_gui(_trip(project))) == looks(first)
