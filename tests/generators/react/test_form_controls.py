"""An input of a bound form that names no control gets the one of its attribute.

A form written as ``<input name="seats">`` (what the assistant's rule asks for: a name and a label) became a
text box for every attribute, although the form knew each type: no number field, no date picker, no tick box,
no list of an enumeration's values.
"""
import os

import pytest

from besser.generators.react import ReactGenerator
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram,
    process_gui_diagram,
)
from tests.generators.react.conftest import GeneratedApp, class_diagram, gui_json, jsx_tag

ATTRIBUTES = [("title", "str"), ("day", "date"), ("at", "datetime"), ("start", "time"), ("seats", "int"),
              ("price", "float"), ("open", "bool"), ("level", "Level")]


def _input(name, **attributes):
    return {"tagName": "input", "type": "input", "attributes": {"name": name, "id": f"in-{name}", **attributes}}


def _page(tmp_path, inputs, literals=("EASY", "HARD")):
    classes = class_diagram({"Event": ATTRIBUTES})
    classes["nodes"].append({
        "id": "enum-Level", "type": "class", "position": {"x": 400, "y": 0}, "width": 200, "height": 120,
        "data": {"name": "Level", "stereotype": "Enumeration", "methods": [],
                 "attributes": [{"id": f"lit-{name}", "name": name} for name in literals]}})
    form = {"type": "gui-form", "tagName": "form",
            "attributes": {"id": "event-form", "data-gui-type": "Form", "data-source": "cls-Event"},
            "components": [*inputs, {"tagName": "button", "attributes": {"type": "submit"},
                                     "components": [{"type": "textnode", "content": "Save"}]}]}
    project_gui = gui_json({"Events": [form]})
    domain = process_class_diagram({"title": "Domain", "model": classes})
    gui_model = process_gui_diagram(project_gui, classes, domain)
    ReactGenerator(model=domain, gui_model=gui_model, output_dir=str(tmp_path)).generate()
    return GeneratedApp(gui_model, os.path.join(str(tmp_path), "src")).page("Events")


def test_an_input_without_a_type_gets_the_control_of_its_attribute(tmp_path):
    page = _page(tmp_path, [_input(name) for name, _ in ATTRIBUTES])

    def control(name):
        return jsx_tag(page, "input", f'id="in-{name}"')

    assert 'type="text"' in control("title")
    assert 'type="date"' in control("day") and 'type="datetime-local"' in control("at")
    assert 'type="time"' in control("start")
    assert 'type="number"' in control("seats") and 'type="number"' in control("price")
    assert 'step="any"' in control("price") and "step" not in control("seats")  # 2.5 is a price, not a number of seats
    assert 'type="checkbox"' in control("open")
    level = page[page.index('<select id="in-level"'):]
    level = level[:level.index("</select>")]
    assert 'value="EASY"' in level and 'value="HARD"' in level


@pytest.mark.parametrize("control", ["select", "radio"])
def test_an_attribute_without_a_default_chooses_no_option_named_none(tmp_path, control):
    page = _page(tmp_path, [_input("level", **({"type": "radio"} if control == "radio" else {}))], ("None", "Low"))

    assert 'value="None"' in page
    assert 'defaultValue="None"' not in page and "defaultChecked" not in page


def test_an_input_that_names_its_control_keeps_it(tmp_path):
    """A designer who wants a free text box for a number says so, and the editor's own blocks name theirs."""
    page = _page(tmp_path, [_input("title"), _input("seats", type="text"), _input("price", type="range"),
                            _input("day", **{"data-gui-type": "Text"})])

    assert 'type="text"' in jsx_tag(page, "input", 'id="in-seats"')
    assert 'type="range"' in jsx_tag(page, "input", 'id="in-price"')
    assert 'type="text"' in jsx_tag(page, "input", 'id="in-day"')


@pytest.mark.parametrize("required", [{"required": ""}, {"required": True}, {"required": "true"},
                                      {"data-required": "true"}])
def test_a_yes_or_no_field_that_became_a_tick_box_can_be_saved_as_no(tmp_path, required):
    """``<input name="open" required>`` of a yes/no attribute became a required tick box: a browser refuses
    the form until it is ticked, so no record could be saved as "no"."""
    page = _page(tmp_path, [_input("title"), _input("open", **required), _input("seats", **required)])

    box = jsx_tag(page, "input", 'id="in-open"')
    assert 'type="checkbox"' in box and "required" not in box
    assert "required" in jsx_tag(page, "input", 'id="in-seats"')  # a number is still demanded


def test_a_tick_box_that_was_asked_for_keeps_required(tmp_path):
    """``<input type="checkbox" required>`` is a box that must be ticked, such as a consent."""
    page = _page(tmp_path, [_input("title"), _input("open", type="checkbox", required="")])

    assert "required" in jsx_tag(page, "input", 'id="in-open"')
