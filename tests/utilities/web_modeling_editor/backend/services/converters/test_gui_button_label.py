"""A button's label is read once, as GrapesJS renders it (#821).

An AI-designed button keeps its label in ``content``; when the GUI tab opens, the editor
adds a textnode child with the same label and leaves ``content`` in place. GrapesJS shows
``content`` only when a component has no children, so the label appears once on the canvas
and must appear once in the generated app too.
"""

from besser.BUML.metamodel.gui import Button
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.gui_processors import (
    process_gui_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.gui_processors.utils import (
    extract_text_content,
)

# The shape the editor saves for an Experimental AI design button (probe on editor develop 010fcc2a).
SAVED_AI_BUTTON = {
    "type": "action-button",
    "content": "Add book",
    "classes": ["ds-btn"],
    "attributes": {"id": "add-book", "type": "button", "data-button-label": "Add book"},
    "button-label": "Add book",
    "components": [{"type": "textnode", "content": "Add book"}],
}


def _button_labels(component):
    gui_json = {
        "title": "Library", "styles": [],
        "pages": [{"id": "home", "name": "Home", "frames": [{"component": {
            "type": "wrapper", "components": [component],
        }}]}],
    }
    gui_model = process_gui_diagram(gui_json, {}, None)
    screen = next(iter(next(iter(gui_model.modules)).screens))
    return [element.label for element in screen.view_elements if isinstance(element, Button)]


def test_button_with_content_and_textnode_has_its_label_once():
    assert _button_labels(SAVED_AI_BUTTON) == ["Add book"]


def test_content_is_used_when_there_are_no_children():
    assert extract_text_content({"type": "text", "content": "Hello"}) == "Hello"


def test_children_text_is_used_when_content_is_also_set():
    component = {
        "type": "link",
        "content": "Home",
        "components": [{"type": "textnode", "content": "Home"}],
    }
    assert extract_text_content(component) == "Home"
