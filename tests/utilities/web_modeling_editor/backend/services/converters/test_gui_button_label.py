"""A button's label is read once, as GrapesJS renders it (#821).

An AI-designed button keeps its label in ``content``; when the GUI tab opens, the editor
adds a textnode child with the same label and leaves ``content`` in place. GrapesJS shows
``content`` only when a component has no children, so the label appears once on the canvas
and must appear once in the generated app too. The action button's canvas view draws its
``button-label`` trait, so that trait is the label when it is set.
"""

from besser.BUML.metamodel.gui import Button, Text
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


def _elements(components, kind):
    gui_json = {
        "title": "Library", "styles": [],
        "pages": [{"id": "home", "name": "Home", "frames": [{"component": {
            "type": "wrapper", "components": components,
        }}]}],
    }
    gui_model = process_gui_diagram(gui_json, {}, None)
    screen = next(iter(next(iter(gui_model.modules)).screens))
    stack, found = list(screen.view_elements), []
    while stack:
        element = stack.pop()
        if isinstance(element, kind):
            found.append(element)
        stack.extend(getattr(element, "view_elements", ()) or ())
    return found


def test_button_with_content_and_textnode_has_its_label_once():
    assert [b.label for b in _elements([SAVED_AI_BUTTON], Button)] == ["Add book"]


def test_the_button_label_trait_is_the_label():
    # The canvas draws the trait (registerButtonComponent's onRender), not a stale child textnode.
    button = {
        "type": "action-button",
        "button-label": "Save order",
        "components": [{"type": "textnode", "content": "Button"}],
    }

    assert [b.label for b in _elements([button], Button)] == ["Save order"]


def test_content_is_used_when_there_are_no_children():
    assert extract_text_content({"type": "text", "content": "Hello"}) == "Hello"


def test_children_text_is_used_when_content_is_also_set():
    component = {
        "type": "link",
        "content": "Home",
        "components": [{"type": "textnode", "content": "Home"}],
    }
    assert extract_text_content(component) == "Home"


def test_a_text_element_with_content_and_textnode_has_its_text_once():
    text = {
        "type": "text", "tagName": "p", "content": "Welcome back",
        "components": [{"type": "textnode", "content": "Welcome back"}],
    }

    assert [t.content for t in _elements([text], Text)] == ["Welcome back"]
