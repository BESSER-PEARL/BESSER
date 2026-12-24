"""Editor text is HTML; the generated app shows a text element's content as a plain string.

Personalization stores summaries as ``<strong>…</strong><br/>…`` and rewritten text escaped
(``Fish &amp; chips``). Converting the GUI to B-UML turns that into the text a reader sees.
"""

import pytest

from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.gui_processors import (
    process_gui_diagram,
)


def _text_of(content):
    gui_json = {
        "title": "Shop", "styles": [],
        "pages": [{"id": "home", "name": "Home", "frames": [{"component": {"type": "wrapper", "components": [
            {"type": "text", "tagName": "p", "attributes": {"id": "t"}, "content": content},
        ]}}]}],
    }
    gui_model = process_gui_diagram(gui_json, {}, None)
    screen = next(iter(next(iter(gui_model.modules)).screens))
    return next(element.content for element in screen.view_elements if element.name == "t")


@pytest.mark.parametrize("stored, shown", [
    ("<strong>Summary</strong><br/>Fish &amp; chips", "Summary\nFish & chips"),
    ("Tom &amp; Jerry &lt;3", "Tom & Jerry <3"),
    ("Plain text stays as it is", "Plain text stays as it is"),
    ("Hello {{ name }}", "Hello {{ name }}"),
])
def test_text_content_is_plain_text_in_the_model(stored, shown):
    assert _text_of(stored) == shown
