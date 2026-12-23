"""Editor text is HTML; the generated app shows a text element's content as a plain string.

Personalization stores summaries as ``<strong>…</strong><br/>…`` and rewritten text escaped
(``Fish &amp; chips``). Converting the GUI to B-UML turns that into the text a reader sees.
"""

import pytest

from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.gui_processors import (
    process_gui_diagram,
)


def _element(content):
    gui_json = {
        "title": "Shop", "styles": [],
        "pages": [{"id": "home", "name": "Home", "frames": [{"component": {"type": "wrapper", "components": [
            {"type": "text", "tagName": "p", "attributes": {"id": "t"}, "content": content},
        ]}}]}],
    }
    gui_model = process_gui_diagram(gui_json, {}, None)
    screen = next(iter(next(iter(gui_model.modules)).screens))
    return next(element for element in screen.view_elements if element.name == "t")


@pytest.mark.parametrize("stored, shown", [
    ("Summary<br/>Fish &amp; chips", "Summary\nFish & chips"),
    ("A line of\n    the source", "A line of the source"),
    ("Tom &amp; Jerry &lt;3", "Tom & Jerry <3"),
    ("Plain text stays as it is", "Plain text stays as it is"),
    ("Hello {{ name }}", "Hello {{ name }}"),
])
def test_text_content_is_plain_text_in_the_model(stored, shown):
    assert _element(stored).content == shown


def test_a_text_with_bold_words_is_a_container_of_its_parts():
    element = _element("<strong>Summary</strong><br/>Fish &amp; chips")

    assert element.tag_name == "p"
    parts = sorted(element.view_elements, key=lambda part: part.display_order)
    assert [(part.tag_name, part.content) for part in parts] == [
        ("strong", "Summary"), ("#text", "\n"), ("#text", "Fish & chips")]
