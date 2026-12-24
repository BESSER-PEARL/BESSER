"""Editor text is HTML; the generated app shows a text element's content as a plain string.

Personalization stores summaries as ``<strong>…</strong><br/>…`` and rewritten text escaped
(``Fish &amp; chips``). Converting the GUI to B-UML turns that into the text a reader sees.
"""

import pytest

from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.gui_processors import (
    process_gui_diagram,
)


def _element(content):
    return _component({"type": "text", "tagName": "p", "attributes": {"id": "t"}, "content": content})


def _component(component):
    gui_json = {
        "title": "Shop", "styles": [],
        "pages": [{"id": "home", "name": "Home", "frames": [{"component": {"type": "wrapper", "components": [
            component,
        ]}}]}],
    }
    gui_model = process_gui_diagram(gui_json, {}, None)
    screen = next(iter(next(iter(gui_model.modules)).screens))
    return next(element for element in screen.view_elements if element.name == "t")


@pytest.mark.parametrize("stored, shown", [
    ("Summary<br/>Fish &amp; chips", "Summary\nFish & chips"),
    ("A line of\n    the source", "A line of the source"),
    ("Two  spaces  <br/>  Fish ", "Two spaces\nFish"),
    (" <br/> Summary <br/> \n <br/> Fish <br/> ", "Summary\n\nFish"),
    ("Summary &#32;&#10;&#32; Fish", "Summary\nFish"),
    ("Summary&nbsp;<br/>&nbsp;Fish", "Summary\u00a0\n\u00a0Fish"),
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


@pytest.mark.parametrize("written", ["Use the <title> tag", "a <b>5</b>  c", "1 < 2 & 3", "/list?x=1&copy=2&region=eu"])
@pytest.mark.parametrize("tag", ["p", "h2", "td", "li", "a", "button"])
def test_a_text_node_shows_what_it_holds(tag, written):
    """A text node holds text: only the ``content`` of an element is HTML."""
    element = _component({"tagName": tag, "attributes": {"id": "t"},
                          "components": [{"type": "textnode", "content": written}]})

    assert (element.label if tag in ("a", "button") else element.content) == " ".join(written.split())


def test_escaped_markup_beside_a_bold_word_is_text():
    element = _element("1 < 2 &lt;iframe src=x&gt;&lt;/iframe&gt; <b>real</b>")

    parts = sorted(element.view_elements, key=lambda part: part.display_order)
    assert [(part.tag_name, part.content.strip()) for part in parts] == [("#text", "1 < 2 <iframe src=x></iframe>"), ("b", "real")]
