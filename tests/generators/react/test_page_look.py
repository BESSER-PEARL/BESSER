"""The look of what stands on a page by itself: inputs outside a form, buttons side by side, blocks without content."""
import logging

import pytest

from tests.generators.react.conftest import jsx_tag


def _input(kind, gui_type, drawn_label, **attributes):
    return {"type": f"gui-input-{kind}", "classes": ["gui-input-field", "ds-field"],
            "attributes": {"id": "i1", "data-gui-type": gui_type, "data-gui-component": f"gui-input-{kind}",
                           "data-label": "", **attributes},
            "components": [{"type": "label", "classes": ["ds-label"],
                            "components": [{"type": "textnode", "content": drawn_label}]}]}


@pytest.fixture
def page(build_app):
    return lambda *components: build_app({"Book": [("title", "str")]}, {"Books": list(components)}).page("Books")


@pytest.mark.parametrize("kind, gui_type, drawn, label", [
    ("text", "text", "Text", "Text"),
    ("dropdown", "Dropdown", "Dropdown", "Choice"),
    ("dropdown", "Dropdown", "Choice", "Choice"),
    ("toggle", "Toggle", "Yes or no", "Yes or no"),
    ("text", "text", "Your name", "Your name"),
])
def test_an_input_outside_a_form_has_its_label(page, kind, gui_type, drawn, label):
    source = page(_input(kind, gui_type, drawn))
    assert f'className="bsr-label ds-label">{{"{label}"}}</label>' in source


def test_an_input_outside_a_form_looks_as_on_the_canvas(page):
    # The box of the block, not the control, has the classes and the id of the block.
    source = page(_input("text", "text", "Text"))
    assert '<div id="i1" className="gui-input-field ds-field">' in source
    control = jsx_tag(source, "input")
    assert 'className="bsr-control ds-input"' in control
    label = jsx_tag(source, "label")
    assert control.split('id="')[1].split('"')[0] == label.split('htmlFor="')[1].split('"')[0]


@pytest.mark.parametrize("kind, gui_type", [("radio", "RadioGroup"), ("dropdown", "Dropdown")])
def test_a_choice_without_choices_shows_those_of_the_canvas(page, kind, gui_type):
    # A radio group was an empty box: nothing of it was visible.
    source = page(_input(kind, gui_type, "Choice"))
    assert '"Option 1"' in source and '"Option 2"' in source


def test_a_plain_input_stays_as_it_is_designed(page):
    source = page({"tagName": "input", "classes": ["ds-input"], "attributes": {"id": "i1", "type": "text"}})
    assert 'className="ds-input"' in jsx_tag(source, "input") and "<label" not in source


def test_buttons_and_blocks_next_to_each_other_have_a_gap(build_app):
    styles = build_app({"Book": [("title", "str")]}, {"Books": []}).file("index.css")
    buttons = ":is(.action-button-component, .method-button, .ds-btn, a)"
    assert f"{buttons}:has(+ {buttons}) {{" in styles
    assert "> :not(.screen-back) + * {" in styles


def test_embedded_content_without_an_address_leaves_no_empty_frame(page, caplog):
    # A browser gives it 300 x 150 pixels.
    def embed(**attributes):
        return page({"tagName": "iframe", "type": "iframe", "attributes": {"id": "i1", **attributes}})

    with caplog.at_level(logging.WARNING):
        assert "<iframe" not in embed()
    assert "no address of a web page" in caplog.text
    assert "<iframe" in embed(src="https://example.org")


@pytest.mark.parametrize("address, shown", [
    ("https://example.org/a?b=1", True), ("//example.org/a", True), ("/files/a.html", True),
    ("javascript:alert(1)", False), (" java\nscript:alert(1)", False), ("data:text/html,<b>x</b>", False),
])
def test_embedded_content_shows_a_page_of_the_web_or_the_app_only(page, caplog, address, shown):
    with caplog.at_level(logging.WARNING):
        source = page({"tagName": "iframe", "type": "embedded-content", "attributes": {"id": "i1", "src": address}})
    assert ("<iframe" in source) is shown
    assert ("no address of a web page" in caplog.text) is not shown


def test_embedded_content_has_one_title_and_no_document_of_its_own(page):
    """A title of its own was a second ``title`` prop, which stops the build; ``srcdoc`` wins over the address."""
    source = page({"tagName": "iframe", "type": "embedded-content", "attributes": {
        "id": "i1", "src": "https://example.org", "title": "Our film", "srcdoc": "<script>alert(1)</script>", "loading": "lazy"}})
    frame = jsx_tag(source, "iframe")
    assert frame.count("title") == 1 and 'title="Our film"' in frame.replace("{", "").replace("}", "")
    assert "srcdoc" not in frame.lower() and "lazy" in frame


@pytest.mark.parametrize("source, warned", [({"data-source": "cls-Book"}, False), ({}, True)])
def test_a_list_warns_only_without_a_class(page, caplog, source, warned):
    with caplog.at_level(logging.WARNING):
        page({"type": "data-list", "tagName": "ul", "attributes": {"id": "l1", **source}})
    assert ("not connected to a class" in caplog.text) is warned


@pytest.mark.parametrize("height, kept", [("400px", False), ("500px", True)])
def test_a_table_is_as_high_as_its_rows(build_app, height, kept):
    # 400px was the default of the editor: empty space below a few rows.
    app = build_app({"Book": [("title", "str")]}, {"Books": [
        {"type": "table", "attributes": {"id": "t1"}, "style": {"width": "100%", "min-height": height}}]})
    assert (height in jsx_tag(app.page("Books"), "TableBlock")) is kept


@pytest.mark.parametrize("text", ["Start building this page.", "Commencez à construire cette page."])
def test_the_starter_text_of_a_new_page_is_not_in_the_app(page, text):
    # Projects made while the editor still wrote it keep it.
    def paragraph(content):
        return {"tagName": "p", "type": "text", "components": [{"type": "textnode", "content": content}]}

    source = page({"tagName": "main", "components": [paragraph(text), paragraph("Our books")]})
    assert text not in source and "Our books" in source
