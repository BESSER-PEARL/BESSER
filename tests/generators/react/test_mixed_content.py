"""Text, links and images beside each other are generated as they are drawn in the editor.

Only text-only elements had their text generated: bold words and links inside a paragraph were flattened
to plain text, the text beside another element disappeared, and an image inside a link was replaced by
the link's id.
"""
import re

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel
from besser.generators.react import ReactGenerator
from besser.utilities.buml_code_builder.gui_model_builder import gui_model_to_code
from besser.utilities.web_modeling_editor.backend.services.converters import process_gui_diagram
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.gui_diagram_converter import (
    gui_buml_to_json,
)

CLASSES = {"Order": [("reference", "str")]}


def _t(text):
    return {"type": "textnode", "content": text}


def _el(tag, *children, element_id=None, **component):
    node = {"tagName": tag, "components": [_t(c) if isinstance(c, str) else c for c in children], **component}
    if element_id:
        node["attributes"] = {"id": element_id, **node.get("attributes", {})}
    return node


def _html(page, element_id):
    """The element of a page as compact markup: ids, spreads and line indents left out."""
    body = page[re.search(rf'<\w+ id="{element_id}"', page).start():]
    body = re.sub(r"\n\s*", "", body)
    body = re.sub(r' (id|onClick)=("[^"]*"|\{\(e\).*?\}\}|\{onPlainClick\(.*?\)\)\})', "", body)
    tag = re.match(r"<(\w+)", body)[1]
    return body[:body.index(f"</{tag}>") + len(tag) + 3]


def _again(gui_model, tmp_path):
    """The page Home, generated from the model exported as Python code, imported and read back."""
    code_path = tmp_path / "gui.py"
    gui_model_to_code(gui_model, str(code_path))
    gui_model = process_gui_diagram(gui_buml_to_json(code_path.read_text(encoding="utf-8")), {}, None)
    ReactGenerator(model=DomainModel(name="Domain", types={Class(name="Order")}), gui_model=gui_model,
                   output_dir=str(tmp_path / "again")).generate()
    return (tmp_path / "again" / "src" / "pages" / "Home.tsx").read_text(encoding="utf-8")


SENTENCE = ('<p>{"Read our "}<b>{"best"}</b>{" books and the "}<a href="/about">{"about page"}</a>'
            '{" today"}<br />{"Bye"}</p>')
MIXED = [
    # As components, the way the editor saves it
    (_el("p", "Read our ", _el("b", "best"), " books and the ", _el("a", "about page", attributes={"href": "/about"}),
         " today", {"tagName": "br"}, "Bye", element_id="mix", type="text"), SENTENCE),
    # As HTML, before the editor saved it again
    ({"type": "text", "tagName": "p", "attributes": {"id": "mix"},
      "content": 'Read our <b>best</b> books and the <a href="/about">about page</a> today<br>Bye'}, SENTENCE),
    (_el("h1", "Every ridge, ", _el("span", "offline", classes=["amber"]), ".", element_id="mix"),
     '<h1>{"Every ridge, "}<span className="amber">{"offline"}</span>{"."}</h1>'),
    (_el("li", _el("strong", "Free returns"), " within 30 days", element_id="mix"),
     '<li><strong>{"Free returns"}</strong>{" within 30 days"}</li>'),
    (_el("div", "\n   ", _el("svg", _el("path"), type="svg"), "\n  Ships tomorrow", element_id="mix"),
     '<div><svg><path /></svg>{" Ships tomorrow"}</div>'),
    (_el("p", _el("b", "a"), " ", _el("i", "b"), element_id="mix"), '<p><b>{"a"}</b>{" "}<i>{"b"}</i></p>'),
]


@pytest.mark.parametrize("component, expected", MIXED)
def test_text_beside_other_elements_is_kept_in_place(build_app, tmp_path, component, expected):
    app = build_app(CLASSES, {"Home": [component], "About": []})

    assert _html(app.page("Home"), "mix") == expected
    assert _html(_again(app.gui_model, tmp_path), "mix") == expected


def test_a_space_between_a_link_and_a_button_is_kept(build_app, tmp_path):
    button = {"type": "action-button", "attributes": {"id": "go", "button-label": "Go"}}
    app = build_app(CLASSES, {"Home": [_el("div", _el("a", "About", attributes={"href": "/about"}), " ", button,
                                           " ", _el("p", "Block"), element_id="row")], "About": []})
    for page in (app.page("Home"), _again(app.gui_model, tmp_path)):
        assert re.search(r'</a>\s*\{" "\}\s*<button', page)
        assert page.count('{" "}') == 1


def test_a_line_break_is_drawn(build_app):
    app = build_app(CLASSES, {"Home": [_el("p", "One", {"tagName": "br"}, "Two", element_id="lines")]})
    assert '<p id="lines">{"One"}<br />{"Two"}</p>' in app.page("Home")


def test_white_space_between_blocks_and_placeholders_stay_out(build_app):
    app = build_app(CLASSES, {"Home": [
        _el("div", "\n  ", _el("p", "Inside"), "&nbsp;", "{{ user.name }}", element_id="box"),
        _el("table", "stray", _el("tr", " ", _el("td", "A")), element_id="grid"),
    ]})
    assert _html(app.page("Home"), "box") == '<div><p>{"Inside"}</p></div>'
    assert _html(app.page("Home"), "grid") == '<table><tr><td>{"A"}</td></tr></table>'


def test_the_text_around_an_input_stays_its_label(build_app):
    app = build_app(CLASSES, {"Home": [_el("label", "Name ", _el("input", element_id="field"), element_id="around")]})
    assert app.page("Home").count('{"Name"}') == 1


def test_a_table_keeps_its_tags(build_app):
    app = build_app(CLASSES, {"Home": [_el(
        "table",
        _el("caption", "Prices"),
        _el("thead", _el("tr", _el("th", "Size"), _el("th", _el("b", "Price")))),
        _el("tbody", _el("tr", _el("td", "Both", attributes={"colspan": "2", "rowspan": 3, "headers": "h"}))),
        element_id="prices")]})
    page = app.page("Home")

    assert _html(page, "prices") == (
        '<table><caption>{"Prices"}</caption><thead><tr><th>{"Size"}</th><th><b>{"Price"}</b></th></tr></thead>'
        '<tbody><tr><td {...{"headers": "h", "colSpan": 2, "rowSpan": 3}}>{"Both"}</td></tr></tbody></table>')


@pytest.mark.parametrize("tag", ["blockquote", "figure", "fieldset", "details", "dl", "h2", "p"])
def test_an_element_with_children_keeps_its_tag(build_app, tag):
    app = build_app(CLASSES, {"Home": [_el(tag, _el("span", "In"), _el("hr"), element_id="outer")]})
    assert _html(app.page("Home"), "outer") == f'<{tag}><span>{{"In"}}</span><hr /></{tag}>'


# ---------------------------------------------------------------- links

def _image(src="/logo.png"):
    return {"type": "image", "tagName": "img", "attributes": {"src": src, "alt": "Logo"}}


def test_an_image_or_icon_in_a_link_is_drawn(build_app, tmp_path, jsx):
    app = build_app(CLASSES, {"Home": [
        _el("a", _image(), element_id="logolink", type="link", attributes={"href": "/About us"}),
        _el("a", _el("svg", _el("path"), type="svg"), " With icon", element_id="icon", classes=["ds-btn"],
            attributes={"href": "https://example.org", "target": "_blank"}),
    ], "About us": []})

    for page in (app.page("Home"), _again(app.gui_model, tmp_path)):
        assert '<img' in _html(page, "logolink") and "{" + '"logolink"' not in page
        opening = jsx(page, "a", 'id="logolink"')
        assert 'href="/about-us"' in opening and 'navigate("/about-us")' in opening
        assert _html(page, "icon") == (
            '<a className="ds-btn" href="https://example.org" target="_blank"><svg><path /></svg>{" With icon"}</a>')


def test_a_link_never_shows_its_id_and_never_holds_a_link(build_app, caplog):
    app = build_app(CLASSES, {"Home": [
        _el("a", element_id="empty", attributes={"href": "https://example.org"}),
        _el("a", _el("div", _el("a", "inner", attributes={"href": "/x"})), element_id="outer",
            attributes={"href": "https://example.org"}),
    ]})
    page = app.page("Home")

    assert _html(page, "empty") == '<a href="https://example.org">{""}</a>'
    assert "'empty' has no text or image" in caplog.text
    assert _html(page, "outer") == '<a href="https://example.org"><div><span>{"inner"}</span></div></a>'


def test_a_link_without_a_target_opens_nothing(build_app, caplog):
    """It opened the first page of the app."""
    app = build_app(CLASSES, {"Home": [
        _el("a", "Sign in", element_id="dead", attributes={"href": "#"}),
        _el("a", "About", element_id="named", attributes={"href": "#"}),
        _el("a", "Run", element_id="script", attributes={"href": " java\tscript:alert(1)"}),
    ], "About": []})
    page = app.page("Home")

    assert _html(page, "dead") == '<a>{"Sign in"}</a>' and _html(page, "script") == '<a>{"Run"}</a>'
    assert _html(page, "named") == '<a href="/about">{"About"}</a>'
    assert "Link 'Sign in' has no target page or address" in caplog.text


@pytest.mark.parametrize("tag, space", [("nav", False), ("nav", True), ("ul", False)])
def test_a_bar_that_holds_only_links_keeps_their_look_and_order(build_app, tmp_path, tag, space):
    """Such a bar became a list of plain links in alphabetical order."""
    names = ("Home", "Contact", "About")
    links = [_el("a", name, element_id=f"l{name}", classes=["ds-link"] + (["active"] if name == "Home" else []),
                 attributes={"href": f"/{name.lower()}"}) for name in names]
    if tag == "ul":
        links = [_el("li", link) for link in links]
    if space:
        links = [links[0], " ", links[1], " ", links[2]]
    app = build_app(CLASSES, {**{name: [] for name in names}, "Home": [_el(tag, *links, element_id="bar")]})

    for page in (app.page("Home"), _again(app.gui_model, tmp_path)):
        bar = _html(page, "bar")
        assert re.findall(r'<a className="([^"]*)" href="([^"]*)"', bar) == [
            ("ds-link active", "/home"), ("ds-link", "/contact"), ("ds-link", "/about")]
        # The entries of src/extensions.tsx follow the links, and look like them
        extras = "<MenuExtras" + ("" if tag == "ul" else " inList={false}") + ' linkClassName="ds-link" />'
        assert bar.endswith(f"{extras}</{tag}>")


@pytest.mark.parametrize("tag", ["nav", "ul"])
def test_a_menu_with_a_line_break_after_its_box_of_links_is_generated(build_app, tag):
    """The break was taken for the box around the links, and the generation failed."""
    links = [_el("a", name, attributes={"href": f"/{name.lower()}"}) for name in ("Home", "About")]
    box = _el("div", *links, element_id="links")
    app = build_app(CLASSES, {"Home": [_el(tag, box, {"tagName": "br"}, element_id="bar")], "About": []})

    # The entries of src/extensions.tsx follow the links
    assert "<MenuExtras" in _html(app.page("Home"), "links")


# ---------------------------------------------------------------- buttons

def _button(**attributes):
    return {"type": "action-button", "tagName": "button",
            "attributes": {"id": "go", "button-label": "Go", "action-type": "navigate", **attributes}}


def test_a_button_that_opens_a_page_asks_first_when_told_to(build_app, tmp_path, jsx):
    app = build_app(CLASSES, {"Home": [
        _button(**{"target-screen": "page-about", "confirmation-required": "true",
                   "confirmation-message": 'Leave "this" page?'})], "About": []})
    for page in (app.page("Home"), _again(app.gui_model, tmp_path)):
        assert r'() => { if (window.confirm("Leave \"this\" page?")) navigate("/about"); }' in jsx(page, "button", 'id="go"')


def test_a_button_opens_an_address_of_its_own(build_app, tmp_path, jsx, caplog):
    app = build_app(CLASSES, {"Home": [_button(**{"target-screen": "custom", "target-url": "https://example.org/a"})]})
    for page in (app.page("Home"), _again(app.gui_model, tmp_path)):
        assert '() => window.location.assign("https://example.org/a")' in jsx(page, "button", 'id="go"')

    app = build_app(CLASSES, {"Home": [_button(**{"target-screen": "custom", "target-url": "javascript:alert(1)"})]})
    assert "onClick" not in jsx(app.page("Home"), "button", 'id="go"')
    assert "A button opens an https:, http: or mailto: address" in caplog.text


@pytest.mark.parametrize("typed, opened", [
    ("www.example.org", "https://www.example.org"), (" example.org:8080/a?b=c:d ", "https://example.org:8080/a?b=c:d"),
    ("ann@example.org", "mailto:ann@example.org"), ("HTTP://example.org", "HTTP://example.org"),
])
def test_an_address_typed_without_its_scheme_opens(build_app, jsx, typed, opened):
    app = build_app(CLASSES, {"Home": [_button(**{"target-screen": "custom", "target-url": typed})]})
    assert f'() => window.location.assign("{opened}")' in jsx(app.page("Home"), "button", 'id="go"')


def test_the_address_set_in_the_editor_wins_over_an_older_attribute(build_app, jsx):
    button = _button(**{"target-screen": "custom", "target-url": "https://example.org/old"})
    app = build_app(CLASSES, {"Home": [{**button, "target-url": "https://example.org/new"}]})
    assert 'window.location.assign("https://example.org/new")' in jsx(app.page("Home"), "button", 'id="go"')


ICON = _el("svg", _el("path"), type="svg")


@pytest.mark.parametrize("children, expected", [
    ((ICON, " Buy ", _el("b", "now")), '<svg><path /></svg>{" Buy "}<b>{"now"}</b>'),
    ((_image(),), '<img src="/logo.png" alt="Logo" />'),
])
def test_an_icon_or_image_in_a_button_is_drawn(build_app, tmp_path, children, expected):
    """The picture was left out, and a button with nothing but a picture showed the word "Button"."""
    button = _el("button", *children, element_id="go", classes=["ds-btn"], attributes={"data-target-screen": "page-about"})
    app = build_app(CLASSES, {"Home": [button], "About": []})

    for page in (app.page("Home"), _again(app.gui_model, tmp_path)):
        assert _html(page, "go").startswith('<button className="ds-btn" onClick={() => navigate("/about")}')
        assert _html(page, "go").endswith(f">{expected}</button>")


def test_an_icon_in_a_button_that_changes_records_is_drawn(build_app):
    app = build_app(CLASSES, {"Home": [
        {"type": "table", "attributes": {"id": "orders", "data-source": "cls-Order"}},
        _el("button", ICON, " Add", element_id="add", attributes={
            "data-action-type": "create", "data-entity-class": "cls-Order"})]})
    assert re.search(r'<CrudButton id="add" label="Add" [^>]*><svg [^>]*><path [^>]*></svg>\{" Add"\}</CrudButton>',
                     re.sub(r"\n\s*", "", app.page("Home")))


def test_a_button_with_only_a_picture_is_named_after_it(build_app):
    app = build_app(CLASSES, {"Home": [_el("button", _image())]})
    screen, = next(iter(app.gui_model.modules)).screens
    assert [button.label for button in screen.view_elements] == ["Logo"]


def test_the_palettes_own_button_shows_its_label(build_app):
    """The canvas draws only the label of an ``action-button``."""
    app = build_app(CLASSES, {"Home": [{**_button(), "components": [ICON]}]})
    assert re.search(r'<button id="go"[^\n]*>\{"Go"\}</button>', app.page("Home"))


def test_an_alert_shows_its_icon_beside_the_text(build_app):
    """The class ds-field of the editor's alert block stacks its content."""
    alert = {"type": "gui-alert", "classes": ["gui-alert", "ds-field"],
             "attributes": {"id": "a", "data-gui-type": "Alert", "data-content": "Closed"}}
    blocks = build_app(CLASSES, {"Home": [alert]}).file("components", "InputComponents.tsx")
    assert 'flexDirection: "row"' in blocks[blocks.index('role="alert"'):][:200]
