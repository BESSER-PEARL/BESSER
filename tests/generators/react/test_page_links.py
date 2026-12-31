"""A link to another page of the app navigates inside the app.

A page route in a plain ``<a href>`` reloads the whole single-page app; a
link whose target is one of the GUI's own pages goes through the router.
"""
import json
import os
import re

import pytest

from besser.BUML.metamodel.gui import Link, Menu
from besser.generators.react.routes import page_route

CLASSES = {"Order": [("reference", "str")]}


def _link(text, **attributes):
    return {"type": "link", "attributes": attributes,
            "components": [{"type": "textnode", "content": text}]}


def _anchor(text, **attributes):
    return {"tagName": "a", "attributes": attributes,
            "components": [{"type": "textnode", "content": text}]}


def _pages(*home_components):
    return {
        "Home": [{"tagName": "div", "components": list(home_components)}],
        "Order List": [{"tagName": "p", "components": [{"type": "textnode", "content": "Orders"}]}],
    }


def _elements(gui_model, kind):
    found = []
    for module in gui_model.modules:
        for screen in module.screens:
            stack = list(screen.view_elements)
            while stack:
                element = stack.pop()
                if isinstance(element, kind):
                    found.append(element)
                stack.extend(getattr(element, "view_elements", ()) or ())
    return found


def test_a_link_to_a_page_route_uses_the_router(build_app, jsx):
    app = build_app(CLASSES, _pages(_anchor("See orders", href="/order-list")))
    page = app.page("Home")

    assert 'import { useNavigate } from "react-router-dom";' in page
    anchor = jsx(page, "a")
    assert 'href="/order-list"' in anchor
    assert 'onClick={onPlainClick(() => navigate("/order-list"))}' in anchor


def test_navigate_to_names_the_page_whatever_the_href(build_app, jsx):
    link = _link("Orders", href="#", **{"data-navigate-to": "order-list"})
    app = build_app(CLASSES, _pages(link))

    assert _elements(app.gui_model, Link)[0].url == "/order-list"
    anchor = jsx(app.page("Home"), "a")
    assert 'href="/order-list"' in anchor and 'navigate("/order-list")' in anchor


def test_a_link_names_a_page_by_its_name_or_id(build_app):
    app = build_app(CLASSES, _pages(
        _anchor("By name", href="/Order List"),
        _link("By id", href="#", **{"data-navigate-to": "page-order list"}),
    ))

    assert {link.url for link in _elements(app.gui_model, Link)} == {"/order-list"}


def test_other_links_stay_plain_anchors(build_app):
    app = build_app(CLASSES, _pages(
        _anchor("Docs", href="https://example.org/order-list"),
        _anchor("Mail", href="mailto:orders@example.org"),
        _anchor("Jump", href="#order-list"),
        _anchor("Elsewhere", href="/pricing"),
    ))
    page = app.page("Home")

    assert "navigate(" not in page and "useNavigate" not in page
    for href in ("https://example.org/order-list", "mailto:orders@example.org", "#order-list", "/pricing"):
        assert f'href="{href}"' in page


def test_a_page_named_with_symbols_only_takes_no_other_link(build_app):
    """Such a name has no letters to compare, and a link without a page matched it: every link led there."""
    hrefs = ["https://example.org", "mailto:orders@example.org", "#top", "/contact"]
    app = build_app(CLASSES, {
        "Home": [*(_anchor(href, href=href) for href in hrefs), _link("Go", **{"data-navigate-to": "page:page-\U0001f3e0"})],
        "\U0001f3e0": [],
    })

    assert [link.url for link in sorted(_elements(app.gui_model, Link), key=lambda link: link.display_order)] \
        == [*hrefs, "/page-2"]


def test_a_page_link_that_opens_a_new_tab_is_left_to_the_browser(build_app, jsx):
    app = build_app(CLASSES, _pages(_anchor("Orders", href="/order-list", target="_blank")))

    anchor = jsx(app.page("Home"), "a")
    assert 'target="_blank"' in anchor and "navigate(" not in anchor


def test_menu_items_to_pages_use_the_router(build_app):
    menu = {"type": "menu", "tagName": "nav", "components": [
        _anchor("Home", href="/home"), _anchor("Orders", href="/Order List"), _anchor("Home", href="#"),
        _anchor("Later"),
        _anchor("Help", href="https://example.org/help"),
    ]}
    app = build_app(CLASSES, {"Home": [menu], "Order List": []})
    page = app.page("Home")

    assert {item.url for item in _elements(app.gui_model, Menu)[0].menuItems} == {
        "/home", "/order-list", "https://example.org/help", "#", None,
    }
    # In the order of the menu; an entry without a target opens the page it names, else nothing
    shown = [entry.split("</a>")[0].rsplit(">", 1)[1] for entry in page.split("<li")[1:]]
    assert shown == ['{"Home"}', '{"Orders"}', '{"Home"}', '{"Later"}', '{"Help"}']
    assert page.count('href="/home"') == 2 and '<a>{"Later"}</a>' in page
    assert 'href="/order-list" onClick={onPlainClick(() => navigate("/order-list"))}' in page
    assert '<a href="https://example.org/help">' in page


def test_a_modified_click_on_a_page_link_is_left_to_the_browser(build_app):
    """Ctrl/Cmd/Shift-click or a middle click opens the page in a new tab or window."""
    menu = {"type": "menu", "components": [_anchor("Orders", href="/order-list")]}
    app = build_app(CLASSES, _pages(_anchor("See orders", href="/order-list"), menu))
    page = app.page("Home")

    assert page.count('onClick={onPlainClick(() => navigate("/order-list"))}') == 2
    assert page.count("navigate(") == 2 and 'from "../components/runtime/onPlainClick"' in page
    handler = app.file("components", "runtime", "onPlainClick.ts")
    left_to_the_browser = "if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;"
    assert handler.index(left_to_the_browser) < handler.index("event.preventDefault();") < handler.index("  open();")


def _text_anchor(text, **attributes):
    """An <a> stored as a GrapesJS text component, as the AI designer writes it."""
    return {"type": "text", "tagName": "a", "content": text, "attributes": attributes}


def test_a_text_component_written_as_an_anchor_is_a_link(build_app, jsx):
    app = build_app(CLASSES, _pages(
        _text_anchor("See orders", href="/order-list", **{"class": "ds-btn ds-btn-primary"}),
        _text_anchor("Docs", href="https://example.org/docs"),
    ))
    page = app.page("Home")

    assert {(link.label, link.url) for link in _elements(app.gui_model, Link)} == {
        ("See orders", "/order-list"), ("Docs", "https://example.org/docs"),
    }
    assert '{...{"href"' not in page
    button_link = jsx(page, "a", contains="ds-btn")
    assert 'href="/order-list"' in button_link and 'navigate("/order-list")' in button_link
    docs = jsx(page, "a", contains="example.org")
    assert 'href="https://example.org/docs"' in docs and "navigate(" not in docs


def test_a_text_element_with_an_anchor_tag_renders_as_a_link(tmp_path, jsx):
    """A GUI model (not the editor) may hold a Text whose tag is ``a``: it is a link, not a <div href>."""
    from besser.BUML.metamodel.gui import Text
    from besser.generators.react import ReactGenerator
    from besser.utilities.web_modeling_editor.backend.services.converters import (
        process_class_diagram, process_gui_diagram,
    )
    from tests.generators.react.conftest import class_diagram, gui_json

    class_json = class_diagram(CLASSES)
    domain = process_class_diagram({"title": "Domain", "model": class_json})
    gui_model = process_gui_diagram(gui_json(_pages(
        {"type": "text", "tagName": "p", "content": "See orders", "attributes": {"id": "go"}},
    )), class_json, domain)
    text = next(element for element in _elements(gui_model, Text) if element.content == "See orders")
    text.tag_name = "a"
    text.custom_attributes = {"href": "/order-list"}
    ReactGenerator(model=domain, gui_model=gui_model, output_dir=str(tmp_path)).generate()
    page = (tmp_path / "src" / "pages" / "Home.tsx").read_text(encoding="utf-8")

    anchor = jsx(page, "a", contains='id="go"')
    assert 'href="/order-list"' in anchor and 'navigate("/order-list")' in anchor
    assert "<div" not in anchor


# --- What the page settings of the editor write ---


def test_a_menu_item_opens_the_page_it_names_by_id(build_app):
    """The page got a new address after the menu was made; its id stays."""
    menu = {"type": "menu", "tagName": "nav", "components": [_anchor("Orders", href="/old", **{"data-navigate-to": "page:page-order list"})]}
    app = build_app(CLASSES, _pages(menu))

    assert [item.url for item in _elements(app.gui_model, Menu)[0].menuItems] == ["/order-list"]


def test_a_link_to_the_root_opens_the_start_page_in_the_app(build_app, jsx):
    app = build_app(CLASSES, _pages(_anchor("Start", href="/")))

    assert 'navigate("/home")' in jsx(app.page("Home"), "a")


def test_an_unknown_page_reference_falls_back_to_the_address(build_app):
    app = build_app(CLASSES, _pages(_anchor("Orders", href="/Order List", **{"data-navigate-to": "page:gone"})))

    assert _elements(app.gui_model, Link)[0].url == "/order-list"


def test_pages_with_an_accent_or_another_script_open(build_app):
    """JSX attributes know no ``\\u`` escapes: the route never matched, and the link opened the start page."""
    names = ["Über uns", "日本", "東京"]
    links = [_anchor(name, href=page_route(name)) for name in names]
    menu = {"type": "menu", "tagName": "nav", "components": links}
    app = build_app(CLASSES, {name: [menu, *links] for name in names})

    routes = app.file("App.tsx")
    assert re.findall(r'<Route path="([^"]*)"', routes) == ["/über-uns", "/日本", "/東京", "/", "*"]
    assert routes.count('<Navigate to="/über-uns" replace />') == 2
    pages = os.listdir(os.path.join(app.src, "pages"))
    assert len(pages) == 3
    for file_name in pages:
        assert app.page(file_name.removesuffix(".tsx")).count('href="/über-uns"') == 1
    assert app.file("components", "Navigation.tsx").count('href="/über-uns"') == 1



def test_an_address_with_quotes_or_escapes_stays_as_it_is(build_app):
    address = 'https://example.org/?q="a\\b"&copy;=1'
    app = build_app(CLASSES, _pages(_anchor("Docs", href=address), {"type": "menu", "components": [_anchor("Docs", href=address)]}))

    assert app.page("Home").count(f"href={{{json.dumps(address)}}}") == 2


def _screen_menu(current):
    """The menu of the default screens, with a title, so that it is not a bare list of links."""
    links = [
        {**_anchor(name, href=f"/{name.lower()}", **({"aria-current": "page"} if name == current else {})),
         "classes": ["screen-link"] + (["screen-link-current"] if name == current else [])}
        for name in ("Books", "Authors")
    ]
    title = {"tagName": "h2", "type": "text", "components": [{"type": "textnode", "content": "Shop"}]}
    return {"tagName": "nav", "components": [title, {"tagName": "div", "components": links}]}


def test_each_page_marks_its_own_link_in_the_menu(build_app):
    """A menu copied from another page came with the mark of that page."""
    other = _screen_menu("Books")
    other["components"][0]["components"][0]["content"] = "Another shop"  # so that each page keeps its own
    for menu in (other, _screen_menu("Books")):
        app = build_app(CLASSES, {"Books": [_screen_menu("Books"), _anchor("All books", href="/books")],
                                  "Authors": [menu]})
        for name, route in (("Books", "/books"), ("Authors", "/authors")):
            page = app.page(name)
            marked = [line for line in page.splitlines() if "aria-current" in line or "screen-link-current" in line]
            if menu is other:
                assert len(marked) == 1 and f'href="{route}"' in marked[0], page
                assert 'aria-current="page"' in marked[0] and "screen-link-current" in marked[0]
            else:
                assert not marked and f'<Navigation current="{route}" />' in page

    shared = app.file("components", "Navigation.tsx")
    for route in ("/books", "/authors"):
        link = next(line for line in shared.splitlines() if f'href="{route}"' in line)
        assert f'aria-current={{current === "{route}" ? "page" : undefined}}' in link
        assert f'className={{current === "{route}" ? "screen-link screen-link-current" : "screen-link"}}' in link


@pytest.mark.parametrize("kind", ["menu", "default"], ids=["menu", "bar of links"])
def test_a_menu_of_links_marks_the_open_page(build_app, jsx, kind):
    menu = {"type": kind, "tagName": "nav",
            "components": [_anchor("Home", href="/home"), _anchor("Orders", href="/order-list")]}
    app = build_app(CLASSES, {"Home": [menu], "Order List": [menu]})

    for name, route in (("Home", "/home"), ("OrderList", "/order-list")):
        page = app.page(name)
        if "<Navigation" in page:
            assert f'<Navigation current="{route}" />' in page
            continue
        assert page.count("aria-current") == 1
        assert f'href="{route}"' in jsx(page, "a", contains="aria-current")


def test_a_record_page_keeps_the_mark_of_the_list_it_belongs_to(build_app, jsx):
    """No menu links to the page of one record, so nothing there would be marked."""
    app = build_app({"Book": [("title", "str")]}, {
        "Books": [_screen_menu("Books")], "Authors": [],
        "Record": {"record_class": "cls-Book", "components": [_screen_menu("Books")]}})
    assert '<Navigation current="/books" />' in app.page("Record")
    assert 'href="/books"' in jsx(app.file("components", "Navigation.tsx"), "a", contains='current === "/books"')
