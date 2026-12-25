"""On a phone a menu is folded behind a button.

The menu of an app with ten pages filled the top third of every page. The cases are those of the editor's
``menuButton.test.ts``: canvas and app fold the same menus at the same place.
"""
import copy

import pytest

from besser.generators.react.menu_button import add_menu_buttons


def _link(name, *classes):
    return {"type": "link", "tag": "a", "id": name, "class_list": list(classes)}


def _box(tag, name, *children, classes=()):
    return {"type": "container", "tag": tag, "id": name, "class_list": list(classes), "children": list(children)}


LINKS = [_link("one"), _link("two"), _link("three")]
ITEMS = [_box("li", f"item-{link['id']}", link) for link in LINKS]
TITLE = {"type": "text", "tag": "h2", "id": "title"}


def _loose(text):
    return {"type": "text", "tag": "#text", "content": text}


MENUS = {
    "a panel with a title": (_box("nav", "nav", TITLE, _box("div", "links", *LINKS)), "links"),
    "a bar of links": (_box("nav", "nav", _link("home", "ds-brand"), *LINKS), "one"),
    "a list in a box": (_box("nav", "nav", _box("div", "box", TITLE, _box("ul", "list", *ITEMS))), "list"),
    "links and a button at the right": (
        _box("nav", "nav", TITLE, _box("div", "right", _box("ul", "list", *ITEMS), _link("start", "ds-btn"))), "right"),
    "a menu by its class": (_box("div", "bar", TITLE, _box("div", "links", *LINKS), classes=["assistant-nav-header"]), "links"),
    "a menu in a page header": (_box("header", "header", _box("div", "row", TITLE, _box("nav", "nav", *LINKS))), "nav"),
    "a menu before the page title": (_box("header", "header", _box("nav", "nav", *LINKS), TITLE), "one"),
    "a boxed menu before the page title": (
        _box("header", "header", _box("div", "row", _box("nav", "nav", *LINKS)), TITLE), "nav"),
    "a menu between a name and the page title": (
        _box("header", "header", {**TITLE, "id": "name"}, _box("nav", "nav", _box("ul", "list", *ITEMS)), TITLE), "list"),
    "a menu that begins with a name": (
        _box("header", "header", _box("nav", "nav", {**TITLE, "id": "name"}, *LINKS), TITLE), "one"),
    "a menu between a name and a button": (
        _box("header", "header", TITLE, _box("nav", "nav", *LINKS), _box("div", "right", {"type": "button", "id": "start"})),
        "nav"),
    "a menu before a text with a link": (
        _box("header", "header", _box("nav", "nav", *LINKS), _box("p", "text", _loose("Welcome, "), _link("more"))), "one"),
    "a menu before a box of links with spaces": (
        _box("header", "header", _box("nav", "nav", *LINKS), _box("div", "right", _loose(" "), _link("start"))), "nav"),
    "a menu in a box with a text of its own": (
        _box("header", "header", _box("div", "row", _box("nav", "nav", *LINKS), _loose("Welcome"))), "one"),
    "a menu that begins with a loose name": (
        _box("header", "header", _box("nav", "nav", _loose("Shop"), *LINKS)), "one"),
    "two links": (_box("nav", "nav", TITLE, _box("div", "links", *LINKS[:2])), None),
    "links in the content": (_box("main", "main", _box("nav", "nav", *LINKS)), None),
    "links in a footer": (_box("div", "end", _box("nav", "nav", *LINKS), classes=["ds-footer"]), None),
    "a menu that folds itself": (_box("details", "fold", _box("nav", "nav", *LINKS)), None),
}


def _behind_button(components):
    for index, node in enumerate(components):
        if node["type"] == "menu-button":
            return components[index + 1]["id"]
        found = _behind_button(node.get("children") or [])
        if found:
            return found
    return None


@pytest.mark.parametrize("menu, first", MENUS.values(), ids=MENUS.keys())
def test_the_button_stands_before_the_links(menu, first):
    page = [copy.deepcopy(menu)]
    add_menu_buttons(page)
    assert _behind_button(page) == first


def _menu():
    return {"tagName": "nav", "attributes": {"id": "nav"}, "components": [
        {"tagName": "a", "type": "link", "attributes": {"href": f"/{name}"},
         "components": [{"type": "textnode", "content": name}]} for name in ("books", "authors", "loans")]}


def test_the_app_shows_the_button_and_keeps_the_entries_of_extensions(build_app):
    app = build_app({"Book": [("title", "str")]}, {"Books": [_menu()], "Authors": [_menu()], "Empty": []})
    # Two pages show the menu, so it is a component of its own
    menu = app.file("components", "Navigation.tsx")

    assert 'import { MenuButton } from "./runtime/MenuButton";' in menu and "<Navigation " in app.page("Books")
    assert menu.index("<MenuButton />") < menu.index('"/books"') < menu.index("<MenuExtras")
    assert "MenuButton" not in app.page("Empty")


def test_a_header_text_with_a_link_stays_beside_the_folded_menu(build_app):
    """The button folded the text along with the menu: on a phone the header was empty."""
    welcome = {"tagName": "p", "type": "text", "components": [
        {"type": "textnode", "content": "Welcome to the shop, "},
        {"tagName": "a", "type": "link", "attributes": {"href": "https://example.org"},
         "components": [{"type": "textnode", "content": "read more"}]}]}
    header = {"tagName": "header", "components": [_menu(), welcome]}
    page = build_app({"Book": [("title", "str")]}, {"Books": [header]}).page("Books")

    assert page.index("<nav") < page.index("<MenuButton />") < page.index("</nav>") < page.index("Welcome to the shop")


def test_the_button_says_whether_the_menu_is_open_and_closes_it(build_app):
    app = build_app({"Book": [("title", "str")]}, {"Books": [_menu()]})
    button = app.file("components", "runtime", "MenuButton.tsx")
    styles = app.file("components", "runtime", "MenuButton.css")

    assert 'aria-label="Menu" aria-expanded={open}' in button
    assert 'closest("a")) setOpen(false)' in button and '"Escape"' in button
    assert '.bsr-menu-button[aria-expanded="false"] ~ * {\n    display: none !important;' in styles
    # Wider screens show the menu as it was designed
    assert styles.index("display: none;") < styles.index("@media (max-width: 640px)")
