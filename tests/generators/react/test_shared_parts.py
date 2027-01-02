"""The menu, header or footer that pages show alike is written once.

Every page of the model holds its own copy of the menu: an app of 30 classes had 1,900 lines of links, and a change
to one entry had to be made on 61 pages.
"""
import os

CLASSES = {"Book": [("title", "str")], "Author": [("name", "str")]}
ROUTES = {"Books": "/books", "Authors": "/authors", "Loans": "/loans"}


def _link(prefix, name, href, **attributes):
    return {"tagName": "a", "attributes": {"id": f"{prefix}-{name}", "href": href, **attributes},
            "components": [{"type": "textnode", "content": name}]}


def _menu(prefix, *extra, style=None):
    return {"tagName": "nav", "attributes": {"id": f"{prefix}-menu"}, "style": style or {"padding": "8px"},
            "components": [_link(prefix, name, route) for name, route in ROUTES.items()] + list(extra)}


def _pages(**menus):
    return {name: {"route_path": ROUTES[name], "components": [menu, {"tagName": "h1", "type": "text", "components": [
        {"type": "textnode", "content": name}]}]} for name, menu in menus.items()}


def _components(app):
    return sorted(name for name in os.listdir(os.path.join(app.src, "components")) if name.startswith("Navigation"))


def test_the_menu_of_all_pages_is_one_component_that_marks_the_open_page(build_app):
    app = build_app(CLASSES, _pages(Books=_menu("b"), Authors=_menu("a"), Loans=_menu("l")))

    menu = app.file("components", "Navigation.tsx")
    assert [menu.count(f'href="{route}"') for route in ROUTES.values()] == [1, 1, 1]
    assert 'aria-current={current === "/books" ? "page" : undefined}' in menu
    for name, route in ROUTES.items():
        page = app.page(name)
        assert f'<Navigation current="{route}" />' in page and "<nav" not in page and "href" not in page
    # The style is that of the copy the component is written from, once
    assert app.file("design.css").count("padding:8px") == 1


def test_a_menu_that_differs_stays_on_its_page(build_app):
    more = _menu("l", _link("l", "Help", "https://example.org/help"))
    app = build_app(CLASSES, _pages(Books=_menu("b"), Authors=_menu("a"), Loans=more))
    assert "<Navigation" in app.page("Books") and "<Navigation" in app.page("Authors")
    assert "<nav" in app.page("Loans") and "https://example.org/help" in app.page("Loans")

    # Two looks are two components, a look of one page is none
    app = build_app(CLASSES, _pages(Books=_menu("b"), Authors=_menu("a", style={"padding": "99px"})))
    assert "<nav" in app.page("Books") and "<nav" in app.page("Authors")


def test_an_id_that_the_design_names_is_kept(build_app):
    """A rule for the menu of one page must not reach, or miss, that of another."""
    pages = _pages(Books=_menu("b"), Authors=_menu("a"))
    pages["Books"]["components"].append(_link("x", "To the menu", "#b-menu"))
    app = build_app(CLASSES, pages)
    assert 'id="b-menu"' in app.page("Books") and 'id="a-menu"' in app.page("Authors")


def test_a_menu_link_to_the_open_record_stays_on_the_page(build_app):
    pages = {name: {"route_path": f"/{name.lower()}", "record_class": "cls-Book", "components": [
        {"tagName": "nav", "attributes": {"id": f"{name}-menu"}, "components": [_link(name, "Edit", "/edit")]}]}
        for name in ("View", "Edit")}
    app = build_app(CLASSES, pages)
    assert "record.id" in app.page("View") and "<nav" in app.page("View")


def test_a_page_called_navigation_keeps_its_name(build_app):
    pages = _pages(Books=_menu("b"), Authors=_menu("a"))
    pages["Navigation"] = pages.pop("Books")
    app = build_app(CLASSES, pages)
    assert "const Navigation: React.FC" in app.page("Navigation")
    assert '<Navigation2 current="/books" />' in app.page("Navigation")
