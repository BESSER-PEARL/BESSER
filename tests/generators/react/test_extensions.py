"""Hand-written UI lives in ``src/extensions.tsx``, which the generated app loads: no generated page is edited.

A link or a column of one's own used to be an edit of a generated page. One stray brace there took every
page of the app down, and only a merge protected the edit from the next generation.
"""
import os
import re

import pytest

from besser.generators.react import ReactGenerator

CLASSES = {"Book": [("title", "str"), ("pages", "int")]}
TABLE = {"type": "table", "attributes": {"id": "books", "data-source": "cls-Book"}}


def test_the_app_loads_the_file_when_it_is_there(build_app):
    app = build_app(CLASSES, {"Books": [TABLE]})

    runtime = app.file("extensions.runtime.tsx")
    # Optional: a glob matches the file when it is there, where an import of a missing file stops the build.
    assert 'import.meta.glob<Record<string, unknown>>("./extensions.tsx", { eager: true })' in runtime
    # The file is the user's: the generator never writes it.
    assert not os.path.exists(os.path.join(app.src, "extensions.tsx"))


def test_its_pages_are_routes_before_the_catch_all(build_app):
    app = build_app(CLASSES, {"Books": [TABLE]})

    routes = app.file("App.tsx")
    assert routes.index("{extensionRoutes()}") < routes.index('<Route path="*"')
    # No <Route path={expression}>: the Spec-Driven Agent's screen probe reads such a route as computed
    # and then follows every link of the app instead of its declared routes.
    assert "path={" not in routes.replace('path={"', "")
    assert "path={" not in app.file("extensions.runtime.tsx")


def test_a_page_ends_with_what_the_file_adds_to_it(build_app):
    app = build_app(CLASSES, {"Books": [TABLE], "Empty": []})

    page = app.page("Books")
    assert 'import { PageExtras } from "../extensions.runtime";' in page
    # The last child of the page's root element, on a line of its own.
    assert page.rstrip().endswith('      <PageExtras page="Books" />\n    </div>\n  );\n};\n\nexport default Books;')
    # A page with nothing on it has a self-closing root: the section follows it.
    empty = app.page("Empty")
    order = ['<PageExtras page="Empty" top />', "<div", '<PageExtras page="Empty" />', "</>"]
    assert [empty.index(part) for part in order] == sorted(empty.index(part) for part in order)


MENU = {"tagName": "nav", "attributes": {"id": "menu"}, "components": [
    {"tagName": "a", "type": "link", "attributes": {"href": f"/{name}"},
     "components": [{"type": "textnode", "content": name}]} for name in ("books", "authors", "loans")]}


def _box(tag, *parts, **attributes):
    return {"tagName": tag, "attributes": attributes, "components": list(parts)}


def _text(tag, text):
    return {"tagName": tag, "type": "text", "components": [{"type": "textnode", "content": text}]}


PAGES = {
    "no menu": ([_text("h1", "Title"), TABLE], "<div id=", "<h1"),
    "a menu": ([MENU, _text("h1", "Title"), TABLE], "</nav>", "<h1"),
    "a header with the menu": ([_box("header", _text("b", "Shop"), MENU), TABLE], "</header>", "<TableBlock"),
    "a bar with the menu": ([_box("div", _text("b", "Shop"), MENU, id="bar"), _text("p", "Hello"), TABLE], "</div>", "<p"),
    "a box around the page": ([_box("div", MENU, TABLE)], "</nav>", "<TableBlock"),
    "a box around a page of texts": ([_box("div", MENU, _text("p", "Hello")), _box("footer", _text("b", "End"))],
                                     "</nav>", "<p"),
    # The pages that the editor makes for the classes: beside the menu, not between the two columns
    "a menu at the side": ([_box("div", MENU, _box("main", _text("h1", "Title"), TABLE), id="sides")], "<main", "<h1"),
    "links at the end": ([TABLE, MENU], "<div id=", "<TableBlock"),
    "links in the footer": ([_text("h1", "Title"), _box("footer", MENU)], "<div id=", "<h1"),
}


@pytest.mark.parametrize("parts, above, below", PAGES.values(), ids=PAGES)
def test_a_page_has_a_place_under_its_menu_and_above_its_content(build_app, parts, above, below):
    lines = [line.strip() for line in build_app(CLASSES, {"Books": parts}).page("Books").splitlines()]

    place = lines.index('<PageExtras page="Books" top />')
    assert lines[place - 1].startswith(above) and lines[place + 1].startswith(below)
    assert lines.index('<PageExtras page="Books" />') > place


def test_the_runtime_reads_both_places(build_app):
    runtime = build_app(CLASSES, {"Books": [TABLE]}).file("extensions.runtime.tsx")
    for name in ("pageTops", "pageSections"):
        assert f"  {name}?: Record<string, React.ReactNode>;" in runtime
        assert f'  {name}: byName("{name}", "page name", false),' in runtime
    assert "(top ? extensions.pageTops : extensions.pageSections)?.[page]" in runtime


def test_an_edit_of_an_older_page_is_no_conflict_with_the_place(build_app, caplog):
    """Content above the table was an edit right where the place comes: regenerate wrote conflict markers there."""
    pytest.importorskip("pygit2")
    app = build_app(CLASSES, {"Books": [MENU, TABLE], "Loans": [TABLE]})
    folder = os.path.join(os.path.dirname(app.src), "project")

    def older(self):
        ReactGenerator.generate(self)
        for name in ("Books", "Loans"):
            path = os.path.join(self.output_dir, "src", "pages", f"{name}.tsx")
            with open(path, encoding="utf-8") as page:
                text = page.read()
            with open(path, "w", encoding="utf-8") as page:
                page.write(re.sub(r" *<PageExtras [^\n]* top />\n", "", text))

    Older = type("ReactGenerator", (ReactGenerator,), {"generate": older, "__module__": ReactGenerator.__module__})
    Older(app.domain, app.gui_model, output_dir=folder).regenerate()
    books, loans = (os.path.join(folder, "src", "pages", f"{name}.tsx") for name in ("Books", "Loans"))
    with open(books, encoding="utf-8") as page:
        mine = page.read().replace("</nav>\n", "</nav>\n      <b>Mine</b>\n")
    with open(books, "w", encoding="utf-8") as page:
        page.write(mine)
    with open(os.path.join(folder, "src", "extensions.tsx"), "w", encoding="utf-8") as own:
        own.write("export const pageTops = { Books: 1 };\n")

    for _again in range(2):
        caplog.clear()
        assert not ReactGenerator(app.domain, app.gui_model, output_dir=folder).regenerate().conflicted
        with open(books, encoding="utf-8") as page:
            assert page.read() == mine
        assert "src/pages/Books.tsx is edited where pageTops" in caplog.text
        with open(loans, encoding="utf-8") as page:
            assert '<PageExtras page="Loans" top />' in page.read()


def test_a_table_takes_the_columns_links_and_row_buttons_of_its_class(build_app):
    app = build_app(CLASSES, {"Books": [TABLE]})

    block = app.file("components", "runtime", "TableBlock.tsx")
    assert "const entity: string | undefined = dataBinding?.entity;" in block
    assert "<TableLinks entity={entity} />" in block and "extraColumns={extraColumns}" in block
    assert "extensions.rowActions?.[entity]" in block
    table = app.file("components", "table", "TableComponent.tsx")
    assert "{column.label}" in table and "{column.render(row)}" in table
    assert '"entity": "Book"' in app.page("Books")


def test_hand_written_code_that_fails_leaves_the_generated_pages_up(build_app):
    runtime = build_app(CLASSES, {"Books": [TABLE]}).file("extensions.runtime.tsx")

    # A column whose render throws marks its cell; an export of the wrong shape is left out; a page that
    # throws shows a message in its place, and the next page starts clean (the boundary is keyed).
    assert "catch (error)" in runtime and "is ignored, it must be" in runtime
    assert "<ExtensionBoundary key={route.path}" in runtime
    assert "static getDerivedStateFromError" in runtime
