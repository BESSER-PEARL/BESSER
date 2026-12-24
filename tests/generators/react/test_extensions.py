"""Hand-written UI lives in ``src/extensions.tsx``, which the generated app loads: no generated page is edited.

A link or a column of one's own used to be an edit of a generated page. One stray brace there took every
page of the app down, and only a merge protected the edit from the next generation.
"""
import os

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
    assert empty.index("/>") < empty.index('<PageExtras page="Empty" />') < empty.index("</>")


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
