"""The screen check submits the create forms of the screens it opened.

Opening a screen shows neither a form that never asks for a field the backend
requires (every save is a 422) nor a list that keeps showing the old rows after
a save. The browser tests drive a generated backend and a hand-written page, and
skip without a browser like ``test_ui_screen_check.py``.
"""

from __future__ import annotations

import pytest

from besser.spec_driven_agent.validation import ui_probe
from besser.spec_driven_agent.validation.issues import _classify_issue
from tests.spec_driven_agent.test_ui_screen_check import _run, needs_browser

# ``form(fields, send, after)``: one input per field; ``send`` builds the body; ``after`` runs once saved.
_PAGE = """
const root = document.getElementById("root");
const route = location.pathname.replace(/\\/+$/, "") || "/";
const make = (tag, props = {}) => { const el = Object.assign(document.createElement(tag), props); root.append(el); return el; };
const list = make("ul");
const load = () => fetch("/book/").then((r) => r.json()).then((rows) =>
  list.replaceChildren(...rows.map((row) => Object.assign(document.createElement("li"), { textContent: row.title }))));
const form = (fields, after, extra) => {
  const el = make("form");
  for (const name of fields) el.append(Object.assign(document.createElement("input"), { name, required: true,
    type: name === "pages" ? "number" : "text" }));
  if (extra) el.append(extra(el));
  el.append(Object.assign(document.createElement("button"), { textContent: "OK" }));
  el.onsubmit = async (event) => {
    event.preventDefault();
    const body = Object.fromEntries(new FormData(el));
    if (body.pages) body.pages = Number(body.pages);
    const answer = await fetch("/book/", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body) });
    if (answer.ok) { el.remove(); after(); }
  };
};
const addPages = (el) => Object.assign(document.createElement("button"), { type: "button", textContent: "+",
  onclick: () => el.prepend(Object.assign(document.createElement("input"), { name: "pages", type: "number" })) });
load();
if (route === "/") form(["title", "pages"], load);
if (route === "/stale") form(["title", "pages"], () => {});
if (route === "/incomplete") form(["title"], load);
if (route === "/in-two-steps") form(["title"], load, addPages);
if (route === "/behind-a-button") make("button", { textContent: "+", onclick: () => form(["title"], load) });
if (route === "/behind-a-link") {
  if (location.search) form(["title"], load);
  else make("a", { textContent: "+", href: "/behind-a-link?edit=new" });
}
const cancel = (el) => Object.assign(document.createElement("button"), { type: "button", textContent: "x",
  onclick: () => el.remove() });
if (route === "/with-cancel") form(["title"], load, cancel);
if (route === "/cancel-first") form(["title"], load, (el) => {
  const both = document.createDocumentFragment();
  both.append(cancel(el), addPages(el));
  return both;
});
if (route === "/read-only-field") form(["title"], load,
  () => Object.assign(document.createElement("input"), { readOnly: true }));
if (route === "/polls") { setInterval(() => fetch("/book/"), 200); form(["title"], load); }
if (route === "/not-listed") { list.remove(); form(["title", "pages"], () => {}); }
"""
_ROUTES = ("/", "/stale", "/incomplete", "/in-two-steps", "/behind-a-button", "/behind-a-link", "/not-listed",
           "/read-only-field", "/with-cancel", "/cancel-first", "/polls")


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    """The report on a generated backend (a Book needs a title and pages) and one form per screen."""
    return _library(tmp_path_factory.mktemp("forms") / "workspace", _PAGE, _ROUTES)


def _library(root, page, routes):
    from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
    from besser.generators.backend import BackendGenerator

    pytest.importorskip("fastapi")
    model = DomainModel(name="Library", types={
        Class(name="Book", attributes={Property(name="title", type=StringType),
                                       Property(name="pages", type=IntegerType)})})
    BackendGenerator(model=model, output_dir=str(root / "backend")).generate()
    (root / "frontend" / "dist" / "assets").mkdir(parents=True)
    (root / "frontend" / "src").mkdir()
    (root / "frontend" / "dist" / "index.html").write_text(
        '<!doctype html><div id="root"></div><script type="module" src="/assets/app.js"></script>')
    (root / "frontend" / "dist" / "assets" / "app.js").write_text(page)
    (root / "frontend" / "src" / "App.jsx").write_text(
        "<Routes>" + "".join(f'<Route path="{route}" element={{<p />}} />' for route in routes) + "</Routes>\n")
    with pytest.MonkeyPatch.context() as patch:
        return _run(root, patch)


def _about(report: dict, route: str) -> list[str]:
    return [issue for issue in report["issues"] if f" route {route}:" in issue]


@needs_browser
@pytest.mark.parametrize("route", ["/incomplete", "/with-cancel", "/behind-a-button", "/behind-a-link"])
def test_a_form_that_never_asks_for_a_required_field_is_a_warning(library, route):
    (issue,) = _about(library, route)
    assert issue.startswith(f"screen warning: [frontend] route {route}: the create form may be unable to save: with the "
                            "fields the check could fill in, POST /book/ answered 422 because the request has no 'pages'")
    # Not a blocker: a repair would change a working form whose value the check could not supply.
    assert _classify_issue(issue).severity == "warning"


@needs_browser
@pytest.mark.parametrize("route", ["/read-only-field", "/cancel-first"])
def test_a_form_the_check_could_not_complete_is_not_judged(library, route):
    assert _about(library, route) == []


@needs_browser
def test_a_page_that_never_goes_quiet_is_told_as_not_checked(library):
    assert not [form for form in library["forms"] if form["route"] == "/polls"]
    assert any("not checked: some create forms" in issue for issue in library["issues"])


@needs_browser
def test_a_list_that_shows_the_saved_record_only_after_a_reload_is_a_warning(library):
    (issue,) = _about(library, "/stale")
    assert issue.startswith("screen warning: [frontend] route /stale: the create form saved a record (POST /book/ ")
    assert "did not show it until it was loaded again" in issue
    assert _classify_issue(issue).severity == "warning"


@needs_browser
def test_forms_that_save_and_show_the_record_have_no_finding(library):
    submitted = {form["route"]: form for form in library["forms"]}
    for route in ("/", "/in-two-steps"):
        assert submitted[route]["shown"] is True
        assert _about(library, route) == []


@needs_browser
def test_a_page_that_never_lists_the_record_is_not_judged(library):
    submitted = {form["route"]: form for form in library["forms"]}
    assert submitted["/not-listed"]["shown_after_reload"] is False
    assert _about(library, "/not-listed") == []


def test_a_form_with_a_field_the_check_could_not_fill_is_not_judged():
    form = {"route": "/books", "path": "/book/", "status": 422, "missing": ["author"], "unfilled": 1}
    assert ui_probe._form_findings("[web]", ui_probe._Routes([], [], None, False, False), "web", [form]) == []


def test_one_page_behind_two_routes_is_told_once():
    routes = ui_probe._Routes([], [(r"^/books$", "src/Books.jsx"), (r"^/books/new$", "src/Books.jsx")],
                              None, False, False)
    forms = [{"route": route, "path": "/book/", "status": 200, "missing": [], "shown_after_reload": True}
             for route in ("/books", "/books/new")]
    assert len(ui_probe._form_findings("[web]", routes, "web", forms)) == 1


@needs_browser
def test_a_failed_second_form_to_the_same_collection_warns(tmp_path):
    page = _PAGE + '\nif (route === "/two") { form(["title", "pages"], load); form(["title"], load); }'
    report = _library(tmp_path / "workspace", page, ["/two"])
    assert [form["status"] for form in report["forms"] if form["route"] == "/two"] == [200, 422]
    (issue,) = _about(report, "/two")
    assert "request has no 'pages'" in issue
    assert _classify_issue(issue).severity == "warning"
