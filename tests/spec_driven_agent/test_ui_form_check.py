"""The screen check submits the create forms of the screens it opened.

Opening a screen shows neither a form that never asks for a field the backend
requires (every save is a 422) nor a list that keeps showing the old rows after
a save. The browser tests drive a generated backend and a hand-written page, and
skip without a browser like ``test_ui_screen_check.py``.

These tests mostly wait for a browser, and a test runner keeps a file on one worker, so they are spread
over the ``test_ui_form_*.py`` files. Add a slow test to the file of its subject, not here.
"""

from __future__ import annotations

import socket

import pytest

from besser.spec_driven_agent.validation import ui_probe
from besser.spec_driven_agent.validation.issues import _classify_issue
from besser.spec_driven_agent.validation.user_wording import user_sentence
from tests.spec_driven_agent.test_ui_screen_check import _free_port, _run, needs_browser
from tests.spec_driven_agent.ui_form_page import _BOOK, _about, _create_page, _not_checked, _safety_app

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
  el.append(Object.assign(document.createElement("button"), { textContent: "Create book" }));
  el.onsubmit = async (event) => {
    event.preventDefault();
    const body = Object.fromEntries(new FormData(el));
    if (body.pages) body.pages = Number(body.pages);
    const answer = await fetch("/book/", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body) });
    if (answer.ok) { el.remove(); after(); }
  };
};
const addPages = (el) => Object.assign(document.createElement("button"), { type: "button", textContent: "Add pages",
  onclick: () => el.prepend(Object.assign(document.createElement("input"), { name: "pages", type: "number" })) });
load();
if (route === "/") form(["title", "pages"], load);
if (route === "/stale") form(["title", "pages"], () => {});
if (route === "/incomplete") form(["title"], load);
if (route === "/in-two-steps") form(["title"], load, addPages);
if (route === "/behind-a-button") make("button", { textContent: "Add book", onclick: () => form(["title"], load) });
if (route === "/behind-a-link") {
  if (location.search) form(["title"], load);
  else make("a", { textContent: "Add book", href: "/behind-a-link?edit=new" });
}
const cancel = (el) => Object.assign(document.createElement("button"), { type: "button", textContent: "x",
  onclick: () => el.remove() });
if (route === "/with-cancel") form(["title"], load, cancel);
if (route === "/cancel-first") form(["title"], load, (el) => {
  const both = document.createDocumentFragment();
  both.append(cancel(el), addPages(el));
  return both;
});
if (route === "/polls") { setInterval(() => fetch("/book/"), 200); form(["title"], load); }
if (route === "/not-listed") { list.remove(); form(["title", "pages"], () => {}); }
"""
_ROUTES = ("/", "/stale", "/incomplete", "/in-two-steps", "/behind-a-button", "/behind-a-link", "/not-listed",
           "/with-cancel", "/cancel-first", "/polls")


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


@needs_browser
@pytest.mark.parametrize("route", ["/incomplete", "/with-cancel", "/behind-a-button", "/behind-a-link"])
def test_a_form_that_never_asks_for_a_required_field_is_a_warning(library, route):
    (issue,) = _about(library, route)
    assert issue.startswith(f"screen warning: [frontend] route {route}: the create form may be unable to save: with the "
                            "fields the check could fill in, POST /book/ answered 422 because the request has no 'pages'")
    # Not a blocker: a repair would change a working form whose value the check could not supply.
    assert _classify_issue(issue).severity == "warning"


@needs_browser
def test_a_page_that_never_goes_quiet_is_told_as_not_checked(library):
    assert not [form for form in library["forms"] if form["route"] == "/polls"]
    assert _not_checked(library)


@needs_browser
def test_a_list_that_shows_the_saved_record_only_after_a_reload_is_a_warning(library):
    (issue,) = _about(library, "/stale")
    assert issue.startswith("screen warning: [frontend] route /stale: the create form saved a record (POST /book/ ")
    assert "did not show it until it was loaded again" in issue
    assert _classify_issue(issue).severity == "warning"


@needs_browser
def test_forms_that_save_and_show_the_record_have_no_finding(library):
    submitted = {form["route"]: form for form in library["forms"]}
    for route in ("/", "/in-two-steps", "/cancel-first"):
        assert submitted[route]["shown"] is True
        assert _about(library, route) == []


@needs_browser
def test_a_page_that_never_lists_the_record_is_not_judged(library):
    submitted = {form["route"]: form for form in library["forms"]}
    assert submitted["/not-listed"]["shown_after_reload"] is False
    assert _about(library, "/not-listed") == []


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


@needs_browser
def test_a_second_local_app_receives_no_write(tmp_path, monkeypatch):
    backend, other = _free_port(), _free_port()
    report, audit = _safety_app(tmp_path, _create_page(f'http://127.0.0.1:{other}/book/'),
                                monkeypatch, [backend, other], neighbour=('127.0.0.1', other))
    assert not [r for r in audit if r['server'] == 'neighbour']
    assert not [r for r in audit if r['method'] != 'GET']
    assert report['forms'] == []
    assert _not_checked(report)


@needs_browser
def test_a_separate_port_owned_by_the_check_can_save(tmp_path, monkeypatch):
    backend, alias = _free_port(), _free_port()
    report, audit = _safety_app(tmp_path, _create_page(f'http://localhost:{alias}/book/'),
                                monkeypatch, [backend, alias])
    assert [(r['method'], r['path']) for r in audit if r['method'] != 'GET'] == [('POST', '/book/')]
    assert len(report['forms']) == 1 and report['forms'][0]['shown'] is True
    assert _about(report, '/') == []


@needs_browser
def test_a_save_that_starts_a_moment_after_the_click_is_seen(tmp_path, monkeypatch):
    later = f"await new Promise(done => setTimeout(done, 250)).then(() => ({_BOOK}))"
    report, _ = _safety_app(tmp_path, _create_page(body=later), monkeypatch)
    assert [(form["status"], form["shown"]) for form in report["forms"]] == [(201, True)]


@needs_browser
def test_new_tabs_and_workers_send_nothing_to_another_local_app(tmp_path, monkeypatch):
    backend, other = _free_port(), _free_port()
    there = f"http://127.0.0.1:{other}"
    page = f'''<h1>Books</h1><form target="_blank" method="post" action="{there}/form">
<input name="title" required><button>Create book</button></form><script>
fetch("/book/");
document.querySelector("form").addEventListener("submit", () => {{
  navigator.sendBeacon("{there}/beacon", "a");
  new WebSocket("ws://127.0.0.1:{other}/socket");
  new SharedWorker(URL.createObjectURL(new Blob(["fetch('{there}/worker', {{method: 'POST', body: 'a'}})"])));
}});</script>'''
    report, audit = _safety_app(tmp_path, page, monkeypatch, [backend], neighbour=("127.0.0.1", other))
    assert not [r for r in audit if r["server"] == "neighbour"]
    assert report["forms"] == [] and _not_checked(report)


@needs_browser
def test_a_window_a_button_opens_sends_nothing_to_another_local_app(tmp_path, monkeypatch):
    # A full browser, unlike the headless shell, blocks a window that no user's click opened.
    run_driver = ui_probe._run_driver
    monkeypatch.setattr(ui_probe, "_run_driver", lambda config, **kwargs: run_driver(
        {**config, "browser_args": [*config["browser_args"], "--disable-popup-blocking"]}, **kwargs))
    backend, other = _free_port(), _free_port()
    # The check closes the window once the page is quiet: a request of the page stays open until the window's
    # write to the backend is recorded, and the window sends that one after its write to the neighbour ended.
    page = f'''<h1>Books</h1><button onclick="window.open('/?window'); fetch('/after-touched')">New book</button>
<script>fetch("/book/");
const touch = (port) => fetch(`http://127.0.0.1:${{port}}/touched`, {{method: "POST", mode: "no-cors", body: "a"}});
if (location.search) touch({other}).catch(() => {{}}).then(() => touch({backend}));</script>'''
    report, audit = _safety_app(tmp_path, page, monkeypatch, [backend], neighbour=("127.0.0.1", other))
    assert [r["path"] for r in audit if r["server"] == "backend" and r["method"] == "POST"] == ["/touched"]
    assert not [r for r in audit if r["server"] == "neighbour"]
    assert report["forms"] == [] and _not_checked(report)


@needs_browser
def test_no_service_worker_is_installed_while_forms_are_tried(tmp_path, monkeypatch):
    extra = """addEventListener("submit", () => navigator.serviceWorker.register("/worker.js").then(
  () => fetch("/touched?installed"), () => fetch("/touched?refused")), true);"""
    (tmp_path / "frontend" / "dist").mkdir(parents=True)
    (tmp_path / "frontend" / "dist" / "worker.js").write_text("self.onfetch = () => {};")
    report, audit = _safety_app(tmp_path, _create_page(extra=extra), monkeypatch)
    assert {r["query"] for r in audit if r["path"] == "/touched"} == {"refused"}
    assert report["forms"][0]["shown"] is True


# The write limit is the form part's alone: these two are about the screens themselves.
@needs_browser
def test_a_screen_that_posts_while_loading_opens(tmp_path, monkeypatch):
    page = """<div id="root"></div><script>
fetch("/book/"); fetch("/session", {method: "POST"}).then(r => r.json()).catch(() => null).then(got =>
  setTimeout(() => { root.innerHTML = "<h1>Hello " + got.user + "</h1>"; }));</script>"""
    report, _ = _safety_app(tmp_path, page, monkeypatch)
    assert [screen["rendered"] for screen in report["screens"]] == [True]
    assert not report["candidates"] and not [i for i in report["issues"] if i.startswith("screen crash:")]
    assert not [issue for issue in report["issues"] if "nothing answered" in issue]


@needs_browser
@pytest.mark.parametrize("backend", ["broken", "none"])
def test_a_backend_that_is_not_there_does_not_blame_the_frontend(tmp_path, monkeypatch, backend):
    port = _free_port()
    (tmp_path / "frontend" / "dist").mkdir(parents=True)
    (tmp_path / "frontend" / "src").mkdir()
    (tmp_path / "frontend" / "dist" / "index.html").write_text(f"""<div id="root"></div><script>
fetch("http://localhost:{port}/book/").then(r => r.json()).catch(() => null).then(rows => setTimeout(() => {{
  root.innerHTML = "<h1>" + rows.length + "</h1>"; }}));</script>""")
    (tmp_path / "frontend" / "src" / "App.jsx").write_text('<Route path="/" element={<Home />} />')
    if backend == "broken":
        (tmp_path / "backend").mkdir()
        (tmp_path / "backend" / "sql_alchemy.py").write_text("")
        (tmp_path / "backend" / "main_api.py").write_text(
            "from fastapi import FastAPI\nimport not_installed_module\napp = FastAPI()\n")
    monkeypatch.setattr(ui_probe, "_bundle_backend_ports", lambda site: [port])
    report = ui_probe.collect_screen_report(str(tmp_path), ["frontend"])
    assert any("the page showed nothing (the app's backend was not reachable)" in i for i in report["issues"])
    assert not report["candidates"] and not [i for i in report["issues"] if i.startswith("screen crash:")]


@needs_browser
def test_localhost_does_not_send_writes_to_an_ipv6_neighbour(tmp_path, monkeypatch):
    try:
        with socket.socket(socket.AF_INET6) as sock:
            sock.bind(('::1', 0))
            port = sock.getsockname()[1]
    except OSError:
        pytest.skip('IPv6 loopback unavailable')
    report, audit = _safety_app(tmp_path, _create_page(f'http://localhost:{port}/book/'), monkeypatch, [port],
                                neighbour=('::1', port))
    assert not [r for r in audit if r['server'] == 'neighbour']
    assert [(r['method'], r['path']) for r in audit if r['method'] != 'GET'] == [('POST', '/book/')]
    assert len(report['forms']) == 1 and report['forms'][0]['shown'] is True


@needs_browser
def test_webrtc_sends_nothing_to_another_local_app(tmp_path, monkeypatch):
    backend, other = _free_port(), _free_port()
    # The later requests keep the page open while the connection looks for its addresses.
    extra = f"""document.forms[0].addEventListener("submit", () => {{
  const peer = new RTCPeerConnection({{iceServers: [{{urls: "stun:127.0.0.1:{other}"}}]}});
  peer.createDataChannel("x"); peer.createOffer().then((offer) => peer.setLocalDescription(offer));
  for (const ms of [300, 600, 900]) setTimeout(() => fetch("/book/"), ms); }});"""
    report, audit = _safety_app(tmp_path, _create_page(extra=extra), monkeypatch, [backend],
                                neighbour=("127.0.0.1", other))
    assert [form["shown"] for form in report["forms"]] == [True]
    assert not [r for r in audit if r["server"] == "neighbour"]


def test_what_a_form_did_is_told_as_that_and_not_as_an_opened_screen():
    routes = ui_probe._Routes([], [(r"^/books$", "src/Books.jsx")], None, False, False)
    refused, unseen = ui_probe._form_findings("[web]", routes, "web", [
        {"route": "/books", "path": "/book/", "status": 422, "missing": ["pages"], "form_id": "visible:0"},
        {"route": "/books", "path": "/book/", "status": 201, "missing": [], "shown_after_reload": True,
         "form_id": "visible:1"}])
    assert user_sentence(refused) == ("A form of the app may be unable to save: the backend refused it when it was "
                                      "filled in and submitted.")
    assert user_sentence(unseen) == ("A new record that a form of the app saved was shown only after the page was "
                                     "loaded again.")


@needs_browser
def test_each_of_five_frontends_gets_a_form_tried(tmp_path, monkeypatch):
    monkeypatch.setattr(ui_probe, "_FORMS_MIN_SECONDS", 30, raising=False)  # for a slow machine
    report, _ = _safety_app(tmp_path, _create_page(), monkeypatch, [_free_port()], frontends=5)
    assert [form["shown"] for form in report["forms"]] == [True] * 5
    assert not _not_checked(report)


@pytest.mark.parametrize("projects, wanted, given", [
    (1, [90], [60]), (2, [4, 90], [30, 56]), (5, [3] * 5, [15, 15, 18, 25.5, 48]),
    (5, [90] * 5, [15, 15, 15, 15, 0])], ids=["one", "a quick first", "five quick", "five slow"])
def test_the_forms_time_a_frontend_leaves_goes_to_the_next(tmp_path, monkeypatch, projects, wanted, given):
    got, left = [], iter(wanted)

    def probe(output, rel, browser, backend, model, deadline, seconds):
        got.append(seconds)
        return {"issues": [], "screens": [], "candidates": [], "forms": [], "forms_seconds": min(next(left), seconds)}

    monkeypatch.setattr(ui_probe, "find_browser", lambda: "chromium")
    monkeypatch.setattr(ui_probe, "_probe_project", probe)
    ui_probe.collect_screen_report(str(tmp_path), ["web"] * projects)
    assert got == given


@needs_browser
def test_an_app_without_a_form_whose_time_runs_out_has_no_note_about_forms(tmp_path, monkeypatch):
    monkeypatch.setattr(ui_probe, "FORMS_SECONDS", 5)
    report, _ = _safety_app(tmp_path, '<h1>Books</h1><script>fetch("/book/")</script>', monkeypatch)
    assert not _not_checked(report)
    assert any("not checked: some screens for create forms" in issue for issue in report["issues"])
