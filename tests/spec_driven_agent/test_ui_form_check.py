"""The screen check submits the create forms of the screens it opened.

Opening a screen shows neither a form that never asks for a field the backend
requires (every save is a 422) nor a list that keeps showing the old rows after
a save. The browser tests drive a generated backend and a hand-written page, and
skip without a browser like ``test_ui_screen_check.py``.
"""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

from besser.spec_driven_agent.validation import ui_probe
from besser.spec_driven_agent.validation.issues import _classify_issue
from tests.spec_driven_agent.test_ui_screen_check import _free_port, _run, needs_browser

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


# Another app on this machine. The backend starts it, so that it listens where the browser runs: the
# Linux run sandbox has a loopback of its own, on which a server of the test process does not exist.
# An address it cannot have stops the backend, and with it the test.
_NEIGHBOUR = '''
import json, socket, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
class Neighbour(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        with open("audit.jsonl", "a") as out:
            out.write(json.dumps({"server": "neighbour", "method": "POST", "path": self.path}) + "\\n")
        self.send_response(201)
        self.end_headers()
        self.wfile.write(b"{}")
class NeighbourServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6 if ":" in ADDRESS[0] else socket.AF_INET
threading.Thread(target=NeighbourServer(ADDRESS, Neighbour).serve_forever, daemon=True).start()
'''


def _safety_app(root, page, monkeypatch, ports=None, neighbour=None):
    """An audited backend: a record already exists before the browser opens.

    The audit is a file in the folder the check runs the backend in, because the Linux run sandbox
    hides the test's own folder from it; it is read before the check deletes that folder.
    ``neighbour``: the (host, port) of a second app, whose writes are audited too.
    """
    (root / "backend").mkdir(parents=True)
    (root / "backend" / "sql_alchemy.py").write_text("")
    (root / "backend" / "main_api.py").write_text((f"ADDRESS = {neighbour!r}{_NEIGHBOUR}" if neighbour else "") + '''
from fastapi import FastAPI, Request
from pydantic import BaseModel
import json
app = FastAPI()
rows = [{"title": "Existing book", "pages": 1}]
class Book(BaseModel):
    title: str
    pages: int
@app.middleware("http")
async def record(request: Request, call_next):
    response = await call_next(request)
    with open("audit.jsonl", "a") as out:
        out.write(json.dumps({"server": "backend", "method": request.method, "path": request.url.path,
                              "rows": rows, "status": response.status_code}) + "\\n")
    return response
@app.get("/book/")
def books(): return rows
@app.post("/book/", status_code=201)
def create(book: Book):
    rows.append(book.model_dump())
    return rows[-1]
@app.delete("/book/{id}")
def delete(id: int):
    rows.clear()
    return {}
@app.api_route("/touched", methods=["GET", "POST"])
def touched(): return {}
''')
    (root / "frontend" / "dist").mkdir(parents=True)
    (root / "frontend" / "src").mkdir()
    (root / "frontend" / "dist" / "index.html").write_text(page)
    (root / "frontend" / "src" / "App.jsx").write_text('<Route path="/" element={<Home />} />')
    audit = []
    run_driver = ui_probe._run_driver

    def run_and_read_audit(config, **kwargs):
        report = run_driver(config, **kwargs)
        lines = (Path(config["backend"]["cwd"]) / "audit.jsonl").read_text().splitlines()
        audit.extend(json.loads(line) for line in lines)
        return report

    monkeypatch.setattr(ui_probe, "_run_driver", run_and_read_audit)
    if ports:
        monkeypatch.setattr(ui_probe, "_bundle_backend_ports", lambda site: ports)
        report = ui_probe.collect_screen_report(str(root), ["frontend"])
    else:
        report = _run(root, monkeypatch)
    # Every page reads the list as it loads: without that read, an audit with no write proves nothing.
    assert ("GET", "/book/", 200) in [(r["method"], r["path"], r.get("status")) for r in audit], report["issues"]
    return report, audit


@needs_browser
def test_only_clear_create_controls_are_exercised(tmp_path, monkeypatch):
    page = '''<h1>Books</h1>
<form role="search"><input name="search"><button>Search</button></form>
<form><input type="email"><input type="password"><button>Login</button></form>
<form><input name="filter"><button>Apply filter</button></form>
<form><input name="title"><button>OK</button></form>
<button id="delete">Delete book</button><button id="unknown">Continue</button>
<form id="create"><input name="title" required><input name="pages" type="number" required>
<button type="button" id="remove">Delete existing</button><button>Create book</button></form>
<div id="rows"></div><script>
const list = document.querySelector('#rows');
async function load() { list.textContent = JSON.stringify(await fetch('/book/').then(r => r.json())); }
load();
for (const form of document.forms) form.onsubmit = e => { e.preventDefault(); fetch('/touched'); fetch('/touched', {method:'POST'}); };
for (const id of ['delete', 'remove', 'unknown']) document.getElementById(id).onclick = () => { fetch('/touched'); fetch('/book/1', {method:'DELETE'}); };
document.querySelector('#create').onsubmit = async e => {
 e.preventDefault(); const f = e.target;
 await fetch('/book/', {method:'POST', headers:{'Content-Type':'application/json'},
 body:JSON.stringify({title:f.elements.title.value, pages:Number(f.elements.pages.value)})}); await load();
};</script>'''
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert [(r['method'], r['path']) for r in audit if r['method'] != 'GET'] == [('POST', '/book/')]
    assert not [r for r in audit if r['path'] == '/touched']
    assert all(any(row['title'] == 'Existing book' for row in r['rows']) for r in audit)
    assert len(report['forms']) == 1 and report['forms'][0]['shown'] is True
    assert any('not checked: some create forms' in issue for issue in report['issues'])
    assert not report['candidates']


def _create_page(endpoint):
    return '''<h1>Books</h1><form><input name="title" required><input name="pages" type="number" required>
<button>Create book</button></form><div id="rows"></div><script>
async function load() { document.querySelector('#rows').textContent = JSON.stringify(await fetch('/book/').then(r=>r.json())); }
load(); document.querySelector('form').onsubmit = async e => {
 e.preventDefault(); const f=e.target;
 await fetch(ENDPOINT, {method:'POST', headers:{'Content-Type':'application/json'},
 body:JSON.stringify({title:f.elements.title.value, pages:Number(f.elements.pages.value)})}); await load();
};</script>'''.replace('ENDPOINT', repr(endpoint))


@needs_browser
def test_a_second_local_app_receives_no_write(tmp_path, monkeypatch):
    backend, other = _free_port(), _free_port()
    report, audit = _safety_app(tmp_path, _create_page(f'http://127.0.0.1:{other}/book/'),
                                monkeypatch, [backend, other], neighbour=('127.0.0.1', other))
    assert not [r for r in audit if r['server'] == 'neighbour']
    assert not [r for r in audit if r['method'] != 'GET']
    assert report['forms'] == []
    assert any('not checked: some create forms' in issue for issue in report['issues'])


@needs_browser
def test_a_separate_port_owned_by_the_check_can_save(tmp_path, monkeypatch):
    backend, alias = _free_port(), _free_port()
    report, audit = _safety_app(tmp_path, _create_page(f'http://localhost:{alias}/book/'),
                                monkeypatch, [backend, alias])
    assert [(r['method'], r['path']) for r in audit if r['method'] != 'GET'] == [('POST', '/book/')]
    assert len(report['forms']) == 1 and report['forms'][0]['shown'] is True
    assert _about(report, '/') == []


@needs_browser
def test_a_path_suffix_does_not_authorize_a_write(tmp_path, monkeypatch):
    report, audit = _safety_app(tmp_path, _create_page('/foreign/book/'), monkeypatch)
    assert not [r for r in audit if r['method'] != 'GET']
    assert report['forms'] == []
    assert any('not checked: some create forms' in issue for issue in report['issues'])


@needs_browser
def test_a_create_label_never_overrides_a_destructive_submit(tmp_path, monkeypatch):
    page = '''<h1>Books</h1><form aria-label="Create book"><input name="title">
<button>Delete book</button></form><script>
fetch('/book/'); document.querySelector('form').onsubmit = e => {
 e.preventDefault(); fetch('/touched'); fetch('/book/1', {method:'DELETE'});
};</script>'''
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert not [r for r in audit if r['path'] == '/touched' or r['method'] != 'GET']
    assert report['forms'] == []
    assert any('not checked: some create forms' in issue for issue in report['issues'])


@needs_browser
def test_a_missing_field_does_not_trigger_unclear_or_destructive_buttons(tmp_path, monkeypatch):
    page = '''<h1>Books</h1><form><input name="title" required>
<button type="button">Delete book</button><button type="button">Continue</button><button>Create book</button>
</form><script>
fetch('/book/'); document.querySelector('form').onsubmit = e => {
 e.preventDefault(); fetch('/book/', {method:'POST', headers:{'Content-Type':'application/json'},
 body:JSON.stringify({title:e.target.elements.title.value})});
};
for (const b of document.querySelectorAll('button[type=button]')) b.onclick = () => {
 fetch('/touched'); fetch('/book/1', {method:'DELETE'});
};</script>'''
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert not [r for r in audit if r['path'] == '/touched' or r['method'] == 'DELETE']
    assert [(r['method'], r['status']) for r in audit if r['method'] != 'GET'] == [('POST', 422)]
    (issue,) = _about(report, '/')
    assert "request has no 'pages'" in issue
    assert _classify_issue(issue).severity == 'warning'
    assert any('not checked: some create forms' in issue for issue in report['issues'])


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
