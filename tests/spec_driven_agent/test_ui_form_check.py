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
from besser.spec_driven_agent.validation.user_wording import user_sentence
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


def _not_checked(report: dict) -> bool:
    return any("not checked: some create forms" in issue for issue in report["issues"])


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


# Another app on this machine. The backend starts it, so that it listens where the browser runs: the
# Linux run sandbox has a loopback of its own, on which a server of the test process does not exist.
# An address it cannot have stops the backend, and with it the test.
_NEIGHBOUR = '''
import json, socket, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
class Neighbour(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        with open("audit.jsonl", "a") as out:
            out.write(json.dumps({"server": "neighbour", "method": self.command, "path": self.path}) + "\\n")
        self.send_response(201)
        self.end_headers()
        self.wfile.write(b"{}")
    do_GET = do_POST
class NeighbourServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6 if ":" in ADDRESS[0] else socket.AF_INET
threading.Thread(target=NeighbourServer(ADDRESS, Neighbour).serve_forever, daemon=True).start()
datagrams = socket.socket(NeighbourServer.address_family, socket.SOCK_DGRAM)
datagrams.bind(ADDRESS)
def listen():
    while datagrams.recvfrom(4096):
        with open("audit.jsonl", "a") as out:
            out.write(json.dumps({"server": "neighbour", "method": "UDP", "path": ""}) + "\\n")
threading.Thread(target=listen, daemon=True).start()
'''


def _safety_app(root, page, monkeypatch, ports=None, neighbour=None, frontends=1):
    """An audited backend: a record already exists before the browser opens.

    The audit is a file in the folder the check runs the backend in, because the Linux run sandbox
    hides the test's own folder from it; it is read before the check deletes that folder.
    ``neighbour``: the (host, port) of a second app, whose writes are audited too.
    ``frontends``: how many times the frontend is checked, as that many frontends would be.
    """
    (root / "backend").mkdir(parents=True)
    (root / "backend" / "sql_alchemy.py").write_text("")
    (root / "backend" / "main_api.py").write_text((f"ADDRESS = {neighbour!r}{_NEIGHBOUR}" if neighbour else "") + '''
from datetime import date, datetime
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from types import SimpleNamespace
import asyncio, enum, json, os
app = FastAPI()
touched_and_recorded = asyncio.Event()
rows = [{"title": "Existing book", "pages": 1}]
taken = {1}
class Book(BaseModel):
    title: str
    pages: int
@app.middleware("http")
async def record(request: Request, call_next):
    response = await call_next(request)
    with open("audit.jsonl", "a") as out:
        out.write(json.dumps({"server": "backend", "method": request.method, "path": request.url.path, "query": request.url.query,
                              "rows": rows, "status": response.status_code}) + "\\n")
    if request.url.path == "/touched": touched_and_recorded.set()
    return response
@app.get("/book/")
def books(): return rows
listeners = []
@app.websocket("/live")
async def live(listener: WebSocket):
    await listener.accept()
    listeners.append(listener)
    try:
        await listener.receive_text()
    except WebSocketDisconnect:
        listeners.remove(listener)
@app.post("/book/", status_code=201)
async def create(book: Book):
    rows.append(book.model_dump())
    for listener in listeners: await listener.send_json(rows)
    return rows[-1]
@app.delete("/book/{id}")
def delete(id: int):
    rows.clear()
    return {}
@app.api_route("/touched", methods=["GET", "POST"])
def touched(): return {}
@app.get("/after-touched")
async def after_touched(): await touched_and_recorded.wait()
@app.api_route("/answers/{status}", methods=["GET", "POST"])
def answers(status: int, detail: str = "no"):
    if status == 500: print("AttributeError: 'Book' object has no attribute 'isbn'", flush=True)
    return JSONResponse({"detail": detail}, status, {"Location": "/answers/500"} if status == 303 else {})
@app.get("/slow")
async def slow(): await asyncio.sleep(3)
@app.post("/raises")
def raises(message: str): raise RuntimeError(message)
# What a backend does by hand with a text it was sent.
PARSERS = {"date": lambda text: datetime.strptime(text, "%d/%m/%Y"), "choice": enum.Enum("Status", "OPEN DONE").__getitem__,
           "parts": lambda text: text.split("/")[2], "record": lambda text: {}.get(text).price,
           "number": int}
@app.post("/parse/{how}", status_code=201)
def parse(how: str, body: dict):
    PARSERS[how](body["text"])
    rows.append({"title": body["title"], "pages": 1})
@app.post("/caught")
def caught(body: dict):
    try: int(body["title"] + "x")
    except ValueError: return JSONResponse({"detail": "Could not save the book"}, 500)
class IntegrityError(Exception): pass
class StatementError(Exception): pass
def rates(): return {"error": "service not reachable"}
@app.post("/bug/{kind}")
def bug(kind: str, body: dict):
    if kind == "attribute": return body.titel
    if kind == "key": return body["titel"]
    if kind == "setting":
        os = SimpleNamespace(environ={})  # the middleware prints a second KeyError of the real one
        return os.environ["SMTP_HOST"]
    if kind == "service": return rates()["rate"]
    if kind == "sqlite":
        try: raise TypeError("SQLite DateTime type only accepts Python datetime and date objects as input.")
        except TypeError as error: raise StatementError(f"(builtins.TypeError) {error}") from error
    if kind == "parts": return rows.append({"title": body["title"], "pages": len(body["writers"])})
    if kind == "argument": return Book.model_validate(body, tittel=1)
    raise IntegrityError("(sqlite3.IntegrityError) NOT NULL constraint failed: book.color\\n"
                         f"[SQL: INSERT INTO book (title) VALUES (?)]\\n[parameters: ('{body['title']}',)]")
@app.post("/room/", status_code=201)
def room(body: dict):
    if body["pages"] not in (101, 102): raise HTTPException(404)
@app.post("/stops")
def stops(): os._exit(1)
@app.websocket("/closes")
async def closes(listener: WebSocket):
    await listener.accept()
    await listener.close(1008)
enrolled = {("1", "1")}
@app.post("/enrolment/", status_code=201)
def enrol(body: dict):
    pair = (body["student"], body["course"])
    if pair in enrolled: return JSONResponse({"detail": "This enrolment exists already"}, 409)
    enrolled.add(pair)
@app.post("/trip/", status_code=201)
def trip(body: dict):
    if body["end"] <= body["start"]: return JSONResponse({"detail": "The end must be after the start"}, 400)
    rows.append({"title": body["title"], "pages": 1})
class Visit(BaseModel):
    title: str
    color: str
@app.post("/visit/", status_code=201)
def visit(body: Visit): rows.append({"title": body.title, "pages": 1})
class Loan(BaseModel):
    title: str
    due: date
@app.post("/loan/", status_code=201)
def loan(body: Loan): rows.append({"title": body.title, "pages": 1})
class Task(BaseModel):
    title: str
    project_id: int
@app.post("/task/", status_code=201)
def task(body: Task): pass
class Note(BaseModel):
    title: str
    owner_id: int
@app.post("/note/", status_code=201)
def note(body: Note): pass
@app.post("/novel/", status_code=201)
def novel(body: dict):
    if not body.get("writers"): return JSONResponse({"detail": "At least 1 Writer(s) required"}, 400)
    rows.append({"title": body["title"], "pages": 1})
@app.post("/code/", status_code=201)
def code(book: Book):
    if not book.title.isdigit() or book.pages in taken: return JSONResponse({"detail": "taken"}, 409)
    taken.add(book.pages)
    rows.append(book.model_dump())
    return rows[-1]
@app.post("/session")
def session(): return {"user": "Guest"}
''')
    (root / "frontend" / "dist").mkdir(parents=True, exist_ok=True)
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
        report = ui_probe.collect_screen_report(str(root), ["frontend"] * frontends)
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
<form id="searchForm"><input name="q"><button>New results</button></form>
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
    assert _not_checked(report)
    assert not report['candidates']


_BOOK = "{title: f.elements.title.value, pages: Number(f.elements.pages.value)}"
_CREATE = '''<form><input name="title" required><input name="pages" type="number" required>
<button>Create book</button></form>'''


def _create_page(endpoint="/book/", body=_BOOK, after="load()", form=_CREATE, extra=""):
    return f'''<h1>Books</h1>{form}<div id="rows"></div><script>
const post = (url, body) => fetch(url, {{method: "POST", headers: {{"Content-Type": "application/json"}},
  body: JSON.stringify(body)}});
async function load() {{ document.querySelector("#rows").textContent = JSON.stringify(await fetch("/book/").then(r => r.json())); }}
load(); document.querySelector("form").onsubmit = async e => {{
 e.preventDefault(); const f = e.target; await post({endpoint!r}, {body}); await {after}; }};
{extra}</script>'''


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
@pytest.mark.parametrize("endpoint, body, status", [
    ("/answers/500", _BOOK, 500), ("/no/such/route", _BOOK, 404),
    ("/bug/attribute", _BOOK, 500), ("/bug/key", _BOOK, 500), ("/bug/argument", _BOOK, 500), ("/bug/column", _BOOK, 500),
    ("/book/", '{title: f.elements.title.value, pages: "many"}', 422),
    ("/book/", "{title: null, pages: 1}", 422)])
def test_a_refused_create_form_is_a_warning_with_the_status(tmp_path, monkeypatch, endpoint, body, status):
    report, _ = _safety_app(tmp_path, _create_page(endpoint, body), monkeypatch)
    (issue,) = _about(report, "/")
    assert f"the create form may be unable to save: with the fields the check could fill in, POST {endpoint} " \
           f"answered {status}" in issue
    assert _classify_issue(issue).severity == "warning"
    assert not report["candidates"] and not _not_checked(report)


@needs_browser
@pytest.mark.parametrize("page", [
    _create_page("/answers/500", after="f.remove()"),
    f'''<h1>Books</h1>{_CREATE.replace("<form>", '<form method="post" action="/answers/500">')}
<script>fetch("/book/")</script>'''], ids=["closes", "loads a page"])
def test_a_refused_form_that_is_gone_afterwards_is_still_a_warning(tmp_path, monkeypatch, page):
    report, _ = _safety_app(tmp_path, page, monkeypatch)
    (issue,) = _about(report, "/")
    assert "POST /answers/500 answered 500" in issue


@needs_browser
def test_a_save_that_starts_a_moment_after_the_click_is_seen(tmp_path, monkeypatch):
    later = f"await new Promise(done => setTimeout(done, 250)).then(() => ({_BOOK}))"
    report, _ = _safety_app(tmp_path, _create_page(body=later), monkeypatch)
    assert [(form["status"], form["shown"]) for form in report["forms"]] == [(201, True)]


@needs_browser
def test_a_refused_form_with_a_field_the_check_cannot_fill_is_told_as_not_checked(tmp_path, monkeypatch):
    form = _CREATE.replace("<button>", '<input name="due" readonly><button>')
    report, _ = _safety_app(tmp_path, _create_page("/answers/400", form=form), monkeypatch)
    assert _about(report, "/") == []
    assert _not_checked(report)


@needs_browser
def test_a_form_that_saves_only_other_values_has_no_finding(tmp_path, monkeypatch):
    # Text where the backend wants digits, and a number an existing record has.
    report, audit = _safety_app(tmp_path, _create_page("/code/"), monkeypatch)
    assert [r["status"] for r in audit if r["method"] == "POST"] == [409, 201]
    assert _about(report, "/") == [] and not _not_checked(report)


@needs_browser
def test_a_post_the_screen_sends_by_itself_is_not_the_forms(tmp_path, monkeypatch):
    # While loading, on a timer that ends during the submit, and while a field is typed in.
    extra = """post("/answers/500", {}); setTimeout(() => post("/answers/500", {}), 700);
document.querySelector("input").oninput = () => setTimeout(() => post("/answers/500", {}), 150);"""
    report, audit = _safety_app(tmp_path, _create_page(extra=extra), monkeypatch)
    assert [r for r in audit if r["path"] == "/answers/500"]
    assert [(form["path"], form["status"], form["shown"]) for form in report["forms"]] == [("/book/", 201, True)]
    assert not [issue for issue in report["issues"] if "create form" in issue]


@needs_browser
def test_a_form_that_sends_nothing_is_told_as_not_checked(tmp_path, monkeypatch):
    extra = """document.querySelector("form").onsubmit = e => { e.preventDefault(); };
setTimeout(() => post("/answers/500", {}), 700);"""
    report, _ = _safety_app(tmp_path, _create_page(extra=extra), monkeypatch)
    assert not [issue for issue in report["issues"] if "may be unable to save" in issue]
    assert report["forms"] == [] and _not_checked(report)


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


@needs_browser
def test_a_plus_sign_and_other_buttons_leave_a_create_form_clear(tmp_path, monkeypatch):
    form = _CREATE.replace("Create book", "+ Add book") + "<button>Refresh</button><button>Delete book</button>"
    report, audit = _safety_app(tmp_path, _create_page(form=form), monkeypatch)
    assert [(r["method"], r["path"]) for r in audit if r["method"] != "GET"] == [("POST", "/book/")]
    assert report["forms"][0]["shown"] is True and not _not_checked(report)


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
def test_a_create_label_never_overrides_a_destructive_submit(tmp_path, monkeypatch):
    page = '''<h1>Books</h1><form aria-label="Create book"><input name="title">
<button>Delete book</button></form><script>
fetch('/book/'); document.querySelector('form').onsubmit = e => {
 e.preventDefault(); fetch('/touched'); fetch('/book/1', {method:'DELETE'});
};</script>'''
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert not [r for r in audit if r['path'] == '/touched' or r['method'] != 'GET']
    assert report['forms'] == []
    assert _not_checked(report)


@needs_browser
def test_a_missing_field_does_not_trigger_unclear_or_destructive_buttons(tmp_path, monkeypatch):
    page = '''<h1>Books</h1><form><input name="title" required>
<button type="button">Delete book</button><button type="button">Help</button><button>Create book</button>
<p role="alert"></p>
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
    assert {(r['method'], r['path'], r['status']) for r in audit if r['method'] != 'GET'} == {('POST', '/book/', 422)}
    (issue,) = _about(report, '/')
    assert "request has no 'pages'" in issue
    assert _classify_issue(issue).severity == 'warning'
    assert not _not_checked(report)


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


_WAITS = _CREATE.replace("<button>", "<button disabled>")
_ENABLES = """document.forms[0].oninput = () => {
  document.querySelector("form button").disabled = !document.forms[0].checkValidity(); };"""


@needs_browser
@pytest.mark.parametrize("endpoint, after, told", [
    ("/answers/500", "load()", "POST /answers/500 answered 500"),
    ("/book/", "null", "did not show it until it was loaded again")], ids=["refused", "stale"])
def test_a_form_whose_button_waits_for_its_fields_is_tried(tmp_path, monkeypatch, endpoint, after, told):
    page = _create_page(endpoint, after=after, form=_WAITS, extra=_ENABLES)
    report, _ = _safety_app(tmp_path, page, monkeypatch)
    (issue,) = _about(report, "/")
    assert told in issue and _classify_issue(issue).severity == "warning"
    assert not _not_checked(report)


@needs_browser
def test_a_form_whose_button_stays_disabled_is_told_as_not_checked(tmp_path, monkeypatch):
    report, audit = _safety_app(tmp_path, _create_page(form=_WAITS), monkeypatch)
    assert not [r for r in audit if r["method"] != "GET"]
    assert report["forms"] == [] and _not_checked(report)


@needs_browser
@pytest.mark.parametrize("control", [
    "<nav><button>New book</button></nav>", "<ul><li><button>Add book</button></li></ul>",
    "<table><tr><td><button>Add book</button></td></tr></table>", "<button disabled>New book</button>",
    "<form><button type=button>New book</button></form>"], ids=["nav", "list", "table", "disabled", "form"])
def test_a_create_button_that_is_not_pressed_is_told_as_not_checked(tmp_path, monkeypatch, control):
    page = f"""<h1>Books</h1>{control}<script>fetch("/book/");
document.querySelector("button").onclick = () => fetch("/touched", {{method: "POST"}});</script>"""
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert not [r for r in audit if r["path"] == "/touched"]
    assert _not_checked(report)


# ``show(slot, label, url)`` puts a create form into a slot; ``url`` answers its save.
_SLOTS = """<h1>Library</h1>%s<div id="above"></div><div id="below"></div><div id="rows"></div><script>
const load = async () => { rows.textContent = await fetch("/book/").then(r => r.text()); }; load();
const show = (slot, label, url, extra = "") => {
  slot.innerHTML = `<form><input name="title" required>${extra}<button disabled>${label}</button></form>`;
  const form = slot.firstChild;
  form.oninput = () => { form.lastChild.disabled = !form.checkValidity(); };
  form.onsubmit = async (event) => { event.preventDefault(); await fetch(url, {method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({title: form.elements.title.value, pages: 1})}); load(); };
};
%s</script>"""


@needs_browser
def test_a_button_is_not_pressed_beside_a_create_form(tmp_path, monkeypatch):
    # The form it opens stands above the one that was there.
    page = _SLOTS % ('<button id="author">New author</button>', """show(below, "Create book", "/book/");
author.onclick = () => show(above, "Create author", "/answers/500");""")
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert [(form["form_id"], form["path"], form["shown"]) for form in report["forms"]] == [("visible:0", "/book/", True)]
    assert len([r for r in audit if r["method"] == "POST"]) == 1
    assert _not_checked(report)


@needs_browser
def test_a_form_that_was_open_before_the_press_is_not_the_buttons(tmp_path, monkeypatch):
    # The page keeps the first button's form open on the next visit; the second button's form cannot save.
    page = _SLOTS % ('<button id="author">New author</button><button id="editor">New editor</button>', """
author.onclick = () => { localStorage.kept = 1; show(above, "Create author", "/book/"); };
if (localStorage.kept) author.onclick();
editor.onclick = () => show(below, "Create editor", "/answers/500");""")
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert [(form["form_id"], form["path"]) for form in report["forms"]] == [("0:0", "/book/")]
    assert len([r for r in audit if r["method"] == "POST"]) == 1
    assert _not_checked(report)


@needs_browser
@pytest.mark.parametrize("hide", ["", "below.hidden = true;"], ids=["above it", "in its place"])
def test_a_refused_form_whose_button_opens_another_form_is_still_a_warning(tmp_path, monkeypatch, hide):
    page = _SLOTS % ("", """
show(below, "Create book", "/answers/500", '<button type="button" id="author">New author</button>');
author.onclick = () => { show(above, "Create author", "/book/"); %s };""" % hide)
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert {r["path"] for r in audit if r["method"] == "POST"} == {"/answers/500"}
    (issue,) = _about(report, "/")
    assert "POST /answers/500 answered 500" in issue


@needs_browser
@pytest.mark.parametrize("button, pressed", [
    ('<button id="author" title="Shortcut: N">New author</button>', True),
    ('<button id="author" aria-label="Open the author form">New author</button>', True),
    ('<button id="author"><span class="material-icons">add</span>New author</button>', True),
    ('<button id="author"><span class="material-icons">event</span> New author</button>', True),
    ('<button id="author"><svg><title>Plus</title></svg>New author</button>', True),
    ('<button id="author"><svg width="9" height="9"><title>New author</title></svg></button>', True),
    ('<button id="author"><span class="material-icons">library_add</span>new author</button>', True),
    ('<button id="author"><span class="material-icons">edit_note</span>New author</button>', False),
    ('<button id="author" title="Search first">New author</button>', False),
], ids=["title", "aria-label", "icon", "icon and space", "svg title", "only an svg title", "icon and lowercase text",
        "icon that says edit", "title that says search"])
def test_what_comes_before_a_buttons_text_does_not_hide_it(tmp_path, monkeypatch, button, pressed):
    page = _SLOTS % (button, 'author.onclick = () => show(below, "Create author", "/answers/500");')
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert bool([r for r in audit if r["path"] == "/answers/500"]) == pressed == bool(_about(report, "/"))
    assert _not_checked(report) != pressed


@needs_browser
def test_a_submit_button_with_a_tooltip_is_tried(tmp_path, monkeypatch):
    form = _CREATE.replace("<button>", '<button title="Ctrl+Enter">')
    report, _ = _safety_app(tmp_path, _create_page(form=form), monkeypatch)
    assert [(form["status"], form["shown"]) for form in report["forms"]] == [(201, True)]
    assert not _not_checked(report)


@needs_browser
def test_a_submit_button_outside_its_form_is_not_one_left_out(tmp_path, monkeypatch):
    form = '<form id="new"><input name="title" required></form><button form="new">Create book</button>'
    report, _ = _safety_app(tmp_path, _create_page(body="{title: f.elements.title.value, pages: 1}", form=form),
                            monkeypatch)
    assert [form["shown"] for form in report["forms"]] == [True]
    assert not _not_checked(report)


_LIVE = """const live = new WebSocket("ws://" + %s + "/live");
live.onmessage = (event) => { document.querySelector("#rows").textContent = event.data; };"""


@needs_browser
def test_a_list_that_a_websocket_keeps_up_to_date_has_no_finding(tmp_path, monkeypatch):
    pytest.importorskip("websockets")
    port = _free_port()
    page = _create_page(after="null", extra=_LIVE % f'"localhost:{port}"')
    report, _ = _safety_app(tmp_path, page, monkeypatch, [port])
    assert [form["shown"] for form in report["forms"]] == [True]
    assert _about(report, "/") == [] and not _not_checked(report)


@needs_browser
def test_a_list_whose_websocket_cannot_connect_is_told_as_not_checked(tmp_path, monkeypatch):
    # The web app's own server does not forward it.
    report, audit = _safety_app(tmp_path, _create_page(after="null", extra=_LIVE % "location.host"), monkeypatch)
    assert [r["status"] for r in audit if r["method"] == "POST"] == [201]
    assert _about(report, "/") == [] and _not_checked(report)


@needs_browser
def test_a_plural_label_is_no_create_label(tmp_path, monkeypatch):
    page = """<h1>Books</h1><form id="filters"><input name="genre"><button>Add</button></form>
<button>Add filters</button><script>fetch("/book/");
const touch = (event) => { event.preventDefault(); fetch("/touched"); };
document.forms[0].onsubmit = touch; document.querySelectorAll("button")[1].onclick = touch;</script>"""
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert not [r for r in audit if r["path"] == "/touched"]
    assert report["forms"] == []


@needs_browser
def test_text_a_form_already_holds_is_kept(tmp_path, monkeypatch):
    form = '<form><input name="title" required><input name="currency" value="EUR"><button>Create book</button></form>'
    body = '{title: f.elements.currency.value === "EUR" ? f.elements.title.value : null, pages: 1}'
    report, _ = _safety_app(tmp_path, _create_page(body=body, form=form), monkeypatch)
    assert [(form["status"], form["shown"]) for form in report["forms"]] == [(201, True)]


@needs_browser
def test_a_page_without_a_form_that_polls_adds_no_note(tmp_path, monkeypatch):
    page = '<h1>Books</h1><button>Refresh</button><script>setInterval(() => fetch("/book/"), 200)</script>'
    report, _ = _safety_app(tmp_path, page, monkeypatch)
    assert any("did not settle" in issue for issue in report["issues"])
    assert not _not_checked(report)


@needs_browser
def test_a_word_before_a_capital_letter_is_no_icon(tmp_path, monkeypatch):
    page = """<h1>Trips</h1><button>visit New York</button><script>fetch("/book/");
document.querySelector("button").onclick = () => fetch("/touched");</script>"""
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert not [r for r in audit if r["path"] == "/touched"]
    assert not _not_checked(report)


# Every saved record adds a card with a control of its own above "New member", which fails for every user.
_CARDS = """<h1>Studio</h1><div id="project"></div><div id="cards"></div><div id="member"></div><script>
const control = (label) => INLINE ? `<form><input name="title" required><button>${label}</button></form>`
  : `<div><button type="button">${label}</button></div>`;
const url = (label) => label === "New member" ? "/answers/500" : "/book/";
const load = async () => { cards.innerHTML = (await fetch("/book/").then(r => r.json())).map((book) =>
  `<section><p>${book.title}</p>${control("Add task")}</section>`).join(""); };
project.innerHTML = control("New project"); member.innerHTML = control("New member"); load();
onclick = ({ target }) => { if (target.type === "button") target.parentNode.innerHTML =
  `<form data-of="${target.innerText}"><input name="title" required><button>Create it</button></form>`; };
onsubmit = async (event) => { event.preventDefault(); const form = event.target;
  await fetch(url(form.dataset.of || form.innerText.trim()), {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({title: form.elements.title.value, pages: 1})}); load(); };</script>"""


@needs_browser
@pytest.mark.parametrize("inline", ["true", "false"], ids=["forms", "buttons"])
def test_a_saved_record_that_adds_forms_does_not_hide_the_next_one(tmp_path, monkeypatch, inline):
    report, _ = _safety_app(tmp_path, _CARDS.replace("INLINE", inline), monkeypatch)
    assert [form["path"] for form in report["forms"]] == ["/book/", "/book/", "/answers/500"]
    (issue,) = _about(report, "/")
    assert "POST /answers/500 answered 500" in issue


@needs_browser
def test_the_same_form_on_every_row_is_tried_once(tmp_path, monkeypatch):
    rows = '<form><input name="text" required><button disabled>Add comment</button></form>' * 5
    page = _create_page("/answers/500").replace("<h1>Books</h1>", "<h1>Books</h1>" + rows).replace(
        'document.querySelector("form")', "document.forms[5]")
    report, _ = _safety_app(tmp_path, page, monkeypatch)
    assert any("POST /answers/500 answered 500" in issue for issue in _about(report, "/"))
    assert _not_checked(report)


@needs_browser
def test_a_form_that_saves_its_parts_first_has_no_finding(tmp_path, monkeypatch):
    form = """<form><input name="title" required><span id="parts"></span>
<button type="button" id="add">Add writer</button><button>Create novel</button></form>"""
    extra = """add.onclick = () => parts.insertAdjacentHTML("beforeend", '<input class="writer" required>');
document.forms[0].onsubmit = async e => { e.preventDefault(); const f = e.target, writers = [];
  for (const writer of f.querySelectorAll(".writer")) { await post("/book/", {title: writer.value, pages: 2}); writers.push(1); }
  if ((await post("/novel/", {title: f.elements.title.value, writers})).ok) await load(); };"""
    report, audit = _safety_app(tmp_path, _create_page(form=form, extra=extra), monkeypatch)
    assert [(r["path"], r["status"]) for r in audit if r["method"] == "POST"] == [
        ("/novel/", 400), ("/book/", 201), ("/novel/", 201)]
    assert [(form["path"], form["status"], form["shown"]) for form in report["forms"]] == [("/novel/", 201, True)]
    assert _about(report, "/") == [] and not _not_checked(report)


@needs_browser
def test_a_form_that_saved_although_a_part_was_refused_is_told_as_not_checked(tmp_path, monkeypatch):
    # Without a part the save is a 500; with one it is saved, and the part itself is a duplicate.
    form = """<form><input name="title" required><span id="parts"></span>
<button type="button" id="add">Add writer</button><button>Create novel</button></form>"""
    extra = """add.onclick = () => parts.insertAdjacentHTML("beforeend", '<input class="writer" required>');
document.forms[0].onsubmit = async e => { e.preventDefault(); const f = e.target, parts = f.querySelectorAll(".writer");
  for (const part of parts) await post("/answers/409", {name: part.value});
  await post("/bug/parts", {title: f.elements.title.value, writers: parts.length ? [1] : undefined}); };"""
    report, audit = _safety_app(tmp_path, _create_page(form=form, extra=extra), monkeypatch)
    assert ("/bug/parts", 200) in [(r["path"], r["status"]) for r in audit]
    assert _about(report, "/") == [] and _not_checked(report)


@needs_browser
def test_a_part_that_another_form_adds_is_told_as_not_checked(tmp_path, monkeypatch):
    page = _SLOTS % ("", """
show(below, "Create novel", "/novel/", '<button type="button" id="writer">Add writer</button>');
writer.onclick = () => show(above, "Create writer", "/book/");""")
    report, _ = _safety_app(tmp_path, page, monkeypatch)
    assert _about(report, "/") == [] and _not_checked(report)


def _fields(*inputs, label="Create book"):
    return f"<form>{''.join(inputs)}<button>{label}</button></form>"


_TITLE = '<input name="title" required>'
_ALL = "Object.fromEntries(new FormData(f))"


@needs_browser
@pytest.mark.parametrize("kind, first, second", [
    ("date", "start", "end"), ("date", "end", "start"), ("datetime-local", "start", "end"), ("time", "start", "end"),
    ("month", "start", "end"), ("week", "start", "end"), ('date" min="2029-12-24', "start", "end")],
    ids=["date", "end first", "datetime", "time", "month", "week", "date with a minimum"])
def test_a_form_that_asks_for_a_later_end_is_saved(tmp_path, monkeypatch, kind, first, second):
    form = _fields(_TITLE, *(f'<input type="{kind}" name="{name}" required>' for name in (first, second)))
    report, _ = _safety_app(tmp_path, _create_page("/trip/", _ALL, form=form), monkeypatch)
    assert [(form["status"], form["shown"]) for form in report["forms"]] == [(201, True)]
    assert _about(report, "/") == [] and not _not_checked(report)


@needs_browser
@pytest.mark.parametrize("field", [
    '<label>Color<input></label>', "<div><label>Color</label><input></div>", "<p>Color</p><input>",
    "<div><label>Color</label><div><input></div></div>", "<div><input><label>Color</label></div>"],
    ids=["around", "before", "paragraph", "before its box", "after"])
def test_a_field_the_form_shows_and_does_not_send_is_a_warning(tmp_path, monkeypatch, field):
    form = _fields(_TITLE, field, "<button type=button>Close</button>")
    body = "{title: f.elements.title.value, colour: f.elements[1].value}"
    report, _ = _safety_app(tmp_path, _create_page("/visit/", body, form=form), monkeypatch)
    (issue,) = _about(report, "/")
    assert "request has no 'color'" in issue


# The backend sends a POST without the last slash on to the route with it (307, the POST is repeated).
@needs_browser
@pytest.mark.parametrize("body, status", [(_BOOK, 201), ("{title: f.elements.title.value}", 422)])
def test_a_save_that_is_sent_on_is_judged_by_its_last_answer(tmp_path, monkeypatch, body, status):
    report, audit = _safety_app(tmp_path, _create_page("/book", body), monkeypatch)
    assert ("/book", 307) in [(r["path"], r["status"]) for r in audit if r["method"] == "POST"]
    assert [form["status"] for form in report["forms"]] == [status]
    assert bool(_about(report, "/")) == (status == 422)


def _choice(name, *values):
    return f'<select name="{name}" required><option value="">Choose</option>' + "".join(
        f'<option value="{value}">No. {value}</option>' for value in values) + "</select>"


@needs_browser
@pytest.mark.parametrize("values, saved", [((1,), []), ((1, 2), [201])], ids=["one pair", "another pair"])
def test_a_pair_of_records_that_exists_already_is_no_warning(tmp_path, monkeypatch, values, saved):
    form = _fields(_choice("student", *values), _choice("course", *values), label="Add enrolment")
    report, _ = _safety_app(tmp_path, _create_page("/enrolment/", _ALL, form=form), monkeypatch)
    assert [form["status"] for form in report["forms"]] == saved
    assert _about(report, "/") == [] and _not_checked(report) != bool(saved)


@needs_browser
@pytest.mark.parametrize("endpoint", [
    "/answers/400?detail=Relationship already exists", "/answers/400?detail=At least 10 characters required",
    "/answers/400?detail=At least 2 pages required", "/answers/401", "/answers/403", "/answers/404?detail=Coupon not found",
    "/answers/400?detail=At least one item is required", "/novel/", "/room/", "/caught",
    "/answers/503", "/raises?message=UNIQUE constraint failed: book.title", "/raises?message=OPENAI_API_KEY is not set",
    "/raises?message=FOREIGN KEY constraint failed", "/bug/setting", "/bug/service", "/bug/sqlite"])
def test_a_refusal_that_the_values_or_the_setup_can_cause_is_told_as_not_checked(tmp_path, monkeypatch, endpoint):
    report, _ = _safety_app(tmp_path, _create_page(endpoint), monkeypatch)
    assert _about(report, "/") == [] and report["forms"] == []
    assert _not_checked(report)


@needs_browser
@pytest.mark.parametrize("endpoint, form, body, extra", [
    ("/visit/", _fields(_TITLE, "<p>Color</p><button type=button>Red</button>"), _ALL, ""),
    ("/visit/", _fields(_TITLE, '<input name="search">'), "{title: f.elements.title.value}",
     """document.forms[0].elements.search.oninput = () => rows.insertAdjacentHTML("afterend", "<div>Red</div>");
document.forms[0].elements.search.placeholder = "Search a color";"""),
    ("/visit/", _fields(_TITLE, "<button type=button onclick=\"fetch('/touched')\">Continue</button>"), _ALL, ""),
    ("/task/", _fields(_TITLE), _ALL,
     """rows.insertAdjacentHTML("beforebegin", '<select aria-label="Project"><option value="">All</option></select>');"""),
    ("/task/", _fields(_TITLE, label="Add task"), "{title: f.elements.title.value, project_id: window.project}",
     """rows.insertAdjacentHTML("beforebegin", '<h2>Projects</h2><p onclick="project = 1">Website</p>');"""),
    ("/note/", _fields(_TITLE), "{title: f.elements.title.value, owner_id: localStorage.user}", ""),
    ("/visit/", _fields(_TITLE, "<p>Color</p><div>Red</div>"), _ALL, ""),
    ("/visit/", _fields(_TITLE, "<div><p>Color</p><div>Red</div></div><div><input placeholder=Pages></div>"),
     _ALL, ""),
    ("/visit/", _fields(_TITLE, "<canvas></canvas>"), _ALL, ""),
    ("/visit/", _fields(_TITLE, "<color-picker>Red</color-picker>"), _ALL, ""),
    ("/visit/", _fields(_TITLE, "<p>How was it?</p><button type=button aria-label='1 star'>*</button>"), _ALL, ""),
], ids=["picker", "suggestions", "later step", "choice beside the form", "card beside the form", "signed-in user",
        "plain element", "plain element before a field", "canvas", "custom element", "stars in other words"])
def test_a_field_the_check_cannot_give_is_told_as_not_checked(tmp_path, monkeypatch, endpoint, form, body, extra):
    report, audit = _safety_app(tmp_path, _create_page(endpoint, body, form=form, extra=extra), monkeypatch)
    assert {r["status"] for r in audit if r["path"] == endpoint} == {422}
    assert not [r for r in audit if r["path"] == "/touched"]
    assert _about(report, "/") == [] and _not_checked(report)


# As above, where the backend takes any body and fails on the missing field itself.
@needs_browser
@pytest.mark.parametrize("kind", ["key", "column"])
def test_a_500_about_a_field_that_unused_stars_can_give_is_told_as_not_checked(tmp_path, monkeypatch, kind):
    form = _CREATE.replace("<button>", "<p>How was it?</p><button type=button aria-label='1 star'>*</button><button>")
    report, _ = _safety_app(tmp_path, _create_page(f"/bug/{kind}", form=form), monkeypatch)
    assert _about(report, "/") == [] and _not_checked(report)


# The backend reads the text by hand, and what the check typed is not what it can read: a 500.
@needs_browser
@pytest.mark.parametrize("how", ["date", "choice", "parts", "record"])
def test_a_500_that_the_typed_text_can_cause_is_told_as_not_checked(tmp_path, monkeypatch, how):
    form = _fields(_TITLE, '<label>Text<input name="text" required></label>')
    report, audit = _safety_app(tmp_path, _create_page(f"/parse/{how}", _ALL, form=form), monkeypatch)
    assert len([r for r in audit if r["path"] == f"/parse/{how}"]) in (0, 2)  # the audit has no line for one that raised
    assert _about(report, "/") == [] and _not_checked(report)


@needs_browser
def test_a_form_that_saved_on_the_second_try_is_no_warning(tmp_path, monkeypatch):
    # Letters get a 500; digits are saved, on a page that shows them with its next refresh.
    form = _fields(_TITLE, '<input name="text" required>')
    page = _create_page("/parse/number", _ALL, form=form, after="null", extra="setInterval(load, 5000);")
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert [r["status"] for r in audit if r["path"] == "/parse/number"][-1] == 201
    assert _about(report, "/") == [] and _not_checked(report)


# The page says nothing when it cannot read the date a user typed, and sends none.
@needs_browser
@pytest.mark.parametrize("field, date", [
    ('placeholder="DD/MM/YYYY"', "undefined"), ('aria-label="Due date"', "undefined"), ("", "null")],
    ids=["format not sent", "date not sent", "sent as null"])
def test_a_date_typed_as_text_is_told_as_not_checked(tmp_path, monkeypatch, field, date):
    form = _fields(_TITLE, f'<label>Due<input name="due" required {field}></label>')
    body = f"{{title: f.elements.title.value, due: {date}}}"
    report, audit = _safety_app(tmp_path, _create_page("/loan/", body, form=form), monkeypatch)
    assert {r["status"] for r in audit if r["path"] == "/loan/"} == {422}
    assert _about(report, "/") == [] and _not_checked(report)


@needs_browser
def test_a_form_tried_after_the_backend_stopped_is_told_as_not_checked(tmp_path, monkeypatch):
    page = _SLOTS % ("", 'show(above, "Create author", "/stops"); show(below, "Create book", "/book/");')
    report, _ = _safety_app(tmp_path, page, monkeypatch)
    assert _about(report, "/") == [] and _not_checked(report)


@needs_browser
def test_a_page_that_fails_after_a_save_does_not_make_the_save_fail(tmp_path, monkeypatch):
    port = _free_port()
    form = _CREATE.replace("<form>", f'<form method="post" action="http://localhost:{port}/answers/303">')
    report, audit = _safety_app(tmp_path, f'<h1>Books</h1>{form}<script>fetch("/book/")</script>', monkeypatch, [port])
    assert ("GET", "/answers/500", 500) in [(r["method"], r["path"], r["status"]) for r in audit]
    assert _about(report, "/") == []


@needs_browser
@pytest.mark.parametrize("after, extra", [
    ("(document.body.innerHTML = '<h1>Books</h1><p>Thank you</p>')", ""),
    ("null", "setInterval(load, 5000);"),
    ("null", 'new WebSocket("ws://localhost:PORT/closes").onmessage = load;')],
    ids=["another view", "refreshes itself", "closed WebSocket"])
def test_a_list_the_page_can_show_later_is_told_as_not_checked(tmp_path, monkeypatch, after, extra):
    if "WebSocket" in extra:
        pytest.importorskip("websockets")
    port = _free_port()
    page = _create_page(after=after, extra=extra.replace("PORT", str(port))).replace(
        '<div id="rows">', '<h2>All books</h2><div id="rows">')
    report, audit = _safety_app(tmp_path, page, monkeypatch, [port])
    assert [r["status"] for r in audit if r["method"] == "POST"] == [201]
    assert _about(report, "/") == [] and _not_checked(report)


@needs_browser
def test_a_list_that_a_timer_of_the_save_refreshes_has_no_finding(tmp_path, monkeypatch):
    report, _ = _safety_app(tmp_path, _create_page(after="setTimeout(load, 4000)"), monkeypatch)
    assert [form["shown"] for form in report["forms"]] == [True]
    assert _about(report, "/") == [] and not _not_checked(report)


_MESSAGE = """(() => { const box = document.body.appendChild(document.createElement("div"));
  box.innerHTML = "Saved <button>Done</button>"; %s })()"""


@needs_browser
def test_a_stale_list_with_a_message_that_closes_itself_is_still_a_warning(tmp_path, monkeypatch):
    page = _create_page(after=_MESSAGE % "setTimeout(() => box.remove(), 3000);")
    report, _ = _safety_app(tmp_path, page, monkeypatch)
    (issue,) = _about(report, "/")
    assert "did not show it until it was loaded again" in issue


@needs_browser
def test_a_list_that_waits_for_the_message_to_be_closed_is_told_as_not_checked(tmp_path, monkeypatch):
    page = _create_page(after=_MESSAGE % "box.lastChild.onclick = () => { box.remove(); load(); };")
    report, audit = _safety_app(tmp_path, page, monkeypatch)
    assert [r["status"] for r in audit if r["method"] == "POST"] == [201]
    assert _about(report, "/") == [] and _not_checked(report)


# A box over the page, without a role, that a button opens.
_DIALOG = """<button id="open" onclick="box.hidden = false">Add book</button>
<div id="box" hidden style="%s">""" + _CREATE + """<button onclick="box.hidden = true; load()">Close</button></div>"""


@needs_browser
@pytest.mark.parametrize("style, after, told", [
    ("position: fixed; top: 0", "null", False), ("position: fixed; top: 0", "(box.hidden = true)", True),
    ("", "null", True)], ids=["open dialog", "closed dialog", "opened in the page"])
def test_a_list_behind_a_dialog_is_judged_once_the_dialog_is_closed(tmp_path, monkeypatch, style, after, told):
    report, audit = _safety_app(tmp_path, _create_page(form=_DIALOG % style, after=after), monkeypatch)
    assert [r["status"] for r in audit if r["method"] == "POST"] == [201]
    assert ["did not show it until it was loaded again" in issue for issue in _about(report, "/")] == [True] * told
    assert _not_checked(report) != told


@needs_browser
def test_a_list_that_loads_slowly_has_no_finding(tmp_path, monkeypatch):
    after = "new Promise(done => setTimeout(done, 900)).then(() => fetch('/slow')).then(load)"
    report, _ = _safety_app(tmp_path, _create_page(after=after), monkeypatch)
    assert [form["shown"] for form in report["forms"]] == [True]
    assert _about(report, "/") == [] and not _not_checked(report)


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
