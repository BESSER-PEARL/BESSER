"""The backend and the page that the tests of the form check (``test_ui_form_*.py``) run it on."""

from __future__ import annotations

import json
from pathlib import Path

from besser.spec_driven_agent.validation import ui_probe
from tests.spec_driven_agent.test_ui_screen_check import _run


def _about(report: dict, route: str) -> list[str]:
    return [issue for issue in report["issues"] if f" route {route}:" in issue]


def _not_checked(report: dict) -> bool:
    return any("not checked: some create forms" in issue for issue in report["issues"])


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


def _fields(*inputs, label="Create book"):
    return f"<form>{''.join(inputs)}<button>{label}</button></form>"


_TITLE = '<input name="title" required>'
_ALL = "Object.fromEntries(new FormData(f))"
