"""The generated web app, run as its user runs it: the backend as a server of its own, the frontend built and opened.

The other web app tests read the generated files or call the API in the test's process. This one starts the server,
stores records over HTTP, builds the frontend with its own ``npm ci`` and looks for a stored record on its page, for
a model with inheritance, an association class, an enumeration and required links. With accounts, it lets a session end
in that browser.

The frontend half downloads the app's npm packages, so it runs only with ``BESSER_TEST_NPM=1`` (CI sets it).
"""
import contextlib
import functools
import http.server
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from urllib.parse import quote

import httpx
import pytest

from besser.BUML.metamodel.gui import Screen
from besser.BUML.metamodel.gui.dashboard import LoginComponent
from besser.generators.web_app import WebAppGenerator
from besser.spec_driven_agent.validation.ui_probe import find_browser
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram,
    process_gui_diagram,
)

pytestmark = pytest.mark.e2e

SETUP_CODE = "grüne Äpfel & 100 % 'neu'?#=+/!"  # a link carries any

# The generated backend runs on these; a plain library install has neither.
pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")


def _attribute(owner, name, type_, **extra):
    return {"id": f"attr-{owner}-{name}", "name": name, "attributeType": type_, "visibility": "public", **extra}


def _class(name, attributes, x, stereotype=None):
    return {"id": f"cls-{name}", "type": "class", "position": {"x": x, "y": 0}, "width": 220, "height": 200,
            "data": {"name": name, "stereotype": stereotype, "attributes": attributes, "methods": []}}


def _association(name, source, target):
    """``source`` and ``target`` are ``(class, role, multiplicity)``."""
    return {"id": f"rel-{name}", "type": "ClassBidirectional", "source": f"cls-{source[0]}",
            "target": f"cls-{target[0]}", "sourceHandle": "right", "targetHandle": "left",
            "data": {"name": name, "sourceRole": source[1], "sourceMultiplicity": source[2],
                     "targetRole": target[1], "targetMultiplicity": target[2], "points": []}}


def _school():
    """A school as the editor saves it: Student and Teacher are Persons, a Course needs a Teacher and has a Level,
    and a Student is linked to a Course by an Enrollment with a grade."""
    nodes = [
        _class("Person", [_attribute("Person", "name", "str"),
                          _attribute("Person", "email", "str", isExternalId=True)], 0, "Abstract"),
        _class("Student", [_attribute("Student", "semester", "int")], 300),
        _class("Teacher", [_attribute("Teacher", "office", "str", isOptional=True)], 600),
        _class("Course", [_attribute("Course", "title", "str"), _attribute("Course", "level", "Level")], 900),
        _class("Enrollment", [_attribute("Enrollment", "grade", "float", isOptional=True)], 1200),
        _class("Level", [_attribute("Level", "BEGINNER", "str"), _attribute("Level", "ADVANCED", "str")], 1500,
               "Enumeration"),
    ]
    edges = [
        {"id": f"gen-{child}", "type": "ClassInheritance", "source": f"cls-{child}", "target": "cls-Person",
         "data": {"points": []}}
        for child in ("Student", "Teacher")
    ] + [
        _association("teaches", ("Teacher", "teacher", "1"), ("Course", "courses", "0..*")),
        _association("enrolled", ("Student", "students", "0..*"), ("Course", "attended", "0..*")),
        {"id": "link-Enrollment", "type": "ClassLinkRel", "source": "rel-enrolled", "target": "cls-Enrollment",
         "data": {"points": []}},
    ]
    class_model = {"version": "4.0.0", "type": "ClassDiagram", "nodes": nodes, "edges": edges}
    pages = [
        {"id": f"page-{name.lower()}", "name": name, "frames": [{"component": {"type": "wrapper", "components": [
            {"type": "table", "attributes": {"id": f"table-{name.lower()}", "data-source": f"cls-{name}",
                                             "action-buttons": "true"}}]}}]}
        for name in ("Course", "Student", "Teacher")
    ]
    domain = process_class_diagram({"title": "School", "model": class_model})
    gui = process_gui_diagram({"pages": pages, "styles": []}, class_model, domain)
    return domain, gui


@pytest.fixture(scope="module")
def school_app(tmp_path_factory):
    app = tmp_path_factory.mktemp("school")
    domain, gui = _school()
    WebAppGenerator(model=domain, gui_model=gui, output_dir=str(app)).generate()
    return app


@contextlib.contextmanager
def _server(backend):
    """The base URL of the generated backend, served by uvicorn in a process of its own on an empty database."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    url = f"http://127.0.0.1:{listener.getsockname()[1]}"
    database = backend / "end_to_end.db"
    database.unlink(missing_ok=True)
    env = dict(os.environ, DATABASE_URL=f"sqlite:///{database}", SETUP_CODE=SETUP_CODE)
    env.pop("PYTHONPATH", None)  # the app runs on its own files, not on BESSER
    command = [sys.executable, "-m", "uvicorn", "main_api:app", "--app-dir", str(backend)]
    if os.name == "nt":  # no socket is handed down there
        listener.close()
        command += ["--host", "127.0.0.1", "--port", url.rsplit(":", 1)[1]]
        inherited = {}
    else:  # the server takes the socket opened here, so no other process can take the port in between
        command += ["--fd", str(listener.fileno())]
        inherited = {"pass_fds": [listener.fileno()]}
    with open(backend / "server.log", "w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=backend, env=env, stdout=log, stderr=subprocess.STDOUT, **inherited)
        try:
            listener.close()
            deadline = time.monotonic() + 120
            while True:
                assert process.poll() is None, (backend / "server.log").read_text(encoding="utf-8")
                with contextlib.suppress(httpx.TransportError):
                    if httpx.get(f"{url}/health", timeout=5).status_code == 200:
                        break
                assert time.monotonic() < deadline, (backend / "server.log").read_text(encoding="utf-8")
                time.sleep(0.1)
            yield url
        finally:
            process.terminate()
            process.wait(timeout=30)


def _post(url, path, body, status=200):
    answer = httpx.post(f"{url}{path}", json=body, timeout=30)
    assert answer.status_code == status, f"POST {path} {body}: {answer.status_code} {answer.text}"
    return answer.json()


def _store_a_school(url):
    """One teacher, one student, a course of that teacher and the student's enrollment in it."""
    teacher = _post(url, "/teacher/", {"name": "Grace Hopper", "email": "grace@school.test", "courses": []})
    teacher_id = teacher.get("teacher", teacher)["id"]
    course = _post(url, "/course/", {"title": "Compilers", "level": "ADVANCED", "teacher": teacher_id,
                                     "students": []})
    course_id = course.get("course", course)["id"]
    student = _post(url, "/student/", {"name": "Ada Lovelace", "email": "ada@school.test", "semester": 3,
                                       "attended": [{"target": course_id, "grade": 1.5}]})
    return teacher_id, course_id, student.get("student", student)["id"]


def test_the_backend_of_a_web_app_starts_and_stores_the_records_of_the_model(school_app):
    with _server(school_app / "backend") as url:
        _post(url, "/course/", {"title": "Nobody's", "level": "BEGINNER", "students": []}, status=422)
        teacher_id, course_id, student_id = _store_a_school(url)

        course = httpx.get(f"{url}/course/{course_id}/", timeout=30).json()
        assert (course["course"]["title"], course["course"]["level"]) == ("Compilers", "ADVANCED")
        assert course["course"]["teacher_id"] == teacher_id and course["students_ids"] == [student_id]
        student = httpx.get(f"{url}/student/{student_id}/", timeout=30).json()
        assert student["student"]["name"] == "Ada Lovelace" and student["attended_ids"] == [course_id]
        links = httpx.get(f"{url}/enrollment/", timeout=30).json()
        assert [link["grade"] for link in links] == [1.5]


@contextlib.contextmanager
def _site(folder):
    """The base URL of the built frontend, every route answered with its index page."""
    class Handler(http.server.SimpleHTTPRequestHandler):
        def send_head(self):
            if not os.path.isfile(self.translate_path(self.path)):
                self.path = "/index.html"
            return super().send_head()

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(folder)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


needs_npm = pytest.mark.skipif(os.environ.get("BESSER_TEST_NPM") != "1",
                               reason="installs the app's npm packages: set BESSER_TEST_NPM=1")


def _build(frontend, url):
    """Install, build and type-check the frontend for the backend at ``url``."""
    npm = shutil.which("npm")
    assert npm, "BESSER_TEST_NPM=1 needs npm on the PATH"
    for args in (["ci", "--no-audit", "--no-fund", "--prefer-offline"], ["run", "build"],
                 ["exec", "--offline", "--", "tsc", "--noEmit", "-p", "."]):
        result = subprocess.run([npm, *args], cwd=frontend, env=dict(os.environ, VITE_API_URL=url),
                                capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, f"npm {' '.join(args)}\n{result.stdout}\n{result.stderr}"


@pytest.mark.slow
@needs_npm
def test_the_frontend_of_a_web_app_builds_and_shows_the_stored_records(school_app, tmp_path):
    frontend = school_app / "frontend"
    with _server(school_app / "backend") as url:
        _build(frontend, url)
        _store_a_school(url)

        browser = find_browser()
        if browser is None:
            pytest.skip("the app built and type-checked; showing it needs a Chromium-family browser")
        assert (frontend / "build" / "index.html").is_file()
        with _site(frontend / "build") as site:
            page = subprocess.run(
                [browser, "--headless", "--disable-gpu", "--no-sandbox", f"--user-data-dir={tmp_path}",
                 "--virtual-time-budget=20000", "--dump-dom", f"{site}/course"],
                capture_output=True, text=True, timeout=120)
        assert "Compilers" in page.stdout, page.stdout[:3000] + page.stderr[-3000:]


class _Page:
    """A page in a headless browser that gets real key presses and clicks, over the browser's own debugging pipe."""

    # The browser reads its file descriptor 3 and writes to 4
    ON_3_AND_4 = """import fcntl, os, sys
ends = [fcntl.fcntl(int(end), fcntl.F_DUPFD_CLOEXEC, 10) for end in sys.argv[1:3]]
os.dup2(ends[0], 3)
os.dup2(ends[1], 4)
os.execv(sys.argv[3], sys.argv[3:])"""

    def __init__(self, browser, profile):
        to_browser, self._out = os.pipe()
        self._in, from_browser = os.pipe()
        self._process = subprocess.Popen(
            [sys.executable, "-c", self.ON_3_AND_4, str(to_browser), str(from_browser), browser, "--headless", "--disable-gpu",
             "--no-sandbox", "--no-first-run", "--remote-debugging-pipe", f"--user-data-dir={profile}", "about:blank"],
            pass_fds=[to_browser, from_browser], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.close(to_browser)
        os.close(from_browser)
        self._answers = os.fdopen(self._in, "rb")
        self._sent, self._session = 0, {}
        target = next(t for t in self._send("Target.getTargets")["targetInfos"] if t["type"] == "page")
        self._session = {"sessionId": self._send("Target.attachToTarget", targetId=target["targetId"], flatten=True)["sessionId"]}

    def close(self):
        self._process.kill()
        self._process.wait(timeout=30)
        os.close(self._out)
        self._answers.close()

    def _send(self, method, **params):
        self._sent += 1
        os.write(self._out, json.dumps({"id": self._sent, "method": method, "params": params, **self._session}).encode() + b"\0")
        message = b""
        while byte := self._answers.read(1):
            if byte != b"\0":
                message += byte
                continue
            answer, message = json.loads(message), b""
            if answer.get("id") == self._sent:
                assert "error" not in answer, answer
                return answer["result"]
        raise AssertionError("the browser has ended")

    def open(self, url):
        self._send("Page.navigate", url=url)

    def value(self, expression):
        answer = self._send("Runtime.evaluate", expression=expression, returnByValue=True)
        assert "exceptionDetails" not in answer, answer
        return answer["result"].get("value")

    def wait(self, expression):
        deadline = time.monotonic() + 20
        while not self.value(f"Boolean({expression})"):
            assert time.monotonic() < deadline, f"{expression}\n{self.value('document.body.innerText')}"
            time.sleep(0.05)

    def press(self, key, code):
        for kind in ("rawKeyDown", "keyUp"):
            self._send("Input.dispatchKeyEvent", type=kind, key=key, code=key, windowsVirtualKeyCode=code)

    def click_at(self, x, y):
        for kind in ("mousePressed", "mouseReleased"):
            self._send("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left", clickCount=1)

    def type_into(self, field, text):
        self.wait(f"document.querySelector({json.dumps(field)})")
        self.value(f"document.querySelector({json.dumps(field)}).select()")
        self._send("Input.insertText", text=text)


@pytest.mark.slow
@needs_npm
@pytest.mark.skipif(os.name == "nt", reason="the browser gets its pipe as file descriptors 3 and 4")
@pytest.mark.parametrize("with_component", [False, True], ids=["accounts option", "login component"])
def test_when_a_session_ends_only_signing_in_brings_the_page_back(tmp_path, with_component):
    """Escape pressed again closed the screen to sign in on, and the records of the last person were there again.

    The first account is made in the browser too: a password that is refused does not ask for the setup code again."""
    domain, gui = _school()
    if with_component:
        module = next(iter(gui.modules))
        module.screens = module.screens | {Screen("Welcome", "Welcome", {LoginComponent("login")})}
    app = tmp_path / "app"
    WebAppGenerator(model=domain, gui_model=gui, output_dir=str(app), accounts=None if with_component else True).generate()
    browser = find_browser()
    if browser is None:
        pytest.skip("needs a Chromium-family browser")

    with _server(app / "backend") as url, contextlib.ExitStack() as done:
        _build(app / "frontend", url)
        site = done.enter_context(_site(app / "frontend" / "build"))
        page = _Page(browser, tmp_path / "browser")
        done.callback(page.close)

        def send(**fields):
            for name, text in fields.items():
                page.type_into(f"input[name={name}]", text)
            page.value("document.querySelector('input[name=password]').form.requestSubmit()")

        ada = {"username": "ada", "password": "four green boats"}
        page.open(f"{site}/#setup={quote(SETUP_CODE, safe='')}")
        page.wait(f"window.location.href.startsWith({json.dumps(site)}) && !window.location.hash")  # the code is gone
        send(username="ada", password="password1", repeated="password1")
        page.wait("document.querySelector('[role=alert]')?.textContent.includes('easy to guess')")
        assert not page.value("Boolean(document.querySelector('input[name=setup_code]'))")
        send(**ada, repeated=ada["password"])
        page.wait("localStorage.getItem('besser.session')")
        token = json.loads(page.value("localStorage.getItem('besser.session')"))["token"]
        added = httpx.post(f"{url}/teacher/", json={"name": "Grace Hopper", "email": "grace@school.test", "courses": []},
                           headers={"Authorization": f"Bearer {token}"}, timeout=30)
        assert added.status_code == 200, added.text

        record = "[...document.querySelectorAll('td')].find((cell) => cell.textContent.includes('Grace Hopper'))"
        seen = f"{record}?.checkVisibility({{visibilityProperty: true}})"
        screen = "document.querySelector('dialog.accounts-again')"
        page.open(f"{site}/teacher")
        page.wait(seen)
        page.value("[...document.querySelectorAll('button')].find((button) => /Add Teacher/.test(button.textContent)).click()")
        page.type_into("form input", "Half typed")

        with contextlib.closing(sqlite3.connect(app / "backend" / "end_to_end.db")) as database:
            database.execute("DELETE FROM besser_session")
            database.commit()
        page.value("window.dispatchEvent(new Event('focus'))")
        page.wait(f"{screen}?.querySelector('input[name=password]')")
        for _ in range(10):
            page.press("Escape", 27)
        page.click_at(5, 300)
        for _ in range(5):
            page.press("Escape", 27)
            page.press("Tab", 9)
        time.sleep(0.5)
        assert page.value(f"{screen}.open") and not page.value(seen)
        page.value(f"{screen}.close()")  # as the back gesture of a phone does
        assert not page.value(seen)
        page.wait(f"{screen}.open")

        send(**ada)
        page.wait(f"!{screen}")
        page.wait(seen)
        assert page.value("document.querySelector('form input').value") == "Half typed"
