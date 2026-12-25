"""The generated web app, run as its user runs it: the backend as a server of its own, the frontend built and opened.

The other web app tests read the generated files or call the API in the test's process. This one starts the server,
stores records over HTTP, builds the frontend with its own ``npm ci`` and looks for a stored record on its page, for
a model with inheritance, an association class, an enumeration and required links.

The frontend half downloads the app's npm packages, so it runs only with ``BESSER_TEST_NPM=1`` (CI sets it).
"""
import contextlib
import functools
import http.server
import os
import shutil
import socket
import subprocess
import sys
import threading
import time

import httpx
import pytest

from besser.generators.web_app import WebAppGenerator
from besser.spec_driven_agent.validation.ui_probe import find_browser
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram,
    process_gui_diagram,
)

pytestmark = pytest.mark.e2e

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
            {"type": "table", "attributes": {"id": f"table-{name.lower()}", "data-source": f"cls-{name}"}}]}}]}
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
    env = dict(os.environ, DATABASE_URL=f"sqlite:///{database}")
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


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("BESSER_TEST_NPM") != "1",
                    reason="installs the app's npm packages: set BESSER_TEST_NPM=1")
def test_the_frontend_of_a_web_app_builds_and_shows_the_stored_records(school_app, tmp_path):
    frontend = school_app / "frontend"
    npm = shutil.which("npm")
    assert npm, "BESSER_TEST_NPM=1 needs npm on the PATH"

    def run(env, *args):
        result = subprocess.run([npm, *args], cwd=frontend, env=env, capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, f"npm {' '.join(args)}\n{result.stdout}\n{result.stderr}"

    with _server(school_app / "backend") as url:
        env = dict(os.environ, VITE_API_URL=url)
        run(env, "ci", "--no-audit", "--no-fund", "--prefer-offline")
        run(env, "run", "build")
        run(env, "exec", "--offline", "--", "tsc", "--noEmit", "-p", ".")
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
