"""``POST /text-to-domain-model``: a SQL script or a UML drawing, as a file or pasted, becomes a class diagram."""

import os
import select
import subprocess
import sys
import threading

import pytest

pytest.importorskip("sqlglot")

from besser.utilities.web_modeling_editor.backend.backend import app  # noqa: E402
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram  # noqa: E402
from besser.utilities.web_modeling_editor.backend.services.reverse_engineering import text_reverse  # noqa: E402
from tests.utilities.web_modeling_editor.backend._asgi_client import AsgiClient  # noqa: E402

SQL = b"""CREATE TABLE public.team (id serial PRIMARY KEY, name text NOT NULL);
CREATE TABLE public.player (id serial PRIMARY KEY, team_id int NOT NULL REFERENCES public.team (id), tags text[]);"""
PLANTUML = b"@startuml\nclass Team {\n  name : string\n}\nclass Player\nTeam \"1\" -- \"0..*\" Player : has\n@enduml\n"
DRAWIO = b"""<mxfile><diagram><mxGraphModel><root><mxCell id="0"/><mxCell id="1" parent="0"/>
<mxCell id="2" value="Team" style="swimlane;" vertex="1" parent="1"/>
<mxCell id="3" value="Player" style="swimlane;" vertex="1" parent="1"/>
<mxCell id="4" style="endArrow=none;" edge="1" parent="1" source="2" target="3"/></root></mxGraphModel></diagram></mxfile>"""


def _post(content: bytes, filename: str):
    return AsgiClient(app).post("/besser_api/text-to-domain-model", files={"file": (filename, content)})


@pytest.mark.parametrize("content, filename", [
    (SQL, "team.sql"), (SQL, "pasted.txt"), (SQL.decode().encode("utf-16"), "team.SQL"),
    (PLANTUML, "team.puml"), (PLANTUML, "team.plantuml"), (PLANTUML, "pasted.txt"),
    (DRAWIO, "team.drawio"), (DRAWIO, "team.xml"), (DRAWIO, "pasted.txt"),
])
def test_a_text_becomes_a_class_diagram(content, filename):
    response = _post(content, filename)
    assert response.status_code == 200, response.text
    diagram = response.json()
    assert diagram["title"] == os.path.splitext(filename)[0]
    assert diagram["diagramType"] == diagram["model"]["type"] == "ClassDiagram"
    model = process_class_diagram({"title": diagram["title"], "model": diagram["model"]})
    assert {cls.name for cls in model.get_classes()} == {"Team", "Player"}
    assert len(model.associations) == 1


def test_what_is_left_out_is_named():
    assert _post(SQL, "team.sql").json()["warnings"] == [
        {"code": "left-out", "message": "Types the model does not have became text: player.tags (TEXT[])"}]


@pytest.mark.parametrize("content, filename, message", [
    (PLANTUML.replace(b"name : string", b"code : UUID"), "team.puml",
     "The type 'UUID' of Team.code is not in the diagram, read as text (line 3)"),
    (DRAWIO.replace(b"</root>", b"""<mxCell id="5" value="+ code: UUID" style="text;" vertex="1" parent="2"/></root>"""),
     "team.drawio", "The type 'UUID' of Team.code is not in the diagram, read as text"),
])
def test_an_attribute_of_an_unknown_type_is_kept_as_text(content, filename, message):
    diagram = _post(content, filename).json()

    model = process_class_diagram({"title": "team", "model": diagram["model"]})
    assert [(attribute.name, attribute.type.name) for attribute in model.get_class_by_name("Team").attributes] == [
        ("code", "str")]
    assert message in [warning["message"] for warning in diagram["warnings"]]


@pytest.mark.parametrize("content, filename, status, reason", [
    (b"SELECT 1;", "a.sql", 400, "No table was found"),
    (b"@startuml\n@enduml", "a.puml", 400, "class"),
    (b"<bpmn:definitions xmlns:bpmn='x'/>", "a.xml", 400, "draw.io"),
    (b"\x89PNG\r\n\x1a\n", "a.sql", 400, "UTF-8"),
    (b"", "a.sql", 400, "empty|No table"),
    (SQL, "a.exe", 415, "file type"),
    (b" " * (text_reverse.MAX_TEXT_SIZE + 1), "a.sql", 413, "large"),
])
def test_what_cannot_be_read_is_refused_with_the_reason(content, filename, status, reason):
    response = _post(content, filename)
    assert response.status_code == status, response.text
    assert any(part.lower() in response.json()["detail"].lower() for part in reason.split("|")), response.text


def test_reading_is_stopped_at_the_time_limit(monkeypatch):
    monkeypatch.setattr(text_reverse, "_TIME_LIMIT_SECONDS", 0.05)
    response = _post(SQL, "team.sql")
    assert response.status_code == 400
    assert "seconds" in response.json()["detail"]


def test_a_busy_server_says_so(app_state, monkeypatch):
    monkeypatch.setattr(text_reverse, "_WAIT_SECONDS", 0.01)
    app_state.text_import_slots = threading.BoundedSemaphore(1)
    app_state.text_import_slots.acquire()
    assert _post(SQL, "team.sql").status_code == 503


def test_the_process_that_reads_a_text_has_no_secret_of_the_server(monkeypatch):
    seen = {}
    run = text_reverse.subprocess.run
    monkeypatch.setenv("OPENAI_API_KEY", "a test value")
    monkeypatch.setattr(text_reverse.subprocess, "run", lambda *args, **kw: seen.update(kw["env"]) or run(*args, **kw))
    assert _post(SQL, "team.sql").status_code == 200
    assert "OPENAI_API_KEY" not in seen


def _run_python(code: str, *arguments: str, **options):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)}
    return subprocess.run([sys.executable, "-c", code, *arguments], env=env, timeout=120, check=True, **options)


@pytest.mark.skipif(os.name != "posix", reason="Windows has no such limits")
def test_the_process_that_reads_a_text_has_limits_of_its_own():
    code = (f"import os, resource; from {text_reverse.__name__} import _limit_this_process as limit; limit(os.getppid());"
            "print(resource.getrlimit(resource.RLIMIT_CPU)[0], resource.getrlimit(resource.RLIMIT_AS)[0])")
    seconds, memory = _run_python(code, capture_output=True, text=True).stdout.split()
    assert int(seconds) == text_reverse._TIME_LIMIT_SECONDS
    assert int(memory) == text_reverse._MEMORY_LIMIT_BYTES or sys.platform == "darwin"  # macOS refuses this one


@pytest.mark.skipif(os.name != "posix", reason="Windows has no such limits")
def test_the_process_that_reads_a_text_ends_when_its_server_is_gone():
    """It ran on, for as long as the text took."""
    text, never_written = os.pipe()  # the reader waits for a text that does not come
    ended, held_by_reader = os.pipe()
    try:
        _run_python("import os, subprocess, sys; subprocess.Popen([sys.executable, '-P', sys.argv[1], str(os.getpid())])",
                    text_reverse.__file__, stdin=text, stdout=held_by_reader, stderr=subprocess.DEVNULL)
        os.close(held_by_reader)
        assert select.select([ended], [], [], 60)[0], "the reader is still there"
        assert os.read(ended, 1) == b""
    finally:
        os.close(never_written)
        os.close(text)
        os.close(ended)


def test_a_text_that_takes_too_much_memory_is_refused_with_the_reason(monkeypatch):
    def read(_text, _name):
        raise MemoryError

    monkeypatch.setattr(text_reverse, "_READERS", (text_reverse._Format((".sql",), read),))
    assert "memory" in text_reverse._read("", "a.sql")["error"]
