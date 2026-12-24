"""A Generate request leaves the event loop free for every other request.

The conversion of class and GUI diagrams used to run on the loop, so one large diagram held up all
visitors, and nothing limited how many generations ran at once.
"""

import asyncio
import gc
import io
import threading
import wave

import httpx
import pytest

from besser.generators.agents import agent_personalization
from besser.generators.gui import tts
from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.config import get_generator_info
from besser.utilities.web_modeling_editor.backend.services.generation import dispatch
from tests.utilities.web_modeling_editor.backend.test_traced_generation_all import _PROJECT_CASES, AGENT_DIAGRAM

DIAGRAM = "/besser_api/generate-output"
PROJECT = "/besser_api/generate-output-from-project"
TIMEOUT = 60  # a deadlock fails the test instead of hanging it


def _class_diagram(class_name="Book"):
    return {"id": "classes", "title": "Library", "model": {
        "version": "4.0.0", "type": "ClassDiagram", "edges": [],
        "nodes": [{"id": "c1", "type": "class", "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
                   "data": {"name": class_name, "methods": [], "attributes": [
                       {"id": "a1", "name": "title", "attributeType": "str", "visibility": "public"}]}}]}}


GUI_DIAGRAM = {"id": "gui", "title": "Screens", "model": {"styles": [], "pages": [
    {"id": "home", "name": "Home", "frames": [{"component": {
        "type": "wrapper", "components": [{"tagName": "p", "content": "Welcome"}]}}]}]}}
OBJECT_DIAGRAM = {"title": "Books", "model": {
    "version": "4.0.0", "type": "ObjectDiagram", "edges": [], "referenceDiagramData": _class_diagram(),
    "nodes": [{"id": "o1", "type": "objectName", "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
               "data": {"name": "dune", "className": "Book", "attributes": [], "methods": []}}]}}


def _one(generator, diagram=None):
    return DIAGRAM, {**(diagram or _class_diagram()), "generator": generator}


def _project(generator, current="ClassDiagram"):
    return PROJECT, {
        "id": "p1", "type": "Project", "name": "Library", "createdAt": "2026-01-01T00:00:00Z",
        "currentDiagramType": current, "settings": {"generator": generator, "config": {}},
        "diagrams": {"ClassDiagram": [_class_diagram()], "GUINoCodeDiagram": [GUI_DIAGRAM]}}


def _gui(read_aloud):
    return {"styles": [], "pages": [{"id": "home", "name": "Home", "frames": [{"component": {
        "type": "wrapper", "components": [{"type": "text", "tagName": "p", "content": "Welcome",
                                           "attributes": {"data-besser-read-aloud": read_aloud}}]}}]}]}


def _silent_gui(read_aloud):
    url, project = _project("web_app", "GUINoCodeDiagram")
    project["diagrams"]["GUINoCodeDiagram"] = [{**GUI_DIAGRAM, "model": _gui(read_aloud)}]
    return url, project


def _styled_without_agents():
    url, project = _project("web_app", "GUINoCodeDiagram")
    return url, {**project, "settings": {"generator": "web_app", "config": {"agentConfig": {"agentStyle": "formal"}}}}


@pytest.fixture(autouse=True)
def _isolate_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def _on_one_loop(scenario):
    """Run ``scenario(client)`` on one event loop, as the server does."""
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver",
                                     timeout=None) as client:
            return await scenario(client)
    return asyncio.run(asyncio.wait_for(run(), TIMEOUT))


def _record_threads(monkeypatch, converter):
    """The threads that ``converter`` runs on, filled in as it is called."""
    convert, threads = getattr(dispatch, converter), []

    def recorded(*args):
        threads.append(threading.get_ident())
        return convert(*args)

    monkeypatch.setattr(dispatch, converter, recorded)
    return threads


@pytest.mark.parametrize("url, body", [
    pytest.param(*_one("python"), id="class-diagram"),
    pytest.param(*_one("jsonobject", OBJECT_DIAGRAM), id="object-diagram"),
    pytest.param(*_project("python"), id="project-class-diagram"),
    pytest.param(*_project("backend"), id="project-backend"),
    pytest.param(*_project("web_app", "GUINoCodeDiagram"), id="project-web-app"),
])
def test_the_class_diagram_is_converted_off_the_event_loop(monkeypatch, url, body):
    threads = _record_threads(monkeypatch, "process_class_diagram")

    response = _on_one_loop(lambda client: client.post(url, json=body))

    assert response.status_code == 200, response.text
    assert threads
    assert threading.get_ident() not in threads, "converted on the event loop's thread"


def test_the_gui_diagram_is_converted_off_the_event_loop(monkeypatch):
    threads = _record_threads(monkeypatch, "process_gui_diagram")
    url, body = _project("web_app", "GUINoCodeDiagram")

    response = _on_one_loop(lambda client: client.post(url, json=body))

    assert response.status_code == 200, response.text
    assert threads
    assert threading.get_ident() not in threads, "converted on the event loop's thread"


@pytest.mark.parametrize("generator, url, body", [
    pytest.param("python", *_one("python"), id="one-diagram"),
    pytest.param("backend", *_project("backend"), id="project-backend"),
    pytest.param("web_app", PROJECT, _PROJECT_CASES["web_app"][0], id="project-web-app"),
    pytest.param("docker_compose", PROJECT, _PROJECT_CASES["docker_compose"][0], id="project-docker-compose"),
    pytest.param("agent", *_one("agent", AGENT_DIAGRAM), id="agent"),
    pytest.param("web_app", *_silent_gui(False), id="project-web-app-read-aloud-off"),
    pytest.param("web_app", *_silent_gui("false"), id="project-web-app-read-aloud-off-as-text"),
    pytest.param("web_app", *_styled_without_agents(), id="project-web-app-style-without-agents"),
])
def test_generations_over_the_cap_wait_and_other_requests_are_answered(monkeypatch, generator, url, body):
    monkeypatch.setattr(dispatch, "MAX_CONCURRENT_GENERATIONS", 2, raising=False)
    generator_class = get_generator_info(generator).generator_class
    generate, started, go = generator_class.generate, [], threading.Event()

    def blocked(self):
        started.append(1)
        assert go.wait(TIMEOUT)
        return generate(self)

    monkeypatch.setattr(generator_class, "generate", blocked)
    refused_url, refused_body = _one("web_app")

    async def scenario(client):
        requests = [asyncio.create_task(client.post(url, json=body)) for _ in range(3)]
        try:
            while len(started) < 2:
                assert not any(task.done() for task in requests), "answered without running the generator"
                await asyncio.sleep(0.01)
            await asyncio.wait(requests, timeout=2)  # time for the third to start, if it could
            other = await asyncio.wait_for(client.get("/besser_api/"), 10)
            refused = await asyncio.wait_for(client.post(refused_url, json=refused_body), 10)
            running = len(started)
        finally:
            go.set()
        return other, refused, running, await asyncio.gather(*requests)

    other, refused, running, responses = _on_one_loop(scenario)

    assert other.status_code == 200
    assert refused.status_code == 400  # a generator that needs a whole project: refused at once
    assert running == 2
    assert [response.status_code for response in responses] == [200, 200, 200]  # the third waited, not refused


def test_a_failed_generation_gives_its_place_back(monkeypatch):
    """With one place: a project handed on to the single-diagram path takes it once, and an error frees it."""
    monkeypatch.setattr(dispatch, "MAX_CONCURRENT_GENERATIONS", 1, raising=False)
    calls = [_one("python", _class_diagram("Book Copy!")), _project("python"), _project("backend"), _one("python")]

    responses = _on_one_loop(lambda client: asyncio.gather(*(client.post(url, json=body) for url, body in calls)))

    assert [response.status_code for response in responses] == [400, 200, 200, 200]


def test_a_cancelled_generation_keeps_its_place_until_its_thread_ends(monkeypatch):
    """A cancelled request freed its place while its thread went on, so more ran at once than the limit."""
    monkeypatch.setattr(dispatch, "MAX_CONCURRENT_GENERATIONS", 1)
    started, go = [], threading.Event()

    @dispatch._in_generation_slot()
    async def generate(name):
        await asyncio.to_thread(lambda: (started.append(name), go.wait(TIMEOUT)))
        return name

    async def scenario():
        first = asyncio.create_task(generate("first"))
        while not started:
            await asyncio.sleep(0.01)
        waiting = asyncio.create_task(generate("waiting"))
        third = asyncio.create_task(generate("third"))
        await asyncio.sleep(0.05)
        for task in (first, waiting):
            task.cancel()
        await asyncio.wait([third], timeout=0.5)
        running = list(started)
        go.set()
        return running, await third, [first.cancelled(), waiting.cancelled()]

    running, answer, cancelled = asyncio.run(asyncio.wait_for(scenario(), TIMEOUT))

    assert running == ["first"]
    assert answer == "third" and started == ["first", "third"]  # the one cancelled in the queue never ran
    assert cancelled == [True, True]


def test_an_error_after_the_request_was_cancelled_is_not_logged_by_asyncio(caplog):
    go = threading.Event()

    @dispatch._in_generation_slot()
    async def generate(_):
        await asyncio.to_thread(go.wait, TIMEOUT)
        raise ValueError("refused")

    async def scenario():
        request = asyncio.create_task(generate(None))
        await asyncio.sleep(0.05)
        request.cancel()
        await asyncio.wait([request])
        go.set()
        await asyncio.sleep(0.2)

    asyncio.run(asyncio.wait_for(scenario(), TIMEOUT))
    gc.collect()

    assert "never retrieved" not in caplog.text


@pytest.mark.parametrize("config, asks", [
    (None, False),
    ({}, False),
    ({"agentPlatform": "streamlit", "presentation": {"agentStyle": "original"}}, False),
    ({"languages": {"source": "en", "target": []}}, False),
    ({"languages": {"source": "en", "target": ["fr"]}}, True),
    ({"configurations": [{"name": "plain", "config": {}}, {"name": "old", "config": {"agentStyle": "formal"}}]}, True),
    ({"variations": [{"name": "old", "config": {"presentation": {"agentStyle": "formal"}}}]}, True),
    ({"personalizationMapping": [{"name": "old", "configuration": {"agentLanguage": "french"}}]}, True),
])
def test_an_agent_goes_without_a_place_only_when_an_ai_service_rewrites_it(config, asks):
    assert dispatch._personalizes_with_ai(config) is asks


class _Speech(tts.Text2Speech):
    """A voice that waits for ``ask`` before it answers one silent sample."""

    configuration = {}

    def __init__(self, ask):
        self.ask = ask

    def text2speech(self, text, language=None):
        self.ask()
        audio = io.BytesIO()
        with wave.open(audio, "wb") as clip:
            clip.setparams((1, 2, 8000, 1, "NONE", ""))
            clip.writeframes(b"\0\0")
        return tts.SpeechAudio(audio.getvalue())


FORMAL_AGENT = {**AGENT_DIAGRAM, "config": {"presentation": {"agentStyle": "formal"}, "openaiApiKey": "unused"}}


def _with_formal_agent(generator):
    project = _PROJECT_CASES[generator][0]
    return PROJECT, {**project, "diagrams": {**project["diagrams"], "AgentDiagram": [FORMAL_AGENT]}}


def _with_agent_config_of_the_project():
    project = _PROJECT_CASES["web_app"][0]
    return PROJECT, {**project, "settings": {"generator": "web_app", "config": {"agentConfig": FORMAL_AGENT["config"]}}}


READ_ALOUD_GUI = _gui("true")


def _read_aloud(config):
    url, project = _project("web_app", "GUINoCodeDiagram")
    if not config:
        project["diagrams"]["GUINoCodeDiagram"] = [{**GUI_DIAGRAM, "model": READ_ALOUD_GUI}]
    return url, {**project, "settings": {"generator": "web_app", "config": config}}


@pytest.mark.parametrize("url, body", [
    pytest.param(*_one("agent", FORMAL_AGENT), id="agent"),
    pytest.param(*_with_formal_agent("web_app"), id="web-app-agent"),
    pytest.param(*_with_agent_config_of_the_project(), id="web-app-agent-config-of-the-project"),
    pytest.param(*_with_formal_agent("docker_compose"), id="docker-compose-agent"),
    pytest.param(*_read_aloud({}), id="web-app-read-aloud"),
    pytest.param(*_read_aloud({"webAppVersions": [{"slug": "base", "guiModel": READ_ALOUD_GUI}]}),
                 id="web-app-version-read-aloud"),
])
def test_generations_waiting_for_an_ai_service_do_not_hold_up_the_others(monkeypatch, url, body):
    monkeypatch.setattr(dispatch, "MAX_CONCURRENT_GENERATIONS", 2, raising=False)
    asked, answer = [], threading.Event()

    def ask(*args, **kwargs):
        asked.append(1)
        assert answer.wait(TIMEOUT)
        return "\n".join(f"{number}. rewritten" for number in range(1, 100))

    monkeypatch.setattr(agent_personalization, "call_openai_chat", ask)
    monkeypatch.setattr(tts, "create_text2speech", lambda api_key=None: _Speech(ask))
    plain_url, plain = _one("python")

    async def scenario(client):
        waiting = [asyncio.create_task(client.post(url, json=body)) for _ in range(2)]
        try:
            while len(asked) < 2:
                assert not any(task.done() for task in waiting), "answered without asking the AI service"
                await asyncio.sleep(0.01)
            other = await asyncio.wait_for(client.post(plain_url, json=plain), 10)
        finally:
            answer.set()
        return other, await asyncio.gather(*waiting)

    other, responses = _on_one_loop(scenario)

    assert other.status_code == 200
    assert [response.status_code for response in responses] == [200, 200]
