"""A Generate request leaves the event loop free for every other request.

The conversion of class and GUI diagrams used to run on the loop, so one large diagram held up all
visitors, and nothing limited how many generations ran at once.
"""

import asyncio
import threading

import httpx
import pytest

from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.services.generation import dispatch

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


def test_generations_over_the_cap_wait_and_other_requests_are_answered(monkeypatch):
    monkeypatch.setattr(dispatch, "MAX_CONCURRENT_GENERATIONS", 2, raising=False)
    build, started, go = dispatch.build_generator, [], threading.Event()

    def blocked(*args, **kwargs):
        started.append(1)
        assert go.wait(TIMEOUT)
        return build(*args, **kwargs)

    monkeypatch.setattr(dispatch, "build_generator", blocked)
    url, body = _one("python")

    async def scenario(client):
        requests = [asyncio.create_task(client.post(url, json=body)) for _ in range(3)]
        try:
            while len(started) < 2:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.3)  # time for a third to start, if it could
            other = await asyncio.wait_for(client.get("/besser_api/"), 10)
            running = len(started)
        finally:
            go.set()
        return other, running, await asyncio.gather(*requests)

    other, running, responses = _on_one_loop(scenario)

    assert other.status_code == 200
    assert running == 2
    assert [response.status_code for response in responses] == [200, 200, 200]  # the third waited, not refused


def test_a_failed_generation_gives_its_place_back(monkeypatch):
    """With one place: a project handed on to the single-diagram path takes it once, and an error frees it."""
    monkeypatch.setattr(dispatch, "MAX_CONCURRENT_GENERATIONS", 1, raising=False)
    calls = [_one("python", _class_diagram("Book Copy!")), _project("python"), _project("backend"), _one("python")]

    responses = _on_one_loop(lambda client: asyncio.gather(*(client.post(url, json=body) for url, body in calls)))

    assert [response.status_code for response in responses] == [400, 200, 200, 200]
