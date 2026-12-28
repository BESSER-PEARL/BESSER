"""The ``tests`` option of the backend and web app generators, through the generation endpoints.

Both generators could write the backend's API tests, but the endpoints passed them no such option,
so nobody using the editor's backend could get them.
"""

import io
import zipfile

import pytest

from tests.utilities.web_modeling_editor.backend.test_traced_generation_all import (
    AGENT_DIAGRAM,
    CLASS_DIAGRAM,
    GUI_DIAGRAM,
    PLAIN,
    PLAIN_PROJECT,
)

TESTS = {"conftest.py", "samples.py", "test_generated_api.py"}


def _project(generator, config):
    diagrams = {"ClassDiagram": [CLASS_DIAGRAM], "GUINoCodeDiagram": [GUI_DIAGRAM], "AgentDiagram": [AGENT_DIAGRAM]}
    return {"id": "p", "type": "BesserProject", "name": "Library", "createdAt": "2026-01-01T00:00:00Z",
            "diagrams": diagrams, "currentDiagramIndices": dict.fromkeys(diagrams, 0),
            "currentDiagramType": "ClassDiagram", "settings": {"generator": generator, "config": config}}


def _names(response):
    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        return set(archive.namelist()), archive.read("BESSER_GENERATION.md").decode()


def _tests_in(names, folder):
    return {name.rsplit("/", 1)[1] for name in names if name.startswith(f"{folder}tests/") and name.endswith(".py")}


def test_the_backend_of_one_diagram_comes_with_its_tests_when_asked(client):
    names, provenance = _names(client.post(PLAIN, json={**CLASS_DIAGRAM, "generator": "backend",
                                                        "config": {"tests": True}}))
    assert _tests_in(names, "") == TESTS
    assert "tests" in provenance


@pytest.mark.parametrize("generator, folder", [("backend", ""), ("web_app", "backend/")])
def test_a_project_generation_comes_with_its_tests_when_asked(client, generator, folder):
    names, _ = _names(client.post(PLAIN_PROJECT, json=_project(generator, {"tests": True})))
    assert _tests_in(names, folder) == TESTS


def test_every_version_of_a_personalised_web_app_has_the_tests(client):
    versions = [{"slug": slug, "guiModel": GUI_DIAGRAM["model"]} for slug in ("base", "young")]
    names, _ = _names(client.post(PLAIN_PROJECT, json=_project("web_app", {"tests": True, "webAppVersions": versions})))
    assert [_tests_in(names, f"{slug}/backend/") for slug in ("base", "young")] == [TESTS, TESTS]


@pytest.mark.parametrize("generator, folder", [("backend", ""), ("web_app", "backend/")])
@pytest.mark.parametrize("config", [{}, {"tests": False}, {"tests": None}])
def test_no_tests_unless_asked(client, generator, folder, config):
    names, _ = _names(client.post(PLAIN_PROJECT, json=_project(generator, config)))
    assert _tests_in(names, folder) == set()


@pytest.mark.parametrize("generator", ["backend", "web_app"])
@pytest.mark.parametrize("value", ["false", 1])
def test_a_value_that_is_no_boolean_is_refused(client, generator, value):
    response = client.post(PLAIN_PROJECT, json=_project(generator, {"tests": value}))
    assert response.status_code == 400
    assert "tests must be true or false" in response.json()["detail"]
