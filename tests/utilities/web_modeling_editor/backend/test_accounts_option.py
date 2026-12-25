"""The ``accounts`` option of the backend and web app generators, through the generation endpoints.

The editor's switch "People sign in" sends ``accounts: true`` in the request's config. Without it,
or with a project saved before the switch existed, the answer is the app as it was: open to anyone.
"""

import io
import zipfile

import pytest

from tests.utilities.web_modeling_editor.backend.test_github_round_trip import SESSION, github  # noqa: F401 (fixture)
from tests.utilities.web_modeling_editor.backend.test_traced_generation_all import (
    AGENT_DIAGRAM,
    CLASS_DIAGRAM,
    GUI_DIAGRAM,
    PLAIN,
    PLAIN_PROJECT,
)


def _project(generator, config):
    diagrams = {"ClassDiagram": [CLASS_DIAGRAM], "GUINoCodeDiagram": [GUI_DIAGRAM], "AgentDiagram": [AGENT_DIAGRAM]}
    return {"id": "p", "type": "BesserProject", "name": "Library", "createdAt": "2026-01-01T00:00:00Z",
            "diagrams": diagrams, "currentDiagramIndices": dict.fromkeys(diagrams, 0),
            "currentDiagramType": "ClassDiagram", "settings": {"generator": generator, "config": config}}


def _files(response):
    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def _of_accounts(files):
    return sorted(name for name in files if "accounts" in name.lower())


def test_the_backend_of_one_diagram_has_accounts_when_asked(client):
    files = _files(client.post(PLAIN, json={**CLASS_DIAGRAM, "generator": "backend", "config": {"accounts": True}}))
    assert _of_accounts(files) == ["accounts.py"]
    assert b"accounts.install(app)" in files["main_api.py"]
    assert "accounts" in files["BESSER_GENERATION.md"].decode()


def test_a_web_app_has_accounts_in_its_backend_and_its_screens_when_asked(client):
    files = _files(client.post(PLAIN_PROJECT, json=_project("web_app", {"accounts": True})))
    assert "backend/accounts.py" in files
    assert "frontend/src/accounts/AccountGate.tsx" in files
    assert b"<AccountGate>" in files["frontend/src/index.tsx"]
    assert "## Accounts" in files["README.md"].decode()
    assert "accounts" in files["BESSER_GENERATION.md"].decode()


@pytest.mark.parametrize("generator", ["backend", "web_app"])
@pytest.mark.parametrize("config", [{"accounts": False}, {"tests": False}])
def test_without_the_option_the_app_is_as_before(client, generator, config):
    files = _files(client.post(PLAIN_PROJECT, json=_project(generator, config)))
    plain = _files(client.post(PLAIN_PROJECT, json=_project(generator, {})))
    assert _of_accounts(files) == []
    assert {name: content for name, content in files.items() if name != "BESSER_GENERATION.md"} == {
        name: content for name, content in plain.items() if name != "BESSER_GENERATION.md"}


@pytest.mark.parametrize("generator", ["backend", "web_app"])
def test_a_value_that_is_not_true_or_false_is_refused(client, generator):
    response = client.post(PLAIN_PROJECT, json=_project(generator, {"accounts": "yes"}))
    assert response.status_code == 400
    assert "accounts must be true or false" in response.text


@pytest.mark.parametrize("accounts, status", [(True, 400), (False, 200)])
def test_an_app_whose_people_sign_in_is_not_deployed_to_render(client, github, accounts, status):  # noqa: F811
    """Render's free plan loses the accounts, and the next visitor would become the administrator."""
    project = _project("web_app", {})
    project["settings"]["generatorOptions"] = {"web_app": {"accounts": accounts}}
    project["deploy_config"] = {"repo_name": "library"}

    response = client.post("/besser_api/github/deploy-webapp", json=project, headers=SESSION)

    assert response.status_code == status, response.text
    assert bool(github.repos) is not accounts
    if accounts:
        assert "would become its administrator" in response.json()["detail"]
