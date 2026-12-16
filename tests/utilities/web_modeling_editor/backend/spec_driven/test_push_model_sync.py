"""HTTP-level test: push prefers the run's model-synced export.

A MODIFY run whose instruction implied new domain entities stores
an ``updated_project_export`` on its ``SmartRunEntry``. The push endpoint
must write ``buml/diagrams.json`` from THAT export (so the pushed model
matches the code), falling back to the request's ``projectExport`` only
when the entry has none.

Mocks ``GitHubService`` and captures the ``buml/diagrams.json`` content at
push time, so nothing touches the real GitHub API.
"""

import asyncio
import json
import os
import tempfile
import time

import httpx
import pytest
from httpx._transports.asgi import ASGITransport

from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.routers import (
    spec_driven_router as router_module,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven import github_sync
from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    SmartRunEntry,
)
from tests.utilities.web_modeling_editor.backend.spec_driven.test_model_assembly import (
    CLASS_DIAGRAM_MODEL,
)
from tests.utilities.web_modeling_editor.backend.spec_driven.test_runner import (
    _clear_registry,
)
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime


BASE_URL = "http://testserver"
PUSH_URL = "/besser_api/spec-driven/push-to-github"


@pytest.fixture(autouse=True)
def reset_registry():
    asyncio.run(_clear_registry())
    yield
    asyncio.run(_clear_registry())


class _CapturingGitHubService:
    """Reads buml/diagrams.json out of the pushed workdir at call time."""

    def __init__(self):
        self.pushed_diagrams_json = None

    async def get_authenticated_user(self):
        return {"login": "test-owner"}

    async def create_repository(
        self, repo_name, description="", is_private=False, auto_init=False
    ):
        return {"default_branch": "main"}

    async def get_branches(self, owner, repo_name, per_page=100):
        return ["main"]

    async def get_default_branch(self, owner, repo_name):
        return "main"

    async def get_branch_head(self, owner, repo_name, branch):
        return "a" * 40

    async def get_tree_entries(self, owner, repo_name, commit_sha):
        return {}

    async def get_file_content(self, owner, repo_name, file_path, branch="main", ref=None):
        return None

    async def add_topic(self, owner, repo_name, topic):
        self.topics = getattr(self, "topics", []) + [topic]

    async def create_pull_request(self, owner, repo_name, head, base, title, body):
        self.pull_request = dict(head=head, base=base, title=title)
        return {"number": 7, "html_url": f"https://github.com/{owner}/{repo_name}/pull/7"}

    async def push_directory_to_repo(
        self,
        owner,
        repo_name,
        directory_path,
        commit_message="",
        branch="main",
        preserve_existing_files=False,
        base_commit_sha=None,
        keep_path=None,
        model_merge=None,
        base_hashes=None,
    ):
        path = os.path.join(directory_path, "buml", "diagrams.json")
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                self.pushed_diagrams_json = json.load(fh)
        return {"commit_sha": "d" * 40, "total_files": 1, "uploaded_files": [], "status": "pushed",
                "own_commit_sha": "d" * 40}


def _install(monkeypatch, fake):
    monkeypatch.setattr(github_sync, "create_github_service", lambda token: fake)
    monkeypatch.setattr(router_module, "get_user_token", lambda _sessions, sid: "fake-token")


def _export(name: str) -> dict:
    """A re-importable ProjectInput-shaped export tagged by ``name``."""
    return {
        "id": "test-project",
        "type": "BesserProject",
        "name": name,
        "createdAt": "2026-04-15T00:00:00Z",
        "diagrams": {
            "ClassDiagram": [
                {"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}
            ]
        },
        "currentDiagramIndices": {"ClassDiagram": 0},
    }


def _seed_run(run_id: str, *, updated_export: dict | None) -> str:
    tmp = tempfile.mkdtemp(prefix="besser_smart_pushsync_")
    with open(os.path.join(tmp, "main.py"), "w", encoding="utf-8") as fh:
        fh.write("print('hi')\n")
    entry = SmartRunEntry(
        file_path=os.path.join(tmp, "main.py"),
        file_name="main.py",
        is_zip=False,
        temp_dir=tmp,
        created_at=time.time(),
        updated_project_export=updated_export,
    )
    asyncio.run(current_runtime().registry.put(run_id, entry))
    return tmp


def _post(body: dict, headers: dict | None = None) -> httpx.Response:
    transport = ASGITransport(app=app)

    async def _run() -> httpx.Response:
        async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as ac:
            return await ac.post(PUSH_URL, json=body, headers=headers or {})

    return asyncio.run(_run())


def test_push_prefers_updated_project_export(monkeypatch):
    """Entry carries a model-synced export → diagrams.json is written from
    it, NOT from the request's (stale) projectExport."""
    run_id = "a" * 32
    _seed_run(run_id, updated_export=_export("UPDATED_PROJECT"))
    fake = _CapturingGitHubService()
    _install(monkeypatch, fake)

    body = {
        "run_id": run_id,
        "projectExport": _export("REQUEST_PROJECT"),
        "deploy_config": {"repo_name": "my-generated-app"},
    }
    r = _post(body, headers={"X-GitHub-Session": "sess"})
    assert r.status_code == 200
    assert fake.pushed_diagrams_json is not None
    # The model-synced export won — not the request's.
    assert fake.pushed_diagrams_json["name"] == "UPDATED_PROJECT"
    # ...and comes back, so the editor shows the model the repo now holds.
    assert r.json()["project_export"]["name"] == "UPDATED_PROJECT"


def _component(diagram_id: str, name: str, planned_by: str | None = None) -> dict:
    return {"id": diagram_id, "title": diagram_id, **({"plannedBy": planned_by} if planned_by else {}), "model": {
        "type": "ComponentDiagram", "version": "4.0.0", "edges": [],
        "nodes": [{"id": f"n-{name}", "type": "component", "position": {"x": 0, "y": 0}, "data": {"name": name}}]}}


def _pushed_components(monkeypatch, *, run: list, editor: list) -> list[tuple]:
    """Push a run whose model sync changed the class model; the Component diagrams that reach the repository."""
    run_id = "e" * 32
    updated, sent = _export("UPDATED_PROJECT"), _export("REQUEST_PROJECT")
    updated["diagrams"]["ComponentDiagram"] = run
    if editor:  # the editor's export leaves out a diagram type with no content
        sent["diagrams"]["ComponentDiagram"] = editor
    _seed_run(run_id, updated_export=updated)
    fake = _CapturingGitHubService()
    _install(monkeypatch, fake)
    response = _post({"run_id": run_id, "projectExport": sent, "deploy_config": {"repo_name": "my-generated-app"}},
                     headers={"X-GitHub-Session": "sess"})
    assert response.status_code == 200
    assert fake.pushed_diagrams_json["name"] == "UPDATED_PROJECT", "the class model is still the run's"
    return [(d["id"], d["model"]["nodes"][0]["data"]["name"])
            for d in fake.pushed_diagrams_json["diagrams"].get("ComponentDiagram", [])]


def test_push_after_model_sync_keeps_the_architecture_planned_during_the_run(monkeypatch):
    """The editor holds it by now; the run's export is the project as it was before."""
    mine = _component("mine", "Mine")
    assert _pushed_components(monkeypatch, run=[mine], editor=[mine, _component("plan", "Edited since", "run-1")]) == [
        ("mine", "Mine"), ("plan", "Edited since")]
    # Deleted by the user while the run went on.
    assert _pushed_components(monkeypatch, run=[mine, _component("plan", "Old", "run-0")], editor=[mine]) == [("mine", "Mine")]
    assert _pushed_components(monkeypatch, run=[_component("plan", "Old", "run-0")], editor=[]) == []


def test_push_after_model_sync_without_a_planned_diagram_writes_the_runs_export(monkeypatch):
    assert _pushed_components(monkeypatch, run=[_component("mine", "As sent")],
                              editor=[_component("mine", "Edited")]) == [("mine", "As sent")]


def test_push_from_a_process_that_did_not_run_it_writes_the_synced_export(monkeypatch, tmp_path):
    """The worker runs the edit and the backend serves the push: the backend
    finds the run on disk, and must still write and return the synced model."""
    run_id = "c" * 32
    workspace = tmp_path / f"{runner_module.LLM_TEMP_DIR_PREFIX}{run_id}_abcd1234"
    workspace.mkdir()
    (workspace / "main.py").write_text("print('hi')\n")
    monkeypatch.setattr(runner_module, "_run_workspace_root", lambda: str(tmp_path))
    asyncio.run(current_runtime().registry.put(run_id, SmartRunEntry(
        file_path=str(workspace / "main.py"), file_name="main.py", is_zip=False,
        temp_dir=str(workspace), created_at=time.time(), updated_project_export=_export("UPDATED_PROJECT"))))
    current_runtime().registry._entries.pop(run_id)
    fake = _CapturingGitHubService()
    _install(monkeypatch, fake)

    r = _post({
        "run_id": run_id,
        "projectExport": _export("REQUEST_PROJECT"),
        "deploy_config": {"repo_name": "my-generated-app"},
    }, headers={"X-GitHub-Session": "sess"})

    assert r.status_code == 200
    assert fake.pushed_diagrams_json["name"] == "UPDATED_PROJECT"
    assert r.json()["project_export"]["name"] == "UPDATED_PROJECT"


def test_push_falls_back_to_request_export_when_no_delta(monkeypatch):
    """No stored delta (generate/resume, or a no-op modify) → diagrams.json
    is written from the request's projectExport."""
    run_id = "b" * 32
    _seed_run(run_id, updated_export=None)
    fake = _CapturingGitHubService()
    _install(monkeypatch, fake)

    body = {
        "run_id": run_id,
        "projectExport": _export("REQUEST_PROJECT"),
        "deploy_config": {"repo_name": "my-generated-app"},
    }
    r = _post(body, headers={"X-GitHub-Session": "sess"})
    assert r.status_code == 200
    assert fake.pushed_diagrams_json is not None
    assert fake.pushed_diagrams_json["name"] == "REQUEST_PROJECT"
    assert r.json()["project_export"] is None  # the editor already holds this model


def test_push_keeps_the_chat_when_writing_the_run_export(monkeypatch):
    """BESSER#853: the run's export is built from the generation payload, which
    leaves the assistant conversation out. Pushing it must keep the chat the
    editor sent, or a project opened from the repo on another device has none."""
    run_id = "c" * 32
    _seed_run(run_id, updated_export=_export("UPDATED_PROJECT"))
    fake = _CapturingGitHubService()
    _install(monkeypatch, fake)

    conversation = {"turns": [{"role": "user", "content": "Build a library app"}]}
    request_project = {**_export("REQUEST_PROJECT"), "assistantConversation": conversation}
    body = {
        "run_id": run_id,
        # The editor sends a V2 envelope.
        "projectExport": {"project": request_project, "version": "2.0.0"},
        "deploy_config": {"repo_name": "my-generated-app"},
    }
    r = _post(body, headers={"X-GitHub-Session": "sess"})
    assert r.status_code == 200
    assert fake.pushed_diagrams_json["project"]["name"] == "UPDATED_PROJECT"
    assert fake.pushed_diagrams_json["project"]["assistantConversation"] == conversation
    assert r.json()["project_export"]["project"]["assistantConversation"] == conversation


def _envelope(project: dict, **envelope) -> dict:
    """The V2 envelope the editor's buildGitHubExportEnvelope sends."""
    return {"project": project, "exportedAt": "2026-12-01T10:00:00.000Z", "version": "2.0.0", **envelope}


def test_push_of_the_run_export_keeps_the_editors_envelope(monkeypatch):
    """A model-synced modify push writes the run's model inside the envelope the editor
    sent: its trace and editor version, and the project's assistant usage (per local copy)."""
    run_id = "e" * 32
    _seed_run(run_id, updated_export=_export("UPDATED_PROJECT"))
    fake = _CapturingGitHubService()
    _install(monkeypatch, fake)

    conversation = {"turns": [{"role": "user", "content": "Build a library app"}]}
    usage = {"local-1": {"turns": 2, "inputTokens": 400, "outputTokens": 90, "cachedTokens": 100,
                         "costUsd": 0.01, "unpricedTurns": 0, "byModel": {}, "updatedAt": "2026-12-01"}}
    trace = {"version": 1, "operations": [{"id": "o1"}]}
    request_project = {**_export("REQUEST_PROJECT"), "assistantConversation": conversation,
                       "assistantUsage": usage}
    body = {
        "run_id": run_id,
        "projectExport": _envelope(request_project, trace=trace, besserVersion="8.10.0",
                                   editorVersion="4.2.0"),
        "deploy_config": {"repo_name": "my-generated-app"},
    }
    r = _post(body, headers={"X-GitHub-Session": "sess"})
    assert r.status_code == 200
    pushed = fake.pushed_diagrams_json
    assert pushed["project"]["name"] == "UPDATED_PROJECT"
    assert pushed["trace"] == trace
    assert pushed["editorVersion"] == "4.2.0"
    assert pushed["besserVersion"]  # stamped by the writer
    assert pushed["project"]["assistantUsage"] == usage
    assert pushed["project"]["assistantConversation"] == conversation
    returned = r.json()["project_export"]
    assert returned["project"]["name"] == "UPDATED_PROJECT" and returned["trace"] == trace


def test_push_of_the_run_export_respects_the_editors_opt_out(monkeypatch):
    """The user left the chat (and so the trace) out of the push: the run's own copy of the
    trace, from the generation request, must not bring it back."""
    run_id = "f" * 32
    _seed_run(run_id, updated_export={**_export("UPDATED_PROJECT"), "trace": {"operations": [{"id": "o1"}]}})
    fake = _CapturingGitHubService()
    _install(monkeypatch, fake)

    body = {
        "run_id": run_id,
        "projectExport": _envelope(_export("REQUEST_PROJECT"), editorVersion="4.2.0"),
        "deploy_config": {"repo_name": "my-generated-app"},
    }
    r = _post(body, headers={"X-GitHub-Session": "sess"})
    assert r.status_code == 200
    pushed = fake.pushed_diagrams_json
    assert pushed["project"]["name"] == "UPDATED_PROJECT"
    assert "trace" not in pushed and "trace" not in pushed["project"]
    assert "assistantConversation" not in pushed["project"]
