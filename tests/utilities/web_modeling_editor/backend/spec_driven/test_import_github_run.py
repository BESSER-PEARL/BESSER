"""HTTP-level tests for POST /besser_api/spec-driven/import-github-run.

The endpoint downloads an existing BESSER-created repo, registers its
code tree as a run (usable as a modify seed) and returns the repo's
re-importable model. These tests mock ``GitHubService`` (patching the
router's factory + token lookup) so nothing touches the real GitHub API.
"""

import asyncio
import json
import os
import tempfile

import httpx
import pytest
from httpx._transports.asgi import ASGITransport
from pydantic import ValidationError

from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.models.spec_driven import ImportGitHubRunRequest
from besser.utilities.web_modeling_editor.backend.routers import (
    spec_driven_router as router_module,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven import github_sync
from tests.utilities.web_modeling_editor.backend.spec_driven.test_runner import (
    _clear_registry,
)
from besser.utilities.web_modeling_editor.backend.settings import get_settings
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime


BASE_URL = "http://testserver"
IMPORT_URL = "/besser_api/spec-driven/import-github-run"


@pytest.fixture(autouse=True)
def reset_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "llm_run_workspace_root", str(tmp_path))
    asyncio.run(_clear_registry())
    yield
    asyncio.run(_clear_registry())


def _head_of(branch: str) -> str:
    """A fake 40-hex commit sha per branch."""
    return (branch.encode().hex() * 40)[:40]


# ---------------------------------------------------------------------
# Fakes / helpers
# ---------------------------------------------------------------------


def _project_export() -> dict:
    """A minimal re-importable V2 project-export envelope."""
    return {
        "id": "test-project",
        "type": "BesserProject",
        "name": "TestProject",
        "diagrams": {
            "ClassDiagram": [{"id": "cd1", "title": "Library", "model": {}}]
        },
        "currentDiagramIndices": {"ClassDiagram": 0},
    }


class _FakeGitHubService:
    """Records calls and materialises a fake extracted repo tree.

    ``download_repo_tarball`` builds a temp directory (as the real method
    would after extraction) and remembers its path so the test can assert
    that the registered run's ``temp_dir`` points at exactly that tree.
    """

    def __init__(self, *, with_model=True, branches=None, get_branches_404=False, default_branch="main", sql=None):
        self._with_model = with_model
        self._sql = sql  # text of a db/schema.sql to put in the repo
        self._branches = ["main"] if branches is None else branches
        self._default_branch = default_branch
        self._get_branches_404 = get_branches_404
        self.extract_dir = None
        self.tarball_ref = None

    async def get_branches(self, owner, repo_name, per_page=100):
        if self._get_branches_404:
            request = httpx.Request(
                "GET", "https://api.github.com/repos/test-owner/x/branches"
            )
            response = httpx.Response(404, request=request)
            raise httpx.HTTPStatusError(
                "Not Found", request=request, response=response
            )
        return self._branches

    async def get_default_branch(self, owner, repo_name):
        await self.get_branches(owner, repo_name)  # same 404 when the repo is missing
        return self._default_branch

    async def get_branch_head(self, owner, repo_name, branch):
        return _head_of(branch)

    async def download_repo_tarball(self, owner, repo, ref, dest_dir=None):
        self.tarball_ref = ref
        d = dest_dir or tempfile.mkdtemp(prefix="besser_gh_import_test_")
        # A code file — the modify seed reads this via temp_dir.
        os.makedirs(os.path.join(d, "backend"), exist_ok=True)
        with open(os.path.join(d, "backend", "main.py"), "w", encoding="utf-8") as fh:
            fh.write("print('hi')\n")
        if self._with_model:
            os.makedirs(os.path.join(d, "buml"), exist_ok=True)
            with open(
                os.path.join(d, "buml", "diagrams.json"), "w", encoding="utf-8"
            ) as fh:
                json.dump(_project_export(), fh)
        if self._sql is not None:
            os.makedirs(os.path.join(d, "db"), exist_ok=True)
            with open(os.path.join(d, "db", "schema.sql"), "w", encoding="utf-8") as fh:
                fh.write(self._sql)
        self.extract_dir = d
        return d


def _install(monkeypatch, fake):
    """Patch the GitHub factory + token lookup in the router namespace."""
    monkeypatch.setattr(github_sync, "create_github_service", lambda token: fake)
    monkeypatch.setattr(router_module, "get_user_token", lambda _sessions, sid: "fake-token")


def _post(body: dict, headers: dict | None = None) -> httpx.Response:
    transport = ASGITransport(app=app)

    async def _run() -> httpx.Response:
        async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as ac:
            return await ac.post(IMPORT_URL, json=body, headers=headers or {})

    return asyncio.run(_run())


# ---------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------


class TestImportGitHubRun:
    def test_repo_with_model_returns_run_and_project(self, monkeypatch):
        fake = _FakeGitHubService(with_model=True)
        _install(monkeypatch, fake)

        body = {"owner": "test-owner", "repo": "my-app"}
        r = _post(body, headers={"X-GitHub-Session": "sess"})
        assert r.status_code == 200
        data = r.json()

        assert data["has_model"] is True
        assert data["project"] == _project_export()
        assert data["owner"] == "test-owner"
        assert data["repo"] == "my-app"
        assert data["branch"] == "main"

        # The run is registered and its temp_dir is the extracted repo tree.
        run_id = data["run_id"]
        entry = asyncio.run(current_runtime().registry.get(run_id))
        assert entry is not None
        assert entry.temp_dir == fake.extract_dir

    def test_repo_without_model_has_model_false(self, monkeypatch):
        fake = _FakeGitHubService(with_model=False)
        _install(monkeypatch, fake)

        body = {"owner": "test-owner", "repo": "my-app"}
        r = _post(body, headers={"X-GitHub-Session": "sess"})
        assert r.status_code == 200
        data = r.json()

        assert data["has_model"] is False
        assert data["project"] is None
        assert data["message"]  # a human-readable hint is present

        # A run is still registered so the code can be used as a modify seed.
        run_id = data["run_id"]
        entry = asyncio.run(current_runtime().registry.get(run_id))
        assert entry is not None
        assert entry.temp_dir == fake.extract_dir

    def test_repo_with_a_sql_schema_proposes_its_model_with_deviations_and_trace(self, monkeypatch):
        fake = _FakeGitHubService(
            with_model=False, sql="CREATE TABLE customer (id INT PRIMARY KEY, email VARCHAR(80) NOT NULL UNIQUE);\n")
        _install(monkeypatch, fake)

        r = _post({"owner": "test-owner", "repo": "shop"}, headers={"X-GitHub-Session": "sess"})
        assert r.status_code == 200
        data = r.json()

        assert data["has_model"] is False
        assert data["analysis"] is None  # no code reading: the schema file is the source
        names = [n["data"]["name"] for n in data["proposed_diagram"]["model"]["nodes"] if n["type"] == "class"]
        assert names == ["customer"]
        source = data["source_import"]
        assert (source["kind"], source["dialect"], source["name"]) == ("ddl", "mysql", "db/schema.sql")
        assert isinstance(source["warnings"], list) and source["trace"]["artifacts"]

    def test_repo_without_a_sql_schema_has_no_source_import(self, monkeypatch):
        _install(monkeypatch, _FakeGitHubService(with_model=False))
        r = _post({"owner": "test-owner", "repo": "my-app"}, headers={"X-GitHub-Session": "sess"})
        assert r.json()["source_import"] is None

    def test_requested_branch_is_honoured(self, monkeypatch):
        fake = _FakeGitHubService(branches=["main", "dev"])
        _install(monkeypatch, fake)

        body = {"owner": "test-owner", "repo": "my-app", "branch": "dev"}
        r = _post(body, headers={"X-GitHub-Session": "sess"})
        assert r.status_code == 200
        assert r.json()["branch"] == "dev"
        # The resolved branch's head commit is what is downloaded and returned.
        assert fake.tarball_ref == _head_of("dev")
        assert r.json()["commit_sha"] == _head_of("dev")

    def test_missing_github_session_returns_401(self, monkeypatch):
        fake = _FakeGitHubService()
        _install(monkeypatch, fake)

        body = {"owner": "test-owner", "repo": "my-app"}
        r = _post(body)  # no X-GitHub-Session header
        assert r.status_code == 401

    def test_missing_repo_returns_404_repo_missing(self, monkeypatch):
        fake = _FakeGitHubService(get_branches_404=True)
        _install(monkeypatch, fake)

        body = {"owner": "test-owner", "repo": "does-not-exist"}
        r = _post(body, headers={"X-GitHub-Session": "sess"})
        assert r.status_code == 404
        assert r.json()["detail"] == "repo_missing"

    def test_oversized_repo_returns_400_with_message(self, monkeypatch):
        # download_repo_tarball signals every size/member cap as ValueError;
        # the user must see why, not a generic 500.
        fake = _FakeGitHubService()

        async def _too_large(owner, repo, ref, dest_dir=None):
            raise ValueError(
                "Repository archive exceeds the 100 MB size cap; refusing to download."
            )

        fake.download_repo_tarball = _too_large
        _install(monkeypatch, fake)

        r = _post({"owner": "test-owner", "repo": "my-app"}, headers={"X-GitHub-Session": "sess"})
        assert r.status_code == 400
        assert "100 MB size cap" in r.json()["detail"]

    @pytest.mark.parametrize(
        "owner, repo",
        [
            ("test-owner", ".."),
            ("test-owner", "my-app/../../user"),
            ("../orgs", "my-app"),
            ("test owner", "my-app"),
            ("test-owner", "my-app?ref=x"),
        ],
    )
    def test_invalid_owner_or_repo_returns_422(self, monkeypatch, owner, repo):
        """A request-model check like the other body fields: 422, not the backend's 400."""
        fake = _FakeGitHubService()
        _install(monkeypatch, fake)

        r = _post({"owner": owner, "repo": repo}, headers={"X-GitHub-Session": "sess"})
        assert r.status_code == 422
        assert "Invalid GitHub owner or repository name." in r.json()["detail"][0]["msg"]
        assert fake.tarball_ref is None

    def test_the_body_is_checked_before_the_session(self, monkeypatch):
        """As for a missing ``owner``: a malformed body answers 422 even without a session."""
        _install(monkeypatch, _FakeGitHubService())

        assert _post({"owner": "../orgs", "repo": "my-app"}).status_code == 422
        assert _post({"repo": "my-app"}).status_code == 422
        assert _post({"owner": "test-owner", "repo": "my-app"}).status_code == 401

    def test_dotted_repo_name_is_accepted(self, monkeypatch):
        fake = _FakeGitHubService()
        _install(monkeypatch, fake)

        r = _post({"owner": "test_owner-1", "repo": "my.app_v2"}, headers={"X-GitHub-Session": "sess"})
        assert r.status_code == 200


class TestImportGitHubRunRequest:
    """The service reads ``owner``, ``repo`` and ``model_path`` straight from the
    request, so a request that holds an unchecked one cannot be built."""

    @pytest.mark.parametrize("fields", [
        {"owner": "../orgs"},
        {"repo": "my-app/../../user"},
        {"repo": ".."},
        {"model_path": "../secrets.json"},
        {"model_path": "buml/../../secrets.json"},
        {"model_path": "/etc/passwd.json"},
        {"model_path": "notes.txt"},
    ])
    def test_an_unsafe_name_or_path_is_refused(self, fields):
        with pytest.raises(ValidationError):
            ImportGitHubRunRequest(**{"owner": "ana", "repo": "shop", **fields})

    def test_names_are_stripped_and_a_repo_json_path_is_kept(self):
        req = ImportGitHubRunRequest(owner=" ana ", repo=" my.app_v2 ", model_path="models/library.json")
        assert (req.owner, req.repo, req.model_path) == ("ana", "my.app_v2", "models/library.json")
