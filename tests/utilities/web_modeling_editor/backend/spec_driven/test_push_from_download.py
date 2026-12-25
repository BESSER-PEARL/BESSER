"""A run whose workspace has expired is pushed from its ZIP download, as an edit starts from it."""

import asyncio
import json
import os
import shutil
from datetime import datetime
from types import SimpleNamespace

import pytest

from besser.spec_driven_agent.state.project_files import record_project_files
from besser.utilities.web_modeling_editor.backend.services.deployment import model_attribution
from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module
from besser.utilities.web_modeling_editor.backend.services.spec_driven.github_sync import run_seed
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    GITHUB_SOURCE_FILENAME,
    SmartGenerationRunner,
    _seed_workspace_from_archive,
    modify_base,
    run_download_dir,
)
from besser.utilities.web_modeling_editor.backend.settings import get_settings
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven.test_push_smart_to_github import (
    _FakeGitHubService,
    _install,
    _post,
    _project_export,
    _seed_run,
)
from tests.utilities.web_modeling_editor.backend.spec_driven.test_runner import (
    _build_request,
    _clear_registry,
    _collect_frames,
    _FakeClient,
    _MultiFileOrchestrator,
)


class _Orchestrator(_MultiFileOrchestrator):
    def run(self, instructions):
        out = super().run(instructions)
        for name, content in {"README.md": "# Shop\n", "mvnw": "#!/bin/sh\n", "AGENTS.md": "House rules.\n",
                              "vendor/dist/lib.js": "lib();\n", ".gitignore": "*.log\n"}.items():
            os.makedirs(os.path.dirname(os.path.join(out, name)), exist_ok=True)
            with open(os.path.join(out, name), "w", encoding="utf-8") as fh:
                fh.write(content)
        os.chmod(os.path.join(out, "mvnw"), 0o755)
        record_project_files(out)  # vendor/dist is the project's own, not a build's output
        return out


class _Snapshots(_FakeGitHubService):
    async def push_directory_to_repo(self, owner, repo_name, directory_path, **kwargs):
        self.tree = {}
        for root, _dirs, names in os.walk(directory_path):
            for path in (os.path.join(root, name) for name in names):
                with open(path, "rb") as fh:
                    self.tree[os.path.relpath(path, directory_path).replace(os.sep, "/")] = (
                        fh.read(), bool(os.stat(path).st_mode & 0o100))
        return await super().push_directory_to_repo(owner, repo_name, directory_path, **kwargs)


@pytest.fixture
def run_id(tmp_path, monkeypatch):
    asyncio.run(_clear_registry())
    monkeypatch.setattr(get_settings(), "llm_run_workspace_root", str(tmp_path))
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _Orchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    asyncio.run(_collect_frames(runner))
    yield runner.run_id
    asyncio.run(_clear_registry())


def _push(monkeypatch, run_id):
    fake = _Snapshots()
    _install(monkeypatch, fake)
    return _post({"run_id": run_id, "projectExport": _project_export(), "deploy_config": {"repo_name": "shop"}},
                 headers={"X-GitHub-Session": "sess"}), fake


def _entry(run_id):
    return asyncio.run(current_runtime().registry.get(run_id))


def test_the_download_pushes_what_the_workspace_would(run_id, monkeypatch, tmp_path):
    # The two pushes can fall in different seconds, which the model's ``addedAt`` times show.
    monkeypatch.setattr(model_attribution, "datetime", SimpleNamespace(now=lambda _zone: datetime(2026, 12, 25)))
    entry = _entry(run_id)
    kept = tmp_path / "kept"
    shutil.copytree(entry.temp_dir, kept)
    runner_module._remove_run_workspace(entry.temp_dir)

    response, from_download = _push(monkeypatch, run_id)
    assert response.status_code == 200, response.text
    assert not os.path.exists(entry.temp_dir)

    os.remove(os.path.join(run_download_dir(entry.temp_dir), GITHUB_SOURCE_FILENAME))
    shutil.copytree(kept, entry.temp_dir)
    response, from_workspace = _push(monkeypatch, run_id)
    assert response.status_code == 200, response.text

    assert from_download.tree == from_workspace.tree
    assert {"BESSER_GENERATION.md", "vendor/dist/lib.js", "app/main.py"} <= set(from_download.tree)
    assert from_download.push["commit_message"] == from_workspace.push["commit_message"]


def test_the_next_edit_knows_the_pushed_commit(run_id, monkeypatch, tmp_path):
    entry = _entry(run_id)
    runner_module._remove_run_workspace(entry.temp_dir)
    assert _push(monkeypatch, run_id)[0].status_code == 200

    seed = tmp_path / "seed"
    seed.mkdir()
    _seed_workspace_from_archive(modify_base(entry)[1], str(seed), entry.packaged)
    sha, files = run_seed(str(seed), "test-owner", "shop")
    assert sha == "d" * 40
    assert "app/main.py" in files
    assert json.loads((seed / GITHUB_SOURCE_FILENAME).read_text())["repo"] == "shop"


def test_a_download_that_is_no_zip_has_expired_with_its_workspace(monkeypatch):
    asyncio.run(_clear_registry())
    shutil.rmtree(_seed_run("c" * 32))
    response, _ = _push(monkeypatch, "c" * 32)
    assert (response.status_code, response.json()["detail"]) == (404, "run_expired")
