"""What a run publishes names it by its public id, never by its run id (S10).

The run id is the bearer of every run-scoped route (download, events, cancel,
push). It was written into the delivered tree: the commit trailers, the
``.agent-trace/<run id>.json`` record, the attribution state's contributor and
anchor, the recipe and ``.besser_trace_model.json``. A download handed on, or a
public repository a run was pushed to, gave anyone the run. They now carry
``public_run_id(run_id)``, a keyed hash that cannot be turned back into the id.
"""

from __future__ import annotations

import asyncio
import json
import zipfile
from pathlib import Path

import pytest

from besser.spec_driven_agent.state import agent_trace
from besser.spec_driven_agent.state.trace_model import TRACE_MODEL_FILENAME
from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_record
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import COMMIT_MESSAGE_FILE
from besser.utilities.web_modeling_editor.backend.settings import get_settings
from besser.utilities.web_modeling_editor.backend.services.deployment import repo_model
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven.test_done_verdict import _cleanup
from tests.utilities.web_modeling_editor.backend.spec_driven.test_run_trace import _run
from tests.utilities.web_modeling_editor.backend.test_github_round_trip import (  # noqa: F401  (fixture)
    _import,
    _push,
    github,
)


def test_the_public_id_is_a_keyed_hash_of_the_run_id(monkeypatch):
    run_id = "0123456789abcdef0123456789abcdef"
    public = run_record.public_run_id(run_id)

    assert len(public) == 32 and int(public, 16) >= 0 and public != run_id
    assert run_record.public_run_id(run_id) == public                 # stable: a resume and a push agree
    assert run_record.public_run_id("f" * 32) != public
    assert run_record.public_run_id(None) is None and run_record.public_run_id("") is None
    monkeypatch.setattr(get_settings(), "public_run_id_secret", type(get_settings().public_run_id_secret)("other"))
    assert run_record.public_run_id(run_id) != public                 # the server's secret keys it


def test_the_worker_gets_the_secret_the_backend_reads():
    """The worker computes almost every public id (recipe, trace record, trailers in the ZIP) and has no
    ``env_file``: a secret set only in ``./.env`` reached the backend alone, so the two keyed differently."""
    yaml = pytest.importorskip("yaml")
    compose = yaml.safe_load((Path(__file__).resolve().parents[5] / "docker-compose.prod.yml").read_text())
    backend, worker = compose["services"]["besser-wme-backend"], compose["services"]["besser-wme-smartgen"]

    assert backend.get("env_file") and not worker.get("env_file")
    assert ("BESSER_PUBLIC_RUN_ID_SECRET=${BESSER_PUBLIC_RUN_ID_SECRET:-}" in worker["environment"])


def test_a_scripted_runs_zip_and_trace_model_hold_no_run_id(monkeypatch):
    try:
        runner, done = _run(monkeypatch, traceabilityEnabled=True)
        public = run_record.public_run_id(runner.run_id)

        assert runner.run_id not in json.dumps(done["trace"])
        entry = asyncio.run(current_runtime().registry.get(runner.run_id))
        assert entry.is_zip and runner.run_id not in entry.file_name
        with zipfile.ZipFile(entry.file_path) as archive:
            names = archive.namelist()
            leaks = [name for name in names
                     if runner.run_id in name or runner.run_id.encode() in archive.read(name)]
            assert leaks == []
            assert f"{agent_trace.TRACE_DIRNAME}/{public}.json" in names
            assert TRACE_MODEL_FILENAME in names
            assert f"BESSER-Run: {public}" in archive.read(COMMIT_MESSAGE_FILE).decode("utf-8")
            state = json.loads(archive.read(agent_trace.ATTRIBUTION_FILENAME))
            assert state["run_id"] == public
            assert {c.get("run_id") for c in state["contributors"] if c["kind"] == agent_trace.KIND_AI} == {public}
    finally:
        _cleanup()


def test_a_pushed_tree_holds_no_run_id_and_its_anchor_comes_back_through_import(monkeypatch, github):  # noqa: F811
    try:
        runner, _ = _run(monkeypatch, traceabilityEnabled=True)
        public = run_record.public_run_id(runner.run_id)
        repo = github.create_repo("library", files={"README.md": "# Library\n"})

        r = _push(runner.run_id, "library", base_commit_sha=github.ref(repo, "main"))

        assert r.status_code == 200, r.text
        files = github.files(repo)
        assert [path for path, (_, content) in files.items()
                if runner.run_id in path or runner.run_id.encode() in content] == []
        message = github.commit_json(repo, github.ref(repo, "main"))["commit"]["message"]
        assert runner.run_id not in message and f"BESSER-Run: {public}" in message
        assert repo_model.commit_origin(message) == repo_model.ORIGIN_AGENT

        imported = _import(github.login, "library")
        workdir = asyncio.run(current_runtime().registry.get(imported["run_id"])).temp_dir
        status = agent_trace.seed_attribution_status(workdir)
        assert status["status"] == "ok" and status["previous_state_run_id"] == public
    finally:
        _cleanup()
