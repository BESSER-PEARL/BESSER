"""A modify run whose model sync changed the model offers that model to the editor (#845).

The done event says a model is available and what it adds; ``GET
/spec-driven/download/{run_id}/model`` returns the export the GitHub push writes,
from any process that serves the run, for as long as the download.
"""
import asyncio
import json
import os
import time

import httpx
from httpx._transports.asgi import ASGITransport

from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    SmartGenerationRunner,
    SmartRunEntry,
)
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven.test_runner import (
    _build_request,
    _collect_frames,
    _FakeClient,
    _MultiFileOrchestrator,
    _parse_frame,
)

BASE_URL = "http://testserver"


def _synced_export() -> dict:
    export = _build_request().project.model_dump(mode="json")
    export["diagrams"]["ClassDiagram"][0]["title"] = "Synced"
    return export


class _SyncingOrchestrator(_MultiFileOrchestrator):
    """A modify run whose model sync added a class and an attribute."""

    def run(self, instructions: str) -> str:
        out = super().run(instructions)
        self._updated_project_export = _synced_export()
        recipe_path = os.path.join(out, ".besser_recipe.json")
        with open(recipe_path, encoding="utf-8") as fh:
            recipe = json.load(fh)
        recipe["model_sync"] = {"status": "synced", "added_classes": ["Payment"],
                                "added_attributes": ["Order.total"]}
        with open(recipe_path, "w", encoding="utf-8") as fh:
            json.dump(recipe, fh)
        return out


class _PlainOrchestrator(_MultiFileOrchestrator):
    _updated_project_export = None


def _run(monkeypatch, orchestrator) -> tuple[str, dict]:
    monkeypatch.setattr(runner_module, "LLMOrchestrator", orchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    events = [_parse_frame(frame) for frame in asyncio.run(_collect_frames(runner))]
    return runner.run_id, next(e for e in events if e["event"] == "done")


def _get(path: str) -> httpx.Response:
    async def go():
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url=BASE_URL) as ac:
            return await ac.get(path)

    return asyncio.run(go())


def _forget_in_memory(run_id: str) -> None:
    """What a process that did not run ``run_id`` holds: nothing in memory, the run's dirs on disk."""
    current_runtime().registry._entries.pop(run_id)


def _cleanup(run_id: str) -> None:
    entry = asyncio.run(current_runtime().registry.get(run_id))
    if entry is not None:
        runner_module._remove_run_dir(entry.temp_dir)
    current_runtime().registry._entries.pop(run_id, None)


def test_done_offers_the_synced_model_and_its_additions(monkeypatch):
    run_id, done = _run(monkeypatch, _SyncingOrchestrator)
    try:
        assert done["updatedModel"] == {
            "url": f"/besser_api/spec-driven/download/{run_id}/model",
            "changes": ["class Payment added from the request", "Order.total added from the request"],
        }
        response = _get(done["updatedModel"]["url"])
        assert response.status_code == 200
        assert response.json() == {"run_id": run_id, "project_export": _synced_export()}
    finally:
        _cleanup(run_id)


def test_a_process_that_did_not_run_it_serves_the_same_model(monkeypatch):
    """The worker runs the edit; the backend serves the push and may serve this endpoint."""
    run_id, done = _run(monkeypatch, _SyncingOrchestrator)
    try:
        _forget_in_memory(run_id)
        response = _get(done["updatedModel"]["url"])
        assert response.status_code == 200
        assert response.json()["project_export"] == _synced_export()
    finally:
        _cleanup(run_id)


def test_a_run_that_changed_no_model_offers_none(monkeypatch):
    run_id, done = _run(monkeypatch, _PlainOrchestrator)
    try:
        assert done["updatedModel"] is None
        assert _get(f"/besser_api/spec-driven/download/{run_id}/model").status_code == 404
    finally:
        _cleanup(run_id)


def test_the_model_expires_with_the_download(monkeypatch, tmp_path):
    run_id = "e" * 32
    workspace = tmp_path / f"{runner_module.LLM_TEMP_DIR_PREFIX}{run_id}_abcd1234"
    workspace.mkdir()
    (workspace / "main.py").write_text("print('hi')\n")
    monkeypatch.setattr(runner_module, "_run_workspace_root", lambda: str(tmp_path))
    entry = SmartRunEntry(file_path=str(workspace / "main.py"), file_name="main.py", is_zip=False,
                          temp_dir=str(workspace), created_at=time.time() - 10 * 365 * 24 * 3600,
                          updated_project_export=_synced_export())
    asyncio.run(current_runtime().registry.put(run_id, entry))
    _forget_in_memory(run_id)

    assert _get(f"/besser_api/spec-driven/download/{run_id}/model").status_code == 404


def test_an_unknown_run_has_no_model():
    assert _get("/besser_api/spec-driven/download/" + "0" * 32 + "/model").status_code == 404


def test_the_kept_and_served_model_carries_no_agent_credentials(monkeypatch, tmp_path):
    """The run's model is the request's project, agent config included: keep and serve it redacted,
    as the zip's model files and the GitHub push do."""
    key = "sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcd"
    export = _synced_export()
    export["diagrams"]["AgentDiagram"] = [{
        "id": "agent-1", "title": "Agent", "model": {"elements": {}},
        "config": {"llm": {"provider": "openai", "api_key": key}},
        "configYaml": f"llm:\n  api_key: {key}\n",
    }]
    run_id = "f" * 32
    workspace = tmp_path / f"{runner_module.LLM_TEMP_DIR_PREFIX}{run_id}_abcd1234"
    workspace.mkdir()
    (workspace / "main.py").write_text("print('hi')\n")
    monkeypatch.setattr(runner_module, "_run_workspace_root", lambda: str(tmp_path))
    entry = SmartRunEntry(file_path=str(workspace / "main.py"), file_name="main.py", is_zip=False,
                          temp_dir=str(workspace), created_at=time.time(), updated_project_export=export)
    asyncio.run(current_runtime().registry.put(run_id, entry))
    try:
        kept = (tmp_path / f"{workspace.name}.download" / "updated_project.json").read_text()
        assert key not in kept
        served = _get(f"/besser_api/spec-driven/download/{run_id}/model")
        assert served.status_code == 200
        assert key not in served.text
        # The class diagram the editor takes is unchanged.
        assert served.json()["project_export"]["diagrams"]["ClassDiagram"] == export["diagrams"]["ClassDiagram"]
        _forget_in_memory(run_id)
        assert key not in _get(f"/besser_api/spec-driven/download/{run_id}/model").text
    finally:
        current_runtime().registry._entries.pop(run_id, None)
