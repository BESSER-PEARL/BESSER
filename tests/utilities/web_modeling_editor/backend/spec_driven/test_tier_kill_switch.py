"""The per-tier kill switch (``BESSER_LLM_TIER_SWITCH_FILE``).

An operator turns the keyless tiers (``free``, ``sponsored``) or the shell off
by writing their names into a flag file, with no redeploy and no restart. The
file is read at every run start and resume, so removing it turns the tiers
back on just as fast. A file the server cannot read or parse switches every
tier off: the switch exists to stop abuse, so it fails closed.
"""

from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest
from httpx._transports.asgi import ASGITransport

from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runtime import (
    SWITCHABLE_TIERS,
    switched_off_tiers,
    tier_switch_path,
)
from besser.utilities.web_modeling_editor.backend.settings import BackendSettings, get_settings
from tests.utilities.web_modeling_editor.backend.spec_driven.test_runner import _FakeClient, _FakeOrchestrator
from tests.utilities.web_modeling_editor.backend.spec_driven.test_spec_driven_router import (
    _build_project_body,
    _parse_sse_stream,
)

BASE_URL = "http://testserver"
_RESUME_RUN_ID = "0123456789abcdef0123456789abcdef"


class _RecordingOrchestrator(_FakeOrchestrator):
    """The fake orchestrator, keeping the keyword arguments the runner built it with."""

    built: list[dict] = []

    def __init__(self, **kwargs):
        type(self).built.append(kwargs)
        super().__init__(**kwargs)


@pytest.fixture
def switch_file(tmp_path, monkeypatch):
    path = tmp_path / "tiers_off"
    monkeypatch.setattr(get_settings(), "llm_tier_switch_file", str(path))
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _RecordingOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **kw: _FakeClient())
    _RecordingOrchestrator.built = []
    return path


def _free_body() -> dict:
    body = _build_project_body(provider="free", llm_model=None)
    body.pop("api_key")
    return body


def _free_slots(runtime) -> int:
    taken = 0
    while runtime.slots.try_acquire():
        taken += 1
    for _ in range(taken):
        runtime.slots.release()
    return taken


async def _post(path: str, body: dict) -> tuple[httpx.Response, bytes]:
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as ac:
        async with ac.stream("POST", path, json=body) as response:
            raw = b""
            async for chunk in response.aiter_bytes():
                raw += chunk
    return response, raw


def _run(runtime, path: str, body: dict) -> tuple[httpx.Response, bytes]:
    async def scenario():
        result = await _post(path, body)
        # A started run goes on detached from the client; let it finish.
        for _ in range(200):
            if all(task.done() for task in runtime.durable_runs._tasks.values()):
                break
            await asyncio.sleep(0.05)
        return result

    return asyncio.run(scenario())


# ----------------------------------------------------------------------
# Keyless tiers: refused with a typed 503 before a slot is taken
# ----------------------------------------------------------------------


def test_a_switched_off_free_tier_answers_503_and_comes_back_without_a_restart(switch_file, spec_driven_runtime):
    runtime = spec_driven_runtime
    slots_before = _free_slots(runtime)
    switch_file.write_text("free\n", encoding="utf-8")

    response, raw = _run(runtime, "/besser_api/spec-driven/generate", _free_body())

    assert response.status_code == 503
    assert json.loads(raw)["detail"] == {"code": "tier_disabled", "tier": "free"}
    assert int(response.headers["Retry-After"]) > 0
    assert _free_slots(runtime) == slots_before
    assert runtime.active_runs._events == {}
    assert _RecordingOrchestrator.built == []

    switch_file.unlink()
    response, raw = _run(runtime, "/besser_api/spec-driven/generate", _free_body())

    assert response.status_code == 200
    assert b"event: start" in raw or b'"start"' in raw
    assert len(_RecordingOrchestrator.built) == 1
    assert _free_slots(runtime) == slots_before


def test_a_resume_on_a_switched_off_tier_answers_503_before_the_run_id_is_held(switch_file, spec_driven_runtime):
    switch_file.write_text("sponsored free", encoding="utf-8")

    response, raw = _run(spec_driven_runtime, f"/besser_api/spec-driven/resume/{_RESUME_RUN_ID}", _free_body())

    assert response.status_code == 503
    assert json.loads(raw)["detail"] == {"code": "tier_disabled", "tier": "free"}
    assert "Retry-After" in response.headers
    assert spec_driven_runtime.active_runs._events == {}


def test_a_keyed_provider_still_runs_while_the_keyless_tiers_are_off(switch_file, spec_driven_runtime):
    switch_file.write_text("free,sponsored", encoding="utf-8")

    response, _ = _run(spec_driven_runtime, "/besser_api/spec-driven/generate", _build_project_body())

    assert response.status_code == 200
    assert len(_RecordingOrchestrator.built) == 1


# ----------------------------------------------------------------------
# Shell: not a client-chosen tier, so new runs start with it off
# ----------------------------------------------------------------------


def test_shell_in_the_file_starts_the_next_run_with_shell_tools_off(switch_file, spec_driven_runtime, monkeypatch,
                                                                    caplog):
    monkeypatch.setattr(get_settings(), "llm_enable_shell_tools", True)
    switch_file.write_text("shell\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        response, raw = _run(spec_driven_runtime, "/besser_api/spec-driven/generate", _build_project_body())

    assert response.status_code == 200
    assert _RecordingOrchestrator.built[-1]["allow_shell_tools"] is False
    assert any("shell" in r.getMessage().lower() and r.levelno == logging.WARNING for r in caplog.records)
    done = [event for event in _parse_sse_stream(raw) if event.get("event") == "done"]
    assert done and runner_module.SHELL_SWITCHED_OFF_WARNING in done[-1]["recipe"]["run"]["warnings"]

    switch_file.unlink()
    response, _ = _run(spec_driven_runtime, "/besser_api/spec-driven/generate", _build_project_body())

    assert response.status_code == 200
    assert _RecordingOrchestrator.built[-1]["allow_shell_tools"] is True


def test_the_switch_never_turns_shell_on(switch_file, spec_driven_runtime):
    """It only ever disables: with the deploy flag off, no file content enables the shell."""
    switch_file.write_text("", encoding="utf-8")

    _run(spec_driven_runtime, "/besser_api/spec-driven/generate", _build_project_body())

    assert get_settings().llm_enable_shell_tools is False
    assert _RecordingOrchestrator.built[-1]["allow_shell_tools"] is False


# ----------------------------------------------------------------------
# Fail closed
# ----------------------------------------------------------------------


def test_a_malformed_file_switches_every_tier_off(switch_file, spec_driven_runtime, monkeypatch, caplog):
    monkeypatch.setattr(get_settings(), "llm_enable_shell_tools", True)
    switch_file.write_text("free\nsecret-token-that-must-not-be-logged\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        assert switched_off_tiers(get_settings()) == SWITCHABLE_TIERS == frozenset({"free", "sponsored", "shell"})
        response, _ = _run(spec_driven_runtime, "/besser_api/spec-driven/generate", _free_body())
        assert response.status_code == 503
        response, _ = _run(spec_driven_runtime, "/besser_api/spec-driven/generate", _build_project_body())

    assert response.status_code == 200
    assert _RecordingOrchestrator.built[-1]["allow_shell_tools"] is False
    assert any(r.levelno == logging.ERROR for r in caplog.records)
    assert "secret-token-that-must-not-be-logged" not in caplog.text


def test_an_unreadable_file_switches_every_tier_off(tmp_path, caplog):
    unreadable = tmp_path / "a_directory"
    unreadable.mkdir()
    settings = BackendSettings().model_copy(update={"llm_tier_switch_file": str(unreadable)})

    with caplog.at_level(logging.ERROR):
        assert switched_off_tiers(settings) == SWITCHABLE_TIERS
    assert any(r.levelno == logging.ERROR for r in caplog.records)


def test_no_file_means_every_tier_is_on(tmp_path):
    settings = BackendSettings().model_copy(update={"llm_tier_switch_file": str(tmp_path / "absent")})

    assert switched_off_tiers(settings) == frozenset()


def test_the_default_file_sits_next_to_the_run_store(tmp_path):
    settings = BackendSettings().model_copy(update={
        "llm_tier_switch_file": None, "llm_run_store_path": str(tmp_path / "store" / "runs.sqlite3"),
    })

    assert tier_switch_path(settings) == str(tmp_path / "store" / "besser_tiers_off")
