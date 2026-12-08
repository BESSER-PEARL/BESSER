"""The user's installed Claude Code CLI as a run's engine: offered and accepted only where enabled.

``provider: "claude-code"`` needs no key: the server runs its own ``claude`` executable.
On a hosted server that would put every caller's run on the operator's own CLI account,
so the request model refuses it unless the config's ``local_engine.available`` is true
(``BESSER_ENABLE_CLAUDE_CODE_PROVIDER=1`` + ``BESSER_LLM_PROVIDER=claude-code`` + the CLI
found), on both ``/generate`` and ``/resume``.
"""

from __future__ import annotations

import asyncio
import stat
import sys

import httpx
import pytest
from httpx._transports.asgi import ASGITransport
from pydantic import ValidationError

from besser.spec_driven_agent.providers.cli_client import ClaudeCodeCLIProvider
from besser.spec_driven_agent.providers.llm_client import create_llm_client
from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.models.spec_driven import SmartGenerateRequest
from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module
from tests.utilities.web_modeling_editor.backend.spec_driven.test_runner import _FakeClient, _FakeOrchestrator
from tests.utilities.web_modeling_editor.backend.spec_driven.test_spec_driven_router import (
    _build_project_body,
    _post_sse,
)

BASE_URL = "http://testserver"
GATE_VARIABLES = ("BESSER_ENABLE_CLAUDE_CODE_PROVIDER", "BESSER_LLM_PROVIDER", "BESSER_LLM_CLI_PATH",
                  "BESSER_LLM_MODEL")


@pytest.fixture
def fake_cli(tmp_path):
    path = tmp_path / "claude"
    path.write_text(f"#!{sys.executable}\nraise SystemExit(0)\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


@pytest.fixture
def gate_off(monkeypatch):
    for name in GATE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def gate_on(gate_off, fake_cli):
    gate_off.setenv("BESSER_ENABLE_CLAUDE_CODE_PROVIDER", "1")
    gate_off.setenv("BESSER_LLM_PROVIDER", "claude-code")
    gate_off.setenv("BESSER_LLM_CLI_PATH", fake_cli)
    return gate_off


def _body(**overrides) -> dict:
    body = _build_project_body(provider="claude-code", llm_model=None)
    body.pop("api_key")
    body.update(overrides)
    return body


def _config() -> dict:
    async def _go() -> httpx.Response:
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url=BASE_URL) as ac:
            return await ac.get("/besser_api/spec-driven/config")

    response = asyncio.run(_go())
    assert response.status_code == 200
    return response.json()


def _post(path: str, body: dict) -> httpx.Response:
    async def _go() -> httpx.Response:
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url=BASE_URL) as ac:
            return await ac.post(path, json=body)

    return asyncio.run(_go())


# ======================================================================
# GET /spec-driven/config
# ======================================================================

def test_the_config_offers_no_local_engine_by_default(gate_off):
    assert _config()["local_engine"] == {"available": False, "provider": None, "label": None}


def test_the_config_offers_the_local_engine_when_enabled(gate_on):
    assert _config()["local_engine"] == {
        "available": True, "provider": "claude-code", "label": "Claude Code (your installed CLI)"}
    # Not one of the key dialog's providers: it takes no key.
    assert "claude-code" not in _config()["supported_providers"]


def test_the_gate_alone_does_not_offer_it(gate_on):
    gate_on.delenv("BESSER_LLM_PROVIDER")
    assert _config()["local_engine"]["available"] is False


# ======================================================================
# Run start
# ======================================================================

def test_a_keyless_claude_code_request_is_accepted_where_offered(gate_on):
    request = SmartGenerateRequest(**_body(api_key="sk-stray"))
    assert request.provider == "claude-code"
    assert request.resolved_api_key() == ""  # a stray key is dropped, never forwarded


@pytest.mark.parametrize("variable, value", [
    ("BESSER_ENABLE_CLAUDE_CODE_PROVIDER", ""),
    ("BESSER_LLM_PROVIDER", ""),
    ("BESSER_LLM_CLI_PATH", "/nonexistent/claude"),
])
def test_a_claude_code_request_is_refused_where_not_offered(gate_on, variable, value):
    gate_on.setenv(variable, value)
    with pytest.raises(ValidationError, match="not available on this server"):
        SmartGenerateRequest(**_body())


@pytest.mark.parametrize("path", ["/besser_api/spec-driven/generate",
                                  "/besser_api/spec-driven/resume/" + "a" * 32])
def test_generate_and_resume_refuse_it_on_a_hosted_server(gate_off, path):
    response = _post(path, _body())
    assert response.status_code == 422
    assert "not available on this server" in response.text


def test_a_run_starts_on_the_installed_cli_where_offered(gate_on, monkeypatch):
    built = []

    def _factory(**kwargs):
        built.append(create_llm_client(**kwargs))  # the real factory and its gate
        return _FakeClient()

    monkeypatch.setattr(runner_module, "LLMOrchestrator", _FakeOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", _factory)
    status, events = asyncio.run(_post_sse(_body()))

    assert status == 200
    assert events[0]["event"] == "start"
    assert (events[0]["provider"], events[0]["llmModel"]) == ("claude-code", "claude-code")
    assert events[-1]["event"] == "done"
    assert len(built) == 1 and isinstance(built[0], ClaudeCodeCLIProvider)
