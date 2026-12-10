"""S33: the plan fields a caller hands the run, checked narrow-only.

``target_generator_override`` and ``primary_kind_override`` let a caller (the
editor's approved preview, the modeling agent) settle what core would otherwise
re-derive with the ``routing`` and ``routing_target`` calls (F5). They can only
pick among what core would accept, never mark anything verified, and a value
core does not know is ignored with a warning the user sees, instead of a 422
that loses the whole run.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.utilities.web_modeling_editor.backend.services.spec_driven import (
    runner as runner_module,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    SmartGenerationRunner,
)
from tests.spec_driven_agent.test_llm_routing import _model
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven.test_modify_seed import (
    _FakeClient,
    _StubOrchestrator,
    _build_request,
    _collect_frames,
    _parse,
)

_WEB = {"target_kind": "web_app", "target_description": "web app", "has_user_interface": True,
        "unsupported_stack": "", "generator": "generate_fastapi_backend"}


class _ScriptedClient:
    """A provider that answers ``choose_generator`` and logs every request it gets."""

    model = "mock-model"
    _client = object()
    planning_model = None

    def __init__(self):
        self.usage = UsageTracker("mock-model")
        self.requests = []

    def chat(self, system, messages, tools, force_tool=None, model_override=None):
        self.requests.append({"system": system, "force_tool": force_tool})
        self.usage.api_calls += 1
        return {"content": [{"type": "tool_use", "input": dict(_WEB)}]}


def _routing_calls(output_dir) -> list[str]:
    """The ``llm_call`` purposes the run log recorded for Phase 1."""
    path = output_dir / ".besser_trace.jsonl"
    if not path.exists():
        return []
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    purposes = [event["payload"]["purpose"] for event in events if event.get("event") == "llm_call"]
    return [purpose for purpose in purposes if purpose in ("routing", "routing_target")]


def _phase1(tmp_path, request):
    """Phase 1 generator selection as the runner sets it up from the request."""
    client = _ScriptedClient()
    orch = LLMOrchestrator(
        llm_client=client, domain_model=_model(), output_dir=str(tmp_path),
        target_generator=request.target_generator_override,
        target_generator_bound=request.target_generator_override is not None,
    )
    generator = orch._select_generator(request.instructions)
    return generator, orch, client


def test_a_valid_web_app_override_makes_no_routing_call(tmp_path):
    request = _build_request(target_generator_override="generate_web_app")
    generator, orch, client = _phase1(tmp_path, request)
    assert generator == "generate_web_app"
    assert orch.target is not None and orch.target.is_web_app
    assert client.requests == []
    assert _routing_calls(tmp_path) == []
    assert request.ignored_overrides == []


def test_without_an_override_the_same_log_records_the_routing_call(tmp_path):
    """The log above is not empty by construction: no override, one ``routing`` call."""
    generator, _, client = _phase1(tmp_path, _build_request())
    assert generator == "generate_fastapi_backend"
    assert len(client.requests) == 1 and client.requests[0]["force_tool"] == "choose_generator"
    assert _routing_calls(tmp_path) == ["routing"]


def test_an_unknown_generator_is_ignored_with_a_warning_and_core_routes(tmp_path):
    request = _build_request(target_generator_override="generate_made_up")
    assert request.target_generator_override is None
    assert len(request.ignored_overrides) == 1
    note = request.ignored_overrides[0]
    assert "target_generator_override" in note and "generate_made_up" in note and "ignored" in note
    generator, _, _ = _phase1(tmp_path, request)
    assert generator == "generate_fastapi_backend"
    assert _routing_calls(tmp_path) == ["routing"]


@pytest.mark.parametrize("value", ["deployment", 7, ["class"]])
def test_an_unknown_primary_kind_is_ignored_with_a_warning(value):
    request = _build_request(primary_kind_override=value)
    assert request.primary_kind_override is None
    assert len(request.ignored_overrides) == 1
    assert "primary_kind_override" in request.ignored_overrides[0]


def test_a_non_string_generator_is_ignored_with_a_warning():
    request = _build_request(target_generator_override=42)
    assert request.target_generator_override is None
    assert "target_generator_override" in request.ignored_overrides[0]


def test_blank_values_are_unset_and_note_nothing():
    request = _build_request(target_generator_override="  ", primary_kind_override="")
    assert request.target_generator_override is None and request.primary_kind_override is None
    assert request.ignored_overrides == []


def test_valid_values_are_kept_and_note_nothing():
    request = _build_request(target_generator_override=" generate_fastapi_backend ", primary_kind_override="class")
    assert request.target_generator_override == "generate_fastapi_backend"
    assert request.primary_kind_override == "class"
    assert request.ignored_overrides == []


def _cleanup():
    async def _c():
        import shutil
        async with current_runtime().registry._lock:
            for entry in list(current_runtime().registry._entries.values()):
                shutil.rmtree(entry.temp_dir, ignore_errors=True)
            current_runtime().registry._entries.clear()
    asyncio.run(_c())


def _run_events(monkeypatch, request):
    seen = {}

    class Capture(_StubOrchestrator):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            seen.update(kwargs)

    monkeypatch.setattr(runner_module, "LLMOrchestrator", Capture)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
    try:
        frames = asyncio.run(_collect_frames(SmartGenerationRunner(request, runtime=current_runtime())))
        return [_parse(frame) for frame in frames], seen
    finally:
        _cleanup()


def test_the_run_shows_an_ignored_override_as_a_warning_and_still_finishes(monkeypatch):
    request = _build_request(target_generator_override="generate_made_up", primary_kind_override="deployment")
    events, seen = _run_events(monkeypatch, request)
    warnings = [event["message"] for event in events
                if event["event"] == "error" and event["code"] == "INCOMPLETE"]
    assert any("generate_made_up" in message for message in warnings)
    assert any("primary_kind_override" in message for message in warnings)
    assert seen["target_generator"] is None and seen["target_generator_bound"] is False
    assert seen["primary_kind"] == "class"
    done = next(event for event in events if event["event"] == "done")
    assert done["incomplete"] is False, "an ignored plan field is not a defect of the result"
    # The run record keeps a fixed sentence for each, not the quoted value.
    recorded = done["recipe"]["run"]["warnings"]
    assert any("generator the request named" in sentence for sentence in recorded)
    assert any("primary model the request named" in sentence for sentence in recorded)
    assert not any("generate_made_up" in sentence or "deployment" in sentence for sentence in recorded)


def test_a_primary_kind_with_no_model_in_the_project_is_reported(monkeypatch):
    """Ignoring it was only logged; the user now sees that the run picked the primary itself."""
    events, seen = _run_events(monkeypatch, _build_request(primary_kind_override="agent"))
    warnings = [event["message"] for event in events
                if event["event"] == "error" and event["code"] == "INCOMPLETE"]
    assert any("primary_kind_override" in message and "agent" in message for message in warnings)
    assert seen["primary_kind"] == "class"


def test_a_kept_primary_kind_raises_no_warning(monkeypatch):
    events, seen = _run_events(monkeypatch, _build_request(primary_kind_override="class"))
    assert not any(event["event"] == "error" and "override" in event.get("message", "") for event in events)
    assert seen["primary_kind"] == "class"
