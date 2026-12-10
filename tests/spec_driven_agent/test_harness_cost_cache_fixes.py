"""Regression tests for cost, prompt-cache, S22b _retired, and chat_stream fixes."""
from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import anthropic.types as at
import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, PrimitiveDataType, Property
from besser.spec_driven_agent.agent.history_eviction import REJECTED_DRAFT_PLACEHOLDER
from besser.spec_driven_agent.agent.prompt_builder import build_system_prompt
from besser.spec_driven_agent.errors import RequestRejectedError
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning import requirements_ledger
from besser.spec_driven_agent.providers import llm_client
from besser.spec_driven_agent.providers.llm_client import (
    SYSTEM_CACHE_SPLIT,
    ClaudeLLMClient,
    OpenAIProvider,
    UsageTracker,
)
from besser.spec_driven_agent.validation.issues import ValidationIssue, runtime_check_unverified
from tests.spec_driven_agent.message_validity import ANTHROPIC_MAX_CACHE_BREAKPOINTS, count_cache_breakpoints


def _domain_model() -> DomainModel:
    book = Class(name="Book")
    book.attributes = {Property(name="title", type=PrimitiveDataType("str"), is_id=True)}
    return DomainModel(name="Library", types={book})


def _claude(model: str, *responses) -> ClaudeLLMClient:
    client = ClaudeLLMClient(api_key="sk-ant-test", model=model, max_retries=0)
    client._client = MagicMock()
    client._client.messages.create.side_effect = list(responses)
    return client


def _tool_reply(name: str = "submit", payload: dict | None = None):
    return SimpleNamespace(
        stop_reason="tool_use",
        content=[at.ToolUseBlock(type="tool_use", id="toolu_1", name=name, input=payload or {})],
        usage=at.Usage(input_tokens=10, output_tokens=5),
    )


def _cache_markers(request: dict) -> dict[str, bool]:
    system = request["system"]
    return {
        "tools": any("cache_control" in tool for tool in request.get("tools", [])),
        "system": isinstance(system, list) and any("cache_control" in block for block in system),
        "messages": any(
            "cache_control" in block
            for msg in request["messages"]
            if isinstance(msg.get("content"), list)
            for block in msg["content"]
            if isinstance(block, dict)
        ),
    }


# ----------------------------------------------------------------------
# 1. Judge & re-judge prompt caching + unknown verdict field logging
# ----------------------------------------------------------------------


@pytest.mark.parametrize("model", ["claude-sonnet-5", "claude-sonnet-5-5"])
def test_claude_chat_caches_messages_on_forced_call_when_opted_in(model):
    tool = {"name": "submit", "description": "Submit.", "input_schema": {"type": "object", "properties": {}}}
    client = _claude(model, _tool_reply("submit"))
    client.chat(
        system="Judge system.",
        messages=[{"role": "user", "content": "Huge code digest"}],
        tools=[tool],
        force_tool="submit",
        cache_messages=True,
    )
    (request,) = [call.kwargs for call in client._client.messages.create.call_args_list]
    assert _cache_markers(request) == {"tools": True, "system": True, "messages": True}
    assert count_cache_breakpoints(request) <= ANTHROPIC_MAX_CACHE_BREAKPOINTS


def test_judge_coverage_caches_only_the_shared_prefix_and_logs_unknown_keys(caplog):
    seen_kwargs = []

    class _CachingClient:
        model = "claude-sonnet-5-5"
        planning_model = None
        _client = object()

        def chat(self, system, messages, tools, *, force_tool=None, model_override=None, cache_messages=False,
                 cache_system=False):
            seen_kwargs.append({"force_tool": force_tool, "cache_messages": cache_messages,
                                "cache_system": cache_system})
            return {
                "stop_reason": "tool_use",
                "content": [
                    SimpleNamespace(
                        type="tool_use",
                        id="toolu_1",
                        name="submit_verdicts",
                        input={
                            "verdicts": [
                                {
                                    "id": 1,
                                    "status": "implemented",
                                    "evidence": [{"path": "app.py", "line": "x = 1"}],
                                    "note": "ok",
                                    "status_override": "implemented",
                                }
                            ]
                        },
                    )
                ],
            }

    reqs = [{"id": 1, "text": "Store books", "kind": "data"}]
    with caplog.at_level(logging.DEBUG, logger=requirements_ledger.logger.name):
        verdicts = requirements_ledger.judge_coverage(reqs, "### app.py\nx = 1\n", _CachingClient())

    assert verdicts and verdicts[0]["status"] == "implemented"
    # The prompt is unique to the call (test_judge_cache_and_carry.py): only tools and system are cached.
    assert seen_kwargs == [{"force_tool": "submit_verdicts", "cache_messages": False, "cache_system": True}]
    assert "status_override" in caplog.text


def test_openai_provider_accepts_cache_messages_kwarg(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    module = MagicMock()
    with patch.dict("sys.modules", {"openai": module}):
        provider = OpenAIProvider(api_key="sk-test", model="gpt-4o", max_retries=0)
    provider._client = MagicMock()
    provider._client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
    )
    out = provider.chat(
        system="sys",
        messages=[{"role": "user", "content": "hi"}],
        tools=[],
        cache_messages=True,
    )
    assert out["stop_reason"] == "end_turn"


# ----------------------------------------------------------------------
# 2. Generate -> modify shared cache prefix
# ----------------------------------------------------------------------


def test_generate_and_modify_prompts_share_stable_cache_prefix():
    model = _domain_model()
    common = dict(
        domain_model=model,
        gui_model=None,
        agent_model=None,
        inventory="Generated 5 files",
        instructions="Add search",
        max_turns=20,
    )
    gen_prompt = build_system_prompt(**common, modify_mode=False)
    mod_prompt = build_system_prompt(**common, modify_mode=True)

    gen_blocks = llm_client._with_cache_control(gen_prompt)
    mod_blocks = llm_client._with_cache_control(mod_prompt)

    assert len(gen_blocks) == 2 and len(mod_blocks) == 2
    assert gen_blocks[0] == mod_blocks[0]
    assert "You are MODIFYING an existing, working app." not in mod_blocks[0]["text"]
    assert "You are MODIFYING an existing, working app." in mod_blocks[1]["text"]


# ----------------------------------------------------------------------
# 3. Planning model used for modify-mode routing (with primary fallback)
# ----------------------------------------------------------------------


def test_modify_routing_falls_back_to_primary_when_planning_model_fails(tmp_path):
    (tmp_path / ".besser_recipe.json").write_text(
        json.dumps({"target": {"kind": "web_app", "description": "web app", "is_web_app": True}}),
        encoding="utf-8",
    )
    seen = []

    class _FallbackClient:
        model = "primary-model"
        planning_model = "cheap-planner"
        usage = UsageTracker("primary-model")
        _client = object()

        def chat(self, system, messages, tools, force_tool=None, model_override=None):
            seen.append(model_override)
            if model_override == "cheap-planner":
                raise RuntimeError("planner unavailable")
            return {
                "content": [
                    {
                        "type": "tool_use",
                        "input": {
                            "target_kind": "web_app",
                            "target_description": "web app",
                            "has_user_interface": True,
                            "changes_target": False,
                            "is_failure_report": False,
                            "reported_entity": "",
                            "unsupported_stack": "",
                            "generator": "NONE",
                        },
                    }
                ]
            }

    orch = LLMOrchestrator(
        llm_client=_FallbackClient(),
        domain_model=_domain_model(),
        output_dir=str(tmp_path),
        enable_tracing=False,
        enable_checkpointing=False,
    )
    orch._instructions = "add a search box"
    orch._modify_mode = True
    orch._seed_generator_files_from_recipe()
    orch._route_modify_request()

    assert seen == ["cheap-planner", None]


# ----------------------------------------------------------------------
# 4. Drop unused generate_* tools when Phase 1 picks NONE
# ----------------------------------------------------------------------


def test_phase1_none_drops_unused_generator_tools(tmp_path):
    class _NoneRouterClient:
        model = "mock-model"
        planning_model = None
        usage = UsageTracker("mock-model")
        _client = object()

        def chat(self, system, messages, tools, force_tool=None, model_override=None):
            return {
                "content": [
                    {
                        "type": "tool_use",
                        "input": {
                            "target_kind": "backend",
                            "target_description": "Go REST API",
                            "has_user_interface": False,
                            "unsupported_stack": "Go",
                            "generator": "NONE",
                        },
                    }
                ]
            }

    orch = LLMOrchestrator(
        llm_client=_NoneRouterClient(),
        domain_model=_domain_model(),
        output_dir=str(tmp_path),
        enable_tracing=False,
        enable_checkpointing=False,
    )
    assert any(t["name"].startswith("generate_") for t in orch.tools)

    orch._run_phase1("Build a Go REST API for books.")

    assert orch._generator_used is None
    tool_names = {t["name"] for t in orch.tools}
    assert not (tool_names & orch._GENERATOR_NAMES)
    assert {"read_model", "write_file", "modify_file", "read_file"} <= tool_names


# ----------------------------------------------------------------------
# 5. Phase 3 S22b _retired fix & SYSTEM_CACHE_SPLIT in repair prompt
# ----------------------------------------------------------------------


def _bare_orch(tmp_path, client=None) -> LLMOrchestrator:
    if client is None:
        client = SimpleNamespace(model="mock-model", usage=UsageTracker("mock-model"))
    return LLMOrchestrator(
        llm_client=client,
        domain_model=_domain_model(),
        output_dir=str(tmp_path),
        enable_tracing=False,
        enable_checkpointing=False,
    )


def test_s22b_aborted_api_scenario_is_never_counted_as_retired(tmp_path):
    orch = _bare_orch(tmp_path)
    blocker = ValidationIssue("blocker", "api scenario: checkout failed: 500 error")
    aborted = ValidationIssue(
        "warning",
        runtime_check_unverified("api scenario checkout", "validation was stopped or its budget exhausted"),
    )

    assert orch._retired([blocker], [], judged_after=True, after_issues=[aborted]) == []
    reason = orch._attempt_not_kept(
        [blocker], [], hidden=set(), judged_after=True,
        booted_before=True, booted_after=True,
        score_before=(1, 0, 0, 0, 0, 1), score_after=(0, 0, 0, 0, 0, 0),
        after_issues=[aborted],
    )
    assert reason == "it retired none of the 1 blocker it faced"


def test_s22b_partial_retire_keeps_passed_scenario_and_ignores_aborted_one(tmp_path):
    orch = _bare_orch(tmp_path)
    passed_before = ValidationIssue("blocker", "api scenario: create-book failed: 500")
    aborted_before = ValidationIssue("blocker", "api scenario: checkout failed: 500")
    aborted_after = ValidationIssue(
        "warning",
        runtime_check_unverified("api scenario checkout", "API scenario timed out after 60s"),
    )

    retired = orch._retired(
        [passed_before, aborted_before], [], judged_after=True, after_issues=[aborted_after]
    )
    assert retired == [passed_before.message]


@pytest.mark.parametrize(
    "blocker_msg, after_warning",
    [
        (
            "create contract: backend: POST /book/ - observed 500",
            runtime_check_unverified("the constructibility probe", "timed out"),
        ),
        (
            "tsc [frontend]: src/App.tsx(1,1): error TS2304: Cannot find name 'x'",
            "validation unverified: tsc [frontend] did not run completely (timed out) - required verification was SKIPPED",
        ),
        (
            "ruff: backend/app.py:1:1: F821 Undefined name `x`",
            "validation: ruff did not run (timed out) - its checks were SKIPPED, so this result does not cover them",
        ),
    ],
)
def test_s22b_other_unrun_checks_are_not_counted_as_retired(tmp_path, blocker_msg, after_warning):
    orch = _bare_orch(tmp_path)
    blocker = ValidationIssue("blocker", blocker_msg)
    warning = ValidationIssue("warning", after_warning)
    assert orch._retired([blocker], [], judged_after=True, after_issues=[warning]) == []


def test_phase3_fix_system_prompt_has_system_cache_split(tmp_path):
    orch = _bare_orch(tmp_path)
    orch._instructions = "Build a library API."
    orch._phase2_inspection_handoff = "Inspected backend/main.py"
    reqs = [{"id": 1, "kind": "rule", "text": "Titles must be unique."}]

    system = orch._phase3_fix_system_prompt(reqs)
    assert SYSTEM_CACHE_SPLIT in system
    stable, tail = system.split(SYSTEM_CACHE_SPLIT, 1)
    assert "You are fixing validation errors in generated code." in stable
    assert "Build a library API." not in stable
    assert "Build a library API." in tail
    assert "Titles must be unique." in tail

    blocks = llm_client._with_cache_control(system)
    assert len(blocks) == 2
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert blocks[1]["cache_control"] == {"type": "ephemeral"}


# ----------------------------------------------------------------------
# 6. Gate without_rejected_edit_drafts + chat_stream RequestRejectedError
# ----------------------------------------------------------------------


def _history_with_refused_edit() -> list[dict]:
    return [
        {"role": "user", "content": "Fix it"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "call_1",
                    "name": "modify_file",
                    "input": {"path": "app.py", "old_text": "bad", "new_text": "SECRET_DRAFT"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_1",
                    "content": json.dumps({"error": "old_text not found", "would_write": "SECRET_DRAFT"}),
                }
            ],
        },
    ]


def test_phase2_chat_turn_skips_without_rejected_edit_drafts_for_claude(tmp_path):
    claude = _claude("claude-sonnet-5-5", SimpleNamespace(
        stop_reason="end_turn",
        content=[at.TextBlock(type="text", text="done")],
        usage=at.Usage(input_tokens=1, output_tokens=1),
    ))
    orch = _bare_orch(tmp_path, client=claude)
    orch.use_streaming = False

    orch._chat_turn("sys", _history_with_refused_edit())

    (request,) = [call.kwargs for call in claude._client.messages.create.call_args_list]
    assert request["messages"][1]["content"][0]["input"]["new_text"] == "SECRET_DRAFT"
    assert REJECTED_DRAFT_PLACEHOLDER not in json.dumps(request["messages"])


def test_phase2_chat_turn_applies_without_rejected_edit_drafts_for_non_claude(tmp_path):
    sent = []

    class _FakeNonClaude:
        model = "qwen-3"
        usage = UsageTracker("qwen-3")

        def chat(self, system, messages, tools):
            sent.append(messages)
            return {"stop_reason": "end_turn", "content": []}

    orch = _bare_orch(tmp_path, client=_FakeNonClaude())
    orch.use_streaming = False

    orch._chat_turn("sys", _history_with_refused_edit())

    assert sent[0][1]["content"][0]["input"]["new_text"] == REJECTED_DRAFT_PLACEHOLDER


def test_phase3_fix_attempt_skips_without_rejected_edit_drafts_for_claude(tmp_path):
    turn1 = SimpleNamespace(
        stop_reason="tool_use",
        content=[
            at.ToolUseBlock(
                type="tool_use",
                id="call_1",
                name="modify_file",
                input={"path": "app.py", "old_text": "NONEXISTENT", "new_text": "SECRET_DRAFT"},
            )
        ],
        usage=at.Usage(input_tokens=1, output_tokens=1),
    )
    turn2 = SimpleNamespace(
        stop_reason="end_turn",
        content=[at.TextBlock(type="text", text="done")],
        usage=at.Usage(input_tokens=1, output_tokens=1),
    )
    claude = _claude("claude-sonnet-5-5", turn1, turn2)
    orch = _bare_orch(tmp_path, client=claude)
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")

    orch._invoke_phase3_fix_loop(
        [ValidationIssue("blocker", "Syntax error in app.py line 1: bad")],
        is_first_attempt=True,
    )
    assert len(claude._client.messages.create.call_args_list) == 2
    second_request = claude._client.messages.create.call_args_list[1].kwargs
    block = second_request["messages"][1]["content"][0]
    assert block.input["new_text"] == "SECRET_DRAFT"
    assert REJECTED_DRAFT_PLACEHOLDER not in str(second_request["messages"])


def test_openai_chat_stream_raises_request_rejected_on_tools_unsupported(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    module = MagicMock()
    with patch.dict("sys.modules", {"openai": module}):
        provider = OpenAIProvider(api_key="sk-test", model="gpt-no-tools", max_retries=0)
    provider._client = MagicMock()
    provider._client.chat.completions.create.side_effect = Exception(
        "Error code: 400 - Function tools with reasoning_effort are not supported for gpt-5.6-terra"
    )

    with pytest.raises(RequestRejectedError):
        list(provider.chat_stream(
            system="sys",
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"name": "read_file", "description": "r", "input_schema": {"type": "object", "properties": {}}}],
        ))
