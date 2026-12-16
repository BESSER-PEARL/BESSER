"""A tool the harness cannot run is not a model mistake.

With the shell sandbox unavailable on the worker, every ``run_command`` was refused with
``_SANDBOX_REFUSAL`` and counted like a wrong edit: ``_is_stuck`` and the per-file streak
read it as the model flailing, and the turn budget burned on a server fault no prompt can
fix. Such a refusal now carries ``cause: "harness"``; the loop guards step over it, and
three in a row end Phase 2 with ``harness_unavailable``, which the run record reports as a
failed run in fixed words. A refusal the model caused (a denylisted command) still trips
the existing guards exactly as before.
"""
from __future__ import annotations

import json

import pytest

from besser.spec_driven_agent.agent import tool_executor as te
from besser.spec_driven_agent.execution import shell_session
from besser.spec_driven_agent.execution.sandbox import SandboxUnavailable
from besser.spec_driven_agent.outcome import StopReason
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.state.tracing import TRACE_FILENAME
from besser.utilities.web_modeling_editor.backend.services.spec_driven.run_record import RunFacts
from tests.spec_driven_agent.test_resume import _MockBlock, _ScriptedClient, _tool_use


@pytest.fixture
def blog_model():
    from besser.BUML.metamodel.structural import Class, DomainModel, PrimitiveDataType, Property

    user = Class(name="User")
    user.attributes = {Property(name="name", type=PrimitiveDataType("str"))}
    return DomainModel(name="Blog", types={user})


@pytest.fixture
def no_sandbox(monkeypatch):
    """The worker cannot confine a command: the shell refuses, as on a host without bwrap."""
    def _no_sandbox(*_args, **_kwargs):
        raise SandboxUnavailable("no namespaces here")

    monkeypatch.setattr(shell_session, "sandboxed_command", _no_sandbox)
    monkeypatch.setattr(shell_session, "run_bounded", lambda *a, **k: pytest.fail("must not run"))
    monkeypatch.setattr(shell_session, "_SessionProcess", lambda *a, **k: pytest.fail("must not run"))


def _run(model, workspace, script) -> LLMOrchestrator:
    orchestrator = LLMOrchestrator(
        llm_client=_ScriptedClient(script), domain_model=model, output_dir=str(workspace),
        max_turns=30, use_streaming=False, allow_shell_tools=True, enable_requirements_ledger=False,
    )
    orchestrator.run("Build a blog")
    return orchestrator


def _results(client, tool_name="run_command") -> list[dict]:
    """Each tool result the model was sent for ``tool_name``, in order."""
    ids, out = {}, []
    for call in client.calls:
        for message in call["messages"]:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if getattr(block, "type", None) == "tool_use":
                    ids[block.id] = block.name
                elif isinstance(block, dict) and block.get("type") == "tool_result" \
                        and ids.get(block["tool_use_id"]) == tool_name:
                    out.append((block["tool_use_id"], json.loads(block["content"])))
    return [result for _, result in dict(out).items()]


def _traced_calls(workspace, tool_name="run_command") -> list[dict]:
    records = [json.loads(line) for line in (workspace / TRACE_FILENAME).read_text(encoding="utf-8").splitlines()]
    return [record["payload"] for record in records
            if record.get("event") == "tool_call" and (record.get("payload") or {}).get("tool") == tool_name]


def _shell_calls(orchestrator) -> list[dict]:
    return [call for call in orchestrator.tool_calls_log if call["tool"] == "run_command"]


def test_a_sandbox_refusal_says_the_harness_caused_it(tmp_path, no_sandbox):
    executor = te.ToolExecutor(workspace=str(tmp_path), allow_shell=True)
    refused = executor._run_command({"command": "python -c 'print(1)'"})
    assert refused["error"] == te._SANDBOX_REFUSAL
    assert refused["cause"] == te.HARNESS_CAUSE == "harness"

    # A refusal the model caused keeps no cause: it is the implicit "model".
    denied = executor._run_command({"command": "sudo ls"})
    assert "denylist" in denied["error"] and "cause" not in denied


def test_three_harness_refusals_in_a_row_end_phase_2_with_harness_unavailable(blog_model, tmp_path, no_sandbox):
    script = [_tool_use(f"c{n}", "run_command", command="python -m pytest -q") for n in range(8)]
    orchestrator = _run(blog_model, tmp_path, script)

    assert len(_shell_calls(orchestrator)) == 3
    outcome = orchestrator.run_outcome()
    assert outcome.stop is StopReason.HARNESS_UNAVAILABLE and outcome.phase2_clean is False
    # The third result is traced but never sent: Phase 2 stopped on it.
    traced = _traced_calls(tmp_path)
    assert len(traced) == 3
    assert all(call["cause"] == "harness" for call in traced)
    assert all(result["cause"] == "harness" for result in _results(orchestrator.client))
    # _is_stuck never fired: no loop warning on any result, nothing on its ring buffer.
    assert not any("warning" in call for call in traced)
    assert not orchestrator._is_stuck()
    assert ("run_command", False) not in orchestrator._recent_tool_calls

    facts = RunFacts()
    facts.stop(stop_reason=outcome.stop, cancelled=False, cap_breach=False, timed_out=False,
               incomplete=True, blocker_count=0, cost=0.0)
    assert facts.stopped_by == "harness unavailable"
    assert facts.outcome == "failed"
    assert "server" in facts.stop_message and "/" not in facts.stop_message


def test_a_write_that_lands_resets_the_harness_streak(blog_model, tmp_path, no_sandbox):
    shell = [_tool_use(f"s{n}", "run_command", command="ls") for n in range(4)]
    write = [_tool_use(f"w{n}", "write_file", path=f"notes{n}.md", content="x\n") for n in range(2)]
    script = shell[:2] + write[:1] + shell[2:] + write[1:]
    orchestrator = _run(blog_model, tmp_path, script)

    assert len(_shell_calls(orchestrator)) == 4
    assert orchestrator.run_outcome().stop is not StopReason.HARNESS_UNAVAILABLE


@pytest.mark.parametrize("reader", [
    lambda n: _tool_use(f"r{n}", "read_file", path="README.md"),
    lambda n: _tool_use(f"l{n}"),  # list_files
])
def test_a_read_between_refusals_neither_counts_nor_resets_the_streak(blog_model, tmp_path, no_sandbox, reader):
    # A model told the sandbox is down that looks at a file between attempts must still reach
    # the stop: the read changes nothing the refused command needed.
    script = []
    for n in range(8):
        script += [_tool_use(f"s{n}", "run_command", command="python -m pytest -q"), reader(n)]
    orchestrator = _run(blog_model, tmp_path, script)

    assert len(_shell_calls(orchestrator)) == 3
    assert orchestrator.run_outcome().stop is StopReason.HARNESS_UNAVAILABLE


def test_model_caused_refusals_still_trip_the_stuck_guard(blog_model, tmp_path, no_sandbox):
    script = [_tool_use(f"c{n}", "run_command", command="sudo ls") for n in range(5)]
    orchestrator = _run(blog_model, tmp_path, script)

    results = _results(orchestrator.client)
    assert len(results) == 5
    assert not any("cause" in result for result in results)
    assert ["warning" in result for result in results] == [False, False, False, True, True]
    assert orchestrator.run_outcome().stop is not StopReason.HARNESS_UNAVAILABLE


def test_a_harness_refusal_neither_counts_toward_nor_breaks_the_per_file_streak(blog_model, tmp_path, no_sandbox):
    orchestrator = LLMOrchestrator(
        llm_client=_ScriptedClient([]), domain_model=blog_model, output_dir=str(tmp_path),
        use_streaming=False, allow_shell_tools=True, enable_requirements_ledger=False,
    )
    for n, (name, args) in enumerate([("modify_file", {"path": "a.py"}),
                                      ("run_command", {"command": "ls"}),
                                      ("modify_file", {"path": "a.py"})]):
        orchestrator._execute_single_tool(_MockBlock("tool_use", id=f"b{n}", name=name, input=args), 0)
    assert orchestrator._recent_modify_targets == [("modify_file", "a.py"), ("modify_file", "a.py")]
