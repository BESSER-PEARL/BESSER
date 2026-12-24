"""read_file results reach the model as plain numbered text, not a JSON string.

Token analysis of 2026-12-09: read_file results are 30-32% of loop prompt
tokens, and a file body inside a JSON string pays for every escaped quote,
backslash and newline. The result is now a one-line header (path, lines shown,
total, truncation, read_id) and the numbered lines as read_file shows them.
The harness reads the same fields back with ``parse_tool_result``: history
eviction, the read-before-write bookkeeping and the progress guard.
"""
from __future__ import annotations

import json

import pytest

from besser.spec_driven_agent.agent.history_eviction import (
    evict_superseded_file_bodies,
    unseen_after_eviction,
)
from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.agent.tools import dumps_for_model, parse_tool_result, tool_result_text
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UsageTracker

SOURCE = "".join(f'def handler_{n}(request):\n    return {{"id": {n}, "name": "item \\"{n}\\""}}\n'
                 for n in range(150))   # 300 lines, quotes and backslashes like real code


class _Block:
    def __init__(self, name, tool_input, block_id="b1"):
        self.type = "tool_use"
        self.name = name
        self.input = tool_input
        self.id = block_id


@pytest.fixture
def orchestrator(simple_library_book_model, tmp_path):
    class Client:
        model = "mock-model"
        usage = UsageTracker("mock-model")

        def chat(self, **kwargs):
            raise AssertionError("no LLM call expected")

    (tmp_path / "app.py").write_text(SOURCE, encoding="utf-8")
    return LLMOrchestrator(
        llm_client=Client(), domain_model=simple_library_book_model,
        output_dir=str(tmp_path), enable_checkpointing=False, enable_tracing=False,
    )


def _read(orchestrator, block_id="r1", **args):
    return orchestrator._execute_single_tool(_Block("read_file", {"path": "app.py", **args}, block_id), turn=1)


def test_a_read_reaches_the_model_as_numbered_text_with_a_header(orchestrator):
    content = _read(orchestrator)["content"]

    header, first, second = content.split("\n")[:3]
    assert header.startswith("[app.py lines 1-301 of 301, read_id ")
    assert first == "1| def handler_0(request):"
    assert second == '2|     return {"id": 0, "name": "item \\"0\\""}'
    with pytest.raises(ValueError):
        json.loads(content)


def test_the_text_is_shorter_than_the_json_it_replaces(orchestrator):
    content = _read(orchestrator)["content"]
    payload = parse_tool_result(content)
    as_json = dumps_for_model({key: value for key, value in payload.items() if key != "path"})
    assert len(content) < 0.9 * len(as_json)


def test_the_harness_reads_back_every_field(orchestrator, tmp_path):
    executor = ToolExecutor(workspace=str(tmp_path))
    for args in ({}, {"offset": 10, "limit": 5}, {"offset": 298}):
        executor.forget_shown_results()   # each a full read, not the unchanged stub
        payload = executor.execute_typed("read_file", {"path": "app.py", **args}).payload
        parsed = parse_tool_result(tool_result_text("read_file", "app.py", payload))
        expected = {key: value for key, value in payload.items() if key != "lines_read"}
        assert parsed == {**expected, "path": "app.py"}


def test_a_truncated_read_keeps_its_marker_and_hint(tmp_path):
    (tmp_path / "big.py").write_text("x = 1\n" * 30_000, encoding="utf-8")
    payload = ToolExecutor(workspace=str(tmp_path)).execute_typed("read_file", {"path": "big.py"}).payload
    text = tool_result_text("read_file", "big.py", payload)

    assert payload["truncated"] is True
    assert text.split("\n")[0].startswith("[big.py lines 1-")
    assert ", truncated, read_id " in text.split("\n")[0]
    assert "... [truncated: showing lines" in text
    assert text.endswith(f"[hint: {payload['hint']}]")
    assert parse_tool_result(text) == {**payload, "path": "big.py"}


def test_errors_and_unchanged_stubs_stay_json(orchestrator):
    _read(orchestrator, "r1")
    assert json.loads(_read(orchestrator, "r2")["content"])["unchanged"] is True
    missing = orchestrator._execute_single_tool(_Block("read_file", {"path": "nope.py"}, "r3"), turn=1)
    assert "error" in json.loads(missing["content"])


def test_a_quote_copied_from_the_text_edits_the_file(orchestrator, tmp_path):
    """The model copies numbered lines straight out of the result; modify_file strips the gutter."""
    lines = _read(orchestrator)["content"].split("\n")[1:3]
    result = orchestrator._execute_single_tool(_Block("modify_file", {
        "path": "app.py", "old_text": "\n".join(lines),
        "new_text": 'def handler_0(request):\n    return {"id": 0}'}, "m1"), turn=2)

    assert json.loads(result["content"])["status"] == "modified"
    assert (tmp_path / "app.py").read_text(encoding="utf-8").startswith(
        'def handler_0(request):\n    return {"id": 0}\n')


def test_eviction_finds_and_stubs_a_superseded_text_read(orchestrator):
    """Built from real results: a read that a later read shows again is stale."""
    messages = [{"role": "user", "content": "Build it."}]
    for n in (1, 2):
        block = _Block("read_file", {"path": "app.py"}, f"r{n}")
        orchestrator.executor.forget_shown_results()   # a full second read, not the unchanged stub
        result = orchestrator._execute_single_tool(block, turn=n)
        messages.append({"role": "assistant", "content": [
            {"type": "tool_use", "id": block.id, "name": "read_file", "input": block.input}]})
        messages.append({"role": "user", "content": [result]})
    messages += [{"role": "assistant", "content": [{"type": "text", "text": f"step {n}"}]} for n in range(6)]

    evicted, stubbed = evict_superseded_file_bodies(messages, batch_share=0, min_batch_chars=0)

    assert stubbed == 1
    assert "elided to save context" in evicted[2]["content"][0]["content"]
    assert evicted[4] is messages[4]


def test_the_write_gate_sees_a_whole_text_read_still_in_the_history(orchestrator):
    """Stubbing one read of a file another whole read still shows leaves nothing unseen."""
    messages = [{"role": "user", "content": "Build it."}]
    for n in (1, 2):
        block = _Block("read_file", {"path": "app.py"}, f"r{n}")
        orchestrator.executor.forget_shown_results()
        result = orchestrator._execute_single_tool(block, turn=n)
        messages.append({"role": "assistant", "content": [
            {"type": "tool_use", "id": block.id, "name": "read_file", "input": block.input}]})
        messages.append({"role": "user", "content": [result]})
    first_stubbed = [*messages[:2], {"role": "user", "content": [
        {**messages[2]["content"][0], "content": json.dumps({"note": "elided"})}]}, *messages[3:]]
    both_stubbed = [*first_stubbed[:4], {"role": "user", "content": [
        {**messages[4]["content"][0], "content": json.dumps({"note": "elided"})}]}]

    assert unseen_after_eviction(messages, first_stubbed) == set()
    assert unseen_after_eviction(messages, both_stubbed) == {"app.py"}


def test_a_new_text_read_counts_as_progress(orchestrator):
    block = _Block("read_file", {"path": "app.py"}, "r1")
    result = orchestrator._execute_single_tool(block, turn=1)
    seen: set = set()

    assert LLMOrchestrator._record_novel_inspections([block], [result], seen) is True
    assert LLMOrchestrator._record_novel_inspections([block], [result], seen) is False


def test_an_old_json_read_in_a_resumed_history_still_parses():
    old = dumps_for_model({"content": "1| x = 1", "read_id": "0:1", "start_line": 1, "end_line": 1})
    assert parse_tool_result(old)["read_id"] == "0:1"
