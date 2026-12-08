"""Tool contract of the Spec-Driven Agent's executor and batch scheduler.

Each test reproduces a defect found by executing the real executor and
``LLMOrchestrator._execute_tool_blocks`` (no provider, no API key), and
failed before its fix.
"""

from __future__ import annotations

import json
import os
import threading

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, PrimitiveDataType, Property
from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.state.checkpoint import CHECKPOINT_FILENAME
from tests.spec_driven_agent.test_tool_block_serialization import _Block, _MockClient, _seed


@pytest.fixture
def simple_model():
    user = Class(name="User")
    user.attributes = {Property(name="name", type=PrimitiveDataType("str"))}
    return DomainModel(name="Audit", types={user})


def _orch(simple_model, tmp_path):
    return LLMOrchestrator(llm_client=_MockClient(), domain_model=simple_model, output_dir=str(tmp_path))


def _delay_first_edit_until(orch, monkeypatch, observer: str, first_edit_args: dict) -> None:
    """Hold the batch's first edit until the observing call has run (at most 0.5 s),
    as a worker paused before the executor takes its file lock would."""
    observed = threading.Event()
    execute = orch.executor.execute_typed

    def delayed(name, args, **kwargs):
        if all(args.get(key) == value for key, value in first_edit_args.items()):
            observed.wait(timeout=0.5)
        result = execute(name, args, **kwargs)
        if name == observer:
            observed.set()
        return result

    monkeypatch.setattr(orch.executor, "execute_typed", delayed)


def test_a_search_after_an_edit_in_one_batch_sees_the_edit(simple_model, tmp_path, monkeypatch):
    """``_serial_key`` ordered only ``read_file`` with same-path writes;
    ``search_in_files`` (and ``list_files``) got a unique key and ran in the
    thread pool beside the batch's edits. A model that edits and then searches
    to confirm, in one batch, is told its edit is absent."""
    _seed(tmp_path, "app.py", "value = 1\n")
    orch = _orch(simple_model, tmp_path)
    _delay_first_edit_until(orch, monkeypatch, "search_in_files", {"old_text": "value = 1"})

    results = orch._execute_tool_blocks([
        _Block("edit", "modify_file", {"path": "app.py", "old_text": "value = 1", "new_text": "renamed_value = 2"}),
        _Block("confirm", "search_in_files", {"pattern": "renamed_value"}),
    ], turn=0)

    assert [r["tool_use_id"] for r in results] == ["edit", "confirm"]
    assert "renamed_value" in results[1]["content"], json.loads(results[1]["content"])


def test_a_listing_after_a_new_file_in_one_batch_shows_the_file(simple_model, tmp_path, monkeypatch):
    """Same scheduling gap for ``list_files``: it ran concurrently with a
    ``write_file`` emitted before it and could report the new file missing."""
    orch = _orch(simple_model, tmp_path)
    _delay_first_edit_until(orch, monkeypatch, "list_files", {"path": "routes.py"})

    results = orch._execute_tool_blocks([
        _Block("create", "write_file", {"path": "routes.py", "content": "ROUTES = []\n"}),
        _Block("ls", "list_files", {}),
    ], turn=0)

    assert [r["tool_use_id"] for r in results] == ["create", "ls"]
    assert "routes.py" in results[1]["content"], json.loads(results[1]["content"])


def test_the_run_record_guard_holds_for_a_case_variant_path(tmp_path):
    """``_is_run_record`` compared the ``.besser_`` prefix case-sensitively, and
    ``_safe_path``'s ``realpath`` does not canonicalise case. On a
    case-insensitive filesystem (macOS, Windows hosts) ``delete_file`` on
    ``.BESSER_CHECKPOINT.JSON`` deleted the run's checkpoint, which ended its
    resumability; ``write_file`` after a ``read_file`` of the variant overwrote
    it. On a case-sensitive filesystem the variant is a different file and the
    real checkpoint survives either way."""
    checkpoint = tmp_path / CHECKPOINT_FILENAME
    checkpoint.write_text('{"schema_version": 1}', encoding="utf-8")
    executor = ToolExecutor(workspace=str(tmp_path))

    result = executor.execute_typed("delete_file", {"path": CHECKPOINT_FILENAME.upper()})

    assert checkpoint.is_file(), f"the run's checkpoint was deleted through a case variant: {result.payload}"
    assert os.path.exists(str(checkpoint))


def test_a_search_before_an_edit_in_one_batch_does_not_see_the_edit(simple_model, tmp_path, monkeypatch):
    """The other side of the barrier: a search the model put before an edit
    reports the tree as it was, even when the edit's worker is ready first."""
    _seed(tmp_path, "app.py", "value = 1\n")
    orch = _orch(simple_model, tmp_path)
    edited = threading.Event()
    execute = orch.executor.execute_typed

    def search_after_the_edit(name, args, **kwargs):
        if name == "search_in_files":
            edited.wait(timeout=0.5)
        result = execute(name, args, **kwargs)
        if name == "modify_file":
            edited.set()
        return result

    monkeypatch.setattr(orch.executor, "execute_typed", search_after_the_edit)

    results = orch._execute_tool_blocks([
        _Block("look", "search_in_files", {"pattern": "renamed_value"}),
        _Block("edit", "modify_file", {"path": "app.py", "old_text": "value = 1", "new_text": "renamed_value = 2"}),
    ], turn=0)

    assert [r["tool_use_id"] for r in results] == ["look", "edit"]
    assert "app.py" not in results[0]["content"], json.loads(results[0]["content"])
    assert "renamed_value" in (tmp_path / "app.py").read_text(encoding="utf-8")


def test_workspace_reads_between_the_same_writes_still_run_in_parallel(simple_model, tmp_path, monkeypatch):
    """The barrier orders reads against writes only: a search and a listing
    with no write between them run together."""
    _seed(tmp_path, "app.py", "value = 1\n")
    orch = _orch(simple_model, tmp_path)
    both_running = threading.Barrier(2, timeout=2)
    met: list[str] = []
    execute = orch.executor.execute_typed

    def meet(name, args, **kwargs):
        if name in {"search_in_files", "list_files"}:
            both_running.wait()
            met.append(name)
        return execute(name, args, **kwargs)

    monkeypatch.setattr(orch.executor, "execute_typed", meet)

    results = orch._execute_tool_blocks([
        _Block("create", "write_file", {"path": "routes.py", "content": "ROUTES = []\n"}),
        _Block("find", "search_in_files", {"pattern": "ROUTES"}),
        _Block("ls", "list_files", {}),
        _Block("edit", "modify_file", {"path": "app.py", "old_text": "value = 1", "new_text": "value = 2"}),
    ], turn=0)

    assert sorted(met) == ["list_files", "search_in_files"], "the two reads did not run at the same time"
    assert [r["tool_use_id"] for r in results] == ["create", "find", "ls", "edit"]
    assert "routes.py" in results[1]["content"] and "routes.py" in results[2]["content"]


@pytest.mark.parametrize(("tool", "args"), [
    ("write_file", {"path": ".Besser_Recipe.json", "content": "{}"}),
    ("write_file", {"path": ".AGENT-TRACE/run.json", "content": "{}"}),
    ("delete_file", {"path": ".besser_TRACE.jsonl"}),
], ids=["write a record", "write under the trace dir", "delete a record"])
def test_every_run_record_guard_ignores_case(tmp_path, tool, args):
    """The guard covers every write, edit and delete, whatever the case."""
    result = ToolExecutor(workspace=str(tmp_path)).execute_typed(tool, args)

    assert result.status == "error" and "run record" in result.payload["error"], result.payload
