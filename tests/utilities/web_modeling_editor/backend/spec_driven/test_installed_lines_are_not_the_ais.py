"""The lines of a folder that commands filled are no model's, in the run that filled it and after.

A run's usage record said the AI wrote 657,220 lines of an app of about 80 files: nearly all were
the text files of a toolchain a command had unpacked in the workspace.
"""
import json
from pathlib import Path

import pytest

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.state import agent_trace
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    SmartGenerationRunner,
    _seed_workspace_from_base,
)
from tests.utilities.web_modeling_editor.backend._runtime import make_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven.test_runner import _build_request
from tests.utilities.web_modeling_editor.backend.spec_driven.test_runtime_files_not_packaged import _Client

KIT_LINES = 1001 * 3


def _kit(workspace):
    (workspace / ".kit").mkdir()
    for index in range(1001):
        (workspace / ".kit" / f"part{index}.txt").write_text(f"{index}\nb\nc\n", encoding="utf-8")
    (workspace / ".kit" / "tool.bin").write_bytes(b"\x7fELF\0")


def _runner(workspace, model):
    orchestrator = LLMOrchestrator(llm_client=_Client(), domain_model=model, output_dir=str(workspace),
                                   enable_checkpointing=False)
    runner = SmartGenerationRunner(_build_request(), runtime=make_runtime())
    runner.temp_dir = str(workspace)
    runner._t_orchestrator = orchestrator
    return runner, orchestrator


def _write(workspace, orchestrator, rel, text):
    (workspace / rel).parent.mkdir(parents=True, exist_ok=True)
    (workspace / rel).write_text(text, encoding="utf-8")
    orchestrator.tool_calls_log.append({"tool": "write_file", "input": {"path": rel}, "success": True})


def _package(runner, orchestrator):
    orchestrator._save_recipe("build it", 1.0)
    runner._package_result(runner.temp_dir)
    record = Path(runner.temp_dir) / ".agent-trace" / f"{runner.public_run_id}.json"
    return runner._facts.lines, json.loads(record.read_text(encoding="utf-8"))["metadata"][agent_trace.METADATA_KEY]


@pytest.fixture
def created(tmp_path, simple_library_book_model):
    workspace = tmp_path / "besser_llm_first"
    workspace.mkdir()
    runner, orchestrator = _runner(workspace, simple_library_book_model)
    _write(workspace, orchestrator, "src/main.py", "a = 1\nb = 2\n")
    _kit(workspace)
    return runner, orchestrator, workspace


def _edit_of(workspace, tmp_path, model, name="besser_llm_edit"):
    target = tmp_path / name
    target.mkdir()
    _seed_workspace_from_base(str(workspace), str(target))
    agent_trace.seed_attribution(str(target))
    runner, orchestrator = _runner(target, model)
    _write(target, orchestrator, "src/new.py", "c = 3\n")
    return runner, orchestrator, target


def test_the_run_that_filled_the_folder_does_not_count_it_as_the_ais(created):
    runner, orchestrator, _ = created

    lines, record = _package(runner, orchestrator)

    assert lines["package_manager"] == KIT_LINES
    assert lines["ai"] == lines["ai_this_run"] == 2
    assert record["lines"]["package_manager"] == KIT_LINES
    assert record["files"]["package_manager"] == 1002  # its binary file too


def test_an_edit_of_an_app_from_before_the_credit_corrects_the_count(created, tmp_path, simple_library_book_model,
                                                                    monkeypatch):
    runner, orchestrator, workspace = created
    with monkeypatch.context() as before:  # the version that credited the folder to the AI
        before.setattr(agent_trace.AttributionState, "credit_installed", lambda self, *args: None, raising=False)
        lines, _ = _package(runner, orchestrator)
    assert lines["ai"] == KIT_LINES + 2

    runner, orchestrator, _ = _edit_of(workspace, tmp_path, simple_library_book_model)
    lines, record = _package(runner, orchestrator)

    assert (lines["ai"], lines["ai_this_run"], lines["package_manager"]) == (3, 1, KIT_LINES)
    assert record["churn"]["added"]["ai"] == 1


def test_moving_the_folder_out_removes_no_line_of_the_ai(created, tmp_path, simple_library_book_model):
    runner, orchestrator, workspace = created
    _package(runner, orchestrator)

    runner, orchestrator, target = _edit_of(workspace, tmp_path, simple_library_book_model)
    (target / ".kit").rename(tmp_path / "home")
    lines, record = _package(runner, orchestrator)

    assert (lines["ai"], lines["package_manager"], lines["total"]) == (3, 0, lines["generator"] + 3)
    assert record["churn"]["removed_from"]["ai"] == 0
    assert record["churn"]["removed_from"]["package_manager"] == KIT_LINES


def test_a_second_edit_still_knows_the_folder(created, tmp_path, simple_library_book_model):
    runner, orchestrator, workspace = created
    _package(runner, orchestrator)
    runner, orchestrator, second = _edit_of(workspace, tmp_path, simple_library_book_model)
    _package(runner, orchestrator)

    runner, orchestrator, _ = _edit_of(second, tmp_path, simple_library_book_model, "besser_llm_edit2")
    lines, _ = _package(runner, orchestrator)

    assert orchestrator._inherited_folders == (".kit",)
    assert (lines["ai"], lines["package_manager"]) == (3, KIT_LINES)


@pytest.mark.parametrize("moved_out", [False, True])
def test_a_file_the_agent_writes_into_such_a_folder_stays_the_ais(created, tmp_path, simple_library_book_model,
                                                                  moved_out):
    runner, orchestrator, workspace = created
    _package(runner, orchestrator)
    runner, orchestrator, second = _edit_of(workspace, tmp_path, simple_library_book_model)
    if moved_out:
        (second / ".kit").rename(tmp_path / "home")
    _write(second, orchestrator, ".kit/app_code.py", "x = 1\n" * 50)

    lines, _ = _package(runner, orchestrator)

    kit = 0 if moved_out else KIT_LINES
    assert (lines["ai"], lines["ai_this_run"], lines["package_manager"]) == (53, 51, kit)

    runner, orchestrator, _ = _edit_of(second, tmp_path, simple_library_book_model, "besser_llm_edit2")
    lines, _ = _package(runner, orchestrator)
    assert (lines["ai"], lines["package_manager"]) == (53, kit)
