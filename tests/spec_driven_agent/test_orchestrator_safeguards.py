"""Tests for orchestrator safeguards: cost cap, runtime timeout, phase 1 validation, LLM gap analysis."""

import json
import os
import time

import pytest

from besser.BUML.metamodel.structural import (
    Class, DomainModel, PrimitiveDataType, Property,
)
from besser.spec_driven_agent.providers.llm_client import FROM_SCRATCH_MAX_TOKENS, UsageTracker
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator


@pytest.fixture
def simple_model():
    """A minimal domain model for testing."""
    StringType = PrimitiveDataType("str")
    IntegerType = PrimitiveDataType("int")
    user = Class(name="User")
    user.attributes = {
        Property(name="id", type=IntegerType, is_id=True),
        Property(name="name", type=StringType),
    }
    return DomainModel(name="TestModel", types={user})


class MockBlock:
    def __init__(self, block_type, **kwargs):
        self.type = block_type
        for k, v in kwargs.items():
            setattr(self, k, v)


def _make_end_turn_client():
    """A mock client that always says 'done' on the first call."""
    class MockClient:
        model = "mock-model"
        usage = UsageTracker("mock-model")

        def chat(self, system, messages, tools):
            return {"stop_reason": "end_turn", "content": [
                MockBlock("text", text="Done!"),
            ]}

    return MockClient()


# ======================================================================
# Cost cap tests
# ======================================================================

class TestCostCap:

    def test_from_scratch_keeps_explicit_cost_and_runtime_caps(
        self, simple_model, tmp_path,
    ):
        client = _make_end_turn_client()
        client.max_tokens = 128
        orchestrator = LLMOrchestrator(
            llm_client=client,
            domain_model=simple_model,
            output_dir=str(tmp_path),
            max_cost_usd=0.05,
            max_runtime_seconds=7,
        )
        orchestrator._generator_used = None

        orchestrator._apply_adaptive_budget()

        assert orchestrator.max_cost_usd == 0.05
        assert orchestrator.max_runtime_seconds == 7
        assert client.max_tokens == FROM_SCRATCH_MAX_TOKENS

    def test_cost_cap_stops_generation(self, simple_model, tmp_path):
        """Generation stops when estimated cost exceeds max_cost_usd."""
        turn_counter = {"n": 0}

        class ExpensiveClient:
            model = "mock-model"
            usage = UsageTracker("mock-model")

            def chat(self, system, messages, tools):
                turn_counter["n"] += 1
                # Simulate expensive API calls by inflating usage
                self.usage.input_tokens += 500_000
                self.usage.output_tokens += 100_000
                self.usage.api_calls += 1
                # Always request a tool call so loop continues
                return {"stop_reason": "tool_use", "content": [
                    MockBlock("tool_use", name="list_files", input={}, id=f"c{turn_counter['n']}"),
                ]}

        orchestrator = LLMOrchestrator(
            llm_client=ExpensiveClient(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
            max_turns=50,
            max_cost_usd=0.01,  # Very low cap to trigger quickly
        )

        orchestrator.run("Build an app")

        # Should have stopped early due to cost cap (not exhausted all 50 turns)
        assert orchestrator.total_turns < 50
        # Verify cost exceeded the cap
        assert orchestrator.client.usage.estimated_cost > 0.01
        # The cap, not another guard (the stuck-loop guard also ends this
        # repeated list_files loop), must be what stopped Phase 2.
        assert orchestrator._phase2_stop_reason == "cost_cap"

    def test_cost_cap_default_is_5(self, simple_model, tmp_path):
        """Default max_cost_usd is 5.0."""
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )
        assert orchestrator.max_cost_usd == 5.0

    def test_cost_cap_in_recipe(self, simple_model, tmp_path):
        """Cost cap appears in the saved recipe."""
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
            max_cost_usd=3.5,
        )
        orchestrator.run("Build an app")

        recipe_path = os.path.join(str(tmp_path), ".besser_recipe.json")
        with open(recipe_path) as f:
            recipe = json.load(f)
        assert recipe["max_cost_usd"] == 3.5

    def test_cost_warning_at_80_percent(self, simple_model, tmp_path, caplog):
        """Warning fires at 80% of cost cap."""
        import logging
        turn_counter = {"n": 0}

        class ModerateClient:
            model = "mock-model"
            usage = UsageTracker("mock-model")

            def chat(self, system, messages, tools):
                turn_counter["n"] += 1
                # Push cost past 80% on first call, then stop
                if turn_counter["n"] == 1:
                    # Sonnet pricing: input=$3/M, output=$15/M
                    # 100k output tokens = $1.50
                    self.usage.output_tokens += 100_000
                    self.usage.api_calls += 1
                    return {"stop_reason": "tool_use", "content": [
                        MockBlock("tool_use", name="list_files", input={}, id="c1"),
                    ]}
                return {"stop_reason": "end_turn", "content": [
                    MockBlock("text", text="Done"),
                ]}

        orchestrator = LLMOrchestrator(
            llm_client=ModerateClient(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
            max_cost_usd=1.0,  # 80% = $0.80
        )

        with caplog.at_level(logging.WARNING, logger="besser.spec_driven_agent.pipeline.orchestrator"):
            orchestrator.run("Build an app")

        # Check that 80% warning was logged
        assert any("80%" in record.message for record in caplog.records)


# ======================================================================
# Runtime timeout tests
# ======================================================================

class TestRuntimeTimeout:

    def test_runtime_timeout_stops_generation(self, simple_model, tmp_path):
        """Generation stops when runtime exceeds max_runtime_seconds."""
        turn_counter = {"n": 0}

        class SlowClient:
            model = "mock-model"
            usage = UsageTracker("mock-model")

            def chat(self, system, messages, tools):
                turn_counter["n"] += 1
                # Simulate slow work
                time.sleep(0.1)
                return {"stop_reason": "tool_use", "content": [
                    MockBlock("tool_use", name="list_files", input={}, id=f"c{turn_counter['n']}"),
                ]}

        orchestrator = LLMOrchestrator(
            llm_client=SlowClient(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
            max_turns=100,
            max_runtime_seconds=1,  # 1 second — very short
        )

        orchestrator.run("Build an app")

        # Should have stopped early due to timeout (not all 100 turns)
        assert orchestrator.total_turns < 100

    def test_runtime_timeout_default_is_1200(self, simple_model, tmp_path):
        """Default max_runtime_seconds is 1200 (20 minutes)."""
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )
        assert orchestrator.max_runtime_seconds == 1200

    def test_runtime_timeout_in_recipe(self, simple_model, tmp_path):
        """Runtime timeout appears in the saved recipe."""
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
            max_runtime_seconds=600,
        )
        orchestrator.run("Build an app")

        recipe_path = os.path.join(str(tmp_path), ".besser_recipe.json")
        with open(recipe_path) as f:
            recipe = json.load(f)
        assert recipe["max_runtime_seconds"] == 600

    def test_phase3_skipped_on_timeout(self, simple_model, tmp_path, caplog):
        """Phase 3 is skipped when runtime budget is exhausted."""
        import logging

        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
            max_runtime_seconds=0,  # Already expired
        )
        # Set start time in the past so timeout is hit
        orchestrator._start_time = time.monotonic() - 100

        # Write a file with syntax error to trigger Phase 3
        os.makedirs(str(tmp_path), exist_ok=True)
        with open(os.path.join(str(tmp_path), "bad.py"), "w") as f:
            f.write("def f(\n    x =")

        with caplog.at_level(logging.WARNING, logger="besser.spec_driven_agent.pipeline.orchestrator"):
            orchestrator._run_phase3_validation()

        assert any("Skipping Phase 3" in record.message for record in caplog.records)


# ======================================================================
# Phase 1 validation tests
# ======================================================================

class TestPhase1Validation:

    def test_detects_python_syntax_errors(self, simple_model, tmp_path):
        """Phase 1 validation catches Python syntax errors."""
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        # Write a file with a syntax error
        os.makedirs(str(tmp_path), exist_ok=True)
        with open(os.path.join(str(tmp_path), "broken.py"), "w") as f:
            f.write("def f(\n    x =")

        issues = orchestrator._validate_phase1_output()
        assert len(issues) >= 1
        assert any("syntax error" in i.lower() or "Syntax error" in i for i in issues)

    def test_reports_missing_requirements_txt_without_writing_it(self, simple_model, tmp_path):
        """A check reports; it does not write. The validator used to write a
        default FastAPI requirements.txt beside the Dockerfile, whatever the
        backend and wherever the build context actually was."""
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        os.makedirs(str(tmp_path), exist_ok=True)
        with open(os.path.join(str(tmp_path), "Dockerfile"), "w") as f:
            f.write("FROM python:3.11\nCOPY requirements.txt .\nRUN pip install -r requirements.txt\n")

        issues = orchestrator._validate_phase1_output()
        assert any("requirements.txt but it doesn't exist" in i for i in issues)
        assert not os.path.isfile(os.path.join(str(tmp_path), "requirements.txt"))

    def test_detects_missing_package_json(self, simple_model, tmp_path):
        """Phase 1 validation catches Dockerfile referencing missing package.json."""
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        os.makedirs(str(tmp_path), exist_ok=True)
        with open(os.path.join(str(tmp_path), "Dockerfile"), "w") as f:
            f.write("FROM node:18\nCOPY package.json .\nRUN npm install\n")

        issues = orchestrator._validate_phase1_output()
        assert len(issues) >= 1
        assert any("package.json" in i for i in issues)

    def test_no_issues_when_files_exist(self, simple_model, tmp_path):
        """No issues reported when referenced files exist."""
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        os.makedirs(str(tmp_path), exist_ok=True)
        with open(os.path.join(str(tmp_path), "Dockerfile"), "w") as f:
            f.write("FROM python:3.11\nCOPY requirements.txt .\nRUN pip install -r requirements.txt\n")
        with open(os.path.join(str(tmp_path), "requirements.txt"), "w") as f:
            f.write("fastapi\n")
        with open(os.path.join(str(tmp_path), "app.py"), "w") as f:
            f.write("x = 1\n")

        issues = orchestrator._validate_phase1_output()
        assert len(issues) == 0

    def test_valid_python_passes(self, simple_model, tmp_path):
        """Valid Python files pass validation."""
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        os.makedirs(str(tmp_path), exist_ok=True)
        with open(os.path.join(str(tmp_path), "good.py"), "w") as f:
            f.write("def hello():\n    return 'world'\n")

        issues = orchestrator._validate_phase1_output()
        assert len(issues) == 0

    def test_phase1_issues_added_to_gap_tasks(self, simple_model, tmp_path):
        """Phase 1 validation issues are passed as extra gap tasks to Phase 2."""
        turn_counter = {"n": 0}

        class InspectingClient:
            """Client that captures the system prompt to verify tasks."""
            model = "mock-model"
            usage = UsageTracker("mock-model")
            captured_system = None

            def chat(self, system, messages, tools):
                turn_counter["n"] += 1
                if self.captured_system is None:
                    self.captured_system = system
                return {"stop_reason": "end_turn", "content": [
                    MockBlock("text", text="Done!"),
                ]}

        client = InspectingClient()
        orchestrator = LLMOrchestrator(
            llm_client=client,
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        # Write a file with syntax error
        os.makedirs(str(tmp_path), exist_ok=True)
        with open(os.path.join(str(tmp_path), "broken.py"), "w") as f:
            f.write("def f(\n    x =")

        orchestrator.run("Build an app")

        # The system prompt should contain the syntax error issue
        assert client.captured_system is not None
        assert "syntax error" in client.captured_system.lower() or "Syntax error" in client.captured_system


# ======================================================================
# Ruff / tsc validation tests
# ======================================================================


class TestRuffAndTscValidation:
    """Phase 3 static-analysis hooks. Both shell out; both must skip
    silently when the binary isn't installed, and cap output so the
    LLM feedback stays scoped."""

    def test_ruff_returns_empty_when_binary_missing(
        self, simple_model, tmp_path, monkeypatch
    ):
        """If ``ruff`` is not on PATH, the validator must say so LOUDLY.

        Regression for a live finding: ruff was only ever installed in CI,
        never in the hosted image, so this path silently returned [] for
        every hosted run — and the F821 "ships green, boots
        dead" blocker class was invisible. A missing binary now yields one
        visible validation note (a WARNING, never a blocker, so it can't
        trip the fix loop) and logs a warning exactly once per orchestrator.
        """
        import shutil as _shutil

        from besser.spec_driven_agent.pipeline.orchestrator import _classify_issue

        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        # Force ``shutil.which`` to act as if ruff is unavailable.
        monkeypatch.setattr(_shutil, "which", lambda name: None)
        issues = orchestrator._collect_ruff_issues()
        assert len(issues) == 1
        note = issues[0]
        assert "ruff is not installed" in note
        # The skipped-check wording the run report lists as "not verified".
        assert note.startswith("validation: ruff did not run (")
        # Deliberately NOT a "ruff:" line, so _classify_issue can't read a
        # rule code out of it and promote it: it must stay a warning.
        assert not note.startswith("ruff:")
        assert _classify_issue(note).severity == "warning"
        # Second call: same note, but the log warning fires only once.
        assert orchestrator._collect_ruff_issues() == issues
        assert orchestrator._warned_ruff_missing is True

    def test_ruff_captures_output_when_binary_present(
        self, simple_model, tmp_path, monkeypatch
    ):
        """When ``ruff`` is available and produces output, the validator
        prefixes each line with ``ruff:`` and caps at 20 entries."""
        import shutil as _shutil
        import subprocess

        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        monkeypatch.setattr(_shutil, "which", lambda name: "/fake/ruff")

        class FakeCompleted:
            stdout = (
                "app.py:1:1: F401 'os' imported but unused\n"
                "app.py:2:1: F841 Local variable 'x' is assigned to but never used\n"
            )
            stderr = ""
            returncode = 0

        monkeypatch.setattr(subprocess, "run", lambda *a, **kw: FakeCompleted())
        issues = orchestrator._collect_ruff_issues()
        assert len(issues) == 2
        assert all(i.startswith("ruff:") for i in issues)
        assert any("F401" in i for i in issues)

    def test_ruff_truncates_long_output(
        self, simple_model, tmp_path, monkeypatch
    ):
        import shutil as _shutil
        import subprocess

        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )
        monkeypatch.setattr(_shutil, "which", lambda name: "/fake/ruff")

        huge_stdout = "\n".join(
            f"f.py:{i}:1: F401 dummy" for i in range(1, 26)
        )

        class FakeCompleted:
            stdout = huge_stdout
            stderr = ""
            returncode = 0

        monkeypatch.setattr(subprocess, "run", lambda *a, **kw: FakeCompleted())
        issues = orchestrator._collect_ruff_issues()
        assert len(issues) == 21  # 20 lines + 1 truncation notice
        assert "truncated" in issues[-1]

    def test_ruff_handles_timeout(
        self, simple_model, tmp_path, monkeypatch
    ):
        import shutil as _shutil
        import subprocess

        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )
        monkeypatch.setattr(_shutil, "which", lambda name: "/fake/ruff")

        def _raise_timeout(*a, **kw):
            raise subprocess.TimeoutExpired(cmd="ruff", timeout=30)

        monkeypatch.setattr(subprocess, "run", _raise_timeout)
        # The timeout must not propagate — Phase 3 validation is advisory, not
        # a blocker. But it must not read as a clean workspace either: this
        # used to assert ``== []``, which is exactly what the Phase 3 verdict
        # renders as "0 blockers" when in fact nothing was checked.
        issues = orchestrator._collect_ruff_issues()
        assert len(issues) == 1
        assert "did not run" in issues[0] and "SKIPPED" in issues[0]
        from besser.spec_driven_agent.pipeline.orchestrator import _classify_issue
        assert _classify_issue(issues[0]).severity == "warning"

    def test_tsc_returns_empty_when_binary_missing(
        self, simple_model, tmp_path, monkeypatch
    ):
        import shutil as _shutil

        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )
        monkeypatch.setattr(_shutil, "which", lambda name: None)
        assert orchestrator._collect_tsc_issues() == []

    def test_tsc_returns_empty_without_tsconfig(
        self, simple_model, tmp_path, monkeypatch
    ):
        """Even when ``tsc`` is available, no tsconfig.json means no
        work to do — must not run tsc on an empty workspace."""
        import shutil as _shutil

        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )
        monkeypatch.setattr(_shutil, "which", lambda name: "/fake/tsc")
        assert orchestrator._collect_tsc_issues() == []

    def test_tsc_skips_node_modules(
        self, simple_model, tmp_path, monkeypatch
    ):
        """A tsconfig.json under node_modules must be ignored — tsc
        would otherwise take minutes and report third-party issues."""
        import shutil as _shutil
        from besser.spec_driven_agent.execution import sandbox as sandbox_mod

        # Create a node_modules tsconfig — should be skipped.
        nm_dir = tmp_path / "node_modules" / "some-pkg"
        nm_dir.mkdir(parents=True, exist_ok=True)
        (nm_dir / "tsconfig.json").write_text("{}")

        calls: list[tuple] = []

        class FakeCompleted:
            stdout = ""
            stderr = ""
            returncode = 0

        def _record(*args, **kwargs):
            calls.append((args, kwargs))
            return FakeCompleted()

        monkeypatch.setattr(_shutil, "which", lambda name: "/fake/tsc")
        monkeypatch.setattr(sandbox_mod, "run_confined", _record)

        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )
        orchestrator._collect_tsc_issues()
        # Invariant: tsc was never invoked because the only tsconfig is
        # under node_modules.
        assert calls == []

    def test_tsc_captures_errors(self, simple_model, tmp_path, monkeypatch):
        import shutil as _shutil
        from besser.spec_driven_agent.execution import sandbox as sandbox_mod

        # Valid tsconfig at the workspace root. node_modules must exist:
        # without it the collector treats tsc output as advisory, because
        # package imports cannot resolve on an uninstalled tree (see
        # test_validators_that_lie.py). This test is about the installed
        # case, where a TS2322 is a genuine blocker.
        (tmp_path / "tsconfig.json").write_text("{}")
        (tmp_path / "node_modules").mkdir()

        class FakeCompleted:
            stdout = (
                "src/app.tsx(12,5): error TS2322: Type 'string' is not "
                "assignable to type 'number'.\n"
                "src/other.ts(3,1): error TS2304: Cannot find name 'x'.\n"
            )
            stderr = ""
            returncode = 1

        monkeypatch.setattr(_shutil, "which", lambda name: "/fake/tsc")
        monkeypatch.setattr(sandbox_mod, "run_confined", lambda *a, **kw: FakeCompleted())

        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )
        orchestrator.enable_toolchain_validation = True
        issues = orchestrator._collect_tsc_issues()
        assert len(issues) == 2
        assert all(i.startswith("tsc ") for i in issues)
        assert any("TS2322" in i for i in issues)


# ======================================================================
# Phase 2 system prompt construction
# (gap_analyzer was removed — the LLM plans tasks itself from the user
# request + inventory + model. These tests pin the new contract.)
# ======================================================================


class TestPhase2SystemPrompt:

    @pytest.mark.parametrize("inspection", ["new_reads", "new_plans", "repeated_reads", "missing_reads", "only_new_reads"])
    def test_phase2_inspection_progress_is_novel_bounded_and_nudged_once(
        self, inspection, simple_model, tmp_path, monkeypatch,
    ):
        from besser.spec_driven_agent.state.checkpoint import load_checkpoint
        from besser.spec_driven_agent.pipeline import orchestrator as module

        for number in range(1, 31):
            (tmp_path / f"file{number}.py").write_text(f"value = {number}\n", encoding="utf-8")
        calls, reminders = [], set()

        class InspectingClient:
            model = "mock-model"
            usage = UsageTracker("mock-model")

            def chat(self, system, messages, tools):
                calls.append(len(calls) + 1)
                turn = calls[-1]
                for message in messages:
                    for item in message.get("content", []) if isinstance(message.get("content"), list) else []:
                        if isinstance(item, dict) and "tool calls without changing source" in item.get("text", ""):
                            reminders.add(item["text"])
                if inspection in {"new_reads", "new_plans"} and turn >= 13:
                    return {"stop_reason": "end_turn", "content": []}
                if inspection in {"new_reads", "new_plans"} and turn == 12:
                    name, args = "modify_file", {"path": "file1.py", "old_text": "value = 1", "new_text": "value = 99"}
                elif inspection == "new_plans":
                    name, args = "task_list", {"action": "add", "texts": [f"Implement specific behavior {turn}"]}
                else:
                    filename = "absent.py" if inspection == "missing_reads" else f"file{1 if inspection == 'repeated_reads' else turn}.py"
                    name, args = "read_file", {"path": filename}
                return {"stop_reason": "tool_use", "content": [MockBlock("tool_use", name=name, input=args, id=f"call{turn}")]}

        orch = LLMOrchestrator(llm_client=InspectingClient(), domain_model=simple_model,
                               output_dir=str(tmp_path), max_turns=30)
        monkeypatch.setattr(module, "analyze_gaps_via_llm", lambda **kw: None)
        monkeypatch.setattr(orch, "_deterministic_gap_tasks", lambda: [])
        monkeypatch.setattr(orch, "_validate_app", lambda: {"issues": [], "blocker_count": 0})
        monkeypatch.setattr(orch, "_build_system_prompt", lambda **kw: "Inspect then implement")
        monkeypatch.setattr(orch, "_maybe_compact", lambda messages, **kwargs: messages)
        monkeypatch.setattr(orch.executor, "open_tasks", lambda: [])
        orch._run_phase2("Set the supported behavior to 99.")

        if inspection in {"new_reads", "new_plans"}:
            assert len(calls) == 13 and orch._phase2_stop_reason == "completed"
            assert (tmp_path / "file1.py").read_text(encoding="utf-8") == "value = 99\n"
            assert not reminders, "eleven calls of new information are not stagnation"
        else:
            # 20 calls with nothing new trip the limit; the reminder goes out first and
            # the handoff follows one call later. New reads only reset the count.
            expected = {"repeated_reads": 22, "missing_reads": 21, "only_new_reads": 50}[inspection]
            assert len(calls) == expected and orch._phase2_stop_reason == "validation_required"
            assert "inspection handoff, not verification" in orch._phase2_inspection_handoff
            # "validation_required" is also what the end_turn blocker gate
            # sets, and the two are 96 and 75 runs of very different character
            # across the recorded runs. The trace has to be able to
            # tell them apart.
            assert orch._phase2_stop_detail.startswith("inspection handoff")
            checkpoint = load_checkpoint(str(tmp_path))
            assert checkpoint.turn == expected and checkpoint.messages[-1]["role"] == "user"
            assert len(reminders) == 1, "the model is shown the reminder before the handoff"

    def test_user_request_appears_verbatim(self, simple_model, tmp_path):
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )
        prompt = orchestrator._build_system_prompt(
            instructions="Build a FastAPI backend with JWT auth"
        )
        assert "Build a FastAPI backend with JWT auth" in prompt
        assert "User request" in prompt

    def test_scoped_issues_kept_separate_from_request(self, simple_model, tmp_path):
        """Phase 1 validator findings appear in their own section, not
        glued to the user's feature request."""
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )
        prompt = orchestrator._build_system_prompt(
            instructions="Add Stripe checkout",
            scoped_issues=["Dockerfile references missing requirements.txt"],
        )
        assert "Add Stripe checkout" in prompt
        assert "Dockerfile references missing requirements.txt" in prompt
        assert "Phase 1 validation" in prompt

    def test_no_scoped_issues_section_when_none(self, simple_model, tmp_path):
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )
        prompt = orchestrator._build_system_prompt(instructions="Build a backend")
        assert "Phase 1 validation" not in prompt
