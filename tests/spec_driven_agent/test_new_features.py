"""Tests for new orchestrator features: parallel execution, snapshot/rollback, fix_error, modules."""

import os
import time

import pytest

from besser.BUML.metamodel.structural import (
    Class, DomainModel, PrimitiveDataType, Property,
)
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator, _SNAPSHOT_DIR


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
# Parallel tool execution tests
# ======================================================================

class TestParallelExecution:

    def test_parallel_execution_multiple_tools(self, simple_model, tmp_path):
        """Multiple tool calls in one turn are executed in parallel."""
        turn_counter = {"n": 0}

        class ParallelClient:
            model = "mock-model"
            usage = UsageTracker("mock-model")

            def chat(self, system, messages, tools):
                turn_counter["n"] += 1
                if turn_counter["n"] == 1:
                    # Return multiple tool calls in one response
                    return {"stop_reason": "tool_use", "content": [
                        MockBlock("tool_use", name="write_file", input={
                            "path": "file1.py", "content": "x = 1",
                        }, id="c1"),
                        MockBlock("tool_use", name="write_file", input={
                            "path": "file2.py", "content": "y = 2",
                        }, id="c2"),
                        MockBlock("tool_use", name="write_file", input={
                            "path": "file3.py", "content": "z = 3",
                        }, id="c3"),
                    ]}
                return {"stop_reason": "end_turn", "content": [
                    MockBlock("text", text="Done!"),
                ]}

        orchestrator = LLMOrchestrator(
            llm_client=ParallelClient(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        orchestrator.run("Build an app")

        # All three files should be created
        assert os.path.isfile(os.path.join(str(tmp_path), "file1.py"))
        assert os.path.isfile(os.path.join(str(tmp_path), "file2.py"))
        assert os.path.isfile(os.path.join(str(tmp_path), "file3.py"))

        # Tool calls should be logged
        phase2_calls = [tc for tc in orchestrator.tool_calls_log if tc["turn"] > 0]
        write_calls = [tc for tc in phase2_calls if tc["tool"] == "write_file"]
        assert len(write_calls) == 3

    def test_parallel_execution_results_ordered(self, simple_model, tmp_path):
        """Results from parallel execution are returned in block order."""
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        blocks = [
            MockBlock("tool_use", name="write_file", input={
                "path": "a.py", "content": "a = 1",
            }, id="id_a"),
            MockBlock("tool_use", name="write_file", input={
                "path": "b.py", "content": "b = 2",
            }, id="id_b"),
        ]

        results = orchestrator._execute_tool_blocks(blocks, turn=0)
        assert len(results) == 2
        assert results[0]["tool_use_id"] == "id_a"
        assert results[1]["tool_use_id"] == "id_b"

    def test_single_tool_not_parallelized(self, simple_model, tmp_path):
        """A single tool call is executed directly (no thread pool)."""
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        blocks = [
            MockBlock("tool_use", name="write_file", input={
                "path": "solo.py", "content": "solo = 1",
            }, id="id_solo"),
        ]

        results = orchestrator._execute_tool_blocks(blocks, turn=0)
        assert len(results) == 1
        assert results[0]["tool_use_id"] == "id_solo"
        assert os.path.isfile(os.path.join(str(tmp_path), "solo.py"))

    def test_empty_tool_blocks(self, simple_model, tmp_path):
        """Empty tool blocks returns empty list."""
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )
        results = orchestrator._execute_tool_blocks([], turn=0)
        assert results == []

    def test_parallel_execution_handles_failure(self, simple_model, tmp_path):
        """If one tool fails in parallel, others still succeed."""
        turn_counter = {"n": 0}

        class ParallelWithErrorClient:
            model = "mock-model"
            usage = UsageTracker("mock-model")

            def chat(self, system, messages, tools):
                turn_counter["n"] += 1
                if turn_counter["n"] == 1:
                    return {"stop_reason": "tool_use", "content": [
                        MockBlock("tool_use", name="write_file", input={
                            "path": "good.py", "content": "x = 1",
                        }, id="c1"),
                        MockBlock("tool_use", name="read_file", input={
                            "path": "nonexistent.py",
                        }, id="c2"),
                    ]}
                return {"stop_reason": "end_turn", "content": [
                    MockBlock("text", text="Done!"),
                ]}

        orchestrator = LLMOrchestrator(
            llm_client=ParallelWithErrorClient(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        orchestrator.run("Build an app")

        # The good file should be created despite the read error
        assert os.path.isfile(os.path.join(str(tmp_path), "good.py"))


# ======================================================================
# Snapshot / Rollback tests
# ======================================================================

class TestSnapshotRollback:

    def test_snapshot_created_when_generator_used(self, simple_model, tmp_path):
        """Snapshot is created after Phase 1 when a generator is used."""
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        # Write a file to simulate generator output
        os.makedirs(str(tmp_path), exist_ok=True)
        with open(os.path.join(str(tmp_path), "app.py"), "w") as f:
            f.write("x = 1\n")

        orchestrator._generator_used = "generate_fastapi_backend"
        orchestrator._create_snapshot()

        snapshot_path = os.path.join(str(tmp_path), _SNAPSHOT_DIR)
        assert os.path.isdir(snapshot_path)
        assert os.path.isfile(os.path.join(snapshot_path, "app.py"))

    def test_restore_snapshot(self, simple_model, tmp_path):
        """Restore replaces output directory contents with snapshot."""
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        # Phase 1: write original file
        os.makedirs(str(tmp_path), exist_ok=True)
        original_path = os.path.join(str(tmp_path), "app.py")
        with open(original_path, "w") as f:
            f.write("original = True\n")

        # Create snapshot
        orchestrator._generator_used = "generate_fastapi_backend"
        orchestrator._create_snapshot()

        # Phase 2: modify file
        with open(original_path, "w") as f:
            f.write("modified = True\n")

        # Add a new file that Phase 2 created
        with open(os.path.join(str(tmp_path), "new_file.py"), "w") as f:
            f.write("extra = True\n")

        # Restore
        orchestrator._restore_snapshot()

        # Original content should be restored
        with open(original_path) as f:
            assert f.read() == "original = True\n"

        # New file should be removed
        assert not os.path.isfile(os.path.join(str(tmp_path), "new_file.py"))

    def test_restore_no_snapshot(self, simple_model, tmp_path, caplog):
        """Restoring when no snapshot exists logs a warning."""
        import logging
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        with caplog.at_level(logging.WARNING, logger="besser.spec_driven_agent.pipeline.orchestrator"):
            orchestrator._restore_snapshot()
        assert any("No snapshot" in r.message for r in caplog.records)

    def test_snapshot_cleaned_up_after_run(self, simple_model, tmp_path):
        """Snapshot directory is removed after a successful run."""
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )
        orchestrator.run("Build an app")

        snapshot_path = os.path.join(str(tmp_path), _SNAPSHOT_DIR)
        assert not os.path.isdir(snapshot_path)

    def test_snapshot_with_subdirectories(self, simple_model, tmp_path):
        """Snapshot preserves subdirectory structure."""
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        # Create nested structure
        os.makedirs(os.path.join(str(tmp_path), "src", "models"), exist_ok=True)
        with open(os.path.join(str(tmp_path), "src", "models", "user.py"), "w") as f:
            f.write("class User: pass\n")
        with open(os.path.join(str(tmp_path), "main.py"), "w") as f:
            f.write("from src.models.user import User\n")

        orchestrator._generator_used = "generate_fastapi_backend"
        orchestrator._create_snapshot()

        snapshot_path = os.path.join(str(tmp_path), _SNAPSHOT_DIR)
        assert os.path.isfile(os.path.join(snapshot_path, "src", "models", "user.py"))
        assert os.path.isfile(os.path.join(snapshot_path, "main.py"))


# ======================================================================
# fix_error tests
# ======================================================================

class TestFixError:

    def test_fix_error_basic(self, simple_model, tmp_path):
        """fix_error sends error to LLM and returns output dir."""
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        result = orchestrator.fix_error("ImportError: No module named 'auth'")
        assert isinstance(result, str)  # returns explanation

    def test_fix_error_empty_raises(self, simple_model, tmp_path):
        """fix_error raises ValueError on empty message."""
        orchestrator = LLMOrchestrator(
            llm_client=_make_end_turn_client(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        with pytest.raises(ValueError, match="empty"):
            orchestrator.fix_error("")

        with pytest.raises(ValueError, match="empty"):
            orchestrator.fix_error("   ")

    def test_fix_error_with_tool_calls(self, simple_model, tmp_path):
        """fix_error executes tool calls from LLM response."""
        turn_counter = {"n": 0}

        class FixClient:
            model = "mock-model"
            usage = UsageTracker("mock-model")

            def chat(self, system, messages, tools):
                turn_counter["n"] += 1
                if turn_counter["n"] == 1:
                    return {"stop_reason": "tool_use", "content": [
                        MockBlock("tool_use", name="write_file", input={
                            "path": "auth.py", "content": "# Auth module\n",
                        }, id="fix1"),
                    ]}
                return {"stop_reason": "end_turn", "content": [
                    MockBlock("text", text="Fixed!"),
                ]}

        orchestrator = LLMOrchestrator(
            llm_client=FixClient(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        orchestrator.fix_error("ImportError: No module named 'auth'")
        assert os.path.isfile(os.path.join(str(tmp_path), "auth.py"))

    def test_fix_error_respects_timeout(self, simple_model, tmp_path):
        """fix_error stops if runtime timeout is exceeded."""
        turn_counter = {"n": 0}

        class SlowFixClient:
            model = "mock-model"
            usage = UsageTracker("mock-model")

            def chat(self, system, messages, tools):
                turn_counter["n"] += 1
                time.sleep(0.2)
                return {"stop_reason": "tool_use", "content": [
                    MockBlock("tool_use", name="list_files", input={}, id=f"f{turn_counter['n']}"),
                ]}

        orchestrator = LLMOrchestrator(
            llm_client=SlowFixClient(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
            max_runtime_seconds=1,
        )

        orchestrator.fix_error("Some error")
        # Should stop before exhausting all 10 fix turns due to timeout
        assert orchestrator.total_turns <= 10

    def test_fix_error_limited_to_10_turns(self, simple_model, tmp_path):
        """fix_error is limited to 10 turns."""
        turn_counter = {"n": 0}

        class InfiniteFixClient:
            model = "mock-model"
            usage = UsageTracker("mock-model")

            def chat(self, system, messages, tools):
                turn_counter["n"] += 1
                return {"stop_reason": "tool_use", "content": [
                    MockBlock("tool_use", name="list_files", input={}, id=f"f{turn_counter['n']}"),
                ]}

        orchestrator = LLMOrchestrator(
            llm_client=InfiniteFixClient(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
            max_runtime_seconds=600,
        )

        orchestrator.fix_error("Some error")
        assert orchestrator.total_turns <= 10


class _ScriptedFixClient:
    """Replays ``replies`` (then end_turn) and records the cost before each call."""
    model = "mock-model"

    def __init__(self, replies=(), cost_per_call=0.0, spent=0.0):
        self.usage = UsageTracker("mock-model")
        self.usage.seed_cost(spent)
        self.replies = list(replies)
        self.cost_per_call = cost_per_call
        self.cost_before_calls: list[float] = []

    def chat(self, system, messages, tools):
        self.cost_before_calls.append(self.usage.estimated_cost)
        self.usage.seed_cost(self.cost_per_call)
        if self.replies:
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        return {"stop_reason": "end_turn", "content": [MockBlock("text", text="Fixed the import.")]}


def _list_files_reply(n):
    return {"stop_reason": "tool_use", "content": [
        MockBlock("tool_use", name="list_files", input={}, id=f"f{n}")]}


class TestFixErrorBudgets:
    """The fix cycle is billable: it honours the cost cap, its own runtime
    window and cancellation, and says truthfully why it stopped."""

    ERROR = "ImportError: No module named 'auth'"

    def _orchestrator(self, simple_model, tmp_path, client, **kwargs):
        kwargs.setdefault("max_cost_usd", 1.0)
        kwargs.setdefault("max_runtime_seconds", 1200)
        return LLMOrchestrator(
            llm_client=client, domain_model=simple_model, output_dir=str(tmp_path),
            enable_tracing=False, enable_checkpointing=False, **kwargs,
        )

    def test_fix_cycle_gets_its_own_runtime_window(self, simple_model, tmp_path):
        client = _ScriptedFixClient()
        orchestrator = self._orchestrator(simple_model, tmp_path, client)
        # generate() started 25 minutes ago, past the 20-minute runtime cap.
        orchestrator._start_time = time.monotonic() - 25 * 60

        result = orchestrator.fix_error(self.ERROR)

        assert len(client.cost_before_calls) == 1
        assert result == "Fixed the import."
        assert orchestrator._time_left() > 1100

    def test_fix_cycle_tries_again_after_an_earlier_quota_failure(self, simple_model, tmp_path):
        """The quota can be topped up between generate() and a fix request on the same orchestrator."""
        client = _ScriptedFixClient()
        orchestrator = self._orchestrator(simple_model, tmp_path, client)
        orchestrator._phase2_quota_exhausted = True   # what generate() left when its Phase 2 hit the quota

        result = orchestrator.fix_error(self.ERROR)

        assert len(client.cost_before_calls) == 1
        assert result == "Fixed the import."

    def test_fix_cycle_makes_no_call_when_cost_cap_is_spent(self, simple_model, tmp_path):
        client = _ScriptedFixClient(spent=1.0)
        orchestrator = self._orchestrator(simple_model, tmp_path, client)

        result = orchestrator.fix_error(self.ERROR)

        assert client.cost_before_calls == []
        assert "cost cap" in result and "no change was made" in result

    def test_fix_cycle_stops_when_cost_cap_is_reached_midway(self, simple_model, tmp_path):
        client = _ScriptedFixClient([_list_files_reply(n) for n in range(10)], cost_per_call=0.4)
        orchestrator = self._orchestrator(simple_model, tmp_path, client)

        result = orchestrator.fix_error(self.ERROR)

        # Calls start at $0.00, $0.40, $0.80; at $1.20 the cap is spent.
        assert [round(c, 2) for c in client.cost_before_calls] == [0.0, 0.4, 0.8]
        assert "cost cap" in result and "after 3 turn(s)" in result

    def test_fix_cycle_honours_cancellation(self, simple_model, tmp_path):
        client = _ScriptedFixClient()
        orchestrator = self._orchestrator(simple_model, tmp_path, client, should_continue=lambda: False)

        result = orchestrator.fix_error(self.ERROR)

        assert client.cost_before_calls == []
        assert "cancelled" in result

    def test_invalid_api_key_propagates(self, simple_model, tmp_path):
        from besser.spec_driven_agent.errors import InvalidApiKeyError
        client = _ScriptedFixClient([InvalidApiKeyError("bad key")])
        orchestrator = self._orchestrator(simple_model, tmp_path, client)

        with pytest.raises(InvalidApiKeyError):
            orchestrator.fix_error(self.ERROR)

    def test_api_failure_is_reported(self, simple_model, tmp_path):
        client = _ScriptedFixClient([RuntimeError("upstream 503")])
        orchestrator = self._orchestrator(simple_model, tmp_path, client)

        result = orchestrator.fix_error(self.ERROR)

        assert "LLM call failed" in result and "upstream 503" in result

    @pytest.mark.parametrize("stop_reason, expected", [
        ("max_tokens", "output token limit"),
        ("length", "output token limit"),
        ("refusal", "declined"),
    ])
    def test_truncation_and_refusal_are_reported(self, simple_model, tmp_path, stop_reason, expected):
        client = _ScriptedFixClient([{"stop_reason": stop_reason, "content": []}])
        orchestrator = self._orchestrator(simple_model, tmp_path, client)

        result = orchestrator.fix_error(self.ERROR)

        assert expected in result
        assert "completed" not in result

    def test_one_large_fix_reply_cannot_exceed_its_call_budget(self, simple_model, tmp_path):
        calls = [_list_files_reply(i)["content"][0] for i in range(45)]
        client = _ScriptedFixClient([{"stop_reason": "tool_use", "content": calls}])
        orch = self._orchestrator(simple_model, tmp_path, client)
        result = orch.fix_error(self.ERROR)
        assert orch._tool_calls_executed() == 40
        assert len(client.cost_before_calls) == 1
        assert "tool-call budget" in result

    def test_turn_limit_is_reported(self, simple_model, tmp_path):
        client = _ScriptedFixClient([_list_files_reply(n) for n in range(20)])
        orchestrator = self._orchestrator(simple_model, tmp_path, client)

        result = orchestrator.fix_error(self.ERROR)

        assert len(client.cost_before_calls) == 10
        assert "10-turn limit" in result


# ======================================================================
# Standalone module tests (prompt_builder)
# (gap_analyzer was deleted — the LLM plans its own tasks from the
# user request + inventory + model JSON; no keyword regex needed.)
# ======================================================================


class TestPromptBuilderModule:

    def test_build_system_prompt(self, simple_model):
        """build_system_prompt embeds the model and the user request."""
        from besser.spec_driven_agent.agent.prompt_builder import build_system_prompt
        prompt = build_system_prompt(
            domain_model=simple_model,
            gui_model=None,
            agent_model=None,
            inventory="",
            instructions="Add auth and write a README",
            max_turns=50,
        )
        assert "User" in prompt
        assert "Add auth and write a README" in prompt
        assert "Domain Model" in prompt
        assert "User request" in prompt

    def test_build_system_prompt_with_inventory(self, simple_model):
        from besser.spec_driven_agent.agent.prompt_builder import build_system_prompt
        prompt = build_system_prompt(
            domain_model=simple_model,
            gui_model=None,
            agent_model=None,
            inventory="Generator produced 5 files",
            instructions="Build a backend",
            max_turns=50,
        )
        assert "Generator produced 5 files" in prompt
        assert "What was already generated" in prompt

    def test_build_system_prompt_no_inventory(self, simple_model):
        from besser.spec_driven_agent.agent.prompt_builder import build_system_prompt
        prompt = build_system_prompt(
            domain_model=simple_model,
            gui_model=None,
            agent_model=None,
            inventory="",
            instructions="Build a backend",
            max_turns=50,
        )
        assert "What was already generated" not in prompt

    def test_scoped_issues_appear_separately_from_user_request(self, simple_model):
        """Validator-detected issues must be presented as bugs to fix, not
        merged into the user's feature request."""
        from besser.spec_driven_agent.agent.prompt_builder import build_system_prompt
        prompt = build_system_prompt(
            domain_model=simple_model,
            gui_model=None,
            agent_model=None,
            inventory="",
            instructions="Add Stripe checkout",
            scoped_issues=["Syntax error in main.py line 12"],
            max_turns=50,
        )
        # Both surfaces are present in their dedicated sections.
        assert "Add Stripe checkout" in prompt
        assert "Syntax error in main.py line 12" in prompt
        assert "Phase 1 validation" in prompt

    def test_build_inventory(self, simple_model, tmp_path):
        """build_inventory lists files and model info."""
        from besser.spec_driven_agent.agent.prompt_builder import build_inventory
        os.makedirs(str(tmp_path), exist_ok=True)
        with open(os.path.join(str(tmp_path), "main_api.py"), "w") as f:
            f.write("from fastapi import FastAPI\napp = FastAPI()\n")

        inv = build_inventory(str(tmp_path), simple_model, "generate_fastapi_backend")
        assert "main_api.py" in inv
        assert "User" in inv
        assert "generate_fastapi_backend" in inv


# ======================================================================
# Phase 3 rollback integration test
# ======================================================================

class TestPhase3Rollback:

    def test_rollback_when_fixes_worse(self, simple_model, tmp_path):
        """Phase 3 rolls back if LLM fixes introduce more errors."""
        turn_counter = {"n": 0}

        class BreakingFixClient:
            model = "mock-model"
            usage = UsageTracker("mock-model")

            def chat(self, system, messages, tools):
                turn_counter["n"] += 1
                if "validation" in str(messages).lower() or "fix" in str(system).lower():
                    # When asked to fix, introduce more syntax errors
                    return {"stop_reason": "tool_use", "content": [
                        MockBlock("tool_use", name="write_file", input={
                            "path": "extra_broken.py",
                            "content": "def broken(\n    x =",
                        }, id=f"fix{turn_counter['n']}"),
                    ]}
                return {"stop_reason": "end_turn", "content": [
                    MockBlock("text", text="Done!"),
                ]}

        orchestrator = LLMOrchestrator(
            llm_client=BreakingFixClient(),
            domain_model=simple_model,
            output_dir=str(tmp_path),
        )

        # Create initial state with one syntax error
        os.makedirs(str(tmp_path), exist_ok=True)
        with open(os.path.join(str(tmp_path), "broken.py"), "w") as f:
            f.write("def f(\n    x =")
        with open(os.path.join(str(tmp_path), "good.py"), "w") as f:
            f.write("x = 1\n")

        # Create snapshot so rollback is possible
        orchestrator._generator_used = "generate_fastapi_backend"
        orchestrator._create_snapshot()

        # Run Phase 3 -- the LLM will make things worse
        orchestrator._run_phase3_validation()

        # After rollback, extra_broken.py should not exist
        # (it was created by the "fix" but rolled back)
        assert not os.path.isfile(os.path.join(str(tmp_path), "extra_broken.py"))
        # The original good.py should still exist
        assert os.path.isfile(os.path.join(str(tmp_path), "good.py"))
