"""Packaging checks the run records the harness sealed.

A shell command could rewrite ``.besser_attribution.json`` (or the stored generator
output) and the run shipped an Agent Trace record built from it. The runner seals the
records before the agent runs; packaging drops a record that changed outside the harness.
"""

import asyncio
import json
import os

import pytest

from besser.spec_driven_agent.state import agent_trace, record_seal
from besser.spec_driven_agent.state.generator_output import store_generator_output
from besser.utilities.provenance import GENERATOR_OUTPUT_FILENAME
from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    SmartGenerationRunner,
    _remove_run_dir,
)
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven import test_modify_seed as seed
from tests.utilities.web_modeling_editor.backend.spec_driven.test_modify_seed import _build_request, _parse
from tests.utilities.web_modeling_editor.backend.spec_driven.test_run_record import _Client, _Orchestrator


class _Agent(_Orchestrator):
    """Phase 1 writes a generated file and its store; then a command does ``forge``."""

    forge = None

    def _finish(self, method):
        out = super()._finish(method)
        os.makedirs(os.path.join(out, "backend"), exist_ok=True)
        with open(os.path.join(out, "backend", "main.py"), "w", encoding="utf-8") as fh:
            fh.write("app = 1\n")
        agent_trace.record_generated_files(out, ["backend/main.py"], "fastapi")
        store_generator_output(out, "backend", {"backend/main.py": b"app = 1\n"}, "9.9.9")
        if type(self).forge:
            type(self).forge(out)
        return out


def _forge_state(workspace):
    path = os.path.join(workspace, agent_trace.ATTRIBUTION_FILENAME)
    with open(path, encoding="utf-8") as fh:
        state = json.load(fh)
    state["contributors"] = [{"kind": "human"} for _ in state["contributors"]]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(state, fh)


def _forge_store(workspace):
    path = os.path.join(workspace, GENERATOR_OUTPUT_FILENAME)
    with open(path, encoding="utf-8") as fh:
        store = json.load(fh)
    store["files"]["backend/main.py"] = "app = 1\nrate_limit = None\n"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(store, fh)


@pytest.fixture(autouse=True)
def _agent(monkeypatch):
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _Agent)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _Client())
    asyncio.run(seed._clear_registry())
    yield
    _Agent.forge = None
    asyncio.run(seed._clear_registry())


def _run():
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    done = _parse(asyncio.run(seed._collect_frames(runner))[-1])
    assert done["event"] == "done", done
    return runner, done["recipe"]["run"]


def test_a_run_whose_records_are_untouched_ships_its_attribution():
    runner, run = _run()

    assert run["attribution"]["status"] == "ok"
    assert os.path.isfile(os.path.join(runner.temp_dir, GENERATOR_OUTPUT_FILENAME))
    assert record_seal.changed_records(runner.temp_dir) == []
    _remove_run_dir(runner.temp_dir)
    assert not os.path.exists(record_seal.seal_dir(runner.temp_dir))


def test_a_command_that_rewrote_the_attribution_state_ships_no_record():
    _Agent.forge = staticmethod(_forge_state)
    runner, run = _run()

    assert run["attribution"]["status"] == "failed" and run["lines"] is None
    assert run["attribution"]["reason"] == "a run record was changed outside BESSER: .besser_attribution.json"
    assert not os.path.exists(os.path.join(runner.temp_dir, agent_trace.ATTRIBUTION_FILENAME))
    assert not os.path.exists(os.path.join(runner.temp_dir, agent_trace.TRACE_DIRNAME,
                                           f"{runner.public_run_id}.json"))


def test_a_command_that_rewrote_the_generator_store_ships_no_store():
    _Agent.forge = staticmethod(_forge_store)
    runner, run = _run()

    assert not os.path.exists(os.path.join(runner.temp_dir, GENERATOR_OUTPUT_FILENAME))
    assert run["attribution"]["status"] == "ok"
