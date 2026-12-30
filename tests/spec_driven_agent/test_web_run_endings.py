"""How a run on the web server ends: a resumed edit stays an edit, a run the watchdog stops is not
"cancelled", and an edit that fails before it changes a file delivers nothing.

The real runner, orchestrator, checks and packaging run; the model under the provider client is
scripted (``scripted_rig``).
"""

from __future__ import annotations

import json
import os
import shutil

import pytest

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UpstreamLLMError
from besser.utilities.web_modeling_editor.backend.settings import get_settings
from tests.spec_driven_agent.scripted_rig import KillAt, Killed, ScriptedAgent, run_through_runner
from tests.spec_driven_agent.test_fault_arm import runtime  # noqa: F401 (a fixture)
from tests.spec_driven_agent.test_scripted_loop_structure import TASKS, shelf_script

BASE, EDIT = "a" * 32, "b" * 32
MESSAGE = "Add a note about opening hours to the README."
NOTE = ("write_file", {"path": "NOTES.md", "content": "Open from 9 to 5.\n"})
OPEN_ITEM = {"id": "oi-0123456789ab", "kind": "check", "state": "open", "what": "The stats page was never opened.",
             "first_seen_run": "run-1", "last_seen_run": "run-1"}


@pytest.fixture
def base(runtime, monkeypatch):  # noqa: F811
    """A finished app, whose recipe still has one open item."""
    agent = ScriptedAgent("", shelf_script(), TASKS)
    run = run_through_runner(monkeypatch, runtime, agent, run_id=BASE)
    assert run.done["outcome"] == "completed"
    recipe = os.path.join(agent.orchestrator.output_dir, ".besser_recipe.json")
    with open(recipe, encoding="utf-8") as handle:
        data = json.load(handle)
    with open(recipe, "w", encoding="utf-8") as handle:
        json.dump({**data, "open_items": [OPEN_ITEM]}, handle)
    return agent.orchestrator.output_dir


def _edit(monkeypatch, runtime, calls, transport=None, **options):  # noqa: F811
    agent = ScriptedAgent("", calls, [])
    return agent, run_through_runner(monkeypatch, runtime, agent, transport and transport(agent),
                                     edit=(BASE, MESSAGE), **options)


def _codes(run) -> list[str]:
    return [frame["code"] for frame in run.frames if frame.get("event") == "error"]


def test_a_resumed_edit_is_still_an_edit_of_its_app(runtime, monkeypatch, base, tmp_path):  # noqa: F811
    kept = {}

    def killed(agent):
        def at_kill():
            kept["dir"] = agent.orchestrator.output_dir
            shutil.copytree(kept["dir"], tmp_path / "at-kill", symlinks=True)
        return KillAt(agent, at=2, on_kill=at_kill)

    with pytest.raises(Killed):
        _edit(monkeypatch, runtime, [NOTE], killed, run_id=EDIT)
    shutil.rmtree(kept["dir"], ignore_errors=True)
    shutil.copytree(tmp_path / "at-kill", kept["dir"], symlinks=True)

    _agent, run = _edit(monkeypatch, runtime, [], resume_run_id=EDIT)

    assert run.done is not None, run.frames
    assert run.record["mode"] == "modify" and run.record["mode_reason"] == "resumed"
    assert run.record["base_run_id"]
    assert OPEN_ITEM["id"] in [item["id"] for item in run.done["recipe"]["open_items"]]


def _past_the_cap(monkeypatch, phase: str):
    """A step of ``phase`` that ignores the run's deadline, until the watchdog stops the run."""
    real = getattr(LLMOrchestrator, phase)

    def held(self, *args, **kwargs):
        self.max_runtime_seconds = -10
        assert self.deadline._cancelled.wait(20)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(get_settings(), "llm_watchdog_grace_seconds", 1)
    monkeypatch.setattr(LLMOrchestrator, phase, held)


@pytest.mark.parametrize("phase", ["_run_phase2", "_run_phase3_validation"])
def test_a_run_the_watchdog_stops_reached_its_time_limit(runtime, monkeypatch, base, phase):  # noqa: F811
    _past_the_cap(monkeypatch, phase)

    _agent, run = _edit(monkeypatch, runtime, [NOTE])

    assert run.done["cancelled"] is False and run.done["incomplete"] is True
    assert run.record["stopped_by"] == "time limit" and run.done["outcome"] == "budget_stop"
    assert "time cap" in run.done["incompleteReason"] or "runtime cap" in run.done["incompleteReason"]
    # It checked nothing to the end, so what the base left open is still open.
    assert run.done["recipe"]["open_items"] == [OPEN_ITEM]


@pytest.mark.parametrize("error, code", [(UpstreamLLMError("overloaded"), "UPSTREAM_LLM"),
                                         (KeyError("seed"), "INTERNAL")])
def test_an_edit_that_fails_before_it_changes_a_file_is_a_failed_run(
        runtime, monkeypatch, base, error, code):  # noqa: F811
    def fails(self, instructions):
        raise error

    monkeypatch.setattr(LLMOrchestrator, "modify", fails)
    _agent, run = _edit(monkeypatch, runtime, [])

    assert run.done is None and _codes(run) == [code]
    assert os.path.isfile(os.path.join(base, "backend", "main_api.py"))  # still there to edit


def test_an_edit_that_fails_after_a_change_keeps_it(runtime, monkeypatch, base):  # noqa: F811
    def fails(self, instructions):
        with open(os.path.join(self.output_dir, "NOTES.md"), "w", encoding="utf-8") as handle:
            handle.write("Open from 9 to 5.\n")
        raise UpstreamLLMError("overloaded")

    monkeypatch.setattr(LLMOrchestrator, "modify", fails)
    _agent, run = _edit(monkeypatch, runtime, [])

    assert run.done is not None and run.done["incomplete"] is True
