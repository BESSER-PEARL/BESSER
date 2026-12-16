"""A server no check can start is said in the run's headline, not left silent.

Only the FastAPI backends the probe drives are ever started. A run that built
another kind of server (a Django app, an Express API written from scratch) had
no runtime class at all, so its headline read exactly like a probed run's: an app
that crashes on boot ended "completed" with nothing saying its runtime was never
checked. Such a run now carries a ``runtime`` class with a fixed reason, marked
like a check that is off (no edit can give it evidence, so it never makes the run
"not verified"), and its ``stop_message`` says the runtime could not be checked.
"""

from __future__ import annotations

import pytest

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning.target import BACKEND, OTHER, WEB_APP, Target
from besser.spec_driven_agent.validation.issues import RUNTIME_NOT_CHECKABLE, RUNTIME_NOT_RUNNABLE
from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_record
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    build_verification_report,
    run_summary_markdown,
)
from tests.spec_driven_agent.test_not_verified_state import _Client, _stop

NOT_CHECKABLE = ("runtime", RUNTIME_NOT_CHECKABLE, True)


@pytest.fixture
def orch(simple_library_book_model, tmp_path):
    orchestrator = LLMOrchestrator(
        llm_client=_Client(), domain_model=simple_library_book_model,
        output_dir=str(tmp_path), enable_checkpointing=False, enable_tracing=False,
    )
    orchestrator._validation_issues = []
    return orchestrator


def _write(root, files: dict) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def test_a_generated_server_no_check_starts_gets_a_runtime_note(orch, tmp_path):
    _write(tmp_path, {"django/manage.py": "import sys\n", "django/library/views.py": "def index(request):\n    pass\n"})
    orch._generator_used = "generate_django"

    gaps = orch.verification_gaps()

    assert gaps == [NOT_CHECKABLE]
    facts = _stop(gaps)
    assert facts.outcome == "completed"  # no edit can settle it: never "not verified"
    assert facts.stop_message == f"The app was generated, but its runtime could not be checked: {RUNTIME_NOT_CHECKABLE}."
    section = run_record.run_section(facts, object(), provider="free", models=[], request_chars=0)
    summary = "\n".join(run_summary_markdown({"run": section}, build_verification_report({})))
    assert f"- Not checked: the app's runtime (`{RUNTIME_NOT_CHECKABLE}`)" in summary
    assert "Checks off on this server" not in summary


def test_a_backend_target_written_from_scratch_gets_the_note(orch, tmp_path):
    _write(tmp_path, {"server/package.json": '{"name": "api"}', "server/index.js": "require('express')\n"})
    orch.target = Target(kind=BACKEND, description="REST API", has_user_interface=False)
    assert NOT_CHECKABLE in orch.verification_gaps()


def test_a_program_no_check_runs_gets_a_note_worded_for_a_program(orch, tmp_path):
    _write(tmp_path, {"cli/main.py": "print('hi')\n"})
    orch.target = Target(kind=OTHER, description="Python CLI", has_user_interface=False)

    gaps = orch.verification_gaps()

    assert gaps == [("runtime", RUNTIME_NOT_RUNNABLE, True)]
    facts = _stop(gaps)
    assert facts.outcome == "completed"
    assert facts.stop_message == f"The app was generated, but its runtime could not be checked: {RUNTIME_NOT_RUNNABLE}."
    section = run_record.run_section(facts, object(), provider="free", models=[], request_chars=0)
    summary = "\n".join(run_summary_markdown({"run": section}, build_verification_report({})))
    assert f"- Not checked: the app's runtime (`{RUNTIME_NOT_RUNNABLE}`)" in summary
    assert "Checks off on this server" not in summary


def test_the_report_of_a_program_no_check_runs_is_worded_for_a_program():
    """A command-line tool has no API: the report neither counts API confirmations nor says no workflow ran."""
    gap = {"check": "runtime", "reason": RUNTIME_NOT_RUNNABLE, "configured_off": False, "kind_limit": True}
    recipe = {"requirements": [{"id": 1, "text": "Lists can be exported.", "status": "implemented",
                                "verification": "unverified"}],
              "run": {"mode": "generate", "workflows_run": 0, "not_verified": [gap]}}
    summary = "\n".join(run_summary_markdown(recipe, build_verification_report(recipe)))
    assert f"- Not checked: the app's runtime (`{RUNTIME_NOT_RUNNABLE}`)" in summary
    assert "API" not in summary and "Not run: no test workflow" not in summary
    assert "- Verification: 1 found in the code but not run, 1 not confirmed" in summary
    assert "Checks off on this server" not in summary


def test_a_server_no_check_starts_keeps_its_api_wording():
    gap = {"check": "runtime", "reason": RUNTIME_NOT_CHECKABLE, "configured_off": False, "kind_limit": True}
    recipe = {"requirements": [{"id": 1, "text": "Lists can be exported.", "status": "implemented",
                                "verification": "unverified"}],
              "run": {"mode": "generate", "workflows_run": 0, "not_verified": [gap]}}
    summary = "\n".join(run_summary_markdown(recipe, build_verification_report(recipe)))
    assert "confirmed by running the app's API" in summary
    assert "Not run: no test workflow" not in summary and "Checks off on this server" not in summary


def test_a_web_app_written_from_scratch_no_check_starts_gets_the_note(orch, tmp_path):
    _write(tmp_path, {"app.py": "from flask import Flask\napp = Flask(__name__)\n"})
    orch.target = Target(kind=WEB_APP, description="web app", has_user_interface=True)
    assert orch.verification_gaps() == [NOT_CHECKABLE]


def test_the_report_keeps_the_unrun_app_worded_for_what_no_check_can_start():
    """The report's one runtime line stays, with the reason of its kind: a command-line tool has no API."""
    recipe = {"requirements": [{"id": 1, "text": "Lists can be exported.", "status": "implemented"}],
              "run": {"not_verified": [{"check": "runtime", "reason": RUNTIME_NOT_RUNNABLE, "configured_off": True}]}}
    [runtime] = [item for item in build_verification_report(recipe).notVerified
                 if item.what == "runtime behaviour of the delivered app"]
    assert runtime.why.startswith(RUNTIME_NOT_RUNNABLE + ", so nothing here shows")
    assert "API" not in runtime.why
    del recipe["run"]
    [runtime] = [item for item in build_verification_report(recipe).notVerified
                 if item.what == "runtime behaviour of the delivered app"]
    assert runtime.why.startswith("no API workflow was run against it")


def test_no_backend_start_is_announced_when_there_is_none_to_start(orch, monkeypatch):
    steps = []
    monkeypatch.setattr(orch, "_report_round_step", steps.append)
    orch._phase3_sweep_running = True
    orch._runtime_probe_issues()
    assert not any("starting the app's backend" in step for step in steps)

    monkeypatch.setattr(orch, "_probeable_backends", lambda: ["backend"])
    monkeypatch.setattr("besser.spec_driven_agent.validation.constructibility.collect_constructibility_report",
                        lambda output_dir, model: {"issues": [], "backends": []})
    orch._runtime_probe_cache = None
    orch._runtime_probe_issues()
    assert any("starting the app's backend" in step for step in steps)


def test_a_backend_the_probe_drives_is_judged_by_the_probe(orch, monkeypatch):
    monkeypatch.setattr(orch, "_probeable_backends", lambda: ["web_app/backend"])
    orch._generator_used = "generate_web_app"
    assert all(gap[1] != RUNTIME_NOT_CHECKABLE for gap in orch.verification_gaps())
