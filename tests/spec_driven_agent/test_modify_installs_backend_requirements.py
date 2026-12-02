"""An edit run installs what the app's backend declares before its checks start the app.

A create run's backend packages are installed into the run's own sandbox home (the runbook
has the agent run ``pip install -r requirements.txt``). An edit run starts in a fresh one, so
a UI-only edit of an app that needs a package the scaffold lacks ended "never started (a
dependency it needs is missing)", although the base run had installed it. Where the install
cannot run, the runtime is "not checked", not an app that was never started.
"""
import json
import os
import subprocess
import sys

import pytest

from besser.spec_driven_agent.execution.sandbox import SandboxUnavailable
from besser.spec_driven_agent.pipeline import orchestrator as orchestrator_module
from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_record
from tests.spec_driven_agent.test_model_change import HOTEL, _domain, _orch, _summary

MISSING = {"boot": "missing_dependency", "error": "ModuleNotFoundError: No module named 'passlib'"}


def _seeded(tmp_path):
    backend = tmp_path / "backend"
    backend.mkdir()
    (backend / "main_api.py").write_text("app = None\n", encoding="utf-8")
    (backend / "sql_alchemy.py").write_text("", encoding="utf-8")
    (backend / "requirements.txt").write_text("fastapi\npasslib>=1.7\n", encoding="utf-8")
    (tmp_path / ".besser_recipe.json").write_text(
        json.dumps({"model": {"user_model": _summary(HOTEL)}}), encoding="utf-8")
    return backend


def _modify(tmp_path, monkeypatch, install, *, allow_shell=True):
    """Run an edit with every phase stubbed; ``install`` stands in for ``run_confined``."""
    orch = _orch(tmp_path, _domain(HOTEL))
    orch.allow_shell_tools = allow_shell
    order = []
    monkeypatch.setattr(orchestrator_module, "run_confined",
                        lambda argv, **kw: order.append(("install", argv, kw)) or install(argv, **kw))
    monkeypatch.setattr(orch, "_validate_phase1_output", lambda *a, **k: order.append(("checks",)) or [])
    for name in ("_run_phase3_validation", "_create_snapshot", "_remove_snapshot"):
        monkeypatch.setattr(orch, name, lambda *a, **k: [])
    monkeypatch.setattr(orch, "_run_phase2", lambda instr, extra_issues=None: None)
    monkeypatch.setattr(orch, "_save_recipe", lambda instr, elapsed: None)
    orch.modify("Make the order list easier to read")
    return orch, order


def _installed(argv, **kw):
    return subprocess.CompletedProcess(argv, 0, "", "")


def _never_booted(orch):
    orch._runtime_probe_facts = (orch._workspace_revision(), [dict(MISSING)])
    orch._validation_issues = []
    return orch.verification_gaps()


def test_an_edit_run_installs_the_backends_requirements_before_its_checks(tmp_path, monkeypatch):
    backend = _seeded(tmp_path)

    _, order = _modify(tmp_path, monkeypatch, _installed)

    assert [step[0] for step in order] == ["install", "checks"]
    _, argv, kw = order[0]
    assert argv == [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"]
    assert os.path.realpath(kw["cwd"]) == os.path.realpath(backend)
    assert kw["network"] is True and kw["workspace"] == str(tmp_path)
    assert kw["timeout"] == orchestrator_module._SCAFFOLD_INSTALL_TIMEOUT_SECONDS
    assert "ANTHROPIC_API_KEY" not in kw["env"]


@pytest.mark.parametrize("install, allow_shell", [
    (lambda argv, **kw: (_ for _ in ()).throw(SandboxUnavailable("bubblewrap (bwrap) is not installed")), True),
    (lambda argv, **kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(argv, 180)), True),
    (lambda argv, **kw: subprocess.CompletedProcess(argv, 1, "", "network unreachable"), True),
    (_installed, False),
])
def test_an_install_that_could_not_run_leaves_the_runtime_not_checked(tmp_path, monkeypatch, install, allow_shell):
    _seeded(tmp_path)
    orch, order = _modify(tmp_path, monkeypatch, install, allow_shell=allow_shell)
    assert len(order) == (2 if allow_shell else 1)

    gaps = _never_booted(orch)

    assert ("runtime", "its dependencies could not be installed", False) in gaps
    facts = run_record.RunFacts()
    facts.mode = "modify"
    facts.stop(stop_reason="completed", cancelled=False, cap_breach=False, timed_out=False,
               incomplete=False, blocker_count=0, cost=0.1, gaps=gaps)
    assert facts.outcome == "completed_unverified"
    assert facts.stop_message == ("The app was updated, but its runtime was not checked "
                                  "(its dependencies could not be installed).")


def test_a_dependency_missing_after_the_install_is_still_reported_missing(tmp_path, monkeypatch):
    """The manifest was installed and the app still lacks a module: the app's own defect."""
    _seeded(tmp_path)
    orch, _ = _modify(tmp_path, monkeypatch, _installed)

    assert ("runtime", "a dependency it needs is missing", False) in _never_booted(orch)
