"""Commands the agent runs get a non-interactive, low-noise environment.

SWE-agent and mini-SWE-agent set ``PAGER=cat``, ``GIT_PAGER=cat``,
``PIP_PROGRESS_BAR=off`` and ``TQDM_DISABLE=1`` for their agent's shell; none
was set by ``safe_subprocess_env``, so a ``git log`` could wait on a pager until
the command timed out, and progress bars filled the captured output. Colour is
turned off with ``NO_COLOR=1`` only: ``FORCE_COLOR=0`` turns colour ON in pytest
and rich (checked on the Mac: both print ANSI escapes into a pipe with it).
``CI`` is not set: it changes what a generated app's own tools do (Playwright
retries, CRA warnings as errors), and this environment also boots the app for
the probes.
"""

import os

import pytest

from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.execution import sandbox, shell_session
from besser.spec_driven_agent.execution.sandbox import SandboxedCommand, run_confined
from besser.spec_driven_agent.execution.shell_session import ShellSession
from besser.utilities.subprocess_env import safe_subprocess_env
from tests.spec_driven_agent.test_shell_session import bwrap_stand_in, fake_bwrap  # noqa: F401 (fixtures)

QUIET = {"PAGER": "cat", "GIT_PAGER": "cat", "TQDM_DISABLE": "1", "NO_COLOR": "1",
         "npm_config_progress": "false", "PIP_PROGRESS_BAR": "off"}

posix_only = pytest.mark.skipif(os.name == "nt", reason="printenv")
# BSD printenv takes one name.
PRINT_QUIET = "for name in " + " ".join(QUIET) + '; do printenv "$name"; done'


def test_the_quiet_variables_are_set(monkeypatch):
    monkeypatch.setattr(os, "environ", {"PATH": "/usr/bin"})

    env = safe_subprocess_env()

    assert {name: env.get(name) for name in QUIET} == QUIET
    assert "FORCE_COLOR" not in env and "CI" not in env


@posix_only
def test_they_reach_an_agent_command(tmp_path, monkeypatch):
    """The executor's run_command, with the plan unconfined as on macOS."""
    monkeypatch.setattr(shell_session, "sandboxed_command",
                        lambda argv, **_: SandboxedCommand(argv, False, "unconfined-platform"))
    executor = ToolExecutor(workspace=str(tmp_path), allow_shell=True)

    result = executor.execute_typed("run_command", {"command": PRINT_QUIET}).payload

    assert result["exit_code"] == 0, result
    assert result["stdout"].split() == list(QUIET.values())


@posix_only
def test_they_reach_a_command_in_the_sandbox_shell(tmp_path, fake_bwrap):  # noqa: F811
    """The run's persistent shell, its supervisor started as bwrap starts it."""
    session = ShellSession(str(tmp_path))
    try:
        result = session.run(PRINT_QUIET, working_dir=None, timeout=20)
    finally:
        session.close()

    assert fake_bwrap, "the command did not go through the sandbox plan"
    assert result.returncode == 0, result
    assert result.stdout.split() == list(QUIET.values())


@posix_only
def test_they_reach_a_confined_check(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox, "sandboxed_command",
                        lambda argv, **_: SandboxedCommand(argv, False, "unconfined-platform"))

    result = run_confined(["sh", "-c", PRINT_QUIET], workspace=str(tmp_path), cwd=str(tmp_path), timeout=30)

    assert result.stdout.split() == list(QUIET.values())
