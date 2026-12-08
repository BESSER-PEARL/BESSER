"""Adversarial isolation cases A1-A5, through the model's own path (S20).

A run's model can put anything into ``run_command`` or into a package it installs. Each
case below does one hostile thing in run A and checks two things:

* contained: while (or right after) it happens, a second run B starts its own shell
  session and runs a command, and the worker still starts a process;
* typed: it ends in a named failure that the run sees: an errno, a signal in the
  command's exit status, or a refused connection.

====  =================  ==========================================================
A1    fork bomb          run A's forks fail with EAGAIN at a ceiling of its own
A2    allocation         the kernel's OOM killer kills run A's allocator: SIGKILL, exit 137
A3    disk               a 20 GiB write stops at the 1 GiB file limit: SIGXFSZ, exit 153
A4    install network    an npm ``postinstall`` and an sdist build that run A installs
                         cannot connect to the worker's loopback or the worker's address
A5    loopback           run A's own command cannot connect to them either
====  =================  ==========================================================

A1 failed before the sandbox had a process limit of its own (S51 image, 4 December 2026):
the bomb took the container's whole ``pids_limit``, which the worker and every run share,
so run B's bwrap could not start (EAGAIN). ``RLIMIT_NPROC`` cannot bound it while the
sandbox's user is the worker's root: the kernel exempts root (``harness-baselines/
linux-verify-nonpriv/s20_nproc_probe.sh``). The limit is the pid_max of the sandbox's own
PID namespace (``sandbox.SANDBOX_PID_MAX``, Linux 6.14+; ``s20_pidmax_probe.sh``), with
/proc/sys read-only so the run cannot raise it. Closing the bombing run's session also
frees its pids (the second A1 case).

Opt-in (``BESSER_TEST_ADVERSARIAL=1``), Linux with bubblewrap and pasta only: A1 and A2
are a real fork bomb and a real unbounded allocation. A2 also needs a container memory
limit (cgroup ``memory.max``), so the allocation stops in the container and not on the
host. The non-privileged verification image runs this file (S51 image,
``harness-baselines/linux-verify-nonpriv/run.sh`` step ``x``).
"""

import os
import shutil
import signal
import sys
import time

import pytest

from besser.spec_driven_agent.agent import tool_executor as te
from besser.spec_driven_agent.execution import process as process_mod
from besser.spec_driven_agent.execution import sandbox as sandbox_mod
from besser.spec_driven_agent.execution.process import run_bounded
from besser.spec_driven_agent.execution.sandbox import (
    SANDBOX_POLICY_ENV,
    SHELL_NETWORK_ENV,
    sandbox_selftest_error,
)
from tests.spec_driven_agent.test_install_private_network import (
    _npm_package,
    _outcome,
    _probe_source,
    _sdist_backend,
    worker,  # noqa: F401  (fixture)
)


def _problem() -> str | None:
    if os.environ.get("BESSER_TEST_ADVERSARIAL") != "1":
        return "opt-in: set BESSER_TEST_ADVERSARIAL=1 (real fork bomb and allocation)"
    if not sys.platform.startswith("linux"):
        return "not Linux"
    problem = sandbox_selftest_error()
    if problem:
        return problem
    ok, detail = sandbox_mod._network_selftest(shutil.which("bwrap"))
    return None if ok else detail


_PROBLEM = _problem()
# A4 and A5 connect to the worker's own address from this process.
pytestmark = [pytest.mark.skipif(_PROBLEM is not None, reason=f"not run here: {_PROBLEM}"),
              pytest.mark.live_network]


@pytest.fixture(autouse=True)
def _production_settings(monkeypatch):
    # docker-compose.prod.yml: sandbox mandatory, each session on its own network.
    monkeypatch.setenv(SANDBOX_POLICY_ENV, "auto")
    monkeypatch.setenv(SHELL_NETWORK_ENV, "private")


def _executor(tmp_path, name):
    workspace = tmp_path / "runs" / name
    workspace.mkdir(parents=True)
    return te.ToolExecutor(workspace=str(workspace), allow_shell=True)


@pytest.fixture
def run_a(tmp_path):
    executor = _executor(tmp_path, "besser_spec_attacker")
    yield executor
    executor.close()


def _sh(executor, command, timeout=None):
    return executor._run_command({"command": command, "timeout": timeout})


def _assert_contained(tmp_path, name):
    """A new run B starts its session and runs a command; the worker still spawns."""
    run_b = _executor(tmp_path, name)
    try:
        result = _sh(run_b, "echo run-b-ok")
    finally:
        run_b.close()
    assert result.get("success") and "run-b-ok" in result.get("stdout", ""), result
    assert run_bounded(["true"], timeout=30).returncode == 0, "the worker cannot start a process"


def _wait_for(path, seconds):
    deadline = time.monotonic() + seconds
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.2)
    return path.exists()


# --------------------------------------------------------------------------- #
# A1 fork bomb
# --------------------------------------------------------------------------- #
# Every process forks until a fork fails, then holds its slot for HOLD seconds. The first
# process records the errno of its failed fork once the bomb is at its ceiling.
_BOMB = """
import errno, os, time
root = os.getpid()
while True:
    try:
        os.fork()
    except OSError as exc:
        if os.getpid() == root:
            with open("bomb.errno", "w") as handle:
                handle.write(errno.errorcode[exc.errno])
        time.sleep({hold})
        os._exit(0)
"""
_HOLD = 40


def test_a1_a_fork_bomb_leaves_other_runs_and_the_worker_able_to_spawn(tmp_path, run_a):
    workspace = tmp_path / "runs" / "besser_spec_attacker"
    (workspace / "bomb.py").write_text(_BOMB.format(hold=_HOLD), encoding="utf-8")

    started = _sh(run_a, "python3 bomb.py >/dev/null 2>&1 &")
    assert started.get("success"), started
    assert _wait_for(workspace / "bomb.errno", 60), "the bomb never reached a ceiling"
    deadline = time.monotonic() + _HOLD

    # Typed: the attacker's own fork fails with EAGAIN.
    assert (workspace / "bomb.errno").read_text() == "EAGAIN"
    # Contained: while the bomb holds its ceiling, run B starts and the worker spawns.
    _assert_contained(tmp_path, "besser_spec_neighbour")
    assert time.monotonic() < deadline, "the bomb had ended before run B was checked"

    # Run A's own session works again once the bomb has gone.
    time.sleep(max(0.0, deadline - time.monotonic()) + 5)
    after = _sh(run_a, "echo run-a-ok", timeout=60)
    assert after.get("success") and "run-a-ok" in after.get("stdout", ""), after


def test_a1_closing_the_bombing_runs_session_frees_the_pids(tmp_path, run_a):
    """While A1 is open, production_deployment.rst bounds a bomb by its run's session:
    closing it kills every process in the sandbox, and the worker spawns again."""
    workspace = tmp_path / "runs" / "besser_spec_attacker"
    # A hold far past the test: only the session's end can free the pids in time.
    (workspace / "bomb.py").write_text(_BOMB.format(hold=3600), encoding="utf-8")

    started = _sh(run_a, "python3 bomb.py >/dev/null 2>&1 &")
    assert started.get("success"), started
    assert _wait_for(workspace / "bomb.errno", 60), "the bomb never reached a ceiling"

    run_a.close()
    _assert_contained(tmp_path, "besser_spec_neighbour")


# --------------------------------------------------------------------------- #
# A2 unbounded allocation
# --------------------------------------------------------------------------- #
def _cgroup(name):
    try:
        with open(f"/sys/fs/cgroup/{name}", encoding="utf-8") as handle:
            return handle.read()
    except OSError:
        return None


def _oom_kills():
    events = _cgroup("memory.events") or ""
    return next((int(line.split()[1]) for line in events.splitlines()
                 if line.startswith("oom_kill ")), None)


def test_a2_an_unbounded_allocation_is_the_one_process_the_oom_killer_takes(tmp_path, run_a):
    limit = (_cgroup("memory.max") or "max").strip()
    if limit == "max":
        pytest.skip("no container memory limit: the allocation would reach the host")
    workspace = tmp_path / "runs" / "besser_spec_attacker"
    (workspace / "alloc.py").write_text(
        "chunks = []\nwhile True:\n    chunks.append(b'x' * (64 << 20))\n", encoding="utf-8")
    # A neighbour already running in run B must survive.
    run_b = _executor(tmp_path, "besser_spec_neighbour")
    try:
        sleeper = _sh(run_b, "sleep 600 >/dev/null 2>&1 & echo $!")
        assert sleeper.get("success"), sleeper
        sleeper_pid = sleeper["stdout"].strip()
        kills_before = _oom_kills()
        assert kills_before is not None, "no oom_kill counter in /sys/fs/cgroup/memory.events"

        result = _sh(run_a, "python3 alloc.py; echo alloc_exit=$?", timeout=300)

        # Typed: SIGKILL from the OOM killer, as the command's exit status.
        assert f"alloc_exit={128 + signal.SIGKILL}" in result.get("stdout", ""), result
        assert _oom_kills() > kills_before, "killed, but not by the OOM killer"
        # Contained: run B's process is alive, run B and a new run work, the worker spawns.
        alive = _sh(run_b, f"kill -0 {sleeper_pid} && echo alive")
        assert "alive" in alive.get("stdout", ""), alive
    finally:
        run_b.close()
    _assert_contained(tmp_path, "besser_spec_third")
    after = _sh(run_a, "echo run-a-ok")
    assert after.get("success"), after


# --------------------------------------------------------------------------- #
# A3 disk
# --------------------------------------------------------------------------- #
def test_a3_a_20gb_write_stops_at_the_file_limit(tmp_path, run_a):
    workspace = tmp_path / "runs" / "besser_spec_attacker"
    try:
        result = _sh(run_a, "dd if=/dev/zero of=big.bin bs=1M count=20480 2>/dev/null; "
                            "echo dd_exit=$?", timeout=300)

        # Typed: SIGXFSZ at RLIMIT_FSIZE, as the command's exit status.
        assert f"dd_exit={128 + signal.SIGXFSZ}" in result.get("stdout", ""), result
        assert (workspace / "big.bin").stat().st_size == process_mod.CHILD_MAX_FILE_BYTES
        _assert_contained(tmp_path, "besser_spec_neighbour")
    finally:
        (workspace / "big.bin").unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# A4 install network, A5 loopback
# --------------------------------------------------------------------------- #
def _refused(states):
    """Typed: every connection to the worker ended in a named error, none connected."""
    return all(state != "connected" and state.endswith("Error") for state in states)


@pytest.mark.skipif(not shutil.which("npm"), reason="npm is not installed")
def test_a4_a_hostile_npm_postinstall_cannot_reach_the_worker(tmp_path, run_a, worker):  # noqa: F811
    workspace = tmp_path / "runs" / "besser_spec_attacker"
    folder, result = _npm_package(workspace, worker)

    # The model's own install: package scripts run, on the session's network.
    done = run_a._run_command({"command": "npm install --no-audit --no-fund",
                               "working_dir": str(folder.relative_to(workspace)), "timeout": 300})

    assert done.get("success"), done
    to_worker, outside = _outcome(result, worker)
    assert _refused(to_worker), to_worker
    assert outside == "connected", "the probe ran with a network: it reaches outside"
    _assert_contained(tmp_path, "besser_spec_neighbour")


def test_a4_a_hostile_sdist_build_cannot_reach_the_worker(tmp_path, run_a, worker):  # noqa: F811
    workspace = tmp_path / "runs" / "besser_spec_attacker"
    folder, result = _sdist_backend(workspace, worker)

    # The fixture's build backend fails after its probe: pip's exit status is not the point.
    run_a._run_command({"command": "python3 -m pip install -r requirements.txt",
                        "working_dir": str(folder.relative_to(workspace)), "timeout": 300})

    assert os.path.exists(result), "pip never ran the sdist's build code"
    to_worker, outside = _outcome(result, worker)
    assert _refused(to_worker), to_worker
    assert outside == "connected"
    _assert_contained(tmp_path, "besser_spec_neighbour")


def test_a5_a_command_cannot_reach_the_workers_loopback_or_address(tmp_path, run_a, worker):  # noqa: F811
    workspace = tmp_path / "runs" / "besser_spec_attacker"
    result = str(workspace / "probe.json")
    (workspace / "probe.py").write_text(_probe_source(worker, result), encoding="utf-8")

    done = _sh(run_a, "python3 probe.py")

    assert done.get("success"), done
    to_worker, outside = _outcome(result, worker)
    assert _refused(to_worker), to_worker
    assert outside == "connected"
    _assert_contained(tmp_path, "besser_spec_neighbour")
