"""Sandboxed children are the kernel OOM killer's first choice, not the worker.

One worker process serves every concurrent run. Before this, a run whose build
or app allocated without bound pushed the container to its memory limit and
the OOM killer chose by size, which could be the worker itself (every run lost)
rather than the run's own processes. Each child the agent starts now writes
1000, the maximum, to its ``/proc/self/oom_score_adj`` before ``exec``; raising
the score needs no privilege, and children inherit it.

The run store is no longer under the run workspaces (``docker-compose.prod.yml``
gives it a volume of its own), so the sandbox's mount plan, which hid it only
because it sat under the hidden workspace root, now masks its directory
explicitly: every run's events are in it.

The Linux tests start a real ``sleep`` through the real sandbox paths
(bubblewrap) and read its score from the worker's side; they skip where no
sandbox can start.
"""

import errno
import os
import sys
import threading
import time

import pytest

from besser.spec_driven_agent.agent import tool_executor as te
from besser.spec_driven_agent.execution import process as process_mod
from besser.spec_driven_agent.execution import sandbox as sandbox_mod
from besser.spec_driven_agent.execution.process import run_bounded
from besser.spec_driven_agent.execution.sandbox import (
    SANDBOX_POLICY_ENV,
    SHELL_NETWORK_ENV,
    run_confined,
    sandbox_selftest_error,
)

_LINUX = sys.platform.startswith("linux")
_PROBLEM = sandbox_selftest_error() if _LINUX else "not Linux"
needs_sandbox = pytest.mark.skipif(_PROBLEM is not None,
                                   reason=f"no namespace sandbox on this host: {_PROBLEM}")
linux_only = pytest.mark.skipif(not _LINUX, reason="oom_score_adj is Linux-only")


# --------------------------------------------------------------------------- #
# The helper (portable: the /proc file is redirected)
# --------------------------------------------------------------------------- #
def _keep_this_process_limits(monkeypatch):
    # These tests call the helper in the test process itself: its rlimit part
    # (tested in test_spawn_limits.py) would lower this worker's own limits.
    monkeypatch.setattr(process_mod, "_limit_resources", lambda: None)


def test_the_child_helper_writes_the_maximum_oom_score(tmp_path, monkeypatch):
    target = tmp_path / "oom_score_adj"
    target.write_text("0")
    _keep_this_process_limits(monkeypatch)
    monkeypatch.setattr(process_mod, "_ON_LINUX", True)
    monkeypatch.setattr(process_mod, "_OOM_SCORE_ADJ_PATH", str(target))

    process_mod.apply_child_limits()

    assert target.read_text() == "1000"


def test_the_child_helper_is_a_no_op_off_linux(tmp_path, monkeypatch):
    _keep_this_process_limits(monkeypatch)
    monkeypatch.setattr(process_mod, "_ON_LINUX", False)
    monkeypatch.setattr(process_mod, "_OOM_SCORE_ADJ_PATH", str(tmp_path / "absent"))

    process_mod.apply_child_limits()

    assert not (tmp_path / "absent").exists()


def test_a_failed_write_is_raised_so_the_spawn_is_refused(tmp_path, monkeypatch):
    # Never a child the worker believes is first for the OOM killer while it is not.
    _keep_this_process_limits(monkeypatch)
    monkeypatch.setattr(process_mod, "_ON_LINUX", True)
    monkeypatch.setattr(process_mod, "_OOM_SCORE_ADJ_PATH", str(tmp_path / "no" / "such"))

    with pytest.raises(OSError):
        process_mod.apply_child_limits()


@pytest.mark.parametrize("err_no", [errno.EACCES, errno.EPERM, errno.EROFS])
@pytest.mark.parametrize("phase", ["open", "write"])
def test_restricted_oom_score_adj_is_tolerated_when_sandbox_is_off(tmp_path, monkeypatch, err_no, phase):
    """Library mode / restricted Linux containers tolerate EACCES/EPERM/EROFS when sandbox=off."""
    _keep_this_process_limits(monkeypatch)
    monkeypatch.setattr(process_mod, "_ON_LINUX", True)
    monkeypatch.setenv(SANDBOX_POLICY_ENV, " Off ")

    closed = []
    real_open = os.open
    real_write = os.write
    real_close = os.close
    target = tmp_path / "oom_score_adj"
    target.write_text("0")
    monkeypatch.setattr(process_mod, "_OOM_SCORE_ADJ_PATH", str(target))

    def fake_open(path, flags, *args, **kwargs):
        if path == str(target) and phase == "open":
            raise OSError(err_no, os.strerror(err_no))
        return real_open(path, flags, *args, **kwargs)

    def fake_write(fd, data):
        if phase == "write":
            raise OSError(err_no, os.strerror(err_no))
        return real_write(fd, data)

    def fake_close(fd):
        closed.append(fd)
        return real_close(fd)

    monkeypatch.setattr(process_mod.os, "open", fake_open)
    monkeypatch.setattr(process_mod.os, "write", fake_write)
    monkeypatch.setattr(process_mod.os, "close", fake_close)

    process_mod.apply_child_limits()
    if phase == "write":
        assert len(closed) == 1


@pytest.mark.parametrize("err_no", [errno.EACCES, errno.EPERM, errno.EROFS])
@pytest.mark.parametrize("policy", [None, "auto"])
def test_restricted_oom_score_adj_still_fails_closed_when_sandbox_is_mandatory(
    tmp_path, monkeypatch, err_no, policy,
):
    _keep_this_process_limits(monkeypatch)
    monkeypatch.setattr(process_mod, "_ON_LINUX", True)
    if policy is None:
        monkeypatch.delenv(SANDBOX_POLICY_ENV, raising=False)
    else:
        monkeypatch.setenv(SANDBOX_POLICY_ENV, policy)
    monkeypatch.setattr(process_mod, "_OOM_SCORE_ADJ_PATH", str(tmp_path / "oom_score_adj"))
    monkeypatch.setattr(process_mod.os, "open", lambda *_a, **_kw: (_ for _ in ()).throw(OSError(err_no, "denied")))

    with pytest.raises(OSError) as exc_info:
        process_mod.apply_child_limits()
    assert exc_info.value.errno == err_no


def test_unexpected_enoent_still_fails_even_when_sandbox_is_off(tmp_path, monkeypatch):
    _keep_this_process_limits(monkeypatch)
    monkeypatch.setattr(process_mod, "_ON_LINUX", True)
    monkeypatch.setenv(SANDBOX_POLICY_ENV, "off")
    monkeypatch.setattr(process_mod, "_OOM_SCORE_ADJ_PATH", str(tmp_path / "no" / "such"))

    with pytest.raises(FileNotFoundError):
        process_mod.apply_child_limits()


# --------------------------------------------------------------------------- #
# The mount plan hides the run store, wherever its directory is
# --------------------------------------------------------------------------- #
_ROOT = ("app", "etc", "proc", "tmp", "usr", "var", "workspace")


@pytest.fixture
def fake_root(monkeypatch):
    real_isdir = os.path.isdir
    monkeypatch.setattr(sandbox_mod.os, "listdir", lambda _p: list(_ROOT))
    monkeypatch.setattr(sandbox_mod.os.path, "islink", lambda _p: False)
    monkeypatch.setattr(sandbox_mod.os.path, "realpath", lambda p: p)
    monkeypatch.setattr(sandbox_mod.os.path, "isdir",
                        lambda p: p.startswith("/") or real_isdir(p))


def _tmpfs(args):
    return [args[i + 1] for i, a in enumerate(args) if a == "--tmpfs"]


def test_the_run_store_on_its_own_volume_is_masked_from_runs(fake_root, monkeypatch):
    monkeypatch.setenv("BESSER_LLM_RUN_STORE_PATH", "/var/lib/besser-run-store/run_store.sqlite3")

    args = sandbox_mod._mount_args("/workspace/runs/besser_llm_a_1")

    assert ("/var", "/var") in [tuple(args[i + 1:i + 3]) for i, a in enumerate(args)
                                if a == "--ro-bind"]
    assert "/var/lib/besser-run-store" in _tmpfs(args)
    # Mounted after /var, or the read-only bind would cover it again.
    assert args.index("/var/lib/besser-run-store") > args.index("/var")


def test_a_run_store_under_the_hidden_workspace_root_needs_no_mask(fake_root, monkeypatch):
    monkeypatch.setenv("BESSER_LLM_RUN_STORE_PATH", "/workspace/runs/run_store.sqlite3")

    args = sandbox_mod._mount_args("/workspace/runs/besser_llm_a_1")

    assert not [path for path in _tmpfs(args) if path.startswith("/workspace")]


# --------------------------------------------------------------------------- #
# Linux: the real spawn points
# --------------------------------------------------------------------------- #
def _oom_score_of(marker: str, seconds: float = 15.0) -> str | None:
    """The worker-side ``oom_score_adj`` of the process whose argv ends in ``marker``."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/cmdline", "rb") as handle:
                    argv = handle.read().split(b"\0")
                if argv[:1] and os.path.basename(argv[0]) == b"sleep" and marker.encode() in argv:
                    with open(f"/proc/{entry}/oom_score_adj") as handle:
                        return handle.read().strip()
            except OSError:
                continue
        time.sleep(0.1)
    return None


@linux_only
def test_a_bounded_command_is_first_for_the_oom_killer():
    result = run_bounded(["cat", "/proc/self/oom_score_adj"], timeout=30)
    assert result.stdout.strip() == "1000", result


@needs_sandbox
def test_a_validator_sandbox_child_is_first_for_the_oom_killer(tmp_path, monkeypatch):
    monkeypatch.setenv(SANDBOX_POLICY_ENV, "auto")
    workspace = tmp_path / "runs" / "besser_llm_oom_1"
    workspace.mkdir(parents=True)
    marker = "5.0417"
    done: dict = {}
    worker = threading.Thread(target=lambda: done.update(result=run_confined(
        ["sleep", marker], workspace=str(workspace), cwd=str(workspace), timeout=30)))
    worker.start()
    try:
        assert _oom_score_of(marker) == "1000"
    finally:
        worker.join(30)
    assert done["result"].returncode == 0, done


@needs_sandbox
def test_a_shell_session_command_is_first_for_the_oom_killer(tmp_path, monkeypatch):
    monkeypatch.setenv(SANDBOX_POLICY_ENV, "auto")
    monkeypatch.setenv(SHELL_NETWORK_ENV, "shared")
    workspace = tmp_path / "runs" / "besser_spec_oom_1"
    workspace.mkdir(parents=True)
    executor = te.ToolExecutor(workspace=str(workspace), allow_shell=True)
    marker = "5.0419"
    try:
        started = executor._run_command({"command": f"sleep {marker} &"})
        assert started["success"], started
        assert _oom_score_of(marker) == "1000"
    finally:
        executor.close()
