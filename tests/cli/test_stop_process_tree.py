"""What 'besser apply' does to tests that run past test_timeout, on the Windows path too.

The Windows branch cannot run here: it is driven with ``os.name`` and ``taskkill`` replaced.
"""

import os
import signal
import subprocess
import sys
import time

import pytest

from besser.cli import processes


class _Process:
    pid = 4242

    def __init__(self):
        self.killed = False

    def kill(self):
        self.killed = True


@pytest.mark.parametrize("failure", [FileNotFoundError("taskkill"), subprocess.TimeoutExpired("taskkill", 5)])
def test_on_windows_the_test_process_is_killed_even_when_taskkill_fails(monkeypatch, failure):
    def taskkill(*args, **kwargs):
        raise failure

    monkeypatch.setattr(processes.os, "name", "nt")
    monkeypatch.setattr(processes.subprocess, "run", taskkill)
    process = _Process()

    processes.stop_process_tree(process)

    assert process.killed


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
@pytest.mark.parametrize("end", ["SIGTERM", "SIGHUP", "SIGKILL"])
def test_the_tests_do_not_outlive_an_apply_that_is_ended(tmp_path, end):
    """A caller's time limit ends besser with SIGTERM: the test command and what it started went on by themselves."""
    beat = tmp_path / "beat"
    child = f"import time\nfor _ in range(800):\n    open({str(beat)!r}, 'a').write('.')\n    time.sleep(0.05)"
    test = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}])"
    runner = f"import sys; from pathlib import Path; from besser.cli.processes import run_bounded; " \
             f"run_bounded([sys.executable, '-c', {test!r}], Path('.'), 600)"
    with subprocess.Popen([sys.executable, "-c", runner], stderr=subprocess.DEVNULL) as process:
        deadline = time.monotonic() + 30
        while not beat.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        process.send_signal(getattr(signal, end))
    assert beat.exists()

    deadline, size = time.monotonic() + 15, -1
    while (now := beat.stat().st_size) != size and time.monotonic() < deadline:
        size = now
        time.sleep(0.5)
    assert beat.stat().st_size == size
