"""Processes the command starts, each stopped with everything it started."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

# A colour or cursor sequence of a terminal.
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

# How long a process's output may take to end once it is stopped: a process that left its group (a daemon)
# can hold the pipes open, and what it would still print is then given up.
STOPPED_OUTPUT_SECONDS = 5

# How long an application may take to stop by itself before it is killed.
GRACE_SECONDS = 10

# A process leads a process group (on POSIX, a session) of its own, so what it starts is stopped with it.
OWN_GROUP: dict[str, Any] = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                             else {"start_new_session": True})


def stop_process_tree(process: subprocess.Popen) -> None:
    """Kill ``process`` and every process it started: its process group on POSIX (it leads a session of
    its own), its tree with ``taskkill`` on Windows, which finds what it started only while it runs itself."""
    if os.name == "nt":
        # A taskkill that is missing or hangs must not keep the process itself alive (below).
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False,
                           timeout=STOPPED_OUTPUT_SECONDS)
    else:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError):
        process.kill()


def shell_quoted(argument: str) -> str:
    """``argument`` as it is typed in a command line: Windows' shells share only double quotes."""
    return subprocess.list2cmdline([argument]) if os.name == "nt" else shlex.quote(argument)


def run_bounded(argv: list[str], cwd: Path, timeout: float) -> tuple[int | None, str]:
    """Run ``argv``; return its exit status, ``None`` when it ran past ``timeout`` seconds and was stopped
    with every process it started, and its output (standard output, then standard error).

    Ctrl-C, which the process's own group does not receive from the terminal, stops it too, and so does the end of
    this command by any signal (see ``guarded``).
    """
    # Wide lines: pytest cuts each line of its summary, cause included, at the terminal's width (80 in a pipe).
    # A Python child writes a pipe in the code page of Windows unless told what is decoded below.
    env = {**os.environ, "COLUMNS": os.environ.get("COLUMNS", "200"), "PYTHONIOENCODING": "utf-8"}
    process = subprocess.Popen(argv, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, env=env,
                               stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", **OWN_GROUP)
    try:
        with guarded(process.pid, cwd):
            stdout, stderr = process.communicate(timeout=timeout)
        return process.returncode, stdout + stderr
    except subprocess.TimeoutExpired:
        stop_process_tree(process)
        try:
            stdout, stderr = process.communicate(timeout=STOPPED_OUTPUT_SECONDS)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
        return None, (stdout or "") + (stderr or "")
    except BaseException:  # Ctrl-C while it runs
        stop_process_tree(process)
        raise
    finally:
        for stream in (process.stdout, process.stderr):
            stream.close()


@contextlib.contextmanager
def guarded(group: int, cwd: Path, env: Mapping[str, str] | None = None,
            cleanup: Sequence[str] | None = None) -> Iterator[None]:
    """Within it, the process ``group`` does not outlive this command, even when it is killed (SIGKILL) and can stop
    nothing itself: a small process waits on a pipe that only this command holds, and at its end stops the group,
    then runs ``cleanup``. POSIX only."""
    if os.name == "nt":
        yield
        return
    guard = subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), str(group), json.dumps(cleanup)],
                             cwd=cwd, env={**os.environ, **(env or {})}, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, **OWN_GROUP)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):  # it was killed
            guard.communicate(b"stopped")


def _guard(group: int, cleanup: list[str] | None) -> None:
    """The process of :func:`guarded`."""
    if sys.stdin.buffer.read():  # the command says that it stopped it
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(group, signal.SIGTERM)
        deadline = time.monotonic() + GRACE_SECONDS
        while time.monotonic() < deadline:
            time.sleep(0.1)
            os.killpg(group, 0)  # raises once none is left
        os.killpg(group, signal.SIGKILL)
    if cleanup:
        subprocess.run(cleanup, stdin=subprocess.DEVNULL, check=False)


if __name__ == "__main__":
    _guard(int(sys.argv[1]), json.loads(sys.argv[2]))
