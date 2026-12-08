"""Subprocess environment and artefact locations shared by tools and probes."""

import io
import locale
import os
import signal
import subprocess
import tempfile
import time

from besser.spec_driven_agent.execution.deadline import OUT_OF_TIME, current_deadline

# The scrubbed child environment lives in ``besser.utilities.subprocess_env``
# (the KG consistency check uses it too); the agent's tools and probes import
# it from here under its historical private names.
from besser.utilities.subprocess_env import (  # noqa: F401
    CA_BUNDLE_ENV as _CA_BUNDLE_ENV,
    SAFE_ENV_ALLOWLIST as _SAFE_ENV_ALLOWLIST,
    SECRET_SUBSTRINGS as _SECRET_SUBSTRINGS,
    safe_subprocess_env as _safe_subprocess_env,
)


class CommandStopped(subprocess.TimeoutExpired):
    """The run was cancelled, or its time ran out, before the command ended;
    callers that handle a timeout handle this too. ``reason`` says which."""

    def __init__(self, cmd, timeout, reason: str, output=None, stderr=None):
        super().__init__(cmd, timeout, output=output, stderr=stderr)
        self.reason = reason

    def __str__(self) -> str:
        return f"Command '{self.cmd}' stopped: {self.reason}"


def timeout_cause(error: subprocess.TimeoutExpired, own: str) -> str:
    """What ended a command killed for time: the run's stop, else ``own`` (its own limit)."""
    return error.reason if isinstance(error, CommandStopped) else own

# Workspace subdirectory holding the untruncated output of shell commands.
# Head+tail truncation drops the middle of a failing `tsc` / `npm run build`
# log, which is where its errors are; the full log is spilled here so
# search_in_files / read_file can still reach them. Run-internal: excluded
# from packaging, the push, the scaffold inventory and the recipe manifest.
COMMAND_OUTPUT_DIR = ".besser_command_output"


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill ``proc`` and every process it started."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           capture_output=True, timeout=30)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        proc.kill()
    except OSError:
        pass


# Per-stream capture cap. The temp files sit outside the sandbox and are read
# into worker memory; a `yes` or a log loop must not fill the disk or the heap.
MAX_CAPTURE_BYTES = 8_000_000
FLOOD_NOTE = f"\n[output exceeded {MAX_CAPTURE_BYTES // 1_000_000} MB; the command was killed]"


def _captured_size(handle) -> int:
    return os.fstat(handle.fileno()).st_size


def _dropped_marker(size: int) -> bytes:
    return f"\n\n... [{size - 2 * (MAX_CAPTURE_BYTES // 2)} bytes of output dropped] ...\n\n".encode()


def _text(data: bytes, encoding: str | None = None) -> str:
    # What text=True would produce, minus its strict decode errors.
    return io.TextIOWrapper(io.BytesIO(data),
                            encoding=encoding or locale.getpreferredencoding(False),
                            errors="replace").read()


def _decode(handle, encoding: str | None = None) -> str:
    size = _captured_size(handle)
    handle.seek(0)
    if size > MAX_CAPTURE_BYTES:
        half = MAX_CAPTURE_BYTES // 2
        head = handle.read(half)
        handle.seek(size - half)
        data = head + _dropped_marker(size) + handle.read(half)
    else:
        data = handle.read()
    return _text(data, encoding)


def decode_output(data: bytes) -> str:
    """:func:`_decode` for output captured in memory (the shell session)."""
    if len(data) > MAX_CAPTURE_BYTES:
        half = MAX_CAPTURE_BYTES // 2
        data = data[:half] + _dropped_marker(len(data)) + data[-half:]
    return _text(data)


def run_bounded(args, *, timeout: float, cwd: str | None = None,
                env: dict[str, str] | None = None,
                shell: bool = False,
                input: str | None = None,
                encoding: str | None = None) -> subprocess.CompletedProcess:
    """``subprocess.run(..., capture_output=True, text=True, timeout=...)``
    whose timeout holds when the command leaves a child running.

    ``subprocess.run`` kills only the direct child, and on Windows it then
    reads the pipes until EOF - which a surviving grandchild (``npm.cmd`` ->
    node) holds open, so a 180 s timeout became an 11-minute-plus hang. Here
    the command gets its own process group, the whole tree is killed on
    timeout, and output goes to temp files, which nothing can hold "open"
    against the reader. Raises ``subprocess.TimeoutExpired`` after the kill.
    A stream past :data:`MAX_CAPTURE_BYTES` also kills the tree; only its
    head and tail are read back. ``input`` is fed on stdin, from a temp file for the same reason;
    without it stdin is empty, never the worker's own (a read would block until the timeout).
    ``encoding`` is that of stdin and the output (default: the locale's, as ``text=True``).

    Inside a run the timeout is cut to the time left before its cap, and a
    cancel kills the tree within a poll interval; either raises
    :class:`CommandStopped`, as does a run already stopped (nothing is started).
    """
    deadline = current_deadline()
    cut_by_run = False
    if deadline is not None:
        reason = deadline.command_stop_reason()
        if reason:
            raise CommandStopped(args, 0, reason)
        own_timeout, timeout = timeout, deadline.command_timeout(timeout)
        cut_by_run = timeout < own_timeout
    group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
             else {"start_new_session": True})
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err, \
            tempfile.TemporaryFile() as stdin:
        if input is not None:
            stdin.write(input.encode(encoding or locale.getpreferredencoding(False)))
            stdin.seek(0)
        proc = subprocess.Popen(args, cwd=cwd, env=env, shell=shell,
                                stdin=stdin if input is not None else subprocess.DEVNULL,
                                stdout=out, stderr=err, **group)
        ends_at = time.monotonic() + timeout
        flooded = False
        while True:
            try:
                proc.wait(timeout=min(0.05, max(ends_at - time.monotonic(), 0)))
                break
            except subprocess.TimeoutExpired:
                pass
            flooded = max(_captured_size(out), _captured_size(err)) > MAX_CAPTURE_BYTES
            stopped = deadline is not None and deadline.cancelled
            if flooded or stopped or time.monotonic() >= ends_at:
                _kill_tree(proc)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
                if not flooded:
                    reason = deadline.command_stop_reason() if deadline is not None else ""
                    if not reason and cut_by_run:
                        reason = OUT_OF_TIME
                    if reason:
                        raise CommandStopped(args, timeout, reason, output=_decode(out, encoding),
                                             stderr=_decode(err, encoding)) from None
                    raise subprocess.TimeoutExpired(args, timeout, output=_decode(out, encoding),
                                                    stderr=_decode(err, encoding)) from None
                break
        stderr = _decode(err, encoding)
        if flooded:
            stderr += FLOOD_NOTE
        return subprocess.CompletedProcess(args, proc.returncode, _decode(out, encoding), stderr)
