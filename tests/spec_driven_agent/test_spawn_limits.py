"""Every process the agent starts runs under per-process resource limits.

Before this there was no ``setrlimit`` anywhere under ``besser/spec_driven_agent``:
one model-authored ``dd`` or log loop in a run could write a file until the
volume shared by every run and the run store was full, and a spinning process
that escaped its run's kill had no CPU bound. The one ``preexec_fn`` helper,
:func:`~besser.spec_driven_agent.execution.process.apply_child_limits`, now
also sets ``RLIMIT_FSIZE``, ``RLIMIT_NOFILE`` and ``RLIMIT_CPU`` (soft = hard,
so the child cannot raise them back), and every spawn call under the package
either passes it or is on the allowlist below with its reason.

The scan reads the package's source and the two scripts it embeds and runs in
a run's own commands (the shell session's supervisor and the probe), so a new
``subprocess.Popen(`` that skips the helper fails here, not in production.
"""

import ast
import signal
import sys
import textwrap
import threading
from pathlib import Path

import pytest

from besser.spec_driven_agent.agent import runbook
from besser.spec_driven_agent.agent import tool_executor as te
from besser.spec_driven_agent.execution import process as process_mod
from besser.spec_driven_agent.execution import shell_session
from besser.spec_driven_agent.execution.process import run_bounded
from besser.spec_driven_agent.execution.sandbox import (
    SANDBOX_POLICY_ENV,
    SHELL_NETWORK_ENV,
    run_confined,
    sandbox_selftest_error,
)

# POSIX only: Windows has no rlimits and no preexec_fn.
resource = pytest.importorskip("resource")

_PACKAGE = Path(process_mod.__file__).resolve().parents[1]
_HELPER = "apply_child_limits"

# (where, enclosing function): why this spawn does not pass the helper.
# ``where`` is the file under besser/spec_driven_agent, or file:CONSTANT for a
# script the package embeds and runs as one of a run's own commands.
_ALLOWED = {
    ("execution/process.py", "_kill_tree"):
        "Windows-only taskkill: preexec_fn does not exist there, and it only kills",
    ("execution/sandbox.py", "_selftest"):
        "once per worker: /bin/true in an empty sandbox under a 30 s timeout, no model input",
    ("execution/shell_session.py:SUPERVISOR_SOURCE", "main"):
        "the supervisor runs inside the sandbox _SessionProcess starts through the helper; "
        "its commands inherit the limits",
    ("agent/runbook.py:_PROBE_TEMPLATE", "command_line"):
        "15 s status query (ps / powershell) from the probe, a run command that inherits the limits",
    ("agent/runbook.py:_PROBE_TEMPLATE", "cmd_down"):
        "Windows-only taskkill from the probe",
    ("agent/runbook.py:_PROBE_TEMPLATE", "boot"):
        "the served backend: the probe only runs as a command the agent started through the "
        "helper (run_bounded or the shell session), so the server inherits its limits; the "
        "probe imports no besser package",
}

_EMBEDDED = {
    "execution/shell_session.py:SUPERVISOR_SOURCE": shell_session.SUPERVISOR_SOURCE,
    "agent/runbook.py:_PROBE_TEMPLATE": runbook._PROBE_TEMPLATE,
}

_SPAWNS = {
    "subprocess.Popen", "subprocess.run", "subprocess.call", "subprocess.check_call",
    "subprocess.check_output", "Popen", "os.system", "os.popen", "os.posix_spawn",
    "os.posix_spawnp", "asyncio.create_subprocess_exec", "asyncio.create_subprocess_shell",
}


def _is_spawn(call: ast.Call) -> bool:
    name = ast.unparse(call.func)
    return name in _SPAWNS or name.startswith(("os.exec", "os.spawn"))


def _passes_helper(call: ast.Call) -> bool:
    for keyword in call.keywords:
        if keyword.arg == "preexec_fn":
            return any(isinstance(node, ast.Name) and node.id == _HELPER
                       or isinstance(node, ast.Attribute) and node.attr == _HELPER
                       for node in ast.walk(keyword.value))
    return False


def _spawns(where: str, source: str) -> list[tuple[str, str, int]]:
    """``(where, enclosing function, line)`` of each spawn call that skips the helper."""
    found = []

    def visit(node: ast.AST, function: str) -> None:
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else function
            if isinstance(child, ast.Call) and _is_spawn(child) and not _passes_helper(child):
                found.append((where, function, child.lineno))
            visit(child, inner)

    visit(ast.parse(source), "<module>")
    return found


def _package_spawns(root: Path) -> list[tuple[str, str, int]]:
    found = []
    for path in sorted(root.rglob("*.py")):
        found += _spawns(path.relative_to(root).as_posix(), path.read_text(encoding="utf-8"))
    return found


def _all_spawns() -> list[tuple[str, str, int]]:
    found = _package_spawns(_PACKAGE)
    for where, source in _EMBEDDED.items():
        found += _spawns(where, source)
    return found


# --------------------------------------------------------------------------- #
# The scan
# --------------------------------------------------------------------------- #
def test_every_spawn_passes_the_helper_or_is_allowlisted():
    unlisted = [spawn for spawn in _all_spawns() if spawn[:2] not in _ALLOWED]
    assert not unlisted, (
        "a process started without apply_child_limits as preexec_fn; pass it, or add "
        f"(file, function) with a reason to _ALLOWED: {unlisted}")


def test_the_allowlist_has_no_stale_entries():
    used = {spawn[:2] for spawn in _all_spawns()}
    assert set(_ALLOWED) <= used, set(_ALLOWED) - used


def test_the_scan_catches_a_new_unlisted_popen(tmp_path):
    module = tmp_path / "execution" / "new_tool.py"
    module.parent.mkdir()
    module.write_text(textwrap.dedent("""
        import subprocess
        from besser.spec_driven_agent.execution.process import apply_child_limits

        def start(argv):
            subprocess.run(argv, preexec_fn=apply_child_limits)
            return subprocess.Popen(argv)
    """))

    assert _package_spawns(tmp_path) == [("execution/new_tool.py", "start", 7)]


def test_the_spawn_points_the_ticket_names_pass_the_helper():
    passing = []

    def collect(where: str, source: str) -> None:
        def visit(node: ast.AST, function: str) -> None:
            for child in ast.iter_child_nodes(node):
                inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                    else function
                if isinstance(child, ast.Call) and _is_spawn(child) and _passes_helper(child):
                    passing.append((where, function))
                visit(child, inner)
        visit(ast.parse(source), "<module>")

    for path in _PACKAGE.rglob("*.py"):
        collect(path.relative_to(_PACKAGE).as_posix(), path.read_text(encoding="utf-8"))

    assert {("execution/process.py", "run_bounded"),
            ("execution/sandbox.py", "start_pasta"),
            ("execution/sandbox.py", "_network_selftest"),
            ("execution/shell_session.py", "__init__"),
            ("validation/toolchain.py", "_collect_ruff_issues")} <= set(passing), passing


# --------------------------------------------------------------------------- #
# The limits a child sees (POSIX: macOS and Linux)
# --------------------------------------------------------------------------- #
_SMALL_FILE_LIMIT = 64 * 1024

_REPORT_LIMITS = (
    "import resource\n"
    "for name in ('RLIMIT_FSIZE', 'RLIMIT_NOFILE', 'RLIMIT_CPU'):\n"
    "    print(name, *resource.getrlimit(getattr(resource, name)))\n"
)


def _expected(which: int, limit: int) -> int:
    hard = resource.getrlimit(which)[1]
    return limit if hard == resource.RLIM_INFINITY else min(limit, hard)


def test_a_bounded_command_runs_under_the_three_limits():
    result = run_bounded([sys.executable, "-I", "-c", _REPORT_LIMITS], timeout=30)

    assert result.returncode == 0, result
    seen = {name: (int(soft), int(hard)) for name, soft, hard
            in (line.split() for line in result.stdout.splitlines())}
    for name, limit in (("RLIMIT_FSIZE", process_mod.CHILD_MAX_FILE_BYTES),
                        ("RLIMIT_NOFILE", process_mod.CHILD_MAX_OPEN_FILES),
                        ("RLIMIT_CPU", process_mod.CHILD_MAX_CPU_SECONDS)):
        value = _expected(getattr(resource, name), limit)
        # Soft = hard: the child cannot raise them back.
        assert seen[name] == (value, value), (name, seen)


def test_the_limits_suit_builds_and_long_runs():
    assert process_mod.CHILD_MAX_FILE_BYTES < 3 * 1024 ** 3
    assert process_mod.CHILD_MAX_OPEN_FILES >= 4096
    # Above the run's default wall-clock hard cap (BESSER_LLM_MAX_RUNTIME_SECONDS_HARD_CAP).
    assert process_mod.CHILD_MAX_CPU_SECONDS > 2400


def test_a_python_child_writing_past_the_file_limit_gets_efbig(tmp_path, monkeypatch):
    monkeypatch.setattr(process_mod, "CHILD_MAX_FILE_BYTES", _SMALL_FILE_LIMIT, raising=False)
    target = tmp_path / "big.bin"
    write = f"open({str(target)!r}, 'wb').write(b'x' * {4 * _SMALL_FILE_LIMIT})"

    result = run_bounded([sys.executable, "-I", "-c", write], timeout=30)

    # Python ignores SIGXFSZ, so the write fails with EFBIG.
    assert result.returncode != 0, result
    assert "File too large" in result.stderr, result.stderr
    assert target.stat().st_size == _SMALL_FILE_LIMIT


def test_dd_writing_past_the_file_limit_is_killed_by_sigxfsz(tmp_path, monkeypatch):
    monkeypatch.setattr(process_mod, "CHILD_MAX_FILE_BYTES", _SMALL_FILE_LIMIT, raising=False)
    target = tmp_path / "big.bin"

    result = run_bounded(["dd", "if=/dev/zero", f"of={target}", "bs=1024", "count=256"],
                         timeout=30)

    assert result.returncode == -signal.SIGXFSZ, result
    assert target.stat().st_size == _SMALL_FILE_LIMIT


def test_the_open_files_limit_never_exceeds_the_hard_limit(monkeypatch):
    # macOS refuses a NOFILE above the hard limit, which would refuse every spawn.
    hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
    if hard == resource.RLIM_INFINITY:
        pytest.skip("no hard NOFILE limit to clamp to on this host")
    monkeypatch.setattr(process_mod, "CHILD_MAX_OPEN_FILES", hard + 1000, raising=False)

    result = run_bounded([sys.executable, "-I", "-c", _REPORT_LIMITS], timeout=30)

    assert result.returncode == 0, result
    assert f"RLIMIT_NOFILE {hard} {hard}" in result.stdout


# --------------------------------------------------------------------------- #
# Linux: the real sandboxed paths (skipped where no sandbox can start)
# --------------------------------------------------------------------------- #
_LINUX = sys.platform.startswith("linux")
_PROBLEM = sandbox_selftest_error() if _LINUX else "not Linux"
needs_sandbox = pytest.mark.skipif(_PROBLEM is not None,
                                   reason=f"no namespace sandbox on this host: {_PROBLEM}")

# 3 GiB asked for; the limit stops it at CHILD_MAX_FILE_BYTES.
_DD_3GB = "dd if=/dev/zero of=big.bin bs=1M count=3072"


@needs_sandbox
def test_a_3gb_dd_in_the_sandboxed_shell_stops_at_the_file_limit(tmp_path, monkeypatch):
    monkeypatch.setenv(SANDBOX_POLICY_ENV, "auto")
    monkeypatch.setenv(SHELL_NETWORK_ENV, "shared")
    workspace = tmp_path / "runs" / "besser_spec_fsize_1"
    workspace.mkdir(parents=True)
    executor = te.ToolExecutor(workspace=str(workspace), allow_shell=True)
    try:
        result = executor._run_command({"command": _DD_3GB + "; echo dd_exit=$?"})
        assert f"dd_exit={128 + signal.SIGXFSZ}" in result.get("stdout", ""), result
        assert (workspace / "big.bin").stat().st_size == process_mod.CHILD_MAX_FILE_BYTES
    finally:
        executor.close()
        (workspace / "big.bin").unlink(missing_ok=True)


@needs_sandbox
def test_a_3gb_dd_in_a_validator_sandbox_stops_at_the_file_limit(tmp_path, monkeypatch):
    monkeypatch.setenv(SANDBOX_POLICY_ENV, "auto")
    workspace = tmp_path / "runs" / "besser_llm_fsize_1"
    workspace.mkdir(parents=True)
    done: dict = {}
    worker = threading.Thread(target=lambda: done.update(result=run_confined(
        ["bash", "-c", _DD_3GB], workspace=str(workspace), cwd=str(workspace), timeout=120)))
    worker.start()
    worker.join(150)
    try:
        assert done["result"].returncode != 0, done
        assert (workspace / "big.bin").stat().st_size == process_mod.CHILD_MAX_FILE_BYTES
    finally:
        (workspace / "big.bin").unlink(missing_ok=True)

