"""The Claude Code Stop hook (.claude/hooks/stop_check.py) on a repository with one changed file.

With a Python that has no pytest, the hook reported "No module named pytest" as a failed check and blocked the turn."""
import importlib.util
import io
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / ".claude" / "hooks" / "stop_check.py"


@pytest.fixture
def run_hook(tmp_path, monkeypatch):
    """Run the hook with ``python`` as the project's Python, and no ruff or lint-imports."""
    root = tmp_path / "repo"
    changed = root / "besser" / "generators" / "sql" / "changed.py"
    test = root / "tests" / "generators" / "sql" / "test_changed.py"
    for path in (changed, test):
        path.parent.mkdir(parents=True)
    changed.write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(root)], check=True)

    spec = importlib.util.spec_from_file_location("stop_check", HOOK)
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    monkeypatch.setattr(hook, "ROOT", root)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.delenv("BESSER_STOP_CHECK", raising=False)

    def run(python: str, test_code: str) -> int:
        test.write_text(test_code, encoding="utf-8")
        monkeypatch.setattr(hook, "find_tool", {"python": python}.get)
        monkeypatch.setattr(sys, "stdin", io.StringIO('{"session_id": "s"}'))
        return hook.main()

    return run


@pytest.mark.skipif(sys.platform == "win32", reason="the Python without pytest is a shell script")
def test_a_python_without_pytest_skips_the_tests(run_hook, tmp_path, capsys):
    python = tmp_path / "python"
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I -S "$@"\n', encoding="utf-8")
    python.chmod(0o755)

    assert run_hook(str(python), "def test_x():\n    assert False\n") == 0
    output = capsys.readouterr().out
    assert f"tests skipped, pytest is not installed for {python}" in output
    assert "passed" not in output


def test_a_failing_test_still_blocks_the_turn(run_hook, capsys):
    assert run_hook(sys.executable, "def test_x():\n    assert False\n") == 2
    assert "pytest tests/generators/sql failed" in capsys.readouterr().err


def test_the_summary_names_the_checks_that_ran(run_hook, capsys):
    assert run_hook(sys.executable, "def test_x():\n    pass\n") == 0
    assert "stop_check: passed (1 test target(s))" in capsys.readouterr().out
