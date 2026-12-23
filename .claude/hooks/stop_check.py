"""Stop hook: before Claude ends a turn with uncommitted Python changes, run the fast CI gates on them.

Checks, in order: `ruff check besser/`, `lint-imports`, and pytest on the test folders that mirror the changed
files (`besser/generators/sql/x.py` -> `tests/generators/sql`, walking up to the nearest folder that exists)
plus any changed test file. On a failure it exits 2 with a short list on stderr, which sends Claude back to fix
it. Exit 0 lets the turn end.

- Nothing to do when no `.py` file under besser/ or tests/ differs from HEAD (questions, docs-only work).
- A state that already passed (or was given up on) is not checked again: its hash is remembered per session.
- After three blocked stops in a row the hook lets the turn end and says the checks still fail, so a problem
  Claude cannot fix does not loop forever. CI still runs everything.
- Set BESSER_STOP_CHECK=0 to turn it off for a session.
- Hooks run outside Claude Code's sandbox: this executes the repository's own tests on your machine.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_BLOCKS = 3  # consecutive blocked stops before giving up and letting the turn end
PYTEST_TIMEOUT_S = 480  # the hook itself is cancelled at 600 s


def find_tool(name):
    for venv in ("venv", ".venv"):
        for sub in ("bin", "Scripts"):
            candidate = ROOT / venv / sub / name
            if candidate.exists() or candidate.with_suffix(".exe").exists():
                return str(candidate)
    return shutil.which(name)


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout


def changed_python_files():
    names = set(git("diff", "--name-only", "HEAD").split()) | set(
        git("ls-files", "--others", "--exclude-standard").split())
    return sorted(n for n in names if n.endswith(".py") and n.split("/", 1)[0] in ("besser", "tests"))


def state_hash(files):
    digest = hashlib.sha256(git("diff", "HEAD", "--", *files).encode())
    for name in files:
        path = ROOT / name
        digest.update(name.encode())
        if path.exists():
            digest.update(path.read_bytes())
    return digest.hexdigest()


def test_targets(files):
    targets = set()
    for name in files:
        parts = Path(name).parts
        if parts[0] == "tests":
            if (ROOT / name).exists() and Path(name).name.startswith("test_"):
                targets.add(name)
            continue
        candidate = Path("tests", *parts[1:-1])
        while candidate != Path("tests") and not (ROOT / candidate).is_dir():
            candidate = candidate.parent
        if candidate != Path("tests"):  # a top-level module maps to the whole suite; leave that to CI
            targets.add(candidate.as_posix())
    # Drop targets already inside another target.
    return sorted(t for t in targets if not any(t != o and t.startswith(o + "/") for o in targets))


def run(label, command, timeout=None):
    try:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"{label}: timed out after {timeout} s"
    if result.returncode in (0, 5):  # 5 = pytest collected no tests
        return None
    tail = "\n".join((result.stdout + result.stderr).strip().splitlines()[-25:])
    return f"{label} failed:\n{tail}"


def main():
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        payload = {}
    if os.environ.get("BESSER_STOP_CHECK") == "0":
        print("stop_check: off (BESSER_STOP_CHECK=0)")
        return 0
    files = changed_python_files()
    if not files:
        print("stop_check: no Python changes")
        return 0

    session = "".join(c for c in str(payload.get("session_id", "default")) if c.isalnum() or c == "-")
    state_file = Path(tempfile.gettempdir()) / f"besser-stop-check-{session}.json"
    try:
        state = json.loads(state_file.read_text())
    except (OSError, ValueError):
        state = {}
    current = state_hash(files)
    if state.get("settled") == current:
        print("stop_check: unchanged since the last check finished")
        return 0

    python = find_tool("python") or sys.executable
    failures = []
    ran = []  # what the summary may claim; a tool that is not installed is skipped
    ruff = find_tool("ruff")
    if ruff:
        ran.append("ruff")
        failures.append(run("ruff check besser/", [ruff, "check", "--quiet", "besser/"]))
    lint_imports = find_tool("lint-imports")
    if lint_imports:
        ran.append("lint-imports")
        failures.append(run("lint-imports", [lint_imports]))
    targets = test_targets(files)
    if targets and subprocess.run([python, "-c", "import pytest"], cwd=ROOT, capture_output=True).returncode != 0:
        print(f"stop_check: tests skipped, pytest is not installed for {python}")
    elif targets:
        ran.append(f"{len(targets)} test target(s)")
        command = [python, "-m", "pytest", *targets, "-q", "--tb=line", "-p", "no:cacheprovider", "-x"]
        if subprocess.run([python, "-c", "import xdist"], cwd=ROOT, capture_output=True).returncode == 0:
            command += ["-n", "auto", "--dist", "loadfile"]
        failures.append(run("pytest " + " ".join(targets), command, timeout=PYTEST_TIMEOUT_S))
    failures = [f for f in failures if f]

    if not failures:
        state_file.write_text(json.dumps({"settled": current, "blocks": 0}))
        print(f"stop_check: passed ({', '.join(ran)})" if ran else "stop_check: no check ran")
        return 0

    blocks = state.get("blocks", 0) + 1
    if blocks > MAX_BLOCKS:
        # Remember this state so the same unchanged diff does not block again next turn.
        state_file.write_text(json.dumps({"settled": current, "blocks": 0}))
        print(f"stop_check: still failing after {MAX_BLOCKS} attempts; letting the turn end. "
              "Say so in your reply: the change does not pass its checks.")
        return 0
    state_file.write_text(json.dumps({"settled": None, "blocks": blocks}))
    sys.stderr.write("Checks fail on the uncommitted changes; fix them before finishing "
                     "(or explain why the failure is not caused by this change):\n\n" + "\n\n".join(failures) + "\n")
    return 2


if __name__ == "__main__":
    sys.exit(main())
