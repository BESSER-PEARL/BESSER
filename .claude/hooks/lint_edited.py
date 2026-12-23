"""PostToolUse hook: run ruff on a Python file under besser/ right after Claude edits it.

Exit 2 sends ruff's findings back to Claude so it fixes them in the same turn; exit 0 otherwise.
Ruff's rules live in pyproject.toml, so this is the same check CI's lint job runs, one file at a time.
A missing ruff is not an error: the hook says so and lets the edit through.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def find_tool(name):
    for venv in ("venv", ".venv"):
        for sub in ("bin", "Scripts"):
            candidate = ROOT / venv / sub / name
            if candidate.exists() or candidate.with_suffix(".exe").exists():
                return str(candidate)
    return shutil.which(name)


def main():
    try:
        payload = json.load(sys.stdin)
    except ValueError:
        print("lint_edited: no hook input")
        return 0
    file_path = (payload.get("tool_input") or {}).get("file_path") or ""
    path = Path(file_path)
    if path.suffix != ".py":
        print("lint_edited: not a Python file")
        return 0
    try:
        relative = path.resolve().relative_to(ROOT)
    except ValueError:
        print("lint_edited: outside the repository")
        return 0
    if relative.parts[:1] != ("besser",) or not path.exists():
        print("lint_edited: not under besser/")
        return 0
    ruff = find_tool("ruff")
    if not ruff:
        print("lint_edited: ruff not installed (pip install ruff); skipped")
        return 0
    result = subprocess.run([ruff, "check", "--quiet", str(relative)], cwd=ROOT, capture_output=True, text=True)
    if result.returncode == 0:
        print(f"lint_edited: ruff clean for {relative}")
        return 0
    sys.stderr.write(f"ruff check {relative} failed (the same rules CI enforces):\n{result.stdout}{result.stderr}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
