"""The steps that keep edits across editor downloads, run as ``regenerating.rst`` gives them."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[2] / "docs/source/generators/regenerating.rst"
CHART = "frontend/src/components/charts/BarChartComponent.tsx"
OWN = {
    "frontend/src/Mine.tsx": "import {\n  Bar,\n} from './components/charts/BarChartComponent';\n",
    "backend/extensions.py": "from routers.loan import router\n",
    "notes.md": "The BarChartComponent is mine.\n",
}


@pytest.mark.skipif(sys.platform == "win32" or not shutil.which("git"), reason="needs git and a POSIX shell")
def test_the_documented_check_names_the_imports_of_files_that_the_merge_deletes(tmp_path):
    section = PAGE.read_text(encoding="utf-8").split(".. _regenerating-editor-downloads:")[1].split("Your own generator")[0]
    check, = re.findall(r"^    (git diff .*)$", section, re.MULTILINE)
    merge, = re.findall(r"^    (git merge --no-commit .*)$", section, re.MULTILINE)

    def run(command):
        return subprocess.run(["sh", "-c", command], cwd=tmp_path, capture_output=True, text=True).stdout

    def write(files):
        for name, text in files.items():
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text(text, encoding="utf-8")
        run("git add -A && git commit -m files")

    run("git init -b generated && git config user.name a && git config user.email a@a")
    write({CHART: "export const Bar = 1;\n", "backend/routers/loan.py": "router = 1\n", "backend/unused.py": "", "kept.py": "a = 1\n"})
    run("git switch -c main")
    write(OWN)
    run("git switch generated && git rm -rqf .")
    write({"kept.py": "a = 2\n"})
    run(f"git switch main && {merge}")

    assert not (tmp_path / CHART).exists()
    assert run(check).splitlines() == ["backend/extensions.py:1:from routers.loan import router",
                                       "frontend/src/Mine.tsx:3:} from './components/charts/BarChartComponent';"]
