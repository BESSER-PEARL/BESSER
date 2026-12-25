"""Every generator page has the same order, and its smallest example writes what the page shows."""
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAGES = ROOT / "docs" / "source" / "generators"
ORDER = ["What you get", "Smallest example", "Options", "What it does not do"]
NAMES = ["python", "java", "pydantic", "sql", "alchemy", "supabase", "json_schema", "rdf", "test_case", "rest_api", "backend",
         "spring", "flutter", "django/django_admin_panel", "react", "full_web_app", "json_object", "bpmn", "pytorch", "tensorflow",
         "qiskit", "baf", "docker_compose", "alloy", "terraform", "forecaster"]


def _sections(text):
    """The text under each heading of a page, by heading."""
    parts = re.split(r"^(\S.*)\n-{4,}\n", text, flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))


def _blocks(text):
    """The options and the lines of each code block."""
    for block in re.finditer(r"^\.\. code-block:: .*\n((?: {4}:.*\n)*)\n((?:(?: {4}.*)?\n)+)", text, re.M):
        yield block.group(1), textwrap.dedent(block.group(2)).strip()


@pytest.mark.parametrize("name", NAMES)
def test_the_smallest_example_writes_what_the_page_shows(name, tmp_path):
    sections = _sections((PAGES / f"{name}.rst").read_text(encoding="utf-8"))
    assert list(sections)[:4] == ORDER

    _, example = next(_blocks(sections["Smallest example"]))
    (tmp_path / "example.py").write_text(example, encoding="utf-8")
    run = subprocess.run([sys.executable, "example.py"], cwd=tmp_path, capture_output=True, text=True, check=False,
                         env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert run.returncode == 0, run.stderr

    options, excerpt = next(_blocks(sections["What you get"]))
    (file,) = tmp_path.glob(re.search(r":caption: (.*)", options).group(1).replace("\\*", "*"))
    generated = {line.strip() for line in file.read_text(encoding="utf-8").splitlines()}
    assert [line for line in excerpt.splitlines() if line.strip() not in generated | {"...", ""}] == []
