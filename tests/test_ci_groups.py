"""The groups CI splits the suite into (``.github/scripts/test_groups.py``) hold every test file once."""

import importlib.util
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _files_of(arguments):
    """The test files pytest collects for ``arguments``: paths, and folders without their ``--ignore``."""
    ignored = [ROOT / argument.partition("=")[2] for argument in arguments if argument.startswith("--ignore=")]
    paths = [ROOT / argument for argument in arguments if not argument.startswith("--")]
    files = {file for path in paths for file in ([path] if path.is_file() else path.rglob("*.py"))
             if file.name.startswith("test_") or file.name.endswith("_test.py")}
    return {file for file in files if not any(file.is_relative_to(path) for path in ignored)}


def test_every_test_file_is_in_exactly_one_group_of_the_workflow(monkeypatch):
    monkeypatch.chdir(ROOT)  # the script runs from the root and names its paths from there
    spec = importlib.util.spec_from_file_location("test_groups", ROOT / ".github/scripts/test_groups.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    groups = workflow["jobs"]["test"]["strategy"]["matrix"]["part"]

    held = Counter(file for group in groups for file in _files_of(script.inputs(group)))

    assert held == Counter(_files_of(["tests"]))
