"""The backend's requirements must admit the SDK versions the backend is tested and shipped with."""

from importlib.metadata import version
from pathlib import Path

import pytest
from packaging.requirements import Requirement

import besser.utilities.web_modeling_editor.backend as backend_package

_REQUIREMENTS = Path(backend_package.__file__).parent / "requirements.txt"


def _requirement(name: str) -> Requirement:
    for line in _REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line and Requirement(line).name == name:
            return Requirement(line)
    raise AssertionError(f"{name} is not in {_REQUIREMENTS}")


def test_openai_requirement_admits_the_installed_sdk():
    # An upper cap below the installed release would downgrade the image's SDK.
    pytest.importorskip("openai")
    assert _requirement("openai").specifier.contains(version("openai"), prereleases=True)
