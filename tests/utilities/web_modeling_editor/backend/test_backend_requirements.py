"""The backend's requirements must admit the SDK versions the backend is tested and shipped with."""

import configparser
from importlib.metadata import version
from pathlib import Path

import pytest
from packaging.requirements import Requirement

import besser.utilities.web_modeling_editor.backend as backend_package

_REQUIREMENTS = Path(backend_package.__file__).parent / "requirements.txt"


def _requirement(name: str, requirements: Path = _REQUIREMENTS) -> Requirement:
    for line in requirements.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line and Requirement(line).name == name:
            return Requirement(line)
    raise AssertionError(f"{name} is not in {requirements}")


def test_openai_requirement_admits_the_installed_sdk():
    # An upper cap below the installed release would downgrade the image's SDK.
    pytest.importorskip("openai")
    assert _requirement("openai").specifier.contains(version("openai"), prereleases=True)


def test_httpx_is_not_capped_below_0_28():
    """``pip install besser`` could not share an environment with a package that needs httpx 0.28,
    for a TestClient shortcut no test uses any more."""
    library = Path(__file__).resolve().parents[4] / "requirements.txt"
    assert _requirement("httpx", library).specifier.contains("0.28.1")
    assert _requirement("httpx").specifier.contains("0.28.1")


def test_the_sql_reader_is_the_same_release_in_the_backend_and_the_library():
    """A release of sqlglot can change the syntax trees ``read_sql`` works on."""
    setup = configparser.ConfigParser()
    setup.read(Path(__file__).resolve().parents[4] / "setup.cfg", encoding="utf-8")
    assert _requirement("sqlglot") == Requirement(setup["options.extras_require"]["sql"].strip())
