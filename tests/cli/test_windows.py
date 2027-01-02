"""What Windows brings, given to the command on any platform: pipes in a code page, files with a byte order
mark, paths with backslashes and shells without single quotes."""

import builtins
import json
import os
import subprocess
import sys
from pathlib import PureWindowsPath

import pytest

from besser.cli.commands import _test_argv
from besser.cli.output import ShownPath
from besser.cli.processes import run_bounded, shell_quoted
from tests.cli.conftest import LIBRARY_MODEL, PROJECT_EXPORT

BOM = "\ufeff"
# No letter of it is in cp1252, the code page of a pipe in western Windows.
JAPANESE_MODEL = LIBRARY_MODEL.replace('"Book"', '"図書"')


@pytest.fixture
def besser(besser_in_process):
    return besser_in_process


@pytest.fixture
def in_a_code_page(tmp_path):
    """Run ``besser`` with pipes that Python opens in cp1252; returns the bytes it writes."""
    def run(*args, stdin: bytes = b""):
        return subprocess.run([sys.executable, "-m", "besser", *args], cwd=tmp_path, input=stdin, timeout=120,
                              capture_output=True, check=False,
                              env={**os.environ, "PYTHONIOENCODING": "cp1252", "BESSER_OUTPUT": "full"})
    return run


def test_a_pipe_carries_utf_8_whatever_its_code_page(in_a_code_page, write):
    run = in_a_code_page("info", write("model.py", JAPANESE_MODEL))

    assert run.returncode == 0, run.stderr.decode()
    assert "図書" in run.stdout.decode("utf-8") and b"\r" not in run.stdout


def test_a_batch_on_standard_input_is_read_as_utf_8(in_a_code_page, write, tmp_path):
    write("model.py", LIBRARY_MODEL)
    run = in_a_code_page("model", "batch", stdin="add-class Café\n".encode("utf-8"))

    assert run.returncode == 0, run.stderr.decode()
    assert 'name="Café"' in (tmp_path / "model.py").read_text(encoding="utf-8")


def test_a_child_s_letters_are_read_as_it_writes_them(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")

    assert run_bounded([sys.executable, "-c", "print('café')"], tmp_path, 60)[1].strip() == "café"


@pytest.mark.parametrize("name, text", [("model.py", LIBRARY_MODEL), ("model.json", json.dumps(PROJECT_EXPORT))])
def test_a_model_may_start_with_a_byte_order_mark(besser, write, name, text):
    read = besser("validate", write(name, BOM + text))
    assert read.returncode == 0, read.stderr
    piped = besser("validate", "-", stdin=BOM + text)
    assert piped.returncode == 0, piped.stderr
    assert f"{name}: 1 model\n" in besser("validate", ".", "--exec-py").stdout


def test_the_other_files_a_command_reads_may_start_with_a_byte_order_mark(besser, write):
    write("model.py", LIBRARY_MODEL)
    write("besser.toml", BOM + 'model = "model.py"\n[output.api]\ngenerator = "python"\ndir = "api"\n')
    built = besser("build")
    assert built.returncode == 0, built.stderr
    write("changes.txt", BOM + "add-class Shelf\n")
    changed = besser("model", "batch", "changes.txt")
    assert changed.returncode == 0, changed.stderr


@pytest.fixture
def on_windows(monkeypatch):
    monkeypatch.setattr(os, "name", "nt")


def test_the_test_command_keeps_the_backslashes_of_a_path(on_windows, monkeypatch):
    monkeypatch.setattr("besser.cli.commands.shutil.which", {"npm": r"C:\node\npm.cmd"}.get)

    assert _test_argv(r'.venv\Scripts\python -m pytest -k "not slow"') == [
        r".venv\Scripts\python", "-m", "pytest", "-k", "not slow"]
    assert _test_argv("npm test") == [r"C:\node\npm.cmd", "test"]
    assert _test_argv("python -m pytest")[0] == sys.executable


def test_a_command_to_type_has_the_quotes_every_shell_of_windows_reads(on_windows):
    assert shell_quoted("My shop.py") == '"My shop.py"'
    assert shell_quoted("shop.py") == "shop.py"


def test_a_message_shows_a_path_with_forward_slashes():
    assert ShownPath.__format__(PureWindowsPath(r"models\shop.py"), "") == "models/shop.py"


def _open_in_a_code_page(file, mode="r", *args, **options):
    """``open`` with the encoding a western Windows gives a text file opened without one."""
    if "b" not in mode and not args:
        options.setdefault("encoding", "cp1252")
    return builtins.open(file, mode, *args, **options)


def test_the_compose_file_of_a_web_app_is_utf_8(besser, monkeypatch, tmp_path):
    monkeypatch.setattr("besser.generators.web_app.web_app_generator.open", _open_in_a_code_page, raising=False)
    besser("new", "model.py", "--kind", "gui")
    model = tmp_path / "model.py"
    model.write_text(model.read_text(encoding="utf-8").replace("Library", "Bibliothèque"), encoding="utf-8")
    run = besser("generate", "web_app", "model.py", "-o", "app")

    assert run.returncode == 0, run.stderr
    assert "Bibliothèque" in (tmp_path / "app" / "docker-compose.yml").read_text(encoding="utf-8")


def test_the_cluster_settings_are_read_as_utf_8(besser, monkeypatch, tmp_path):
    monkeypatch.setattr("besser.generators.terraform.terraform_generator.open", _open_in_a_code_page, raising=False)
    besser("new", "model.py", "--kind", "deployment")
    (tmp_path / "cluster.conf").write_text(BOM + 'project = "café"\n', encoding="utf-8")
    run = besser("generate", "terraform", "model.py", "-o", "infra")

    assert run.returncode == 0, run.stderr
    written = [path.read_text(encoding="utf-8") for path in (tmp_path / "infra").rglob("*.tf")]
    assert any('project = "café"' in text for text in written) and not any(BOM in text for text in written)
