"""How the ``besser`` commands write the user's files."""

import os
import stat
import subprocess
import sys

import pytest

from besser.cli import commands, files
from besser.cli.main import build_parser, parse_operations

posix = pytest.mark.skipif(os.name == "nt", reason="POSIX file limits, permissions and links")
_LIMIT = 512  # bytes a file may have in the runs on a "full disk"


def _on_a_full_disk(folder, *args):
    import resource

    return subprocess.run([sys.executable, "-m", "besser", *args], cwd=folder, capture_output=True, text=True,
                          timeout=120, check=False,
                          preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (_LIMIT, _LIMIT)))


@posix
@pytest.mark.parametrize("args", [
    ("model", "-f", "library.py", "add-class", "Shelf", "label:str"),
    ("new", "library.py", "--force"),
    ("convert", "export.json", "-o", "library.py"),
])
def test_a_full_disk_leaves_the_model_as_it_was(besser, model, write, tmp_path, args):
    assert besser("convert", model, "-o", "export.json").returncode == 0
    before = (tmp_path / model).read_bytes()
    listed = sorted(os.listdir(tmp_path))
    run = _on_a_full_disk(tmp_path, *args)
    assert run.returncode == 1, run.stderr
    assert "Traceback" not in run.stderr
    assert (tmp_path / model).read_bytes() == before
    assert sorted(os.listdir(tmp_path)) == listed


@posix
def test_a_full_disk_leaves_the_agent_guide_as_it_was(besser, tmp_path):
    besser("init", ".")
    agents = tmp_path / "AGENTS.md"
    mine = "My own rules.\n" * 100 + agents.read_text(encoding="utf-8").replace("## BESSER", "## Old BESSER")
    agents.write_text(mine, encoding="utf-8")
    _on_a_full_disk(tmp_path, "init", ".")
    assert agents.read_text(encoding="utf-8") == mine


@posix
def test_an_edit_keeps_the_permissions_and_the_link_of_the_model(besser, model, tmp_path):
    real, link = tmp_path / model, tmp_path / "link.py"
    real.chmod(0o640)
    link.symlink_to(real)
    assert besser("model", "-f", "link.py", "add-class", "Shelf", "label:str").returncode == 0
    assert link.is_symlink()
    assert "Shelf" in real.read_text(encoding="utf-8")
    assert stat.S_IMODE(real.stat().st_mode) == 0o640


@posix
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes read-only files")
def test_a_read_only_model_is_not_replaced(besser, model, tmp_path):
    (tmp_path / model).chmod(0o444)
    before = (tmp_path / model).read_bytes()
    run = besser("model", "-f", model, "add-class", "Shelf", "label:str")
    assert run.returncode == 1
    assert "Permission denied" in run.stderr
    assert (tmp_path / model).read_bytes() == before


@posix
def test_a_new_file_gets_the_usual_permissions(besser, tmp_path):
    (tmp_path / "plain").write_text("")
    besser("new", "model.py")
    assert stat.S_IMODE((tmp_path / "model.py").stat().st_mode) == stat.S_IMODE((tmp_path / "plain").stat().st_mode)


# ── several commands at the same time ───────────────────────────────────────


def _start(folder, *args):
    return subprocess.Popen([sys.executable, "-m", "besser", *args], cwd=folder, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def test_edits_made_at_the_same_time_all_land(besser, model, tmp_path):
    names = [f"Shelf{number}" for number in range(6)]
    listed = sorted(os.listdir(tmp_path))
    runs = [_start(tmp_path, "model", "-f", model, "add-class", name, "label:str") for name in names]
    assert [run.communicate(timeout=120)[1] for run in runs] == [""] * len(runs)
    assert [run.returncode for run in runs] == [0] * len(runs)
    text = (tmp_path / model).read_text(encoding="utf-8")
    assert [name for name in names if f'name="{name}"' not in text] == []
    assert sorted(os.listdir(tmp_path)) == listed


@pytest.fixture
def held(tmp_path):
    """Another process that holds the lock of a file of ``tmp_path``."""
    processes = []

    def hold(name):
        process = subprocess.Popen(
            [sys.executable, "-c", "import sys\nfrom besser.cli.files import locked\n"
             f"with locked({name!r}):\n    print('held', flush=True)\n    sys.stdin.read()"],
            cwd=tmp_path, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        processes.append(process)
        assert process.stdout.readline() == "held\n"
        return process

    yield hold
    for process in processes:
        process.kill()
        process.communicate()


@pytest.mark.parametrize("command", ["model", "new", "convert", "build", "generate"])
def test_a_command_waits_a_bounded_time_for_another(besser, model, write, tmp_path, monkeypatch, held, command):
    write("besser.toml", f'[output.app]\ngenerator = "python"\nmodel = "{model}"\ndir = "app"\n')
    besser("convert", model, "-o", "export.json")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(files, "_LOCK_SECONDS", 0)
    run, name = {
        "model": (lambda: commands.model(parse_operations(["add-class Shelf"], "-", build_parser()), model), model),
        "new": (lambda: commands.new(model, force=True), model),
        "convert": (lambda: commands.convert("export.json", model), model),
        "build": (commands.build, "besser.toml"),
        "generate": (lambda: commands.generate("python", model, "app", []), "app"),
    }[command]
    before = (tmp_path / model).read_bytes()
    held(name)
    result = run()
    assert result.exit_code == 1
    assert "another besser command has been working on" in result.errors[0]
    assert (tmp_path / model).read_bytes() == before
    assert not list(tmp_path.glob("app/*.py"))


def test_the_lock_of_a_killed_command_is_released(tmp_path, monkeypatch, held):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(files, "_LOCK_SECONDS", 5)
    process = held("model.py")
    process.kill()
    process.wait()
    with files.locked("model.py"):
        pass
    assert os.listdir(tmp_path) == []


def test_a_file_saved_by_an_editor_meanwhile_is_not_overwritten(model, tmp_path, monkeypatch):
    path = tmp_path / model
    monkeypatch.chdir(tmp_path)
    run_operation = commands.run_operation

    def save_then_run(*args):
        path.write_text(path.read_text(encoding="utf-8") + "# mine\n", encoding="utf-8")
        return run_operation(*args)

    monkeypatch.setattr(commands, "run_operation", save_then_run)
    result = commands.model(parse_operations(["add-class Shelf"], "-", build_parser()), model)
    assert result.exit_code == 1
    assert "changed by another program" in result.errors[0]
    assert path.read_text(encoding="utf-8").endswith("# mine\n")
    assert "Shelf" not in path.read_text(encoding="utf-8")


def test_a_file_another_process_reads_is_replaced_once_it_is_closed(tmp_path, monkeypatch):
    """Windows refuses until then; edits made at the same time failed with "Access is denied"."""
    refusals = [PermissionError(13, "Access is denied")] * 2
    write = files.write_atomic_plain_bytes

    def refusing(*args, **options):
        if refusals:
            raise refusals.pop()
        write(*args, **options)

    monkeypatch.setattr(files, "write_atomic_plain_bytes", refusing)
    monkeypatch.setattr(files, "_reader_seconds", lambda: 5)
    files.write_file(tmp_path / "model.py", "x = 1\n")
    assert (tmp_path / "model.py").read_text() == "x = 1\n"
