"""How the ``besser`` commands write the user's files."""

import os
import stat
import subprocess
import sys

import pytest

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
