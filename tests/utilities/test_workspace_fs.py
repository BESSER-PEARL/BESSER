"""``copytree_plain`` and ``copy_plain_file`` never follow a link swapped in during the copy.

The worker's shell keeps writing a run folder while the backend copies it (a
push to GitHub, a test-link upload, a Phase 3 snapshot), so a folder or file
checked as plain can be replaced by a link before it is copied, and a link can
be planted in a destination the shell can write. Each swap below happens at a
fixed point of the copy instead of in a racing thread.
"""
import errno
import os
import shutil
import stat
import threading

import pytest

from besser.utilities.workspace_fs import copy_plain_file, copytree_plain

pytestmark = pytest.mark.skipif(
    not hasattr(os, "fwalk"), reason="closed only where os.fwalk exists (the Linux host)")

SECRET = "outside-the-run"


@pytest.fixture
def run(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text(SECRET, encoding="utf-8")
    run = tmp_path / "run"
    (run / "web_app" / "sub").mkdir(parents=True)
    (run / "web_app" / "sub" / "ok.txt").write_text("ok", encoding="utf-8")
    (run / "web_app" / "main.py").write_text("x = 1\n", encoding="utf-8")
    return run


def _swap_for_link(path, target):
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    os.symlink(target, path)


def _after_mkdir(monkeypatch, name, action):
    """Run ``action`` right after the copy creates a destination folder called
    ``name``, by path (``os.makedirs`` calls ``os.mkdir``) or by ``dir_fd``."""
    real_mkdir = os.mkdir

    def mkdir_then_act(path, *args, **kwargs):
        real_mkdir(path, *args, **kwargs)
        if os.path.basename(os.path.normpath(path)) == name:
            action()

    monkeypatch.setattr(os, "mkdir", mkdir_then_act)


def _copied(root):
    found = {}
    for folder, _dirs, names in os.walk(root):
        for name in names:
            with open(os.path.join(folder, name), encoding="utf-8") as handle:
                found[os.path.relpath(os.path.join(folder, name), root)] = handle.read()
    return found


SWAPS = [  # (entry of web_app/ that becomes a link, its target, what is still copied)
    ("sub", "outside", {"web_app/main.py": "x = 1\n"}),
    ("main.py", "outside/secret.txt", {"web_app/sub/ok.txt": "ok"}),
]


@pytest.mark.parametrize("swapped, target, expected", SWAPS)
def test_an_entry_swapped_after_its_folder_was_listed_is_dropped(tmp_path, run, monkeypatch,
                                                                  swapped, target, expected):
    # The copy creates web_app/ in the destination after listing and checking
    # the source web_app/, and before copying what is in it.
    dst = tmp_path / "copy"
    victim = run / "web_app" / swapped

    def swap_once():
        if not victim.is_symlink():
            _swap_for_link(victim, tmp_path / target)

    _after_mkdir(monkeypatch, "web_app", swap_once)
    copytree_plain(str(run), str(dst))

    assert victim.is_symlink()
    assert _copied(dst) == expected


@pytest.mark.parametrize("swapped, target, expected", SWAPS)
def test_an_entry_swapped_just_before_it_is_opened_is_dropped(tmp_path, run, monkeypatch,
                                                              swapped, target, expected):
    # The narrowest window: after the entry's own check, at the open itself.
    dst = tmp_path / "copy"
    victim = run / "web_app" / swapped
    real_open = os.open

    def swap_then_open(path, flags, *args, **kwargs):
        if path == swapped and kwargs.get("dir_fd") is not None and not victim.is_symlink():
            _swap_for_link(victim, tmp_path / target)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", swap_then_open)
    copytree_plain(str(run), str(dst))

    assert victim.is_symlink()
    assert _copied(dst) == expected


def test_a_fifo_is_skipped_without_blocking(tmp_path, run):
    os.mkfifo(run / "web_app" / "pipe")
    done = []
    worker = threading.Thread(
        target=lambda: done.append(copytree_plain(str(run), str(tmp_path / "copy"))), daemon=True)
    worker.start()
    worker.join(5)

    assert done, "copytree_plain blocked on a FIFO"
    assert sorted(_copied(tmp_path / "copy")) == ["web_app/main.py", "web_app/sub/ok.txt"]


def test_mode_and_mtime_are_kept(tmp_path, run):
    # A push to GitHub reads the executable bit from the copy.
    script = run / "web_app" / "start.sh"
    script.write_text("#!/bin/sh\n", encoding="utf-8")
    script.chmod(0o755)
    os.utime(script, ns=(1_000_000_000, 2_000_000_000))

    copytree_plain(str(run), str(tmp_path / "copy"))

    copied = os.stat(tmp_path / "copy" / "web_app" / "start.sh")
    assert stat.S_IMODE(copied.st_mode) == 0o755
    assert copied.st_mtime_ns == 2_000_000_000


# The destination can be shell-writable too: a Phase 3 snapshot is staged in the
# run folder, and a restore writes back into it.

@pytest.mark.parametrize("dirs_exist_ok", [False, True])
def test_a_file_link_planted_in_the_destination_is_replaced_not_written_through(tmp_path, run, monkeypatch,
                                                                               dirs_exist_ok):
    victim = tmp_path / "outside" / "secret.txt"
    dst = tmp_path / "copy"
    planted = dst / "web_app" / "main.py"
    _after_mkdir(monkeypatch, "web_app", lambda: os.symlink(victim, planted))

    copytree_plain(str(run), str(dst), dirs_exist_ok=dirs_exist_ok)

    assert victim.read_text(encoding="utf-8") == SECRET
    assert not planted.is_symlink()
    assert planted.read_text(encoding="utf-8") == "x = 1\n"


def test_a_folder_link_planted_in_the_destination_is_not_entered(tmp_path, run, monkeypatch):
    # dirs_exist_ok (a push, a seed, a restore) keeps a real folder already
    # there; a link to a folder is not one.
    outside = tmp_path / "outside"
    dst = tmp_path / "copy"
    _after_mkdir(monkeypatch, "web_app", lambda: os.symlink(outside, dst / "web_app" / "sub"))

    try:
        copytree_plain(str(run), str(dst), dirs_exist_ok=True)
        failure = None
    except shutil.Error as exc:
        failure = exc

    assert sorted(os.listdir(outside)) == ["secret.txt"]
    assert failure is not None and "sub" in str(failure)
    assert (dst / "web_app" / "main.py").read_text(encoding="utf-8") == "x = 1\n"


def test_a_folder_that_cannot_be_created_is_reported_as_shutil_error(tmp_path, run, monkeypatch):
    real_mkdir = os.mkdir

    def no_space_for_sub(path, *args, **kwargs):
        if os.path.basename(os.path.normpath(path)) == "sub":
            raise OSError(errno.ENOSPC, "No space left on device", path)
        real_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", no_space_for_sub)
    with pytest.raises(shutil.Error, match="No space left"):
        copytree_plain(str(run), str(tmp_path / "copy"))

    # The rest is still copied, as shutil.copytree does.
    assert _copied(tmp_path / "copy") == {"web_app/main.py": "x = 1\n"}


def test_a_missing_source_creates_no_destination(tmp_path):
    with pytest.raises(FileNotFoundError):
        copytree_plain(str(tmp_path / "absent"), str(tmp_path / "copy"))

    assert not (tmp_path / "copy").exists()


def test_copy_plain_file_keeps_mode_and_mtime(tmp_path, run):
    source = run / "start.sh"
    source.write_text("#!/bin/sh\n", encoding="utf-8")
    source.chmod(0o755)
    os.utime(source, ns=(1_000_000_000, 2_000_000_000))

    copy_plain_file(str(source), str(tmp_path / "start.sh"))

    copied = os.stat(tmp_path / "start.sh")
    assert (tmp_path / "start.sh").read_text(encoding="utf-8") == "#!/bin/sh\n"
    assert stat.S_IMODE(copied.st_mode) == 0o755
    assert copied.st_mtime_ns == 2_000_000_000


def test_copy_plain_file_skips_a_source_swapped_for_a_link_at_its_open(tmp_path, run, monkeypatch):
    source = run / "web_app" / "main.py"
    real_open = os.open

    def swap_then_open(path, flags, *args, **kwargs):
        if path == "main.py" and not flags & os.O_CREAT and not source.is_symlink():
            _swap_for_link(source, tmp_path / "outside" / "secret.txt")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", swap_then_open)
    copy_plain_file(str(source), str(tmp_path / "main.py"))

    assert source.is_symlink()
    assert not (tmp_path / "main.py").exists()


def test_copy_plain_file_replaces_a_link_at_the_destination(tmp_path, run):
    victim = tmp_path / "outside" / "secret.txt"
    os.symlink(victim, tmp_path / "main.py")

    copy_plain_file(str(run / "web_app" / "main.py"), str(tmp_path / "main.py"))

    assert victim.read_text(encoding="utf-8") == SECRET
    assert not (tmp_path / "main.py").is_symlink()
    assert (tmp_path / "main.py").read_text(encoding="utf-8") == "x = 1\n"


def test_copy_plain_file_skips_an_absent_or_special_source(tmp_path, run):
    os.mkfifo(run / "pipe")

    copy_plain_file(str(run / "absent.txt"), str(tmp_path / "absent.txt"))
    copy_plain_file(str(run / "pipe"), str(tmp_path / "pipe"))

    assert sorted(os.listdir(tmp_path)) == ["outside", "run"]
