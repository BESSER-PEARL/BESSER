"""Phase 3 snapshot and restore never follow a link the run's shell planted.

The run folder, the snapshot inside it and the staging folder a new snapshot is
built in are all writable by the confined shell, which can plant links while
the worker copies. A followed link copies an outside file (``/proc/self/environ``:
the worker's LLM credentials) into the run, or writes the run's files to an
outside path. Each swap happens at a fixed point of the copy.
"""
import os
import shutil

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, PrimitiveDataType, Property
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator, _SNAPSHOT_DIR
from besser.spec_driven_agent.providers.llm_client import UsageTracker

pytestmark = pytest.mark.skipif(
    not hasattr(os, "fwalk"), reason="closed only where os.fwalk exists (the Linux host)")

SECRET = "outside-the-run"


class _MockClient:
    model = "mock-model"
    usage = UsageTracker("mock-model")

    def chat(self, system, messages, tools):
        return {"stop_reason": "end_turn", "content": []}


@pytest.fixture
def run(tmp_path):
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "secret.txt").write_text(SECRET, encoding="utf-8")
    run = tmp_path / "run"
    (run / "web_app").mkdir(parents=True)
    (run / "web_app" / "main.py").write_text("x = 1\n", encoding="utf-8")
    (run / "README.md").write_text("readme\n", encoding="utf-8")
    return run


@pytest.fixture
def orch(run):
    user = Class(name="User")
    user.attributes = {Property(name="id", type=PrimitiveDataType("int"), is_id=True)}
    return LLMOrchestrator(llm_client=_MockClient(), domain_model=DomainModel(name="M", types={user}),
                           output_dir=str(run))


def _at_the_copy_of(monkeypatch, folder, name, action):
    """Run ``action`` once, just before ``folder/name`` is read for a copy:
    at ``shutil.copy2`` (a copy by path) or at its open by ``dir_fd``."""
    fired = []
    real_copy2, real_open = shutil.copy2, os.open

    def fire():
        if not fired:
            fired.append(True)
            action()

    def copy2(src, dst, *args, **kwargs):
        if os.path.normpath(str(src)) == os.path.join(str(folder), name):
            fire()
        return real_copy2(src, dst, *args, **kwargs)

    def open_(path, flags, *args, **kwargs):
        if path == name and kwargs.get("dir_fd") is not None and not flags & os.O_CREAT:
            fire()
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(shutil, "copy2", copy2)
    monkeypatch.setattr(os, "open", open_)
    return fired


def _swap_for_link(path, target):
    path.unlink()
    os.symlink(target, path)


def _holding_secret(root):
    found = []
    for folder, _dirs, names in os.walk(root):
        for name in names:
            path = os.path.join(folder, name)
            if not os.path.islink(path):
                with open(path, encoding="utf-8", errors="replace") as handle:
                    if SECRET in handle.read():
                        found.append(os.path.relpath(path, root))
    return found


def test_the_snapshot_does_not_copy_a_top_level_file_swapped_for_a_link(orch, run, tmp_path, monkeypatch):
    readme = run / "README.md"
    fired = _at_the_copy_of(monkeypatch, run, "README.md",
                            lambda: _swap_for_link(readme, tmp_path / "outside" / "secret.txt"))

    # The copy refuses the link, so this snapshot is not taken.
    assert orch._create_snapshot() is False

    assert fired and readme.is_symlink()
    assert _holding_secret(run) == []


def test_the_snapshot_does_not_write_through_a_link_planted_in_its_staging_folder(orch, run, tmp_path,
                                                                                    monkeypatch):
    victim = tmp_path / "outside" / "secret.txt"
    real_mkdir = os.mkdir

    def mkdir_then_plant(path, *args, **kwargs):
        real_mkdir(path, *args, **kwargs)
        made = os.path.normpath(os.path.join(str(run), ".besser_snapshot_staging", "web_app"))
        if os.path.normpath(str(path)) == made:
            os.symlink(victim, os.path.join(made, "main.py"))

    monkeypatch.setattr(os, "mkdir", mkdir_then_plant)
    orch._create_snapshot()

    assert victim.read_text(encoding="utf-8") == SECRET
    assert (run / _SNAPSHOT_DIR / "web_app" / "main.py").read_text(encoding="utf-8") == "x = 1\n"


def test_the_restore_does_not_copy_a_top_level_file_swapped_for_a_link(orch, run, tmp_path, monkeypatch):
    orch._create_snapshot()
    snapshot_readme = run / _SNAPSHOT_DIR / "README.md"
    fired = _at_the_copy_of(monkeypatch, run / _SNAPSHOT_DIR, "README.md",
                            lambda: _swap_for_link(snapshot_readme, tmp_path / "outside" / "secret.txt"))

    # The copy refuses the link: the restore fails and the tree stays as it was.
    assert orch._restore_snapshot() is False

    assert fired and snapshot_readme.is_symlink()
    assert _holding_secret(run) == []


def test_the_restore_does_not_write_through_a_link_planted_in_the_run(orch, run, tmp_path, monkeypatch):
    victim = tmp_path / "outside" / "secret.txt"
    orch._create_snapshot()
    (run / "README.md").write_text("phase 3\n", encoding="utf-8")
    # Planted after the restore parked the current tree, before it copies README.md back.
    fired = _at_the_copy_of(monkeypatch, run / _SNAPSHOT_DIR, "README.md",
                            lambda: os.symlink(victim, run / "README.md"))

    assert orch._restore_snapshot() is True

    assert fired
    assert victim.read_text(encoding="utf-8") == SECRET
    assert not (run / "README.md").is_symlink()
    assert (run / "README.md").read_text(encoding="utf-8") == "readme\n"


def test_a_snapshot_folder_replaced_by_a_link_is_not_restored_from(orch, run, tmp_path):
    # No race needed: the shell replaces .besser_snapshot before a rollback
    # (a link to /proc/self copies the worker's environ into the run).
    os.symlink(tmp_path / "outside", run / _SNAPSHOT_DIR)

    restored = orch._restore_snapshot()

    assert _holding_secret(run) == []
    assert (run / "web_app" / "main.py").read_text(encoding="utf-8") == "x = 1\n"
    assert restored is False
