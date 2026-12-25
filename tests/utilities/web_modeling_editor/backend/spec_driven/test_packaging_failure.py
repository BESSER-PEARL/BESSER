"""A finished run whose packaging fails keeps its files, and stays there to edit and to push."""

import asyncio
import errno
import os
import shutil
import zipfile

import pytest

from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    SmartGenerationRunner,
    SmartRunRegistry,
    modify_base,
    run_download_dir,
)
from besser.utilities.web_modeling_editor.backend.settings import get_settings
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven.test_runner import (
    _build_request,
    _collect_frames,
    _FakeClient,
    _FakeOrchestrator,
    _MultiFileOrchestrator,
    _parse_frame,
)


@pytest.fixture(autouse=True)
def run_root(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "llm_run_workspace_root", str(tmp_path))
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
    return tmp_path


def _run(monkeypatch, orchestrator):
    monkeypatch.setattr(runner_module, "LLMOrchestrator", orchestrator)
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    return runner, [_parse_frame(frame) for frame in asyncio.run(_collect_frames(runner))]


def _blocked(base):
    """``base``, in a run whose download cannot be written: a folder has its name."""
    class Blocked(base):
        def run(self, instructions):
            out = super().run(instructions)
            os.makedirs(os.path.join(run_download_dir(out), runner_module._DOWNLOAD_ARTIFACT_NAME))
            return out
    return Blocked


@pytest.mark.parametrize("orchestrator, kept", [
    (_MultiFileOrchestrator, "app/main.py"), (_FakeOrchestrator, "main.py")])
def test_a_run_whose_download_cannot_be_written_keeps_its_files(monkeypatch, orchestrator, kept):
    runner, events = _run(monkeypatch, _blocked(orchestrator))

    assert events[-1]["event"] == "done"
    assert events[-1]["incomplete"] is True and events[-1]["unverified"] is False
    assert "Its files are kept" in events[-1]["incompleteReason"]
    assert events[-1]["fileCount"] >= 1
    assert [e["code"] for e in events if e["event"] == "error"] == ["INCOMPLETE"]
    assert os.path.isfile(os.path.join(runner.temp_dir, kept))
    # Another process (the backend, for a worker's run) finds it to push or edit it.
    entry = asyncio.run(SmartRunRegistry().get(runner.run_id))
    assert modify_base(entry) == (runner.temp_dir, None)


def test_a_full_disk_while_zipping_frees_what_was_installed_and_zips_again(monkeypatch):
    class Installed(_MultiFileOrchestrator):
        def run(self, instructions):
            out = super().run(instructions)
            os.makedirs(os.path.join(out, "node_modules", "react"))
            return out

    real_copy = shutil.copyfileobj

    def full_while_installed(src, dst, *args):
        if isinstance(dst, zipfile._ZipWriteFile) and any(
                os.path.isdir(os.path.join(folder, "node_modules")) for folder in workspaces()):
            dst.write(b"cut")
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_copy(src, dst, *args)

    def workspaces():
        base = get_settings().llm_run_workspace_root
        return [os.path.join(base, name) for name in os.listdir(base)]

    monkeypatch.setattr(shutil, "copyfileobj", full_while_installed)
    runner, events = _run(monkeypatch, Installed)

    assert events[-1]["event"] == "done"
    assert not [e for e in events if e["event"] == "error"]
    entry = asyncio.run(current_runtime().registry.get(runner.run_id))
    with zipfile.ZipFile(entry.file_path) as archive:
        assert archive.read("app/main.py") == b"# main\nprint('hi')\n"
        assert archive.testzip() is None


def test_a_failure_before_the_secret_scrub_ends_offers_nothing_but_deletes_nothing(monkeypatch):
    def broken(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(runner_module, "scrub_secret_files", broken)
    runner, events = _run(monkeypatch, _MultiFileOrchestrator)

    assert (events[-1]["event"], events[-1]["code"]) == ("error", "INTERNAL")
    assert os.path.isfile(os.path.join(runner.temp_dir, "app", "main.py"))
    assert asyncio.run(SmartRunRegistry().get(runner.run_id)) is None
    assert asyncio.run(current_runtime().registry.get(runner.run_id)) is None


def test_a_recipe_that_cannot_be_redacted_is_not_kept(monkeypatch):
    """A push and an edit carry the file: the text from before the redaction must not stay in it."""
    real_write = runner_module.write_atomic_plain

    def full_disk(path, *args, **kwargs):
        if os.path.basename(path) == runner_module.RECIPE_FILENAME:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_write(path, *args, **kwargs)

    monkeypatch.setattr(runner_module, "write_atomic_plain", full_disk)
    runner, events = _run(monkeypatch, _blocked(_MultiFileOrchestrator))

    assert events[-1]["event"] == "done"
    assert not os.path.exists(os.path.join(runner.temp_dir, runner_module.RECIPE_FILENAME))
    assert os.path.isfile(os.path.join(runner.temp_dir, "app", "main.py"))
