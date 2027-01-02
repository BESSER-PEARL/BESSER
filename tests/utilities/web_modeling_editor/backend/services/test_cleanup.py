"""The hourly temp-dir sweep recognises every prefix the backend creates."""

import os
import time

import pytest

from besser.utilities.web_modeling_editor.backend.constants import constants
from besser.utilities.web_modeling_editor.backend.services import cleanup
from besser.utilities.web_modeling_editor.backend.settings import get_settings

_PREFIX_NAMES = [
    "TEMP_DIR_PREFIX",
    "AGENT_TEMP_DIR_PREFIX",
    "SMART_PUSH_TEMP_DIR_PREFIX",
    "CSV_TEMP_DIR_PREFIX",
    "LLM_TEMP_DIR_PREFIX",
    "USER_PROFILE_TEMP_DIR_PREFIX",
]


@pytest.mark.parametrize("name", _PREFIX_NAMES)
def test_every_temp_prefix_constant_is_swept(name):
    prefix = getattr(constants, name)
    assert prefix.startswith("besser_")
    assert prefix in constants.TEMP_DIR_PREFIXES
    assert prefix in cleanup._BESSER_TEMP_PREFIXES


def test_cleanup_removes_stale_current_and_legacy_dirs_only(tmp_path, monkeypatch):
    monkeypatch.setattr(cleanup.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(get_settings(), "llm_run_workspace_root", None)

    old = time.time() - 2 * 3600
    stale = [
        tmp_path / f"{constants.USER_PROFILE_TEMP_DIR_PREFIX}abc_x",
        tmp_path / f"{constants.AGENT_TEMP_DIR_PREFIX}abc_x",
        tmp_path / "user_profile_legacy_x",  # pre-rename prefix
    ]
    fresh = tmp_path / f"{constants.USER_PROFILE_TEMP_DIR_PREFIX}fresh_x"
    unrelated = tmp_path / "someone_elses_dir"
    for path in (*stale, fresh, unrelated):
        path.mkdir()
    for path in (*stale, unrelated):
        os.utime(path, (old, old))

    cleanup.cleanup_old_temp_files(max_age_hours=1)

    for path in stale:
        assert not path.exists(), path.name
    assert fresh.is_dir()
    assert unrelated.is_dir()


def _run_folders(root, run_id, *, finished, age_hours):
    """The folders a run leaves in the run root, all ``age_hours`` old: ``{kind: path}``."""
    workspace = root / f"{constants.LLM_TEMP_DIR_PREFIX}{run_id * 32}_abcd1234"
    folders = {"workspace": workspace, "home": root / f"{workspace.name}.sandbox-home",
               "seal": root / f"{workspace.name}.seal"}
    if finished:
        folders["download"] = root / f"{workspace.name}.download"
    for path in folders.values():
        path.mkdir()
    if finished:
        (folders["download"] / "manifest.json").write_text("{}", encoding="utf-8")
    then = time.time() - age_hours * 3600
    for path in folders.values():
        os.utime(path, (then, then))
    return folders


def _kept(folders):
    return {kind for kind, path in folders.items() if path.exists()}


@pytest.mark.parametrize("download_hours, archive_hours, age_hours, kept", [
    (30 * 24, 30 * 24, 25, {"workspace", "home", "seal", "download"}),
    (30 * 24, 30 * 24, 31 * 24, set()),
    (3, 30 * 24, 25, {"download"}),
    # The defaults, and lifetimes shorter than the cleanup: a day, as before.
    (3, 24, 25, set()),
    (1, 2, 23, {"workspace", "home", "seal", "download"}),
])
def test_a_finished_run_is_kept_for_its_configured_lifetimes(
        tmp_path, monkeypatch, download_hours, archive_hours, age_hours, kept):
    settings = get_settings()
    monkeypatch.setattr(settings, "llm_run_workspace_root", str(tmp_path))
    monkeypatch.setattr(settings, "llm_download_ttl_seconds", download_hours * 3600)
    monkeypatch.setattr(settings, "llm_archive_ttl_seconds", archive_hours * 3600)
    finished = _run_folders(tmp_path, "a", finished=True, age_hours=age_hours)
    unfinished = _run_folders(tmp_path, "b", finished=False, age_hours=age_hours)

    cleanup.cleanup_old_temp_files()

    assert _kept(finished) == kept
    # Nothing else removes a failed run's workspace, so it never lives longer than a day.
    assert _kept(unfinished) == ({"workspace", "home", "seal"} if age_hours < 24 else set())
