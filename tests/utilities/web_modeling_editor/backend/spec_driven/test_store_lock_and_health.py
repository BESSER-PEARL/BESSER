"""One writer per run store, and a ``/health`` that says when the service cannot work.

Before, a second process opening the same SQLite run store marked the first
process's live runs ``interrupted`` (nothing stopped two openers), and
``/health`` answered 200 even when the worker's shell sandbox could not start.
"""

from __future__ import annotations

import logging
import sqlite3
import subprocess
import sys
import textwrap

import pytest

from besser.utilities.web_modeling_editor.backend import backend
from besser.utilities.web_modeling_editor.backend.services.spec_driven.run_manager import (
    RunStoreLocked,
    SqliteRunEventStore,
)
from besser.utilities.web_modeling_editor.backend.settings import get_settings

_RUN_ID = "e" * 32
#: Long enough for a cold interpreter to import the backend and open the store.
_CHILD_TIMEOUT_SECONDS = 120


def test_a_second_opener_is_refused_and_leaves_the_live_runs_alone(tmp_path):
    path = str(tmp_path / "runs.sqlite3")
    first = SqliteRunEventStore(path)
    try:
        first.begin_run(_RUN_ID)
        first.set_status(_RUN_ID, "running")

        with pytest.raises(RunStoreLocked):
            SqliteRunEventStore(path)

        assert first.get_run(_RUN_ID).status == "running"
    finally:
        first.close()

    # Closing releases the lock: the next start opens the store (and, as a
    # restart should, marks the orphaned run interrupted).
    restarted = SqliteRunEventStore(path)
    try:
        assert restarted.get_run(_RUN_ID).status == "interrupted"
    finally:
        restarted.close()


def test_closing_twice_is_harmless(tmp_path):
    store = SqliteRunEventStore(str(tmp_path / "runs.sqlite3"))
    store.close()
    store.close()


def test_another_process_holding_the_store_blocks_this_one(tmp_path):
    path = str(tmp_path / "runs.sqlite3")
    child_code = textwrap.dedent(
        """
        import sys
        from besser.utilities.web_modeling_editor.backend.services.spec_driven.run_manager import (
            SqliteRunEventStore,
        )
        store = SqliteRunEventStore(sys.argv[1])
        print("open", flush=True)
        sys.stdin.read()
        store.close()
        """
    )
    child = subprocess.Popen(
        [sys.executable, "-c", child_code, path],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert child.stdout.readline().strip() == "open"
        with pytest.raises(RunStoreLocked):
            SqliteRunEventStore(path)
        child.stdin.close()
        assert child.wait(timeout=_CHILD_TIMEOUT_SECONDS) == 0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()

    # The child exited: the kernel released its lock.
    store = SqliteRunEventStore(path)
    store.close()


def test_health_is_ok_with_shell_tools_off_even_without_a_sandbox(client, monkeypatch):
    # The backend container runs with shell tools off and has no sandbox.
    monkeypatch.setattr(get_settings(), "llm_enable_shell_tools", False)
    monkeypatch.setattr(backend, "sandbox_selftest_error", lambda: "bubblewrap (bwrap) is not installed")

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_is_ok_with_shell_tools_on_and_a_working_sandbox(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "llm_enable_shell_tools", True)
    monkeypatch.setattr(backend, "sandbox_selftest_error", lambda: None)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_is_unavailable_when_the_shell_sandbox_cannot_start(client, monkeypatch, caplog):
    reason = "setting up uid map: Permission denied"
    monkeypatch.setattr(get_settings(), "llm_enable_shell_tools", True)
    # A mandatory sandbox: a Linux host with the policy left at 'auto'.
    monkeypatch.setattr(backend, "sandbox_supported_platform", lambda: True)
    monkeypatch.delenv("BESSER_LLM_SHELL_SANDBOX", raising=False)
    monkeypatch.setattr(backend, "sandbox_selftest_error", lambda: reason)
    caplog.set_level(logging.WARNING, logger=backend.logger.name)

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "unavailable"}
    assert reason not in response.text
    assert any(reason in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize(
    ("supported_platform", "policy"),
    [(True, " Off "), (False, None)],
    ids=["linux-policy-off", "no-sandbox-platform"],
)
def test_health_is_ok_when_shell_commands_run_unconfined_by_design(
    client, monkeypatch, supported_platform, policy,
):
    # sandboxed_command() runs these unconfined, so a failing selftest does not
    # stop the worker from serving (review finding on S17).
    monkeypatch.setattr(get_settings(), "llm_enable_shell_tools", True)
    monkeypatch.setattr(backend, "sandbox_supported_platform", lambda: supported_platform)
    if policy is None:
        monkeypatch.delenv("BESSER_LLM_SHELL_SANDBOX", raising=False)
    else:
        monkeypatch.setenv("BESSER_LLM_SHELL_SANDBOX", policy)
    monkeypatch.setattr(backend, "sandbox_selftest_error", lambda: "bubblewrap (bwrap) is not installed")

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_is_unavailable_when_the_run_store_cannot_be_written(client, monkeypatch, spec_driven_runtime):
    monkeypatch.setattr(get_settings(), "llm_enable_shell_tools", False)
    spec_driven_runtime.durable_runs.store.close()

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "unavailable"}


def test_failed_init_releases_lock_fd(tmp_path):
    db_file = tmp_path / "runs.sqlite3"
    db_file.write_bytes(b"not a valid sqlite database at all")
    path = str(db_file)

    with pytest.raises(sqlite3.DatabaseError):
        SqliteRunEventStore(path)

    db_file.unlink()
    fresh = SqliteRunEventStore(path)
    try:
        assert fresh.writable() is True
    finally:
        fresh.close()
