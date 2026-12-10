"""What the app writes while the agent test-runs it is not part of the app.

The probe boots the generated backend inside the workspace. An app that
creates a signing key or an upload folder on startup leaves those files beside
its source, and a key delivered that way is shared by every deployment built
from the download. The probe records the files that appear under the backend
while it runs the app, each with its size and modification time; the run
deletes them before it describes and packages the output.

The record is written inside the sandbox, so the run trusts none of it: it
deletes only an unchanged file under the backend folder it finds itself, that
no generator or write tool wrote and that was not there when the run started.
"""
import json
import logging
import os
import subprocess
import sys

import pytest

from besser.spec_driven_agent.agent import runbook
from besser.spec_driven_agent.agent.runbook import (
    PROBE_FILENAME,
    PROBE_SCRIPT,
    RUNTIME_FILES_FILENAME,
    install_probe,
    remove_app_runtime_files,
)
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.state.checkpoint import load_checkpoint, save_checkpoint

KEY = "backend/data/signing.key"


def _backend(workspace, folder="backend"):
    backend = workspace / folder
    backend.mkdir(parents=True, exist_ok=True)
    (backend / "main_api.py").write_text("app = None\n", encoding="utf-8")
    (backend / "sql_alchemy.py").write_text("", encoding="utf-8")
    return backend


def _write(workspace, rel, text="0f1e2d3c" * 8):
    path = workspace / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _stat(workspace, rel):
    info = os.stat(workspace / rel)
    return [info.st_size, info.st_mtime_ns]


def _note(workspace, *rels, **explicit):
    """Write the probe's record: ``rels`` with their real size and time, ``explicit`` as given."""
    files = {rel: _stat(workspace, rel) for rel in rels}
    files.update(explicit)
    (workspace / RUNTIME_FILES_FILENAME).write_text(json.dumps({"files": files, "overflow": 0}), encoding="utf-8")


def _probe_functions(workspace):
    """The probe script loaded in-process: its functions run, nothing boots."""
    namespace = {"__file__": str(workspace / PROBE_FILENAME), "__name__": "besser_probe"}
    exec(compile(PROBE_SCRIPT, PROBE_FILENAME, "exec"), namespace)
    return namespace


def _record(workspace):
    return json.loads((workspace / RUNTIME_FILES_FILENAME).read_text(encoding="utf-8"))


def _tree(workspace):
    return sorted(
        os.path.relpath(os.path.join(root, name), workspace).replace("\\", "/")
        for root, _, names in os.walk(workspace) for name in names if not name.startswith(".besser_"))


# --- the probe's record ---------------------------------------------------

def test_the_probe_script_and_the_engine_agree_on_the_record_file():
    assert f'"{RUNTIME_FILES_FILENAME}"' in PROBE_SCRIPT
    assert f"MAX_RECORDED = {runbook._MAX_RUNTIME_RECORD_ENTRIES} " in PROBE_SCRIPT


def test_the_probe_records_what_appears_under_the_backend_while_the_app_runs(tmp_path):
    backend = _backend(tmp_path)
    probe = _probe_functions(tmp_path)

    def app_starts():
        _write(tmp_path, KEY)
        _write(tmp_path, "backend/__pycache__/main_api.cpython-311.pyc", "")
        _write(tmp_path, "backend/.pytest_cache/CACHEDIR.TAG")
        _write(tmp_path, "backend/htmlcov/index.html")
        _write(tmp_path, "notes.txt", "outside the backend\n")
        return "booted"

    assert probe["recording"](app_starts) == "booted"
    assert _record(tmp_path) == {"files": {KEY: _stat(tmp_path, KEY)}, "overflow": 0}

    probe["recording"](lambda: (backend / "uploads").mkdir() or _write(tmp_path, "backend/uploads/cover.png"))
    assert sorted(_record(tmp_path)["files"]) == [KEY, "backend/uploads/cover.png"]


def test_a_run_of_the_app_that_writes_nothing_leaves_no_record(tmp_path):
    _backend(tmp_path)
    _probe_functions(tmp_path)["recording"](lambda: None)
    assert not (tmp_path / RUNTIME_FILES_FILENAME).exists()


def test_a_file_edited_between_two_probe_calls_is_no_longer_the_apps(tmp_path):
    """The app created an empty catalogue at boot; the agent then filled it
    through a shell command. It is the agent's data now and ships."""
    _backend(tmp_path)
    probe = _probe_functions(tmp_path)
    probe["recording"](lambda: _write(tmp_path, "backend/data/catalog.json", "[]"))
    assert "backend/data/catalog.json" in _record(tmp_path)["files"]

    _write(tmp_path, "backend/data/catalog.json", json.dumps([{"id": n} for n in range(50)]))
    probe["recording"](lambda: None)

    assert _record(tmp_path)["files"] == {}


def test_the_probe_records_nothing_when_the_backend_is_the_workspace_root(tmp_path):
    """There "under the backend" is everything: a lock file or seed data that
    appears during a probe call is not the app's."""
    _backend(tmp_path, folder=".")
    _probe_functions(tmp_path)["recording"](
        lambda: _write(tmp_path, "frontend/package-lock.json", "{}") and _write(tmp_path, "seed_data.json", "[1]"))
    assert not (tmp_path / RUNTIME_FILES_FILENAME).exists()


# --- what the run deletes -------------------------------------------------

def test_recorded_files_are_removed_unless_a_tool_or_generator_wrote_them(tmp_path):
    backend = _backend(tmp_path)
    _write(tmp_path, KEY)
    _write(tmp_path, "backend/data/.jwt_secret")
    _write(tmp_path, "backend/data/seed.json", "{}")
    _note(tmp_path, KEY, "backend/data/.jwt_secret", "backend/data/seed.json", "backend/main_api.py")

    result = remove_app_runtime_files(str(tmp_path), {"backend/data/seed.json", "backend/main_api.py"})

    assert result.removed == ("backend/data/.jwt_secret", KEY)
    assert (result.not_removed, result.note) == ((), "")
    assert _tree(tmp_path) == ["backend/data/seed.json", "backend/main_api.py", "backend/sql_alchemy.py"]
    assert not (tmp_path / RUNTIME_FILES_FILENAME).exists()
    assert backend.is_dir()


@pytest.mark.parametrize("victim, entry", [
    ("README.md", "README.md"),
    ("frontend/src/App.tsx", "frontend/src/App.tsx"),
    (".git/config", ".git/config"),
    (".agent-trace/old-run.json", ".agent-trace/old-run.json"),
    (".besser_snapshot/backend/main_api.py", ".besser_snapshot/backend/main_api.py"),
    ("backend/.besser_state.json", "backend/.besser_state.json"),
    ("backend/.cache/token", "backend/.cache/token"),
    ("backend/data/x.key", "backend/data/../data/x.key"),
    ("backend/data/x.key", "backend\\data\\x.key"),
    ("backend/data/x.key", "BACKEND/data/x.key"),
])
def test_a_record_cannot_name_a_file_outside_what_the_probe_records(tmp_path, victim, entry):
    """The probe records plain paths under the backend, through no dot-folder."""
    _backend(tmp_path)
    _write(tmp_path, victim)
    _note(tmp_path, **{entry: _stat(tmp_path, victim)})

    assert remove_app_runtime_files(str(tmp_path), set()).removed == ()
    assert (tmp_path / victim).exists()


@pytest.mark.parametrize("alias", ["backend/main_api.py.", "backend/main_api.py ", "backend/main_api.py::$DATA",
                                   "backend/./main_api.py", "backend/data./../main_api.py"])
def test_another_spelling_of_a_written_file_does_not_get_it_deleted(tmp_path, alias):
    """Windows opens ``main_api.py`` for a name with a trailing dot or space."""
    _backend(tmp_path)
    _note(tmp_path, **{alias: _stat(tmp_path, "backend/main_api.py")})

    assert remove_app_runtime_files(str(tmp_path), {"backend/main_api.py"}).removed == ()
    assert (tmp_path / "backend" / "main_api.py").exists()


def test_a_recorded_path_outside_the_workspace_or_through_a_link_is_never_deleted(tmp_path):
    workspace = tmp_path / "run"
    backend = _backend(workspace)
    outside = _write(tmp_path, "other_run.txt")
    entries = {"../other_run.txt": _stat(tmp_path, "other_run.txt"), str(outside): _stat(tmp_path, "other_run.txt")}
    try:
        os.symlink(outside, backend / "link.key")
        entries["backend/link.key"] = _stat(tmp_path, "other_run.txt")
    except OSError:
        pass  # no symlink privilege on this Windows account
    _note(workspace, **entries)

    assert remove_app_runtime_files(str(workspace), set()).removed == ()
    assert outside.exists() and os.path.lexists(backend / "link.key") == ("backend/link.key" in entries)


def test_a_recorded_file_that_changed_since_the_app_wrote_it_is_kept(tmp_path):
    _backend(tmp_path)
    _write(tmp_path, "backend/data/catalog.json", "[]")
    _note(tmp_path, "backend/data/catalog.json")
    _write(tmp_path, "backend/data/catalog.json", '[{"id": 1}]')

    assert remove_app_runtime_files(str(tmp_path), set()).removed == ()
    assert (tmp_path / "backend/data/catalog.json").read_text(encoding="utf-8") == '[{"id": 1}]'


def test_a_file_the_output_leaves_out_by_name_is_not_deleted(tmp_path):
    """The database keeps the records between two boots of a resumed run."""
    _backend(tmp_path)
    _write(tmp_path, "backend/data/app.db")
    _note(tmp_path, "backend/data/app.db")

    assert remove_app_runtime_files(str(tmp_path), set()).removed == ()
    assert (tmp_path / "backend/data/app.db").exists()


def test_nothing_is_removed_when_the_backend_is_the_workspace_root(tmp_path):
    _backend(tmp_path, folder=".")
    _write(tmp_path, "migrations/0001_initial.py")
    _note(tmp_path, "migrations/0001_initial.py")

    result = remove_app_runtime_files(str(tmp_path), set())

    assert result.removed == () and "workspace root" in result.note
    assert (tmp_path / "migrations/0001_initial.py").exists()


_UNUSABLE_RECORDS = {
    "not json": ("not json", "could not be read"),
    "a bare list": ('["backend/data/signing.key"]', "could not be read"),
    "over the size limit": ('{"files": {}, "padding": "' + "x" * 1_000_001 + '"}', "too large"),
    "more files than it holds": (json.dumps({"files": {}, "overflow": 7}), "7 more"),
}


@pytest.mark.parametrize("case", _UNUSABLE_RECORDS)
def test_a_record_that_cannot_be_used_in_full_is_reported(tmp_path, caplog, case):
    body, reason = _UNUSABLE_RECORDS[case]
    _backend(tmp_path)
    _write(tmp_path, KEY)
    (tmp_path / RUNTIME_FILES_FILENAME).write_text(body, encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger=runbook.__name__):
        result = remove_app_runtime_files(str(tmp_path), set())

    assert reason in result.note and result.removed == ()
    assert reason in caplog.text
    assert not (tmp_path / RUNTIME_FILES_FILENAME).exists()


def test_a_file_that_cannot_be_deleted_is_reported(tmp_path, caplog, monkeypatch):
    """Windows refuses to delete a file a process still holds open."""
    _backend(tmp_path)
    _write(tmp_path, KEY)
    _write(tmp_path, "backend/data/session.key")
    _note(tmp_path, KEY, "backend/data/session.key")
    real_remove = runbook.remove_plain

    def remove(path, **kwargs):
        if str(path).endswith("session.key"):
            raise PermissionError(13, "The process cannot access the file")
        real_remove(path, **kwargs)

    monkeypatch.setattr(runbook, "remove_plain", remove)
    with caplog.at_level(logging.WARNING, logger=runbook.__name__):
        result = remove_app_runtime_files(str(tmp_path), set())

    assert result.removed == (KEY,) and result.not_removed == ("backend/data/session.key",)
    assert "could not remove backend/data/session.key" in caplog.text


# --- the run --------------------------------------------------------------

def _orchestrator(model, workspace):
    class Client:
        model = "mock-model"
        usage = UsageTracker("mock-model")

        def chat(self, **kwargs):
            raise AssertionError("no LLM call expected")

    return LLMOrchestrator(llm_client=Client(), domain_model=model, output_dir=str(workspace),
                           enable_checkpointing=False)


def _recipe(orchestrator, workspace):
    orchestrator._save_recipe("add sign-in", 1.0)
    return json.loads((workspace / ".besser_recipe.json").read_text(encoding="utf-8"))


def test_the_delivered_output_holds_no_file_the_test_run_of_the_app_wrote(simple_library_book_model, tmp_path):
    """The recipe is written last; the download and a push copy the same folder."""
    _backend(tmp_path)
    orchestrator = _orchestrator(simple_library_book_model, tmp_path)
    (tmp_path / "backend" / "main_api.py").write_text("app = 1\n", encoding="utf-8")
    orchestrator.executor._generator_files.update({"backend/main_api.py", "backend/sql_alchemy.py"})
    _write(tmp_path, "backend/auth.py", "SECRET_FILE = 'data/signing.key'\n")
    orchestrator.tool_calls_log = [{"tool": "write_file", "input": {"path": "backend/auth.py"}, "success": True}]
    _write(tmp_path, KEY)
    _note(tmp_path, KEY, "backend/auth.py")

    recipe = _recipe(orchestrator, tmp_path)

    delivered = ["backend/auth.py", "backend/main_api.py", "backend/sql_alchemy.py"]
    assert sorted(entry["path"] for entry in recipe["output_files"]) == delivered
    assert (recipe["runtime_files_removed"], recipe["runtime_files_removed_count"]) == ([KEY], 1)
    assert _tree(tmp_path) == delivered
    # A second save (a fix pass after the first) keeps the account of the first.
    assert _recipe(orchestrator, tmp_path)["runtime_files_removed"] == [KEY]


@pytest.mark.parametrize("calls", [
    [("delete_file", True)],
    [("write_file", True), ("delete_file", True)],
    [("write_file", False)],
])
def test_a_file_the_agent_deleted_and_the_app_wrote_again_is_the_apps(simple_library_book_model, tmp_path, calls):
    _backend(tmp_path)
    orchestrator = _orchestrator(simple_library_book_model, tmp_path)
    orchestrator.tool_calls_log = [
        {"tool": tool, "input": {"path": KEY}, "success": success} for tool, success in calls]
    _write(tmp_path, KEY)
    _note(tmp_path, KEY)

    assert _recipe(orchestrator, tmp_path)["runtime_files_removed"] == [KEY]


def test_a_file_that_was_there_when_the_run_started_is_never_removed(simple_library_book_model, tmp_path):
    """A modify run's seed or an imported repository: the user's file, whatever a record says."""
    _backend(tmp_path)
    _write(tmp_path, "backend/keys/partner_public.pem", "seeded by the user\n")
    orchestrator = _orchestrator(simple_library_book_model, tmp_path)
    _write(tmp_path, KEY)
    _note(tmp_path, KEY, "backend/keys/partner_public.pem")

    assert _recipe(orchestrator, tmp_path)["runtime_files_removed"] == [KEY]
    assert (tmp_path / "backend/keys/partner_public.pem").exists()


def test_a_resumed_run_keeps_the_list_of_files_it_started_with(tmp_path):
    from tests.spec_driven_agent.test_checkpoint import _make_checkpoint

    save_checkpoint(str(tmp_path), _make_checkpoint(files_at_start=["backend/keys/partner_public.pem"]))
    assert load_checkpoint(str(tmp_path)).files_at_start == ["backend/keys/partner_public.pem"]


def test_the_recipe_counts_every_removed_file_and_names_the_first(simple_library_book_model, tmp_path):
    _backend(tmp_path)
    orchestrator = _orchestrator(simple_library_book_model, tmp_path)
    uploads = ["backend/uploads/%03d.bin" % n for n in range(120)]
    for rel in uploads:
        _write(tmp_path, rel)
    _note(tmp_path, *uploads)

    recipe = _recipe(orchestrator, tmp_path)

    assert recipe["runtime_files_removed_count"] == 120
    assert recipe["runtime_files_removed"] == uploads[:50]
    assert (recipe["runtime_files_not_removed_count"], recipe["runtime_files_note"]) == (0, "")


def test_a_real_boot_records_the_key_the_app_creates_on_import(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    backend = _backend(tmp_path)
    (backend / "main_api.py").write_text(
        "import os, secrets\n"
        "from fastapi import FastAPI\n"
        "os.makedirs('data', exist_ok=True)\n"
        "if not os.path.exists('data/signing.key'):\n"
        "    open('data/signing.key', 'w').write(secrets.token_hex(32))\n"
        "app = FastAPI()\n", encoding="utf-8")
    assert install_probe(str(tmp_path))

    def probe(*argv):
        return subprocess.run([sys.executable, PROBE_FILENAME, *argv], cwd=tmp_path,
                              capture_output=True, text=True, timeout=90)

    try:
        booted = probe("up")
        assert "BOOT_OK" in booted.stdout, booted.stdout + booted.stderr
    finally:
        probe("down")

    assert list(_record(tmp_path)["files"]) == [KEY]
    assert remove_app_runtime_files(str(tmp_path), set()).removed == (KEY,)


# --- files the running app wrote during a shell command -------------------
#
# Live evidence (2026-11-19): the agent re-uploaded a stored upload through the
# shell, outside the probe; the app stored it under a generated name beside its
# source and the run delivered it (no record named it). A command's files are now
# recorded too, but only what the running app wrote: a data file named by a
# generated id that the command itself does not name.

UPLOAD = "backend/data/uploads/9f86d081884c4d659a2feaa0c55ad015_sample.json"


class _Shell:
    """The run's shell: ``run`` writes what the command would have written."""

    cwd = ""

    def __init__(self, workspace, writes):
        self.workspace, self.writes = workspace, writes

    def relative_cwd(self):
        return "."

    def run(self, command, **kwargs):
        for rel, text in self.writes.get(command, {}).items():
            _write(self.workspace, rel, text)
        from besser.spec_driven_agent.execution.shell_session import ShellResult

        return ShellResult(0, "", "", persistent=True)


SEED = "cat > backend/data/seed_orders.json <<'END'\n[]\nEND"
COMMANDS = {
    # The app stores the upload under a name it generates.
    "curl -s -F file=@sample.json http://127.0.0.1:8000/order/upload": {UPLOAD: '{"a": 1}'},
    # What the agent creates on purpose: named in the command, or code, or not a generated name.
    SEED: {"backend/data/seed_orders.json": "[]"},
    "python scripts/make_fixtures.py": {"backend/data/fixtures.json": "[]"},
    "alembic revision -m add_total": {
        "backend/migrations/versions/3f2a9c1d4e5b6a7b8c9d0e1f2a3b4c5d_add_total.py": "revision = 'x'\n"},
    "cp backend/data/uploads/9f86d081884c4d659a2feaa0c55ad015_sample.json "
    "backend/data/kept/0a1b2c3d4e5f60718293a4b5c6d7e8f9_sample.json": {
        "backend/data/kept/0a1b2c3d4e5f60718293a4b5c6d7e8f9_sample.json": '{"a": 1}'},
}


def _run_commands(tmp_path, commands):
    from besser.spec_driven_agent.agent.tool_executor import ToolExecutor

    _backend(tmp_path)
    executor = ToolExecutor(str(tmp_path), allow_shell=True)
    executor._shell = _Shell(tmp_path, COMMANDS)
    for command in commands:
        assert executor._run_command({"command": command}).get("error") is None
    return executor


def test_a_file_the_app_wrote_during_a_command_is_recorded(tmp_path):
    executor = _run_commands(tmp_path, list(COMMANDS))

    assert list(executor.command_app_files) == [UPLOAD]


def test_files_the_agent_creates_through_the_shell_are_never_removed(simple_library_book_model, tmp_path):
    orchestrator = _orchestrator(simple_library_book_model, tmp_path)
    executor = _run_commands(tmp_path, list(COMMANDS))
    orchestrator.executor.command_app_files = executor.command_app_files

    recipe = _recipe(orchestrator, tmp_path)

    assert recipe["runtime_files_removed"] == [UPLOAD]
    assert not (tmp_path / UPLOAD).exists()
    for created in ("backend/data/seed_orders.json", "backend/data/fixtures.json",
                    "backend/migrations/versions/3f2a9c1d4e5b6a7b8c9d0e1f2a3b4c5d_add_total.py",
                    "backend/data/kept/0a1b2c3d4e5f60718293a4b5c6d7e8f9_sample.json"):
        assert (tmp_path / created).exists(), created


def test_a_recorded_upload_the_agent_then_edited_or_that_was_there_at_start_stays(
        simple_library_book_model, tmp_path):
    _backend(tmp_path)
    _write(tmp_path, UPLOAD, '{"seeded": true}')
    orchestrator = _orchestrator(simple_library_book_model, tmp_path)  # the upload is there at the start
    other = "backend/data/uploads/c0ffee00c0ffee00c0ffee00c0ffee00_b.json"
    _write(tmp_path, other, "{}")
    orchestrator.executor.command_app_files = {UPLOAD: _stat(tmp_path, UPLOAD), other: [99, 1]}

    assert _recipe(orchestrator, tmp_path)["runtime_files_removed"] == []
    assert (tmp_path / UPLOAD).exists() and (tmp_path / other).exists()


def test_a_virtualenv_under_any_name_is_not_listed_and_a_large_backend_is_not_recorded(tmp_path, monkeypatch):
    from besser.spec_driven_agent.agent.runbook import backend_files

    _backend(tmp_path)
    _write(tmp_path, "backend/env/pyvenv.cfg", "home = /usr\n")
    _write(tmp_path, "backend/env/lib/site.py", "x = 1\n")
    assert sorted(backend_files(str(tmp_path))) == ["backend/main_api.py", "backend/sql_alchemy.py"]

    monkeypatch.setattr(runbook, "_MAX_COMMAND_LISTING", 1)
    assert backend_files(str(tmp_path)) is None
    assert runbook.files_the_app_wrote(None, {UPLOAD: [1, 1]}, "curl ...", str(tmp_path)) == {}


def test_a_generated_name_another_file_of_the_command_names_is_kept(tmp_path):
    """A script writing an image under a generated name and the manifest that names it."""
    image = "backend/static/media/0b5e1c3a-7d9f-4e2b-8a6c-1f3e5d7b9a0c.png"
    before = {"backend/main_api.py": [1, 1]}
    _write(tmp_path, image, "png")
    _write(tmp_path, "backend/static/manifest.json", '{"logo": "media/0b5e1c3a-7d9f-4e2b-8a6c-1f3e5d7b9a0c.png"}')
    after = {**before, image: _stat(tmp_path, image),
             "backend/static/manifest.json": _stat(tmp_path, "backend/static/manifest.json")}

    assert runbook.files_the_app_wrote(before, after, "python scripts/build_assets.py", str(tmp_path)) == {}
    del after["backend/static/manifest.json"]
    assert list(runbook.files_the_app_wrote(before, after, "python scripts/build_assets.py", str(tmp_path))) == [image]


@pytest.mark.parametrize("database", ["backend/data/app.db", "backend/data/store.data"])
def test_the_apps_database_naming_an_upload_does_not_keep_it(tmp_path, database):
    """The app stores the upload's path in its own database: that is not a file the command built."""
    import sqlite3

    _backend(tmp_path)
    before = runbook.backend_files(str(tmp_path))
    _write(tmp_path, UPLOAD, '{"a": 1}')
    path = tmp_path / database
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE document (id INTEGER PRIMARY KEY, storage_path TEXT, body BLOB)")
        connection.execute("INSERT INTO document (storage_path, body) VALUES (?, ?)", (UPLOAD, b"\0" * 6000))
    connection.close()
    assert path.stat().st_size >= 8000
    after = runbook.backend_files(str(tmp_path))

    recorded = runbook.files_the_app_wrote(before, after, "curl -s -F file=@sample.json http://127.0.0.1:8000/x",
                                           str(tmp_path))

    assert list(recorded) == [UPLOAD]
    assert remove_app_runtime_files(str(tmp_path), set(), recorded).removed == (UPLOAD,)


# --- the revision the run's evidence is recorded against -------------------

def _tested_app(model, workspace):
    """A backend booted and API-tested: the boot wrote a signing key the probe recorded,
    and a passing workflow is on record against the revision of that moment."""
    _backend(workspace)
    orchestrator = _orchestrator(model, workspace)
    orchestrator.executor._generator_files.update({"backend/main_api.py", "backend/sql_alchemy.py"})
    _write(workspace, KEY)
    _note(workspace, KEY)
    orchestrator._api_scenarios["named:orders"] = {
        "revision": orchestrator._workspace_revision(), "report": {"status": "passed", "boot": "ok"}}
    return orchestrator


def test_removing_what_the_app_wrote_keeps_the_evidence_of_its_test_run(simple_library_book_model, tmp_path):
    orchestrator = _tested_app(simple_library_book_model, tmp_path)
    assert not orchestrator._never_started()

    assert orchestrator.remove_app_runtime_files()["runtime_files_removed"] == [KEY]

    assert not (tmp_path / KEY).exists()
    assert orchestrator._runtime_evidence()[1] == [{"status": "passed", "boot": "ok"}]
    assert not orchestrator._never_started()


def test_a_file_the_app_writes_at_boot_is_no_edit_of_its_source(simple_library_book_model, tmp_path):
    _backend(tmp_path)
    orchestrator = _orchestrator(simple_library_book_model, tmp_path)
    before = orchestrator._workspace_revision()
    _write(tmp_path, KEY)
    _note(tmp_path, KEY)
    assert orchestrator._workspace_revision() == before


def test_a_source_edit_after_the_test_run_still_drops_its_evidence(simple_library_book_model, tmp_path):
    orchestrator = _tested_app(simple_library_book_model, tmp_path)
    (tmp_path / "backend" / "main_api.py").write_text("app = 2\n", encoding="utf-8")

    orchestrator.remove_app_runtime_files()

    assert orchestrator._runtime_evidence()[1] == []
    assert orchestrator._never_started()


def test_a_recorded_file_a_tool_wrote_still_counts_in_the_revision(simple_library_book_model, tmp_path):
    """The record is not trusted: a file a write tool produced ships, so its edits count."""
    _backend(tmp_path)
    orchestrator = _orchestrator(simple_library_book_model, tmp_path)
    _write(tmp_path, "backend/auth.py", "SECRET = 1\n")
    orchestrator.tool_calls_log = [{"tool": "write_file", "input": {"path": "backend/auth.py"}, "success": True}]
    before = orchestrator._workspace_revision()
    _write(tmp_path, "backend/auth.py", "SECRET = 2\n")
    _note(tmp_path, "backend/auth.py")
    assert orchestrator._workspace_revision() != before


# --- a signing key the running app wrote under a plain name -----------------
#
# Live evidence, run 9828e6ec (m20-a4, edit run 195984fd, 2026-12-10): the agent
# booted the app with ``.besser_probe.py up`` and then registered users through its
# own ``python - <<'EOF'`` requests script (turn 44). The app's ``auth_utils._secret()``
# created ``backend/.token_secret`` (64 hex digits) on its first token; no probe call
# was running, and the name holds no generated id, so the download shipped the key
# every deployment without LOOP_TOKEN_SECRET signs its tokens with.

TOKEN_SECRET = "backend/.token_secret"
M20_TURN_44 = ("python - <<'EOF'\nimport requests, uuid\nb='http://127.0.0.1:45067'\ndef reg():\n"
               "    u=\"u\"+uuid.uuid4().hex[:8]\n"
               "    r=requests.post(b+'/user/register/',json={\"username\":u,\"passwordHash\":\"pw123\"})\n"
               "    tok=r.json().get(\"token\")\n    return tok\nreg()\nEOF")
M20_AUTH_UTILS = ("def _secret() -> bytes:\n"
                  "    env = os.environ.get(\"LOOP_TOKEN_SECRET\")\n    if env:\n        return env.encode()\n"
                  "    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), \".token_secret\")\n"
                  "    if not os.path.exists(path):\n        with open(path, \"w\") as fh:\n"
                  "            fh.write(secrets.token_hex(32))\n")
KEY_TEXTS = {
    "hex (secrets.token_hex)": "56d8097d" + "4be1c0a9" * 7,
    "hex with a newline": "56d8097d" + "4be1c0a9" * 7 + "\n",
    "base64url (secrets.token_urlsafe)": "Zq3vX9_kP2mT8wLr-4YbN6cJ1sHdA0eUgFiOyRtQx7E",
    "base64 (Fernet.generate_key)": "q3vX9kP2mT8wLr4YbN6cJ1sHdA0eUgFiOyRtQx7E1a8=",
    "PEM private key": "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC\n-----END PRIVATE KEY-----\n",
}


def _m20_backend(tmp_path):
    _backend(tmp_path)
    _write(tmp_path, "backend/auth_utils.py", M20_AUTH_UTILS)
    _write(tmp_path, "backend/data/Class_Diagram.db", "")
    return runbook.backend_files(str(tmp_path))


@pytest.mark.parametrize("name", ["backend/.token_secret", "backend/data/signing.key", "backend/secret.txt",
                                  "backend/keys/jwt.pem"])
@pytest.mark.parametrize("kind", KEY_TEXTS)
def test_a_key_the_app_generated_during_a_command_is_recorded_whatever_its_name(tmp_path, name, kind):
    before = _m20_backend(tmp_path)
    _write(tmp_path, name, KEY_TEXTS[kind])
    _write(tmp_path, "backend/data/Class_Diagram.db", "x" * 100)  # the app's database changed too

    recorded = runbook.files_the_app_wrote(before, runbook.backend_files(str(tmp_path)), M20_TURN_44,
                                           str(tmp_path))

    assert list(recorded) == [name]


def test_run_9828e6ec_the_token_secret_is_not_in_the_delivered_output(simple_library_book_model, tmp_path):
    orchestrator = _orchestrator(simple_library_book_model, tmp_path)
    _m20_backend(tmp_path)
    orchestrator.tool_calls_log = [{"tool": "write_file", "input": {"path": "backend/auth_utils.py"},
                                    "success": True}]
    writes = {M20_TURN_44: {TOKEN_SECRET: KEY_TEXTS["hex (secrets.token_hex)"]}}
    from besser.spec_driven_agent.agent.tool_executor import ToolExecutor

    executor = ToolExecutor(str(tmp_path), allow_shell=True)
    executor._shell = _Shell(tmp_path, writes)
    assert executor._run_command({"command": M20_TURN_44}).get("error") is None
    orchestrator.executor.command_app_files = executor.command_app_files

    recipe = _recipe(orchestrator, tmp_path)

    assert recipe["runtime_files_removed"] == [TOKEN_SECRET]
    assert not (tmp_path / TOKEN_SECRET).exists()
    assert TOKEN_SECRET not in [entry["path"] for entry in recipe["output_files"]]
    assert (tmp_path / "backend/auth_utils.py").exists()


_NOT_KEYS = {
    # Data and code the agent or the app write that are no generated key.
    "backend/data/fixtures.json": '[{"id": 1}]',
    "backend/data/version.txt": "1.4.2\n",
    "backend/data/notes.txt": "deadbeef is a test value, not a key\n",
    "backend/data/slug.txt": "my_listing_title_for_the_front_page_2",
    "backend/data/word.txt": "abcdefghijklmnopqrstuvwxyzabcdefghij",
    "backend/data/digits.txt": "12345678901234567890123456789012345",
    "backend/data/.token_cache": "",
    "backend/config.py": "SECRET = '" + "4be1c0a9" * 8 + "'\n",
}


@pytest.mark.parametrize("rel", _NOT_KEYS)
def test_a_file_whose_content_is_no_generated_key_keeps_the_plain_name_rule(tmp_path, rel):
    before = _m20_backend(tmp_path)
    _write(tmp_path, rel, _NOT_KEYS[rel])

    assert runbook.files_the_app_wrote(before, runbook.backend_files(str(tmp_path)), "python seed.py",
                                       str(tmp_path)) == {}


def test_a_key_the_command_names_or_that_is_too_large_is_kept(tmp_path):
    """The agent wrote it on purpose; or it is far past any key's size."""
    before = _m20_backend(tmp_path)
    _write(tmp_path, TOKEN_SECRET, KEY_TEXTS["hex (secrets.token_hex)"])
    _write(tmp_path, "backend/data/blob.txt", "4be1c0a9" * 2000)
    after = runbook.backend_files(str(tmp_path))

    recorded = runbook.files_the_app_wrote(
        before, after, "python -c 'import secrets; print(secrets.token_hex(32))' > backend/.token_secret",
        str(tmp_path))

    assert recorded == {}


def test_a_key_a_write_tool_wrote_or_that_was_there_at_start_is_kept(simple_library_book_model, tmp_path):
    _m20_backend(tmp_path)
    _write(tmp_path, "backend/keys/partner.pem", KEY_TEXTS["PEM private key"])
    orchestrator = _orchestrator(simple_library_book_model, tmp_path)  # partner.pem is there at the start
    _write(tmp_path, TOKEN_SECRET, KEY_TEXTS["hex (secrets.token_hex)"])
    orchestrator.tool_calls_log = [{"tool": "write_file", "input": {"path": TOKEN_SECRET}, "success": True}]
    orchestrator.executor.command_app_files = {
        rel: _stat(tmp_path, rel) for rel in (TOKEN_SECRET, "backend/keys/partner.pem")}

    assert _recipe(orchestrator, tmp_path)["runtime_files_removed"] == []
    assert (tmp_path / TOKEN_SECRET).exists() and (tmp_path / "backend/keys/partner.pem").exists()


@pytest.mark.parametrize("script, command", [
    ("backend/make_key.py", "python backend/make_key.py"),
    ("backend/make_key.py", "cd backend && python make_key.py"),
    ("scripts/setup_app.sh", "bash scripts/setup_app.sh"),
])
def test_a_key_a_script_the_command_runs_names_is_the_agents_and_kept(tmp_path, script, command):
    """The agent's own script made the key the app only reads: removed, the download would not boot."""
    _backend(tmp_path)
    _write(tmp_path, script, "open('backend/.secret_key', 'w').write(secrets.token_hex(32))\n")
    before = runbook.backend_files(str(tmp_path))
    _write(tmp_path, "backend/.secret_key", KEY_TEXTS["hex (secrets.token_hex)"])

    assert runbook.files_the_app_wrote(before, runbook.backend_files(str(tmp_path)), command, str(tmp_path)) == {}


def test_a_script_that_only_drives_the_app_does_not_keep_the_key_it_made_the_app_write(tmp_path):
    """m20's turn 44 as a saved script: it logs in, the running app writes the key."""
    _m20_backend(tmp_path)
    _write(tmp_path, "check_login.py", "import requests\nrequests.post('http://127.0.0.1:8000/user/login/')\n")
    before = runbook.backend_files(str(tmp_path))
    _write(tmp_path, TOKEN_SECRET, KEY_TEXTS["hex (secrets.token_hex)"])

    assert list(runbook.files_the_app_wrote(before, runbook.backend_files(str(tmp_path)), "python check_login.py",
                                            str(tmp_path))) == [TOKEN_SECRET]


_GENKEY = "import secrets\nopen('.secret_key', 'w').write(secrets.token_hex(32))\n"


@pytest.mark.parametrize("scripts, command", [
    ({"backend/Makefile": "keys:\n\tpython tools/genkey.py\n", "backend/tools/genkey.py": _GENKEY},
     "cd backend && make keys"),
    ({"backend/Makefile": "keys:\n\t$(PYTHON) tools/genkey.py\n", "backend/tools/genkey.py": _GENKEY},
     "make -C backend keys"),
    ({"backend/setup.sh": "#!/bin/sh\ncd \"$(dirname \"$0\")\"\npython gen_key.py\n", "backend/gen_key.py": _GENKEY},
     "bash backend/setup.sh"),
    ({"backend/tools/genkey.py": _GENKEY}, "cd backend && python -m tools.genkey"),
    ({"backend/tools/genkey/__main__.py": _GENKEY}, "cd backend && python3 -m tools.genkey"),
])
def test_a_key_a_script_makes_through_make_a_shell_script_or_python_m_is_kept(tmp_path, scripts, command):
    """Review of 2026-12-10, S2: the key a script made for an app that only reads it was removed at delivery,
    and the download would not boot, when the script ran through `make`, a shell script or `python -m`."""
    _backend(tmp_path)
    _write(tmp_path, "backend/main_api.py", "SECRET = open('.secret_key').read()\n")
    for rel, text in scripts.items():
        _write(tmp_path, rel, text)
    before = runbook.backend_files(str(tmp_path))
    _write(tmp_path, "backend/.secret_key", KEY_TEXTS["hex (secrets.token_hex)"])

    assert runbook.files_the_app_wrote(before, runbook.backend_files(str(tmp_path)), command, str(tmp_path)) == {}


@pytest.mark.parametrize("scripts, command", [
    ({"backend/Makefile": "test:\n\tpython -m pytest -q\nrun:\n\tuvicorn main_api:app\n"}, "cd backend && make test"),
    ({"run_checks.sh": "python check_login.py\n",
      "check_login.py": "import requests\nrequests.post('http://127.0.0.1:8000/user/login/')\n"},
     "bash run_checks.sh"),
    ({"check_login.py": "# the key is read in backend/auth_utils.py\nimport requests\n"
                        "requests.post('http://127.0.0.1:8000/user/login/')\n"}, "python check_login.py"),
    ({}, "cd backend && python -m pytest -q"),
    ({}, "cd backend && python -m uvicorn main_api:app --port 8000 & sleep 3; curl -s localhost:8000/user/login/"),
])
def test_a_script_that_only_drives_the_app_through_make_bash_or_python_m_does_not_keep_the_key(
        tmp_path, scripts, command):
    """m20's case one step further: what the script runs names no key, so the key is the running app's."""
    _m20_backend(tmp_path)
    for rel, text in scripts.items():
        _write(tmp_path, rel, text)
    before = runbook.backend_files(str(tmp_path))
    _write(tmp_path, TOKEN_SECRET, KEY_TEXTS["hex (secrets.token_hex)"])

    assert list(runbook.files_the_app_wrote(before, runbook.backend_files(str(tmp_path)), command,
                                            str(tmp_path))) == [TOKEN_SECRET]
