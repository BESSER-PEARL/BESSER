"""The three edit tools commit a file whole or not at all, and the import probe
never touches the real file (S26).

``write_file``, ``modify_file`` and ``replace_file_lines`` used to truncate the
target and then write it. A failure in between (disk full, the worker killed,
a file-size limit) left a prefix of the new source on disk: neither the old
file nor the edit, and the tool reported an error the model could not act on.
They now write a temp file and rename it over the target, so a reader sees the
old bytes or the new ones, never a prefix.

The write-time import probe of ``sql_alchemy.py`` / ``pydantic_classes.py``
wrote each candidate, refused edits included, into the real workspace file for
the length of a subprocess, then wrote the original back. Anything reading the
workspace meanwhile (the app's ``--reload`` server, a shell command, a
validator) saw source the tool then reported as "left unchanged", and a worker
killed mid-probe left it there. The probe now imports a scratch copy.

``write_file`` also wrote through ``open()``'s default newline, which turns
every ``\\n`` into ``os.linesep``: CRLF files on a Windows host.
"""

import errno
import os
import threading

import pytest

from besser.spec_driven_agent.agent import tool_executor as te
from besser.spec_driven_agent.agent.tool_executor import ToolExecutor

OLD = "first = 1\nsecond = 2\nthird = 3\n"
MARKER = "edited_by_the_tool"


def call(executor, name, **args):
    return executor.execute_typed(name, args).payload


@pytest.fixture
def executor(tmp_path):
    (tmp_path / "notes.py").write_text(OLD, encoding="utf-8")
    return ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)


def run_writer(executor, tool):
    """Send one edit that puts MARKER into notes.py through ``tool``."""
    read = call(executor, "read_file", path="notes.py")
    if tool == "write_file":
        return call(executor, "write_file", path="notes.py", content=f"{MARKER} = 1\n{OLD}")
    if tool == "modify_file":
        return call(executor, "modify_file", path="notes.py",
                    old_text="second = 2", new_text=f"second = 2\n{MARKER} = 1")
    return call(executor, "replace_file_lines", path="notes.py", read_id=read["read_id"],
                start_line=2, end_line=2, new_text=f"second = 2\n{MARKER} = 1\n")


WRITERS = ["write_file", "modify_file", "replace_file_lines"]


def leftovers(workspace):
    return [name for name in os.listdir(workspace) if name.startswith(".besser_tmp_")]


class _DiskFullHalfway:
    """A file handle whose write of the edit stores half of it, then fails."""

    def __init__(self, handle):
        self._handle = handle

    def write(self, data):
        if (MARKER if isinstance(data, str) else MARKER.encode()) in data:
            self._handle.write(data[:len(data) // 2])
            self._handle.flush()
            raise OSError(errno.ENOSPC, "No space left on device")
        return self._handle.write(data)

    def __getattr__(self, name):
        return getattr(self._handle, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._handle.close()


@pytest.mark.parametrize("tool", WRITERS)
def test_a_write_that_fails_halfway_leaves_the_old_file_whole(executor, monkeypatch, tool):
    real_fdopen = os.fdopen
    monkeypatch.setattr(os, "fdopen", lambda fd, *a, **k: _DiskFullHalfway(real_fdopen(fd, *a, **k)))

    result = run_writer(executor, tool)

    assert "error" in result, result
    with open(os.path.join(executor.workspace, "notes.py"), encoding="utf-8") as handle:
        on_disk = handle.read()
    assert on_disk == OLD, f"{tool} left a truncated file: {on_disk!r}"
    assert leftovers(executor.workspace) == []


@pytest.mark.parametrize("tool", WRITERS)
def test_a_fault_between_the_temp_write_and_the_rename_keeps_the_old_bytes(executor, monkeypatch, tool):
    real_replace = os.replace

    def replace(src, dst, *a, **k):
        if os.path.basename(os.fspath(dst)) == "notes.py":
            raise OSError(errno.EIO, "rename interrupted")
        return real_replace(src, dst, *a, **k)

    monkeypatch.setattr(os, "replace", replace)

    result = run_writer(executor, tool)

    assert "error" in result, result
    with open(os.path.join(executor.workspace, "notes.py"), encoding="utf-8") as handle:
        assert handle.read() == OLD
    assert leftovers(executor.workspace) == []


@pytest.mark.parametrize("tool", WRITERS)
def test_an_edit_keeps_the_files_permission_bits(executor, tool):
    path = os.path.join(executor.workspace, "notes.py")
    os.chmod(path, 0o755)  # e.g. an entrypoint script

    result = run_writer(executor, tool)

    assert "error" not in result, result
    assert os.stat(path).st_mode & 0o777 == 0o755


def test_a_new_file_is_readable_by_others(executor):
    result = call(executor, "write_file", path="fresh.py", content="x = 1\n")

    assert result.get("status") == "written", result
    assert os.stat(os.path.join(executor.workspace, "fresh.py")).st_mode & 0o777 == te._NEW_FILE_MODE


@pytest.mark.parametrize("tool", WRITERS)
def test_every_writer_writes_lf_on_a_crlf_host(executor, monkeypatch, tool):
    """``os.linesep`` stands in for a Windows host."""
    monkeypatch.setattr(os, "linesep", "\r\n")

    result = run_writer(executor, tool)

    assert "error" not in result, result
    with open(os.path.join(executor.workspace, "notes.py"), "rb") as handle:
        data = handle.read()
    assert MARKER.encode() in data and b"\r\n" not in data


# --------------------------------------------------------------------------- #
# The import probe works on a scratch copy
# --------------------------------------------------------------------------- #
GOOD_ORM = (
    "from sqlalchemy import Column, Integer, String\n"
    "from sqlalchemy.orm import declarative_base\n"
    "\n"
    "Base = declarative_base()\n"
    "\n"
    "class Booking(Base):\n"
    "    __tablename__ = 'booking'\n"
    "    id = Column(Integer, primary_key=True)\n"
    "    label = Column(String)\n"
)
REFUSED = "    other = relationship(Undefined)"


class _Result:
    def __init__(self, returncode, stderr=""):
        self.returncode, self.stderr, self.stdout = returncode, stderr, ""


def test_a_reader_never_sees_the_content_of_a_refused_edit(tmp_path, monkeypatch):
    """While each probe runs, another thread reads the real file."""
    (tmp_path / "sql_alchemy.py").write_text(GOOD_ORM, encoding="utf-8")
    executor = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)
    seen = []

    def probe(argv, *, cwd, **_kwargs):
        reader = threading.Thread(target=lambda: seen.append((tmp_path / "sql_alchemy.py").read_text("utf-8")))
        reader.start()
        reader.join()
        with open(os.path.join(cwd, "sql_alchemy.py"), encoding="utf-8") as handle:
            candidate = handle.read()
        return _Result(1, "NameError: name 'Undefined' is not defined") if REFUSED in candidate else _Result(0)

    monkeypatch.setattr(te, "run_confined", probe)

    result = call(executor, "modify_file", path="sql_alchemy.py",
                  old_text="    label = Column(String)", new_text=f"    label = Column(String)\n{REFUSED}")

    assert result.get("rejection_kind") == "breaks_import", result
    assert len(seen) == 2 and all(text == GOOD_ORM for text in seen), seen
    assert (tmp_path / "sql_alchemy.py").read_text("utf-8") == GOOD_ORM


def test_the_probe_runs_in_a_writable_scratch_copy_outside_the_workspace(tmp_path, monkeypatch):
    (tmp_path / "sql_alchemy.py").write_text(GOOD_ORM, encoding="utf-8")
    (tmp_path / "helpers.py").write_text("VALUE = 1\n", encoding="utf-8")
    calls = []

    def probe(argv, **kwargs):
        calls.append({**kwargs, "files": sorted(os.listdir(kwargs["cwd"]))})
        return _Result(0)

    monkeypatch.setattr(te, "run_confined", probe)

    assert te._breaks_module_import(str(tmp_path / "sql_alchemy.py"), GOOD_ORM,
                                    GOOD_ORM + "x = 1\n", str(tmp_path)) is None

    assert len(calls) == 2
    for kwargs in calls:
        assert kwargs["workspace"] == str(tmp_path)
        assert not kwargs["cwd"].startswith(str(tmp_path))
        # The only read-write bind is the scratch copy's folder, not the workspace.
        [scratch] = kwargs["writable"]
        assert os.path.commonpath([kwargs["cwd"], scratch]) == scratch
        assert not scratch.startswith(str(tmp_path))
        assert {"sql_alchemy.py", "helpers.py"} <= set(kwargs["files"])
    assert not os.path.exists(calls[0]["cwd"]), "the scratch copy was left behind"


def test_a_real_probe_leaves_the_workspace_as_it_was(tmp_path):
    """The import itself runs here (unconfined on a platform without a sandbox)."""
    (tmp_path / "sql_alchemy.py").write_text(GOOD_ORM, encoding="utf-8")
    before = sorted(os.listdir(tmp_path))

    refused = te._breaks_module_import(str(tmp_path / "sql_alchemy.py"), GOOD_ORM,
                                       GOOD_ORM + REFUSED + "\n", str(tmp_path))

    assert refused, "the probe no longer catches an import-breaking edit"
    assert sorted(os.listdir(tmp_path)) == before
    assert (tmp_path / "sql_alchemy.py").read_text("utf-8") == GOOD_ORM


def _no_scratch(*_args, **_kwargs):
    raise OSError(errno.ENOSPC, "No space left on device")


@pytest.mark.parametrize("helper", ["mkdtemp", "copytree_plain"])
def test_no_scratch_copy_skips_the_check_and_the_edit_lands(tmp_path, monkeypatch, caplog, helper):
    """A full system temp folder (or an unreadable sibling) must not block every
    edit of the ORM module: the check is skipped with a warning, as an
    unavailable sandbox already is."""
    (tmp_path / "sql_alchemy.py").write_text(GOOD_ORM, encoding="utf-8")
    executor = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)
    monkeypatch.setattr(te.tempfile if helper == "mkdtemp" else te, helper, _no_scratch)
    monkeypatch.setattr(te, "run_confined", lambda *a, **k: pytest.fail("probed without a scratch copy"))

    result = call(executor, "modify_file", path="sql_alchemy.py",
                  old_text="    label = Column(String)", new_text="    label = Column(String)\n    note = Column(String)")

    assert result.get("status") == "modified", result
    assert "note = Column(String)" in (tmp_path / "sql_alchemy.py").read_text("utf-8")
    assert "import check skipped" in caplog.text
