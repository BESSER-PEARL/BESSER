"""Tests for upgraded file-tool ergonomics: batched modify_file, scoped list_files, and rich search_in_files."""

from __future__ import annotations

import os

import pytest

from besser.spec_driven_agent.agent import tool_executor as te
from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.agent.tools import FILE_TOOLS


def _seed(root, rel: str, content: str) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def _call(executor: ToolExecutor, tool: str, args: dict | None = None):
    return executor.execute_typed(tool, args or {})


# ======================================================================
# Schema surface checks
# ======================================================================


def test_tool_schemas_expose_new_ergonomic_parameters():
    by_name = {t["name"]: t["input_schema"] for t in FILE_TOOLS}

    mod_props = by_name["modify_file"]["properties"]
    assert mod_props["edits"]["type"] == "array"
    assert set(mod_props["edits"]["items"]["required"]) == {"old_text", "new_text"}
    assert by_name["modify_file"]["required"] == ["path"]

    list_props = by_name["list_files"]["properties"]
    assert "path" in list_props and "glob" in list_props

    search_props = by_name["search_in_files"]["properties"]
    assert "path" in search_props
    assert search_props["context_lines"]["minimum"] == 0
    assert search_props["context_lines"]["maximum"] == 5
    assert search_props["output_mode"]["enum"] == ["content", "files_with_matches", "count"]


# ======================================================================
# 1. Batched multi-edit on modify_file
# ======================================================================


class TestModifyFileBatched:

    def test_batch_happy_path_sequential_in_memory(self, tmp_path):
        original = (
            "def first():\n"
            "    return 1\n"
            "\n"
            "def second():\n"
            "    return 2\n"
            "\n"
            "def third():\n"
            "    return 3\n"
        )
        _seed(tmp_path, "app.py", original)
        ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)

        res = _call(ex, "modify_file", {
            "path": "app.py",
            "edits": [
                {"old_text": "def first():\n    return 1", "new_text": "def first():\n    return 10"},
                {"old_text": "def third():\n    return 3", "new_text": "def third():\n    return 30"},
                # Sequential: references text introduced by hunk 1.
                {"old_text": "    return 10\n", "new_text": "    return 11\n"},
            ],
        })

        assert res.succeeded, res.payload
        assert res.payload["status"] == "modified"
        assert res.payload["hunks_applied"] == 3
        assert res.payload["replacements"] == 3
        assert "return 11" in res.payload["snippet"]
        assert "return 30" in res.payload["snippet"]
        on_disk = (tmp_path / "app.py").read_text(encoding="utf-8")
        assert "return 11" in on_disk
        assert "return 2" in on_disk
        assert "return 30" in on_disk

    def test_batch_atomic_rollback_on_hunk_2_miss_with_located_range(self, tmp_path):
        original = (
            "def alpha():\n"
            "    x = 1\n"
            "    return x\n"
            "\n"
            "def beta(a, b):\n"
            "    total = a + b\n"
            "    if total > 0:\n"
            "        return total\n"
            "    return None\n"
        )
        _seed(tmp_path, "svc.py", original)
        ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)
        _call(ex, "read_file", {"path": "svc.py"})

        # Hunk 1 matches; hunk 2 brackets beta() with a typo in the middle line.
        res = _call(ex, "modify_file", {
            "path": "svc.py",
            "edits": [
                {"old_text": "def alpha():\n    x = 1", "new_text": "def alpha():\n    x = 99"},
                {
                    "old_text": "def beta(a, b):\n    total = a+b\n    if total > 0:\n        return total\n    return None",
                    "new_text": "def beta(a, b):\n    return a + b",
                },
            ],
        })

        assert not res.succeeded
        assert res.payload["failed_hunk"] == 2
        assert res.payload["total_hunks"] == 2
        assert "Hunk 2" in res.payload["error"]
        # Atomic: hunk 1 must NOT be written to disk.
        assert (tmp_path / "svc.py").read_text(encoding="utf-8") == original
        # Recovery hint points at the real untouched file with a valid read_id.
        located = res.payload["located_range"]
        assert located["read_id"]
        assert (located["start_line"], located["end_line"]) == (5, 9)
        followup = _call(ex, "replace_file_lines", {
            "path": "svc.py",
            "read_id": located["read_id"],
            "start_line": located["start_line"],
            "end_line": located["end_line"],
            "new_text": "def beta(a, b):\n    return a + b\n",
        })
        assert followup.succeeded, followup.payload

    def test_batch_atomic_rollback_on_hunk_2_miss_with_did_you_mean(self, tmp_path):
        original = "def alpha():\n    return 1\n\ndef compute():\n    return 42\n"
        _seed(tmp_path, "calc.py", original)
        ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)

        res = _call(ex, "modify_file", {
            "path": "calc.py",
            "edits": [
                {"old_text": "def alpha():\n    return 1", "new_text": "def alpha():\n    return 2"},
                {"old_text": "def compute():\n    return 43", "new_text": "def compute():\n    return 44"},
            ],
        })

        assert not res.succeeded
        assert res.payload["failed_hunk"] == 2
        assert "Hunk 2" in res.payload["error"]
        assert "did_you_mean" in res.payload and "return 42" in res.payload["did_you_mean"]
        assert (tmp_path / "calc.py").read_text(encoding="utf-8") == original

    def test_batch_runs_import_probe_and_commit_once(self, tmp_path, monkeypatch):
        orm_src = (
            "from sqlalchemy import Column, Integer, String\n"
            "from sqlalchemy.orm import declarative_base\n"
            "Base = declarative_base()\n"
            "class Item(Base):\n"
            "    __tablename__ = 'item'\n"
            "    id = Column(Integer, primary_key=True)\n"
            "    name = Column(String)\n"
            "    code = Column(String)\n"
        )
        _seed(tmp_path, "sql_alchemy.py", orm_src)
        ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)

        probe_calls = []
        commit_calls = []
        real_commit = te._commit_source

        def spy_probe(path, before, after, workspace=None, mounts=None):
            probe_calls.append((os.path.basename(path), before, after))
            return None

        def spy_commit(path, text, workspace):
            commit_calls.append(text)
            return real_commit(path, text, workspace)

        monkeypatch.setattr(te, "_breaks_module_import", spy_probe)
        monkeypatch.setattr(te, "_commit_source", spy_commit)

        res = _call(ex, "modify_file", {
            "path": "sql_alchemy.py",
            "edits": [
                {"old_text": "    name = Column(String)", "new_text": "    name = Column(String, nullable=False)"},
                {"old_text": "    code = Column(String)", "new_text": "    code = Column(String, unique=True)"},
            ],
        })

        assert res.succeeded, res.payload
        assert len(probe_calls) == 1
        assert len(commit_calls) == 1
        assert "nullable=False" in probe_calls[0][2] and "unique=True" in probe_calls[0][2]

    def test_batch_atomic_rollback_on_syntax_error(self, tmp_path):
        original = "a = 1\nb = 2\n"
        _seed(tmp_path, "mod.py", original)
        ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)

        res = _call(ex, "modify_file", {
            "path": "mod.py",
            "edits": [
                {"old_text": "a = 1", "new_text": "a = 10"},
                {"old_text": "b = 2", "new_text": "b = ("},
            ],
        })

        assert not res.succeeded
        assert res.payload.get("rejection_kind") == "syntax_error"
        assert (tmp_path / "mod.py").read_text(encoding="utf-8") == original

    @pytest.mark.parametrize("bad_args", [
        {"path": "app.py"},
        {"path": "app.py", "old_text": "a = 1"},
        {"path": "app.py", "edits": []},
        {"path": "app.py", "edits": ["not a dict"]},
        {"path": "app.py", "edits": [{"old_text": "a = 1"}]},
        {"path": "app.py", "edits": [{"old_text": "a = 1", "new_text": "a = 1"}]},
        {"path": "app.py", "edits": [{"old_text": "   ", "new_text": "a = 2"}]},
    ])
    def test_batch_invalid_inputs_fail_cleanly(self, tmp_path, bad_args):
        _seed(tmp_path, "app.py", "a = 1\n")
        ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)

        res = _call(ex, "modify_file", bad_args)
        assert not res.succeeded
        assert "error" in res.payload
        assert not res.payload["error"].startswith("modify_file failed:")
        assert (tmp_path / "app.py").read_text(encoding="utf-8") == "a = 1\n"

    def test_batch_already_applied_receipt(self, tmp_path):
        _seed(tmp_path, "app.py", "a = 1\nb = 2\n")
        ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)
        args = {
            "path": "app.py",
            "edits": [
                {"old_text": "a = 1", "new_text": "a = 10"},
                {"old_text": "b = 2", "new_text": "b = 20"},
            ],
        }
        assert _call(ex, "modify_file", args).succeeded
        again = _call(ex, "modify_file", args)
        assert not again.succeeded
        assert again.payload["status"] == "already_applied"


# ======================================================================
# 2. Scoped list_files(path=None, glob=None)
# ======================================================================


class TestListFilesScoped:

    def test_list_files_path_and_glob_filtering(self, tmp_path):
        _seed(tmp_path, "backend/main.py", "app = 1\n")
        _seed(tmp_path, "backend/routers/book.py", "router = 1\n")
        _seed(tmp_path, "backend/routers/user.py", "router = 2\n")
        _seed(tmp_path, "frontend/src/App.tsx", "export default 1;\n")
        _seed(tmp_path, "frontend/src/index.css", "body {}\n")
        ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)

        all_res = _call(ex, "list_files", {})
        assert all_res.succeeded
        assert all_res.payload["total"] == 5

        tsx_res = _call(ex, "list_files", {"glob": "*.tsx"})
        assert tsx_res.succeeded
        assert tsx_res.payload["total"] == 1
        assert tsx_res.payload["files"].splitlines() == ["frontend/src/App.tsx 18"]

        scoped_res = _call(ex, "list_files", {"path": "backend", "glob": "routers/*.py"})
        assert scoped_res.succeeded
        paths = [line.rsplit(" ", 1)[0] for line in scoped_res.payload["files"].splitlines()]
        assert paths == ["backend/routers/book.py", "backend/routers/user.py"]

    def test_list_files_refuses_traversal_and_symlink_escape(self, tmp_path):
        ws = tmp_path / "ws"
        outside = tmp_path / "outside"
        ws.mkdir()
        outside.mkdir()
        (ws / "ok.py").write_text("x = 1\n", encoding="utf-8")
        (outside / "secret.txt").write_text("SECRET\n", encoding="utf-8")
        ex = ToolExecutor(workspace=str(ws), per_write_diagnostics=False)

        trav = _call(ex, "list_files", {"path": "../outside"})
        assert not trav.succeeded
        assert "Path traversal blocked" in trav.payload["error"]

        try:
            os.symlink(outside, ws / "escape_dir")
        except (OSError, NotImplementedError):
            pytest.skip("symlinks unavailable on this platform")
        sym = _call(ex, "list_files", {"path": "escape_dir"})
        assert not sym.succeeded
        assert "Path traversal blocked" in sym.payload["error"]
        assert "secret.txt" not in str(sym.payload)


# ======================================================================
# 3. Richer search_in_files
# ======================================================================


class TestSearchInFilesEnhanced:

    def test_search_scoped_to_subdir_and_single_file(self, tmp_path):
        _seed(tmp_path, "backend/routers/book.py", "def list_books():\n    return []\n")
        _seed(tmp_path, "backend/main.py", "def list_routes():\n    return []\n")
        _seed(tmp_path, "frontend/App.tsx", "function listItems() {}\n")
        ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)

        sub = _call(ex, "search_in_files", {"pattern": "list_", "path": "backend/routers"})
        assert sub.succeeded
        assert [m["file"] for m in sub.payload["matches"]] == ["backend/routers/book.py"]

        single = _call(ex, "search_in_files", {"pattern": "list_", "path": "backend/main.py"})
        assert single.succeeded
        assert [m["file"] for m in single.payload["matches"]] == ["backend/main.py"]

    def test_search_files_with_matches_not_capped_at_50_lines(self, tmp_path):
        # 5 files x 20 matching lines = 100 total matches; files_with_matches must return all 5 files.
        for i in range(5):
            _seed(tmp_path, f"pkg/mod_{i}.py", "".join(f"needle_{j} = {j}\n" for j in range(20)))
        ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)

        res = _call(ex, "search_in_files", {"pattern": "needle_", "output_mode": "files_with_matches"})
        assert res.succeeded
        assert res.payload["total"] == 5
        assert sorted(res.payload["files"]) == [f"pkg/mod_{i}.py" for i in range(5)]

    def test_search_count_mode(self, tmp_path):
        _seed(tmp_path, "a.py", "hit 1\nmiss\nhit 2\nhit 3\n")
        _seed(tmp_path, "b.py", "hit 1\n")
        _seed(tmp_path, "c.py", "nothing here\n")
        ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)

        res = _call(ex, "search_in_files", {"pattern": "hit", "output_mode": "count"})
        assert res.succeeded
        assert res.payload["counts"] == {"a.py": 3, "b.py": 1}
        assert res.payload["total"] == 4

    def test_search_context_lines_no_duplicate_lines_across_adjacent_matches(self, tmp_path):
        _seed(
            tmp_path,
            "sample.py",
            "\n".join([
                "line 1",
                "line 2",
                "MATCH A",
                "line 4",
                "MATCH B",
                "MATCH C",
                "line 7",
                "line 8",
            ]) + "\n",
        )
        ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)

        res = _call(ex, "search_in_files", {"pattern": "MATCH", "context_lines": 2})
        assert res.succeeded
        matches = res.payload["matches"]
        assert [m["line"] for m in matches] == [3, 5, 6]
        assert matches[0]["before"] == ["line 1", "line 2"]
        assert matches[0]["after"] == ["line 4"]
        assert matches[1]["before"] == []
        assert matches[1]["after"] == []
        assert matches[2]["before"] == []
        assert matches[2]["after"] == ["line 7", "line 8"]

        # Flatten all emitted lines and confirm every line appears once.
        emitted = []
        for m in matches:
            emitted.extend(m["before"])
            emitted.append(m["text"])
            emitted.extend(m["after"])
        assert emitted == [
            "line 1", "line 2", "MATCH A", "line 4", "MATCH B", "MATCH C", "line 7", "line 8",
        ]

    def test_search_refuses_traversal_and_symlink_escape(self, tmp_path):
        ws = tmp_path / "ws"
        outside = tmp_path / "outside"
        ws.mkdir()
        outside.mkdir()
        (outside / "secret.txt").write_text("TOKEN=xyz\n", encoding="utf-8")
        ex = ToolExecutor(workspace=str(ws), per_write_diagnostics=False)

        trav = _call(ex, "search_in_files", {"pattern": "TOKEN", "path": "../outside"})
        assert not trav.succeeded
        assert "Path traversal blocked" in trav.payload["error"]

        try:
            os.symlink(outside / "secret.txt", ws / "leak.txt")
        except (OSError, NotImplementedError):
            pytest.skip("symlinks unavailable on this platform")
        sym = _call(ex, "search_in_files", {"pattern": "TOKEN", "path": "leak.txt"})
        assert not sym.succeeded
        assert "Path traversal blocked" in sym.payload["error"]
        assert "xyz" not in str(sym.payload)

    def test_search_rejects_invalid_context_lines_bounds(self, tmp_path):
        _seed(tmp_path, "a.py", "hello\n")
        ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)
        for bad in (-1,):  # above 5 is clamped: test_tool_search_context_clamp.py
            res = _call(ex, "search_in_files", {"pattern": "hello", "context_lines": bad})
            assert not res.succeeded
            assert "context_lines" in res.payload["error"]
