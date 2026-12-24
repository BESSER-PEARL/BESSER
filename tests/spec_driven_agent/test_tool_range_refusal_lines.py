"""A refused range edit on an existing file shows the CURRENT lines it asked for, with a
fresh read_id, so the next call can be the edit instead of a read_file turn.

Campaign 2026-12-09 (52 qwen4 runs): replace_file_lines failed 16 of 30 calls; 9 were
``unread_range`` (an unknown read_id, or lines outside the read's displayed range). Only
the stale-handle refusal carried the lines (``located_range``); these two sent the model
to a separate read. Nothing is written without the model seeing the lines first.
"""

from __future__ import annotations

from besser.spec_driven_agent.agent.tool_executor import ToolExecutor

SOURCE = "".join(f"def f{n}():\n    return {n}\n\n" for n in range(1, 41))


def _executor(tmp_path) -> ToolExecutor:
    (tmp_path / "app.py").write_text(SOURCE, encoding="utf-8")
    return ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)


def _call(ex, tool, **args):
    return ex.execute_typed(tool, args)


def _edit_with_returned_handle(ex, located: dict) -> None:
    assert "    return 10" in located["lines"] and "29|" in located["lines"]
    done = _call(ex, "replace_file_lines", path="app.py", read_id=located["read_id"],
                 start_line=29, end_line=29, new_text="    return 100")
    assert done.succeeded, done.payload
    assert "    return 100\n" in open(f"{ex.workspace}/app.py", encoding="utf-8").read()


def test_unknown_read_id_refusal_carries_the_current_lines_and_a_working_handle(tmp_path):
    ex = _executor(tmp_path)
    refused = _call(ex, "replace_file_lines", path="app.py", read_id="25:1",
                    start_line=28, end_line=30, new_text="def f10():\n    return 100\n")
    assert not refused.succeeded
    assert refused.payload["rejection_kind"] == "unread_range"
    assert open(f"{ex.workspace}/app.py", encoding="utf-8").read() == SOURCE
    located = refused.payload["located_range"]
    assert (located["start_line"], located["end_line"]) == (28, 30)
    assert refused.payload["edit_recovery"] == {"next_tool": "replace_file_lines"}
    _edit_with_returned_handle(ex, located)


def test_lines_outside_the_displayed_range_come_back_with_a_working_handle(tmp_path):
    ex = _executor(tmp_path)
    read = _call(ex, "read_file", path="app.py", offset=0, limit=10).payload
    refused = _call(ex, "replace_file_lines", path="app.py", read_id=read["read_id"],
                    start_line=28, end_line=30, new_text="def f10():\n    return 100\n")
    assert not refused.succeeded
    assert refused.payload["rejection_kind"] == "unread_range"
    assert refused.payload["displayed_start_line"] == 1 and refused.payload["displayed_end_line"] == 10
    located = refused.payload["located_range"]
    assert (located["start_line"], located["end_line"]) == (28, 30)
    _edit_with_returned_handle(ex, located)


def test_span_past_the_end_is_cut_to_the_file_and_a_missing_file_gets_no_lines(tmp_path):
    ex = _executor(tmp_path)
    total = SOURCE.count("\n") + 1
    refused = _call(ex, "replace_file_lines", path="app.py", read_id="nope",
                    start_line=total - 1, end_line=total + 50, new_text="")
    assert refused.payload["located_range"]["end_line"] == total
    beyond = _call(ex, "replace_file_lines", path="app.py", read_id="nope",
                   start_line=total + 5, end_line=total + 9, new_text="")
    assert "located_range" not in beyond.payload
    missing = _call(ex, "replace_file_lines", path="gone.py", read_id="nope",
                    start_line=1, end_line=2, new_text="")
    assert not missing.succeeded and "located_range" not in missing.payload
