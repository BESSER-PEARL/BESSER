"""search_in_files clamps a context_lines above its maximum instead of refusing the call.

Campaign 2026-12-09 (52 qwen4 runs): 16 of the tool's 19 failures were
``context_lines`` over 5, most of them 6. Each refusal cost a turn for a number
that does no harm once clamped.
"""

from __future__ import annotations

from besser.spec_driven_agent.agent.tool_executor import ToolExecutor


def _executor(tmp_path) -> ToolExecutor:
    (tmp_path / "a.py").write_text("".join(f"line {n}\n" for n in range(1, 21)) + "MATCH\n" +
                                   "".join(f"tail {n}\n" for n in range(1, 21)), encoding="utf-8")
    return ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)


def test_context_lines_above_the_maximum_is_clamped_with_a_note(tmp_path):
    result = _executor(tmp_path).execute_typed("search_in_files", {"pattern": "MATCH", "context_lines": 6})
    assert result.succeeded, result.payload
    match = result.payload["matches"][0]
    assert match["line"] == 21
    assert len(match["before"]) == 5 and len(match["after"]) == 5
    assert "context_lines" in result.payload["note"] and "5" in result.payload["note"]


def test_clamp_note_survives_the_match_cap(tmp_path):
    (tmp_path / "many.py").write_text("hit\n" * 80, encoding="utf-8")
    ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)
    result = ex.execute_typed("search_in_files", {"pattern": "hit", "context_lines": 9, "file_glob": "many.py"})
    assert result.succeeded and result.payload["truncated"] is True
    assert "context_lines" in result.payload["note"]


def test_context_lines_in_range_has_no_note(tmp_path):
    result = _executor(tmp_path).execute_typed("search_in_files", {"pattern": "MATCH", "context_lines": 5})
    assert result.succeeded and "note" not in result.payload


def test_negative_and_non_integer_context_lines_are_still_refused(tmp_path):
    ex = _executor(tmp_path)
    for bad in (-1, True, 2.5):
        result = ex.execute_typed("search_in_files", {"pattern": "MATCH", "context_lines": bad})
        assert not result.succeeded and "context_lines" in result.payload["error"]
