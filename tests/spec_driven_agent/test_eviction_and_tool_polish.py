"""Tests for edits[] history eviction/stubbing, search_in_files count cap, and modify_file ambiguity checks."""

from __future__ import annotations

import copy
import json

import pytest

from besser.spec_driven_agent.agent import tool_executor as te
from besser.spec_driven_agent.agent.history_eviction import (
    DEFAULT_PRESERVE_RECENT,
    DEFAULT_STALE_AFTER_TURNS,
    EVICTED_EDIT_BODY,
    REJECTED_DRAFT_PLACEHOLDER,
    _elide_tool_use,
    evict_stale_file_bodies,
    evict_superseded_file_bodies,
    without_rejected_edit_drafts,
)
from besser.spec_driven_agent.agent.tool_executor import ToolExecutor


class _Obj:
    """Minimal stand-in for an SDK content-block object (attribute access)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def _padding(pairs: int) -> list[dict]:
    out = []
    for i in range(pairs):
        out.append({"role": "assistant", "content": [{"type": "text", "text": f"step {i}"}]})
        out.append({"role": "user", "content": [{"type": "text", "text": "ok"}]})
    return out


# ======================================================================
# 1. history_eviction.py: edits[] stubbing & eviction
# ======================================================================


class TestEditsEvictionAndRejection:

    def test_without_rejected_edit_drafts_stubs_edits_list_without_mutation(self):
        hunks = [
            {"old_text": "alpha = 1\n" * 200, "new_text": "alpha = 2\n" * 200},
            {"old_text": "beta = 1\n" * 200, "new_text": "beta = 2\n" * 200},
        ]
        good_hunks = [{"old_text": "x = 1", "new_text": "x = 2"}]
        messages = [
            {"role": "user", "content": "Fix app.py"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "bad_batch",
                        "name": "modify_file",
                        "input": {"path": "app.py", "edits": hunks, "replace_all": False},
                    },
                    {
                        "type": "tool_use",
                        "id": "good_batch",
                        "name": "modify_file",
                        "input": {"path": "other.py", "edits": good_hunks},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "bad_batch",
                        "content": json.dumps({"error": "Hunk 2 failed", "would_write": "alpha = 2"}),
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "good_batch",
                        "content": json.dumps({"status": "modified", "path": "other.py"}),
                    },
                ],
            },
        ]
        snapshot = copy.deepcopy(messages)

        projected = without_rejected_edit_drafts(messages)

        # Input messages and nested edits lists/dicts must never be mutated.
        assert messages == snapshot
        assert projected is not messages

        bad_input = projected[1]["content"][0]["input"]
        assert bad_input["path"] == "app.py"
        assert bad_input["replace_all"] is False
        assert isinstance(bad_input["edits"], str)
        assert REJECTED_DRAFT_PLACEHOLDER in bad_input["edits"]
        assert "2 hunks" in bad_input["edits"]
        assert "alpha = 1" not in json.dumps(projected)
        assert "would_write" not in projected[2]["content"][0]["content"]
        assert projected[2]["content"][0]["is_error"] is True

        # The successful batch call in the same turn stays untouched.
        assert projected[1]["content"][1]["input"]["edits"] == good_hunks

    def test_without_rejected_edit_drafts_handles_sdk_object_block_with_one_hunk(self):
        obj_block = _Obj(
            type="tool_use",
            id="b1",
            name="modify_file",
            input={"path": "app.py", "edits": [{"old_text": "OLD", "new_text": "NEW"}]},
        )
        messages = [
            {"role": "user", "content": "Edit"},
            {"role": "assistant", "content": [obj_block]},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "b1", "content": '{"error": "miss"}'}],
            },
        ]

        projected = without_rejected_edit_drafts(messages)

        assert obj_block.input["edits"] == [{"old_text": "OLD", "new_text": "NEW"}]
        stubbed = projected[1]["content"][0]["input"]["edits"]
        assert REJECTED_DRAFT_PLACEHOLDER in stubbed
        assert "1 hunk)" in stubbed

    def test_elide_tool_use_stubs_large_edits_and_keeps_small_edits(self):
        # Multiple small hunks whose combined serialized size exceeds threshold.
        many_small_hunks = [
            {"old_text": f"old_{i} = " + ("x" * 100), "new_text": f"new_{i} = " + ("y" * 100)}
            for i in range(4)
        ]
        large_block = {
            "type": "tool_use",
            "id": "e1",
            "name": "modify_file",
            "input": {"path": "app.py", "edits": many_small_hunks, "replace_all": True},
        }
        before = copy.deepcopy(large_block)

        elided_block, did = _elide_tool_use(large_block, min_body_chars=600)

        assert did is True
        assert large_block == before
        assert elided_block["input"]["path"] == "app.py"
        assert elided_block["input"]["replace_all"] is True
        assert EVICTED_EDIT_BODY in elided_block["input"]["edits"]
        assert "4 hunks" in elided_block["input"]["edits"]

        small_block = {
            "type": "tool_use",
            "id": "e2",
            "name": "modify_file",
            "input": {"path": "app.py", "edits": [{"old_text": "a = 1", "new_text": "a = 2"}]},
        }
        kept_block, did_small = _elide_tool_use(small_block, min_body_chars=600)
        assert did_small is False
        assert kept_block is small_block

    def test_evict_stale_file_bodies_is_idempotent_on_edits_list(self):
        hunks = [{"old_text": "a = 1\n" * 200, "new_text": "a = 2\n" * 200}]
        msgs = [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "e1",
                        "name": "modify_file",
                        "input": {"path": "app.py", "edits": hunks},
                    }
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "e1", "content": '{"status":"modified"}'}],
            },
        ] + _padding(DEFAULT_PRESERVE_RECENT)

        once, count1 = evict_stale_file_bodies(msgs, min_body_chars=100)
        twice, count2 = evict_stale_file_bodies(once, min_body_chars=100)

        assert count1 == 1
        assert EVICTED_EDIT_BODY in once[0]["content"][0]["input"]["edits"]
        assert count2 == 0
        assert twice is once

    def test_evict_superseded_file_bodies_stubs_stale_edits_list(self):
        hunks = [
            {"old_text": "line_a = 1\n" * 150, "new_text": "line_a = 2\n" * 150},
            {"old_text": "line_b = 1\n" * 150, "new_text": "line_b = 2\n" * 150},
        ]
        messages = [
            {"role": "user", "content": "Update app.py"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "e1",
                        "name": "modify_file",
                        "input": {"path": "app.py", "edits": hunks},
                    }
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "e1", "content": '{"status":"modified"}'}],
            },
        ] + _padding(DEFAULT_STALE_AFTER_TURNS)

        out, stubbed = evict_superseded_file_bodies(messages, batch_share=0, min_batch_chars=0)

        assert stubbed == 1
        stub = out[1]["content"][0]["input"]["edits"]
        assert EVICTED_EDIT_BODY in stub
        assert "2 hunks" in stub
        assert "line_a = 1" not in json.dumps(out)

    def test_executor_refuses_stubbed_edits_string_echoed_back(self, tmp_path):
        (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
        ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)

        res = ex.execute_typed("modify_file", {
            "path": "app.py",
            "edits": f"{EVICTED_EDIT_BODY} (2 hunks)",
        })
        assert not res.succeeded
        assert res.payload.get("rejection_kind") == "placeholder"
        assert (tmp_path / "app.py").read_text(encoding="utf-8") == "x = 1\n"


# ======================================================================
# 2. tool_executor.py: search_in_files(output_mode="count") cap
# ======================================================================


class TestSearchInFilesCountCap:

    def test_count_mode_caps_counts_at_search_files_max_and_preserves_accurate_total(self, tmp_path):
        total_files = te._SEARCH_FILES_MAX + 5
        for i in range(total_files):
            (tmp_path / f"mod_{i:03d}.py").write_text("needle = 1\nneedle = 2\n", encoding="utf-8")
        ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)

        res = ex.execute_typed("search_in_files", {"pattern": "needle", "output_mode": "count"})

        assert res.succeeded, res.payload
        assert len(res.payload["counts"]) == te._SEARCH_FILES_MAX
        assert res.payload["total"] == total_files * 2
        assert res.payload["truncated"] is True
        assert str(te._SEARCH_FILES_MAX) in res.payload["hint"]
        assert str(total_files) in res.payload["hint"]

    def test_count_mode_under_cap_has_no_truncated_flag(self, tmp_path):
        for i in range(3):
            (tmp_path / f"m_{i}.py").write_text("needle = 1\n", encoding="utf-8")
        ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)

        res = ex.execute_typed("search_in_files", {"pattern": "needle", "output_mode": "count"})

        assert res.succeeded
        assert len(res.payload["counts"]) == 3
        assert res.payload["total"] == 3
        assert "truncated" not in res.payload
        assert "hint" not in res.payload


# ======================================================================
# 3. tool_executor.py: reject ambiguous modify_file calls
# ======================================================================


class TestModifyFileAmbiguityCheck:

    @pytest.mark.parametrize("ambiguous_args", [
        {
            "path": "app.py",
            "edits": [{"old_text": "a = 1", "new_text": "a = 2"}],
            "old_text": "b = 1",
            "new_text": "b = 2",
        },
        {
            "path": "app.py",
            "edits": [{"old_text": "a = 1", "new_text": "a = 2"}],
            "old_text": "b = 1",
        },
        {
            "path": "app.py",
            "edits": [{"old_text": "a = 1", "new_text": "a = 2"}],
            "new_text": "b = 2",
        },
        {
            "path": "app.py",
            "edits": [],
            "old_text": "a = 1",
            "new_text": "a = 2",
        },
    ])
    def test_rejects_both_edits_and_single_edit_fields(self, tmp_path, ambiguous_args):
        original = "a = 1\nb = 1\n"
        (tmp_path / "app.py").write_text(original, encoding="utf-8")
        ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)

        res = ex.execute_typed("modify_file", ambiguous_args)

        assert not res.succeeded
        assert "not both" in res.payload["error"]
        assert (tmp_path / "app.py").read_text(encoding="utf-8") == original

    def test_allows_edits_with_explicit_null_old_and_new_text(self, tmp_path):
        (tmp_path / "app.py").write_text("a = 1\n", encoding="utf-8")
        ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)

        res = ex.execute_typed("modify_file", {
            "path": "app.py",
            "edits": [{"old_text": "a = 1", "new_text": "a = 2"}],
            "old_text": None,
            "new_text": None,
        })

        assert res.succeeded, res.payload
        assert (tmp_path / "app.py").read_text(encoding="utf-8") == "a = 2\n"

    def test_allows_single_edit_with_explicit_null_edits(self, tmp_path):
        (tmp_path / "app.py").write_text("a = 1\n", encoding="utf-8")
        ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)

        res = ex.execute_typed("modify_file", {
            "path": "app.py",
            "edits": None,
            "old_text": "a = 1",
            "new_text": "a = 2",
        })

        assert res.succeeded, res.payload
        assert (tmp_path / "app.py").read_text(encoding="utf-8") == "a = 2\n"
