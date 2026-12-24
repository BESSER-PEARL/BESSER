"""read_file without a range on a large Python or TS/JS file: an outline and the first lines.

Campaign 2026-12-09 (52 qwen4 runs, own run only): 887 of 1,503 reads had no range and
returned the whole file; those reads were 46% of all tool-result characters. SWE-agent's
filemap and Roo's folded file context show a large file as its declarations instead. The
outline mints no read_id for lines it does not show, and a rewrite still needs the whole
file, which repeating the call (or the edit-recovery ladder's own step) returns.
"""

from __future__ import annotations

from besser.spec_driven_agent.agent import tool_executor as te
from besser.spec_driven_agent.agent.history_eviction import unseen_after_eviction
from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.agent.tools import FILE_TOOLS, parse_tool_result, tool_result_text


def _router(routes: int = 40) -> str:
    head = "from fastapi import APIRouter\nfrom .db import get_db\n\nrouter = APIRouter()\n\n\n"
    body = "".join(
        f'@router.get("/item{n}/")\nasync def get_item{n}(item_id: int):\n'
        + "".join(f"    value_{k} = item_id * {k}  # padding to make the file large\n" for k in range(8))
        + "    return value_0\n\n\n"
        for n in range(routes))
    return head + body + "class Helper:\n    name: str = 'x'\n\n    def run(self):\n        return 1\n"


def _page() -> str:
    return ('import React from "react";\nimport { api } from "../api";\n\n'
            'interface Props {\n  id: number;\n}\n\n'
            'export function Header() {\n  return <h1>Title</h1>;\n}\n\n'
            'export default function Page({ id }: Props) {\n'
            '  const load = async () => {\n    await api.get(id);\n  };\n'
            '  function remove(rowId: number) {\n    return api.delete(rowId);\n  }\n'
            + "".join(f'  // filler {n}\n  const v{n} = "{n}" + id + "padding padding padding padding";\n' for n in range(300))
            + '  return <div onClick={load}>{remove}</div>;\n}\n')


def _executor(tmp_path, files: dict[str, str]) -> ToolExecutor:
    for rel, text in files.items():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)


def _read(ex, **args):
    return ex.execute_typed("read_file", args).payload


def test_large_python_file_read_without_range_returns_outline_and_first_window(tmp_path):
    source = _router()
    assert len(source) > te.WHOLE_READ_MAX_CHARS
    ex = _executor(tmp_path, {"routers/items.py": source})
    result = _read(ex, path="routers/items.py")
    total = source.count("\n") + 1
    assert result["truncated"] is True and result["total_lines"] == total
    assert (result["start_line"], result["end_line"]) == (1, te.READ_WINDOW_LINES)
    assert result["content"].count("\n") == te.READ_WINDOW_LINES - 1
    outline = result["outline"]
    assert '7-17 | @router.get("/item0/")' in outline and "8 | async def get_item0(item_id: int):" in outline
    assert "async def get_item39" in outline and "class Helper:" in outline and "def run(self):" in outline
    assert "value_3" not in outline
    assert len(outline) + len(result["content"]) < len(source) / 2
    assert "offset" in result["hint"] and "repeat this call" in result["hint"]


def test_outline_read_authorizes_only_the_lines_it_shows(tmp_path):
    ex = _executor(tmp_path, {"routers/items.py": _router()})
    result = _read(ex, path="routers/items.py")
    refused = ex.execute_typed("replace_file_lines", {
        "path": "routers/items.py", "read_id": result["read_id"],
        "start_line": 200, "end_line": 201, "new_text": "x = 1\n"})
    assert not refused.succeeded and refused.payload["rejection_kind"] == "unread_range"
    written = ex.execute_typed("write_file", {"path": "routers/items.py", "content": "x = 1\n"})
    assert not written.succeeded and "only part" in written.payload["error"]


def test_repeating_the_call_returns_the_whole_file_and_unlocks_write_file(tmp_path):
    source = _router()
    ex = _executor(tmp_path, {"routers/items.py": source})
    assert "outline" in _read(ex, path="routers/items.py")
    again = _read(ex, path="routers/items.py")
    assert "outline" not in again and not again.get("truncated")
    assert again["content"].count("\n") == source.count("\n")
    rewritten = source.replace("return 1", "return 2")
    assert ex.execute_typed("write_file", {"path": "routers/items.py", "content": rewritten}).succeeded


def test_a_limit_reads_the_whole_large_file(tmp_path):
    source = _router()
    ex = _executor(tmp_path, {"routers/items.py": source})
    total = source.count("\n") + 1
    result = _read(ex, path="routers/items.py", limit=total)
    assert "outline" not in result and result["end_line"] == total


def test_the_ladder_rewrite_step_reads_the_whole_file(tmp_path):
    """After two refused edits the step is 'read_file on the WHOLE file (no offset/limit),
    then write_file': that exact call must return the whole file."""
    source = _router()
    ex = _executor(tmp_path, {"routers/items.py": source})
    for _ in range(2):
        missed = ex.execute_typed("modify_file", {"path": "routers/items.py",
                                                  "old_text": "no such line", "new_text": "x"})
        assert not missed.succeeded
    assert ex.rewrite_step("routers/items.py")
    result = _read(ex, path="routers/items.py")
    assert "outline" not in result and result["content"].count("\n") == source.count("\n")


def test_small_files_ranged_reads_and_other_types_are_unchanged(tmp_path):
    big_json = "[\n" + ",\n".join(f'  {{"id": {n}, "name": "item {n} padding padding"}}' for n in range(800)) + "\n]\n"
    small = "def f():\n    return 1\n"
    ex = _executor(tmp_path, {"small.py": small, "data.json": big_json, "routers/items.py": _router()})
    assert len(big_json) > te.WHOLE_READ_MAX_CHARS
    assert "outline" not in _read(ex, path="small.py") and not _read(ex, path="small.py").get("truncated")
    whole_json = _read(ex, path="data.json")
    assert "outline" not in whole_json and whole_json["content"].count("\n") == big_json.count("\n")
    ranged = _read(ex, path="routers/items.py", offset=100, limit=20)
    assert "outline" not in ranged and (ranged["start_line"], ranged["end_line"]) == (101, 120)


def test_unparsable_python_and_a_single_component_page_are_read_whole(tmp_path):
    broken = _router() + "def broken(:\n"
    one_component = 'import React from "react";\n\nexport default function Page() {\n' + "".join(
        f'  const v{n} = "{n} padding padding padding padding padding";\n' for n in range(400)) + "  return null;\n}\n"
    ex = _executor(tmp_path, {"broken.py": broken, "Page.tsx": one_component})
    assert "outline" not in _read(ex, path="broken.py")
    assert "outline" not in _read(ex, path="Page.tsx")


def test_tsx_outline_lists_top_level_and_nested_functions(tmp_path):
    page = _page()
    assert len(page) > te.WHOLE_READ_MAX_CHARS
    ex = _executor(tmp_path, {"src/Page.tsx": page})
    outline = _read(ex, path="src/Page.tsx")["outline"]
    lines = outline.split("\n")
    assert lines[0].endswith('| import React from "react";') and lines[0].strip().startswith("1-2 ")
    assert any(line.strip().startswith("4-6 |") and "interface Props" in line for line in lines)
    assert any(line.strip().startswith("8-10 |") and "export function Header()" in line for line in lines)
    assert any("export default function Page" in line for line in lines)
    assert any(line.strip().startswith("13 |") and "const load = async () =>" in line for line in lines)
    assert any("function remove(rowId: number)" in line for line in lines)
    assert "filler" not in outline and "const v1 " not in outline


def test_outline_result_round_trips_as_plain_text_and_is_not_a_whole_view(tmp_path):
    ex = _executor(tmp_path, {"routers/items.py": _router()})
    payload = _read(ex, path="routers/items.py")
    text = tool_result_text("read_file", "routers/items.py", payload)
    assert text.startswith(f"[routers/items.py lines 1-{te.READ_WINDOW_LINES} of {payload['total_lines']}, truncated, "
                           f"read_id {payload['read_id']}]")
    assert f"\n[outline of all {payload['total_lines']} lines]\n" in text and not text.lstrip("[").startswith("{")
    parsed = parse_tool_result(text)
    for field in ("content", "outline", "hint", "read_id", "start_line", "end_line", "total_lines", "truncated"):
        assert parsed[field] == payload[field], field
    call = {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read_file",
                                              "input": {"path": "routers/items.py"}}]}
    answer = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": text}]}
    stub = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "[omitted]"}]}
    old_call = {"role": "assistant", "content": [{"type": "tool_use", "id": "t0", "name": "read_file",
                                                  "input": {"path": "routers/items.py", "offset": 0, "limit": 5}}]}
    old_answer = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t0", "content": "x"}]}
    before = [old_call, old_answer, call, answer]
    after = [old_call, stub, call, answer]
    assert unseen_after_eviction(before, after) == {"routers/items.py"}


def test_outline_and_first_lines_fit_a_small_window_cap(tmp_path):
    ex = _executor(tmp_path, {"routers/items.py": _router()})
    ex.result_chars_cap = 9_000
    result = _read(ex, path="routers/items.py")
    assert "outline" in result
    assert len(result["outline"]) + len(result["content"]) <= 9_000 + 200


def test_read_file_description_states_the_bounds():
    text = next(tool for tool in FILE_TOOLS if tool["name"] == "read_file")["description"]
    assert f"{te.WHOLE_READ_MAX_CHARS:,} chars" in text and f"first {te.READ_WINDOW_LINES} lines" in text


def test_a_fix_prompt_seeds_a_named_file_under_its_budget_whole(tmp_path):
    """Phase 3 seeds the files a blocker names (up to 24,000 chars) as 'whole file': one
    between the outline cut-in and that budget must not come back as an outline."""
    from types import SimpleNamespace

    from besser.spec_driven_agent.pipeline.phase3_repair import _FIX_PROMPT_FILE_CHARS, Phase3RepairMixin

    source = _router(30)
    assert te.WHOLE_READ_MAX_CHARS < len(source) + source.count("\n") * 6 < _FIX_PROMPT_FILE_CHARS
    ex = _executor(tmp_path, {"routers/items.py": source})
    host = SimpleNamespace(output_dir=str(tmp_path), executor=ex)
    block = Phase3RepairMixin._seed_named_files(host, ["routers/items.py"])["routers/items.py"]
    assert "whole file" in block and f"{source.count(chr(10)) + 1}| " in block
    assert ex.execute_typed("write_file", {"path": "routers/items.py", "content": source + "\n"}).succeeded


# Review 2026-12-10 (review-night-3.md, SHOULD-FIX): the model batches its reads, so
# another read ran between an outline and its repeat and every round came back as an
# outline again. The repeat must work whatever ran in between.
def test_repeat_after_an_outline_works_when_other_reads_ran_in_between(tmp_path):
    ex = _executor(tmp_path, {"a.py": _router(), "b.py": _router(41), "s.py": "x = 1\n"})
    assert "outline" in _read(ex, path="a.py")
    assert "outline" in _read(ex, path="b.py")
    _read(ex, path="s.py")
    again_a, again_b = _read(ex, path="a.py"), _read(ex, path="b.py")
    assert "outline" not in again_a and "outline" not in again_b
    assert again_a["end_line"] > 60 and again_b["end_line"] > 60
