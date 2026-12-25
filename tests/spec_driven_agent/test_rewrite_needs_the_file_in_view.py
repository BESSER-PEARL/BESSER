"""``write_file`` replaces an existing file only while the conversation shows it as it is now.

A compaction and each repair attempt start a conversation without the file, and a command can change
it after it was read. A rewrite from memory then dropped code without a word.
"""
import json

import pytest

from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.agent.tools import tool_result_text
from tests.spec_driven_agent.test_phase3_fix_loop_acts import BLOCKER, _Block, _build, _prose, _Usage

RULES = "".join(f"export function rule{n}(v: number) {{\n  return v * {n};\n}}\n" for n in range(40))
SHORT = "export function rule0(v: number) {\n  return v;\n}\n"


def _run(executor, name, **arguments):
    return executor.execute_typed(name, arguments).payload


class _Conversation:
    """Calls through the real executor, kept as the message history the model sees."""

    def __init__(self, executor):
        self.executor = executor
        self.messages = [{"role": "user", "content": "Build it."}]

    def call(self, name, **arguments):
        payload = _run(self.executor, name, **arguments)
        call_id = f"t{len(self.messages)}"
        self.messages += [
            {"role": "assistant", "content": [{"type": "tool_use", "id": call_id, "name": name, "input": arguments}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id,
                                          "content": tool_result_text(name, arguments["path"], payload)}]}]


def test_after_a_compaction_only_the_files_still_shown_can_be_rewritten(tmp_path):
    orchestrator = _build(tmp_path, _OneRewrite())
    (tmp_path / "late.ts").write_text(RULES.replace("rule", "late"), encoding="utf-8")
    talk = _Conversation(orchestrator.executor)
    (tmp_path / "rules.ts").write_text(RULES, encoding="utf-8")
    talk.call("read_file", path="rules.ts")
    for n in range(45):
        (tmp_path / f"x{n}.ts").write_text(
            "".join(f"export const x{n}_{i} = 'words that give this line a length {i}';\n" for i in range(150)),
            encoding="utf-8")
        talk.call("read_file", path=f"x{n}.ts")
    talk.call("read_file", path="late.ts")

    shown = json.dumps(orchestrator._maybe_compact(talk.messages))

    assert "rule7(" not in shown and "late7(" in shown, "the compaction this test needs did not happen"
    refused = _run(orchestrator.executor, "write_file", path="rules.ts", content=SHORT)
    assert "no longer shows all of it" in refused.get("error", ""), refused
    assert (tmp_path / "rules.ts").read_text(encoding="utf-8") == RULES
    assert _run(orchestrator.executor, "write_file", path="late.ts", content=SHORT).get("status") == "written"


class _OneRewrite:
    """Rewrites rules.ts from memory in its first turn, then ends."""
    model = "mock-model"

    def __init__(self):
        self.usage = _Usage()
        self.turns = 0

    def chat(self, system, messages, tools, **_kwargs):
        self.turns += 1
        if self.turns > 1:
            return _prose(self.turns)
        return {"stop_reason": "tool_use", "content": [
            _Block("tool_use", id="w1", name="write_file", input={"path": "rules.ts", "content": SHORT})]}


@pytest.mark.parametrize("start", ["repair attempt", "fix of a reported error"])
def test_a_new_conversation_has_seen_no_file(tmp_path, start):
    orchestrator = _build(tmp_path, _OneRewrite())
    assert _run(orchestrator.executor, "write_file", path="rules.ts", content=RULES)["status"] == "written"

    if start == "repair attempt":
        orchestrator._phase3_fix_turns([BLOCKER], True, {}, None)
    else:
        orchestrator.fix_error("TypeError: rule0 is not a function")

    assert orchestrator.client.turns > 1, "the rewrite was not tried"
    assert (tmp_path / "rules.ts").read_text(encoding="utf-8") == RULES


@pytest.mark.parametrize("seen_by", ["read_file", "write_file"])
def test_a_change_made_since_the_file_was_seen_is_not_dropped(tmp_path, seen_by):
    executor = ToolExecutor(workspace=str(tmp_path))
    if seen_by == "write_file":
        _run(executor, "write_file", path="rules.ts", content=RULES)
    else:
        (tmp_path / "rules.ts").write_text(RULES, encoding="utf-8")
        _run(executor, "read_file", path="rules.ts")
    with open(tmp_path / "rules.ts", "a", encoding="utf-8") as handle:
        handle.write("export const added = 1;\n")

    refused = _run(executor, "write_file", path="rules.ts", content=RULES)
    assert "changed after you last saw it" in refused.get("error", ""), refused
    assert "added" in (tmp_path / "rules.ts").read_text(encoding="utf-8")

    _run(executor, "read_file", path="rules.ts")
    assert _run(executor, "write_file", path="rules.ts", content=RULES).get("status") == "written"


def test_the_models_own_edits_and_the_pins_made_for_it_keep_the_file_in_view(tmp_path):
    executor = ToolExecutor(workspace=str(tmp_path))
    _run(executor, "write_file", path="rules.ts", content=RULES)
    _run(executor, "modify_file", path="rules.ts", old_text="return v * 7;", new_text="return v * 70;")
    read = _run(executor, "read_file", path="rules.ts")
    _run(executor, "replace_file_lines", path="rules.ts", read_id=read["read_id"], start_line=2, end_line=2,
         new_text="  return 0;")
    assert _run(executor, "write_file", path="rules.ts", content=RULES).get("status") == "written"

    written = _run(executor, "write_file", path="requirements.txt", content="passlib[bcrypt]\n")
    assert written.get("pinned"), "this case needs a file the write pins"
    again = _run(executor, "write_file", path="requirements.txt", content="fastapi\n")
    assert again.get("status") == "written", again


def test_an_edit_does_not_put_a_changed_file_back_in_view(tmp_path):
    executor = ToolExecutor(workspace=str(tmp_path))
    _run(executor, "write_file", path="rules.ts", content=RULES)
    with open(tmp_path / "rules.ts", "a", encoding="utf-8") as handle:
        handle.write("export const added = 1;\n")
    assert _run(executor, "modify_file", path="rules.ts", old_text="return v * 7;",
                new_text="return v * 70;")["status"] == "modified"

    assert "changed after you last saw it" in _run(
        executor, "write_file", path="rules.ts", content=RULES).get("error", "")
