"""A string argument a model split into an array of chunks is joined back.

OpenHands (openhands-sdk/openhands/sdk/agent/utils.py, ``_is_chunked_str_field``)
records minimax-m2.5 sending ``old_str`` / ``new_str`` as a JSON array of string
pieces. BESSER refused such a call ("content must be a string, got an array"),
so the turn was lost. The provider layer now joins the pieces of an edit body
(content, old_text, new_text) where the schema allows only a string and every
piece is a string, nested edits included. Other strings are left alone: a
command sent as argv must not be glued into one word.
"""

import json
from types import SimpleNamespace

from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.agent.tools import get_tools_for
from besser.spec_driven_agent.providers.tool_input import coerce_to_schema, normalize_tool_blocks

TOOLS = get_tools_for(allow_shell=True)


def _call(name, arguments):
    block = SimpleNamespace(type="tool_use", id="call-1", name=name, input=arguments)
    return normalize_tool_blocks([block], TOOLS)[0]


def test_a_chunked_write_lands_on_disk(tmp_path):
    block = _call("write_file", {"path": "notes.txt", "content": ["first half, ", "second half\n"]})

    result = json.loads(ToolExecutor(workspace=str(tmp_path)).execute(block.name, block.input))

    assert "error" not in result, result
    assert (tmp_path / "notes.txt").read_text() == "first half, second half\n"
    assert block.input["content"] == "first half, second half\n"  # the history keeps the joined text


def test_chunked_edit_bodies_inside_edits_are_joined(tmp_path):
    (tmp_path / "app.py").write_text("x = 1\ny = 2\n")
    block = _call("modify_file", {"path": "app.py", "edits": [
        {"old_text": ["x = ", "1"], "new_text": ["x = ", "10"]},
    ]})

    result = json.loads(ToolExecutor(workspace=str(tmp_path)).execute(block.name, block.input))

    assert "error" not in result, result
    assert (tmp_path / "app.py").read_text() == "x = 10\ny = 2\n"


def test_only_all_string_lists_on_string_only_edit_bodies_are_joined():
    string_only = {"type": "string"}
    assert coerce_to_schema(["a", 1], string_only, "content") == ["a", 1]
    assert coerce_to_schema([], string_only, "content") == []
    assert coerce_to_schema(["a", "b"], {"type": ["string", "array"]}, "content") == ["a", "b"]
    assert coerce_to_schema(["a", "b"], {"type": "array", "items": {"type": "string"}}, "content") == ["a", "b"]
    assert coerce_to_schema(["a", "b"], string_only, "content") == "ab"


def test_a_command_sent_as_argv_is_not_run_as_one_word(tmp_path):
    """["npm", "install"] joined would run "npminstall"; it stays a refused array."""
    block = _call("run_command", {"command": ["npm", "install"]})

    result = json.loads(ToolExecutor(workspace=str(tmp_path), allow_shell=True)
                        .execute(block.name, block.input))

    assert block.input["command"] == ["npm", "install"]
    assert result["error"].startswith("run_command was not run: command must be a string")


def test_a_stringified_array_is_still_decoded_where_an_array_is_declared():
    """The inverse slip keeps working: a string for an array becomes the array."""
    schema = {"type": "array", "items": {"type": "string"}}

    assert coerce_to_schema('["a", "b"]', schema) == ["a", "b"]
