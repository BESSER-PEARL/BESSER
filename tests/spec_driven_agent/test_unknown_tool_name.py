"""A tool name the run does not offer is mapped to its tool when that is
unambiguous, and otherwise refused with the names that do exist.

The executor answered a bare "Unknown tool: X", so a model that called
``bash`` (or ``Write``, ``str_replace``) learned nothing and could spend the
next turn the same way. OpenHands maps such names (``TOOL_NAME_ALIASES``) and
cuts a mangled name such as ``str_replace </parameter`` to its identifier;
SWE-agent lists the available commands. The provider layer now renames an
unregistered name to an offered tool before anything plans on it, and the
executor's refusal lists the callable tools.
"""

import json
from types import SimpleNamespace

import pytest

from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.agent.tools import get_tools_for
from besser.spec_driven_agent.providers.tool_input import normalize_tool_blocks, resolve_tool_name

TOOLS = get_tools_for(allow_shell=True)
NO_SHELL_TOOLS = get_tools_for(allow_shell=False)


def _renamed(name, tools=TOOLS):
    block = SimpleNamespace(type="tool_use", id="call-1", name=name, input={})
    return normalize_tool_blocks([block], tools)[0].name


@pytest.mark.parametrize("name, expected", [
    ("bash", "run_command"), ("Bash", "run_command"), ("shell", "run_command"),
    ("execute_bash", "run_command"),
    ("write", "write_file"), ("Write", "write_file"), ("create_file", "write_file"),
    ("edit", "modify_file"), ("str_replace", "modify_file"), ("edit_file", "modify_file"),
    ("str_replace </parameter", "modify_file"),
    ("WriteFile", "write_file"), ("write-file", "write_file"), ("Read_File", "read_file"),
])
def test_an_unambiguous_alias_is_renamed_to_the_offered_tool(name, expected):
    assert _renamed(name) == expected


def test_an_offered_name_is_never_renamed():
    assert _renamed("run_command") == "run_command"
    assert resolve_tool_name("read_file", ["read_file", "readfile"]) == "read_file"


def test_an_alias_to_a_tool_the_run_does_not_offer_stays_unknown():
    """Shell off: run_command is not offered, so bash is not renamed into it."""
    assert _renamed("bash", NO_SHELL_TOOLS) == "bash"


def test_names_that_fold_together_are_ambiguous_and_not_renamed():
    assert resolve_tool_name("readfile", ["read_file", "Read_File"]) is None
    assert resolve_tool_name("fetch_url", ["read_file"]) is None


def test_an_unknown_tool_is_refused_with_the_callable_names(tmp_path):
    executor = ToolExecutor(workspace=str(tmp_path), allow_shell=False)

    error = json.loads(executor.execute_typed("bash", {"command": "ls"},
                                              offered_tools=NO_SHELL_TOOLS).to_json())["error"]

    assert error.startswith("Unknown tool: bash.")
    assert "read_file" in error and "write_file" in error
    assert "run_command" not in error  # not callable in this run


def test_an_unknown_tool_without_a_menu_lists_only_callable_handlers(tmp_path):
    executor = ToolExecutor(workspace=str(tmp_path), allow_shell=False)

    error = json.loads(executor.execute("bash", {"command": "ls"}))["error"]

    assert "modify_file" in error
    assert "run_command" not in error


def test_an_anthropic_block_is_renamed_too():
    import anthropic.types as at

    block = at.ToolUseBlock(type="tool_use", id="call-1", name="Bash", input={"command": "ls"})

    assert normalize_tool_blocks([block], TOOLS)[0].name == "run_command"
