"""run_command on a command whose shell was ended by a signal.

``pkill -f <pattern>`` matches full command lines, and the shell running the
command has the pattern in its own command line, so on Linux it stops itself:
the result was ``exit_code: -15`` with empty output and no word of why.
"""

import pytest

from besser.spec_driven_agent.agent.tool_executor import ToolExecutor


@pytest.fixture
def executor(tmp_path):
    ex = ToolExecutor(str(tmp_path), allow_shell=True)
    yield ex
    ex.close()


def test_a_command_ended_by_a_signal_says_which(executor):
    result = executor._run_command({"command": "kill -TERM $$"})

    assert result["exit_code"] == -15 and result["success"] is False
    assert "SIGTERM" in result["note"] and "pkill" not in result["note"]


def test_a_pkill_that_matches_its_own_shell_is_explained(executor):
    # Linux's pkill ends the shell itself; macOS's spares its ancestors, so `kill $$` stands in.
    result = executor._run_command({"command": 'pkill -f "zz-no-such-process"; kill -TERM $$'})

    assert result["exit_code"] == -15
    assert "SIGTERM" in result["note"]
    assert "pkill -f" in result["note"] and "its own command line" in result["note"]


def test_a_normal_failure_gets_no_signal_note(executor):
    result = executor._run_command({"command": "exit 3"})

    assert result["exit_code"] == 3 and "note" not in result
