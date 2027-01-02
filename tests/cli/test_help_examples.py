"""The examples of ``besser model --help`` run as they are written, on the starter each block names."""

import re
import subprocess
import sys

import pytest

from besser.cli.main import _MODEL_EDIT_EXAMPLES, _MODEL_OPERATION_ARGUMENTS

# Kind of the starter a block names -> its commands.
BLOCKS = {re.search(r"besser new model\.py --kind (\w+)", block)[1]: block[block.index("  besser model"):]
          for block in _MODEL_EDIT_EXAMPLES.split("\n\n") if "  besser model" in block}


def test_every_example_is_in_a_block():
    assert list(BLOCKS) == ["gui", "agent", "state_machine", "bpmn", "nn"]
    assert sum(block.count("  besser model ") for block in BLOCKS.values()) == _MODEL_EDIT_EXAMPLES.count(
        "\n  besser model ")


@pytest.mark.skipif(sys.platform == "win32", reason="'bash' may be the one of a Linux that is not installed")
@pytest.mark.parametrize("kind", BLOCKS)
def test_the_examples_of_the_help_run_on_their_starter(kind, besser, tmp_path):
    assert besser("new", "model.py", "--kind", kind).returncode == 0
    # failglob: an unquoted ? * or [ fails, as it does in zsh.
    script = f'set -e; shopt -s failglob; besser() {{ "{sys.executable}" -m besser "$@"; }}\n{BLOCKS[kind]}'
    run = subprocess.run(["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert run.stdout.count("model.py: ") == BLOCKS[kind].count("  besser model "), run.stdout
    assert "no change" not in run.stdout


def test_an_example_in_the_help_of_an_operation_is_one_of_those_that_run():
    examples = [example for arguments in _MODEL_OPERATION_ARGUMENTS.values() for _, options in arguments
                for example in re.findall(r"e\.g\. '?([^']+)", options["help"])]
    assert len(examples) >= 3
    assert [example for example in examples if example not in _MODEL_EDIT_EXAMPLES] == []
