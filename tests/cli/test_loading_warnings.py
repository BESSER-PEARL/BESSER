"""What loading a model file left undone is said by the commands that read it, not only by validate and info."""

import json
import sys

import pytest

from besser.cli.main import main

WARNING = ("the agent's texts are not translated to french: deep-translator is not installed; "
           'install it with: pip install "besser[agents]"')


@pytest.fixture
def untranslated_agent(tmp_path, monkeypatch, capsys):
    """agent.json, whose agent is to be translated to French, where deep-translator is not installed."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "deep_translator", None)
    main(["new", "agent.json", "--kind", "agent"])
    export = json.loads((tmp_path / "agent.json").read_text(encoding="utf-8"))
    export["project"]["diagrams"]["AgentDiagram"][0]["config"] = {"language": "French"}
    (tmp_path / "agent.json").write_text(json.dumps(export), encoding="utf-8")
    capsys.readouterr()
    return "agent.json"


@pytest.mark.parametrize("command", [["view", "-o", "agent.mmd"], ["open"]])
def test_view_and_open(untranslated_agent, command, capsys):
    status = main([*command, untranslated_agent, "--json"])

    assert (status, json.loads(capsys.readouterr().out)["warnings"]) == (0, [WARNING])


def test_a_spec_driven_run(untranslated_agent):
    """The run is paid for: the agent in the wrong language is no surprise at its end."""
    from besser.cli.spec_driven_command import _models

    assert _models(untranslated_agent)[2] == [WARNING]
