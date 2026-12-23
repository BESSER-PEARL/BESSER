"""What loading a model file left undone is said by the commands that read it, not only by validate and info."""

import json

import pytest

from besser.cli.main import main

WARNING = ("the agent's texts are not translated to french: that would send them to a translation service, which "
           "only the web editor does, when it generates the agent")


@pytest.fixture
def untranslated_agent(tmp_path, monkeypatch, capsys):
    """agent.json, whose agent is to be translated to French."""
    monkeypatch.chdir(tmp_path)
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


def test_push(untranslated_agent, tmp_path, capsys):
    pytest.importorskip("pygit2", reason='push needs pip install "besser[github]"')
    (tmp_path / "bot").mkdir()
    (tmp_path / "bot" / "agent.py").write_text("print()\n", encoding="utf-8")

    status = main(["push", "ana/bot", "bot", "--model", untranslated_agent, "--dry-run", "--json"])

    assert (status, json.loads(capsys.readouterr().out)["warnings"]) == (0, [WARNING])


def test_a_spec_driven_run(untranslated_agent):
    """The run is paid for: the agent in the wrong language is no surprise at its end."""
    from besser.cli.spec_driven_command import _models

    assert _models(untranslated_agent)[2] == [WARNING]
