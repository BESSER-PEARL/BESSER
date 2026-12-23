"""What works after a plain ``pip install besser``, with none of the extras or the editor backend's packages."""

import json
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest
from packaging.requirements import Requirement

from besser.cli.main import main
from besser.utilities.web_modeling_editor.backend.services.converters import process_agent_diagram

_REQUIREMENTS = Path(__file__).resolve().parents[2] / "requirements.txt"

# Runs besser command lines, one after the other in one process where the modules named in argv[1] do not import.
_RUNNER = """
import contextlib, io, json, sys

missing, commands = json.loads(sys.argv[1]), json.loads(sys.argv[2])

class NotInstalled:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if name.partition(".")[0] in missing:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)

for name in [name for name in sys.modules if name.partition(".")[0] in missing]:
    del sys.modules[name]  # what the environment's .pth files imported
sys.meta_path.insert(0, NotInstalled)
from besser.cli.main import main
from besser.utilities.web_modeling_editor.backend.services.converters import process_agent_diagram

for command in commands:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        main([*command, "--json"])
    print(out.getvalue().strip(), flush=True)
"""


def _missing_modules() -> list[str]:
    """The installed top-level modules that neither ``requirements.txt`` nor what it requires brings."""
    lines = [line.partition("#")[0].strip() for line in _REQUIREMENTS.read_text(encoding="utf-8").splitlines()]
    pending = [Requirement(line).name for line in lines if line]
    names: set[str] = set()
    while pending:
        name = re.sub(r"[-_.]+", "-", pending.pop()).lower()
        if name in names:
            continue
        names.add(name)
        for text in metadata.requires(name) or ():
            requirement = Requirement(text)
            if requirement.marker is None or requirement.marker.evaluate({"extra": ""}):
                pending.append(requirement.name)
    names.add("besser")
    return [module for module, owners in metadata.packages_distributions().items()
            if not any(re.sub(r"[-_.]+", "-", owner).lower() in names for owner in owners)]


@pytest.fixture
def plain(tmp_path):
    """Run besser command lines as a plain install would, and return their JSON results."""
    def run(*commands: list[str]) -> list[dict]:
        process = subprocess.run(
            [sys.executable, "-c", _RUNNER, json.dumps(_missing_modules()), json.dumps(commands)],
            cwd=tmp_path, capture_output=True, text=True, timeout=600, check=False,
        )
        assert process.returncode == 0, process.stderr
        return [json.loads(line) for line in process.stdout.splitlines()]
    return run


def test_editor_json_needs_no_extra(plain):
    """Reading it failed with "missing module: 'deep_translator'" and a requirements file of 185 MB to install."""
    kinds = ["domain", "object", "agent", "gui", "bpmn", "kg", "nn", "quantum", "state_machine", "component",
             "uml_deployment"]
    commands = [["schema", "project"], ["new", "shop.json"], ["generate", "pydantic", "shop.json", "-o", "out"]]
    for kind in kinds:
        commands += [["new", f"{kind}.py", "--kind", kind], ["convert", f"{kind}.py", "-o", f"{kind}.json"],
                     ["validate", f"{kind}.json", "--strict"], ["info", f"{kind}.json"],
                     ["convert", f"{kind}.json", "-o", f"{kind}_again.py"], ["validate", f"{kind}_again.py"]]
    results = plain(*commands)

    assert len(results) == len(commands)
    assert [(command, result["errors"]) for command, result in zip(commands, results) if not result["ok"]] == []


def test_csv_and_python_code_are_imported_without_an_extra(plain, write):
    write("book.csv", "id,title,pages\n1,Notes,120\n")
    write("app/models.py", "from dataclasses import dataclass\n\n@dataclass\nclass Author:\n    name: str\n")
    results = plain(["convert", "book.csv", "-o", "book.json"], ["info", "book.json"],
                    ["convert", "app", "--from", "code", "-o", "app.py"], ["info", "app.py"])

    assert [result["errors"] for result in results] == [[], [], [], []]
    assert [results[index]["models"][0]["classes"][0]["name"] for index in (1, 3)] == ["book", "Author"]


def test_an_agent_to_translate_stays_as_written_and_a_warning_says_so(plain, tmp_path):
    [created] = plain(["new", "agent.json", "--kind", "agent"])
    export = json.loads((tmp_path / "agent.json").read_text(encoding="utf-8"))
    export["project"]["diagrams"]["AgentDiagram"][0]["config"] = {"language": "French"}
    (tmp_path / "agent.json").write_text(json.dumps(export), encoding="utf-8")
    info, validated, converted, _, strict = plain(
        ["info", "agent.json"], ["validate", "agent.json"], ["convert", "agent.json", "-o", "agent.py"],
        ["new", "shop.json"], ["validate", "agent.json", "shop.json", "--strict"])

    warning = ("the agent's texts are not translated to french: that would send them to a translation service, which "
               "only the web editor does, when it generates the agent")
    assert created["ok"]
    for result in (info, validated, converted):
        assert result["ok"] and warning in result["warnings"]
    # The warning is the file's, not only the run's: with several files, it says which one --strict refuses.
    assert strict["warnings"] == [f"agent.json: {warning}"]
    assert [(entry["file"], entry["ok"], entry["warnings"]) for entry in strict["results"]] == [
        ("agent.json", False, [warning]), ("shop.json", True, [])]
    assert strict["diagnostics"] == [{"severity": "warning", "file": "agent.json", "message": warning}]


def test_with_deep_translator_only_the_editor_translates_an_agent(monkeypatch, tmp_path, capsys):
    """Every command that read the file sent its texts to Google Translate, 'besser open' included."""
    class Translator:
        def __init__(self, source, target):
            self.target = target

        def translate(self, text):
            return f"[{self.target}] {text}"

    monkeypatch.setitem(sys.modules, "deep_translator", type(sys)("deep_translator"))
    sys.modules["deep_translator"].GoogleTranslator = Translator
    path, script = tmp_path / "agent.json", tmp_path / "agent.py"
    main(["new", str(path), "--kind", "agent"])
    export = json.loads(path.read_text(encoding="utf-8"))
    export["project"]["diagrams"]["AgentDiagram"][0]["config"] = {"language": "French"}
    path.write_text(json.dumps(export), encoding="utf-8")
    capsys.readouterr()

    assert main(["convert", str(path), "-o", str(script), "--json"]) == 0
    assert "not translated to french" in json.loads(capsys.readouterr().out)["warnings"][0]
    assert "[fr] " not in script.read_text(encoding="utf-8")

    agent = process_agent_diagram(export["project"]["diagrams"]["AgentDiagram"][0])
    assert "[fr] Hello" in [sentence for intent in agent.intents for sentence in intent.training_sentences]
