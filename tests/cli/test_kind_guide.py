"""The guide of a project whose model gives no web application: ``besser guide`` handed it the backend's."""

import re
import shlex

import pytest

from besser.cli.agent_files import GUIDE
from besser.cli.kind_guide import _KINDS, kind_guide

# 'besser init' of these kinds writes a besser.toml, so an AGENTS.md too.
WITH_OUTPUT = {"nn": "pytorch", "quantum": "qiskit", "bpmn": "bpmn", "deployment": "terraform",
               "uml_deployment": "docker_compose", "object": "jsonobject", "project": "python"}
OF_A_BACKEND = ("extensions.py", "/x/", "main_api", "add-screen", "routes")


@pytest.mark.parametrize("kind, output", WITH_OUTPUT.items())
def test_a_project_without_a_backend_gets_the_guide_of_its_kind(kind, output, besser, tmp_path):
    assert besser("init", "--kind", kind).returncode == 0
    guide = besser("guide").stdout
    # A project's one output is the Python classes of its class diagram.
    assert guide == kind_guide(["domain" if kind == "project" else kind], [output])
    assert guide in (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    assert not [word for word in OF_A_BACKEND if word in guide]


@pytest.mark.parametrize("kind", [kind for kind in _KINDS if kind not in ("domain", "object")])
def test_without_a_project_the_guide_is_that_of_the_model(kind, besser):
    """An object starter holds its class diagram too, of which a backend can be generated."""
    besser("new", "model.py", "--kind", kind)
    # The deployment starter also holds the components it deploys.
    assert besser("guide").stdout == kind_guide([kind, "component"] if kind == "uml_deployment" else [kind])
    assert besser("view", "model.py", "-o", "model.html").returncode == 0


def test_the_guide_does_not_execute_the_model(besser, write, tmp_path):
    write("model.py", "from besser.BUML.metamodel.nn import NN\nopen('executed', 'w')\nnetwork = NN(name='n')\n")
    assert "a neural network" in besser("guide").stdout
    assert not (tmp_path / "executed").exists()


def test_a_backend_beside_another_output_keeps_its_guide(besser, tmp_path):
    besser("init")
    with open(tmp_path / "besser.toml", "a", encoding="utf-8") as config:
        config.write('\n[output.schema]\ngenerator = "jsonschema"\nmodel = "model.py"\ndir = "schema"\n'
                     '\n[output.net]\ngenerator = "pytorch"\nmodel = "nn.py"\ndir = "net"\n')
    guide = besser("guide").stdout
    assert "backend/extensions.py" in guide and "a class diagram" not in guide
    assert guide.endswith(kind_guide(["nn"], ["net"]))


@pytest.mark.parametrize("kind", _KINDS)
def test_the_guide_is_short_and_its_changes_run_on_the_starter(kind, besser):
    guide = kind_guide([kind], ["out"])
    assert len(guide) < 1100 < len(GUIDE) / 4
    besser("new", "model.py", "--kind", kind)
    changes = re.findall(r"^- `(.*)`$", guide, re.M)
    assert len(changes) >= 3
    for change in changes:
        run = besser("model", *shlex.split(change))
        assert run.returncode == 0 and "no change" not in run.stdout, run.stderr
    if "besser schema" in guide:
        assert "add-element" in guide and besser("schema", kind).returncode == 0


def test_an_object_that_needs_a_link_goes_in_one_batch_with_it(besser):
    besser("new", "model.py", "--kind", "object")
    batch = re.findall(r"`((?:add-element|connect) [^`]*hobbit[^`]*)`", kind_guide(["object"]))
    assert len(batch) == 2
    run = besser("model", "batch", "-", stdin="\n".join(batch))
    assert run.returncode == 0, run.stderr


def test_a_claude_file_that_is_a_link_to_the_guide_does_not_import_itself(besser, tmp_path):
    (tmp_path / "AGENTS.md").write_text("# Ours\n", encoding="utf-8")
    try:
        (tmp_path / "CLAUDE.md").symlink_to("AGENTS.md")
    except OSError:
        pytest.skip("this system makes no links")

    assert besser("init").returncode == 0

    text = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    assert "besser-guide:begin" in text and "@AGENTS.md" not in text.split()
    assert (tmp_path / "CLAUDE.md").is_symlink()
