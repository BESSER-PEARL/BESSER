"""``besser new``: a starter model file, of every kind, that the other commands accept as it is."""

import ast
import shlex
import sys

import pytest

from besser.cli.schema import editor_diagram_type
from besser.cli.starters import STARTERS


@pytest.fixture
def besser(besser_in_process):
    return besser_in_process


def test_it_writes_a_model_that_validates_without_warnings(besser, tmp_path):
    run = besser("new", "model.py")

    assert run.returncode == 0
    assert run.stdout.startswith("Wrote a starter domain model to model.py. Next:\n  besser validate model.py\n")
    assert "besser validate model.py" in (tmp_path / "model.py").read_text()
    assert besser("validate", "model.py", "--strict").returncode == 0


def test_the_starter_model_is_one_the_generators_run_on(besser, tmp_path):
    besser("new", "model.py")
    run = besser("generate", "backend", "model.py", "-o", "app", "--json")

    assert run.returncode == 0 and run.json["warnings"] == []
    assert "app/main_api.py" in run.json["files"]


def test_json_lists_the_file(besser):
    result = besser("new", "models/shop.py", "--json").json

    assert result == {
        "ok": True, "command": "new", "exit_code": 0, "errors": [], "warnings": [],
        "notes": ["no agent guide: models has no besser.toml for it to describe ('besser init' sets one up)"],
        "files": ["models/shop.py"],
        "model": "models/shop.py", "kind": "domain",
    }


def test_an_existing_file_is_kept(besser, write, tmp_path):
    write("model.py", "mine = 1\n")
    run = besser("new", "model.py")

    assert run.returncode == 2
    assert run.stderr == "error: model.py exists: pass --force to overwrite it\n"
    assert (tmp_path / "model.py").read_text() == "mine = 1\n"


def test_force_overwrites_an_existing_file(besser, write, tmp_path):
    write("model.py", "mine = 1\n")

    assert besser("new", "model.py", "--force").returncode == 0
    assert "DomainModel(" in (tmp_path / "model.py").read_text()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows file names hold no quote nor backslash")
@pytest.mark.parametrize("name", ['say """hi""".py', "back\\slash.py", "my model.py"])
def test_any_file_name_gives_a_starter_that_loads_and_a_command_to_copy(besser, name, tmp_path):
    assert besser("new", name).returncode == 0
    run = besser("validate", name, "--strict")

    assert run.returncode == 0 and run.stderr == ""  # no SyntaxError, no SyntaxWarning on an escape
    shown = ast.get_docstring(ast.parse((tmp_path / name).read_text()))
    assert f"besser validate {shlex.quote(name)} " in shown


def test_a_name_that_is_not_a_model_file_is_a_usage_error(besser, tmp_path):
    run = besser("new", "model.txt")

    assert run.returncode == 2
    assert run.stderr == "error: a model file is a B-UML .py file or an editor .json project; got model.txt\n"
    assert not (tmp_path / "model.txt").exists()


def test_without_a_file_it_says_what_to_give(besser):
    run = besser("new")

    assert run.returncode == 2
    assert run.stderr == "error: name the file to write (besser new model.py), or pass --list for the kinds\n"


def test_there_is_a_starter_for_every_model_kind():
    from besser.cli.loading import MODEL_KINDS

    assert set(STARTERS) == {kind for kind, _ in MODEL_KINDS} | {"project"}


def test_list_names_every_kind_and_writes_nothing(besser, tmp_path):
    run = besser("new", "--list", "--json")

    assert run.returncode == 0 and run.json["files"] == []
    assert [entry["kind"] for entry in run.json["kinds"]] == list(STARTERS)
    domain = run.json["kinds"][0]
    assert (domain["summary"], domain["editor_diagram"]) == (STARTERS["domain"].summary, "ClassDiagram")
    assert "sqlalchemy" in domain["generators"]
    assert list(tmp_path.iterdir()) == []


def test_an_unknown_kind_is_a_usage_error_that_lists_the_kinds(besser):
    run = besser("new", "model.py", "--kind", "petri_net")

    assert run.returncode == 2
    assert "invalid choice: 'petri_net'" in run.stderr and "state_machine" in run.stderr


@pytest.mark.parametrize("kind", list(STARTERS))
def test_every_starter_validates_and_says_what_it_holds(besser, kind, tmp_path):
    assert besser("new", "model.py", "--kind", kind).returncode == 0
    validated = besser("validate", "model.py", "--strict", "--json")
    info = besser("info", "model.py", "--json").json

    assert validated.returncode == 0, validated.stdout
    assert validated.json["warnings"] == []
    assert "MODEL_FILE" not in (tmp_path / "model.py").read_text()
    if kind != "project":
        assert kind in [model["kind"] for model in info["models"]]
    else:
        assert len(info["models"]) > 1


@pytest.mark.parametrize("kind", [kind for kind, starter in STARTERS.items() if starter.generator])
def test_the_generator_a_starter_suggests_runs_on_it(besser, kind):
    generator = STARTERS[kind].generator
    created = besser("new", "model.py", "--kind", kind)
    run = besser("generate", generator, "model.py", "-o", "out", "--json")

    assert f"besser generate {generator} model.py -o out" in created.stdout
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.json["files"]


@pytest.mark.parametrize("kind", [kind for kind in STARTERS if kind == "project" or editor_diagram_type(kind)])
def test_every_starter_is_also_an_editor_project(besser, besser_process, kind, tmp_path):
    assert besser("new", "model.json", "--kind", kind).returncode == 0
    validated = besser("validate", "model.json", "--strict", "--json")
    info = besser("info", "model.json", "--json").json
    first = (tmp_path / "model.json").read_bytes()

    assert validated.returncode == 0, validated.stdout
    if kind != "project":
        assert kind in [model["kind"] for model in info["models"]]
    # The same starter writes the same file: ids derived from the model, a fixed time.
    assert besser_process("new", "model.json", "--kind", kind, "--force").returncode == 0
    assert (tmp_path / "model.json").read_bytes() == first


@pytest.mark.parametrize("kind", ["deployment", "feature"])
def test_a_kind_the_editor_has_no_diagram_for_is_a_py_file_only(besser, kind, tmp_path):
    run = besser("new", "model.json", "--kind", kind)

    assert run.returncode == 2
    assert run.stderr == f"error: the editor has no diagram for a {kind} model: write a .py file\n"
    assert not (tmp_path / "model.json").exists()


def test_the_deployment_starter_comes_with_the_settings_its_generator_reads(besser, tmp_path):
    created = besser("new", "infra/model.py", "--kind", "deployment", "--json")
    # From the folder above the model: its config_file is relative to the model file, not to the current folder.
    run = besser("generate", "terraform", "infra/model.py", "-o", "out", "--json")

    assert created.json["files"] == ["infra/model.py", "infra/cluster.conf"]
    settings = (tmp_path / "infra" / "cluster.conf").read_text()
    assert settings.startswith('project = "my-gcp-project"')
    assert run.returncode == 0 and "out/google_production/cluster.tf" in run.json["files"]
    cluster = (tmp_path / "out" / "google_production" / "cluster.tf").read_text()
    assert settings in cluster and 'region      = "europe-west1"' in cluster


def test_cluster_settings_in_place_are_kept_unless_forced(besser, write, tmp_path):
    write("cluster.conf", 'project = "ours"\n')

    kept = besser("new", "model.py", "--kind", "deployment", "--json")
    kept_text = (tmp_path / "cluster.conf").read_text()
    init = besser("init", "--kind", "deployment", "--json")
    forced = besser("new", "model.py", "--kind", "deployment", "--force", "--json")

    assert kept.json["files"] == ["model.py"] and "kept cluster.conf: it exists" in kept.json["notes"]
    assert kept_text == 'project = "ours"\n'
    assert "kept cluster.conf: it exists" in init.json["notes"]
    assert "cluster.conf" in forced.json["files"] and "my-gcp-project" in (tmp_path / "cluster.conf").read_text()


def test_init_of_a_deployment_builds_again_after_its_settings_change(besser, write, tmp_path):
    init = besser("init", "infra", "--kind", "deployment", "--json")
    built = besser("build", "-c", "infra/besser.toml", "--json")
    write("infra/terraform/google_production/terraform.tfstate", "{}")  # what Terraform keeps there
    write("infra/cluster.conf", 'project = "ours"\n')
    # The terraform generator cannot merge: without 'overwrite' the second build refused the folder.
    again = besser("build", "-c", "infra/besser.toml", "--json")

    assert init.json["files"][:3] == ["infra/model.py", "infra/besser.toml", "infra/cluster.conf"]
    assert built.returncode == again.returncode == 0, built.stdout + again.stdout
    output = tmp_path / "infra" / "terraform" / "google_production"
    assert 'project = "ours"' in (output / "cluster.tf").read_text()
    assert (output / "terraform.tfstate").is_file()


def test_missing_cluster_settings_are_an_error_that_says_where_they_are_looked_for(besser, tmp_path):
    besser("new", "infra/model.py", "--kind", "deployment")
    (tmp_path / "infra" / "cluster.conf").unlink()
    run = besser("generate", "terraform", "infra/model.py", "-o", "out", "--json")
    dry_run = besser("generate", "terraform", "infra/model.py", "-o", "out", "--json", "--dry-run")

    assert run.returncode == dry_run.returncode == 2
    assert run.json["errors"] == dry_run.json["errors"] == [
        "cluster 'production' reads its provider settings from its config_file 'cluster.conf', which does not exist "
        f"(looked for {(tmp_path.resolve() / 'infra' / 'cluster.conf').as_posix()}); write it, with: project = \"my-gcp-project\""]
    assert not (tmp_path / "out").exists()


def test_only_the_terraform_generator_needs_the_cluster_settings(besser_process, write, tmp_path):
    """A project's own generator of deployment models was refused for a file it does not read."""
    besser_process("new", "model.py", "--kind", "deployment")
    (tmp_path / "cluster.conf").unlink()
    write("own.py", """\
        from pathlib import Path

        from besser.generators import GeneratorInterface

        class Names(GeneratorInterface):
            def __init__(self, model, output_dir=None):
                super().__init__(model, output_dir)

            def generate(self):
                clusters = sorted(cluster.name for cluster in self.model.clusters)
                Path(self.build_generation_path("names.txt")).write_text("".join(clusters))
        """)
    write("besser.toml", """\
        model = "model.py"
        [generator.names]
        class = "own:Names"
        models = ["deployment"]
        [output.names]
        generator = "names"
        dir = "out"
        """)
    run = besser_process("build", "--json")

    assert run.returncode == 0, run.stdout
    assert (tmp_path / "out" / "names.txt").read_text() == "production"


def test_a_cluster_of_a_provider_without_templates_is_not_asked_for_settings(besser, tmp_path):
    besser("new", "model.py", "--kind", "deployment")
    (tmp_path / "cluster.conf").unlink()
    model = tmp_path / "model.py"
    model.write_text(model.read_text(encoding="utf-8").replace("Provider.google", "Provider.azure"), encoding="utf-8")
    run = besser("generate", "terraform", "model.py", "-o", "out", "--json")

    assert run.returncode == 1
    [error] = run.json["errors"]
    assert "Unsupported provider 'Azure' for cluster 'production'" in error and "cluster.conf" not in error


def test_quiet_and_verbose_write_the_model_and_print_nothing_on_standard_error(besser, tmp_path):
    for flag, name in (("-q", "quiet.py"), ("-v", "verbose.py")):
        run = besser("new", name, flag, "--no-agent-files")

        assert run.returncode == 0
        assert run.stderr == ""
        assert "DomainModel(" in (tmp_path / name).read_text()


def test_verbose_on_a_file_it_cannot_write_prints_the_traceback(besser, write):
    # A file where the model's directory should be.
    write("blocker", "")

    run = besser("new", "blocker/model.py", "-v")

    assert run.returncode == 1
    assert "Traceback (most recent call last):" in run.stderr
    assert run.stderr.rstrip().splitlines()[-1].startswith("error: cannot write blocker/model.py: ")
