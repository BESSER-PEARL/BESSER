"""``besser convert``: B-UML ``.py`` <-> editor JSON, through the existing converters."""

import json

import pytest

from besser.cli.loading import load_models
from tests.cli.conftest import CLASS_DIAGRAM, LIBRARY_MODEL, PROJECT_EXPORT


@pytest.fixture
def besser(besser_in_process):
    return besser_in_process


def _class_names(path) -> list[str]:
    [loaded] = load_models(path).of_kind("domain")
    return sorted(cls.name for cls in loaded.model.get_classes())


def test_a_buml_file_becomes_an_editor_project(besser, model, tmp_path):
    run = besser("convert", model, "-o", "project.json")

    assert run.returncode == 0
    assert run.stdout == "Converted library.py (1 model) to project.json\n"
    export = json.loads((tmp_path / "project.json").read_text())
    assert set(export) == {"project", "exportedAt", "version"}
    [diagram] = export["project"]["diagrams"]["ClassDiagram"]
    names = {node["data"]["name"] for node in diagram["model"]["nodes"] if node["type"] == "class"}
    assert names == {"Library", "Book"}
    assert len(diagram["model"]["edges"]) == 1


def test_an_editor_project_becomes_a_buml_file(besser, write, tmp_path):
    run = besser("convert", write("project.json", PROJECT_EXPORT), "--output", "models/project.py", "--json")

    assert run.returncode == 0
    assert run.json == {
        "ok": True, "command": "convert", "exit_code": 0, "errors": [], "warnings": [], "notes": [],
        "files": ["models/project.py"], "input": "project.json", "inputs": ["project.json"],
        "output": "models/project.py", "dry_run": False,
        "models": [{"name": "Library", "kind": "domain", "type": "DomainModel"}],
    }
    assert _class_names(tmp_path / "models" / "project.py") == ["Book"]


def test_a_single_editor_diagram_becomes_a_buml_file(besser, write, tmp_path):
    assert besser("convert", write("diagram.json", CLASS_DIAGRAM), "-o", "diagram.py").returncode == 0
    assert _class_names(tmp_path / "diagram.py") == ["Book"]


def test_a_model_survives_the_round_trip(besser, model, tmp_path):
    assert besser("convert", model, "-o", "project.json").returncode == 0
    assert besser("convert", "project.json", "-o", "back.py").returncode == 0

    assert _class_names(tmp_path / "back.py") == _class_names(tmp_path / model) == ["Book", "Library"]
    [back] = load_models(tmp_path / "back.py").of_kind("domain")
    assert [association.name for association in back.model.associations] == ["holds"]
    assert besser("validate", "back.py", "--strict").returncode == 0


def test_the_round_trip_keeps_the_model_name_so_use_still_finds_it(besser, model, tmp_path):
    assert besser("convert", model, "-o", "project.json").returncode == 0
    assert besser("convert", "project.json", "-o", "back.py").returncode == 0

    [diagram] = json.loads((tmp_path / "project.json").read_text())["project"]["diagrams"]["ClassDiagram"]
    assert diagram["title"] == "LibraryModel"
    [back] = load_models(tmp_path / "back.py").of_kind("domain")
    assert back.model.name == "LibraryModel"
    run = besser("generate", "python", "back.py", "--use", "LibraryModel", "-o", "out")
    assert run.returncode == 0, run.stderr


def test_a_project_of_several_kinds_keeps_its_model_names_both_ways(besser, tmp_path):
    assert besser("new", "project.py", "--kind", "project").returncode == 0
    assert besser("convert", "project.py", "-o", "project.json").returncode == 0
    assert besser("convert", "project.json", "-o", "back.py").returncode == 0
    assert besser("convert", "back.py", "-o", "again.json").returncode == 0

    def names(path):
        return sorted((model.kind, model.model.name) for model in load_models(tmp_path / path).models)

    def titles(path):
        diagrams = json.loads((tmp_path / path).read_text())["project"]["diagrams"]
        return sorted(diagram["title"] for entries in diagrams.values() for diagram in entries
                      if diagram["model"].get("nodes"))

    assert names("back.py") == names("project.py") == [
        ("domain", "Library"), ("object", "LibraryObjects"), ("state_machine", "BookLoan"),
    ]
    assert titles("again.json") == titles("project.json") == ["BookLoan", "Library", "LibraryObjects"]


def test_the_same_model_converts_to_the_same_json(besser_process, model, tmp_path):
    assert besser_process("convert", model, "-o", "project.json").returncode == 0
    first = (tmp_path / "project.json").read_bytes()

    assert besser_process("convert", model, "-o", "project.json").returncode == 0
    assert (tmp_path / "project.json").read_bytes() == first
    dry = besser_process("convert", model, "-o", "project.json", "--dry-run", "--json")
    assert dry.json["would_write"] == {"project.json": "unchanged"}
    assert json.loads(first)["exportedAt"] == json.loads(first)["project"]["createdAt"] == "1970-01-01T00:00:00+00:00"


@pytest.mark.parametrize("kind", ["domain", "component", "bpmn"])
def test_json_to_buml_to_json_gives_the_same_file(besser_process, kind, tmp_path):
    besser_process("new", "model.py", "--kind", kind)
    assert besser_process("convert", "model.py", "-o", "model.json").returncode == 0
    assert besser_process("convert", "model.json", "-o", "back.py").returncode == 0
    (tmp_path / "back.py").replace(tmp_path / "model.py")  # the file name is the project's name

    assert besser_process("convert", "model.py", "-o", "again.json").returncode == 0
    assert (tmp_path / "again.json").read_bytes() == (tmp_path / "model.json").read_bytes()


def test_the_converted_project_is_one_the_cli_reads_back(besser, model):
    besser("convert", model, "-o", "project.json")

    assert besser("validate", "project.json").returncode == 0
    assert besser("generate", "python", "project.json", "-o", "out").returncode == 0


def test_two_files_of_the_same_type_is_a_usage_error(besser, model):
    run = besser("convert", model, "-o", "copy.py")

    assert run.returncode == 2
    assert "got library.py -> copy.py" in run.stderr


def test_an_unknown_output_type_is_a_usage_error(besser, model):
    assert besser("convert", model, "-o", "model.xmi").returncode == 2


def test_an_input_that_does_not_load_is_a_load_error_and_writes_nothing(besser, write, tmp_path):
    run = besser("convert", write("crash.py", "1 / 0\n"), "-o", "project.json", "--json")

    assert run.returncode == 2
    assert run.json["ok"] is False and run.json["files"] == []
    assert not (tmp_path / "project.json").exists()


def test_a_buml_script_on_standard_input_becomes_an_editor_project(besser, tmp_path):
    run = besser("convert", "-", "-o", "project.json", stdin=LIBRARY_MODEL)

    assert run.returncode == 0
    assert run.stdout == "Converted <stdin> (1 model) to project.json\n"
    assert _class_names(tmp_path / "project.json") == ["Book", "Library"]
    assert json.loads((tmp_path / "project.json").read_text())["project"]["name"] == "model"


def test_an_editor_export_on_standard_input_becomes_a_buml_file(besser, tmp_path):
    run = besser("convert", "-", "-o", "library.py", stdin=json.dumps(PROJECT_EXPORT))

    assert run.returncode == 0
    assert _class_names(tmp_path / "library.py") == ["Book"]


def test_standard_input_of_the_type_of_the_output_is_a_usage_error(besser, tmp_path):
    run = besser("convert", "-", "-o", "copy.py", stdin=LIBRARY_MODEL)

    assert run.returncode == 2
    assert "got a B-UML script on standard input -> copy.py" in run.stderr
    assert not (tmp_path / "copy.py").exists()


# ── --dry-run ───────────────────────────────────────────────────────────────


def test_dry_run_says_it_would_create_the_target_and_writes_nothing(besser, model, tmp_path):
    run = besser("convert", model, "-o", "out/project.json", "--dry-run")
    as_json = besser("convert", model, "-o", "out/project.json", "--dry-run", "--json")

    assert run.returncode == 0
    assert run.stdout == "Dry run: nothing was written.\nConverting library.py (1 model) would create out/project.json\n"
    assert as_json.json["dry_run"] is True and as_json.json["files"] == []
    assert as_json.json["would_write"] == {"out/project.json": "new"}
    assert not (tmp_path / "out").exists()


def test_dry_run_says_it_would_overwrite_the_target_and_leaves_it(besser, model, write, tmp_path):
    write("project.json", {"mine": True})

    run = besser("convert", model, "-o", "project.json", "--dry-run", "--json")

    assert run.returncode == 0 and run.json["would_write"] == {"project.json": "changed"}
    assert json.loads((tmp_path / "project.json").read_text()) == {"mine": True}


def test_dry_run_says_when_the_target_would_not_change(besser, write, tmp_path):
    besser("convert", write("project.json", PROJECT_EXPORT), "-o", "library.py")
    before = (tmp_path / "library.py").read_bytes()

    run = besser("convert", "project.json", "-o", "library.py", "--dry-run")

    assert run.returncode == 0
    assert run.stdout.endswith("would leave library.py as it is: it holds the same\n")
    assert (tmp_path / "library.py").read_bytes() == before


def test_dry_run_of_an_input_that_does_not_load_fails_as_a_real_run_does(besser, write, tmp_path):
    run = besser("convert", write("crash.py", "1 / 0\n"), "-o", "project.json", "--dry-run", "--json")

    assert run.returncode == 2 and run.json["dry_run"] is True
    assert not (tmp_path / "project.json").exists()


def test_a_dry_run_predicts_the_run(besser, model, write):
    for source, target in ((model, "out/project.json"), (write("project.json", PROJECT_EXPORT), "out/library.py")):
        dry = besser("convert", source, "-o", target, "--dry-run", "--json").json
        real = besser("convert", source, "-o", target, "--json").json

        assert dry["exit_code"] == real["exit_code"] == 0
        assert list(dry["would_write"]) == real["files"] == [target]


# ── -o ──────────────────────────────────────────────────────────────────────


def test_an_output_under_a_file_is_a_usage_error(besser, model, write, tmp_path):
    write("out", "mine\n")

    for dry_run in ([], ["--dry-run"]):
        run = besser("convert", model, "-o", "out/project.json", *dry_run)

        assert run.returncode == 2
        assert run.stderr == "error: out/project.json cannot be created: out is a file\n"
    assert (tmp_path / "out").read_text() == "mine\n"


def test_an_output_that_is_a_directory_is_a_usage_error(besser, model, tmp_path):
    (tmp_path / "project.json").mkdir()

    run = besser("convert", model, "-o", "project.json")

    assert run.returncode == 2 and run.stderr == "error: project.json is a directory: -o takes a file\n"


# ── --quiet and --verbose ───────────────────────────────────────────────────


def test_quiet_prints_nothing_but_errors(besser, model, write):
    done = besser("convert", model, "-o", "project.json", "--quiet")
    failed = besser("convert", write("crash.py", "1 / 0\n"), "-o", "other.json", "--quiet")

    assert done.returncode == 0 and done.stdout == "" and done.stderr == ""
    assert failed.returncode == 2 and failed.stdout == ""
    assert failed.stderr == "error: crash.py: line 1: ZeroDivisionError: division by zero\n"


def test_verbose_adds_the_traceback_of_a_failure(besser, write):
    run = besser("convert", write("crash.py", "1 / 0\n"), "-o", "project.json", "--verbose")

    assert run.returncode == 2 and run.stdout == ""
    assert "Traceback (most recent call last):" in run.stderr and "ZeroDivisionError" in run.stderr


@pytest.mark.parametrize("kind, held", [("deployment", "library_deployment_model (DeploymentModel)"),
                                        ("feature", "e_reader_features (FeatureModel)")])
def test_a_file_whose_models_the_editor_has_no_diagram_for_is_not_written_as_an_empty_project(besser, kind, held,
                                                                                              tmp_path):
    besser("new", f"{kind}.py", "--kind", kind, "--no-agent-files")
    run = besser("convert", f"{kind}.py", "-o", "out/project.json", "--json")

    assert run.returncode == 2
    assert run.json["errors"] == [
        "project.json is an editor project, which holds the models the editor has a diagram for (domain, object, "
        "gui, agent, state_machine, quantum, nn, bpmn, uml_deployment, component, kg), and "
        f"{kind}.py holds none of them (it holds: {held}): nothing was written; keep it as a .py file"]
    assert not (tmp_path / "out").exists()


def test_a_model_the_editor_has_no_diagram_for_is_left_out_of_a_project_that_holds_others(besser, tmp_path):
    besser("new", "both.py", "--kind", "deployment", "--no-agent-files")
    with (tmp_path / "both.py").open("a", encoding="utf-8") as both:
        both.write(LIBRARY_MODEL)
    run = besser("convert", "both.py", "-o", "project.json", "--json")

    assert run.returncode == 0
    assert run.json["warnings"] == ["library_deployment_model (DeploymentModel) was left out: the editor has no "
                                    "diagram for a deployment model"]
    assert [model.kind for model in load_models(tmp_path / "project.json").models] == ["domain"]


TWO_MODELS = """from besser.BUML.metamodel.project import Project
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
library = DomainModel(name="Library", types={Class(name="Book", attributes={Property(name="title", type=StringType)})})
shop = DomainModel(name="Shop", types={Class(name="Item", attributes={Property(name="label", type=StringType)})})
project = Project(name="both", models=[library, shop])
"""


def test_use_names_the_models_to_convert(besser, write, tmp_path):
    """PlantUML holds one class diagram: before, a file of two could not be written as PlantUML at all."""
    write("two.py", TWO_MODELS)
    refused = besser("convert", "two.py", "-o", "shop.puml")
    assert refused.returncode == 2 and refused.stderr.endswith(": name it with --use NAME\n")
    assert besser("convert", "two.py", "-o", "shop.puml", "--use", "Shop").returncode == 0
    text = (tmp_path / "shop.puml").read_text(encoding="utf-8")
    assert "class Item" in text and "Book" not in text

    one = besser("convert", "two.py", "-o", "one.json", "--use", "shop", "--json")
    assert [model["name"] for model in one.json["models"]] == ["shop"]
    assert [model["name"] for model in besser("info", "one.json", "--json").json["models"]] == ["Shop"]
    both = besser("convert", "two.py", "-o", "both.json", "--use", "Shop", "--use", "Library", "--json")
    assert len(both.json["models"]) == 2
    unknown = besser("convert", "two.py", "-o", "none.json", "--use", "Nope")
    assert unknown.returncode == 2 and "two.py holds no model named Nope (it holds: library" in unknown.stderr


def test_a_gui_is_converted_with_the_classes_it_shows(besser):
    assert besser("new", "app.py", "--kind", "gui").returncode == 0
    alone = besser("convert", "app.py", "-o", "app.json", "--use", "library_gui")
    assert alone.returncode == 2 and "name that one with --use too (library_model (DomainModel))" in alone.stderr
    assert besser("convert", "app.py", "-o", "app.json", "--use", "library_gui", "--use", "library_model").returncode == 0


@pytest.mark.parametrize("kind", ["domain", "object", "gui", "agent", "state_machine", "quantum", "nn", "bpmn",
                                  "uml_deployment", "component", "kg", "project"])
def test_a_second_round_trip_writes_the_same_json(kind, besser, tmp_path):
    """The buttons of a GUI gained a tag, which gave every element another id."""
    besser("new", "model.py", "--kind", kind, "--no-agent-files")
    besser("convert", "model.py", "-o", "first.json")
    besser("convert", "first.json", "-o", "again.py")
    besser("convert", "again.py", "-o", "second.json")
    assert (tmp_path / "second.json").read_text() == (tmp_path / "first.json").read_text()


def test_a_deployment_keeps_its_relationships_through_the_editor(besser, tmp_path):
    """The two artifacts nested in nodes gained a relationship each: 4 became 6."""
    besser("new", "model.py", "--kind", "uml_deployment", "--no-agent-files")
    besser("convert", "model.py", "-o", "model.json")

    def relationships(name):
        model = next(model.model for model in load_models(tmp_path / name).models if model.kind == "uml_deployment")
        return sorted((type(r).__name__, r.source.name, r.target.name) for r in model.relationships)

    assert relationships("model.json") == relationships("model.py")
    for name in ("model.py", "model.json"):
        assert besser("generate", "docker_compose", name, "-o", name.replace(".", "_")).returncode == 0
    composes = [(tmp_path / folder / "docker-compose.yml").read_text() for folder in ("model_py", "model_json")]
    assert composes[0] == composes[1]


@pytest.mark.parametrize("kind, lost", [
    ("bpmn", "the name of the process 'Order handling'"),
    ("gui", "package 'org.example.app'; the name of the module 'library_module'; "
            "the description of to_books"),
])
def test_a_name_the_editor_does_not_show_is_a_warning(kind, lost, besser):
    besser("new", "model.py", "--kind", kind, "--no-agent-files")
    [warning] = besser("convert", "model.py", "-o", "model.json", "--json").json["warnings"]
    assert warning.endswith(f"the editor's diagram has no place for it: {lost}")
    besser("convert", "model.json", "-o", "again.py")
    assert "has no place" not in " ".join(besser("convert", "again.py", "-o", "b.json", "--json").json["warnings"])


def test_options_the_editor_does_not_hold_are_a_warning(besser, write):
    write("shop.py", """
        from besser.BUML.metamodel.structural import *
        book = Class(name="Book", is_read_only=True, attributes={
            Property(name="title", type=StringType, metadata=Metadata(synonyms=["heading"])),
            Property(name="tags", type=StringType, multiplicity=Multiplicity(0, "*")),
        })
        shop = DomainModel(name="Shop", types={book})
        """)

    run = besser("convert", "shop.py", "-o", "shop.json")

    assert run.returncode == 0
    for lost in ("Book (is_read_only)", "Book.title (synonyms)", "Book.tags (multiplicity)"):
        assert lost in run.stderr


def test_the_angle_of_a_gate_is_kept_or_named_in_a_warning(besser, write, tmp_path):
    write("circuit.py", """
        from besser.BUML.metamodel.quantum import *
        circuit = QuantumCircuit(name="Turn", qubits=1)
        circuit.add_operation(RXGate(0, theta=1.5))
        circuit.add_operation(HadamardGate(0))
        """)

    run = besser("convert", "circuit.py", "-o", "circuit.json")
    besser("convert", "circuit.json", "-o", "back.py")

    assert run.returncode == 0
    kept = "theta=1.5" in (tmp_path / "back.py").read_text(encoding="utf-8")
    assert ("RXGate (theta 1.5)" in run.stderr) != kept


def test_the_text_of_a_link_is_kept_or_named_in_a_warning(besser, write, tmp_path):
    write("site.py", """
        from besser.BUML.metamodel.gui import GUIModel, Link, Module, Screen
        docs = Link(name="docs", description="", label="Read the docs", url="https://example.org")
        home = Screen(name="Home", description="", view_elements={docs}, is_main_page=True)
        gui = GUIModel(name="App", package="", versionCode="1", versionName="1.0", description="",
                       modules={Module(name="App", screens={home})})
        """)

    run = besser("convert", "site.py", "-o", "site.json")
    besser("convert", "site.json", "-o", "back.py")

    assert run.returncode == 0
    assert ("the text of docs" in run.stderr) != ("Read the docs" in (tmp_path / "back.py").read_text(encoding="utf-8"))
