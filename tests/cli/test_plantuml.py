"""``besser convert`` to and from PlantUML."""

import json

import pytest

from besser.cli.main import main
from tests.cli.conftest import LIBRARY_MODEL, TWO_DOMAIN_MODELS

LIBRARY_PLANTUML = """\
@startuml LibraryModel
class Library {
  + name : str
}
class Book {
  + title : str
  + pages : int
}
Library "1 library" -- "0..* books" Book : holds
@enduml
"""


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    """Run the command in ``tmp_path``, in this process: (exit status, its --json result)."""
    monkeypatch.chdir(tmp_path)

    def run_command(*args):
        status = main([*args, "--json"])
        return status, json.loads(capsys.readouterr().out)
    return run_command


@pytest.mark.parametrize("suffix", ["puml", "plantuml", "pu"])
def test_a_model_becomes_plantuml_and_comes_back(run, tmp_path, suffix):
    (tmp_path / "library.py").write_text(LIBRARY_MODEL, encoding="utf-8")

    status, result = run("convert", "library.py", "-o", f"library.{suffix}")
    assert (status, result["warnings"]) == (0, [])
    assert (tmp_path / f"library.{suffix}").read_bytes() == LIBRARY_PLANTUML.encode()

    assert run("convert", f"library.{suffix}", "-o", "back.py")[0] == 0
    assert run("convert", "back.py", "-o", "again.puml")[0] == 0
    assert (tmp_path / "again.puml").read_text(encoding="utf-8") == LIBRARY_PLANTUML


@pytest.mark.parametrize("name", ["my-shop.puml", "my shop é.puml"])
def test_a_file_name_that_is_not_a_model_name(run, tmp_path, name):
    (tmp_path / name).write_text(LIBRARY_PLANTUML, encoding="utf-8")

    for output in ("shop.py", "shop.json"):
        status, result = run("convert", name, "-o", output)
        assert (status, result["errors"]) == (0, [])


def test_what_an_import_leaves_out_is_a_warning_of_the_result(run, tmp_path):
    (tmp_path / "shop.puml").write_text("@startuml\nskinparam shadowing false\nclass B\nB o-- C : has\n@enduml\n",
                                        encoding="utf-8")
    status, result = run("convert", "shop.puml", "-o", "shop.py")

    assert status == 0
    assert result["warnings"] == [
        "only about how the diagram is drawn, left out: skinparam (line 2)",
        "aggregations were read as plain associations: B and C (line 4)",
        "declared nowhere, added as classes with no attribute: C (line 4)",
    ]


def test_an_import_that_fails_names_the_file_and_the_line(run, tmp_path):
    (tmp_path / "shop.puml").write_text("@startuml\nclass B {\n  id : UUID\n}\n@enduml\n", encoding="utf-8")
    status, result = run("convert", "shop.puml", "-o", "shop.py")

    assert status == 2
    assert result["errors"] == ["shop.puml: line 3: the type 'UUID' of 'B.id' is neither a primitive type nor a class "
                                "or enumeration of the diagram"]
    assert not (tmp_path / "shop.py").exists()


def test_plantuml_is_written_from_one_domain_model(run, tmp_path):
    (tmp_path / "two.py").write_text(TWO_DOMAIN_MODELS, encoding="utf-8")
    run("new", "bell.py", "--kind", "quantum")

    status, result = run("convert", "two.py", "-o", "two.puml")
    assert status == 2 and "is written from one domain model, and two.py holds 2" in result["errors"][0]
    status, result = run("convert", "bell.py", "-o", "bell.puml")
    assert status == 2 and "bell.py holds none" in result["errors"][0]
    assert not list(tmp_path.glob("*.puml"))


def test_other_models_of_the_file_are_said_to_be_left_out(run):
    run("new", "app.py", "--kind", "project")
    status, result = run("convert", "app.py", "-o", "app.puml")

    assert status == 0
    assert any("was left out: a PlantUML class diagram is written from the domain model" in warning
               for warning in result["warnings"])


def test_plantuml_to_plantuml_is_refused(run, tmp_path):
    (tmp_path / "a.puml").write_text(LIBRARY_PLANTUML, encoding="utf-8")
    status, result = run("convert", "a.puml", "-o", "a.puml")

    assert status == 2
    assert result["errors"] == ["a.puml is PlantUML already: convert it to a .py or .json model"]
    assert (tmp_path / "a.puml").read_text(encoding="utf-8") == LIBRARY_PLANTUML
