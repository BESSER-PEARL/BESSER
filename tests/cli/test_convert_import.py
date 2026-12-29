"""``besser convert`` on other notations: PlantUML, draw.io, CSV, RDF, SDMX and Python code become models."""

import gzip
import json
from pathlib import Path

import pytest

from besser.cli.processes import shell_quoted

_TESTS = Path(__file__).resolve().parents[1]
_DRAWIO = _TESTS / "BUML" / "notations" / "structuralDrawIO" / "test.drawio"
_TURTLE = _TESTS / "BUML" / "notations" / "kg_to_buml" / "kg_example.ttl"
_SDMX = _TESTS / "utilities" / "sdmx_to_buml" / "fixtures" / "ecb_EXR.xml.gz"

PLANTUML = """\
@startuml
class Library {
  + name: str
}
class Book {
  + title: str
  + pages: int
}
Library "1" -- "0..*" Book : holds
@enduml
"""


@pytest.fixture
def besser(besser_in_process):
    return besser_in_process


def _classes(besser, model):
    domain = next(entry for entry in besser("info", model, "--json").json["models"] if entry["kind"] == "domain")
    return sorted(cls["name"] for cls in domain["classes"])


def test_a_plantuml_class_diagram_becomes_a_buml_file(besser, write):
    run = besser("convert", write("library.plantuml", PLANTUML), "-o", "library.py", "--json")

    assert run.returncode == 0, run.stdout
    assert run.json["models"] == [{"name": "DomainModel", "kind": "domain", "type": "DomainModel"}]
    assert _classes(besser, "library.py") == ["Book", "Library"]
    assert besser("validate", "library.py").returncode == 0


def test_a_plantuml_class_diagram_becomes_an_editor_project(besser, write):
    assert besser("convert", write("library.puml", PLANTUML), "-o", "library.json").returncode == 0
    assert _classes(besser, "library.json") == ["Book", "Library"]


def test_a_plantuml_syntax_error_names_the_line_and_writes_nothing(besser, write, tmp_path):
    run = besser("convert", write("broken.plantuml", "@startuml\nclass {{{ nope\n"), "-o", "broken.py")

    assert run.returncode == 2
    assert run.stderr.startswith("error: broken.plantuml: line 2, column 7: ")
    assert not (tmp_path / "broken.py").exists()


def test_a_drawio_class_diagram_becomes_a_buml_file(besser):
    assert besser("convert", _DRAWIO, "-o", "drawn.py").returncode == 0
    assert "Book" in _classes(besser, "drawn.py")


def test_what_a_drawio_drawing_has_and_the_model_does_not_is_a_warning(besser, write):
    """Before: a Python warning on standard error, and an empty list in the result."""
    def box(cell_id, name):
        return f'<mxCell id="{cell_id}" value="{name}" style="swimlane;" vertex="1" parent="1"/>'

    write("shop.drawio", f"""<mxGraphModel><root><mxCell id="0"/><mxCell id="1" parent="0"/>{box("a", "Order")}
        {box("b", "Line")}<mxCell id="e" edge="1" parent="1" source="a" target="b" value="Has"/>
        <mxCell id="f" edge="1" parent="1" source="a" value="ships to"/></root></mxGraphModel>""")

    said = "Lines that do not connect two classes were left out: ships to"
    assert besser("convert", "shop.drawio", "-o", "shop.py", "--json").json["warnings"] == [said]
    text = besser("convert", "shop.drawio", "-o", "shop.py")
    assert text.returncode == 0
    assert text.stderr == f"warning: {said}\n"


def test_csv_files_become_classes_linked_by_their_id_columns(besser, write):
    write("author.csv", "id,name\n1,Ada\n2,Bo\n")
    write("book.csv", "id,title,pages,author_id\n1,Notes,120,1\n2,Poems,80,2\n")

    run = besser("convert", "author.csv", "book.csv", "-o", "books.py", "--json")
    domain = besser("info", "books.py", "--json").json["models"][0]

    assert run.returncode == 0, run.stdout
    assert run.json["inputs"] == ["author.csv", "book.csv"]
    # The importer names a class after its file.
    assert sorted(cls["name"] for cls in domain["classes"]) == ["author", "book"]
    assert len(domain["associations"]) == 1


def test_an_rdf_file_becomes_a_knowledge_graph_and_goes_back_to_rdf(besser, tmp_path):
    imported = besser("convert", _TURTLE, "-o", "graph.py", "--json")
    exported = besser("convert", "graph.py", "-o", "graph.ttl")

    assert imported.returncode == 0, imported.stdout
    assert imported.json["models"][0]["kind"] == "kg"
    assert exported.returncode == 0
    assert "foaf:Person" in (tmp_path / "graph.ttl").read_text()


def test_a_knowledge_graph_drawn_by_hand_keeps_its_labels_and_kinds_in_rdf(besser, tmp_path):
    besser("new", "--kind", "kg", "graph.py", "--no-agent-files")
    written = besser("convert", "graph.py", "-o", "graph.ttl", "--json")
    turtle = (tmp_path / "graph.ttl").read_text()

    assert written.json["warnings"] == []
    assert 'rdfs:label "Jane Austen"' in turtle and "a owl:ObjectProperty" in turtle
    assert turtle.count("a owl:Class") == 3


def test_what_rdf_has_no_place_for_is_a_warning(besser):
    besser("new", "--kind", "kg", "graph.py", "--no-agent-files")
    besser("model", "-f", "graph.py", "add-element", "KGLiteral", "note", "value=unlinked")
    run = besser("convert", "graph.py", "-o", "graph.ttl")

    assert run.returncode == 0, run.stderr
    assert "graph.ttl does not hold all of" in run.stderr
    assert "KGLiteral 'unlinked', which no edge reaches" in run.stderr


@pytest.mark.parametrize("constraint", [
    "ex:Pet rdfs:subClassOf [ a owl:Class ; owl:unionOf ( ex:Cat ex:Dog ) ] .",
    "ex:PetShape a sh:NodeShape ; sh:targetClass ex:Pet ; sh:property ex:named . "
    "ex:named a sh:PropertyShape ; sh:path ex:name ; sh:pattern '^A' .",
], ids=["owl", "shacl"])
def test_constraints_go_back_to_the_vocabulary_they_came_from(besser, write, tmp_path, constraint):
    """Written in both, a union read back as an empty shape and a restriction as two constraints."""
    from rdflib import Graph
    from rdflib.compare import isomorphic

    write("in.ttl", "@prefix ex: <http://ex.org/> . @prefix owl: <http://www.w3.org/2002/07/owl#> . "
                    "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . @prefix sh: <http://www.w3.org/ns/shacl#> . "
                    "ex:Cat a owl:Class . ex:Dog a owl:Class . ex:Pet a owl:Class . " + constraint)
    besser("convert", "in.ttl", "-o", "graph.py")
    run = besser("convert", "graph.py", "-o", "out.ttl", "--json")

    assert run.json["warnings"] == []
    assert isomorphic(Graph().parse(tmp_path / "in.ttl"), Graph().parse(tmp_path / "out.ttl"))


def test_class_diagram_derives_a_domain_model_from_a_knowledge_graph(besser):
    run = besser("convert", _TURTLE, "-o", "classes.py", "--class-diagram", "--json")

    assert run.returncode == 0, run.stdout
    assert run.json["models"][0]["kind"] == "domain"
    assert _classes(besser, "classes.py") == ["Organization", "Person", "Place"]


def test_class_diagram_on_a_file_without_a_knowledge_graph_is_a_usage_error(besser, model):
    run = besser("convert", model, "-o", "classes.py", "--class-diagram")

    assert run.returncode == 2
    assert "--class-diagram derives a class diagram from a knowledge graph and library.py holds none" in run.stderr


def test_rdf_is_written_from_a_knowledge_graph_only(besser, model, tmp_path):
    run = besser("convert", model, "-o", "library.ttl")

    assert run.returncode == 2
    assert "library.ttl is RDF, which is written from one knowledge graph, and library.py holds none" in run.stderr
    assert not (tmp_path / "library.ttl").exists()


def test_an_sdmx_structure_message_is_named_with_from(besser, tmp_path):
    (tmp_path / "exr.xml").write_bytes(gzip.decompress(_SDMX.read_bytes()))

    unnamed = besser("convert", "exr.xml", "-o", "exr.py")
    named = besser("convert", "exr.xml", "-o", "exr.py", "--from", "sdmx")

    assert unnamed.returncode == 2 and "--from (plantuml, drawio, csv, rdf, sdmx, code)" in unnamed.stderr
    assert named.returncode == 0, named.stderr
    assert besser("validate", "exr.py").returncode == 0


def test_python_data_classes_are_read_without_running_them(besser, write, tmp_path):
    write("app/models.py", """\
        from dataclasses import dataclass

        open("ran.txt", "w").write("the code ran")

        @dataclass
        class Author:
            name: str

        @dataclass
        class Book:
            title: str
            pages: int
        """)

    undeclared = besser("convert", "app", "-o", "app.py")
    run = besser("convert", "app", "-o", "app.py", "--from", "code")

    assert undeclared.returncode == 2
    assert undeclared.stderr == "error: app is a directory: name what it holds with --from (code)\n"
    assert run.returncode == 0, run.stderr
    assert _classes(besser, "app.py") == ["Author", "Book"]
    assert not (tmp_path / "ran.txt").exists()


def test_the_code_of_the_current_folder_is_named_after_it(besser, write):
    """Before: "Name cannot be empty", the name of the folder '.' being empty."""
    write("app/models.py", "from dataclasses import dataclass\n\n@dataclass\nclass Book:\n    title: str\n")
    run = besser("convert", ".", "-o", "app.py", "--from", "code")
    assert run.returncode == 0, run.stderr
    assert _classes(besser, "app.py") == ["Book"]


def test_what_an_import_only_logs_is_a_warning_of_the_result(monkeypatch, tmp_path, capsys):
    from besser.cli.main import main
    from besser.utilities.web_modeling_editor.backend.services.reverse_engineering import code_reverse

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(code_reverse, "_MAX_PY_FILES", 1)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("from dataclasses import dataclass\n\n@dataclass\nclass Book:\n"
                                           "    title: str\n", encoding="utf-8")
    (tmp_path / "src" / "b.py").write_text("", encoding="utf-8")

    status = main(["convert", "src", "-o", "model.py", "--from", "code", "--json"])

    assert status == 0
    assert json.loads(capsys.readouterr().out)["warnings"] == ["Read only the first 1 Python files of src"]


def test_the_files_the_code_import_cannot_read_are_named(besser, write, tmp_path):
    """Before: left out without a word, so classes were missing from the model."""
    write("app/models.py", "from dataclasses import dataclass\n\n@dataclass\nclass Book:\n    title: str\n")
    write("app/old/legacy.py", "class Author:\n    print 'x'\n")
    write("app/zeros.py", "x = 1\0\n")
    write("app/data.py", "#" * (512 * 1024 + 1))
    run = besser("convert", "app", "-o", "model.py", "--from", "code", "--json")

    assert run.returncode == 0 and _classes(besser, "model.py") == ["Book"]
    [warning] = run.json["warnings"]
    assert warning.startswith("files that cannot be read were left out: data.py (larger than 512 KB); zeros.py")
    assert "; old/legacy.py:2 (" in warning

    (tmp_path / "app/models.py").unlink()
    nothing = besser("convert", "app", "-o", "other.py", "--from", "code")
    assert nothing.returncode == 2 and "no data classes found" in nothing.stderr
    assert "; files that cannot be read were left out: data.py" in nothing.stderr


def test_every_file_the_code_import_cannot_read_is_named(besser, write):
    """Before: the first 8 of an older code base, and 'and 4 more'; then the same reason after each."""
    write("app/models.py", "from dataclasses import dataclass\n\n@dataclass\nclass Book:\n    title: str\n")
    names = [f"old{number:02}.py" for number in range(12)]
    for name in names:
        write(f"app/{name}", 'print "x"\n')
    [warning] = besser("convert", "app", "-o", "model.py", "--from", "code", "--json").json["warnings"]
    assert f"left out: {':1, '.join(names)}:1 (Missing parentheses in call to 'print'" in warning
    assert warning.count("Missing parentheses") == 1


def test_an_rdf_file_with_no_triple_is_no_model(besser, write, tmp_path):
    write("empty.ttl", "@prefix ex: <http://example.org/> .\n")
    run = besser("convert", "empty.ttl", "-o", "graph.py", "--json")

    assert run.returncode == 2
    assert run.json["errors"] == ["empty.ttl: no model found: it holds nothing the rdf import reads"]
    assert not (tmp_path / "graph.py").exists()


def test_a_class_diagram_derived_with_no_class_is_not_written(besser, write, tmp_path):
    write("individual.ttl", '@prefix ex: <http://example.org/> .\nex:a ex:label "a value" .\n')
    run = besser("convert", "individual.ttl", "-o", "classes.py", "--class-diagram", "--json")

    assert run.returncode == 1
    assert run.json["errors"] == ["--class-diagram derived no class or enumeration from individual.ttl "
                                  "(knowledge_graph (KnowledgeGraph)): nothing was written"]
    assert not (tmp_path / "classes.py").exists()


def test_the_help_and_the_error_of_the_code_import_name_the_same_classes(besser, tmp_path):
    (tmp_path / "empty").mkdir()
    help_text = " ".join(besser("convert", "--help").stdout.split())
    run = besser("convert", "empty", "-o", "empty.py", "--from", "code")

    classes = "SQLAlchemy models, Django models, Pydantic models and dataclasses"
    assert f"a directory of Python code: its {classes}" in help_text
    assert run.stderr == f"error: empty: no data classes found: the reader takes {classes} from Python sources\n"


_DATACLASS = "from dataclasses import dataclass\n\n\n@dataclass\nclass Book:\n    title: str\n"


@pytest.mark.parametrize("dry_run", [(), ("--dry-run",)])
def test_convert_does_not_overwrite_a_source_file_it_reads(dry_run, besser, write, tmp_path):
    """Before: the hand-written class was replaced by the model read from it."""
    write("src/models.py", _DATACLASS)
    write("in.ttl", _TURTLE.read_text(encoding="utf-8"))

    code = besser("convert", "--from", "code", "src", "-o", "src/models.py", *dry_run)
    graph = besser("convert", "in.ttl", "-o", "./in.ttl", *dry_run)

    assert code.returncode == graph.returncode == 2
    assert code.stderr == "error: src/models.py is one of the source files in src: name another output with -o\n"
    assert graph.stderr == "error: in.ttl is the file convert reads: name another output with -o\n"
    assert (tmp_path / "src/models.py").read_text() == _DATACLASS
    assert (tmp_path / "in.ttl").read_text(encoding="utf-8") == _TURTLE.read_text(encoding="utf-8")


def test_a_model_convert_wrote_beside_the_code_is_written_again(besser, write):
    write("src/models.py", _DATACLASS)
    command = ("convert", "--from", "code", "src", "-o", "src/buml_model.py")

    assert besser(*command).returncode == 0
    again = besser(*command)
    assert again.returncode == 0, again.stderr
    # Nor is the starter of 'besser init' or 'new' a source file.
    besser("new", "src/model.py")
    starter = besser("convert", "--from", "code", "src", "-o", "src/model.py")
    assert starter.returncode == 0, starter.stderr


def test_inputs_convert_cannot_read_are_usage_errors(besser, write, model):
    write("notes.txt", "class Book")
    write("other.plantuml", PLANTUML)

    unknown = besser("convert", "notes.txt", "-o", "notes.py")
    missing = besser("convert", "nowhere.plantuml", "-o", "nowhere.py")
    several = besser("convert", "other.plantuml", "other.plantuml", "-o", "two.py")
    target = besser("convert", model, "-o", "library.yaml")

    assert unknown.returncode == 2 and unknown.stderr.startswith("error: notes.txt: convert reads a B-UML .py file")
    assert missing.returncode == 2 and missing.stderr == "error: nowhere.plantuml: no such file\n"
    assert several.returncode == 2
    assert several.stderr == "error: convert reads one input; only these formats take several files: csv\n"
    assert target.returncode == 2 and "got library.yaml" in target.stderr


def test_an_import_that_holds_no_class_is_refused(besser, write):
    run = besser("convert", write("empty.plantuml", "@startuml\n@enduml\n"), "-o", "empty.py")

    assert run.returncode == 2
    assert run.stderr == "error: empty.plantuml: no model found: it holds nothing the plantuml import reads\n"


def test_a_lone_quantum_circuit_survives_the_editor_json(besser):
    besser("new", "bell.py", "--kind", "quantum")

    assert besser("convert", "bell.py", "-o", "bell.json").returncode == 0
    back = besser("info", "bell.json", "--json").json["models"]
    assert [(model["kind"], model["counts"]["operations"]) for model in back] == [("quantum", 4)]


def test_python_code_gives_an_api_that_numbers_its_objects_and_the_import_says_what_it_left_out(
        besser, write, tmp_path):
    """Before: the generated API asked the client for the key, and the routes and checks went without a word."""
    (tmp_path / "src").mkdir()
    write("src/models.py", '''
from sqlalchemy import CheckConstraint, ForeignKey, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

class Base(DeclarativeBase):
    pass

class Ticket(Base):
    __tablename__ = "tickets"
    __table_args__ = (CheckConstraint("hours >= 0"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(20), unique=True)
    hours: Mapped[int] = mapped_column(default=1)
    comments: Mapped[list["Comment"]] = relationship(back_populates="ticket", cascade="all, delete-orphan")

class Comment(Base):
    __tablename__ = "comments"
    id: Mapped[int] = mapped_column(primary_key=True)
    text: Mapped[str]
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id", ondelete="CASCADE"))
    ticket: Mapped[Ticket] = relationship(back_populates="comments")
''')

    run = besser("convert", "src", "-o", "model.py", "--from", "code", "--json")

    assert run.json["warnings"] == ["check constraints were left out: Ticket (hours >= 0)",
                                    "table names were left out: the generated code makes a new database"]
    assert besser("validate", "model.py", "--ocl").returncode == 0
    assert besser("generate", "backend", "model.py", "-o", "api").returncode == 0
    create = (tmp_path / "api" / "pydantic_classes.py").read_text(encoding="utf-8")
    assert "hours: int = 1" in create and "    id: int" not in create
    tables = (tmp_path / "api" / "sql_alchemy.py").read_text(encoding="utf-8")
    assert "String_(20), unique=True" in tables and 'cascade="all, delete-orphan"' in tables


@pytest.mark.parametrize("code", [
    "from nowhere_installed import db\nclass Book(db.Model):\n    title = db.Column(db.String(80))\n",
    "from dataclasses import dataclass\n@dataclass\nclass Book:\n    title: str\n",
], ids=["does not run", "holds no model"])
@pytest.mark.parametrize("output, options", [("x.json", ()), ("x.py", ()), ("x.json", ("--from", "code"))])
def test_converting_a_file_of_other_python_code_names_the_code_import(besser, write, code, output, options):
    """The code import reads a folder, so the error gives the command with the file's folder."""
    write("src/my code/shop.py", code)
    run = besser("convert", "src/my code/shop.py", "-o", output, *options)

    assert run.returncode == 2
    # The folder has the quotes of the platform's shells, and the command stands in the other kind.
    folder = shell_quoted("src/my code")
    quote = '"' if "'" in folder else "'"
    assert run.stderr.rstrip().endswith(f"{quote}besser convert {folder} -o {output} --from code{quote}"), run.stderr


@pytest.mark.parametrize("output", ["x.json", "x.py"])
def test_the_code_import_is_not_named_for_plain_classes(besser, write, output):
    """Before: the command the error named ended with 'no data classes found'."""
    write("src/shop.py", "class Book:\n    title: str\n\nclass Novel(Book):\n    pass\n")
    run = besser("convert", "src/shop.py", "-o", output)

    assert run.returncode == 2 and "--from code" not in run.stderr
    assert "no data classes found" in besser("convert", "src", "-o", output, "--from", "code").stderr


def test_the_code_import_is_not_named_for_a_b_uml_script(besser, write):
    run = besser("convert", write("broken.py", "from besser.BUML.metamodel.structural import Class\n1/0\n"), "-o", "x.json")

    assert run.returncode == 2 and "ZeroDivisionError" in run.stderr and "--from" not in run.stderr
    # Nor for code without a class, in which the import finds nothing.
    assert "--from" not in besser("convert", write("crash.py", "1/0\n"), "-o", "x.json").stderr
