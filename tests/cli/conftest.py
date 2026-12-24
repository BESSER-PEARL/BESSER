"""Model files and the runners of the ``besser`` command-line tests: ``besser_process`` starts a process per
command, ``besser_in_process`` does not. ``besser`` is the first, unless a file gives it the second."""

import io
import json
import os
import subprocess
import sys
import textwrap
from dataclasses import dataclass

import pytest

from besser.cli.main import main

LIBRARY_MODEL = '''
from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, IntegerType, Multiplicity, Property, StringType,
)

library = Class(name="Library", attributes={Property(name="name", type=StringType)})
book = Class(name="Book", attributes={
    Property(name="title", type=StringType), Property(name="pages", type=IntegerType),
})
holds = BinaryAssociation(name="holds", ends={
    Property(name="library", type=library, multiplicity=Multiplicity(1, 1)),
    Property(name="books", type=book, multiplicity=Multiplicity(0, "*")),
})
library_model = DomainModel(name="LibraryModel", types={library, book}, associations={holds})
'''

# The library model with one more attribute on Book.
LIBRARY_MODEL_WITH_ISBN = LIBRARY_MODEL.replace(
    'Property(name="pages", type=IntegerType),',
    'Property(name="pages", type=IntegerType), Property(name="isbn", type=StringType),',
)

# Two domain models and no Project: a generator cannot tell which one to read.
TWO_DOMAIN_MODELS = LIBRARY_MODEL + '''
draft = DomainModel(name="Draft", types={Class(name="Idea", attributes={Property(name="text", type=StringType)})})
'''

# validate() reports an error: the attribute's type is not in the model.
INVALID_MODEL = '''
from besser.BUML.metamodel.structural import Class, DomainModel, Property

book = Class(name="Book", attributes={Property(name="title", type="Text")})
broken_model = DomainModel(name="Broken", types={book})
'''

# validate() reports a warning and no error: a class with nothing in it.
WARNING_MODEL = LIBRARY_MODEL + '''
library_model.add_type(Class(name="Shelf"))
'''

def class_node(node_id: str, name: str, attributes=(("title", "str"),)) -> dict:
    """A class of a v4 class diagram (nodes and edges): its attributes are rows of the node."""
    return {
        "id": node_id, "type": "class", "position": {"x": 0, "y": 0}, "width": 220, "height": 120,
        "data": {"name": name, "stereotype": None, "methods": [], "attributes": [
            {"id": f"{node_id}-{attribute}", "name": attribute, "visibility": "public", "attributeType": type_name,
             "isOptional": False, "isDerived": False, "isId": False}
            for attribute, type_name in attributes
        ]},
    }


def class_model(*nodes: dict, edges=()) -> dict:
    """The ``model`` of a class diagram as the editor exports it (v4)."""
    return {"version": "4.0.0", "type": "ClassDiagram", "nodes": list(nodes), "edges": list(edges)}


# One class diagram as the editor exports it.
CLASS_DIAGRAM = {"title": "Library", "model": class_model(class_node("class-1", "Book"))}

PROJECT_EXPORT = {
    "project": {
        "id": "project-1",
        "type": "Project",
        "name": "library",
        "createdAt": "2026-11-10T00:00:00Z",
        "currentDiagramType": "ClassDiagram",
        "diagrams": {"ClassDiagram": [{"id": "diagram-1", **CLASS_DIAGRAM}]},
    },
    "exportedAt": "2026-11-10T00:00:00Z",
    "version": "1.0.0",
}


@dataclass
class Run:
    """A finished ``besser`` process."""

    returncode: int
    stdout: str
    stderr: str

    @property
    def json(self) -> dict:
        return json.loads(self.stdout)


@pytest.fixture
def besser(besser_process):
    return besser_process


@pytest.fixture
def besser_process(tmp_path):
    """Run ``python -m besser`` in ``tmp_path`` with the interpreter running the tests.

    ``stdin`` is the text the process reads on standard input. ``output`` is ``BESSER_OUTPUT``: the
    tests read the full report unless they ask for another; None runs with the default, which is
    terse since standard output is a pipe.
    """
    def run(*args, stdin: str = "", output: str | None = "full") -> Run:
        env = {key: value for key, value in os.environ.items() if key != "BESSER_OUTPUT"}
        if output is not None:
            env["BESSER_OUTPUT"] = output
        process = subprocess.run(
            [sys.executable, "-m", "besser", *map(str, args)],
            cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=120, check=False,
            input=stdin, env=env,
        )
        return Run(process.returncode, process.stdout, process.stderr)
    return run


@pytest.fixture
def besser_in_process(tmp_path, monkeypatch, capfd):
    """Run ``besser`` without a process, whose start takes longer than most commands: for tests of what a command
    does to files and says. Not for a test of the process (imports, a project's own module, signals), nor of two
    runs that must write the same (each process has its own hash seed)."""
    monkeypatch.chdir(tmp_path)

    def run(*args, stdin: str = "", output: str | None = "full") -> Run:
        with monkeypatch.context() as patch:
            patch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(stdin.encode("utf-8")), encoding="utf-8"))
            if output is None:
                patch.delenv("BESSER_OUTPUT", raising=False)
            else:
                patch.setenv("BESSER_OUTPUT", output)
            capfd.readouterr()
            try:
                status = main([str(arg) for arg in args])
            except SystemExit as stopped:  # argparse: --help, --version, a wrong argument
                status = stopped.code
            printed = capfd.readouterr()
        return Run(status, printed.out, printed.err)
    return run


@pytest.fixture
def write(tmp_path):
    """Write a file under ``tmp_path`` (a dict as JSON) and return its name."""
    def write_file(name: str, content) -> str:
        text = json.dumps(content) if isinstance(content, dict) else textwrap.dedent(content)
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        return name
    return write_file


@pytest.fixture
def model(write):
    """A valid B-UML model file: Library 1 --- 0..* Book."""
    return write("library.py", LIBRARY_MODEL)
