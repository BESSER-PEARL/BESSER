"""``bal_stdlib.py`` and ``requirements.txt`` hold what the app calls, and an app that has more keeps it."""
import ast
import json
import re

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, Enumeration, EnumerationLiteral, Generalization, IntegerType,
    Method, MethodImplementationType, Multiplicity, Parameter, Property, StringType, TimeDeltaType,
)
from besser.generators.backend import BackendGenerator, api_generator
from besser.generators.regeneration import EarlierOutput
from besser.generators.rest_api import RESTAPIGenerator
from besser.generators.web_app import WebAppGenerator
from tests.generators.regenerable_builders import _editor_models

from .bal_app import add_bal_method, call, create
from .generated_app import booted, route_failures

MANY = Multiplicity(0, "*")
#: Code of the user that calls helpers of BESSER and reads a form.
EXTENSIONS = """
from fastapi import Form
from bal_stdlib import BAL_size, link_target


def setup(app):
    @app.post("/size/")
    async def size(text: str = Form()):
        return await BAL_size(link_target({"target": text}))
"""


def _text(name):
    return Property(name, StringType)


def _plain():
    return DomainModel("Plain", types={Class("Note", attributes={_text("text")})})


def _linked():
    """An association class, a many-to-many, a class without a table and an attribute with several values."""
    shape = Class("Shape", is_abstract=True, attributes={_text("label")})
    circle, square = (Class(name, attributes={_text("color")}) for name in ("Circle", "Square"))
    book = Class("Book", attributes={_text("title"), Property("marks", IntegerType, multiplicity=MANY)})
    reader = Class("Reader", attributes={_text("name")})
    loan = BinaryAssociation("loans", {Property("books", book, multiplicity=MANY), Property("readers", reader, multiplicity=MANY)})
    likes = BinaryAssociation("likes", {Property("liked", book, multiplicity=MANY), Property("fans", reader, multiplicity=MANY)})
    return DomainModel("Linked", types={
        shape, circle, square, book, reader, AssociationClass("Loan", {_text("until")}, loan)},
        associations={loan, likes}, generalizations={Generalization(shape, circle), Generalization(shape, square)})


def _with_methods():
    level = Enumeration("Level", {EnumerationLiteral("low"), EnumerationLiteral("high")})
    note = Class("Note", attributes={_text("text")})
    add_bal_method(note, "count", IntegerType, "    numbers = int[]{1, 2};\n    return numbers.size();")
    note.add_method(Method("ask", parameters=[
        Parameter("level", level), Parameter("wait", TimeDeltaType), Parameter("times", IntegerType), Parameter("other", note)],
        code="def ask(self, level, wait, times, other):\n    from bal_stdlib import left_short\n    return left_short.__name__\n",
        implementation_type=MethodImplementationType.CODE))
    return DomainModel("Methods", types={level, note})


def _names(path):
    return {getattr(node, "name", None) or node.targets[0].id: node for node in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Assign))}


def _unused(folder) -> set[str]:
    """The helpers that no other file of the app reaches."""
    helpers = _names(folder / "bal_stdlib.py")
    found = [ast.parse(path.read_text(encoding="utf-8")) for path in folder.rglob("*.py") if path.name != "bal_stdlib.py"]
    waiting = [node.id for tree in found for node in ast.walk(tree) if isinstance(node, ast.Name)]
    waiting += [alias.name for tree in found for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names]
    used = set()
    while waiting:
        name = waiting.pop()
        if name in helpers and name not in used:
            used.add(name)
            waiting += [node.id for node in ast.walk(helpers[name]) if isinstance(node, ast.Name)]
    return helpers.keys() - used


@pytest.mark.parametrize("make", [_plain, _linked, _with_methods])
@pytest.mark.parametrize("options", [{}, {"http_methods": ["GET"]}, {"extra_routes": "none"}], ids=["all", "read-only", "lean"])
def test_an_app_has_the_helpers_it_calls(tmp_path, make, options):
    BackendGenerator(make(), output_dir=str(tmp_path), tests=True, **options).generate()

    assert _unused(tmp_path) == set()
    stdlib = (tmp_path / "bal_stdlib.py").read_text(encoding="utf-8")
    for group in re.split(r"^#{44}\n#\n#   ", stdlib, flags=re.MULTILINE)[1:]:
        assert re.search(r"^(?:async )?def ", group, re.MULTILINE), "a heading without a helper"
    assert "multipart" not in (tmp_path / "requirements.txt").read_text(encoding="utf-8")
    if "http_methods" not in options:
        assert route_failures(tmp_path) == []


def test_methods_find_the_helpers_they_call(tmp_path):
    BackendGenerator(_with_methods(), output_dir=str(tmp_path), tests=True).generate()
    names = _names(tmp_path / "bal_stdlib.py").keys()
    assert {name for name in names if name.startswith("BAL_")} == {"BAL_size"}
    assert {"left_short", "method_enum_param", "method_timedelta_param", "method_record_param", "method_value_param"} <= names
    with booted(tmp_path) as (client, _):
        note = create(client, "note", text="a")
        assert call(client, "note", note, "count") == "2"
        assert call(client, "note", note, "ask", level="low", wait=5, times="3", other=note) == "left_short"


def test_code_that_can_call_any_name_keeps_all_helpers(tmp_path):
    model = _plain()
    next(iter(model.get_classes())).add_method(Method(
        "any", code="def any(self):\n    return eval('BAL_' + 'size').__name__\n", implementation_type=MethodImplementationType.CODE))
    BackendGenerator(model, output_dir=str(tmp_path)).generate()
    assert {"BAL_size", "BAL_reduce", "link_target"} <= _names(tmp_path / "bal_stdlib.py").keys()


def _backend(folder):
    return BackendGenerator(_plain(), output_dir=str(folder)), folder


def _rest_api(folder):
    return RESTAPIGenerator(_plain(), backend=True, output_dir=str(folder)), folder


def _web_app(folder):
    return WebAppGenerator(*_editor_models(), output_dir=str(folder)), folder / "backend"


@pytest.mark.parametrize("again", ["regenerate", "generate"])
@pytest.mark.parametrize("make", [_backend, _web_app, _rest_api])
def test_an_existing_app_keeps_what_its_own_code_uses(tmp_path, monkeypatch, make, again):
    with monkeypatch.context() as patch:  # an app of a version that wrote every helper
        patch.setattr(api_generator, "_with_helpers_in_use", lambda stdlib, *_: stdlib)
        patch.setattr(EarlierOutput, "generated", lambda *_: "python-multipart")
        generator, backend = make(tmp_path)
        generator.regenerate()
    packages = backend / "requirements.txt"
    assert "python-multipart" in packages.read_text(encoding="utf-8")
    (backend / "extensions.py").write_text(EXTENSIONS, encoding="utf-8")
    before = _names(backend / "bal_stdlib.py").keys()

    getattr(make(tmp_path)[0], again)()

    assert _names(backend / "bal_stdlib.py").keys() == before >= {"BAL_size", "link_target"}
    assert packages.read_text(encoding="utf-8").count("python-multipart") == 1
    if make is _backend and again == "generate":
        BackendGenerator(_plain(), output_dir=str(tmp_path), tests=True).generate()
        with booted(tmp_path) as (client, _):
            assert client.post("/size/", data={"text": "four"}).json() == 4


@pytest.mark.parametrize("made_by", ["an earlier version", "this version"])
@pytest.mark.parametrize("change", [_plain, _with_methods], ids=["same model", "more helpers"])
def test_a_function_at_the_end_of_the_helpers_stays_without_a_conflict(tmp_path, monkeypatch, made_by, change):
    with monkeypatch.context() as patch:
        if made_by == "an earlier version":  # it wrote every helper, and no line break at the end
            patch.setattr(api_generator, "_with_helpers_in_use", lambda stdlib, *_: stdlib)
        BackendGenerator(_plain(), output_dir=str(tmp_path), tests=True).regenerate()
    stdlib = tmp_path / "bal_stdlib.py"
    assert stdlib.read_text(encoding="utf-8").endswith("\n") == (made_by == "this version")
    with stdlib.open("a", encoding="utf-8") as file:
        file.write("\n\ndef mine():\n    return 1\n")

    for _ in range(2):
        assert BackendGenerator(change(), output_dir=str(tmp_path), tests=True).regenerate().conflicted == []

    assert stdlib.read_text(encoding="utf-8").endswith("\n\ndef mine():\n    return 1\n")
    with booted(tmp_path) as (client, _):
        assert create(client, "note", text="a")


def test_a_package_that_its_owner_added_stays_without_a_conflict(tmp_path):
    BackendGenerator(_plain(), output_dir=str(tmp_path)).regenerate()
    packages = tmp_path / "requirements.txt"
    text = packages.read_text(encoding="utf-8") + "\npython-multipart>=0.0.6\n"
    packages.write_text(text, encoding="utf-8")

    assert BackendGenerator(_linked(), output_dir=str(tmp_path)).regenerate().conflicted == []
    assert packages.read_text(encoding="utf-8") == text


def test_a_new_app_stays_as_short_when_it_is_generated_again(tmp_path):
    for _ in range(2):
        BackendGenerator(_linked(), output_dir=str(tmp_path)).regenerate()
        assert _unused(tmp_path) == set()
    record = json.loads((tmp_path / ".besser_generated.json").read_text(encoding="utf-8"))
    assert record["files"]["bal_stdlib.py"].endswith((tmp_path / "bal_stdlib.py").read_text(encoding="utf-8"))
