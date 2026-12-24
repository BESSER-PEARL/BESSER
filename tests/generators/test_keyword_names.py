"""Attributes and association ends named like a keyword: ``Trip.from``, ``Trip.new``.

The Python and Java classes generators wrote such names as they are and delivered files that do not compile.
"""

import asyncio
import inspect
import keyword
import re
import subprocess

import httpx
import pytest
from httpx._transports.asgi import ASGITransport

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, Enumeration, EnumerationLiteral, Generalization, Method,
    Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from besser.generators.generator_interface import InvalidIdentifierError
from besser.generators.java_classes import JavaGenerator
from besser.generators.pydantic_classes import PydanticGenerator
from besser.generators.python_classes import PythonGenerator
from besser.generators.sql import SQLGenerator
from besser.generators.sql_alchemy import SQLAlchemyGenerator

#: ``self`` is no keyword, but the first parameter of every generated method.
PYTHON_NAMES = [*keyword.kwlist, "__debug__", "self"]

#: The reserved keywords and the literals of the Java language specification, sections 3.9 and 3.10.
JAVA_NAMES = """
    abstract assert boolean break byte case catch char class const continue default do double else enum extends final
    finally float for goto if implements import instanceof int interface long native new package private protected
    public return short static strictfp super switch synchronized this throw throws transient try void volatile while
    _ true false null
""".split()

TRIP_NAMES = ["name", "from", "import", "in", "new", "default"]


def _trip(*names):
    return DomainModel("Trips", types={Class("Trip", attributes={Property(name, StringType) for name in names})})


def _linked(name, other_name, navigable=True, association_class=False):
    """``Trip`` 1 -- * ``Stop``: the stops of a trip are called ``name``, the trip of a stop ``other_name``."""
    trip, stop = Class("Trip", attributes={Property("title", StringType)}), Class("Stop")
    link = BinaryAssociation("route", {
        Property(name, stop, multiplicity=Multiplicity(0, "*"), is_navigable=navigable),
        Property(other_name, trip, multiplicity=Multiplicity(0, "*" if association_class else 1)),
    })
    types = {trip, stop} | ({AssociationClass("Visit", set(), link)} if association_class else set())
    return DomainModel("Trips", types=types, associations={link})


def _python(model, folder):
    PythonGenerator(model, output_dir=str(folder)).generate()
    source = (folder / "classes.py").read_text(encoding="utf-8")
    namespace = {}
    exec(compile(source, "classes.py", "exec"), namespace)
    return namespace


def _java(model, folder):
    JavaGenerator(model, output_dir=str(folder)).generate()
    return {path.name: path.read_text(encoding="utf-8") for path in folder.iterdir()}


def _java_names(source):
    """The names a Java file declares or uses for a field, parameter, variable or method."""
    source = re.sub(r'/\*.*?\*/|//[^\n]*|"[^"\n]*"', "", source, flags=re.S)
    declared = {name for before, name in re.findall(r"([\w>]+)\s+(\w+)\s*(?=[;,)=:(])", source)
                if before not in {"return", "throw", "new", "else"}}
    members = set(re.findall(r"\.\s*(\w+)", re.sub(r"(?m)^(import|package) .*$", "", source)))
    used = set(re.findall(r"[(,=]\s*(\w+)\s*(?=[;,)])", source)) - {"this", "null"}
    return declared | members | used


# ── Python ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", PYTHON_NAMES)
def test_python_attribute(name, tmp_path):
    trip = _python(_trip("title", name), tmp_path)["Trip"](**{"title": "Alps", name + "_": "Lux"})
    assert getattr(trip, name + "_") == "Lux"


@pytest.mark.parametrize("name", PYTHON_NAMES)
def test_python_association_ends_stay_consistent(name, tmp_path):
    other = "import" if name != "import" else "from"
    classes = _python(_linked(name, other), tmp_path)
    trip, stop = classes["Trip"](title="Alps"), classes["Stop"]()
    setattr(trip, name + "_", {stop})
    assert getattr(stop, other + "_") is trip


def test_python_association_class(tmp_path):
    classes = _python(_linked("from", "import", association_class=True), tmp_path)
    trip, stop = classes["Trip"](title="Alps"), classes["Stop"]()
    visit = classes["Visit"](from_=stop, import_=trip)
    assert (visit.from_, visit.import_, trip.from_, stop.import_) == (stop, trip, {stop}, {trip})


def _with_subclass(name):
    model = _trip(name)
    model.types = model.types | {Class("Cruise", attributes={Property("ship", StringType)})}
    classes = {cls.name: cls for cls in model.get_classes()}
    model.generalizations = {Generalization(classes["Trip"], classes["Cruise"])}
    return model


def test_python_subclass(tmp_path):
    cruise = _python(_with_subclass("from"), tmp_path)["Cruise"](ship="Ana", from_="Lux")
    assert (cruise.ship, cruise.from_) == ("Ana", "Lux")


def test_python_taken_name_and_method_code(tmp_path):
    model = _trip("from", "from_")
    method = Method("origin", code="def origin(self):\n    return self.from")
    next(iter(model.get_classes())).methods = {method}
    trip = _python(model, tmp_path)["Trip"](from_="own", from__="keyword")
    assert (trip.from_, trip.from__, trip.origin()) == ("own", "keyword", "keyword")
    assert method.code.endswith("self.from")  # the user's model is not changed


# ── Java ──────────────────────────────────────────────────────────────────


def test_java_names_finds_a_keyword_wherever_a_name_is_written():
    """The scan below replaces a compiler where there is none, so it must see the code this fixes."""
    for code in ("private String new;", "public Trip (String title, String new) {", "super(title, new);",
                 "this.new = title;", "this.title = new;", "List<Stop> new = null;", "public Stop new() {",
                 "for (Stop new : stops) {", "return trip.new;"):
        assert "new" in _java_names(code), code
    assert not _java_names("import java.util.List; // new\n return new ArrayList<>(); }") & set(JAVA_NAMES)


@pytest.mark.parametrize("name", [name for name in JAVA_NAMES if name != "class"])
@pytest.mark.parametrize("build", [
    pytest.param(lambda name: _trip("title", name), id="attribute"),
    pytest.param(lambda name: _linked(name, "trip"), id="list-end"),
    pytest.param(lambda name: _linked("stops", name), id="single-end"),
    pytest.param(lambda name: _linked(name, "trip", association_class=True), id="association-class"),
])
def test_java_output_has_no_name_that_is_a_keyword(name, build, tmp_path):
    files = _java(build(name), tmp_path)
    for file_name, source in files.items():
        assert not _java_names(source) & set(JAVA_NAMES), (file_name, source)
    # The accessors keep the name of the model, as they had it before.
    assert f" get{name[0].upper()}{name[1:]}()" in "".join(files.values())
    assert name + "_" in _java_names("".join(files.values()))


def _lawyer_with_cases():
    lawyer, case = Class("Lawyer"), Class("Case")
    return DomainModel("Court", types={lawyer, case}, associations={BinaryAssociation("handles", {
        Property("lawyer", lawyer, multiplicity=Multiplicity(1, 1)),
        Property("cases", case, multiplicity=Multiplicity(0, "*"))})})


def _self_linked(name, other_name):
    case = Class("Case")
    return DomainModel("Court", types={case}, associations={BinaryAssociation("replaces", {
        Property(name, case, multiplicity=Multiplicity(0, "*")),
        Property(other_name, case, multiplicity=Multiplicity(0, "*"))})})


def test_java_parameter_named_after_a_class(tmp_path):
    assert "public void addCase(Case case_) {" in _java(_lawyer_with_cases(), tmp_path / "a")["Lawyer.java"]
    source = _java(_self_linked("new", "default"), tmp_path / "b")["Case.java"]
    assert "public void addToNew(Case case_) {\n        this.new_.add(case_);" in source


def test_java_subclass(tmp_path):
    source = _java(_with_subclass("new"), tmp_path)["Cruise.java"]
    assert "public Cruise (String ship, String new_) {\n        super(new_);" in source


def test_java_taken_name(tmp_path):
    source = _java(_trip("new", "new_"), tmp_path)["Trip.java"]
    assert re.findall(r"private String (\w+);\s*private String (\w+);", source)[0] in {("new_", "new__"),
                                                                                    ("new__", "new_")}
    assert "public String getNew() {\n        return this.new__;" in source
    assert "public String getNew_() {\n        return this.new_;" in source


@pytest.mark.parametrize("model, sentence", [
    (_trip(*TRIP_NAMES, "class"),
     "Attribute 'class' of 'Trip' cannot be used in Java. Rename it, for example 'category'."),
    (_trip("Class"), "Attribute 'Class' of 'Trip' cannot be used in Java. Rename it, for example 'category'."),
    (_linked("class", "trip"),
     "Association end 'class' of 'route' cannot be used in Java. Rename it, for example 'linked_class'."),
    (_linked("class", "trip", navigable=False, association_class=True),
     "Association end 'class' of 'route' cannot be used in Java. Rename it, for example 'linked_class'."),
], ids=["class", "Class", "end", "association-class"])
def test_java_refuses_what_would_be_get_class(model, sentence, tmp_path):
    model.types = model.types | {Enumeration("Status", {EnumerationLiteral("OPEN")})}
    with pytest.raises(InvalidIdentifierError) as refused:
        JavaGenerator(model, output_dir=str(tmp_path)).generate()
    assert str(refused.value) == sentence
    assert list(tmp_path.iterdir()) == []


def test_java_accepts_class_on_an_end_it_does_not_write(tmp_path):
    assert "class" not in _java_names("".join(_java(_linked("class", "trip", navigable=False), tmp_path).values()))


def test_java_output_compiles(tmp_path, javac):
    names = [name for name in JAVA_NAMES if name != "class"]
    folders = {"attributes": _trip(*names), "subclass": _with_subclass("new"), "parameter": _lawyer_with_cases(),
               "self_association": _self_linked("new", "default")}
    for name in names:
        folders[f"end_{name}"] = _linked(name, "default" if name != "default" else "new")
        folders[f"link_{name}"] = _linked(name, "default" if name != "default" else "new", association_class=True)
    sources = []
    for folder, model in folders.items():
        JavaGenerator(model, output_dir=str(tmp_path / folder), package_name=folder).generate()
        sources += map(str, (tmp_path / folder).glob("*.java"))
    (tmp_path / "out").mkdir()
    result = subprocess.run([javac, "-d", str(tmp_path / "out"), *sources], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr


# ── both ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("names", [["metadata", "registry", "owner_id", "from_"], ["record", "var", "yield_", "Class_"]])
def test_other_names_are_written_as_they_are(names, tmp_path):
    parameters = inspect.signature(_python(_trip(*names), tmp_path / "python")["Trip"].__init__).parameters
    assert set(parameters) == {"self", *names}
    source = _java(_trip(*names), tmp_path / "java")["Trip.java"]
    assert set(re.findall(r"private String (\w+);", source)) == set(names)


@pytest.mark.parametrize("generator", [BackendGenerator, SQLAlchemyGenerator])
@pytest.mark.parametrize("name", ["../../evil", "A/B", "A\\B"])
def test_a_path_in_the_name_of_the_database_file_is_refused(generator, name, tmp_path):
    model = DomainModel(name, types=_trip("name").types)
    with pytest.raises(InvalidIdentifierError, match="The model's name .* holds a .*slash"):
        generator(model, output_dir=str(tmp_path / "out")).generate()
    assert not list(tmp_path.rglob("*.*"))


@pytest.mark.parametrize("generator", [PythonGenerator, JavaGenerator, PydanticGenerator, SQLGenerator])
def test_generators_without_a_database_file_take_a_slash(generator, tmp_path):
    """The title of a diagram in the editor, such as Orders/Invoices, becomes the name of the model."""
    generator(DomainModel("Orders/Invoices", types=_trip("name").types), output_dir=str(tmp_path)).generate()
    assert [path for path in tmp_path.rglob("*") if path.is_file()]


def _generate_in_the_editor(title, generator, *names):
    from besser.utilities.web_modeling_editor.backend.backend import app

    payload = {"title": title, "generator": generator, "model": {
        "version": "4.0.0", "type": "ClassDiagram", "edges": [], "nodes": [{
            "id": "trip", "type": "class", "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
            "data": {"name": "Trip", "methods": [], "attributes": [
                {"id": name, "name": name, "attributeType": "str", "visibility": "public"} for name in names]}}]}}

    async def request():
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            return await client.post("/besser_api/generate-output", json=payload)

    return asyncio.run(request())


def test_editor_generation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    response = _generate_in_the_editor("Trips", "python", *TRIP_NAMES)
    assert response.status_code == 200
    compile(response.content, "classes.py", "exec")
    for title, generator, names, message in [
        ("A/B", "backend", ["name"], "The model's name 'A/B' holds a slash"),
        ("Trips", "java", ["class"], "Attribute 'class' of 'Trip' cannot be used in Java."),
    ]:
        response = _generate_in_the_editor(title, generator, *names)
        assert response.status_code == 400
        assert message in response.json()["detail"]
