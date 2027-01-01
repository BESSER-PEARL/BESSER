"""A model written as PlantUML and read back is the same model, and what is not written is said."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

import besser.cli
from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, BooleanType, Class, Constraint, DataType, DateType, DomainModel, Enumeration,
    EnumerationLiteral, FloatType, Generalization, IntegerType, Metadata, Method, Multiplicity, Parameter, Property,
    StringType,
)
from besser.BUML.notations.structuralPlantUML import domain_model_to_plantuml, read_plantuml
from besser.cli.loading import load_models
from besser.utilities.buml_code_builder.domain_model_builder import domain_model_to_code

_spec = importlib.util.spec_from_file_location("plantuml_structure", Path(__file__).with_name("plantuml_structure.py"))
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
structure = _module.structure

_STARTERS = [path for path in sorted((Path(besser.cli.__file__).parent / "starters").glob("*.py"))
             if path.stem != "__init__" and "DomainModel(" in path.read_text(encoding="utf-8")]


@pytest.fixture
def round_trip(tmp_path):
    """Assert that ``model`` comes back the same, and return its text and the writer's messages."""
    def check(model):
        text, messages = domain_model_to_plantuml(model)
        path = tmp_path / "model.puml"
        path.write_text(text, encoding="utf-8")
        back, said = read_plantuml(str(path))
        assert structure(back) == structure(model)
        lost = [message for message in said if not message.startswith("hold several values")]
        assert [message.partition(":")[0] for message in lost] == ["notes were left out"] * bool(model.constraints)
        assert domain_model_to_plantuml(back)[0] == "".join(
            line for line in text.splitlines(keepends=True) if not line.startswith("note "))
        return text, messages
    return check


def _shop() -> DomainModel:
    """One of everything PlantUML carries, with names the grammar takes for itself."""
    status = Enumeration("Status", {EnumerationLiteral("OPEN"), EnumerationLiteral("date")})
    person = Class("Person", is_abstract=True, attributes={
        Property("id", IntegerType, is_id=True, visibility="private"),
        Property("date", DateType, is_read_only=True),
        Property("email", StringType, is_external_id=True, default_value='a "b" (c), /\' {d}\nnext'),
        Property("nick", StringType, is_optional=True, visibility="protected"),
        Property("tags", StringType, multiplicity=Multiplicity(0, "*"), visibility="package"),
        Property("age", IntegerType, min_value=0, max_value=130, default_value=18),
        Property("ratio", FloatType, is_derived=True),
        Property("active", BooleanType, default_value=False),
        Property("status", status, default_value="OPEN"),
    }, methods={
        Method("greet", is_abstract=True, type=StringType, visibility="protected", parameters=[
            Parameter("loud", BooleanType, default_value=True), Parameter("text", StringType, default_value="a, b"),
            Parameter("status", status, default_value="date"),
        ]),
        Method("ping"),
    })
    customer, order, line = Class("Customer"), Class("Order"), Class("o")
    whole = Property("order", order, is_composite=True, is_navigable=False)
    return DomainModel("Shop", types={status, person, customer, order, line}, associations={
        BinaryAssociation("places", {Property("customer", customer),
                                     Property("orders", order, multiplicity=Multiplicity(0, "*"))}),
        BinaryAssociation("lines", {whole, Property("lines", line, multiplicity=Multiplicity(1, "*"),
                                                    visibility="private")}),
        BinaryAssociation("knows", {Property("boss", person, multiplicity=Multiplicity(0, 1), is_navigable=False),
                                    Property("n", person, multiplicity=Multiplicity(2, 5))}),
    }, generalizations={Generalization(person, customer)})


def test_everything_plantuml_carries_comes_back(round_trip):
    text, messages = round_trip(_shop())

    assert messages == []
    assert 'Order "1 order" *--> "1..* -lines" o : lines' in text
    assert "  # nick : str [0..1]\n" in text


@pytest.mark.parametrize("fixture", ["library_book_author_model", "employee_self_assoc_model",
                                     "simple_library_book_model", "player_team_domain_model"])
def test_the_shared_models_come_back(round_trip, request, fixture):
    assert round_trip(request.getfixturevalue(fixture))[1] == []


@pytest.mark.parametrize("path", _STARTERS, ids=lambda path: path.stem)
def test_the_starters_come_back(round_trip, path):
    for loaded in load_models(path).of_kind("domain"):
        messages = round_trip(loaded.model)[1]
        assert all(message.startswith("constraints are written as notes") for message in messages)


def test_an_association_class_comes_back(round_trip):
    a, b = Class("A"), Class("B")
    links = BinaryAssociation("links", {Property("a", a), Property("b", b, multiplicity=Multiplicity(0, "*"))})
    link = AssociationClass("Link", {Property("since", DateType)}, links)
    text, messages = round_trip(DomainModel("M", types={a, b, link}, associations={links}))

    assert "(A, B) .. Link" in text
    assert messages == []


def test_what_plantuml_has_no_place_for_is_named(round_trip):
    book = Class("Book", attributes={Property("pages", IntegerType)}, metadata=Metadata(description="A book"),
                 is_read_only=True, methods={Method("borrow", code="def borrow(self):\n    }\n    @enduml\n")})
    model = DomainModel("Library", types={book}, constraints={
        Constraint("long", book, "context Book\n!include x\nend note\ninv long: self.pages > 10", "OCL")})
    text, messages = round_trip(model)

    assert "note bottom of Book : context Book\\n!include x\\nend note\\ninv long: self.pages > 10\n" in text
    assert "def borrow" not in text
    assert messages == [
        "PlantUML has no place for metadata, left out: Book",
        "PlantUML has no place for read-only classes, left out: Book",
        "PlantUML has no place for the code of a method, left out: Book.borrow",
        "constraints are written as notes, which an import of the file leaves out: long",
    ]


def test_a_data_type_of_the_model_is_declared_so_that_the_file_can_be_read(tmp_path):
    money = DataType("Money")
    text, messages = domain_model_to_plantuml(DomainModel("M", types={money, Class("A", {Property("price", money)})}))
    (tmp_path / "m.puml").write_text(text, encoding="utf-8")

    assert messages == ["PlantUML has no place for data types that are not primitive (written as classes), left out: Money"]
    assert {cls.name for cls in read_plantuml(str(tmp_path / "m.puml"))[0].get_classes()} == {"A", "Money"}


def test_what_an_end_and_a_class_say_beside_is_named():
    a, b = Class("A"), Class("B")
    a.visibility = "private"
    ends = {Property("a", a, is_read_only=True), Property("b", b)}
    messages = domain_model_to_plantuml(DomainModel("M", types={a, b}, associations={BinaryAssociation("ab", ends)}))[1]

    assert messages == [
        "PlantUML has no place for the visibility of anything but members and roles, left out: A",
        "PlantUML has no place for what an association end says beside its role, multiplicity, visibility and "
        "navigability, left out: ab.a",
    ]


@pytest.mark.parametrize("name", ["Book{", "A\n@enduml", 'x"y', "2nd"])
def test_a_name_that_is_not_an_identifier_is_refused(name):
    with pytest.raises(ValueError, match="cannot be written to PlantUML: its name is not an identifier"):
        domain_model_to_plantuml(DomainModel("M", types={Class(name)}))


def test_a_type_that_is_not_in_the_model_is_refused():
    broken = Class("A", attributes={Property("x", "int\n}\nclass Evil")})

    with pytest.raises(ValueError, match="'x' cannot be written to PlantUML: its type .* is not in the model"):
        domain_model_to_plantuml(DomainModel("M", types={broken}))


def test_the_text_depends_on_the_model_alone(tmp_path):
    model_file = tmp_path / "shop.py"
    domain_model_to_code(_shop(), str(model_file))
    script = ("import sys; from besser.cli.loading import load_models; "
              "from besser.BUML.notations.structuralPlantUML import domain_model_to_plantuml as write; "
              "sys.stdout.buffer.write(write(load_models(sys.argv[1]).models[0].model)[0].encode())")
    texts = [subprocess.run([sys.executable, "-c", script, str(model_file)], capture_output=True, check=True, timeout=120,
                            env={**os.environ, "PYTHONHASHSEED": seed}).stdout for seed in ("1", "2")]

    assert texts[0] == texts[1] != b""


def test_abstract_methods_and_association_class_methods_survive_the_python_file(tmp_path):
    """The B-UML code builder dropped ``is_abstract`` and wrote an AssociationClass argument that does not exist."""
    a, b = Class("A", methods={Method("run", is_abstract=True)}), Class("B")
    links = BinaryAssociation("links", {Property("a", a), Property("b", b)})
    link = AssociationClass("Link", set(), links)
    link.methods = {Method("undo", is_abstract=True)}
    model = DomainModel("M", types={a, b, link}, associations={links})
    domain_model_to_code(model, str(tmp_path / "m.py"))

    assert structure(load_models(tmp_path / "m.py").models[0].model) == structure(model)
