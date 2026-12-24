"""What people and language models write around the members of a class: it is left out and said, the member is read."""

import pytest

from besser.BUML.metamodel.structural import Enumeration
from besser.BUML.notations.structuralPlantUML import PlantUMLError, read_plantuml


@pytest.fixture
def read(tmp_path):
    def read_diagram(body: str):
        path = tmp_path / "model.puml"
        path.write_text(f"@startuml\n{body}\n@enduml\n", encoding="utf-8")
        return read_plantuml(str(path))
    return read_diagram


@pytest.fixture
def read_line(read):
    """``read_line(line)``: the attributes but the last, the methods and the messages of a class with ``line``.

    ``line`` is line 3; the attribute after it is always read.
    """
    def read_member(line: str):
        model, messages = read(f"class A {{\n  {line}\n  last : int\n}}")
        cls = model.get_class_by_name("A")
        attributes = {attribute.name: attribute for attribute in cls.attributes}
        assert attributes.pop("last").type.name == "int"
        return attributes, {method.name: method for method in cls.methods}, messages
    return read_member


@pytest.mark.parametrize("line, type_name, message", [
    ("+ x: int <<PK>>", "int", "stereotypes were left out: <<PK>> of A.x (line 3)"),
    ("+ <<PK>> x: int", "int", "stereotypes were left out: <<PK>> of A.x (line 3)"),
    ("<<PK>> + x: int", "int", "stereotypes were left out: <<PK>> of A.x (line 3)"),
    ("+ x: int <<a>> <<b c>>", "int", "stereotypes were left out: <<a>> of A.x (line 3), <<b c>> of A.x (line 3)"),
    ("+ {PK} x: int", "int", "properties B-UML does not have were left out: {PK} of A.x (line 3)"),
    ('+ x: str {length = "3"}', "str", 'properties B-UML does not have were left out: {length = "3"} of A.x (line 3)'),
    ("+ x: float(10,2)", "float", "the text after a member was left out: '(10,2)' of A.x (line 3)"),
    ("+ x: varchar(255)", "str", "the text after a member was left out: '(255)' of A.x (line 3)"),
    ("+ x: str (unique)", "str", "the text after a member was left out: '(unique)' of A.x (line 3)"),
    ("+ x: int NOT NULL", "int", "the text after a member was left out: 'NOT NULL' of A.x (line 3)"),
    ("+ x: int [PK]", "int", "the text after a member was left out: '[PK]' of A.x (line 3)"),
    ("+ x: str | int", "str", "the text after a member was left out: '| int' of A.x (line 3)"),
    ("+ x: str // mobile", "str", "read as comments, left out: // mobile (line 3)"),
    ("+ x: str ' mobile", "str", "read as comments, left out: ' mobile (line 3)"),
    ("+ <u>x</u>: int", "int",
     "only about how the diagram is drawn, left out: bold, underlined or coloured text (line 3)"),
    ("+ **x: int**", "int",
     "only about how the diagram is drawn, left out: bold, underlined or coloured text (line 3)"),
])
def test_a_decorated_attribute_is_read_and_the_decoration_reported(read_line, line, type_name, message):
    attributes, _, messages = read_line(line)

    assert {name: attribute.type.name for name, attribute in attributes.items()} == {"x": type_name}
    assert message in messages


@pytest.mark.parametrize("line, multiplicity", [
    ("+ x: str;", (1, 1)), ("+ x: str,", (1, 1)), ("* x: str", (1, 1)), ("{field} x: str", (1, 1)),
    ("+ x: str | None", (0, 1)), ("+ x: str | null", (0, 1)), ("+ x: Optional[str]", (0, 1)),
    ("+ x: List[str]", (0, 9999)),
])
def test_a_spelling_that_loses_nothing(read_line, line, multiplicity):
    attributes, _, messages = read_line(line)

    assert attributes["x"].type.name == "str"
    assert (attributes["x"].multiplicity.min, attributes["x"].multiplicity.max) == multiplicity
    assert not any("left out" in message for message in messages)


@pytest.mark.parametrize("line, default, message", [
    ('x: str = "a" <<unique>>', "a", "stereotypes were left out: <<unique>> of A.x (line 3)"),
    ('x: str = "a" // c', "a", "read as comments, left out: // c (line 3)"),
    ("x: int <<PK>> = 3", 3, "stereotypes were left out: <<PK>> of A.x (line 3)"),
    ("x: str = \"http://a // <<b>> ' c\"", "http://a // <<b>> ' c", None),
    ("x: str = http://a", "http://a", None),
    ("x: str = ' a '", " a ", None),
])
def test_a_default_value_holds_no_decoration(read_line, line, default, message):
    """The stereotype and the comment were a part of the value, with no word about it."""
    attributes, _, messages = read_line(line)

    assert attributes["x"].default_value == default
    assert messages == ([message] if message else [])


def test_properties_after_a_stereotype_are_kept(read_line):
    attributes, _, _ = read_line("x: int <<PK>> {id} {readOnly}")

    assert attributes["x"].is_id and attributes["x"].is_read_only


@pytest.mark.parametrize("line, parameters, message", [
    ("+ f(x: int): str <<query>>", ["x"], "stereotypes were left out: <<query>> of A.f (line 3)"),
    ("<<create>> f(x: int): str", ["x"], "stereotypes were left out: <<create>> of A.f (line 3)"),
    ("+ f(): str // c", [], "read as comments, left out: // c (line 3)"),
    ("+ f(x: int): str throws E (always)", ["x"],
     "the text after a member was left out: 'throws E (always)' of A.f (line 3)"),
    ("+ f(x: float(10,2)): str", ["x"], "the text after a member was left out: '(10,2)' of A.f(x) (line 3)"),
    ("+ f(x: int, ...): str", ["x"], "what an ellipsis stands for is not in the model: ... (line 3)"),
    ("+ f(...) -> str", [], "what an ellipsis stands for is not in the model: ... (line 3)"),
])
def test_a_decorated_method(read_line, line, parameters, message):
    _, methods, messages = read_line(line)

    assert methods["f"].type.name == "str"
    assert [parameter.name for parameter in methods["f"].parameters] == parameters
    assert messages == [message]


@pytest.mark.parametrize("line, message", [
    ("...", "what an ellipsis stands for is not in the model: ... (line 3)"),
    *((line, "only about how the diagram is drawn, left out: a separator (line 3)") for line in (
        "--", "..", "==", "__", "----", "=====", "____", "-- Methods", "--Methods--", "== f(x) : y ==", "__ a __")),
])
def test_a_line_that_is_no_member(read_line, line, message):
    assert read_line(line) == ({}, {}, [message])


def test_a_name_with_underscores_is_no_separator(read_line):
    attributes, methods, _ = read_line("__id__: int\n  __init__()")

    assert (set(attributes), set(methods)) == ({"__id__"}, {"__init__"})


def test_attributes_on_one_line_are_all_read(read_line):
    assert set(read_line("+ x: str, - y: float(10,2); z: int")[0]) == {"x", "y", "z"}


def test_comments_after_any_statement(read):
    model, messages = read("""\
// Classes
class A { // the first
  x : int
} ' done
class B
A -- B : //uses// // of course""")

    assert {cls.name for cls in model.get_classes()} == {"A", "B"}
    assert [association.name for association in model.associations] == ["uses"]
    assert messages[0] == ("read as comments, left out: // Classes (line 2), // the first (line 3), ' done (line 5), "
                           "// of course (line 7)")


@pytest.mark.parametrize("body", ["{ x : int; f(a : int, b : int) }", "{ x : int, y : int }", "\n{\n  x : int\n}"])
def test_a_body_that_does_not_begin_and_end_as_usual(read, body):
    model, _ = read(f"class A {body}\nclass B {{\n  y : int\n}}")

    assert "x" in {attribute.name for attribute in model.get_class_by_name("A").attributes}
    assert [attribute.name for attribute in model.get_class_by_name("B").attributes] == ["y"]


@pytest.mark.parametrize("enumeration", [
    "enum E {\n  RED\n  BLUE\n}", "enum E { RED, BLUE }", "enum E {\n  RED, BLUE;\n}",
    "class E <<enumeration>> {\n  RED\n  BLUE\n}", "class E <<Enum>> {\n  RED\n  BLUE\n}",
    "class E {\n  <<enumeration>>\n  RED\n  BLUE\n}", "enum E {\n  <<enumeration>>\n  RED\n  BLUE\n}",
])
def test_the_spellings_of_an_enumeration(read, enumeration):
    model, messages = read(f"{enumeration}\nclass A {{\n  color : E\n}}")
    enum = model.get_type_by_name("E")

    assert isinstance(enum, Enumeration) and {literal.name for literal in enum.literals} == {"RED", "BLUE"}
    assert messages == []


def test_an_interface_is_no_enumeration(read):
    model, messages = read("interface I <<enumeration>> {\n  f()\n}")

    assert not model.get_enumerations()
    assert "stereotypes were left out: <<enumeration>> of I (line 2)" in messages


@pytest.mark.parametrize("line, message", [
    ("GREEN : 3", "the values of enumeration literals were left out: E.GREEN (line 3)"),
    ("GREEN <<x>>", "the values of enumeration literals were left out: E.GREEN (line 3)"),
    ("+ GREEN", "signs before enumeration literals were left out: + of E.GREEN (line 3)"),
    ("GREEN // c", "read as comments, left out: // c (line 3)"),
    ("GREEN\n  ...", "what an ellipsis stands for is not in the model: ... (line 4)"),
    ("GREEN\n  <<x>>", "stereotypes were left out: <<x>> of E (line 4)"),
])
def test_a_decorated_literal(read, line, message):
    model, messages = read(f"enum E {{\n  {line}\n  RED\n}}")

    assert {literal.name for literal in model.get_type_by_name("E").literals} == {"GREEN", "RED"}
    assert messages == [message]


def test_a_member_written_outside_its_class_is_read_the_same(read):
    model, messages = read("class A\nA : x : int <<PK>>")

    assert [attribute.name for attribute in model.get_class_by_name("A").attributes] == ["x"]
    assert messages == ["stereotypes were left out: <<PK>> of A.x (line 3)"]


@pytest.mark.parametrize("line", [
    "first name : str", "first-name : str (unique)", "x : java.util.Date", "x : date/time", "x : Map<str, int>",
    "x : List <List<str>>", "x : List  <List<str>>", "x : List[List[str]]", "x : UUID <<PK>>",
    "x : (10,2)", "foo bar baz", "f() {", "x : int {", "f() : Map<str, int>",
])
def test_a_name_or_type_that_cannot_be_read_stays_an_error(read, line):
    with pytest.raises(PlantUMLError, match="^line 3"):
        read(f"class A {{\n  {line}\n  last : int\n}}")


def test_a_literal_that_is_no_name_stays_an_error(read):
    with pytest.raises(PlantUMLError, match="line 3, column 8: 'dark blue' is not read"):
        read("enum E {\n  dark blue\n}")
