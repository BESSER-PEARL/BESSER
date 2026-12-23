"""PlantUML that the importer used to lose members from, silently, or to crash on: ``plantuml_to_buml`` reads what it
can, and names the rest with its line."""

import textwrap
import warnings

import pytest

from besser.BUML.notations.structuralPlantUML import plantuml_to_buml
from besser.BUML.notations.structuralPlantUML.PlantUMLParser import PlantUMLParser


def _import(tmp_path, body, end="\n@enduml\n"):
    """The model of ``body`` and the warnings about it."""
    path = tmp_path / "model.plantuml"
    path.write_text("@startuml\n" + textwrap.dedent(body) + end, encoding="utf-8", newline="")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = plantuml_to_buml(str(path))
    return model, [str(w.message) for w in caught]


def _attributes(model, cls="A"):
    return {a.name: (a.type.name, a.default_value) for a in model.get_class_by_name(cls).attributes}


@pytest.mark.parametrize("result", ["", " : int"])
def test_method_with_more_than_two_parameters(tmp_path, result):
    """A third parameter became an attribute ``c``, and with a result type the following members were lost."""
    model, skipped = _import(tmp_path, f"""\
        class A {{
            x : int
            f(a: int, b: str, c: int, d: float){result}
            g()
            z : int
        }}
        """)
    methods = {m.name: m for m in model.get_class_by_name("A").methods}
    assert set(methods) == {"f", "g"}
    assert {p.name: p.type.name for p in methods["f"].parameters} == {"a": "int", "b": "str", "c": "int", "d": "float"}
    assert set(_attributes(model)) == {"x", "z"}
    assert not skipped


def test_keywords_are_ordinary_names(tmp_path):
    """``date : date`` was lost together with the attribute after it; so was any name the grammar uses itself."""
    model, skipped = _import(tmp_path, """\
        class A {
            x : int
            date : date
            o : int
            class : str
            time(date: date)
        }
        enum E {
            date
            o
        }
        class B {
        }
        A -- B : enum
        """)
    assert _attributes(model) == {"x": ("int", None), "date": ("date", None), "o": ("int", None), "class": ("str", None)}
    (method,) = model.get_class_by_name("A").methods
    assert (method.name, [p.name for p in method.parameters]) == ("time", ["date"])
    assert {literal.name for literal in model.get_type_by_name("E").literals} == {"date", "o"}
    assert [a.name for a in model.associations] == ["enum"]
    assert not skipped


def test_attribute_defaults_and_static(tmp_path):
    """``x : int = 3`` lost the attributes after it, and ``{static} x : int`` became a method."""
    model, skipped = _import(tmp_path, """\
        class A {
            x : int = 3
            low : int = -1
            rate : float = 0.5
            text : str = "it's a : test"
            on : bool = true
            color : Color = RED
            {static} count : int
            + {static} total : int
            {static} - secret : int
            last : int
        }
        enum Color {
            RED
        }
        """)
    assert _attributes(model) == {
        "x": ("int", 3), "low": ("int", -1), "rate": ("float", 0.5), "text": ("str", "it's a : test"),
        "on": ("bool", True), "color": ("Color", "RED"), "count": ("int", None), "total": ("int", None),
        "secret": ("int", None), "last": ("int", None),
    }
    assert not model.get_class_by_name("A").methods
    assert model.validate(raise_exception=False)["success"]
    assert skipped == ["B-UML has no static members, read as ordinary ones: A.count (line 9), A.total (line 10), "
                       "A.secret (line 11)"]


def test_indented_blank_lines_and_comments(tmp_path):
    """A blank line holding spaces, or a comment, ended the class: the members below it were lost."""
    model, skipped = _import(tmp_path, "' first\nclass A {\n  x : int\n   \n  ' note\n  y : int\n}\n  \nclass B {\n\n  z : int\n}")
    assert set(_attributes(model)) == {"x", "y"}
    assert set(_attributes(model, "B")) == {"z"}
    assert not skipped


def test_accented_text(tmp_path):
    """The file was decoded as ASCII, so any accent raised ``UnicodeDecodeError``."""
    model, skipped = _import(tmp_path, """\
        class Médecin {
            prénom : str = "Zoé"
        }
        """)
    assert _attributes(model, "Médecin") == {"prénom": ("str", "Zoé")}
    assert not skipped


def test_class_extends_a_class_declared_later(tmp_path):
    """It raised "types with duplicate names: Vehicle"."""
    model, _ = _import(tmp_path, """\
        class Car extends Vehicle {
            doors : int
        }
        abstract class Vehicle {
            wheels : int
        }
        """)
    vehicle = model.get_class_by_name("Vehicle")
    assert vehicle.is_abstract
    assert model.get_class_by_name("Car").parents() == {vehicle}


def test_undeclared_class_of_a_relationship_is_added(tmp_path):
    """PlantUML draws a class that is only mentioned; the import raised ``AttributeError``."""
    model, _ = _import(tmp_path, "class A {\n}\nA -- B : uses\nC <|-- A")
    assert {c.name for c in model.get_classes()} == {"A", "B", "C"}


def _ends(model):
    return {a.name: {(e.type.name, e.name) for e in a.ends} for a in model.associations}


def test_two_associations_between_the_same_classes(tmp_path):
    """The second raised "cannot have two association ends with the same name"; the first keeps its end names."""
    model, _ = _import(tmp_path, """\
        class Flight {
        }
        class Airport {
        }
        Flight -- Airport : departsFrom
        Flight -- Airport : arrivesAt
        """)
    assert _ends(model) == {
        "departsFrom": {("Flight", "Flight"), ("Airport", "Airport")},
        "arrivesAt": {("Flight", "Flight_arrivesAt"), ("Airport", "Airport_arrivesAt")},
    }


def test_unnamed_and_self_associations_can_repeat(tmp_path):
    model, _ = _import(tmp_path, "class A {\n}\nclass B {\n}\nA -- B\nA -- B\nA -- A : knows\nA -- A : likes")
    assert set(_ends(model)) == {"A_B", "A_B_2", "knows", "likes"}
    assert _ends(model)["likes"] == {("A", "A_source_likes"), ("A", "A_target_likes")}


def test_end_name_inherited_from_a_parent_is_taken(tmp_path):
    """The subclass inherits the parent's end, also when the generalization is written last."""
    model, _ = _import(tmp_path, """\
        class Vehicle {
        }
        class Car {
        }
        class Owner {
        }
        Vehicle -- Owner : owned
        Car -- Owner : leased
        Vehicle <|-- Car
        """)
    assert ("Owner", "Owner_leased") in _ends(model)["leased"]


def test_unsupported_text_is_reported_and_costs_only_its_line(tmp_path):
    """The rest of the class was lost with only a note on stderr. Now each text left out is named with its line."""
    model, skipped = _import(tmp_path, """\
        class A <<Entity>> {
            x : int <<PK>>
            --
            name
            y : int
        }
        package p {
            class B {
                z : int
            }
        }
        A ..> B : uses
        """)
    assert set(_attributes(model)) == {"x", "name", "y"}
    assert set(_attributes(model, "B")) == {"z"}
    for part in ("<<Entity>> of A (line 2)", "<<PK>> of A.x (line 3)", "a separator (line 4)",
                 "without a type, read as str: A.name (line 5)", "package p (line 8)", "A to B (line 13)"):
        assert part in "; ".join(skipped)


def test_relationship_with_an_enumeration_is_skipped_and_reported(tmp_path):
    """B-UML associations join classes. The enumeration's name was added again as a class, and the
    whole import stopped with "types with duplicate names: Color"."""
    model, skipped = _import(tmp_path, """\
        class A {
            x : Color
        }
        enum Color {
            RED
        }
        A -- Color : has
        A <|-- Color
        """)
    assert _attributes(model) == {"x": ("Color", None)}
    assert not model.associations and not model.generalizations
    assert skipped == ["relationships with an enumeration were left out (an attribute of that type says it): "
                       "A and Color (line 9), A and Color (line 8)"]


def _multiplicities(model):
    (association,) = model.associations
    return {end.type.name: (end.multiplicity.min, end.multiplicity.max) for end in association.ends}


@pytest.mark.parametrize("arrow", ["--", "*--", "o--", "-->"])
@pytest.mark.parametrize("left, right, order, not_read", [
    ("1 customer", "0..* orders", (0, 9999), []),  # the words are the names of the ends
    ("customer 1", "+orders 0..*", (0, 9999), []),
    ("1 date o class", "0..N {ordered}", (0, 9999), ['"1 date o class"', '"0..N {ordered}"']),
    ("1, unique", "2 wheels", (2, 2), ['"1, unique"']),
])
def test_end_label_with_a_multiplicity_and_other_words(tmp_path, arrow, left, right, order, not_read):
    """The whole association was dropped, because only a bare multiplicity could stand between the quotes."""
    model, messages = _import(tmp_path, f"""\
        class Customer {{
        }}
        class Order {{
        }}
        Customer "{left}" {arrow} "{right}" Order : places
        """)
    assert [a.name for a in model.associations] == ["places"]
    assert _multiplicities(model) == {"Customer": (1, 1), "Order": order}
    said = [message for message in messages if message.startswith("only the multiplicity of these ends was read")]
    assert len(said) == bool(not_read) and all(f"{label} (line 6)" in said[0] for label in not_read)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_opening_brace_on_the_next_line(tmp_path, newline):
    """The body was lost, and an attribute typed by such an enumeration stopped the
    import: "Use a valid type for the "x" attribute"."""
    body = "enum Color\n{\n RED\n}\nclass B <<Entity>>\n\n' note\n{\n y : int\n}\nclass A extends B\n{\n x : Color\n}"
    model, (message,) = _import(tmp_path, body.replace("\n", newline))
    assert _attributes(model) == {"x": ("Color", None)}
    assert _attributes(model, "B") == {"y": ("int", None)}
    assert _literals(model, "Color") == {"RED"}
    assert message == "stereotypes were left out: <<Entity>> of B (line 6)"


def _literals(model, name="E"):
    return {literal.name for literal in model.get_type_by_name(name).literals}


@pytest.mark.parametrize("body, skipped", [
    (" OPEN, CLOSED, PAID\n", []),
    (" OPEN, CLOSED,\n PAID\n", []),
    (" OPEN; CLOSED; PAID;\n", []),
    (" OPEN CLOSED PAID ", ["one enumeration literal for each word: 'OPEN CLOSED PAID' (line 3)"]),
    (" OPEN | CLOSED / PAID\n", ["one enumeration literal for each word: 'OPEN | CLOSED / PAID' (line 3)"]),
    (" - OPEN\n + CLOSED\n * PAID\n", ["- of E.OPEN (line 3), + of E.CLOSED (line 4), * of E.PAID (line 5)"]),
    (' "OPEN"\n "CLOSED", "PAID"\n', []),
    (" OPEN = 1, CLOSED = 2\n PAID : it is paid\n", ["E.OPEN (line 3), E.CLOSED (line 3), E.PAID (line 4)"]),
    (' OPEN("a, b"), CLOSED(1, 2)\n PAID // the end, really\n',
     ["E.OPEN (line 3), E.CLOSED (line 3)", "// the end, really (line 4)"]),
])
def test_enumeration_literals_in_other_layouts(tmp_path, body, skipped):
    """Only the first literal of a line was read, and none of a line that starts with a bullet or a quote."""
    model, messages = _import(tmp_path, "enum E {\n" + body + "}")
    assert _literals(model) == {"OPEN", "CLOSED", "PAID"}
    assert len(messages) == len(skipped)
    assert all(message.endswith(part) for message, part in zip(messages, skipped))


def test_enumeration_literals_called_like_an_element(tmp_path):
    """``class`` starts a new element only when a name follows it; before a separator it is a literal."""
    model, skipped = _import(tmp_path, "enum E {\n class, enum\n abstract\n}\nenum F { class }")
    assert _literals(model) == {"class", "enum", "abstract"}
    assert _literals(model, "F") == {"class"}
    assert not skipped


@pytest.mark.parametrize("body", [
    "x : int; y : int; f(); g() : int",
    "x : int, y : int, f(), g() : int,",
    "x : int +y : int -f() #g() : int",
    "\n * x : int\n / y : int\n * f()\n - g() : int;\n",
])
def test_several_members_on_a_line(tmp_path, body):
    """The members after the first were lost, and so was a member with a bullet before it."""
    model, skipped = _import(tmp_path, "class A {" + body + "}")
    assert set(_attributes(model)) == {"x", "y"}
    assert {m.name for m in model.get_class_by_name("A").methods} == {"f", "g"}
    assert not skipped


def test_a_separator_inside_skipped_text_starts_no_member(tmp_path):
    """The comma of a parameter list or of a comment must not turn the words after it into members."""
    model, messages = _import(tmp_path, """\
        class A {
            f(a, b : int)
            x : str = "a; b : int"
            y : int // the key, c : int
            z : int ' the key; d : int
        }
        """)
    assert set(_attributes(model)) == {"x", "y", "z"}
    assert [m.name for m in model.get_class_by_name("A").methods] == ["f"]
    for part in ("without a type, read as str: A.f(a) (line 3)", "// the key, c : int (line 5)", "' the key; d : int (line 6)"):
        assert part in "; ".join(messages)


@pytest.mark.parametrize("body, line", [
    ("f() : int {\n }", 4),
    ("f() : int {\n if (a) { return 1; }\n return 2;\n }", 4),
    ("f() : int\n {\n return 1;\n }", 5),
])
def test_method_with_a_body(tmp_path, body, line):
    """The braces of a method body on several lines made the whole class unreadable."""
    model, messages = _import(tmp_path, "class A {\n x : int\n " + body + "\n y : int\n}")
    assert set(_attributes(model)) == {"x", "y"}
    assert [m.name for m in model.get_class_by_name("A").methods] == ["f"]
    assert messages == [f"the code of methods was left out: A (line {line})"]


@pytest.mark.parametrize("body, end", [
    ("class A {\n x : int\n}\nclass B {\n}\nA -- B : k\nenum E {\n R\n}", "@enduml"),
    ("class A {\n x : int\n} class B {\n} A -- B : k\nenum E { R }", "@enduml\n```\nclass C {\n}"),
    ("class A {\n x : int\n}\nclass B\nenum E {\n R\n}\nA -- B : k", "@enduml"),
])
def test_elements_that_do_not_end_with_their_line(tmp_path, body, end):
    """``}@enduml`` lost the class it closes, and ``} class B {`` both classes."""
    model, skipped = _import(tmp_path, body, end)
    assert {c.name for c in model.get_classes()} == {"A", "B"}
    assert set(_attributes(model)) == {"x"}
    assert [a.name for a in model.associations] == ["k"]
    assert _literals(model) == {"R"}
    assert not skipped


def test_missing_closing_brace(tmp_path):
    """Every member of a class or an enumeration without its closing brace was lost."""
    model, messages = _import(tmp_path, """\
        class A {
            x : int
        enum E {
            R
        abstract class B
        {
            y : int
        A -- B : k
        class C {
            z : int
        """)
    assert [set(_attributes(model, name)) for name in "ABC"] == [{"x"}, {"y"}, {"z"}]
    assert _literals(model) == {"R"}
    assert [a.name for a in model.associations] == ["k"]
    assert messages == ["line 10: 'C' is not closed: '}' is missing",
                        "not closed, ends where the next statement begins: A (line 4), E (line 6), B (line 9)"]


@pytest.mark.parametrize("header", ["class A {", "class A\n{"])
@pytest.mark.parametrize("following", ["class B", "class B {\n}", "class B\n{\n}"])
def test_missing_closing_brace_before_a_relationship(tmp_path, header, following):
    """The members of the open class were lost; the elements after the relationship must be read as well."""
    model, (message,) = _import(tmp_path, f"{header}\n x : int\nA -- B : k\n{following}\nenum E {{\n R\n}}\nA -- B : l")
    assert set(_attributes(model)) == {"x"}
    assert {c.name for c in model.get_classes()} == {"A", "B"}
    assert {a.name for a in model.associations} == {"k", "l"}
    assert _literals(model) == {"R"}
    assert message.startswith("not closed, ends where the next statement begins: A ")


def test_enumeration_without_a_body(tmp_path):
    """An attribute typed by it stopped the import: "Use a valid type for the "x" attribute"."""
    model, skipped = _import(tmp_path, "enum Color\nclass A {\n x : Color\n}")
    assert _attributes(model) == {"x": ("Color", None)}
    assert _literals(model, "Color") == set()
    assert not skipped


@pytest.mark.parametrize("end", ["", "\n"])
def test_missing_enduml_is_reported_and_not_parsed_twice(tmp_path, monkeypatch, end):
    """It was a syntax error."""
    runs = []
    rule = PlantUMLParser.domainModel
    monkeypatch.setattr(PlantUMLParser, "domainModel", lambda self: runs.append(1) or rule(self))
    model, (message,) = _import(tmp_path, "class A {\n x : int\n}", end)
    assert set(_attributes(model)) == {"x"}
    assert message.endswith("the diagram is not closed: @enduml is missing")
    assert len(runs) == 1


def test_quoted_names_and_words_before_a_class(tmp_path):
    """``class "A" {`` and ``public class B {`` lost the class. A directive about classes declares none."""
    model, messages = _import(tmp_path, """\
        class "A" {
            x : int
        }
        public class B extends "A" {
            y : int
        }
        "A" "1" -- "*" B : k
        hide class circle
        """)
    assert {c.name for c in model.get_classes()} == {"A", "B"}
    assert (set(_attributes(model)), set(_attributes(model, "B"))) == ({"x"}, {"y"})
    assert _multiplicities(model) == {"A": (1, 1), "B": (0, 9999)}
    assert messages == ["only about how the diagram is drawn, left out: hide (line 9)"]


def test_an_arrow_with_a_direction_adds_no_class(tmp_path):
    """The first half of ``A -right-> B`` reads like an association with a class ``right``."""
    model, messages = _import(tmp_path, "class A\nclass B\nA -right-> B : k")
    assert {c.name for c in model.get_classes()} == {"A", "B"}
    assert [a.name for a in model.associations] == ["k"] and not messages
