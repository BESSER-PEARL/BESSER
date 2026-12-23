"""PlantUML that the importer used to lose members from, silently, or to crash on.

The grammar reported its syntax errors on stderr only, and ANTLR's recovery then
dropped the rest of the class or invented members from the pieces.
"""

import textwrap
import warnings

import pytest

from besser.BUML.notations.structuralPlantUML import plantuml_to_buml


def _import(tmp_path, body):
    """The model of ``body`` and the messages of the "skipped" warnings."""
    path = tmp_path / "model.plantuml"
    path.write_text("@startuml\n" + textwrap.dedent(body) + "\n@enduml\n", encoding="utf-8")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = plantuml_to_buml(str(path))
    return model, [str(w.message) for w in caught if "skipped" in str(w.message)]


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
        "on": ("bool", "true"), "color": ("Color", "RED"), "count": ("int", None), "total": ("int", None),
        "secret": ("int", None), "last": ("int", None),
    }
    assert not model.get_class_by_name("A").methods
    assert model.validate(raise_exception=False)["success"]
    assert not skipped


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
    """The rest of the class was lost with only a note on stderr. Now each skipped text is named with its line."""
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
    assert set(_attributes(model)) == {"x", "y"}
    assert set(_attributes(model, "B")) == {"z"}
    (message,) = skipped
    for part in ("line 2: <<Entity>>", "line 3: <<PK>>", "line 4: --", "line 5: name",
                 "line 8: package p {", "line 12: }", "line 13: A ..> B : uses"):
        assert part in message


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
    (message,) = skipped
    assert "line 8: A -- Color : has" in message and "line 9: A <|-- Color" in message
