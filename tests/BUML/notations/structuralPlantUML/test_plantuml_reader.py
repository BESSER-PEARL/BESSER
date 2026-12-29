"""What the PlantUML reader takes of a class diagram, and that nothing of one is dropped unsaid."""

import subprocess
import sys
import textwrap

import pytest

from besser.BUML.metamodel.structural import AssociationClass
from besser.BUML.notations.structuralPlantUML import (
    PlantUMLError, domain_model_to_plantuml, plantuml_to_buml, read_plantuml, read_plantuml_leniently,
)


@pytest.fixture
def read(tmp_path):
    """``read(body)``: the model and the messages of a diagram whose line 2 is the first line of ``body``."""
    def read_diagram(body: str, start: str = "@startuml"):
        path = tmp_path / "model.puml"
        path.write_text(f"{start}\n{textwrap.dedent(body).strip()}\n@enduml\n", encoding="utf-8")
        return read_plantuml(str(path))
    return read_diagram


def _attribute(model, cls, name):
    return next(attribute for attribute in model.get_class_by_name(cls).attributes if attribute.name == name)


def _ends(model, association):
    found = next(candidate for candidate in model.associations if candidate.name == association)
    return {end.name: end for end in found.ends}


@pytest.mark.parametrize("line, abstract", [
    ("class B", False), ("class B {}", False), ("class B { }", False), ("abstract class B", True), ("abstract B", True),
    ('class "B"', False), ('class "B" as Alias', False), ('class Alias as "B"', False), ("class B #palegreen", False),
])
def test_a_class_without_a_body(read, line, abstract):
    model, messages = read(line)

    assert [(cls.name, cls.is_abstract) for cls in model.get_classes()] == [("B", abstract)]
    assert messages == []


def test_an_interface_and_a_stereotype_are_said_to_be_changed(read):
    model, messages = read("interface Payable\nclass Order <<entity>> implements Payable")

    assert model.get_class_by_name("Payable").is_abstract
    assert [(g.general.name, g.specific.name) for g in model.generalizations] == [("Payable", "Order")]
    assert messages == ["read as abstract classes: interface Payable (line 2)",
                        "stereotypes were left out: <<entity>> of Order (line 3)"]


def test_extends_a_class_declared_below(read):
    model, _ = read("class A extends B, C\nclass B {\n  x : int\n}\nclass C")

    assert {(g.general.name, g.specific.name) for g in model.generalizations} == {("B", "A"), ("C", "A")}
    assert len(model.get_classes()) == 3


def test_a_class_that_appears_only_in_a_relationship(read):
    model, messages = read("Animal <|-- Dog\nDog -- Owner : has")

    assert {cls.name for cls in model.get_classes()} == {"Animal", "Dog", "Owner"}
    assert messages == ["declared nowhere, added as classes with no attribute: Animal (line 2), Dog (line 2), "
                        "Owner (line 3)"]


def test_what_only_draws_is_left_out_with_its_line(read):
    model, messages = read("""\
        ' a comment
        /' a comment
           class Hidden '/
        title Shop
        skinparam class {
          BackgroundColor White
        }
        hide empty members
        left to right direction
        class A {
          x : int
          --
          y : int
        }
        note right of A
          class NotAClass
        end note
        note "text" as N
        N .. A
        legend
          class NotAClass
        end legend
        """)

    assert [cls.name for cls in model.get_classes()] == ["A"]
    assert {attribute.name for attribute in model.get_class_by_name("A").attributes} == {"x", "y"}
    assert messages == [
        "only about how the diagram is drawn, left out: title (line 5), skinparam (line 6), hide (line 9), "
        "left to right direction (line 10), a separator (line 13), legend (line 21)",
        "notes were left out: a note (line 16), a note (line 19)",
    ]


_SEVERAL = ("hold several values, of which the Java, Supabase and Flutter generators store one (a class for the value "
            "and an association to it hold them all): ")


def test_packages_are_flattened_with_a_warning(read):
    model, messages = read('package "Core" {\n  class A\n  together {\n    class B\n  }\n}\nclass C')

    assert {cls.name for cls in model.get_classes()} == {"A", "B", "C"}
    assert 'left out, what they hold is in the model: package "Core" (line 2)' in messages


@pytest.mark.parametrize("body", [
    "class Order { status : str\n  total : int\n}",
    "class Order {\n  status : str\n  total : int }",
    "class Order { status : str\n  total : int }",
    "class Order { status : str;\n  total : int; }",
    "class Order { status : str {id}\n  total : int\n}",
    "class Order { status : str {id}\n  total : int {readOnly} }",
])
def test_members_beside_the_braces_of_a_class(read, body):
    """The class was lost, and a class ``total`` was made of its second attribute."""
    model, warnings = read(f"class Before\n{body}\nclass After {{\n  x : str = \"}}\"\n  y : int {{id}}\n}}")

    assert {cls.name for cls in model.get_classes()} == {"Before", "Order", "After"} and not warnings
    assert {a.name: a.type.name for a in model.get_class_by_name("Order").attributes} == {"status": "str", "total": "int"}
    assert {a.name for a in model.get_class_by_name("After").attributes} == {"x", "y"}


@pytest.mark.parametrize("text", ["'{'", "'}'", "'{}}'", "'it\\'s {'", "'it\\'s }'", "'\"{'",
                                  '"{"', '"}"', '"a \\"}"', '"it\'s {"'])
@pytest.mark.parametrize("body", [
    "class A { x : str = TEXT }",
    "class A { x : str = TEXT; y : int }",
    "class A { x : str = TEXT\n  y : int\n}",
    "class A {\n  x : str = TEXT\n  y : int\n}",
    "class A {\n  y : int\n  x : str = TEXT }",
    "class A {\n  y : int\n  x : str = TEXT {id} }",
])
def test_a_brace_in_a_quoted_default_is_text(read, body, text):
    model, warnings = read(f"{body.replace('TEXT', text)}\nclass After")

    assert {cls.name for cls in model.get_classes()} == {"A", "After"} and not warnings
    attributes = {a.name: a for a in model.get_class_by_name("A").attributes}
    assert attributes.keys() == ({"x", "y"} if "y" in body else {"x"})
    assert attributes["x"].default_value == text[1:-1].replace('\\"', '"')


@pytest.mark.parametrize("body", ["enum G { A\n  B }", "enum G { A\n  B\n}", "enum G {\n  A, B }",
                                  "class G { <<enumeration>>\n  A\n  B }"])
def test_literals_beside_the_braces_of_an_enumeration(read, body):
    model, _ = read(f"{body}\nclass After")

    assert [cls.name for cls in model.get_classes()] == ["After"]
    assert {literal.name for literal in model.get_enumerations().pop().literals} == {"A", "B"}


@pytest.mark.parametrize("line, expected", [
    ("+ name : String", ("name", "str", "public", (1, 1), None)),
    ("-String name", ("name", "str", "private", (1, 1), None)),
    ("# count : Integer = 3", ("count", "int", "protected", (1, 1), 3)),
    ("~ ratio : double = 0.5", ("ratio", "float", "package", (1, 1), 0.5)),
    ("ok : boolean = true", ("ok", "bool", "public", (1, 1), True)),
    ('note : str = "a, \\"b\\" (c) {d}"', ("note", "str", "public", (1, 1), 'a, "b" (c) {d}')),
    ("nick : str [0..1]", ("nick", "str", "public", (0, 1), None)),
    ("nick : str?", ("nick", "str", "public", (0, 1), None)),
    ("tags : List<String>", ("tags", "str", "public", (0, 9999), None)),
    ("tags : str[]", ("tags", "str", "public", (0, 9999), None)),
    ("date : date", ("date", "date", "public", (1, 1), None)),
    ("o : LocalDateTime", ("o", "datetime", "public", (1, 1), None)),
    ("größe : any", ("größe", "any", "public", (1, 1), None)),
])
def test_attributes(read, line, expected):
    model, messages = read(f"class A {{\n  {line}\n}}")
    attribute = model.get_class_by_name("A").attributes.pop()

    assert (attribute.name, attribute.type.name, attribute.visibility,
            (attribute.multiplicity.min, attribute.multiplicity.max), attribute.default_value) == expected
    assert messages == ([] if attribute.multiplicity.max == 1 else [_SEVERAL + "A.tags (line 3)"])


def test_attributes_of_several_values_are_named_in_one_warning(read):
    """The generated code held one of the values, with no word about it."""
    _, messages = read("class Post {\n  tags : List<String>\n  title : str\n  scores : int [1..3]\n}")

    assert messages == [_SEVERAL + "Post.tags (line 3), Post.scores (line 5)"]


def test_the_properties_of_an_attribute(read):
    model, messages = read("class A {\n  code : int {id, readOnly, min=1, max=9, ordered}\n  /total : float\n}")
    code = _attribute(model, "A", "code")

    assert (code.is_id, code.is_read_only, code.min_value, code.max_value) == (True, True, 1, 9)
    assert _attribute(model, "A", "total").is_derived
    assert messages == ["properties B-UML does not have were left out: {ordered} of A.code (line 3)"]


def test_the_length_of_a_text_is_written_and_read(read):
    model, messages = read("class A {\n  name : str {maxLength=50}\n}")

    assert _attribute(model, "A", "name").max_length == 50 and messages == []
    assert "name : str {maxLength=50}" in domain_model_to_plantuml(model)[0]


def test_the_precision_and_scale_of_a_float_are_written_and_read(read):
    model, messages = read("class A {\n  price : float {precision=10, scale=2}\n  ratio : float {precision=5}\n}")

    price, ratio = _attribute(model, "A", "price"), _attribute(model, "A", "ratio")
    assert (price.precision, price.scale) == (10, 2) and messages == []
    assert (ratio.precision, ratio.scale) == (5, 0)
    text = domain_model_to_plantuml(model)[0]
    assert "price : float {precision=10, scale=2}" in text
    assert "ratio : float {precision=5, scale=0}" in text


def test_an_attribute_without_a_type_is_a_str_and_said_so(read):
    model, messages = read("class A {\n  title\n}")

    assert _attribute(model, "A", "title").type.name == "str"
    assert messages == ["written without a type, read as str: A.title (line 3)"]


def test_a_default_of_another_type_is_left_out_and_said_so(read):
    model, messages = read("class A {\n  size : int = MAX\n}")

    assert _attribute(model, "A", "size").default_value is None
    assert messages == ["a value of A.size was left out, 'MAX' is not of the type int (line 3)"]


def test_a_class_named_like_a_type_alias_is_that_class(read):
    model, _ = read("class A {\n  text : Text\n}\nclass Text")

    assert _attribute(model, "A", "text").type is model.get_class_by_name("Text")


def test_methods_with_any_number_of_parameters(read):
    model, messages = read("""\
        class A {
          + {abstract} f(a : int, b : str = "x, y", c : A, d : bool = true) : Integer
          - void g()
          h() : boolean
          {static} main(String name)
        }
        """)
    methods = {method.name: method for method in model.get_class_by_name("A").methods}

    assert [(p.name, p.type.name, p.default_value) for p in methods["f"].parameters] == [
        ("a", "int", None), ("b", "str", "x, y"), ("c", "A", None), ("d", "bool", True)]
    assert methods["f"].is_abstract and methods["f"].type.name == "int"
    assert methods["g"].type is None and methods["g"].visibility == "private"
    assert methods["h"].type.name == "bool"
    assert messages == ["B-UML has no static members, read as ordinary ones: A.main (line 6)"]


@pytest.mark.parametrize("line, visibility, read_only", [
    ("private isbn : String", "private", False), ("protected String isbn", "protected", False),
    ("public isbn", "public", False), ("- private isbn: string", "private", False),
    ("private static final String isbn", "private", True), ("+ readonly isbn : str {id}", "public", True),
])
def test_visibility_and_modifiers_in_words(read, line, visibility, read_only):
    model, _ = read(f"class A {{\n  {line}\n}}")
    isbn = _attribute(model, "A", "isbn")

    assert (isbn.type.name, isbn.visibility, isbn.is_read_only) == ("str", visibility, read_only)


def test_modifiers_of_methods_in_words(read):
    model, messages = read("class A {\n  public abstract void f()\n  private static final int g(int x)\n}")
    methods = {method.name: method for method in model.get_class_by_name("A").methods}

    assert (methods["f"].visibility, methods["f"].is_abstract, methods["f"].type) == ("public", True, None)
    assert (methods["g"].visibility, methods["g"].type.name) == ("private", "int")
    assert messages == ["properties B-UML does not have were left out: {readOnly} of A.g (line 4)",
                        "B-UML has no static members, read as ordinary ones: A.g (line 4)"]


def test_a_member_can_be_called_like_a_modifier(read):
    model, messages = read("class A {\n  private : bool\n  final : date\n  - static : str = x\n  public() : int\n}")
    cls = model.get_class_by_name("A")

    assert {(attribute.name, attribute.type.name) for attribute in cls.attributes} == {
        ("private", "bool"), ("final", "date"), ("static", "str")}
    assert [method.name for method in cls.methods] == ["public"]
    assert messages == []


@pytest.mark.parametrize("line", ["x : int, private b : int", "private x : int, static b : int"])
def test_a_second_attribute_with_a_word_before_it_is_not_lost(read, line):
    model, _ = read(f"class A {{\n  {line}\n}}")

    assert (_attribute(model, "A", "b").type.name, len(model.get_class_by_name("A").attributes)) == ("int", 2)


@pytest.mark.parametrize("parameters", ["T, ?", "T, 1", "T,"])
def test_a_type_parameter_without_a_name(read, parameters):
    model, _ = read(f"class Page<{parameters}> {{\n  item : T\n}}")

    assert _attribute(model, "Page", "item").type.name == "any"


def test_type_parameters_are_left_out_and_said_so(read):
    model, messages = read("""\
        class Page<T> {
          items : List<T>
          number : int
          first() : T
        }
        interface Repository<K extends Comparable<K>, V>
        class BookPage extends Page<Book>
        class Book
        Page<T> "1" -- "*" Book : holds
        class Shelf<Book> { best : Book }
        """)

    assert {cls.name for cls in model.get_classes()} == {"Page", "Repository", "BookPage", "Book", "Shelf"}
    assert _attribute(model, "Page", "items").type.name == "any"
    assert [(g.general.name, g.specific.name) for g in model.generalizations] == [("Page", "BookPage")]
    # The name of a class of the diagram is that class.
    assert _attribute(model, "Shelf", "best").type is model.get_class_by_name("Book")
    assert ("type parameters were left out: Page<T> (line 2), Repository<K extends Comparable<K>, V> (line 7), "
            "Page<Book> (line 8), Page<T> (line 10), Shelf<Book> (line 11)") in messages
    assert "the type parameter 'T' of Page.items was read as any (line 3)" in messages
    assert "the type parameter 'T' of Page.first was read as any (line 5)" in messages


@pytest.mark.parametrize("arrow, left, right", [
    ("||--o{", (1, 1), (0, 9999)), ("}|--|{", (1, 9999), (1, 9999)), ("|o--o|", (0, 1), (0, 1)),
    ("}o..||", (0, 9999), (1, 1)), ("--o{", (1, 1), (0, 9999)), ("}|-down-||", (1, 9999), (1, 1)),
])
@pytest.mark.parametrize("space", [" ", ""])
def test_crows_foot_ends_are_multiplicities(read, arrow, left, right, space):
    model, messages = read(f"class A\nclass B\nA{space}{arrow}{space}B : link")
    ends = _ends(model, "link")

    assert [(ends[name].multiplicity.min, ends[name].multiplicity.max) for name in "AB"] == [left, right]
    assert all(end.is_navigable and not end.is_composite for end in ends.values())
    assert messages == []


def test_a_multiplicity_in_quotes_comes_before_a_crows_foot(read):
    model, messages = read('class A\nclass B\nA "1" ||--o{ "1..* books" B : link')
    books = _ends(model, "link")["books"]

    assert (books.multiplicity.min, books.multiplicity.max) == (1, 9999)
    assert messages == ['ends with two multiplicities, the one in quotes was read: "1..*" and o{ (line 4)']


def test_a_hash_begins_a_comment_only_outside_a_class(read):
    model, messages = read("# class diagram\n#class A {\n  # x : int\n}\n## Relationships\n#A -- A")

    assert [cls.name for cls in model.get_classes()] == ["A"]
    assert _attribute(model, "A", "x").visibility == "protected"
    assert "read as comments, left out: # class diagram (line 2), ## Relationships (line 6), #A -- A (line 7)" in messages


def test_a_member_written_outside_its_class(read):
    model, _ = read("class A\nA : total : float\nA : pay(amount : float)")

    assert _attribute(model, "A", "total").type.name == "float"
    assert [method.name for method in model.get_class_by_name("A").methods] == ["pay"]


@pytest.mark.parametrize("arrow, composite, navigable", [
    ("--", set(), {"a", "b"}), ("-->", set(), {"b"}), ("<--", set(), {"a"}), ("<-->", set(), {"a", "b"}),
    ("-", set(), {"a", "b"}), ("-down->", set(), {"b"}), ("-[#red,bold]right->", set(), {"b"}),
    ("*--", {"a"}, {"a", "b"}), ("--*", {"b"}, {"a", "b"}), ("*-->", {"a"}, {"b"}), ("<--*", {"b"}, {"a"}),
])
def test_the_arrow_of_an_association(read, arrow, composite, navigable):
    model, messages = read(f'class A\nclass B\nA "1 a" {arrow} "0..* b" B : link')
    ends = _ends(model, "link")

    assert {name for name, end in ends.items() if end.is_composite} == composite
    assert {name for name, end in ends.items() if end.is_navigable} == navigable
    assert (ends["a"].type.name, ends["b"].type.name) == ("A", "B")
    assert (ends["b"].multiplicity.min, ends["b"].multiplicity.max) == (0, 9999)
    assert messages == []


@pytest.mark.parametrize("label, role, bounds", [
    ("1..n books", "books", (1, 9999)), ("books 1..n", "books", (1, 9999)), ("-books", "books", (1, 1)),
    ("+books\\n2", "books", (2, 2)), ("*", "B", (0, 9999)),
    ("many", "B", (0, 9999)), ("1..many books", "books", (1, 9999)), ("1 many", "many", (1, 1)),
])
def test_the_label_of_an_end(read, label, role, bounds):
    model, _ = read(f'class A\nclass B\nA -- "{label}" B : link')
    end = _ends(model, "link")[role]

    assert (end.multiplicity.min, end.multiplicity.max) == bounds


def test_several_associations_between_two_classes_need_no_roles(read):
    model, messages = read("class A\nclass B\nA -- B : reads\nA -- B : writes\nA -- B : reads\nA -- A : knows\nA -- A : likes")

    assert {association.name for association in model.associations} == {"reads", "writes", "reads_2", "knows", "likes"}
    assert messages == ["names of two associations were made unique: reads to reads_2 (line 6)"]
    model.validate()


def test_a_label_that_is_not_a_name(read):
    model, messages = read('class "Order line" as L\nclass A\nA -- L : is part of >')

    assert {cls.name for cls in model.get_classes()} == {"Order_line", "A"}
    assert [association.name for association in model.associations] == ["is_part_of"]
    assert messages == ["labels that are not a name were changed: 'Order line' to Order_line (line 2), "
                        "'is part of' to is_part_of (line 4)"]


def test_a_class_is_the_same_one_before_and_after_its_alias_is_declared(read):
    model, _ = read("""\
        L -- Order : in
        Special --|> L
        L : price : float
        class "Order line" as L {
          next : L
        }
        """)
    line = model.get_class_by_name("Order_line")

    assert {cls.name for cls in model.get_classes()} == {"Order_line", "Order", "Special"}
    assert {(attribute.name, attribute.type.name) for attribute in line.attributes} == {
        ("price", "float"), ("next", "Order_line")}
    assert {end.type.name for end in _ends(model, "in").values()} == {"Order_line", "Order"}
    assert [(g.general.name, g.specific.name) for g in model.generalizations] == [("Order_line", "Special")]


def test_a_dotted_line_with_a_diamond_is_no_dependency(read):
    model, messages = read("class A\nclass B\nA *.. B : holds")

    assert _ends(model, "holds")["A"].is_composite
    assert messages == []


def test_what_a_declaration_or_an_inheritance_says_beside_is_reported(read):
    _, messages = read("""\
        -class A
        package p {
          class B
        }
        package q {
          class B
        }
        A "1" <|-- B : kind
        """)

    assert "the visibility of classes was left out: - of A (line 2)" in messages
    assert "declared in several packages, read as one class: B (line 7)" in messages
    assert 'the text at an inheritance was left out: "1" kind (line 9)' in messages


def test_a_long_run_of_blanks_takes_no_time():
    """In a process of its own: without the fix it takes minutes."""
    script = """if True:
        from besser.BUML.notations.structuralPlantUML.normalizer import normalize
        normalize("@startuml\\nA " + " " * 5000 + "-- " + " " * 5000 + "!\\n@enduml\\n")"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)


def test_an_association_class(read):
    model, _ = read("class A\nclass B\nclass Link {\n  since : date\n}\nA -- B : links\n(A, B) .. Link")
    link = model.get_class_by_name("Link")

    assert isinstance(link, AssociationClass)
    assert link.association.name == "links"


def test_relationships_b_uml_does_not_have_are_said(read):
    model, messages = read("class A\nclass B\nenum E {\n  X\n}\nA o-- B : has\nA ..> B : uses\nA --> E\nA -[hidden]- B")

    assert [association.name for association in model.associations] == ["has"]
    assert messages == [
        "aggregations were read as plain associations: A and B (line 7)",
        "dependencies were left out: A to B (line 8)",
        "only about how the diagram is drawn, left out: a hidden line (line 10)",
        "relationships with an enumeration were left out (an attribute of that type says it): A and E (line 9)",
    ]


def test_enumerations(read):
    model, messages = read("enum Empty {}\nenum Color {\n  RED,\n\n  date\n  BLUE = 3\n}")
    literals = {enum.name: {literal.name for literal in enum.literals} for enum in model.get_enumerations()}

    assert literals == {"Empty": set(), "Color": {"RED", "date", "BLUE"}}
    assert messages == ["the values of enumeration literals were left out: Color.BLUE (line 7)"]


def test_the_name_after_startuml_names_the_model(read):
    assert read("class A", "@startuml Shop")[0].name == "Shop"
    assert read("class A")[0].name == "DomainModel"
    model, messages = read("class A", "@startuml my shop")
    assert model.name == "DomainModel"
    assert messages == ["not a name a model can have, left out: 'my shop' (line 1)"]


def test_a_file_that_is_included_is_not_read_and_said_so(read):
    assert read("!include other.puml\nclass A")[1] == [
        "not read, what these files declare is not in the model: '!include other.puml' (line 2)"]


@pytest.mark.parametrize("body, message", [
    ("class A\nclass {{{ nope", "line 3, column 7: "),
    ("class A {\n  x : int\n  foo bar baz\n}", "line 4, column 7: 'foo bar baz' is not read ("),
    ("class A\n\n' comment\nfoo bar", "line 5, column 5: 'foo bar' is not read ("),
    ("class A\nA }|--{| B", "line 3, column 4: 'A }|--{| B' is not read ("),
    ("class A {\n  x : UUID\n}", "line 3: the type 'UUID' of 'A.x' is neither a primitive type nor"),
    ("class A {\n  x : Map<str>\n}", "line 3: the type 'Map<str>' of 'A.x' is not read"),
    ("class A {\n  f() : Missing\n}", "line 3: the type 'Missing' of 'A.f'"),
    ("class A {\n  f(a b c)\n}", "line 3: the parameter 'a b c' of 'A.f' is not read"),
    ("class A {\n  x : int\n  x : str\n}", "line 4: "),
    ('class A\nA "lots of" -- A', 'line 3: the end "lots of" is not read'),
    ('class A\nA "0" -- A', "line 3: Invalid max multiplicity"),
    ("class A {\n  x : int", "line 2: 'A' is not closed: '}' is missing"),
    ("package P {\n  class A", "line 2: this '{' is not closed: '}' is missing"),
    ("class A\nnote left of A\n  text", "line 3: this note is not closed"),
    ("class A\n/' text", "line 3: this comment is not closed"),
    ("!define X class\nclass A", "line 2: PlantUML's preprocessor is not supported"),
    ("class A\nenum A {\n}", "line 3: 'A' is declared as a class and as an enumeration"),
    ('class "A b"\nclass "A+b"', 'line 3: the classes "A b" and "A+b" would both be named A_b'),
    ("class A\nenum int {\n  X\n}", "line 3: 'int' is the name of a primitive type"),
    ("class A\nclass str", "line 3: 'str' is the name of a primitive type"),
    ("enum E {\n}\nclass A\nA -- A : x\n(A, A) .. E", "line 6: 'E' is an enumeration"),
    ("class A\nclass B\n(A, B) .. C", "line 4: the association class 'C' needs one association between 'A' and 'B'"),
])
def test_what_is_not_read_is_an_error_with_its_line(read, body, message):
    with pytest.raises(PlantUMLError) as error:
        read(body)

    assert str(error.value).startswith(message)


@pytest.mark.parametrize("text, message", [
    ("class A\n", "line 1: no diagram found"), ("@startuml\nclass A\n", "line 3: the diagram is not closed"),
    ("@startuml\nclass A {\n  a b c\n", r"^line 3, column 5: 'a b c' is not read \([^;]*\)$"),
])
def test_a_file_without_a_whole_diagram(tmp_path, text, message):
    path = tmp_path / "model.puml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(PlantUMLError, match=message):
        read_plantuml(str(path))


def test_a_file_of_another_encoding_is_refused(tmp_path):
    path = tmp_path / "model.puml"
    path.write_text("@startuml\nclass A\n@enduml\n", encoding="utf-16")

    with pytest.raises(PlantUMLError, match="the file is not UTF-8 text"):
        read_plantuml(str(path))


def test_a_second_diagram_of_the_file_is_said_to_be_left_out(tmp_path):
    path = tmp_path / "model.puml"
    path.write_text("\ufeff@startuml\r\nclass A\r\n@enduml\r\n@startuml\r\nclass B\r\n@enduml\r\n", encoding="utf-8")
    model, messages = read_plantuml(str(path))

    assert [cls.name for cls in model.get_classes()] == ["A"]
    assert messages == ["only the first diagram of the file was read, left out: the diagram (line 4)"]


def test_the_library_function_warns(tmp_path):
    path = tmp_path / "model.puml"
    path.write_text("@startuml\nclass A\nclass B\nA -- B\n@enduml\n", encoding="utf-8")

    with pytest.warns(UserWarning, match=r"associations without a name were named: A_B \(line 4\)"):
        plantuml_to_buml(str(path))


def test_a_lenient_reading_leaves_out_only_what_cannot_be_read(tmp_path):
    text = """\
@startuml
class com.shop.Order {
  total : float
}
class Book {
  title : str
  first name : str
  id : UUID
  prices : Map<str, float>
  void open() {
    return;
  }
  title : int
}
class int {
  x : int
}
class Author
Author =( Book : signs
Author -- Book : writes
(Author, Book) .. Missing
some words here
enum Empty {}}
@enduml
"""
    model, messages = read_plantuml_leniently(text)

    assert {cls.name for cls in model.get_classes()} == {"Book", "Author", "Missing"}
    assert [(attribute.name, attribute.type.name) for attribute in model.get_class_by_name("Book").attributes] == [
        ("title", "str")]
    assert [method.name for method in model.get_class_by_name("Book").methods] == ["open"]
    assert [association.name for association in model.associations] == ["writes"]
    left_out = [message for message in messages if message.startswith("left out, ")]
    assert [int(message.split()[3].rstrip(":,")) for message in left_out] == [2, 7, 8, 9, 13, 15, 19, 22, 23]
    assert left_out[0] == "left out, line 2: 'class com.shop.Order {' is not read (with its block, up to line 4)"
    path = tmp_path / "model.puml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(PlantUMLError):  # a file of the user's own
        read_plantuml(str(path))


@pytest.mark.parametrize("unread", [
    "enum Genre {}}\n  NOVEL\n}", "}", "class a.B { ' the book\n  name : str\n}", "class a.B { // the book\n  name : str\n}",
    "class a.B\n{\n  name : str\n}", "enum E {\n  X\n)",
])
def test_what_follows_a_line_left_out_is_read(unread):
    model, _ = read_plantuml_leniently(
        f"@startuml\nclass A\n{unread}\nclass C {{\n  name : str\n}}\nclass D {{\n  size : int\n}}\nC -- D : has\n@enduml")

    assert {cls.name: [attribute.name for attribute in cls.attributes] for cls in model.get_classes()} == {
        "A": [], "C": ["name"], "D": ["size"]}
    assert [association.name for association in model.associations] == ["has"]


@pytest.mark.parametrize("label, expected", [
    ("many 0..*", (0, 9999)), ("0...*", (0, 9999)), ("1 ... *", (1, 9999)), ("has 0…5 items", (0, 5)), ("(1..*)", (1, 9999)),
    ("1 0..*", (1, 1)), ("0-*", (0, 9999)),
])
def test_a_loose_multiplicity_keeps_its_association_and_is_reported(read, label, expected):
    diagram = f'class A\nclass B\nA "1" -- "{label}" B : has'
    model, messages = read_plantuml_leniently(f"@startuml\n{diagram}\n@enduml")

    end = next(end for association in model.associations for end in association.ends if end.type.name == "B")
    assert (end.multiplicity.min, end.multiplicity.max) == expected
    assert f'only the multiplicity of these ends was read: "{label}" (line 4)' in messages
    if label != "1 ... *":  # read as 1 and other words
        with pytest.raises(PlantUMLError):  # a file of the user's own
            read(diagram)


@pytest.mark.parametrize("label", ["one or more", "5..2", "*..1", "1..2..3", "0"])
def test_a_label_that_says_no_multiplicity_keeps_its_association_and_is_reported(label):
    model, messages = read_plantuml_leniently(f'@startuml\nclass A\nclass B\nA "1" -- "{label}" B : has\n@enduml')

    assert [association.name for association in model.associations] == ["has"]
    assert f'the labels of these ends were not read: "{label}" (line 4)' in messages


@pytest.mark.parametrize("text, message", [
    ("no diagram", "line 1: no diagram found"),
    ("@startuml\nclass a.B {\n  x : int\n}\nfoo bar\n@enduml", "line 2: 'class a.B {' is not read (with its block, up to line 4); line 5: 'foo bar' is not read"),
])
def test_a_lenient_reading_of_nothing_is_an_error(text, message):
    with pytest.raises(PlantUMLError) as error:
        read_plantuml_leniently(text)

    assert str(error.value).startswith(message)


def test_an_unknown_type_is_text_for_the_reader_that_asks_for_it():
    text = "@startuml\nclass Book {\n title: str\n id: UUID\n}\n@enduml"

    model, messages = read_plantuml_leniently(text, unknown_types_as_text=True)

    assert {attribute.name: attribute.type.name for attribute in model.get_class_by_name("Book").attributes} == {
        "title": "str", "id": "str"}
    assert messages == ["the type 'UUID' of Book.id is not in the diagram, read as text (line 4)"]
