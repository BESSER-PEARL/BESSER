"""What a user types for an attribute, a method or a multiplicity is read whole, or refused with what to write."""

import random

import pytest

from besser.BUML.metamodel.structural import (
    BooleanType, Class, DateType, DomainModel, FloatType, IntegerType, Property,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.class_diagram_converter import (
    parse_buml_content,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.class_diagram_processor import (
    process_class_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.converters.parsers import (
    parse_attribute_text, parse_method, parse_multiplicity,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError

TYPES = {"Genre", "Book"}


def _diagram(attributes=(), methods=(), multiplicity="1"):
    def node(node_id, name, **data):
        return {"id": node_id, "type": "class", "position": {"x": 0, "y": 0}, "data": {"name": name, **data}}
    genre = node("e1", "Genre", stereotype="enumeration", attributes=[{"id": "l1", "name": "SF"}])
    book = node("c1", "Book", attributes=list(attributes), methods=list(methods))
    edge = {"id": "r1", "source": "c1", "target": "c2", "type": "ClassBidirectional",
            "data": {"name": "writes", "sourceRole": "books", "targetRole": "author",
                     "sourceMultiplicity": "*", "targetMultiplicity": multiplicity}}
    return {"title": "Library", "model": {"type": "ClassDiagram", "version": "4.0.0",
                                         "nodes": [genre, book, node("c2", "Author")], "edges": [edge]}}


def _attribute(row):
    model = process_class_diagram(_diagram([{"id": "a1", **row}]))
    return next(iter(model.get_class_by_name("Book").attributes))


@pytest.mark.parametrize("text, expected", [
    ("title", ("title", "str", "public")),
    ("- price : Decimal", ("price", "float", "private")),
    ("+ email: str [0..1]", ("email", "str", "public", {"is_optional": True})),
    ("int age", ("age", "int", "public")),
    ("- Genre kind [0..1]", ("kind", "Genre", "private", {"is_optional": True})),
    ("title [0..1]", ("title", "str", "public", {"is_optional": True})),
    ("email: String?", ("email", "str", "public", {"is_optional": True})),
    ("status: Genre = SF", ("status", "Genre", "public", {"default": "SF"})),
    ("url: str = 'http://a:b'", ("url", "str", "public", {"default": "http://a:b"})),
    ("/total: float", ("total", "float", "public", {"is_derived": True})),
    ("isbn: str {id, readOnly}", ("isbn", "str", "public", {"is_id": True, "is_read_only": True})),
    ("note: str = '{x}'", ("note", "str", "public", {"default": "{x}"})),
])
def test_an_attribute_in_uml_notation_is_read_whole(text, expected):
    name, type_name, visibility, flags = (*expected, {})[:4]
    read = parse_attribute_text(text, TYPES)
    assert (read.name, read.type, read.visibility) == (name, type_name, visibility)
    for field in ("is_optional", "is_derived", "is_id", "is_read_only", "default"):
        assert getattr(read, field) == flags.get(field, None if field == "default" else False), field


@pytest.mark.parametrize("text, message", [
    ("tags: str [0..*]", r"holds one value: write '\[0\.\.1\]'.*association"),
    ("tags: List<str>", "that of one value, not of a collection"),
    ("genre: genre", "did you mean 'Genre'"),
    ("total: flaot", "did you mean 'float'"),
    ("total:", "no type after it; write 'name: type'"),
    ("x: int {unique}", r"the modifiers of an attribute are \{id\} and \{readOnly\}"),
])
def test_an_attribute_that_cannot_be_read_says_what_to_write(text, message):
    with pytest.raises(ValueError, match=message):
        parse_attribute_text(text, TYPES)


@pytest.mark.parametrize("text, expected", [
    ("m(a: int = 1, b: str = 'x,y')", ("public", "m", [("a", "int", "1"), ("b", "str", "x,y")], None)),
    ("m(a: str = 'f(b')", ("public", "m", [("a", "str", "f(b")], None)),
    ("- m(b: Book) -> Integer", ("private", "m", [("b", "Book", None)], "int")),
    ("+ m(): void", ("public", "m", [], None)),
])
def test_a_method_signature_is_read_whole(text, expected):
    visibility, name, parameters, return_type = parse_method(text, type_lookup=dict.fromkeys(TYPES))
    assert (visibility, name, [(p["name"], p["type"], p.get("default")) for p in parameters], return_type) == expected


@pytest.mark.parametrize("text, message", [
    ("m(", r"no closing '\)': write 'name\(parameter: type\): type'"),
    ("m(a: Bok)", "Invalid type 'Bok' for the parameter 'a' of the method 'm': did you mean 'Book'"),
    ("m(): Unknown", "Invalid return type 'Unknown' for the method 'm'"),
    ("m() int", "Cannot read 'int' after the parameters"),
])
def test_a_method_that_cannot_be_read_says_what_to_write(text, message):
    with pytest.raises(ValueError, match=message):
        parse_method(text, type_lookup=dict.fromkeys(TYPES))


@pytest.mark.parametrize("text, expected", [
    ("n", (0, 9999)), ("0..n", (0, 9999)), (" 1 .. * ", (1, 9999)), ("[0..1]", (0, 1)), (3, (3, 3)),
])
def test_a_multiplicity_is_read_as_textbooks_write_it(text, expected):
    multiplicity = parse_multiplicity(text)
    assert (multiplicity.min, multiplicity.max) == expected


@pytest.mark.parametrize("type_name, expected", [
    ("String", "str"), (" int ", "int"), ("Integer", "int"), ("double", "float"), ("DateTime", "datetime"),
    ("Genre", "Genre"),
])
def test_the_type_of_a_row_is_read_by_its_usual_names(type_name, expected):
    assert _attribute({"name": "x", "attributeType": type_name}).type.name == expected


def test_a_row_whose_name_holds_the_whole_text_keeps_every_part():
    attribute = _attribute({"name": "- price: float [0..1] = 2.5"})
    assert (attribute.name, attribute.type.name, attribute.visibility, attribute.is_optional,
            attribute.default_value) == ("price", "float", "private", True, "2.5")


@pytest.mark.parametrize("diagram, ids", [
    (_diagram([{"id": "a1", "name": "x: Unknown"}]), ("a1", "c1")),
    (_diagram(methods=[{"id": "m1", "name": "m("}]), ("m1", "c1")),
    (_diagram(methods=[{"id": "m1", "name": "m", "parameters": [{"name": "p", "parameterType": "Nope"}]}]), ("m1", "c1")),
    (_diagram(multiplicity="many"), ("r1",)),
])
def test_an_error_names_the_element_it_is_about(diagram, ids):
    with pytest.raises((ValueError, ConversionError)) as raised:
        process_class_diagram(diagram)
    assert raised.value.element_ids == ids


@pytest.mark.parametrize("type_, default, expected", [
    (IntegerType, "abc", "a whole number (for example 5)"), (FloatType, "3,5", "a number (for example 2.5)"),
    (BooleanType, "maybe", "true or false"), (DateType, "01/02/2020", "a date (for example 2026-01-31)"),
])
def test_a_default_that_is_no_value_of_its_type_is_reported(type_, default, expected):
    def issues(value):
        model = DomainModel("Library", types={Class("Book", {Property("x", type_, default_value=value)})})
        result = model.validate(raise_exception=False)
        return [str(issue) for issue in result["errors"] + result["warnings"] if "default" in str(issue)]

    assert issues(default) == [f"Attribute 'x' of class 'Book' has the default '{default}', which is not {expected}."]
    assert issues({"int": "5", "float": "2.5", "bool": "yes", "date": "2026-01-31"}[type_.name]) == []


def test_random_attributes_and_methods_survive_their_uml_notation():
    rng = random.Random(7)
    signs = {"public": "+", "private": "-", "protected": "#", "package": "~"}
    texts = ["open", "a, b", "a=b", "http://x:1", "f(x", "{y}", "[z", "it is"]
    for _ in range(500):
        visibility, type_name = rng.choice(sorted(signs)), rng.choice(["str", "int", "Genre", "date", "Book"])
        optional, derived, id_, read_only = (rng.random() < 0.3 for _ in range(4))
        default = rng.choice([None, *texts])
        words = ", ".join(word for word, given in (("id", id_), ("readOnly", read_only)) if given)
        text = (f"{signs[visibility]} {'/' * derived}x: {type_name}{' [0..1]' * optional}"
                + (f" = '{default}'" if default else "") + (f" {{{words}}}" if words else ""))
        read = parse_attribute_text(text, TYPES)
        assert (read.name, read.type, read.visibility, read.is_optional, read.is_derived, read.is_id,
                read.is_read_only, read.default) == (
                    "x", type_name, visibility, optional, derived, id_, read_only, default), text

        parameters = [(f"p{i}", rng.choice(["str", "int", "Book"]), rng.choice([None, *texts]))
                      for i in range(rng.randint(0, 4))]
        text = (f"{signs[visibility]} m(" + ", ".join(
            f"{name}: {kind}" + (f" = '{value}'" if value else "") for name, kind, value in parameters)
            + f"): {type_name}")
        read_visibility, name, read_parameters, return_type = parse_method(text, type_lookup=dict.fromkeys(TYPES))
        assert (read_visibility, name, return_type) == (visibility, "m", type_name)
        assert [(p["name"], p["type"], p.get("default")) for p in read_parameters] == parameters, text


def test_a_return_type_that_does_not_exist_is_left_out_and_said():
    model = process_class_diagram(_diagram(methods=[{"id": "m1", "name": "best", "returnType": "Bok"}]))
    method, = model.get_class_by_name("Book").methods
    assert method.type is None
    warning, = model.ocl_warnings
    assert "The return type of method 'Book.best' is left out: Unknown type 'Bok'" in warning
    assert warning.element_ids == ("m1", "c1")


def test_reading_a_file_says_which_attributes_hold_several_values():
    warnings = []
    parse_buml_content("tags: Property = Property(name='tags', type=StringType, multiplicity=Multiplicity(0, '*'))\n"
                       "Book: Class = Class(name='Book', attributes={tags})\n", warnings)
    assert any("Book.tags holds several" in warning and "association" in warning for warning in warnings)


@pytest.mark.parametrize("text, expected", [
    ("int size()", ("size", [], "int")),
    ("+ void add(Genre genre, int copies = 1)", ("add", [("genre", "Genre", None), ("copies", "int", "1")], None)),
    ("find(title)", ("find", [("title", "any", None)], None)),
])
def test_a_type_written_before_the_name_is_read(text, expected):
    _, name, parameters, return_type = parse_method(text, type_lookup={"Genre": None})
    assert (name, [(p["name"], p["type"], p.get("default")) for p in parameters], return_type) == expected


@pytest.mark.parametrize("text, kept", [
    ("self.price > 0", []),
    ("self.price > 0\ncontext Book inv cheap: self.price < 9", ["cheap"]),
])
def test_a_rule_without_a_header_is_reported_with_the_header_to_write(text, kept):
    diagram = _diagram([{"id": "a1", "name": "price: float"}])
    diagram["model"]["nodes"].append(
        {"id": "ocl", "type": "ClassOCLConstraint", "position": {"x": 0, "y": 0}, "data": {"constraint": text}})
    model = process_class_diagram(diagram)
    assert [rule.name for rule in model.constraints] == kept
    warning, = model.ocl_warnings
    assert "'self.price > 0'" in warning and "'context Book inv" in warning


@pytest.mark.parametrize("text", ["first name", "first name: str"])
def test_an_attribute_name_of_two_words_still_opens_and_is_said(text):
    model = process_class_diagram(_diagram([{"id": "a1", "name": text}]))
    assert [a.name for a in model.get_class_by_name("Book").attributes] == ["name"]
    warning, = model.ocl_warnings
    assert "is read as 'name'" in warning and "write 'first_name'" in warning


@pytest.mark.parametrize("name, slips", [("SF", 1), ("forthcoming", 0)])
def test_a_rule_with_a_name_the_model_lacks_is_kept_and_a_slip_is_said(name, slips):
    """The rules of an imported knowledge graph name its individuals like this: those are no slips."""
    diagram = _diagram([{"id": "a1", "name": "genre: Genre"}])
    diagram["model"]["nodes"].append({"id": "ocl", "type": "ClassOCLConstraint", "position": {"x": 0, "y": 0},
                                      "data": {"constraint": f"context Book inv kind: self.genre = {name}"}})
    model = process_class_diagram(diagram)
    assert [rule.name for rule in model.constraints] == ["kind"]
    assert len(model.ocl_warnings) == slips
    assert all("Unknown name 'SF'" in warning and "Did you mean 'Genre::SF'?" in warning
               for warning in model.ocl_warnings)
