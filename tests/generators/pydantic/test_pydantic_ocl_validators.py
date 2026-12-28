"""
Tests for the OCL -> Pydantic validator emission of the Pydantic generator.

These tests cover the translation rules implemented in
``besser/generators/pydantic_classes/ocl_utils.py`` and the corresponding
template branches:

* ``matches('<regex>')`` becomes a ``re.fullmatch`` call (OCL ``matches`` is not a
  Python string method, so emitting it verbatim produced non-working code);
* error messages are emitted through ``repr()`` so a regex containing quotes or
  backslashes can never break the generated file's syntax;
* constraints over two or more properties of the same class become a
  ``@model_validator(mode='after')`` instead of being dropped;
* constraints over collections/relationships leave a TODO comment behind
  instead of being dropped silently or emitting broken code;
* whatever happens, the generated ``pydantic_classes.py`` compiles.
"""

import datetime
import importlib.util
import os
import py_compile
import sys
import uuid

import pytest
from pydantic import ValidationError

from besser.BUML.metamodel.structural import (
    Class, Constraint, DomainModel, Property,
    BinaryAssociation, Multiplicity,
    DateType, FloatType, IntegerType, StringType,
)
from besser.generators.pydantic_classes import PydanticGenerator
from besser.generators.pydantic_classes.ocl_utils import (
    build_constraints_map, get_constraints_for_class, parse_ocl_constraint,
)


# ============================================================================
# Helpers and fixtures
# ============================================================================

def make_constraint(context_class, expression, name="constraint"):
    """Build an OCL Constraint bound to ``context_class``."""
    return Constraint(
        name=name,
        context=context_class,
        expression=expression,
        language="OCL",
    )


def parse_single(domain_model, context_class, expression, name="constraint"):
    """Parse one OCL expression and return the resulting validator descriptor."""
    constraint = make_constraint(context_class, expression, name)
    domain_model.constraints = {constraint}
    return parse_ocl_constraint(constraint, domain_model)


def generate(domain_model, output_dir, backend=True):
    """Run the Pydantic generator and return (path, source)."""
    PydanticGenerator(
        model=domain_model, backend=backend, output_dir=str(output_dir)
    ).generate()
    path = os.path.join(str(output_dir), "pydantic_classes.py")
    with open(path, "r", encoding="utf-8") as handle:
        return path, handle.read()


def load_generated(path):
    """Import the generated module so its validators can be exercised."""
    module_name = f"pydantic_classes_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(module_name, None)
    return module


@pytest.fixture
def booking_class():
    """A Booking class with two date attributes, for multi-property constraints."""
    return Class(name="Booking", attributes={
        Property(name="check_in", type=DateType),
        Property(name="check_out", type=DateType),
        Property(name="nights", type=IntegerType),
    })


@pytest.fixture
def room_class():
    """A Room class, used as the far end of a Booking association."""
    return Class(name="Room", attributes={
        Property(name="number", type=IntegerType),
        Property(name="max_people", type=IntegerType),
    })


@pytest.fixture
def booking_model(booking_class, room_class):
    """A Booking/Room model with a 1:N association (booking -> rooms)."""
    association = BinaryAssociation(
        name="booking_room",
        ends={
            Property(name="booking", type=booking_class, multiplicity=Multiplicity(1, 1)),
            Property(name="rooms", type=room_class, multiplicity=Multiplicity(0, 9999)),
        }
    )
    return DomainModel(
        name="BookingModel",
        types={booking_class, room_class},
        associations={association},
    )


# ============================================================================
# matches() translation
# ============================================================================

class TestMatchesTranslation:
    """``self.<prop>.matches('<regex>')`` must become a real Python expression."""

    def test_matches_becomes_re_fullmatch(self, player_class, player_team_domain_model):
        result = parse_single(
            player_team_domain_model, player_class,
            "context Player inv ValidName: self.name.matches('^[A-Z][a-z]+$')",
            name="ValidName",
        )

        assert result is not None
        assert not result.get('skipped')
        assert result['property'] == 'name'
        assert result['python_expression'] == "re.fullmatch(r'^[A-Z][a-z]+$', v) is not None"
        assert result['uses_re'] is True
        # The OCL operation must not leak into the generated Python.
        assert '.matches(' not in result['python_expression']

    def test_ocl_backslash_escapes_are_resolved(self, player_class, player_team_domain_model):
        """``\\\\.`` in an OCL string literal is a single backslash in the regex."""
        result = parse_single(
            player_team_domain_model, player_class,
            r"context Player inv ValidEmail: self.name.matches('^[a-z]+@[a-z]+\\.[a-z]{2,}$')",
            name="ValidEmail",
        )

        assert result['python_expression'] == (
            r"re.fullmatch(r'^[a-z]+@[a-z]+\.[a-z]{2,}$', v) is not None"
        )

    def test_matches_message_is_readable(self, player_class, player_team_domain_model):
        result = parse_single(
            player_team_domain_model, player_class,
            "context Player inv ValidName: self.name.matches('^[A-Z][a-z]+$')",
            name="ValidName",
        )

        assert result['message'] == "name must match '^[A-Z][a-z]+$'"
        # message_repr must evaluate back to the message, unchanged.
        assert eval(result['message_repr']) == result['message']  # noqa: S307

    @pytest.mark.parametrize("regex,valid_name,invalid_names", [
        (r"^[A-Z][a-z]+$", "Alice", ["alice1", "Alice\n", "Alice\r\n"]),
        (r"[A-Z][a-z]+", "Alice", ["Alice123", "Alice\n", "!Alice"]),
        (r"^\+?[0-9]{7,15}$", "+123456789", ["+123456789\n", "+123456789\r\n", "+123456789x"]),
        (r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$", "a@b.com", ["a@b.com\n", "a@b.com\r\n", "a@b.com "]),
    ])
    def test_generated_regex_validator_works(
        self, player_class, player_team_domain_model, tmpdir, regex, valid_name, invalid_names,
    ):
        player_team_domain_model.constraints = {
            make_constraint(
                player_class,
                f"context Player inv ValidName: self.name.matches('{regex}')",
                name="ValidName",
            )
        }
        path, source = generate(player_team_domain_model, tmpdir.mkdir("output"))

        assert source.startswith("import re\n")
        py_compile.compile(path, doraise=True)

        module = load_generated(path)
        player_create = module.PlayerCreate

        valid = player_create(age=30, name=valid_name, salary=1.0, active=True, jerseyNumber=7)
        assert valid.name == valid_name

        for invalid_name in invalid_names:
            with pytest.raises(ValidationError):
                player_create(age=30, name=invalid_name, salary=1.0, active=True, jerseyNumber=7)

    def test_no_re_import_when_unused(self, player_class, player_team_domain_model, tmpdir):
        player_team_domain_model.constraints = {
            make_constraint(
                player_class, "context Player inv MinAge: self.age > 10", name="MinAge"
            )
        }
        _, source = generate(player_team_domain_model, tmpdir.mkdir("output"))

        assert "import re" not in source
        assert "model_validator" not in source


# ============================================================================
# Message quoting
# ============================================================================

class TestMessageQuoting:
    """Messages are emitted as Python literals, never interpolated into quotes."""

    def test_regex_with_single_quote_does_not_break_the_file(
        self, player_class, player_team_domain_model, tmpdir
    ):
        # An OCL string literal escapes an inner quote as \' ; the regex allows
        # apostrophes in names ("O'Brien").
        expression = (
            r"context Player inv NameWithApostrophe: self.name.matches('^[A-Za-z\']+$')"
        )
        result = parse_single(
            player_team_domain_model, player_class, expression, name="NameWithApostrophe"
        )

        assert result['python_expression'] == "re.fullmatch(r\"^[A-Za-z']+$\", v) is not None"
        assert result['message'] == "name must match '^[A-Za-z']+$'"
        assert eval(result['message_repr']) == result['message']  # noqa: S307

        player_team_domain_model.constraints = {
            make_constraint(player_class, expression, name="NameWithApostrophe")
        }
        path, source = generate(player_team_domain_model, tmpdir.mkdir("output"))

        py_compile.compile(path, doraise=True)
        assert "raise ValueError(\"Constraint 'NameWithApostrophe' violated: name must match '^[A-Za-z']+$'\")" in source

        module = load_generated(path)
        player_create = module.PlayerCreate
        assert player_create(
            age=30, name="O'Brien", salary=1.0, active=True, jerseyNumber=7
        ).name == "O'Brien"
        with pytest.raises(Exception):
            player_create(age=30, name="O Brien 3", salary=1.0, active=True, jerseyNumber=7)

    def test_simple_operator_message_is_a_literal(self, player_class, player_team_domain_model, tmpdir):
        player_team_domain_model.constraints = {
            make_constraint(
                player_class, "context Player inv MinAge: self.age > 10", name="MinAge"
            )
        }
        path, source = generate(player_team_domain_model, tmpdir.mkdir("output"))

        py_compile.compile(path, doraise=True)
        assert "raise ValueError('age must be > 10')" in source

    def test_string_value_with_quote_is_escaped(self, player_class, player_team_domain_model, tmpdir):
        player_team_domain_model.constraints = {
            make_constraint(
                player_class,
                r"context Player inv NotUnknown: self.name <> 'O\'Brien'",
                name="NotUnknown",
            )
        }
        path, _ = generate(player_team_domain_model, tmpdir.mkdir("output"))
        py_compile.compile(path, doraise=True)


# ============================================================================
# Model-level (multi-property) validators
# ============================================================================

class TestModelValidator:
    """Constraints over 2+ properties become model validators, not dropped."""

    def test_two_properties_produce_a_model_expression(self, booking_class, booking_model):
        result = parse_single(
            booking_model, booking_class,
            "context Booking inv CheckInBeforeCheckOut: self.check_in <= self.check_out",
            name="CheckInBeforeCheckOut",
        )

        assert result is not None
        assert not result.get('skipped')
        assert result['model_expression'] == "self.check_in <= self.check_out"
        assert result['validator_name'] == "CheckInBeforeCheckOut"
        assert result['properties'] == ['check_in', 'check_out']
        assert eval(result['message_repr']) == result['message']  # noqa: S307

    def test_ocl_equality_operators_are_translated(self, booking_class, booking_model):
        result = parse_single(
            booking_model, booking_class,
            "context Booking inv Differ: self.check_in <> self.check_out",
            name="Differ",
        )
        assert result['model_expression'] == "self.check_in != self.check_out"

        result = parse_single(
            booking_model, booking_class,
            "context Booking inv Same: self.check_in = self.check_out",
            name="Same",
        )
        assert result['model_expression'] == "self.check_in == self.check_out"

    def test_generated_model_validator_enforces_the_constraint(
        self, booking_class, booking_model, tmpdir
    ):
        booking_model.constraints = {
            make_constraint(
                booking_class,
                "context Booking inv CheckInBeforeCheckOut: self.check_in <= self.check_out",
                name="CheckInBeforeCheckOut",
            )
        }
        path, source = generate(booking_model, tmpdir.mkdir("output"))

        py_compile.compile(path, doraise=True)
        assert "from pydantic import BaseModel, field_validator, model_validator" in source
        assert "@model_validator(mode='after')" in source
        assert "def validate_CheckInBeforeCheckOut(self):" in source
        assert "if not (self.check_in <= self.check_out):" in source

        module = load_generated(path)
        booking_create = module.BookingCreate

        valid = booking_create(
            check_in=datetime.date(2025, 5, 1),
            check_out=datetime.date(2025, 5, 10),
            nights=9,
        )
        assert valid.check_in < valid.check_out

        with pytest.raises(Exception):
            booking_create(
                check_in=datetime.date(2025, 5, 10),
                check_out=datetime.date(2025, 5, 1),
                nights=9,
            )

    def test_constraint_name_becomes_a_valid_identifier(self, booking_class, booking_model, tmpdir):
        booking_model.constraints = {
            make_constraint(
                booking_class,
                "context Booking inv CheckRange: self.check_in <= self.check_out",
                name="Booking.check_range",
            )
        }
        constraints = build_constraints_map(
            booking_model, include_model_level=True
        )["Booking"]
        assert constraints[0]['validator_name'] == "Booking_check_range"

        path, source = generate(booking_model, tmpdir.mkdir("output"))
        py_compile.compile(path, doraise=True)
        assert "def validate_Booking_check_range(self):" in source

    def test_duplicate_constraint_names_get_unique_validators(self, booking_class, booking_model):
        # The DomainModel setter rejects duplicate names, so exercise the
        # de-duplication of get_constraints_for_class on a raw constraint set.
        constraints = {
            make_constraint(
                booking_class,
                "context Booking inv Range: self.check_in <= self.check_out",
                name="Range",
            ),
            make_constraint(
                booking_class,
                "context Booking inv Range: self.check_in <> self.check_out",
                name="Range",
            ),
        }
        parsed = get_constraints_for_class(
            constraints, "Booking", booking_model, include_model_level=True
        )
        names = [c['validator_name'] for c in parsed if 'validator_name' in c]

        assert len(names) == 2
        assert len(names) == len(set(names))


# ============================================================================
# Skipped (untranslatable) constraints
# ============================================================================

class TestSkippedConstraints:
    """Collection/relationship constraints leave a trace instead of vanishing."""

    @pytest.mark.parametrize("expression", [
        "context Booking inv Capacity: self.rooms->size() <= 5",
        "context Booking inv Capacity: self.rooms->collect(r | r.max_people)->sum() > 0",
        "context Booking inv Capacity: self.rooms->forAll(r | r.max_people > 0)",
        "context Booking inv Capacity: self.rooms->isEmpty()",
    ], ids=["size", "collect-sum", "forAll", "isEmpty"])
    def test_collection_constraints_are_marked_skipped(
        self, booking_class, booking_model, expression
    ):
        result = parse_single(booking_model, booking_class, expression, name="Capacity")
        assert result == {'skipped': True, 'constraint_name': 'Capacity'} or result['skipped'] is True

    def test_skip_emits_a_note_comment(self, booking_class, booking_model, tmpdir):
        booking_model.constraints = {
            make_constraint(
                booking_class,
                "context Booking inv NumberOfGuestsDoesNotExceedRoomCapacity: "
                "self.nights->size() <= self.rooms->collect(r | r.max_people)->sum()",
                name="NumberOfGuestsDoesNotExceedRoomCapacity",
            )
        }
        path, source = generate(booking_model, tmpdir.mkdir("output"))

        py_compile.compile(path, doraise=True)
        assert "# TODO: OCL constraint 'NumberOfGuestsDoesNotExceedRoomCapacity' is NOT enforced in this file." in source
        assert "not transpilable" in source
        assert "router handler" in source
        # Nothing was emitted that could reference the collection at runtime;
        # the only "->" left is the verbatim OCL inside the comment.
        for line in source.splitlines():
            if "->" in line:
                assert line.lstrip().startswith("#"), line
        assert "field_validator('nights')" not in source

    def test_map_defaults_to_field_validators_only(self, booking_class, booking_model):
        """Callers that only render per-field validators (Django) opt out by default."""
        booking_model.constraints = {
            make_constraint(
                booking_class,
                "context Booking inv Range: self.check_in <= self.check_out",
                name="Range",
            ),
            make_constraint(
                booking_class,
                "context Booking inv Capacity: self.rooms->size() <= 5",
                name="Capacity",
            ),
            make_constraint(
                booking_class,
                "context Booking inv MinNights: self.nights >= 1",
                name="MinNights",
            ),
        }

        default_map = build_constraints_map(booking_model)
        assert [c['constraint_name'] for c in default_map["Booking"]] == ["MinNights"]

        full_map = build_constraints_map(
            booking_model, include_model_level=True, include_skipped=True
        )
        assert [c['constraint_name'] for c in full_map["Booking"]] == [
            "Capacity", "MinNights", "Range"
        ]

    def test_untranslatable_expression_is_skipped_not_broken(
        self, player_class, player_team_domain_model
    ):
        result = parse_single(
            player_team_domain_model, player_class,
            "context Player inv Weird: self.name.toUpper() = 'A'",
            name="Weird",
        )
        assert result['skipped'] is True

    def test_unknown_free_variable_is_skipped(self, player_class, player_team_domain_model):
        result = parse_single(
            player_team_domain_model, player_class,
            "context Player inv Limit: self.age > MAX_AGE",
            name="Limit",
        )
        assert result['skipped'] is True


# ============================================================================
# The generated file always compiles
# ============================================================================

class TestGeneratedFileAlwaysCompiles:
    """Every emitted expression is compile-checked before it reaches the template."""

    def test_all_four_constraint_shapes_in_one_model(self, booking_class, room_class, booking_model, tmpdir):
        booking_model.constraints = {
            make_constraint(
                booking_class,
                "context Booking inv CheckInBeforeCheckOut: self.check_in <= self.check_out",
                name="CheckInBeforeCheckOut",
            ),
            make_constraint(
                booking_class,
                "context Booking inv MinNights: self.nights >= 1",
                name="MinNights",
            ),
            make_constraint(
                booking_class,
                "context Booking inv Capacity: self.rooms->collect(r | r.max_people)->sum() > 0",
                name="Capacity",
            ),
            make_constraint(
                room_class,
                r"context Room inv ValidNumber: self.number.matches('^[0-9]{1,4}$')",
                name="ValidNumber",
            ),
        }
        path, source = generate(booking_model, tmpdir.mkdir("output"))

        py_compile.compile(path, doraise=True)
        assert "@model_validator(mode='after')" in source
        assert "re.fullmatch(r'^[0-9]{1,4}$', v) is not None" in source
        assert "if not (v >= 1):" in source
        assert "# TODO: OCL constraint 'Capacity' is NOT enforced in this file." in source

    @pytest.mark.parametrize("expression", [
        "context Player inv A: self.name.matches('it''s broken')",
        "context Player inv B: self.age > (10",
        "context Player inv C: self.age ??? 10",
        "context Player inv D: self.name.matches('\\\\')",
        "context Player inv E: self.age > 10 and",
    ], ids=["unbalanced-quotes", "unbalanced-paren", "garbage-operator",
            "trailing-backslash-regex", "dangling-and"])
    def test_malformed_expressions_never_emit_broken_code(
        self, player_class, player_team_domain_model, expression, tmpdir
    ):
        player_team_domain_model.constraints = {
            make_constraint(player_class, expression, name="Malformed")
        }
        path, _ = generate(player_team_domain_model, tmpdir.mkdir("output"))
        py_compile.compile(path, doraise=True)


# ============================================================================
# Value ranges of int and float attributes (min_value / max_value)
# ============================================================================

@pytest.fixture
def ranged_model():
    person = Class(name="Person", attributes={
        Property(name="age", type=IntegerType, min_value=0, max_value=130),
        Property(name="level", type=IntegerType, min_value=-5),
        Property(name="ratio", type=FloatType, max_value=1.5),
        Property(name="shoe", type=IntegerType),
    })
    return DomainModel(name="People", types={person})


class TestValueRanges:
    def test_ranges_are_in_the_constraints_map(self, ranged_model):
        constraints = build_constraints_map(ranged_model)["Person"]
        expressions = {c["property"]: c.get("python_expression") or f"v {c['python_operator']} {c['value_repr']}"
                       for c in constraints}
        assert expressions == {
            "age": "v >= 0 and v <= 130",
            "level": "v >= -5",
            "ratio": "v <= 1.5",
        }

    def test_model_without_ranges_or_constraints_has_an_empty_map(self):
        model = DomainModel(name="M", types={Class(name="C", attributes={Property(name="n", type=IntegerType)})})
        assert build_constraints_map(model) == {}

    def test_ranges_are_validated_by_the_generated_schemas(self, ranged_model, tmpdir):
        path, source = generate(ranged_model, tmpdir.mkdir("output"))
        py_compile.compile(path, doraise=True)
        module = load_generated(path)
        ok = {"age": 30, "level": -5, "ratio": 1.5, "shoe": 40}
        module.PersonCreate(**ok)
        module.PersonCreate(**{**ok, "age": 0})
        module.PersonCreate(**{**ok, "age": 130})
        for bad in ({"age": -1}, {"age": 131}, {"level": -6}, {"ratio": 1.6}):
            with pytest.raises(ValidationError):
                module.PersonCreate(**{**ok, **bad})

    def test_ranges_and_written_invariants_both_apply(self, ranged_model, tmpdir):
        person = ranged_model.get_class_by_name("Person")
        ranged_model.constraints = {make_constraint(person, "context Person inv: self.shoe > 10", name="shoe")}
        path, _ = generate(ranged_model, tmpdir.mkdir("output"))
        module = load_generated(path)
        ok = {"age": 30, "level": 0, "ratio": 1.0, "shoe": 40}
        module.PersonCreate(**ok)
        with pytest.raises(ValidationError):
            module.PersonCreate(**{**ok, "shoe": 5})
        with pytest.raises(ValidationError):
            module.PersonCreate(**{**ok, "age": 200})

    def test_an_optional_ranged_attribute_accepts_null(self, tmpdir):
        person = Class(name="Person", attributes={
            Property(name="bonus", type=IntegerType, is_optional=True, min_value=0, max_value=10),
            Property(name="rate", type=FloatType, is_optional=True, min_value=-0.5),
        })
        path, _ = generate(DomainModel(name="People", types={person}), tmpdir.mkdir("output"))
        module = load_generated(path)
        assert module.PersonCreate(bonus=None, rate=None).bonus is None
        assert module.PersonCreate().rate is None
        assert module.PersonCreate(bonus=10, rate=-0.5).bonus == 10
        for bad in ({"bonus": 11}, {"bonus": -1}, {"rate": -0.6}):
            with pytest.raises(ValidationError):
                module.PersonCreate(**bad)

    def test_a_written_invariant_on_an_optional_attribute_accepts_null(self, tmpdir):
        person = Class(name="Person", attributes={Property(name="age", type=IntegerType, is_optional=True)})
        model = DomainModel(name="People", types={person})
        model.constraints = {make_constraint(person, "context Person inv: self.age >= 18", name="adult")}
        path, _ = generate(model, tmpdir.mkdir("output"))
        module = load_generated(path)
        assert module.PersonCreate(age=None).age is None
        with pytest.raises(ValidationError):
            module.PersonCreate(age=17)

    @pytest.mark.parametrize("rule, undefined, holds, broken", [
        ("self.n > self.m", [{}, {"n": 1}, {"m": 1}], {"n": 2, "m": 1}, {"n": 1, "m": 2}),
        ("self.n + 1 > self.m", [{}, {"m": 9}], {"n": 2, "m": 1}, {"n": 1, "m": 9}),
        ("self.n > 0 or self.m > 0", [{"m": 5}], {"n": -1, "m": 5}, {"n": -1, "m": -1}),
        ("self.code.matches('[A-Z]+') and self.n > self.m", [{}], {"code": "A", "n": 2, "m": 1},
         {"code": "a", "n": 2, "m": 1}),
        ("self.n = self.m", [], {"n": 1, "m": 1}, {"n": 1}),
        ("self.n <> self.m", [], {"n": 1}, {}),
    ])
    def test_a_rule_over_two_attributes_is_undefined_when_it_meets_an_empty_one(
            self, tmpdir, rule, undefined, holds, broken):
        """With an optional attribute left empty the validator compared None with a number: TypeError, and
        the API answered 500. Equality still compares an empty value as null."""
        person = Class(name="Person", attributes={
            Property(name="n", type=IntegerType, is_optional=True),
            Property(name="m", type=IntegerType, is_optional=True),
            Property(name="code", type=StringType, is_optional=True)})
        model = DomainModel(name="People", types={person})
        model.constraints = {make_constraint(person, f"context Person inv: {rule}", name="rule")}
        module = load_generated(generate(model, tmpdir.mkdir("output"))[0])
        for accepted in (*undefined, holds):
            module.PersonCreate(**accepted)
        with pytest.raises(ValidationError):
            module.PersonCreate(**broken)

    def test_a_validator_over_required_attributes_does_not_hide_an_error(self, booking_class, booking_model, tmpdir):
        booking_model.constraints = {
            make_constraint(booking_class, "context Booking inv: self.check_in < self.check_out", name="order")}
        _, source = generate(booking_model, tmpdir.mkdir("output"))
        assert "if not (self.check_in < self.check_out):" in source
        assert "TypeError" not in source

    def test_a_multi_valued_or_derived_attribute_gets_no_range_validator(self):
        box = Class(name="Box", attributes={
            Property(name="sizes", type=IntegerType, multiplicity=Multiplicity(0, "*"), min_value=0),
            Property(name="total", type=IntegerType, is_derived=True, min_value=0, max_value=9),
        })
        assert build_constraints_map(DomainModel(name="M", types={box})) == {}
