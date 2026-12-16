"""Enumeration literals in B-OCL: ``Enumeration::LITERAL`` (BESSER-PEARL/BESSER#881)."""

import pytest

from besser.BUML.metamodel.ocl import clone, walk
from besser.BUML.metamodel.ocl.ocl import EnumLiteralExpression
from besser.BUML.metamodel.structural import (
    Class, DomainModel, Enumeration, EnumerationLiteral, Property, StringType,
)
from besser.BUML.notations.ocl import BOCLSyntaxError, parse_ocl
from besser.BUML.notations.ocl.pretty_printer import pretty_print

# The constraint from the issue.
ISSUE_OCL = (
    "context ExerciseSession inv other_needs_description: "
    "(self.activity = ExerciseType::OTHER) implies (not self.activityOther.oclIsUndefined())"
)


@pytest.fixture
def exercise_model():
    other = EnumerationLiteral("OTHER")
    exercise_type = Enumeration("ExerciseType", literals={EnumerationLiteral("RUNNING"), other})
    session = Class("ExerciseSession", attributes={
        Property("activity", exercise_type),
        Property("activityOther", StringType),
    })
    return DomainModel("Exercise", types={exercise_type, session}), exercise_type, other


def _enum_literals(constraint):
    return [node for node in walk(constraint.ast) if isinstance(node, EnumLiteralExpression)]


def test_issue_constraint_parses_to_the_model_literal(exercise_model):
    model, exercise_type, other = exercise_model
    (literal,) = _enum_literals(parse_ocl(ISSUE_OCL, model))
    assert literal.value is other
    assert literal.type is exercise_type


def test_literal_inside_an_iterator_body(exercise_model):
    model, _, other = exercise_model
    constraint = parse_ocl(
        "context ExerciseSession inv: "
        "ExerciseSession.allInstances()->select(s | s.activity = ExerciseType::OTHER)->size() <= 3",
        model,
    )
    assert [lit.value for lit in _enum_literals(constraint)] == [other]


def test_pretty_print_round_trips(exercise_model):
    model, _, _ = exercise_model
    printed = pretty_print(parse_ocl(ISSUE_OCL, model))
    assert "ExerciseType::OTHER" in printed
    assert pretty_print(parse_ocl(printed, model)) == printed


def test_clone_shares_the_model_literal(exercise_model):
    model, _, other = exercise_model
    (literal,) = _enum_literals(parse_ocl(ISSUE_OCL, model))
    copy = clone(literal)
    assert copy is not literal
    assert copy.value is other and copy.type is literal.type


@pytest.mark.parametrize("reference, message, missing", [
    ("Activity::OTHER", "Enumeration 'Activity' not found", "Activity"),
    ("ExerciseType::SWIMMING", "Enumeration 'ExerciseType' has no literal 'SWIMMING'", "ExerciseType.SWIMMING"),
])
def test_unknown_enumeration_or_literal_is_reported(exercise_model, reference, message, missing):
    model, _, _ = exercise_model
    with pytest.raises(BOCLSyntaxError, match=message) as error:
        parse_ocl(f"context ExerciseSession inv: self.activity = {reference}", model)
    assert error.value.missing_element == missing


def test_all_instances_is_still_parsed(exercise_model):
    model, _, _ = exercise_model
    constraint = parse_ocl("context ExerciseSession inv: ExerciseSession::allInstances()->size() > 0", model)
    assert _enum_literals(constraint) == []


def test_literal_needs_an_enumeration():
    with pytest.raises(ValueError, match="no enumeration"):
        EnumLiteralExpression("enum", EnumerationLiteral("ORPHAN"))
