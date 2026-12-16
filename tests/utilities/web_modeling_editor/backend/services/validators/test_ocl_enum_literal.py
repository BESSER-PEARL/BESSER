"""Enumeration literals in the editor's OCL path (BESSER-PEARL/BESSER#881).

The class-diagram converter used to reject ``ExerciseType::OTHER`` as invalid
syntax and drop the constraint. It now keeps it, and the object-diagram check
reports it as not evaluated with a readable reason: the ``bocl`` evaluator
cannot compare enumeration values.
"""

import pytest

pytest.importorskip("bocl.OCLWrapper")

from besser.BUML.metamodel.object import AttributeLink, DataValue, Object, ObjectModel  # noqa: E402
from besser.BUML.metamodel.structural import (  # noqa: E402
    Class, DomainModel, Enumeration, EnumerationLiteral, Property, StringType,
)
from besser.utilities.web_modeling_editor.backend.services.converters.parsers.ocl_parser import (  # noqa: E402
    process_ocl_constraints,
)
from besser.utilities.web_modeling_editor.backend.services.validators.ocl_checker import (  # noqa: E402
    check_ocl_constraint,
)

ISSUE_OCL = (
    "context ExerciseSession inv other_needs_description: "
    "(self.activity = ExerciseType::OTHER) implies (not self.activityOther.oclIsUndefined())"
)


@pytest.fixture
def exercise():
    other = EnumerationLiteral("OTHER")
    exercise_type = Enumeration("ExerciseType", literals={EnumerationLiteral("RUNNING"), other})
    activity = Property("activity", exercise_type)
    activity_other = Property("activityOther", StringType)
    session = Class("ExerciseSession", attributes={activity, activity_other})
    model = DomainModel("Exercise", types={exercise_type, session})
    obj = Object("s1", session, slots=[
        AttributeLink(DataValue(exercise_type, other), activity),
        AttributeLink(DataValue(StringType, "yoga"), activity_other),
    ])
    return model, ObjectModel("Sessions", objects={obj})


def test_converter_keeps_the_issue_constraint(exercise):
    model, _ = exercise
    routing, warnings = process_ocl_constraints(ISSUE_OCL, model, 0)
    assert warnings == []
    assert len(routing) == 1


def test_enumeration_comparison_is_not_evaluated(exercise):
    model, objects = exercise
    routing, _ = process_ocl_constraints(ISSUE_OCL, model, 0)
    model.constraints = {routing[0][1]}
    result = check_ocl_constraint(model, objects)
    assert result["invalid_constraints"] == []
    assert len(result["valid_constraints"]) == 1
    assert "comparing enumeration values ('self.activity = ExerciseType::OTHER')" in result["warnings"][0]
