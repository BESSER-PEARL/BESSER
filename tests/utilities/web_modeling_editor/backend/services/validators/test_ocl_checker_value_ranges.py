"""``check_ocl_constraint`` checks the slots of an object diagram against the value ranges
(``min_value`` / ``max_value``) of their attributes, as the generators enforce them."""

import pytest

pytest.importorskip("bocl.OCLWrapper")

from besser.BUML.metamodel.object import AttributeLink, DataValue, Object, ObjectModel  # noqa: E402
from besser.BUML.metamodel.structural import (  # noqa: E402
    Class, Constraint, DomainModel, FloatType, Generalization, IntegerType, Multiplicity, Property,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml import (  # noqa: E402
    object_diagram_processor,
)
from besser.utilities.web_modeling_editor.backend.services.validators.ocl_checker import (  # noqa: E402
    check_ocl_constraint,
)


def _check(attribute, *values, evaluate=True, constraints=()):
    person = Class(name="Person", attributes={attribute})
    model = DomainModel(name="M", types={person})
    model.constraints = {Constraint(name=name, context=person, expression=text, language="OCL")
                         for name, text in constraints}
    objects = {
        Object(f"p{index}", person,
               slots=[] if value is None else [AttributeLink(DataValue(attribute.type, value), attribute)])
        for index, value in enumerate(values, start=1)
    }
    return check_ocl_constraint(model, ObjectModel("objects", objects=objects), evaluate=evaluate)


def test_a_slot_outside_the_range_is_a_violation():
    result = _check(Property(name="age", type=IntegerType, min_value=0, max_value=130), 30, 200)
    assert result["success"] is False and result["valid_constraints"] == []
    assert result["invalid_constraints"] == [
        "❌ [Person inv Person_age_range] 'context Person inv Person_age_range: self.age >= 0 and self.age <= 130'"
        " - Constraint violation: age must be between 0 and 130. (p2: 200)"
    ]


def test_a_violation_points_at_the_attribute_and_its_class():
    age = Property(name="age", type=IntegerType, min_value=0, id="attr-age")
    person = Class(name="Person", attributes={age}, id="class-person")
    objects = ObjectModel("objects", objects={
        Object("p1", person, slots=[AttributeLink(DataValue(IntegerType, -1), age)])})
    issue = check_ocl_constraint(DomainModel(name="M", types={person}), objects)["invalid_constraints"][0]
    assert issue.element_ids == ("attr-age", "class-person")


def test_slots_inside_the_range_are_reported_as_valid():
    result = _check(Property(name="age", type=IntegerType, min_value=0, max_value=130), 0, 130)
    assert result["success"] is True and result["invalid_constraints"] == []
    assert result["valid_constraints"] == [
        "✅ [Person inv Person_age_range] 'context Person inv Person_age_range: self.age >= 0 and self.age <= 130'"
        " - Evaluates to: True — age must be between 0 and 130."
    ]


@pytest.mark.parametrize("attribute, value, inside", [
    (Property(name="level", type=IntegerType, min_value=-5, max_value=-1), -3, True),
    (Property(name="level", type=IntegerType, min_value=-5, max_value=-1), -6, False),
    (Property(name="level", type=IntegerType, min_value=-5), -5, True),
    (Property(name="level", type=IntegerType, max_value=-5), -4, False),
    (Property(name="ratio", type=FloatType, min_value=-1e-7, max_value=1e22), 5.0, True),
    (Property(name="ratio", type=FloatType, min_value=-1e-7, max_value=1e22), -5.0, False),
])
def test_negative_and_float_bounds_are_compared_as_numbers(attribute, value, inside):
    result = _check(attribute, value)
    assert result["success"] is inside
    assert (len(result["valid_constraints"]), len(result["invalid_constraints"])) == ((1, 0) if inside else (0, 1))


def test_a_class_with_its_own_name_attribute_is_checked_by_object_name():
    name = Property(name="name", type=IntegerType)
    age = Property(name="age", type=IntegerType, min_value=0, max_value=130)
    person = Class(name="Person", attributes={name, age})
    objects = ObjectModel("objects", objects={
        Object("p1", person, slots=[AttributeLink(DataValue(IntegerType, 7), name),
                                    AttributeLink(DataValue(IntegerType, 200), age)]),
        Object("p2", person, slots=[AttributeLink(DataValue(IntegerType, 30), age)]),
    })
    result = check_ocl_constraint(DomainModel(name="M", types={person}), objects, evaluate=False)
    assert [str(issue) for issue in result["invalid_constraints"]] == [
        "❌ [Person inv Person_age_range] 'context Person inv Person_age_range: self.age >= 0 and self.age <= 130'"
        " - Constraint violation: age must be between 0 and 130. (p1: 200)"
    ]


def test_a_value_that_is_not_a_number_is_outside_the_range():
    result = _check(Property(name="ratio", type=FloatType, min_value=0, max_value=1), float("nan"))
    assert result["success"] is False and len(result["invalid_constraints"]) == 1


def test_objects_whose_names_are_not_all_text_are_still_checked():
    age = Property(name="age", type=IntegerType, min_value=0, max_value=130)
    person = Class(name="Person", attributes={age})
    objects = ObjectModel("objects", objects={
        Object(5, person, slots=[AttributeLink(DataValue(IntegerType, 200), age)]),
        Object("p", person, slots=[AttributeLink(DataValue(IntegerType, 30), age)]),
    })
    result = check_ocl_constraint(DomainModel(name="M", types={person}), objects, evaluate=False)
    assert len(result["invalid_constraints"]) == 1 and "(5: 200)" in str(result["invalid_constraints"][0])


def test_objects_named_by_numbers_are_listed_in_numeric_order():
    age = Property(name="age", type=IntegerType, min_value=0, max_value=130)
    person = Class(name="Person", attributes={age})
    objects = ObjectModel("objects", objects={
        Object(name, person, slots=[AttributeLink(DataValue(IntegerType, value), age)])
        for name, value in ((10, 200), (9, 300), (2, 500), ("p", 400))})
    result = check_ocl_constraint(DomainModel(name="M", types={person}), objects, evaluate=False)
    assert str(result["invalid_constraints"][0]).endswith("(2: 500, 9: 300, 10: 200, p: 400)")


@pytest.mark.parametrize("names, listed", [
    ((3, float("nan"), 1, 2), "(1: 200, 2: 200, 3: 200, nan: 200)"),
    ((1.0, 1, 0), "(0: 200, 1: 200, 1.0: 200)"),
])
def test_object_names_that_do_not_compare_as_numbers_still_have_one_order(names, listed):
    age = Property(name="age", type=IntegerType, max_value=130)
    person = Class(name="Person", attributes={age})
    for order in (names, names[::-1]):
        objects = ObjectModel("objects", objects={
            Object(name, person, slots=[AttributeLink(DataValue(IntegerType, 200), age)]) for name in order})
        result = check_ocl_constraint(DomainModel(name="M", types={person}), objects, evaluate=False)
        assert str(result["invalid_constraints"][0]).endswith(listed)


def test_an_unset_slot_has_nothing_to_check():
    result = _check(Property(name="age", type=IntegerType, min_value=0), None)
    assert (result["success"], result["valid_constraints"], result["invalid_constraints"]) == (True, [], [])


def test_ranges_are_checked_without_evaluation():
    """Comparing a slot with its bounds runs nothing built from the diagram's values."""
    age = Property(name="age", type=IntegerType, min_value=0)
    result = _check(age, -1, evaluate=False, constraints=[("adult", "context Person inv adult: self.age >= 18")])
    assert result["success"] is False
    assert [issue.rsplit(" - ", 1)[1] for issue in result["invalid_constraints"]] == [
        "Constraint violation: age must be at least 0. (p1: -1)",
    ]
    [written] = result["valid_constraints"]
    assert "inv adult" in written and "not evaluated" in written


def test_ranges_are_not_checked_without_objects():
    other = Class(name="Other", attributes={Property(name="n", type=IntegerType, min_value=0)})
    assert check_ocl_constraint(DomainModel(name="M", types={other}))["valid_constraints"] == []


def test_a_range_is_checked_next_to_a_written_invariant():
    age = Property(name="age", type=IntegerType, min_value=0, max_value=130)
    result = _check(age, 10, constraints=[("adult", "context Person inv adult: self.age >= 18")])
    assert result["success"] is False
    assert len(result["valid_constraints"]) == 1 and "Person_age_range" in result["valid_constraints"][0]
    assert len(result["invalid_constraints"]) == 1 and "inv adult" in result["invalid_constraints"][0]
    assert result["message"] == "Found 1 valid and 1 invalid constraints"


def test_an_inherited_ranged_attribute_is_checked_on_the_subclass_object():
    age = Property(name="age", type=IntegerType, min_value=0)
    person, student = Class(name="Person", attributes={age}), Class(name="Student")
    model = DomainModel(name="M", types={person, student},
                        generalizations={Generalization(general=person, specific=student)})
    objects = ObjectModel("objects", objects={
        Object("s1", student, slots=[AttributeLink(DataValue(IntegerType, -1), age)])})
    result = check_ocl_constraint(model, objects)
    assert result["success"] is False and "(s1: -1)" in result["invalid_constraints"][0]


def test_a_multi_valued_or_derived_attribute_is_not_checked():
    sizes = Property(name="sizes", type=IntegerType, multiplicity=Multiplicity(0, "*"), min_value=0)
    total = Property(name="total", type=IntegerType, is_derived=True, min_value=0)
    for attribute in (sizes, total):
        result = _check(attribute, -1)
        assert (result["success"], result["valid_constraints"], result["invalid_constraints"]) == (True, [], [])


def test_the_values_of_an_editor_object_diagram_are_checked():
    person = Class(name="Person", id="c-person", attributes={
        Property(name="age", type=IntegerType, min_value=0, max_value=130),
        Property(name="ratio", type=FloatType, max_value=1),
    })
    model = DomainModel(name="M", types={person})

    def node(name, age, ratio):
        rows = [{"id": f"{name}-age", "name": "age", "value": age},
                {"id": f"{name}-ratio", "name": "ratio", "value": ratio}]
        return {"id": name, "type": "objectName", "position": {"x": 0, "y": 0}, "width": 160, "height": 60,
                "data": {"name": name, "classId": "c-person", "attributes": rows, "methods": []}}

    payload = {"title": "People", "model": {"version": "4.0.0", "type": "ObjectDiagram", "edges": [],
                                            "nodes": [node("ana", "30", "0.5"), node("ben", "200", "1.5")]}}
    result = check_ocl_constraint(model, object_diagram_processor.process_object_diagram(payload, model))
    assert result["success"] is False and result["valid_constraints"] == []
    assert [issue.rsplit(" (", 1)[1] for issue in result["invalid_constraints"]] == ["ben: 200)", "ben: 1.5)"]
