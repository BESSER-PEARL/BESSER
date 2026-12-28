"""Optional value ranges (min_value / max_value) on int and float attributes."""

import pytest

from besser.BUML.metamodel.structural import (
    BooleanType,
    Class,
    DateType,
    DomainModel,
    FloatType,
    IntegerType,
    Multiplicity,
    Property,
    StringType,
)


def test_no_range_by_default():
    prop = Property(name="age", type=IntegerType)
    assert prop.min_value is None
    assert prop.max_value is None
    assert prop.has_value_range() is False
    Class(name="Person", attributes={prop})
    assert prop.value_range_constraint() is None


def test_only_min():
    prop = Property(name="age", type=IntegerType, min_value=0)
    Class(name="Person", attributes={prop})
    assert prop.min_value == 0 and prop.max_value is None
    constraint = prop.value_range_constraint()
    assert constraint.expression == "context Person inv Person_age_range: self.age >= 0"
    assert constraint.language == "OCL"
    assert constraint.context.name == "Person"


def test_only_max():
    prop = Property(name="price", type=FloatType, max_value=99.5)
    Class(name="Item", attributes={prop})
    assert prop.min_value is None and prop.max_value == 99.5
    assert prop.value_range_constraint().expression == (
        "context Item inv Item_price_range: self.price <= 99.5"
    )


def test_both_bounds():
    prop = Property(name="age", type=IntegerType, min_value=0, max_value=130)
    Class(name="Person", attributes={prop})
    assert prop.value_range_constraint().expression == (
        "context Person inv Person_age_range: self.age >= 0 and self.age <= 130"
    )
    assert "min_value=0, max_value=130" in repr(prop)


def test_equal_bounds_allowed():
    prop = Property(name="n", type=IntegerType, min_value=3, max_value=3)
    assert prop.min_value == prop.max_value == 3


def test_bounds_can_be_cleared():
    prop = Property(name="age", type=IntegerType, min_value=0, max_value=10)
    prop.min_value = None
    prop.max_value = None
    assert prop.has_value_range() is False


@pytest.mark.parametrize("type_", [StringType, BooleanType, DateType])
def test_range_rejected_on_non_numeric_type(type_):
    with pytest.raises(ValueError, match="Only int and float"):
        Property(name="x", type=type_, min_value=0)
    prop = Property(name="x", type=type_)
    with pytest.raises(ValueError, match="Only int and float"):
        prop.max_value = 10


def test_range_rejected_on_class_type():
    target = Class(name="Target")
    with pytest.raises(ValueError, match="Only int and float"):
        Property(name="x", type=target, min_value=0)


@pytest.mark.parametrize("bound", ["5", True, [1], float("nan"), float("inf")])
def test_non_numeric_or_non_finite_bound_rejected(bound):
    with pytest.raises(ValueError):
        Property(name="x", type=FloatType, min_value=bound)


def test_fractional_bound_rejected_on_int():
    with pytest.raises(ValueError, match="integer bounds"):
        Property(name="age", type=IntegerType, min_value=1.5)
    prop = Property(name="age", type=IntegerType)
    with pytest.raises(ValueError, match="integer bounds"):
        prop.max_value = 9.9


def test_whole_float_bound_is_stored_as_int_on_int():
    prop = Property(name="age", type=IntegerType, max_value=130.0)
    assert prop.max_value == 130 and isinstance(prop.max_value, int)


def test_fractional_bound_accepted_on_float():
    prop = Property(name="ratio", type=FloatType, min_value=0.25, max_value=1)
    assert prop.min_value == 0.25 and prop.max_value == 1


def test_min_greater_than_max_rejected():
    with pytest.raises(ValueError, match="cannot be"):
        Property(name="age", type=IntegerType, min_value=10, max_value=5)
    prop = Property(name="age", type=IntegerType, min_value=10)
    with pytest.raises(ValueError, match="cannot be lower"):
        prop.max_value = 5
    prop = Property(name="age", type=IntegerType, max_value=5)
    with pytest.raises(ValueError, match="cannot be greater"):
        prop.min_value = 10


def test_type_change_rechecks_bounds():
    prop = Property(name="x", type=FloatType, min_value=0.5)
    with pytest.raises(ValueError, match="Only int and float"):
        prop.type = StringType
    assert prop.type is FloatType
    with pytest.raises(ValueError, match="integer bounds"):
        prop.type = IntegerType
    assert prop.type is FloatType

    whole = Property(name="y", type=FloatType, min_value=1, max_value=2)
    whole.type = IntegerType
    assert whole.type is IntegerType

    plain = Property(name="z", type=IntegerType)
    plain.type = StringType  # no range: any type change is allowed
    assert plain.type is StringType


def test_string_type_names_are_mapped():
    prop = Property(name="age", type="int", min_value=0)
    assert prop.min_value == 0


def test_large_and_small_float_bounds_have_no_exponent():
    prop = Property(name="v", type=FloatType, min_value=1e-7, max_value=1e20)
    Class(name="C", attributes={prop})
    expression = prop.value_range_constraint().expression
    assert "e-" not in expression and "e+" not in expression
    assert "self.v >= 0.0000001" in expression


def test_domain_model_value_range_constraints_are_derived():
    age = Property(name="age", type=IntegerType, min_value=0, max_value=130)
    name = Property(name="name", type=StringType)
    price = Property(name="price", type=FloatType, min_value=0)
    person = Class(name="Person", attributes={age, name})
    item = Class(name="Item", attributes={price})
    model = DomainModel(name="M", types={person, item})

    constraints = model.value_range_constraints()
    assert [c.name for c in constraints] == ["Item_price_range", "Person_age_range"]
    assert model.constraints == set()
    assert model.validate(raise_exception=False)["success"] is True


def test_type_change_stores_the_normalised_bounds():
    prop = Property(name="x", type=FloatType, min_value=5.0, max_value=9.0)
    prop.type = IntegerType
    assert (repr(prop.min_value), repr(prop.max_value)) == ("5", "9")
    Class(name="C", attributes={prop})
    assert prop.value_range_constraint().expression == "context C inv C_x_range: self.x >= 5 and self.x <= 9"

    refused = Property(name="y", type=FloatType, min_value=5.0, max_value=9.5)
    with pytest.raises(ValueError, match="integer bounds"):
        refused.type = IntegerType
    assert (repr(refused.min_value), refused.type) == ("5.0", FloatType)


def test_a_multi_valued_or_derived_attribute_has_no_range_invariant():
    sizes = Property(name="sizes", type=IntegerType, multiplicity=Multiplicity(0, "*"), min_value=0)
    total = Property(name="total", type=IntegerType, is_derived=True, min_value=0, max_value=9)
    age = Property(name="age", type=IntegerType, multiplicity=Multiplicity(0, 1), min_value=0)
    model = DomainModel(name="M", types={Class(name="Box", attributes={sizes, total, age})})

    assert sizes.has_value_range() and sizes.value_range_constraint() is None
    assert total.has_value_range() and total.value_range_constraint() is None
    assert [c.name for c in model.value_range_constraints()] == ["Box_age_range"]


def test_a_default_outside_the_range_is_a_warning():
    low = Property(name="low", type=IntegerType, default_value=0, min_value=1, max_value=5)
    high = Property(name="high", type=FloatType, default_value=5.5, max_value=5)
    inside = Property(name="inside", type=IntegerType, default_value=5, min_value=1, max_value=5)
    unset = Property(name="unset", type=IntegerType, min_value=1)
    model = DomainModel(name="M", types={Class(name="Box", attributes={low, high, inside, unset})})

    result = model.validate(raise_exception=False)
    assert result["success"] is True
    assert [w for w in result["warnings"] if "default" in w] == [
        "Attribute 'high' of class 'Box' has the default 5.5, which is outside its value range (at most 5).",
        "Attribute 'low' of class 'Box' has the default 0, which is outside its value range (between 1 and 5).",
    ]


def test_a_default_written_as_text_is_compared_as_a_number():
    """The editor's converter keeps ``defaultValue`` as the text the diagram holds."""
    low = Property(name="low", type=IntegerType, default_value="0", min_value=1, max_value=5)
    high = Property(name="high", type=FloatType, default_value=" 5.5 ", max_value=5)
    inside = Property(name="inside", type=IntegerType, default_value="5", min_value=1, max_value=5)
    words = Property(name="words", type=IntegerType, default_value="many", min_value=1)
    model = DomainModel(name="M", types={Class(name="Box", attributes={low, high, inside, words})})

    warnings = [w for w in model.validate(raise_exception=False)["warnings"] if "default" in w]
    assert warnings[1:] == [
        "Attribute 'high' of class 'Box' has the default 5.5, which is outside its value range (at most 5).",
        "Attribute 'low' of class 'Box' has the default 0, which is outside its value range (between 1 and 5).",
    ]
    assert warnings[0].startswith("Default that is no value of its type: attribute 'words' of class 'Box'")


def test_a_default_of_a_derived_or_multi_valued_attribute_is_not_compared_with_its_range():
    total = Property(name="total", type=IntegerType, is_derived=True, default_value=9, min_value=0, max_value=5)
    sizes = Property(name="sizes", type=IntegerType, multiplicity=Multiplicity(0, "*"), default_value=9, max_value=5)
    model = DomainModel(name="M", types={Class(name="Box", attributes={total, sizes})})

    assert [w for w in model.validate(raise_exception=False)["warnings"] if "default" in w] == []


def test_a_default_that_is_not_a_number_value_is_outside_the_range():
    ratio = Property(name="ratio", type=FloatType, min_value=0, max_value=1, default_value=float("nan"))
    model = DomainModel(name="M", types={Class(name="K", attributes={ratio})})
    assert len([w for w in model.validate()["warnings"] if "outside its value range" in w]) == 1
