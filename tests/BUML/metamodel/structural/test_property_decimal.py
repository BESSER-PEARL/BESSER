"""Optional (precision, scale) on float attributes."""

import pytest

from besser.BUML.metamodel.structural import (
    BooleanType,
    Class,
    DomainModel,
    FloatType,
    IntegerType,
    Property,
    StringType,
    fits_decimal,
)


def test_no_precision_by_default():
    prop = Property(name="price", type=FloatType)
    assert prop.precision is None
    assert prop.scale is None
    assert "precision=None, scale=None" in repr(prop)


def test_precision_and_scale_on_float():
    prop = Property(name="price", type=FloatType, precision=10, scale=2)
    assert (prop.precision, prop.scale) == (10, 2)
    assert "precision=10, scale=2" in repr(prop)


def test_precision_without_scale_means_scale_zero():
    prop = Property(name="price", type=FloatType, precision=8)
    assert (prop.precision, prop.scale) == (8, 0)


def test_scale_equal_to_precision_is_allowed():
    prop = Property(name="ratio", type=FloatType, precision=3, scale=3)
    assert (prop.precision, prop.scale) == (3, 3)


def test_can_be_set_and_cleared():
    prop = Property(name="price", type=FloatType)
    prop.precision = 10
    assert (prop.precision, prop.scale) == (10, 0)
    prop.scale = 4
    assert prop.scale == 4
    prop.precision = None
    assert (prop.precision, prop.scale) == (None, None)


def test_clearing_the_precision_clears_the_scale():
    prop = Property(name="price", type=FloatType, precision=10, scale=2)
    prop.precision = None
    assert prop.scale is None


def test_setting_the_scale_to_none_resets_it_to_zero():
    prop = Property(name="price", type=FloatType, precision=10, scale=2)
    prop.scale = None
    assert (prop.precision, prop.scale) == (10, 0)


@pytest.mark.parametrize("type_", [IntegerType, StringType, BooleanType])
def test_rejected_on_other_types(type_):
    with pytest.raises(ValueError, match="Only float attributes"):
        Property(name="x", type=type_, precision=10, scale=2)
    prop = Property(name="x", type=type_)
    with pytest.raises(ValueError, match="Only float attributes"):
        prop.precision = 10
    assert prop.precision is None and prop.scale is None


@pytest.mark.parametrize("bad", [0, -1, -10])
def test_precision_below_one_rejected(bad):
    with pytest.raises(ValueError, match="at least 1"):
        Property(name="price", type=FloatType, precision=bad)


@pytest.mark.parametrize("bad", [True, False, 5.5, 5.0, "5"])
def test_non_integer_precision_rejected(bad):
    with pytest.raises(ValueError, match="whole number"):
        Property(name="price", type=FloatType, precision=bad)


@pytest.mark.parametrize("bad", [True, False, 1.5, 2.0, "2"])
def test_non_integer_scale_rejected(bad):
    with pytest.raises(ValueError, match="whole number"):
        Property(name="price", type=FloatType, precision=10, scale=bad)


@pytest.mark.parametrize("bad", [-1, 11])
def test_scale_outside_zero_to_precision_rejected(bad):
    with pytest.raises(ValueError, match="between 0 and its precision"):
        Property(name="price", type=FloatType, precision=10, scale=bad)


def test_scale_without_precision_rejected():
    with pytest.raises(ValueError, match="needs a precision"):
        Property(name="price", type=FloatType, scale=2)
    prop = Property(name="price", type=FloatType)
    with pytest.raises(ValueError, match="needs a precision"):
        prop.scale = 2


def test_failed_set_keeps_previous_values():
    prop = Property(name="price", type=FloatType, precision=10, scale=2)
    with pytest.raises(ValueError):
        prop.scale = 11
    with pytest.raises(ValueError):
        prop.precision = 1  # the scale 2 would exceed it
    assert (prop.precision, prop.scale) == (10, 2)


def test_type_change_rechecked():
    prop = Property(name="price", type=FloatType, precision=10, scale=2)
    with pytest.raises(ValueError, match="Only float attributes"):
        prop.type = IntegerType
    assert prop.type is FloatType
    assert (prop.precision, prop.scale) == (10, 2)
    prop.precision = None
    prop.type = IntegerType
    assert prop.type is IntegerType


def test_type_change_to_float_keeps_precision_none():
    prop = Property(name="n", type=IntegerType)
    prop.type = FloatType
    assert prop.precision is None
    prop.precision = 5
    assert (prop.precision, prop.scale) == (5, 0)


def _validate(**kwargs):
    prop = Property(name="price", type=FloatType, **kwargs)
    model = DomainModel(name="M", types={Class(name="Item", attributes={prop})})
    result = model.validate(raise_exception=False)
    assert result["success"] is True
    return [str(w) for w in result["warnings"] if "precision" in str(w)]


def test_default_that_fits_gives_no_warning():
    assert _validate(precision=5, scale=2, default_value=123.45) == []
    assert _validate(precision=5, scale=2, default_value="999.99") == []
    assert _validate(precision=5, scale=2, default_value=0.001) == []
    assert _validate(precision=5, scale=2, default_value=-999.99) == []


def test_default_with_too_many_digits_warns():
    warnings = _validate(precision=5, scale=2, default_value=1234.5)
    assert len(warnings) == 1
    assert "default of 1234.5" in warnings[0] and "(5, 2)" in warnings[0] and "'price'" in warnings[0]


def test_default_that_rounds_up_to_too_many_digits_warns():
    assert len(_validate(precision=5, scale=2, default_value=999.999)) == 1


def test_default_in_text_form_is_checked():
    assert len(_validate(precision=3, scale=1, default_value="1000")) == 1


@pytest.mark.parametrize("value, precision, scale, fits", [
    (19.99, 4, 2, True), (0.1 + 0.2, 3, 2, True), (0, 1, 0, True), (-0.5, 1, 1, True), (12, 2, 0, True), (1e20, 21, 0, True),
    (19.999, 10, 2, False), (100, 4, 2, False), (0.5, 1, 0, False), (float("inf"), 10, 2, False), (10 ** 30 + 1, 31, 0, True),
])
def test_what_fits(value, precision, scale, fits):
    """What a column holds as it is: of a float the 15 digits it keeps count, as in the generated Pydantic classes."""
    assert fits_decimal(value, precision, scale) is fits


def test_min_and_max_that_do_not_fit_warn():
    warnings = _validate(precision=4, scale=2, min_value=-100.5, max_value=1000)
    assert len(warnings) == 2
    assert any("min_value" in w for w in warnings)
    assert any("max_value" in w for w in warnings)


def test_min_and_max_that_fit_give_no_warning():
    assert _validate(precision=4, scale=2, min_value=-99.99, max_value=99.99) == []


def test_huge_value_does_not_break_validation():
    assert len(_validate(precision=4, scale=2, default_value=1e300)) == 1


def test_a_pair_of_thousands_of_digits_does_not_break_validation():
    assert _validate(precision=2000, scale=1500, default_value=1.5) == []
    assert _validate(precision=10**9, scale=2, default_value=0.125) == []


def test_no_precision_no_warning():
    assert _validate(default_value=1e12, max_value=1e15) == []
