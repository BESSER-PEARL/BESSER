"""The optional ``precision`` of a Property (number of decimal places)."""
import pytest

from besser.BUML.metamodel.structural import Property, FloatType


def test_precision_defaults_to_none():
    assert Property(name="price", type=FloatType).precision is None


def test_precision_is_stored():
    assert Property(name="price", type=FloatType, precision=2).precision == 2


def test_zero_precision_is_accepted():
    assert Property(name="price", type=FloatType, precision=0).precision == 0


def test_setter_accepts_an_int_and_none():
    prop = Property(name="price", type=FloatType)
    prop.precision = 3
    assert prop.precision == 3
    prop.precision = None
    assert prop.precision is None


@pytest.mark.parametrize("bad", [True, False, 2.5, "2", [2]])
def test_non_int_precision_raises_and_keeps_the_value(bad):
    prop = Property(name="price", type=FloatType, precision=2)
    with pytest.raises(TypeError):
        prop.precision = bad
    assert prop.precision == 2


def test_float_precision_is_refused_even_when_whole():
    prop = Property(name="price", type=FloatType)
    with pytest.raises(TypeError):
        prop.precision = 2.0
    assert prop.precision is None
    with pytest.raises(TypeError):
        Property(name="price", type=FloatType, precision=1.5)


def test_negative_precision_raises_and_keeps_the_value():
    prop = Property(name="price", type=FloatType, precision=2)
    with pytest.raises(ValueError):
        prop.precision = -1
    assert prop.precision == 2


def test_constructor_argument_goes_through_the_setter():
    with pytest.raises(TypeError):
        Property(name="price", type=FloatType, precision="2")
    with pytest.raises(TypeError):
        Property(name="price", type=FloatType, precision=True)
    with pytest.raises(ValueError):
        Property(name="price", type=FloatType, precision=-1)


def test_repr_shows_the_precision():
    assert "precision=2" in repr(Property(name="price", type=FloatType, precision=2))
