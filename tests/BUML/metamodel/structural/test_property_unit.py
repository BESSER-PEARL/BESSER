"""The optional ``unit`` of a Property (e.g. "kg", "EUR")."""
import pytest

from besser.BUML.metamodel.structural import Property, StringType, IntegerType


def test_unit_defaults_to_none():
    assert Property(name="weight", type=IntegerType).unit is None


def test_unit_is_stored():
    assert Property(name="weight", type=IntegerType, unit="kg").unit == "kg"


def test_unit_is_stripped():
    assert Property(name="price", type=IntegerType, unit="  EUR ").unit == "EUR"


@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_blank_unit_becomes_none(blank):
    assert Property(name="weight", type=IntegerType, unit=blank).unit is None


def test_tab_only_unit_becomes_none():
    assert Property(name="weight", type=IntegerType, unit="\t").unit is None


def test_setter_accepts_a_string_and_none():
    prop = Property(name="weight", type=IntegerType)
    prop.unit = "kg"
    assert prop.unit == "kg"
    prop.unit = None
    assert prop.unit is None
    prop.unit = " "
    assert prop.unit is None


@pytest.mark.parametrize("bad", [5, 1.5, True, ["kg"]])
def test_non_string_unit_raises(bad):
    prop = Property(name="weight", type=IntegerType)
    with pytest.raises(TypeError):
        prop.unit = bad
    assert prop.unit is None


def test_constructor_argument_goes_through_the_setter():
    with pytest.raises(TypeError):
        Property(name="weight", type=StringType, unit=3)
    assert Property(name="weight", type=StringType, unit=" kg ").unit == "kg"


def test_repr_shows_the_unit():
    assert "unit=kg" in repr(Property(name="weight", type=IntegerType, unit="kg"))
