"""Optional maximum length (max_length) on str attributes."""

import pytest

from besser.BUML.metamodel.structural import (
    BooleanType,
    Class,
    DateType,
    DomainModel,
    IntegerType,
    Property,
    StringType,
)


def test_no_length_by_default():
    prop = Property(name="name", type=StringType)
    assert prop.max_length is None
    assert "max_length=None" in repr(prop)


def test_length_on_str():
    prop = Property(name="name", type=StringType, max_length=50)
    assert prop.max_length == 50
    assert "max_length=50" in repr(prop)


def test_length_can_be_set_and_cleared():
    prop = Property(name="name", type=StringType)
    prop.max_length = 100
    assert prop.max_length == 100
    prop.max_length = None
    assert prop.max_length is None


@pytest.mark.parametrize("type_", [IntegerType, BooleanType, DateType])
def test_length_rejected_on_other_types(type_):
    with pytest.raises(ValueError, match="Only str attributes"):
        Property(name="x", type=type_, max_length=10)
    prop = Property(name="x", type=type_)
    with pytest.raises(ValueError, match="Only str attributes"):
        prop.max_length = 10
    assert prop.max_length is None


@pytest.mark.parametrize("bad", [0, -1, -100])
def test_length_below_one_rejected(bad):
    with pytest.raises(ValueError, match="at least 1"):
        Property(name="name", type=StringType, max_length=bad)


@pytest.mark.parametrize("bad", [True, False, 5.5, 5.0, "50"])
def test_non_integer_rejected(bad):
    with pytest.raises(ValueError, match="whole number"):
        Property(name="name", type=StringType, max_length=bad)


def test_failed_set_keeps_previous_length():
    prop = Property(name="name", type=StringType, max_length=20)
    with pytest.raises(ValueError):
        prop.max_length = 0
    assert prop.max_length == 20


def test_type_change_rechecked():
    prop = Property(name="name", type=StringType, max_length=20)
    with pytest.raises(ValueError, match="Only str attributes"):
        prop.type = IntegerType
    assert prop.type is StringType
    assert prop.max_length == 20
    prop.max_length = None
    prop.type = IntegerType
    assert prop.type is IntegerType


def test_type_change_to_str_keeps_length_none():
    prop = Property(name="n", type=IntegerType)
    prop.type = StringType
    assert prop.max_length is None
    prop.max_length = 5
    assert prop.max_length == 5


def _model_with_default(default, max_length):
    prop = Property(name="name", type=StringType, default_value=default, max_length=max_length)
    cls = Class(name="Person", attributes={prop})
    return DomainModel(name="M", types={cls})


def test_default_longer_than_length_warns():
    result = _model_with_default("abcdefgh", 5).validate(raise_exception=False)
    assert result["success"] is True
    assert any("max_length" in str(w) and "'name'" in str(w) for w in result["warnings"])


def test_default_within_length_no_warning():
    result = _model_with_default("abcde", 5).validate(raise_exception=False)
    assert not any("max_length" in str(w) for w in result["warnings"])


def test_no_length_no_warning():
    result = _model_with_default("abcdefgh", None).validate(raise_exception=False)
    assert not any("max_length" in str(w) for w in result["warnings"])
