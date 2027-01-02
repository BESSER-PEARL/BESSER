"""``DomainModel.validate`` warns about a default exactly when the generators refuse it."""
import pytest

from besser.BUML.metamodel.structural import BooleanType, Class, DomainModel, FloatType, IntegerType, Property
from besser.generators.default_literals import InvalidDefaultValueError, python_default

VALUES = [True, False, 0, 1, 7, -3, 2.5, "true", "False", "YES", "off", "t", "maybe", "", " 12 ", "0.0", "1e3",
          "abc", "none", "null", "1,5", "0x10", "١٢", "+4", "1_000", "inf"]


@pytest.mark.parametrize("type_", [BooleanType, IntegerType, FloatType], ids=lambda type_: type_.name)
@pytest.mark.parametrize("value", VALUES, ids=repr)
def test_validate_warns_when_the_generators_refuse_the_default(type_, value):
    model = DomainModel(name="M", types={Class(name="Thing", attributes={
        Property(name="field", type=type_, default_value=value)})})
    warned = any(warning.startswith("Default that is no value of its type")
                 for warning in model.validate(raise_exception=False)["warnings"])
    try:
        refused = value != "" and python_default(value, type_.name) in ("inf", "nan")  # no literal either
    except InvalidDefaultValueError:
        refused = True
    assert warned == refused
