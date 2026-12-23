"""The defaults of the model are written as Java expressions of the field's type."""

import re
import subprocess
from datetime import date, timedelta

import pytest

from besser.BUML.metamodel.structural import (
    AnyType, BooleanType, Class, DateTimeType, DateType, DomainModel, Enumeration, EnumerationLiteral, FloatType,
    IntegerType, Multiplicity, Property, StringType, TimeDeltaType, TimeType,
)
from besser.generators.default_literals import InvalidDefaultValueError
from besser.generators.spring import SpringBackendGenerator

STATUS = Enumeration("Status", {EnumerationLiteral("OPEN"), EnumerationLiteral("DONE")})

DEFAULTS = [
    # A float without its suffix is a double: "incompatible types: double cannot be converted to Float".
    (FloatType, "9.99", "9.99f"),
    (FloatType, 3, "3.0f"),
    # Python's True is no Java, and 0 and False were left out as if there was no default.
    (BooleanType, True, "true"),
    (BooleanType, "false", "false"),
    (BooleanType, False, "false"),
    (IntegerType, 0, "0"),
    (IntegerType, "42", "42"),
    # A date only worked as a dict: the text of the editor and a Python date ended in a TypeError.
    (DateType, "2024-01-31", "LocalDate.of(2024, 1, 31)"),
    (DateType, date(2024, 1, 31), "LocalDate.of(2024, 1, 31)"),
    (DateType, {"year": 2024, "month": 1, "day": 31}, "LocalDate.of(2024, 1, 31)"),
    (DateTimeType, "2024-01-31T08:30", "LocalDateTime.of(2024, 1, 31, 8, 30, 0)"),
    (DateTimeType, "2024-01-31 08:30:15", "LocalDateTime.of(2024, 1, 31, 8, 30, 15)"),
    (TimeType, "08:30", "LocalTime.of(8, 30, 0)"),
    (TimeDeltaType, 90, "Duration.ofSeconds(90)"),
    (TimeDeltaType, "1:30:00", "Duration.ofSeconds(5400)"),
    (TimeDeltaType, timedelta(days=1, milliseconds=5), "Duration.ofSeconds(86400, 5000000)"),
    (StringType, 'a "b"\n', '"a \\"b\\"\\n"'),
    (AnyType, "x", '"x"'),
    (STATUS, "OPEN", "Status.OPEN"),
    (STATUS, "Status.OPEN", "Status.OPEN"),
]


def _item(tmp_path, *attributes):
    """The entity generated for a class ``Item`` with these attributes."""
    item = Class("Item", attributes={Property("id", IntegerType, is_id=True), *attributes})
    SpringBackendGenerator(DomainModel("Shop", types={item, STATUS}), output_dir=str(tmp_path)).generate()
    return next(tmp_path.rglob("Item.java")).read_text(encoding="utf-8")


@pytest.mark.parametrize("attribute_type, value, expression", DEFAULTS)
def test_default_is_written_as_java(tmp_path, attribute_type, value, expression):
    source = _item(tmp_path, Property("field", attribute_type, default_value=value))
    assert re.search(r" field = (.*);$", source, re.MULTILINE).group(1) == expression


@pytest.mark.parametrize("attribute_type, value, elements", [
    (FloatType, "1.5", "1.5f"), (IntegerType, "1, 2", "1, 2"), (IntegerType, [1, 2], "1, 2"),
    (StringType, "a, b", '"a, b"'), (StringType, ["a", "b"], '"a", "b"')])
def test_default_of_a_list_is_its_elements(tmp_path, attribute_type, value, elements):
    source = _item(tmp_path, Property("field", attribute_type, multiplicity=Multiplicity(0, "*"),
                                      default_value=value))
    assert f" field = new ArrayList<>(Arrays.asList({elements}));" in source


def test_empty_text_is_no_default(tmp_path):
    source = _item(tmp_path, Property("field", IntegerType, default_value=""))
    assert "public Integer field;" in source


@pytest.mark.parametrize("attribute_type, value", [
    (DateType, "31/01/2024"), (IntegerType, "1; int x = 2"), (IntegerType, 2**31), (FloatType, "nan"),
    (FloatType, "1e39"), (BooleanType, "maybe"), (STATUS, "CLOSED")])
def test_a_value_of_another_type_is_refused(tmp_path, attribute_type, value):
    """It was copied into the Java source as it was."""
    with pytest.raises(InvalidDefaultValueError, match="Item.field"):
        _item(tmp_path, Property("field", attribute_type, default_value=value))


def test_defaults_compile(tmp_path, javac):
    java_types = {FloatType: "Float", BooleanType: "Boolean", IntegerType: "Integer", DateType: "LocalDate",
                  DateTimeType: "LocalDateTime", TimeType: "LocalTime", TimeDeltaType: "Duration",
                  StringType: "String", AnyType: "Object", STATUS: "Status"}
    fields = "\n".join(f"  {java_types[attribute_type]} f{position} = {expression};"
                       for position, (attribute_type, _, expression) in enumerate(DEFAULTS))
    (tmp_path / "Defaults.java").write_text(
        "import java.time.*;\nclass Defaults {\n  enum Status { OPEN, DONE }\n" + fields + "\n}\n", encoding="utf-8")
    result = subprocess.run([javac, "Defaults.java"], capture_output=True, text=True, cwd=str(tmp_path))
    assert result.returncode == 0, result.stderr
