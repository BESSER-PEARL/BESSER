"""The regular schema, used by a validator: it accepts what the model allows and refuses the rest."""

import json
from datetime import date, timedelta

import pytest

from besser.BUML.metamodel.structural import (
    AnyType, BinaryAssociation, BooleanType, Class, DateTimeType, DateType, DomainModel, Enumeration,
    EnumerationLiteral, FloatType, Generalization, IntegerType, Multiplicity, PrimitiveDataType, Property, StringType,
    TimeDeltaType, TimeType,
)
from besser.generators.default_literals import InvalidDefaultValueError
from besser.generators.json import JSONSchemaGenerator

jsonschema = pytest.importorskip("jsonschema")

STATUS = Enumeration("Status", {EnumerationLiteral("OPEN"), EnumerationLiteral("DONE")})


def _generate(tmp_path, types, mode="regular", **model):
    JSONSchemaGenerator(DomainModel("Shop", types={*types, STATUS}, **model), output_dir=str(tmp_path),
                        mode=mode).generate()


def _schema(tmp_path, *types, **model):
    _generate(tmp_path, types, **model)
    schema = json.loads((tmp_path / "json_schema.json").read_text(encoding="utf-8"))
    jsonschema.Draft7Validator.check_schema(schema)
    return schema


def _attribute(schema, name="field"):
    return schema["definitions"]["Item"]["allOf"][-1]["properties"][name]


PRIMITIVES = [
    (StringType, {"type": "string"}, "a", 1),
    (IntegerType, {"type": "integer"}, 1, 1.5),
    (FloatType, {"type": "number"}, 1.5, "1.5"),
    (BooleanType, {"type": "boolean"}, True, "yes"),
    (DateType, {"type": "string", "format": "date"}, "2024-01-31", 20240131),
    (DateTimeType, {"type": "string", "format": "date-time"}, "2024-01-31T08:30:00Z", 5),
    (TimeType, {"type": "string", "format": "time"}, "08:30:00Z", 830),
    (TimeDeltaType, {"type": "string", "format": "duration"}, "PT1H30M", 5400),
    (AnyType, {}, {"any": ["thing"]}, None),
]


@pytest.mark.parametrize("attribute_type, expected, good, bad", PRIMITIVES, ids=lambda value: getattr(value, "name", ""))
def test_every_primitive_type_is_a_json_type(tmp_path, attribute_type, expected, good, bad):
    """time, timedelta and any were written as they are: validators refused the whole file with
    "'time' is not valid under any of the given schemas"."""
    schema = _schema(tmp_path, Class("Item", attributes={Property("field", attribute_type)}))
    assert _attribute(schema) == expected
    validator = jsonschema.Draft7Validator(schema)
    assert validator.is_valid({"Item": {"field": good}})
    assert attribute_type is AnyType or not validator.is_valid({"Item": {"field": bad}})


@pytest.mark.parametrize("attribute_type, expected, good, bad", PRIMITIVES, ids=lambda value: getattr(value, "name", ""))
def test_smart_data_uses_the_same_types(tmp_path, attribute_type, expected, good, bad):
    _generate(tmp_path, [Class("Item", attributes={Property("field", attribute_type)})], mode="smart_data")
    schema = json.loads((tmp_path / "Item" / "schema.json").read_text(encoding="utf-8"))
    field = schema["allOf"][2]["properties"]["field"]
    del field["description"]
    assert field == expected


def test_smart_data_examples_match_their_schema(tmp_path):
    """The editor makes its own type objects, which the examples did not recognise: ``pages`` was the text
    "example-pages" beside a schema that asks for an integer. An attribute with several values was no list."""
    names = ["str", "int", "float", "bool", "date", "datetime", "time", "timedelta", "any"]
    item = Class("Item", attributes={Property(f"a_{name}", PrimitiveDataType(name)) for name in names}
                 | {Property("status", STATUS), Property("sizes", IntegerType, multiplicity=Multiplicity(0, "*"))})
    _generate(tmp_path, [item], mode="smart_data")
    schema = json.loads((tmp_path / "Item" / "schema.json").read_text(encoding="utf-8"))["allOf"][2]
    example = json.loads((tmp_path / "Item" / "examples" / "example.json").read_text(encoding="utf-8"))
    assert [error.message for error in jsonschema.Draft202012Validator(schema).iter_errors(example)] == []
    assert {name: example[f"a_{name}"] for name in names} == {
        "str": "example-a_str", "int": 10, "float": 3.14, "bool": True, "date": "2025-06-25",
        "datetime": "2025-06-25T08:00:00Z", "time": "08:00:00Z", "timedelta": "PT8H", "any": "example-a_any"}
    assert example["sizes"] == [10]
    normalized = json.loads((tmp_path / "Item" / "examples" / "example-normalized.json").read_text(encoding="utf-8"))
    assert normalized["sizes"] == {"type": "StructuredValue", "value": [10]}


def test_a_valid_object_passes_and_incomplete_ones_do_not(tmp_path):
    """``{"Product": {}}`` and a negative price were valid: required was always empty and ranges were left out."""
    item = Class("Item", attributes={Property("sku", StringType)})
    product = Class("Product", attributes={
        Property("price", FloatType, min_value=0, max_value=100), Property("status", STATUS),
        Property("tags", StringType, multiplicity=Multiplicity(1, "*")),
        Property("note", StringType, is_optional=True), Property("size", IntegerType, multiplicity=Multiplicity(0, 1)),
        Property("stock", IntegerType, default_value=0), Property("total", FloatType, is_derived=True)})
    validator = jsonschema.Draft7Validator(_schema(
        tmp_path, item, product, generalizations={Generalization(general=item, specific=product)}))
    good = {"sku": "a", "price": 5, "status": "OPEN", "tags": ["x"]}
    assert validator.is_valid({"Product": good})
    for name in good:
        assert not validator.is_valid({"Product": {key: value for key, value in good.items() if key != name}}), name
    for change in ({"price": -1}, {"price": 100.5}, {"status": "LOST"}, {"tags": "x"}, {"stock": "none"}):
        assert not validator.is_valid({"Product": {**good, **change}}), change


def test_association_ends_are_not_required(tmp_path):
    """An end holds the whole other object: two mandatory ends would need an object without end."""
    order = Class("Order", attributes={Property("number", IntegerType)})
    invoice = Class("Invoice", attributes={Property("code", StringType)})
    bills = BinaryAssociation("Bills", {Property("order", order), Property("invoice", invoice)})
    validator = jsonschema.Draft7Validator(_schema(tmp_path, order, invoice, associations={bills}))
    assert validator.is_valid({"Order": {"number": 1, "invoice": {"code": "a"}}})
    assert not validator.is_valid({"Order": {"number": 1, "invoice": {}}})


@pytest.mark.parametrize("attribute_type, value, expected", [
    (StringType, "a", "a"), (IntegerType, "42", 42), (IntegerType, 0, 0), (FloatType, "1.5", 1.5),
    (BooleanType, "false", False), (DateType, date(2024, 1, 31), "2024-01-31"),
    (DateTimeType, "2024-01-31 08:30", "2024-01-31T08:30:00Z"), (TimeType, "08:30", "08:30:00Z"),
    (DateTimeType, "2024-01-31T08:30+02:00", "2024-01-31T08:30:00+02:00"),
    (TimeType, "08:30:00.5+02:00", "08:30:00.500000+02:00"),
    (TimeDeltaType, timedelta(hours=1, milliseconds=500), "PT3600.5S"), (AnyType, 5, 5)])
def test_defaults_are_json_values(tmp_path, attribute_type, value, expected):
    """Defaults were left out, then dates with a time had no UTC offset, which their format requires."""
    schema = _schema(tmp_path, Class("Item", attributes={Property("field", attribute_type, default_value=value)}))
    assert _attribute(schema)["default"] == expected
    assert jsonschema.Draft7Validator(schema).is_valid({"Item": {}})


def test_defaults_of_references_and_lists(tmp_path):
    schema = _schema(tmp_path, Class("Item", attributes={
        Property("status", STATUS, default_value="Status.OPEN"),
        Property("sizes", IntegerType, multiplicity=Multiplicity(0, "*"), default_value="4, 5")}))
    assert _attribute(schema, "status") == {"allOf": [{"$ref": "#/definitions/Status"}], "default": "OPEN"}
    assert _attribute(schema, "sizes") == {"type": "array", "items": {"type": "integer"}, "default": [4, 5]}


@pytest.mark.parametrize("attribute_type, value", [
    (IntegerType, "many"), (FloatType, "nan"), (DateType, "31/01/2024"), (STATUS, "LOST")])
def test_a_default_of_another_type_is_refused(tmp_path, attribute_type, value):
    with pytest.raises(InvalidDefaultValueError, match="Item.field"):
        _schema(tmp_path, Class("Item", attributes={Property("field", attribute_type, default_value=value)}))
