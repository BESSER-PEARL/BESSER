"""Every valid model generates a backend that starts, answers its routes and speaks the model's names.

Each case generates a backend from a model with an awkward name in one place, boots it in this process and
calls every route of its contract (``generated_app.py``).
"""
import pytest

from besser.BUML.metamodel.structural import (
    AnyType, BinaryAssociation, BooleanType, Class, DateTimeType, DateType, DomainModel, Enumeration,
    EnumerationLiteral, FloatType, IntegerType, Multiplicity, Property, StringType, TimeDeltaType, TimeType,
)
from besser.generators.backend import BackendGenerator
from tests.generators.backend.generated_app import route_failures

MANY, OPTIONAL = Multiplicity(0, "*"), Multiplicity(0, 1)
TYPES = {type_.name: type_ for type_ in (StringType, IntegerType, FloatType, BooleanType, DateType, DateTimeType,
                                         TimeType, TimeDeltaType, AnyType)}
DEFAULTS = {"str": "x", "int": "3", "float": "1.5", "bool": "true", "date": "2024-01-02",
            "datetime": "2024-01-02T03:04:05", "time": "10:00:00", "timedelta": "P1D", "any": "x"}


def shop(cls="Book") -> DomainModel:
    """A class with an attribute, an enumeration, a many-to-many end and a to-one end."""
    kind = Enumeration("Kind", {EnumerationLiteral("NEW"), EnumerationLiteral("USED")})
    book = Class(cls, attributes={Property("title", StringType), Property("kind", kind)})
    author = Class("Writer", attributes={Property("name", StringType)})
    owner = Class("Shop", attributes={Property("name", StringType)})
    return DomainModel("M", types={book, author, owner, kind}, associations={
        BinaryAssociation("writes", {Property("writers", author, multiplicity=MANY),
                                     Property("books", book, multiplicity=MANY)}),
        BinaryAssociation("sells", {Property("seller", owner, multiplicity=OPTIONAL),
                                    Property("stock", book, multiplicity=MANY)})})


def failures(model, folder) -> list[str]:
    assert model.validate(raise_exception=False)["errors"] == []
    BackendGenerator(model, output_dir=str(folder), tests=True).generate()
    return route_failures(folder)


@pytest.mark.parametrize("name", ["Class", "Return", "Pass", "Import", "With", "Global", "From", "Is"])
def test_class_whose_lower_case_name_is_a_keyword(name, tmp_path):
    assert failures(shop(cls=name), tmp_path) == []
    assert (tmp_path / "routers" / f"{name.lower()}_.py").exists()


def test_every_attribute_type_required_optional_and_with_a_default(tmp_path):
    attributes = {variant: {Property(f"{name}_value", type_, **options(name)) for name, type_ in TYPES.items()}
                  for variant, options in {
                      "Required": lambda name: {},
                      "Optional": lambda name: {"is_optional": True},
                      "Defaulted": lambda name: {"default_value": DEFAULTS[name]}}.items()}
    model = DomainModel("Types", types={Class(f"{variant}Values", attributes=attributes[variant])
                                        for variant in attributes})
    assert failures(model, tmp_path) == []


def test_classes_that_differ_only_in_case_are_refused_before_anything_is_written(tmp_path):
    model = DomainModel("M", types={Class(name, attributes={Property("name", StringType)})
                                    for name in ("Order", "order")})
    with pytest.raises(ValueError, match="Classes 'Order' and 'order' differ only in case.*Rename one"):
        BackendGenerator(model, output_dir=str(tmp_path / "out")).generate()
    assert not (tmp_path / "out").exists()
