"""A str attribute with a max_length becomes ``CharField(max_length=n)``; without one it stays 255."""

import ast
import os

from besser.BUML.metamodel.structural import (
    Class, DomainModel, FloatType, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.django import DjangoGenerator


def _models_py(tmpdir, model: DomainModel) -> str:
    output_dir = tmpdir.mkdir("output")
    DjangoGenerator(model=model, project_name="shop", app_name="shop_app", output_dir=str(output_dir)).generate()
    for root, _, files in os.walk(str(output_dir)):
        if "models.py" in files:
            with open(os.path.join(root, "models.py"), encoding="utf-8") as f:
                return f.read()
    raise AssertionError("no models.py generated")


def test_max_length_reaches_the_char_field(tmpdir):
    item = Class(name="Item", attributes={
        Property(name="code", type=StringType, is_id=True, max_length=20),
        Property(name="name", type=StringType, max_length=50),
        Property(name="note", type=StringType),
        Property(name="qty", type=IntegerType),
    })
    code = _models_py(tmpdir, DomainModel(name="Shop", types={item}))
    ast.parse(code)
    assert "code =  models.CharField(max_length=20, primary_key=True)" in code
    assert "name =  models.CharField(max_length=50)" in code
    assert "note =  models.CharField(max_length=255)" in code


def test_precision_and_scale_reach_the_decimal_field(tmpdir):
    item = Class(name="Item", attributes={
        Property(name="price", type=FloatType, precision=10, scale=2),
        Property(name="whole", type=FloatType, precision=5),
        Property(name="ratio", type=FloatType),
    })
    code = _models_py(tmpdir, DomainModel(name="Shop", types={item}))
    ast.parse(code)
    assert "price =  _DecimalField(max_digits=10, decimal_places=2)" in code
    assert "whole =  _DecimalField(max_digits=5, decimal_places=0)" in code
    assert "ratio =  models.FloatField()" in code


def test_a_float_with_a_precision_is_stored_and_checked_as_it_is_written(run_site):
    """Django refused the float 19.99 (more than 2 decimal places), a price at its maximum of 19.99, and price * 1.1."""
    item = Class(name="Item", attributes={
        Property(name="price", type=FloatType, precision=10, scale=2, max_value=19.99),
        Property(name="sizes", type=FloatType, precision=3, scale=1, multiplicity=Multiplicity(0, "*")),
    })
    result = run_site(DomainModel(name="Shop", types={item}), """
answers = [post("item/add/", price=price, sizes=sizes) for price, sizes in (
    ("19.99", "[1.5]"), ("19.999", "[1.5]"), ("5", "[1.55]"))]
item = Item.objects.get(price=19.99)
item.full_clean()
print(json.dumps([*answers, item.price, item.price * 2, Item.objects.count()]))
""")
    assert result == [302, {"price": ["Ensure that there are no more than 2 decimal places."]},
                      {"sizes": ["Ensure that there are no more than 1 decimal place."]}, 19.99, 39.98, 1]


def test_a_sum_of_floats_is_stored_as_the_api_stores_it(run_site):
    """0.1 + 0.2 has 17 digits in Python: it was refused, and the FastAPI backend takes it as 0.3."""
    item = Class(name="Item", attributes={Property(name="price", type=FloatType, precision=10, scale=2)})
    assert run_site(DomainModel(name="Shop", types={item}), """
item = Item(price=0.1 + 0.2)
item.full_clean()
item.save()
print(json.dumps(Item.objects.get().price))
""") == 0.3
