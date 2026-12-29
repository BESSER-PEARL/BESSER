"""A str attribute with a max_length becomes ``CharField(max_length=n)``; without one it stays 255."""

import ast
import os

from besser.BUML.metamodel.structural import Class, DomainModel, FloatType, IntegerType, Property, StringType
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
    assert "price =  models.DecimalField(max_digits=10, decimal_places=2)" in code
    assert "whole =  models.DecimalField(max_digits=5, decimal_places=0)" in code
    assert "ratio =  models.FloatField()" in code
