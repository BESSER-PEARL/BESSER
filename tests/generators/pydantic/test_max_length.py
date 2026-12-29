"""A str attribute with a ``max_length`` refuses a longer value in the Pydantic classes.

The FastAPI backend generator uses the same template, so its Create schemas
carry the limit too.
"""

import importlib.util
import os
import sys

import pytest
from pydantic import ValidationError

from besser.BUML.metamodel.structural import (
    Class, DomainModel, Enumeration, EnumerationLiteral, FloatType, IntegerType, Property, StringType,
)
from besser.generators.pydantic_classes import PydanticGenerator


def _model() -> DomainModel:
    person = Class(name="Person", attributes={
        Property(name="name", type=StringType, max_length=5),
        Property(name="nick", type=StringType, is_optional=True, max_length=3),
        Property(name="bio", type=StringType),
        Property(name="age", type=IntegerType),
    })
    return DomainModel(name="People", types={person})


def _generate(tmpdir, module_name: str, backend: bool, model: DomainModel = None):
    output_dir = tmpdir.mkdir(module_name)
    PydanticGenerator(model=model or _model(), output_dir=str(output_dir), backend=backend).generate()
    path = os.path.join(str(output_dir), "pydantic_classes.py")
    with open(path, encoding="utf-8") as f:
        code = f.read()
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module, code


@pytest.mark.parametrize("backend, cls_name", [(False, "Person"), (True, "PersonCreate")])
def test_a_longer_value_is_refused(tmpdir, backend, cls_name):
    module, code = _generate(tmpdir, f"max_length_module_{backend}", backend)
    cls = getattr(module, cls_name)
    assert "Field(max_length=5)" in code and "Field(max_length=3)" in code

    extra = {} if backend else {"id": 1}  # the plain classes get a generated id
    cls(name="abcde", bio="x" * 1000, age=1, **extra)
    cls(name="ab", nick=None, bio="b", age=1, **extra)
    for payload in ({"name": "abcdef", "bio": "b", "age": 1},
                    {"name": "ab", "nick": "abcd", "bio": "b", "age": 1}):
        with pytest.raises(ValidationError, match="at most"):
            cls(**payload, **extra)


def test_no_length_leaves_the_module_unchanged(tmpdir):
    plain = Class(name="Note", attributes={Property(name="text", type=StringType)})
    output_dir = tmpdir.mkdir("plain_module")
    PydanticGenerator(model=DomainModel(name="N", types={plain}), output_dir=str(output_dir)).generate()
    with open(os.path.join(str(output_dir), "pydantic_classes.py"), encoding="utf-8") as f:
        code = f.read()
    assert "Field" not in code and "Annotated" not in code


@pytest.mark.parametrize("name", ["Field", "Annotated"])
@pytest.mark.parametrize("kind", ["class", "enumeration"])
def test_a_type_of_the_model_named_like_what_the_limit_uses(tmpdir, kind, name):
    """The model's Field hid pydantic's, so the module could not be imported."""
    if kind == "class":
        type_ = Class(name=name, attributes={Property(name="area", type=IntegerType)})
    else:
        type_ = Enumeration(name=name, literals={EnumerationLiteral(name="LAW")})
    # Acre is written after a class of either name.
    acre = Class(name="Acre", attributes={Property(name="label", type=StringType, max_length=5)})
    model = DomainModel(name="Farm", types={type_, acre})
    module, _ = _generate(tmpdir, f"max_length_clash_{kind}_{name}", False, model)

    assert module.Acre(id=1, label="abcde").label == "abcde"
    with pytest.raises(ValidationError, match="at most 5"):
        module.Acre(id=1, label="abcdef")


def _decimal_model() -> DomainModel:
    item = Class(name="Item", attributes={
        Property(name="price", type=FloatType, precision=5, scale=2),
        Property(name="whole", type=FloatType, is_optional=True, precision=3),
        Property(name="ratio", type=FloatType),
    })
    return DomainModel(name="Shop", types={item})


@pytest.mark.parametrize("backend, cls_name", [(False, "Item"), (True, "ItemCreate")])
def test_a_float_that_does_not_fit_the_precision_is_refused(tmpdir, backend, cls_name):
    module, code = _generate(tmpdir, f"decimal_module_{backend}", backend, _decimal_model())
    cls = getattr(module, cls_name)
    assert "AfterValidator" in code

    extra = {} if backend else {"id": 1}  # the plain classes get a generated id
    item = cls(price=999.99, whole=None, ratio=1e30, **extra)
    assert item.price == 999.99 and item.ratio == 1e30
    cls(price=-999.99, whole=999, ratio=0.5, **extra)
    cls(price=19.99, whole=100, ratio=0.5, **extra)
    cls(price=0, ratio=0.5, **extra)
    cls(price=0.1 + 0.2, ratio=0.5, **extra)  # 0.30000000000000004: a sum in another program, not a third digit
    for payload in ({"price": 1000.0}, {"price": 19.999}, {"price": 0.001}, {"price": 1e300}, {"price": 5e-324},
                    {"price": 1.0, "whole": 1000.0}, {"price": 1.0, "whole": 0.5}):
        with pytest.raises(ValidationError, match="must have at most 3 digits before the decimal point and [02] after"):
            cls(ratio=1.0, **payload, **extra)


def test_no_precision_leaves_the_module_unchanged(tmpdir):
    plain = Class(name="Note", attributes={Property(name="ratio", type=FloatType)})
    output_dir = tmpdir.mkdir("plain_float_module")
    PydanticGenerator(model=DomainModel(name="N", types={plain}), output_dir=str(output_dir)).generate()
    with open(os.path.join(str(output_dir), "pydantic_classes.py"), encoding="utf-8") as f:
        code = f.read()
    assert "AfterValidator" not in code and "Annotated" not in code and "_fits_decimal" not in code
