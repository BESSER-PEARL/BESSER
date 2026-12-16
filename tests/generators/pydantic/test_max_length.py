"""A str attribute with a ``max_length`` refuses a longer value in the Pydantic classes.

The FastAPI backend generator uses the same template, so its Create schemas
carry the limit too.
"""

import importlib.util
import os
import sys

import pytest
from pydantic import ValidationError

from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
from besser.generators.pydantic_classes import PydanticGenerator


def _model() -> DomainModel:
    person = Class(name="Person", attributes={
        Property(name="name", type=StringType, max_length=5),
        Property(name="nick", type=StringType, is_optional=True, max_length=3),
        Property(name="bio", type=StringType),
        Property(name="age", type=IntegerType),
    })
    return DomainModel(name="People", types={person})


def _generate(tmpdir, module_name: str, backend: bool):
    output_dir = tmpdir.mkdir(module_name)
    PydanticGenerator(model=_model(), output_dir=str(output_dir), backend=backend).generate()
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
