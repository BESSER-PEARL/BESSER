"""Generated signatures should reflect the current owner of each member."""

import ast

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, Method, Parameter, StringType
from besser.generators.python_classes.python_classes_generator import PythonGenerator

pytestmark = pytest.mark.integration


def test_generated_methods_after_transfers(tmp_path):
    value = Parameter("value", StringType)
    read = Method("read", parameters=[value])
    source = Class("Source", methods={read})
    target = Class("Target")
    target.methods = source.methods
    write = Method("write")
    target.add_method(write)
    write.add_parameter(value)

    model = DomainModel("Example", types={source, target})
    PythonGenerator(model, str(tmp_path)).generate()
    tree = ast.parse((tmp_path / "classes.py").read_text(encoding="utf-8"))
    signatures = {
        (cls.name, method.name): [arg.arg for arg in method.args.args]
        for cls in tree.body if isinstance(cls, ast.ClassDef)
        for method in cls.body if isinstance(method, ast.FunctionDef) and method.name in {"read", "write"}
    }
    assert signatures == {("Target", "read"): ["self"], ("Target", "write"): ["self", "value"]}
