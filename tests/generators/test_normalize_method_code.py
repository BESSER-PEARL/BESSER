"""Tests for normalize_method_code: user method bodies embedded in generated files."""
import subprocess
import sys

import pytest

from besser.BUML.metamodel.structural import (
    Class, DomainModel, Method, MethodImplementationType, Parameter, Property, StringType,
)
from besser.generators.python_classes import PythonGenerator
from besser.generators.sql_alchemy import SQLAlchemyGenerator
from besser.generators.structural_utils import normalize_method_code


def test_mixed_tabs_and_spaces_compile():
    # Real-world editor input: tab-indented lines, a stray "spaces+tab" blank
    # line and one 4-space-indented line in the same body (previously an
    # IndentationError that prevented the generated app from starting).
    code = (
        "def pay_invoice(self):\n"
        "\tif self.paid:\n"
        "\t\treturn False\n"
        "    \t\n"
        "\tself.paid = True\n"
        "    self.booking.status = 'confirmed'\n"
        "\treturn True\n"
    )
    out = normalize_method_code(code, "pay_invoice")
    compile(out, "<test>", "exec")
    assert "\t" not in out


def test_broken_code_becomes_commented_stub():
    out = normalize_method_code("def broken(self:\n  return", "broken")
    compile(out, "<test>", "exec")
    assert "NotImplementedError" in out
    assert "# def broken(self:" in out


def test_valid_code_passes_through_unchanged_semantics():
    code = "def ok(self):\n    return 42\n"
    out = normalize_method_code(code, "ok")
    namespace = {}
    exec(compile(out, "<test>", "exec"), namespace)
    class _Obj:  # noqa: N801 - minimal stand-in instance
        pass
    assert namespace["ok"](_Obj()) == 42


def test_empty_code_is_returned_as_is():
    assert normalize_method_code("", "x") == ""
    assert normalize_method_code(None, "x") == ""


def test_the_types_of_a_signature_are_quoted_when_they_are_no_builtins():
    code = ("def greet(self, é: Person, at: datetime.date = None, *more: int,\n"
            "          pair: Dict[\n              str, 'Zoo'] = {}, **rest) -> List[Zoo]:\n"
            "    x: Person = é\n    return x")

    assert normalize_method_code(code, "greet") == (
        "def greet(self, é: 'Person', at: 'datetime.date' = None, *more: int,\n"
        "          pair: \"Dict[str, 'Zoo']\" = {}, **rest) -> 'List[Zoo]':\n"
        "    x: Person = é\n    return x")


@pytest.mark.parametrize("generator, file_name", [(SQLAlchemyGenerator, "sql_alchemy.py"), (PythonGenerator, "classes.py")])
def test_a_method_can_take_and_return_records_of_its_own_and_of_later_classes(generator, file_name, tmp_path):
    """The class is not defined yet while its methods are: the backend stopped at the start with a NameError."""
    person = Class(name="Person", attributes={Property(name="name", type=StringType)})
    zoo = Class(name="Zoo", attributes={Property(name="name", type=StringType)})
    person.methods = {
        Method(name="greet", implementation_type=MethodImplementationType.CODE,
               code="def greet(self, other: Person) -> Zoo:\n    return other.name"),
        Method(name="meet", parameters=[Parameter(name="other", type=person)], type=zoo),
    }
    generator(model=DomainModel(name="Town", types={person, zoo}), output_dir=str(tmp_path)).generate()

    started = subprocess.run([sys.executable, file_name], cwd=tmp_path, capture_output=True, text=True, check=False)
    assert started.returncode == 0, started.stderr
