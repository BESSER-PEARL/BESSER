"""Method code comes back exactly as written, whatever its last character is.

The code is written as a ``\"\"\"`` literal. A final ``"`` merged with the closing
delimiter: ``return "hi"`` gave a file that neither runs nor imports, and code
ending in ``""`` lost both quotes without an error.
"""
import runpy

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, Method
from besser.utilities.buml_code_builder.domain_model_builder import domain_model_to_code
from besser.utilities.web_modeling_editor.backend.services.converters import parse_buml_content

HEAD = "def greet(self):\n    return "


def _only_method_code(model):
    [cls] = model.get_classes()
    [method] = cls.methods
    return method.code


@pytest.mark.parametrize("code", [
    HEAD + '"hi"',
    HEAD + '""',
    HEAD + '"""hi"""',
    HEAD + '"hi"\n',
    HEAD + '1  # \\',
    HEAD + "'hi'",
], ids=["quote", "two-quotes", "three-quotes", "newline", "backslash", "single-quote"])
def test_method_code_survives_a_run_and_an_import(code, tmp_path):
    model = DomainModel(name="M", types={Class(name="Greeter", methods={Method(name="greet", code=code)})})
    path = tmp_path / "model.py"
    domain_model_to_code(model, str(path))

    assert _only_method_code(runpy.run_path(str(path))["domain_model"]) == code
    assert _only_method_code(parse_buml_content(path.read_text(encoding="utf-8"))) == code
