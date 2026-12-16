"""A second generation reuses template code but never the first model's data."""

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel
from besser.generators.java_classes.java_generator import JavaGenerator
from besser.generators.python_classes.python_classes_generator import PythonGenerator
from besser.generators.spring.spring_backend_generator import SpringBackendGenerator


@pytest.mark.parametrize("generator", [PythonGenerator, JavaGenerator, SpringBackendGenerator])
def test_repeated_generation_isolated_by_model(generator, tmp_path, monkeypatch):
    from jinja2 import Environment

    for name in ("FirstEntity", "SecondEntity"):
        out = tmp_path / name
        model = DomainModel("Example", types={Class(name)})
        generator(model, str(out)).generate()
        code = "\n".join(p.read_text(encoding="utf-8") for p in out.rglob("*") if p.suffix in {".java", ".py"})
        assert name in code
        if name == "SecondEntity":
            assert "FirstEntity" not in code
        monkeypatch.setattr(Environment, "compile", lambda *a, **kw: pytest.fail("template recompiled"))
