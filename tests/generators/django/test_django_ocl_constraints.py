"""
Tests for OCL constraint support in the Django generator.

DjangoGenerator reuses the same OCL parser as PydanticGenerator
(besser.generators.pydantic_classes.ocl_utils.build_constraints_map) and emits
a clean() method per constrained class instead of Pydantic's per-field
@field_validator, since Django models validate via clean()/full_clean()
rather than at construction time.

Following the precedent in test_django_self_assoc.py, these tests render
models.py.j2 in-memory and assert on the generated code (string content +
successful compile()) rather than instantiating real Django model instances,
which would require registering a throwaway app with Django's app registry.
"""
import re
import textwrap

from besser.BUML.metamodel.structural import (
    DomainModel,
    Class,
    Property,
    Constraint,
    IntegerType,
    Method,
    Multiplicity,
    StringType,
)
from besser.generators.django import DjangoGenerator
from besser.generators.pydantic_classes.ocl_utils import build_constraints_map


def _render_models(model: DomainModel) -> str:
    """Render models.py.j2 for `model` and return the generated code string."""
    gen = DjangoGenerator(
        model=model,
        project_name="test_project",
        app_name="test_app",
        gui_model=None,
        containerization=False,
    )
    constraints_map = build_constraints_map(model)
    template = gen.env.get_template("models.py.j2")
    return template.render(
        model=model,
        sort_by_timestamp=lambda items: sorted(items, key=lambda a: a.name),
        one_to_one={},
        many_to_many={},
        fkeys={},
        constraints_map=constraints_map,
    )


class _Refused(Exception):
    """Stands in for Django's ValidationError: carries the errors by field."""


def _clean_of(output: str):
    """The generated ``clean()`` as a function of the field values, run without Django."""
    source = textwrap.dedent(re.search(r"^    def clean\(self\):\n(?:(?:    .*)?\n)+", output, re.MULTILINE).group(0))
    base = type("Base", (), {"clean": lambda self: None})
    scope = {"ValidationError": _Refused}
    exec(f"class Model(Base):\n{textwrap.indent(source, '    ')}", {**scope, "Base": base}, scope)
    return lambda **fields: type("Row", (scope["Model"],), fields)().clean()


def _errors(clean, **fields) -> dict:
    try:
        clean(**fields)
    except _Refused as refused:
        return refused.args[0]
    return {}


class TestSimpleConstraint:
    """A single comparison constraint (property op value)."""

    def _model(self):
        age_attr = Property(name="age", type=IntegerType)
        player = Class(name="Player", attributes={age_attr})
        domain_model = DomainModel(
            name="M",
            types={player},
            constraints={
                Constraint(
                    name="min_age",
                    context=player,
                    expression="context Player inv: self.age > 10",
                    language="OCL",
                )
            },
        )
        return domain_model

    def test_generates_clean_method(self):
        output = _render_models(self._model())
        assert "def clean(self):" in output
        assert "super().clean()" in output
        assert "from django.core.exceptions import ValidationError" in output

    def test_condition_matches_ocl_operator(self):
        output = _render_models(self._model())
        assert "if not (self.age > 10):" in output

    def test_compiles_as_valid_python(self):
        output = _render_models(self._model())
        compile(output, "<generated>", "exec")


class TestCompoundConstraint:
    """A compound constraint (property op value and property op value)."""

    def _model(self):
        age_attr = Property(name="age", type=IntegerType)
        match_class = Class(name="Match", attributes={age_attr})
        domain_model = DomainModel(
            name="M",
            types={match_class},
            constraints={
                Constraint(
                    name="range_check",
                    context=match_class,
                    expression="context Match inv: self.age > 10 and self.age < 65",
                    language="OCL",
                )
            },
        )
        return domain_model

    def test_generates_python_expression_branch(self):
        output = _render_models(self._model())
        assert "v = self.age" in output
        assert "if not (v > 10 and v < 65):" in output

    def test_compiles_as_valid_python(self):
        output = _render_models(self._model())
        compile(output, "<generated>", "exec")


class TestMultipleConstraintsSameProperty:
    """Two constraints on the same property must both be checked and both
    accumulate into the same errors[property] list, not overwrite each other."""

    def _model(self):
        age_attr = Property(name="age", type=IntegerType)
        player = Class(name="Player", attributes={age_attr})
        domain_model = DomainModel(
            name="M",
            types={player},
            constraints={
                Constraint(
                    name="min_age",
                    context=player,
                    expression="context Player inv: self.age > 10",
                    language="OCL",
                ),
                Constraint(
                    name="max_age",
                    context=player,
                    expression="context Player inv: self.age < 65",
                    language="OCL",
                ),
            },
        )
        return domain_model

    def test_both_conditions_present(self):
        output = _render_models(self._model())
        assert "if not (self.age > 10):" in output
        assert "if not (self.age < 65):" in output

    def test_uses_setdefault_to_accumulate_errors(self):
        output = _render_models(self._model())
        assert output.count("errors.setdefault('age', [])") == 2

    def test_compiles_as_valid_python(self):
        output = _render_models(self._model())
        compile(output, "<generated>", "exec")


class TestNoConstraints:
    """Classes/models without OCL constraints must not get a clean() method
    or the ValidationError import (avoids unused-import lint noise)."""

    def test_no_clean_method_without_constraints(self):
        plain = Class(name="Plain", attributes={Property(name="x", type=IntegerType)})
        domain_model = DomainModel(name="M", types={plain}, constraints=set())
        output = _render_models(domain_model)
        assert "def clean(self):" not in output
        assert "ValidationError" not in output

    def test_compiles_as_valid_python(self):
        plain = Class(name="Plain", attributes={Property(name="x", type=IntegerType)})
        domain_model = DomainModel(name="M", types={plain}, constraints=set())
        output = _render_models(domain_model)
        compile(output, "<generated>", "exec")


class TestConstraintOnlyAffectsTargetClass:
    """A constraint on one class must not add a clean() method to a sibling
    class in the same domain model."""

    def test_unconstrained_sibling_has_no_clean_method(self):
        age_attr = Property(name="age", type=IntegerType)
        player = Class(name="Player", attributes={age_attr})
        team = Class(name="Team", attributes={Property(name="name", type=StringType)})
        domain_model = DomainModel(
            name="M",
            types={player, team},
            constraints={
                Constraint(
                    name="min_age",
                    context=player,
                    expression="context Player inv: self.age > 10",
                    language="OCL",
                )
            },
        )
        output = _render_models(domain_model)

        # Class order isn't guaranteed, so split on both markers and match by name.
        blocks = re.split(r"(?=^class \w+\()", output, flags=re.MULTILINE)
        player_block = next(b for b in blocks if b.startswith("class Player("))
        team_block = next(b for b in blocks if b.startswith("class Team("))

        assert "def clean(self):" in player_block
        assert "def clean(self):" not in team_block


class TestValueRange:
    """The value range of an int or float attribute is enforced like a hand-written invariant."""

    def _model(self):
        player = Class(name="Player", attributes={
            Property(name="age", type=IntegerType, min_value=0, max_value=130),
            Property(name="score", type=IntegerType, min_value=-5),
        })
        return DomainModel(name="M", types={player})

    def test_clean_checks_the_range(self):
        output = _render_models(self._model())
        assert "def clean(self):" in output
        assert "if not (v >= 0 and v <= 130):" in output
        assert "age must be >= 0 and <= 130" in output
        assert "if not (self.score >= -5):" in output

    def test_compiles_as_valid_python(self):
        compile(_render_models(self._model()), "<models.py>", "exec")

    def test_model_without_range_or_constraint_has_no_clean(self):
        model = DomainModel(name="M", types={Class(name="C", attributes={Property(name="n", type=IntegerType)})})
        assert "def clean(self):" not in _render_models(model)

    def test_clean_lets_null_through_and_refuses_a_value_outside_the_range(self):
        clean = _clean_of(_render_models(self._model()))
        clean(age=30, score=-5)
        clean(age=None, score=None)
        assert set(_errors(clean, age=131, score=None)) == {"age"}
        assert set(_errors(clean, age=None, score=-6)) == {"score"}

    def test_a_multi_valued_or_derived_attribute_gets_no_range_check(self):
        box = Class(name="Box", attributes={
            Property(name="sizes", type=IntegerType, multiplicity=Multiplicity(0, "*"), min_value=0),
            Property(name="total", type=IntegerType, is_derived=True, min_value=0, max_value=9),
        })
        assert "def clean(self):" not in _render_models(DomainModel(name="M", types={box}))


class TestConstraintWithMethods:
    """clean() followed by methods: the first method used to be glued to
    ``raise ValidationError(errors)`` on the same line (SyntaxError)."""

    def _model(self, methods):
        age_attr = Property(name="age", type=IntegerType)
        player = Class(name="Player", attributes={age_attr}, methods=set(methods))
        return DomainModel(
            name="M",
            types={player},
            constraints={
                Constraint(
                    name="min_age",
                    context=player,
                    expression="context Player inv: self.age > 10",
                    language="OCL",
                )
            },
        )

    def test_method_with_code_after_clean_compiles(self):
        birthday = Method(name="birthday", code="def birthday(self):\n    self.age += 1\n    return self.age\n")
        output = _render_models(self._model([birthday]))
        compile(output, "<generated>", "exec")
        assert "            raise ValidationError(errors)\n\n    def birthday(self):" in output

    def test_method_without_code_after_clean_compiles(self):
        output = _render_models(self._model([Method(name="older")]))
        compile(output, "<generated>", "exec")
        assert "    def older(self):" in output
