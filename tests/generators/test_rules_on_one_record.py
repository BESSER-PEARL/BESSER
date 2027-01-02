"""A rule on the attributes of one record gives the same verdicts in the FastAPI, Pydantic and Django code."""

import importlib.util
import json
import sys

import pytest

from besser.BUML.metamodel.structural import (
    BooleanType, Class, Constraint, DateType, DomainModel, Enumeration, EnumerationLiteral, FloatType, IntegerType,
    Property, StringType,
)
from besser.generators.pydantic_classes import PydanticGenerator
from tests.generators.backend.conftest import run_generated_backend  # noqa: F401 (a fixture)
from tests.generators.django.test_django_models_run import _run

RECORD = {"name": "Bob", "a": 5, "b": 3, "f": 1.5, "active": True, "status": "open", "d1": "2024-01-01",
          "d2": "2024-02-01", "o": None, "note": None}

# (rule, the changes of RECORD that keep it, those that break it)
RULES = [
    # `<` binds tighter than `=`, which binds tighter than the logical operators
    ("self.active = self.a > 4", [{}, {"a": 1, "active": False}], [{"a": 1}]),
    ("self.active <> self.a > 100", [{}], [{"active": False}]),
    ("self.a > self.b = self.active", [{}], [{"active": False}]),
    ("self.active or self.a > 4 and self.b > 4", [{}, {"active": False, "b": 5}], [{"active": False}]),
    ("not self.active implies self.a > 4", [{}, {"active": False}], [{"active": False, "a": 1}]),
    ("self.active xor self.a > 100", [{}], [{"a": 101}]),
    ("if self.active then self.a > 4 else self.b > 4 endif", [{}, {"active": False, "b": 5}], [{"a": 1}, {"active": False}]),
    ("let t : int = self.a + self.b in t < 10", [{}], [{"a": 8}]),
    ("self.active or self.a > 100 xor self.b > 2", [{"b": 1}], [{}]),
    # Text
    ("self.name.size() > 2", [{}], [{"name": "Bo"}]),
    ("self.name.toUpper() = 'BOB'", [{}], [{"name": "Al"}]),
    ("self.name.toLower() <> self.name", [{}], [{"name": "bob"}]),
    ("self.name.concat('!') <> 'Al!' and self.name.indexOf('x') = 0", [{}], [{"name": "Al"}, {"name": "Max"}]),
    ("self.name.matches('[A-Z][a-z]+') implies self.a > 4", [{}, {"name": "al", "a": 1}], [{"a": 1}]),
    # Enumerations
    ("self.status = Status::open", [{}], [{"status": "closed"}]),
    ("self.status <> Status::closed", [{}], [{"status": "closed"}]),
    ("self.status = Status::closed implies self.a > 10", [{}, {"status": "closed", "a": 11}], [{"status": "closed"}]),
    ("Set{Status::open, Status::paid}->includes(self.status)", [{}], [{"status": "closed"}]),
    # Empty values: an operation on one leaves the rule undefined, and the record is accepted
    ("self.o <> null", [{"o": 1}], [{}]),
    ("self.o <> null implies self.o > 3", [{}, {"o": 4}], [{"o": 1}]),
    ("self.o = null or self.o > 3", [{}, {"o": 4}], [{"o": 1}]),
    ("self.o.oclIsUndefined() or self.o > 3", [{}, {"o": 4}], [{"o": 1}]),
    ("self.a > self.o", [{}, {"o": 1}], [{"o": 9}]),
    ("self.o.abs() < 3", [{}, {"o": -2}], [{"o": -4}]),
    ("self.note.size() > 2", [{}, {"note": "long"}], [{"note": "ab"}]),
    ("self.note.toUpper() = 'AB'", [{}, {"note": "ab"}], [{"note": "c"}]),
    # Numbers
    ("self.a.mod(2) = 1", [{}], [{"a": 4}]),
    ("self.a.mod(3) = -1 and self.a.div(3) = -2", [{"a": -7}], [{}]),
    ("self.a / 2 > 2", [{}], [{"a": 4}]),
    ("self.a / self.b > 1", [{}, {"b": 0}], [{"a": 3}]),
    ("self.a.div(self.b) = -2 and self.a.mod(self.b) = 1", [{"a": 7, "b": -3}, {"b": 0}], [{}, {"a": -7}]),
    ("self.a.max(self.b) < 7", [{}], [{"b": 9}]),
    ("self.f * 2 = 3", [{}], [{"f": 1.4}]),
    ("self.f * 100 = 110", [{"f": 1.1}], [{}]),  # 110.00000000000001 in Python
    ("self.f * 100 <= 110 and self.a > 0", [{"f": 1.1}], [{}, {"f": 1.1, "a": 0}]),
    # Days
    ("self.d1 < self.d2", [{}], [{"d1": "2025-01-01"}]),
    ("self.d1 >= Date::today()", [{"d1": "2099-01-01"}], [{}]),
    ("self.d1 > '2023-12-31'", [{}], [{"d1": "2023-12-31"}]),
]
IDS = [rule for rule, _, _ in RULES]
#: Per rule, whether each record is accepted, as every generator must have it.
EXPECTED = [[True] * len(kept) + [False] * len(broken) for _, kept, broken in RULES]
RECORDS = [[{**RECORD, **changes} for changes in (*kept, *broken)] for _, kept, broken in RULES]


def _model(rules):
    """One class ``K<n>`` per rule."""
    status = Enumeration("Status", {EnumerationLiteral(name) for name in ("open", "closed", "paid")})
    types, constraints = {status}, set()
    for number, rule in enumerate(rules):
        cls = Class(f"K{number}", attributes={
            Property("name", StringType), Property("a", IntegerType), Property("b", IntegerType), Property("f", FloatType),
            Property("active", BooleanType), Property("status", status), Property("d1", DateType), Property("d2", DateType),
            Property("o", IntegerType, is_optional=True), Property("note", StringType, is_optional=True)})
        types.add(cls)
        constraints.add(Constraint(f"r{number}", cls, f"context K{number} inv r{number}: {rule}", "OCL"))
    return DomainModel("Shop", types=types, constraints=constraints)


def _wrong(verdicts) -> list:
    return [(rule, got) for rule, got, expected in zip(IDS, verdicts, EXPECTED) if got != expected]


def _load(path):
    spec = importlib.util.spec_from_file_location("generated_classes", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_pydantic_classes(tmp_path):
    PydanticGenerator(model=_model(IDS), output_dir=str(tmp_path)).generate()
    assert "NOT enforced" not in (tmp_path / "pydantic_classes.py").read_text(encoding="utf-8")
    module = _load(tmp_path / "pydantic_classes.py")

    def accepted(number, record):
        try:
            getattr(module, f"K{number}")(id=1, **record)
        except ValueError as error:
            assert error.error_count() == 1 and error.errors()[0]["type"] == "value_error", error
            return False
        return True

    assert _wrong([[accepted(number, record) for record in records] for number, records in enumerate(RECORDS)]) == []


def test_django_models(tmp_path):
    verdicts = _run(tmp_path, _model(IDS), f"records = json.loads({json.dumps(RECORDS)!r})\n" + """
print(json.dumps([[not errors(globals()[f"K{number}"](**record)) for record in rows]
                  for number, rows in enumerate(records)]))
""")
    assert _wrong(verdicts) == []


def test_fastapi_backend(run_generated_backend):
    verdicts = run_generated_backend(_model(IDS), f"records = json.loads({json.dumps(RECORDS)!r})\n" + """
answers = [[client.post(f"/k{number}/", json=record).status_code for record in rows]
           for number, rows in enumerate(records)]
assert {status for row in answers for status in row} <= {200, 422}, answers
print(json.dumps([[status == 200 for status in row] for row in answers]))
""")
    assert _wrong(verdicts) == []


@pytest.mark.parametrize("rule", [
    "self.name.substring(1, 1) = 'B'",  # undefined for a short name, which plain Python would not say
    "K0.allInstances()->isUnique(name)",
])
def test_a_rule_beyond_one_record_is_told(tmp_path, rule):
    PydanticGenerator(model=_model([rule]), output_dir=str(tmp_path)).generate()
    source = (tmp_path / "pydantic_classes.py").read_text(encoding="utf-8")
    assert "TODO: OCL constraint 'r0' is NOT enforced in this file." in source
    _load(tmp_path / "pydantic_classes.py")
