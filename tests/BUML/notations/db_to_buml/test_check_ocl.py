"""A simple SQL CHECK is read as an OCL constraint; the others stay deviations."""

from besser.BUML.notations.db_to_buml import read_ddl
from besser.BUML.notations.db_to_buml.mapping import DeviationKind, snapshot_to_buml

DDL = """
CREATE TABLE book (
  id INT PRIMARY KEY,
  pages INT,
  title VARCHAR(50),
  CONSTRAINT pages_ok CHECK (pages > 0 AND pages <= 1000),
  CONSTRAINT title_or CHECK (title = 'a' OR pages = 1)
);
"""


def _recover():
    return snapshot_to_buml(read_ddl(DDL, dialect="mysql"))


def test_simple_check_becomes_ocl_constraint():
    recovery = _recover()
    constraints = {c.name: c for c in recovery.model.constraints}
    assert set(constraints) == {"pages_ok"}
    constraint = constraints["pages_ok"]
    assert constraint.language == "OCL"
    assert constraint.context.name == "book"
    assert constraint.expression == "context book inv pages_ok: self.pages > 0 and self.pages <= 1000"
    assert constraint.id == "db:check:book:pages_ok"


def test_complex_check_is_a_deviation_with_its_reason():
    checks = [d for d in _recover().deviations if d.kind == DeviationKind.CHECK]
    assert len(checks) == 1
    assert "title_or" in checks[0].detail or "OR" in checks[0].detail
