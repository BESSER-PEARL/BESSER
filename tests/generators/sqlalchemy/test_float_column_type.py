"""A float keeps its cents: MySQL stores FLOAT with 7 digits, so 199999.99 was read as 200000."""

import re

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, FloatType, IntegerType, Property
from besser.generators.sql import SQLGenerator
from besser.generators.sql_alchemy import SQLAlchemyGenerator


def _model(type_):
    return DomainModel("Shop", types={Class("Bill", {Property("total", type_, min_value=1, default_value=2)})})


@pytest.mark.parametrize("dialect, column", [
    ("mysql", "DOUBLE"), ("mariadb", "DOUBLE"), ("sqlite", "FLOAT"), ("postgresql", "FLOAT"), ("mssql", "FLOAT"),
    ("oracle", "FLOAT")])
def test_the_column_holds_a_python_float(tmp_path, dialect, column):
    SQLGenerator(_model(FloatType), output_dir=str(tmp_path), sql_dialect=dialect).generate()
    sql = (tmp_path / f"tables_{dialect}.sql").read_text(encoding="utf-8")
    assert re.search(r"total (\w+)", sql)[1] == column


def test_a_model_without_a_float_keeps_its_file(tmp_path):
    SQLAlchemyGenerator(_model(IntegerType), output_dir=str(tmp_path)).generate()
    assert "Double" not in (tmp_path / "sql_alchemy.py").read_text(encoding="utf-8")
