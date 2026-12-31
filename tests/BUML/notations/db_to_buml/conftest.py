"""Shared fixtures of the db_to_buml tests."""
import tempfile
from pathlib import Path

import pytest

from besser.BUML.notations.db_to_buml.attribution import attribute
from besser.BUML.notations.db_to_buml.extractors.ddl import read_ddl
from besser.BUML.notations.db_to_buml.features import assess
from besser.generators.sql import SQLGenerator

SQL_PATH = ("sql", "sqlalchemy", "pydantic", "rest_api", "backend", "web_app")


def regenerated_schema(model):
    """The SQLite schema the SQL generator writes for ``model``, read back."""
    with tempfile.TemporaryDirectory(prefix="besser_") as scratch:
        SQLGenerator(model, scratch, sql_dialect="sqlite").generate()
        return read_ddl(next(Path(scratch).glob("*.sql")).read_text(encoding="utf-8"), dialect="sqlite",
                        name="generated.sql")


@pytest.fixture
def assessed():
    """``assessed(result, editor=None)``: the assessment of an import from the SQL round trip alone. The SQL
    generator is observed; the other generators' files are not read here (the backend's probes do that), so they are
    ``untested``."""
    def build(result, editor=None):
        attribution = attribute(result.snapshot, result.model, result.deviations, regenerated_schema(result.model))
        return assess(result.snapshot, attribution, SQL_PATH, result.trace, editor)
    return build
