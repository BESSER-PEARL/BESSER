"""A modelled default is written as ``server_default`` too, so the database applies it as well as the ORM."""
import subprocess
import sys

import pytest

from besser.BUML.metamodel.structural import (
    BooleanType, Class, DateTimeType, DomainModel, Enumeration, EnumerationLiteral, IntegerType, Property, StringType,
    TimeType,
)
from besser.generators.sql_alchemy import SQLAlchemyGenerator

_RUN = """
import sql_alchemy as m
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

engine = create_engine("sqlite://")
m.Base.metadata.create_all(engine)
with Session(engine) as session:
    session.execute(text("INSERT INTO book (id) VALUES (1)"))     # the database applies the default
    session.add(m.Book(id=2))                                     # the ORM applies the default
    session.commit()
    rows = session.execute(text('SELECT id, pages, title, "inPrint", state FROM book ORDER BY id')).all()
print([tuple(row) for row in rows])
"""


def _model() -> DomainModel:
    status = Enumeration(name="Status", literals={EnumerationLiteral(name="OPEN"), EnumerationLiteral(name="DONE")})
    book = Class(name="Book", attributes={Property(name="id", type=IntegerType, is_id=True)})
    for name, type_, default in (("pages", IntegerType, "7"), ("title", StringType, "it's"),
                                 ("inPrint", BooleanType, "false"),
                                 ("state", status, "OPEN")):
        attribute = Property(name=name, type=type_)
        attribute.default_value = default
        book.add_attribute(attribute)
    return DomainModel(name="Shop", types={book, status})


def test_the_module_imports_and_both_the_database_and_the_orm_apply_a_default(tmp_path):
    SQLAlchemyGenerator(model=_model(), output_dir=str(tmp_path)).generate()
    code = (tmp_path / "sql_alchemy.py").read_text(encoding="utf-8")
    assert "server_default=" in code and "default=7" in code

    run = subprocess.run([sys.executable, "-c", _RUN], cwd=tmp_path, capture_output=True, text=True, timeout=120)

    assert run.returncode == 0, run.stderr
    expected = (7, "it's", 0, "OPEN")
    assert run.stdout.strip() == str([(1, *expected), (2, *expected)])


@pytest.mark.parametrize("name", ["_text", "_sa_true", "_sa_false", "_sa_literal", "_sa_Grouping"])
def test_an_attribute_named_like_a_helper_of_the_defaults_does_not_hide_it(tmp_path, name):
    book = Class(name="Book", attributes={Property(name="id", type=IntegerType, is_id=True)})
    book.add_attribute(Property(name=name, type=StringType))
    for other, type_, default in (("pages", IntegerType, "7"), ("title", StringType, "x"),
                                  ("inPrint", BooleanType, "true"), ("sold", BooleanType, "false")):
        book.add_attribute(Property(name=other, type=type_, default_value=default))
    SQLAlchemyGenerator(model=DomainModel(name="Shop", types={book}), output_dir=str(tmp_path)).generate()

    namespace = {"__name__": "sql_alchemy"}
    exec((tmp_path / "sql_alchemy.py").read_text(encoding="utf-8"), namespace)

    assert name in namespace["Book"].__table__.columns


@pytest.mark.parametrize("type_, default, wanted", [
    (TimeType, "23:59:59", "datetime.time(23, 59, 59)"),
    (DateTimeType, "2024-01-02T03:04:05", "datetime.datetime(2024, 1, 2, 3, 4, 5)"),
    (DateTimeType, "2024-01-02T03:04:05+02:00", "datetime.datetime(2024, 1, 2, 3, 4, 5)"),
])
def test_a_filter_finds_the_row_that_got_its_time_from_the_database(tmp_path, type_, default, wanted):
    """SQLite compares text, and SQLAlchemy stores a time with its microseconds."""
    book = Class(name="Book", attributes={Property(name="id", type=IntegerType, is_id=True),
                                          Property(name="moment", type=type_, default_value=default)})
    SQLAlchemyGenerator(model=DomainModel(name="Shop", types={book}), output_dir=str(tmp_path)).generate()
    code = f"""
import datetime
import sql_alchemy as m
from sqlalchemy import create_engine, select, text
engine = create_engine("sqlite://")
m.Base.metadata.create_all(engine)
with engine.begin() as connection:
    connection.execute(text("INSERT INTO book (id) VALUES (1)"))
    print(connection.scalars(select(m.Book.id).where(m.Book.moment == {wanted})).all())
"""
    run = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert (run.returncode, run.stdout.strip()) == (0, "[1]"), run.stderr
