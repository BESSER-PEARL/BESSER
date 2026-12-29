"""A ``float`` attribute with a (precision, scale) is a DECIMAL column whose values stay Python floats."""

import importlib.util
import os
import sys

import pytest
from sqlalchemy import DECIMAL, Float, create_engine
from sqlalchemy.dialects import mssql, mysql, oracle, postgresql, sqlite
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateTable

from besser.BUML.metamodel.structural import Class, DomainModel, FloatType, IntegerType, Multiplicity, Property
from besser.generators.sql_alchemy import SQLAlchemyGenerator


def _model() -> DomainModel:
    item = Class(name="Item", attributes={
        Property(name="id", type=IntegerType, is_id=True),
        Property(name="price", type=FloatType, precision=10, scale=2),
        Property(name="ratio", type=FloatType, precision=5),
        Property(name="note", type=FloatType, precision=6, scale=3, multiplicity=Multiplicity(0, 1)),
        Property(name="weight", type=FloatType),
    })
    return DomainModel(name="Shop", types={item})


def _generate(tmpdir, module_name: str):
    output_dir = tmpdir.mkdir(module_name)
    SQLAlchemyGenerator(model=_model(), output_dir=str(output_dir)).generate(dbms="sqlite")
    path = os.path.join(str(output_dir), "sql_alchemy.py")
    with open(path, encoding="utf-8") as file:
        code = file.read()
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return code, module


def test_the_module_writes_decimal_with_precision_and_scale(tmpdir):
    code, module = _generate(tmpdir, "decimal_text_module")
    assert "DECIMAL as Decimal_" in code
    assert "Decimal_(10, 2, asdecimal=False)" in code
    assert "Decimal_(5, 0, asdecimal=False)" in code
    assert "Decimal_(6, 3, asdecimal=False)" in code
    columns = module.Base.metadata.tables["item"].c
    assert isinstance(columns.price.type, DECIMAL)
    assert (columns.price.type.precision, columns.price.type.scale) == (10, 2)
    assert (columns.ratio.type.precision, columns.ratio.type.scale) == (5, 0)
    assert columns.price.type.asdecimal is False


def test_a_float_without_a_precision_stays_a_float(tmpdir):
    _, module = _generate(tmpdir, "decimal_plain_module")
    weight = module.Base.metadata.tables["item"].c.weight
    assert isinstance(weight.type, Float) and not isinstance(weight.type, DECIMAL)


@pytest.mark.parametrize("dialect, decimal", [
    (postgresql, "DECIMAL(10, 2)"), (mysql, "DECIMAL(10, 2)"), (mssql, "DECIMAL(10, 2)"),
    (oracle, "DECIMAL(10, 2)"), (sqlite, "DECIMAL(10, 2)"),
])
def test_the_ddl_follows_the_dialect(tmpdir, dialect, decimal):
    _, module = _generate(tmpdir, f"decimal_ddl_{dialect.__name__.rpartition('.')[2]}")
    ddl = str(CreateTable(module.Base.metadata.tables["item"]).compile(dialect=dialect.dialect()))
    assert f"price {decimal} NOT NULL" in ddl
    assert f"weight {'DOUBLE' if dialect is mysql else 'FLOAT'} NOT NULL" in ddl


def test_a_name_decimal_underscore_cannot_be_a_class_name():
    assert "Decimal_" in SQLAlchemyGenerator.RESERVED_NAMES


def test_sqlite_round_trip_returns_floats(tmpdir):
    _, module = _generate(tmpdir, "decimal_round_trip_module")
    engine = create_engine("sqlite://")
    module.Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(module.Item(price=12.34, ratio=7, weight=1.5))
        session.commit()
        item = session.query(module.Item).one()
        assert item.price == 12.34 and isinstance(item.price, float)
        assert item.ratio == 7  # SQLite stores a whole value of a scale 0 column as an integer
        assert isinstance(item.weight, float)
        assert item.note is None
