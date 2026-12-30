"""A ``float`` attribute with a (precision, scale) is a DECIMAL column whose values stay Python floats."""

import importlib.util
import os
import sys

import pytest
from sqlalchemy import DECIMAL, Float, create_engine
from sqlalchemy.dialects import mssql, mysql, oracle, postgresql, sqlite
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateTable

from besser.BUML.metamodel.structural import (
    Class, DomainModel, FloatType, Generalization, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.python_names import UnusableModelError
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
    assert "mapped_column(_Decimal(10, 2))" in code
    assert "mapped_column(_Decimal(5, 0))" in code
    assert "mapped_column(_Decimal(6, 3), nullable=True)" in code
    columns = module.Base.metadata.tables["item"].c
    assert isinstance(columns.price.type.impl, DECIMAL)
    assert (columns.price.type.precision, columns.price.type.scale) == (10, 2)
    assert (columns.ratio.type.precision, columns.ratio.type.scale) == (5, 0)


def test_a_float_without_a_precision_stays_a_float(tmpdir):
    _, module = _generate(tmpdir, "decimal_plain_module")
    weight = module.Base.metadata.tables["item"].c.weight
    assert isinstance(weight.type, Float) and not isinstance(weight.type, DECIMAL)


def test_a_model_without_a_precision_gives_the_module_it_gave_before(tmpdir):
    """No import and no type for it, and ``Decimal_`` stays a name that a class can have."""
    money = Class(name="Decimal_", attributes={Property(name="amount", type=FloatType)})
    SQLAlchemyGenerator(model=DomainModel(name="Bank", types={money}), output_dir=str(tmpdir)).generate()
    code = tmpdir.join("sql_alchemy.py").read_text("utf-8")
    assert "DECIMAL" not in code and "_Decimal(" not in code and "class Decimal_(Base):" in code


@pytest.mark.parametrize("dialect, decimal", [
    (postgresql, "DECIMAL(10, 2)"), (mysql, "DECIMAL(10, 2)"), (mssql, "DECIMAL(10, 2)"),
    (oracle, "DECIMAL(10, 2)"), (sqlite, "DECIMAL(10, 2)"),
])
def test_the_ddl_follows_the_dialect(tmpdir, dialect, decimal):
    _, module = _generate(tmpdir, f"decimal_ddl_{dialect.__name__.rpartition('.')[2]}")
    ddl = str(CreateTable(module.Base.metadata.tables["item"]).compile(dialect=dialect.dialect()))
    assert f"price {decimal} NOT NULL" in ddl
    assert f"weight {'DOUBLE' if dialect is mysql else 'FLOAT'} NOT NULL" in ddl


def test_sqlite_round_trip_returns_floats(tmpdir):
    _, module = _generate(tmpdir, "decimal_round_trip_module")
    engine = create_engine("sqlite://")
    module.Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(module.Item(price=12.34, ratio=7, weight=1.5))
        session.commit()
        item = session.query(module.Item).one()
        assert item.price == 12.34 and isinstance(item.price, float)
        assert item.ratio == 7 and isinstance(item.ratio, float)  # SQLite reads a whole number as an int
        assert isinstance(item.weight, float)
        assert item.note is None


@pytest.mark.parametrize("given, stored", [
    (19.99, 19.99), (0.1 + 0.2, 0.3), (12, 12.0), (99999999.99, 99999999.99), (-0.01, -0.01), (0, 0.0), (1.239, 1.24)])
def test_sqlite_keeps_a_price_to_the_cent(tmpdir, given, stored):
    """SQLite itself keeps every digit, whatever the column says."""
    _, module = _generate(tmpdir, "decimal_cent_module")
    engine = create_engine("sqlite://")
    module.Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(module.Item(price=given, ratio=1, weight=given))
        session.commit()
        item = session.query(module.Item).filter(module.Item.price == stored).one()
        assert item.price == stored and isinstance(item.price, float)
        assert item.weight == given  # a plain float keeps its digits
        assert float(session.query(module.Item.price * 1.055).scalar()) == pytest.approx(stored * 1.055)


def test_an_inherited_price_has_its_digits_in_the_table_that_holds_it(tmpdir):
    """The columns of an abstract class are in the table of each subclass."""
    item = Class(name="Item", is_abstract=True, attributes={
        Property(name="price", type=FloatType, precision=10, scale=2, default_value=1.5)})
    book = Class(name="Book", attributes={Property(name="title", type=StringType)})
    model = DomainModel(name="Shop", types={item, book}, generalizations={Generalization(general=item, specific=book)})
    SQLAlchemyGenerator(model=model, output_dir=str(tmpdir)).generate()
    spec = importlib.util.spec_from_file_location("decimal_inherited_module", str(tmpdir.join("sql_alchemy.py")))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    ddl = str(CreateTable(module.Base.metadata.tables["book"]).compile(dialect=postgresql.dialect()))
    assert "price DECIMAL(10, 2) DEFAULT 1.5 NOT NULL" in ddl


@pytest.mark.parametrize("dbms, most", [("mssql", (38, 38)), ("oracle", (38, 38)), ("mysql", (65, 30)),
                                        ("mariadb", (65, 38)), ("postgresql", (1000, 1000))])
def test_more_digits_than_the_database_takes_are_refused(tmp_path, dbms, most):
    """The script had them, and the database refused its CREATE TABLE."""
    def generate(precision, scale, **options):
        item = Class("Item", attributes={Property("price", FloatType, precision=precision, scale=scale, **options)})
        SQLAlchemyGenerator(DomainModel("Shop", types={item}), output_dir=str(tmp_path)).generate(dbms=dbms)

    generate(*most)
    generate(most[0] + 1, 2, multiplicity=Multiplicity(0, "*"))  # a text column
    for digits in ((most[0] + 1, 2), (most[0], most[1] + 1) if most[1] < most[0] else (most[0] + 1, most[1] + 1)):
        with pytest.raises(UnusableModelError, match=rf"Item\.price is a float\({digits[0]},{digits[1]}\), and a column of "
                                                     rf"{dbms} has at most {most[0]} digits, {most[1]} of them"):
            generate(*digits)


def test_sqlite_takes_any_number_of_digits(tmp_path):
    item = Class("Item", attributes={Property("price", FloatType, precision=2000, scale=50)})
    SQLAlchemyGenerator(DomainModel("Shop", types={item}), output_dir=str(tmp_path)).generate(dbms="sqlite")
    assert "_Decimal(2000, 50)" in (tmp_path / "sql_alchemy.py").read_text(encoding="utf-8")
