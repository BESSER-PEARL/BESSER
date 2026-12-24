"""A ``str`` attribute holds text of any length; a key column keeps a bounded type.

Imports the generated module and checks the column types, then compiles the
DDL for PostgreSQL and MySQL, which enforce a VARCHAR length.
"""

import importlib.util
import os
import sys

import pytest
from sqlalchemy import String, Text
from sqlalchemy.dialects import mssql, mysql, oracle, postgresql
from sqlalchemy.schema import CreateTable

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, Constraint, DomainModel, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.sql_alchemy import SQLAlchemyGenerator


def _library_model() -> DomainModel:
    author = Class(name="Author")
    author.attributes = {
        Property(name="code", type=StringType, is_id=True),
        Property(name="name", type=StringType),
    }
    book = Class(name="Book")
    book.attributes = {
        Property(name="id", type=IntegerType, is_id=True),
        Property(name="isbn", type=StringType, is_external_id=True),
        Property(name="title", type=StringType),
        Property(name="summary", type=StringType, multiplicity=Multiplicity(0, 1)),
    }
    tag = Class(name="Tag")
    tag.attributes = {Property(name="label", type=StringType, is_id=True)}
    writes = BinaryAssociation(name="Writes", ends={
        Property(name="author", type=author, multiplicity=Multiplicity(1, 1)),
        Property(name="books", type=book, multiplicity=Multiplicity(0, "*")),
    })
    tagged = BinaryAssociation(name="Tagged", ends={
        Property(name="tags", type=tag, multiplicity=Multiplicity(0, "*")),
        Property(name="tagged", type=book, multiplicity=Multiplicity(0, "*")),
    })
    not_draft = Constraint(name="notDraft", context=book, language="OCL",
                           expression="context Book inv: self.title <> 'draft'")
    return DomainModel(name="Library", types={author, book, tag}, associations={writes, tagged},
                       constraints={not_draft})


def _import_generated(tmpdir, module_name: str, model: DomainModel = None):
    output_dir = tmpdir.mkdir(module_name)
    SQLAlchemyGenerator(model=model or _library_model(), output_dir=str(output_dir)).generate(
        dbms="sqlite", ocl_check_constraints=True)
    spec = importlib.util.spec_from_file_location(module_name, os.path.join(str(output_dir), "sql_alchemy.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_plain_string_attributes_are_unbounded_text(tmpdir):
    module = _import_generated(tmpdir, "string_text_module")
    book = module.Base.metadata.tables["book"]
    author = module.Base.metadata.tables["author"]

    for column in (book.c.title, book.c.summary, author.c.name):
        assert isinstance(column.type, Text), f"{column} is {column.type!r}"

    ddl = str(CreateTable(book).compile(dialect=postgresql.dialect()))
    assert "title TEXT NOT NULL" in ddl
    assert "VARCHAR(100)" not in ddl


def test_key_string_columns_keep_an_indexable_length(tmpdir):
    """MySQL cannot index a TEXT column without a prefix length, so primary
    keys, unique columns and the foreign keys that reference them stay VARCHAR."""
    module = _import_generated(tmpdir, "string_key_module")

    keyed = []
    for table in module.Base.metadata.sorted_tables:
        unique_columns = {
            column.name
            for constraint in table.constraints if constraint.__class__.__name__ == "UniqueConstraint"
            for column in constraint.columns
        }
        for column in table.columns:
            if column.primary_key or column.unique or column.name in unique_columns or column.foreign_keys:
                keyed.append(column)
                assert not isinstance(column.type, Text), f"{table.name}.{column.name} is {column.type!r}"
        ddl = str(CreateTable(table).compile(dialect=mysql.dialect()))
        assert "VARCHAR(100)" not in ddl

    tables = module.Base.metadata.tables
    for column in (tables["author"].c.code, tables["book"].c.isbn, tables["tag"].c.label):
        assert isinstance(column.type, String) and column.type.length == 255
    assert {f"{c.table.name}.{c.name}" for c in keyed} >= {
        "author.code", "book.isbn", "book.author_id", "tag.label", "tagged.tags",
    }


def test_oracle_stores_plain_strings_as_comparable_varchar2(tmpdir):
    """Oracle's TEXT is a CLOB, which a CHECK constraint, an equality filter or an
    ORDER BY cannot compare (ORA-00932), so Oracle gets VARCHAR2(4000) instead."""
    module = _import_generated(tmpdir, "string_oracle_module")
    book = module.Base.metadata.tables["book"]

    ddl = str(CreateTable(book).compile(dialect=oracle.dialect()))
    title = next(line for line in ddl.splitlines() if line.strip().startswith("title "))
    assert "VARCHAR2(4000" in title
    assert "CLOB" not in ddl
    assert "CHECK (title != 'draft')" in ddl


def _length_model() -> DomainModel:
    author = Class(name="Author")
    author.attributes = {
        Property(name="code", type=StringType, is_id=True, max_length=20),
        Property(name="name", type=StringType, max_length=50),
        Property(name="bio", type=StringType),
    }
    book = Class(name="Book")
    book.attributes = {
        Property(name="id", type=IntegerType, is_id=True),
        Property(name="isbn", type=StringType, is_external_id=True, max_length=13),
        Property(name="title", type=StringType, max_length=100),
        Property(name="label", type=StringType, is_external_id=True),
    }
    writes = BinaryAssociation(name="Writes", ends={
        Property(name="author", type=author, multiplicity=Multiplicity(1, 1)),
        Property(name="books", type=book, multiplicity=Multiplicity(0, "*")),
    })
    return DomainModel(name="Lengths", types={author, book}, associations={writes})


def _import_length_model(tmpdir, module_name: str, dbms: str = "sqlite"):
    output_dir = tmpdir.mkdir(module_name)
    SQLAlchemyGenerator(model=_length_model(), output_dir=str(output_dir)).generate(dbms=dbms)
    spec = importlib.util.spec_from_file_location(module_name, os.path.join(str(output_dir), "sql_alchemy.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_max_length_gives_a_bounded_string(tmpdir):
    module = _import_length_model(tmpdir, "string_length_module")
    tables = module.Base.metadata.tables
    for column, length in ((tables["author"].c.name, 50), (tables["book"].c.title, 100)):
        assert isinstance(column.type, String) and not isinstance(column.type, Text)
        assert column.type.length == length
    assert isinstance(tables["author"].c.bio.type, Text)

    for dialect in (postgresql.dialect(), mysql.dialect()):
        ddl = str(CreateTable(tables["book"]).compile(dialect=dialect))
        assert "title VARCHAR(100) NOT NULL" in ddl


def test_key_columns_use_their_own_length_or_255(tmpdir):
    module = _import_length_model(tmpdir, "string_key_length_module")
    tables = module.Base.metadata.tables
    assert tables["author"].c.code.type.length == 20
    assert tables["book"].c.isbn.type.length == 13
    assert tables["book"].c.label.type.length == 255  # a key without a length keeps the default
    # The foreign key that references the key keeps its length
    assert tables["book"].c.author_id.type.length == 20


def test_max_length_applies_on_oracle_too(tmpdir):
    # The module is imported with sqlite (no Oracle driver needed); the column types do not depend on the DBMS.
    module = _import_length_model(tmpdir, "string_length_oracle_module")
    tables = module.Base.metadata.tables
    ddl = str(CreateTable(tables["book"]).compile(dialect=oracle.dialect()))
    title = next(line for line in ddl.splitlines() if line.strip().startswith("title "))
    assert "VARCHAR2(100" in title
    author = str(CreateTable(tables["author"]).compile(dialect=oracle.dialect()))
    bio = next(line for line in author.splitlines() if line.strip().startswith("bio "))
    assert "VARCHAR2(4000" in bio


@pytest.mark.parametrize("dialect, code, body", [
    (mysql, "VARCHAR(768)", "TEXT"),
    (mssql, "VARCHAR(900)", "TEXT"),  # VARCHAR(max) once connected to SQL Server 2012 or later
    (oracle, "VARCHAR2(4000 CHAR)", "VARCHAR2(4000 CHAR)"),
    (postgresql, "VARCHAR(5000)", "VARCHAR(20000)"),
])
def test_a_length_a_database_cannot_hold_is_limited_there_whatever_the_dbms(tmpdir, dialect, code, body):
    """A backend generated with the default dbms can be pointed at MySQL with DATABASE_URL."""
    note = Class(name="Note", attributes={
        Property(name="code", type=StringType, is_id=True, max_length=5000),
        Property(name="body", type=StringType, max_length=20000)})
    page = Class(name="Page", attributes={Property(name="number", type=IntegerType)})
    pages = BinaryAssociation(name="Pages", ends={
        Property(name="note", type=note, multiplicity=Multiplicity(1, 1)),
        Property(name="pages", type=page, multiplicity=Multiplicity(0, "*"))})
    module = _import_generated(tmpdir, f"string_limit_{dialect.__name__.rpartition('.')[2]}", DomainModel(
        name="Notes", types={note, page}, associations={pages}))
    tables = module.Base.metadata.tables

    ddl = "".join(str(CreateTable(tables[name]).compile(dialect=dialect.dialect())) for name in ("note", "page"))
    assert f"code {code} NOT NULL" in ddl
    assert f"note_id {code} NOT NULL" in ddl
    assert f"body {body} NOT NULL" in ddl
