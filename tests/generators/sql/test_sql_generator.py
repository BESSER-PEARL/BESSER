import contextlib
import re
import os
import sqlite3
import pytest
from besser.generators.sql import SQLGenerator
from besser.BUML.metamodel.structural import (
    Class, DomainModel, DateType, DateTimeType, TimeType, StringType, IntegerType, BooleanType, Constraint,
    FloatType, Property, BinaryAssociation, Generalization, Multiplicity, Enumeration, EnumerationLiteral
)


# Use the shared library_book_author_model fixture from tests/conftest.py
# (aliased to domain_model via indirect parametrization for minimal diff)


@pytest.fixture
def domain_model(library_book_author_model):
    """Alias the shared fixture so existing test signatures stay unchanged."""
    return library_book_author_model


@pytest.fixture
def domain_model_with_enums():
    """Domain model with enumerations for testing enum handling"""
    # Create enumerations
    member_type: Enumeration = Enumeration(
        name="MemberType",
        literals={
            EnumerationLiteral(name="CHILD"),
            EnumerationLiteral(name="ADULT"),
            EnumerationLiteral(name="SENIOR"),
            EnumerationLiteral(name="STUDENT")
        }
    )
    
    status_type: Enumeration = Enumeration(
        name="StatusType",
        literals={
            EnumerationLiteral(name="ACTIVE"),
            EnumerationLiteral(name="INACTIVE"),
            EnumerationLiteral(name="PENDING")
        }
    )
    
    # Library class
    library_name: Property = Property(name="name", type=StringType)
    address: Property = Property(name="address", type=StringType)
    library: Class = Class(name="Library", attributes={library_name, address})

    # Author class with enum
    author_name: Property = Property(name="name", type=StringType)
    member_type_prop: Property = Property(name="memberType", type=member_type)
    author: Class = Class(name="Author", attributes={author_name, member_type_prop})

    # Book class with enum
    title: Property = Property(name="title", type=StringType)
    pages: Property = Property(name="pages", type=IntegerType)
    release: Property = Property(name="release", type=DateType)
    status_prop: Property = Property(name="status", type=status_type)
    book: Class = Class(name="Book", attributes={title, pages, release, status_prop})

    # Library-Book association definition
    located_in: Property = Property(name="locatedIn", type=library, multiplicity=Multiplicity(1, 1))
    has: Property = Property(name="has", type=book, multiplicity=Multiplicity(0, "*"))
    lib_book_association: BinaryAssociation = BinaryAssociation(name="lib_book_assoc", ends={located_in, has})

    # Domain model definition
    model: DomainModel = DomainModel(
        name="Library_model_with_enums",
        types={library, book, author, member_type, status_type},
        associations={lib_book_association}
    )

    return model

def test_tables_exist(domain_model, tmpdir):
    output_dir = tmpdir.mkdir("output")
    generator = SQLGenerator(model=domain_model, output_dir=str(output_dir), sql_dialect="postgresql")
    generator.generate()

    output_file = os.path.join(str(output_dir), "tables_postgresql.sql")
    assert os.path.isfile(output_file)

    with open(output_file, "r", encoding="utf-8") as f:
        generated_code = f.read()

    # Verify CREATE TABLE sentences
    assert "CREATE TABLE library" in generated_code
    assert "CREATE TABLE book" in generated_code
    assert "CREATE TABLE author" in generated_code

def test_columns_exist(domain_model, tmpdir):
    output_dir = tmpdir.mkdir("output")
    generator = SQLGenerator(model=domain_model, output_dir=str(output_dir), sql_dialect="postgresql")
    generator.generate()

    output_file = os.path.join(str(output_dir), "tables_postgresql.sql")
    assert os.path.isfile(output_file)

    with open(output_file, "r", encoding="utf-8") as f:
        generated_code = f.read()

    # Verify columns in the library table
    assert "id SERIAL NOT NULL" in generated_code
    assert "name TEXT NOT NULL" in generated_code
    assert "address TEXT NOT NULL" in generated_code

    # Verify columns in the book table
    assert "title TEXT NOT NULL" in generated_code
    assert "pages INTEGER NOT NULL" in generated_code
    assert "release DATE NOT NULL" in generated_code

    # Verify columns in the author table
    assert "email TEXT NOT NULL" in generated_code

def test_primary_keys(domain_model, tmpdir):
    output_dir = tmpdir.mkdir("output")
    generator = SQLGenerator(model=domain_model, output_dir=str(output_dir), sql_dialect="postgresql")
    generator.generate()

    output_file = os.path.join(str(output_dir), "tables_postgresql.sql")
    assert os.path.isfile(output_file)

    with open(output_file, "r", encoding="utf-8") as f:
        generated_code = f.read()

    # Verify primary keys
    assert "PRIMARY KEY (id)" in generated_code

def test_foreign_keys(domain_model, tmpdir):
    output_dir = tmpdir.mkdir("output")
    generator = SQLGenerator(model=domain_model, output_dir=str(output_dir), sql_dialect="postgresql")
    generator.generate()

    output_file = os.path.join(str(output_dir), "tables_postgresql.sql")
    assert os.path.isfile(output_file)

    with open(output_file, "r", encoding="utf-8") as f:
        generated_code = f.read()

    # Check that the foreign key constraints exist and reference the correct tables
    assert 'FOREIGN KEY("locatedIn_id") REFERENCES library (id)' in generated_code

def test_many_to_many_foreign_keys(domain_model, tmpdir):
    output_dir = tmpdir.mkdir("output")
    generator = SQLGenerator(model=domain_model, output_dir=str(output_dir), sql_dialect="postgresql")
    generator.generate()

    output_file = os.path.join(str(output_dir), "tables_postgresql.sql")
    assert os.path.isfile(output_file)

    with open(output_file, "r", encoding="utf-8") as f:
        generated_code = f.read()

    # Check that the many-to-many relationship table 'author_book' has two foreign keys
    assert 'CREATE TABLE book_author (' in generated_code
    assert 'PRIMARY KEY ("writtenBy", publishes)' in generated_code \
        or 'PRIMARY KEY (publishes, "writtenBy")' in generated_code
    assert 'FOREIGN KEY("writtenBy") REFERENCES author (id)' in generated_code
    assert 'FOREIGN KEY(publishes) REFERENCES book (id)' in generated_code

    # Optional: Check that the correct table names are referenced in the foreign keys
    assert 'FOREIGN KEY("writtenBy") REFERENCES author (id)' in generated_code
    assert 'FOREIGN KEY(publishes) REFERENCES book (id)' in generated_code

def test_sql_dialect_postgresql(domain_model, tmpdir):
    output_dir = tmpdir.mkdir("output")
    generator = SQLGenerator(model=domain_model, output_dir=str(output_dir), sql_dialect="postgresql")
    generator.generate()
    output_file = os.path.join(str(output_dir), "tables_postgresql.sql")

    with open(output_file, "r", encoding="utf-8") as f:
        code = f.read()

    assert "id SERIAL NOT NULL" in code  # PostgreSQL specific syntax

def test_output_file_not_empty(domain_model, tmpdir):
    output_dir = tmpdir.mkdir("output")
    generator = SQLGenerator(model=domain_model, output_dir=str(output_dir), sql_dialect="postgresql")
    generator.generate()
    output_file = os.path.join(str(output_dir), "tables_postgresql.sql")

    assert os.path.getsize(output_file) > 0


# Oracle-specific tests for enum handling


def test_oracle_no_create_type(domain_model_with_enums, tmpdir):
    """Verify that Oracle does NOT generate CREATE TYPE ... AS ENUM statements"""
    output_dir = tmpdir.mkdir("output")
    generator = SQLGenerator(model=domain_model_with_enums, output_dir=str(output_dir), sql_dialect="oracle")
    generator.generate()
    
    output_file = os.path.join(str(output_dir), "tables_oracle.sql")
    assert os.path.isfile(output_file)
    
    with open(output_file, "r", encoding="utf-8") as f:
        generated_code = f.read()
    
    # Oracle should NOT have CREATE TYPE statements
    assert "CREATE TYPE" not in generated_code
    assert "AS ENUM" not in generated_code


def test_oracle_check_constraints_for_enums(domain_model_with_enums, tmpdir):
    """Verify that Oracle generates CHECK constraints for enum columns"""
    output_dir = tmpdir.mkdir("output")
    generator = SQLGenerator(model=domain_model_with_enums, output_dir=str(output_dir), sql_dialect="oracle")
    generator.generate()
    
    output_file = os.path.join(str(output_dir), "tables_oracle.sql")
    assert os.path.isfile(output_file)
    
    with open(output_file, "r", encoding="utf-8") as f:
        generated_code = f.read()
    
    # Verify CHECK constraints exist for enum columns
    assert "CHECK" in generated_code
    
    # Check for memberType enum values in CHECK constraint
    assert "CHILD" in generated_code
    assert "ADULT" in generated_code
    assert "SENIOR" in generated_code
    assert "STUDENT" in generated_code
    
    # Check for status enum values in CHECK constraint
    assert "ACTIVE" in generated_code
    assert "INACTIVE" in generated_code
    assert "PENDING" in generated_code


def test_oracle_check_constraint_syntax(domain_model_with_enums, tmpdir):
    """Verify that Oracle CHECK constraints have correct syntax"""
    output_dir = tmpdir.mkdir("output")
    generator = SQLGenerator(model=domain_model_with_enums, output_dir=str(output_dir), sql_dialect="oracle")
    generator.generate()
    
    output_file = os.path.join(str(output_dir), "tables_oracle.sql")
    assert os.path.isfile(output_file)
    
    with open(output_file, "r", encoding="utf-8") as f:
        generated_code = f.read()
    
    # Verify CHECK constraint syntax: CHECK (column IN ('value1', 'value2', ...))
    # The column reference should match the column definition (quoted or unquoted)
    assert "CHECK (" in generated_code
    assert " IN (" in generated_code
    
    # Verify that enum columns use VARCHAR
    assert "VARCHAR" in generated_code


def test_oracle_vs_postgresql_enum_handling(domain_model_with_enums, tmpdir):
    """Verify that PostgreSQL still uses CREATE TYPE while Oracle uses CHECK constraints"""
    output_dir = tmpdir.mkdir("output")
    
    # Generate for PostgreSQL
    pg_generator = SQLGenerator(model=domain_model_with_enums, output_dir=str(output_dir), sql_dialect="postgresql")
    pg_generator.generate()
    
    pg_file = os.path.join(str(output_dir), "tables_postgresql.sql")
    with open(pg_file, "r", encoding="utf-8") as f:
        pg_code = f.read()
    
    # Generate for Oracle
    oracle_generator = SQLGenerator(model=domain_model_with_enums, output_dir=str(output_dir), sql_dialect="oracle")
    oracle_generator.generate()
    
    oracle_file = os.path.join(str(output_dir), "tables_oracle.sql")
    with open(oracle_file, "r", encoding="utf-8") as f:
        oracle_code = f.read()
    
    # PostgreSQL should have CREATE TYPE
    assert "CREATE TYPE" in pg_code
    assert "AS ENUM" in pg_code
    
    # Oracle should NOT have CREATE TYPE but should have CHECK
    assert "CREATE TYPE" not in oracle_code
    assert "AS ENUM" not in oracle_code
    assert "CHECK" in oracle_code


def test_oracle_enum_column_varchar_type(domain_model_with_enums, tmpdir):
    """Verify that Oracle uses VARCHAR for enum columns, not the enum type itself"""
    output_dir = tmpdir.mkdir("output")
    generator = SQLGenerator(model=domain_model_with_enums, output_dir=str(output_dir), sql_dialect="oracle")
    generator.generate()
    
    output_file = os.path.join(str(output_dir), "tables_oracle.sql")
    assert os.path.isfile(output_file)
    
    with open(output_file, "r", encoding="utf-8") as f:
        generated_code = f.read()
    
    # Oracle should use VARCHAR for enum columns, not custom types
    assert "VARCHAR" in generated_code or "VARCHAR2" in generated_code
    # Should not reference the enum type names as column types
    assert "membertype NOT NULL" not in generated_code.lower()
    assert "statustype NOT NULL" not in generated_code.lower()


def test_oracle_tables_and_columns_exist(domain_model_with_enums, tmpdir):
    """Verify that all expected tables and columns are present in Oracle DDL"""
    output_dir = tmpdir.mkdir("output")
    generator = SQLGenerator(model=domain_model_with_enums, output_dir=str(output_dir), sql_dialect="oracle")
    generator.generate()
    
    output_file = os.path.join(str(output_dir), "tables_oracle.sql")
    assert os.path.isfile(output_file)
    
    with open(output_file, "r", encoding="utf-8") as f:
        generated_code = f.read()
    
    # Verify tables exist (more flexible matching)
    assert "library" in generated_code.lower()
    assert "book" in generated_code.lower()
    assert "author" in generated_code.lower()
    assert "CREATE TABLE" in generated_code
    
    # Verify enum columns exist
    assert "memberType" in generated_code or "membertype" in generated_code
    assert "status" in generated_code
    
    # Verify primary keys
    assert "PRIMARY KEY" in generated_code
    
    # Verify foreign keys
    assert "FOREIGN KEY" in generated_code


def test_oracle_output_not_empty(domain_model_with_enums, tmpdir):
    """Verify that Oracle SQL output file is not empty"""
    output_dir = tmpdir.mkdir("output")
    generator = SQLGenerator(model=domain_model_with_enums, output_dir=str(output_dir), sql_dialect="oracle")
    generator.generate()

    output_file = os.path.join(str(output_dir), "tables_oracle.sql")
    assert os.path.isfile(output_file)
    assert os.path.getsize(output_file) > 0


def test_oracle_nullable_enum_check_constraint(tmpdir):
    """Verify that Oracle generates CHECK constraints for nullable enum columns"""
    priority_type = Enumeration(
        name="Priority",
        literals={
            EnumerationLiteral(name="LOW"),
            EnumerationLiteral(name="MEDIUM"),
            EnumerationLiteral(name="HIGH")
        }
    )

    task_name: Property = Property(name="name", type=StringType)
    priority_prop: Property = Property(name="priority", type=priority_type, is_optional=True)
    task: Class = Class(name="Task", attributes={task_name, priority_prop})

    model = DomainModel(name="Task_model", types={task, priority_type}, associations=set())

    output_dir = tmpdir.mkdir("output")
    generator = SQLGenerator(model=model, output_dir=str(output_dir), sql_dialect="oracle")
    generator.generate()

    output_file = os.path.join(str(output_dir), "tables_oracle.sql")
    assert os.path.isfile(output_file)

    with open(output_file, "r", encoding="utf-8") as f:
        generated_code = f.read()

    # Nullable enum should still get a CHECK constraint
    assert "CHECK" in generated_code
    assert "LOW" in generated_code
    assert "MEDIUM" in generated_code
    assert "HIGH" in generated_code
    # Should NOT have NOT NULL for the nullable column
    # (the priority column specifically should be nullable)
    assert "VARCHAR" in generated_code or "VARCHAR2" in generated_code



@pytest.mark.parametrize("dialect", ["sqlite", "mysql", "mssql", "mariadb"])
def test_create_type_enum_is_postgresql_only(domain_model_with_enums, tmpdir, dialect):
    """CREATE TYPE ... AS ENUM is PostgreSQL syntax; other dialects inline the enum column type."""
    output_dir = tmpdir.mkdir("output")
    SQLGenerator(model=domain_model_with_enums, output_dir=str(output_dir), sql_dialect=dialect).generate()

    with open(os.path.join(str(output_dir), f"tables_{dialect}.sql"), "r", encoding="utf-8") as f:
        generated_code = f.read()

    assert "CREATE TYPE" not in generated_code
    assert "CREATE TABLE author" in generated_code


def test_sqlite_ddl_executes(domain_model_with_enums, tmpdir):
    """The generated SQLite DDL must be accepted by sqlite3 (it used to fail on CREATE TYPE)."""
    import sqlite3

    output_dir = tmpdir.mkdir("output")
    SQLGenerator(model=domain_model_with_enums, output_dir=str(output_dir), sql_dialect="sqlite").generate()

    with open(os.path.join(str(output_dir), "tables_sqlite.sql"), "r", encoding="utf-8") as f:
        ddl = f.read()

    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(ddl)
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()
    assert {"author", "book", "library"} <= tables


def test_mssql_ddl_needs_no_db_driver(domain_model_with_enums, tmpdir):
    """DDL is compiled against the dialect only: no pyodbc / ODBC library is needed."""
    output_dir = tmpdir.mkdir("output")
    SQLGenerator(model=domain_model_with_enums, output_dir=str(output_dir), sql_dialect="mssql").generate()

    with open(os.path.join(str(output_dir), "tables_mssql.sql"), "r", encoding="utf-8") as f:
        generated_code = f.read()

    assert "CREATE TABLE book" in generated_code
    assert "IDENTITY" in generated_code
    # Targets a current SQL Server: DATE, not the pre-2008 DATETIME fallback.
    assert "release DATE NOT NULL" in generated_code


def test_database_url_env_does_not_change_dialect(domain_model, tmpdir, monkeypatch):
    """The DDL dialect comes from sql_dialect, never from a DATABASE_URL in the environment."""
    monkeypatch.setenv("DATABASE_URL", "mssql+pyodbc://user:pw@localhost/db")
    output_dir = tmpdir.mkdir("output")
    SQLGenerator(model=domain_model, output_dir=str(output_dir), sql_dialect="postgresql").generate()

    with open(os.path.join(str(output_dir), "tables_postgresql.sql"), "r", encoding="utf-8") as f:
        generated_code = f.read()

    assert "id SERIAL NOT NULL" in generated_code


def test_invalid_dialect_raises_value_error(domain_model, tmpdir):
    with pytest.raises(ValueError, match="Invalid DBMS"):
        SQLGenerator(model=domain_model, output_dir=str(tmpdir), sql_dialect="db2").generate()


def test_failing_ddl_script_raises_clear_error(domain_model, tmpdir, monkeypatch):
    """A failing DDL subprocess surfaces its stderr instead of a FileNotFoundError."""
    import subprocess

    from besser.generators.sql import sql_generator

    def fake_run(args, **kwargs):
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="ImportError: boom")

    monkeypatch.setattr(sql_generator.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="(?s)dialect 'sqlite'.*ImportError: boom"):
        SQLGenerator(model=domain_model, output_dir=str(tmpdir), sql_dialect="sqlite").generate()


def _model_with_ocl_invariants():
    book = Class(name="Book", attributes={
        Property(name="pages", type=IntegerType),
        Property(name="title", type=StringType),
        Property(name="inPrint", type=BooleanType),
    })
    invariants = {
        "minPages": "self.pages > 0",
        "pagesRange": "self.pages >= 1 and self.pages <= 5000",
        "hasTitle": "self.title <> ''",
        "inPrint": "self.inPrint = true",
        "titleSize": "self.title.size() > 3",          # not translatable: skipped
        "orCase": "self.pages > 5 or self.pages < 2",  # not translatable: skipped
    }
    constraints = {
        Constraint(name=name, context=book, expression=f"context Book inv: {body}", language="OCL")
        for name, body in invariants.items()
    }
    return DomainModel(name="Lib", types={book}, constraints=constraints)


def _read_sql(output_dir, dialect):
    with open(os.path.join(str(output_dir), f"tables_{dialect}.sql"), "r", encoding="utf-8") as f:
        return f.read()


def test_ocl_invariants_become_check_constraints(tmpdir):
    output_dir = tmpdir.mkdir("output")
    SQLGenerator(model=_model_with_ocl_invariants(), output_dir=str(output_dir), sql_dialect="postgresql").generate()
    ddl = _read_sql(output_dir, "postgresql")

    assert "CONSTRAINT ck_book_minpages CHECK (pages > 0)" in ddl
    assert "CONSTRAINT ck_book_pagesrange CHECK (pages >= 1 AND pages <= 5000)" in ddl
    assert "CONSTRAINT ck_book_hastitle CHECK (title != '')" in ddl
    assert 'CONSTRAINT ck_book_inprint CHECK ("inPrint" = true)' in ddl
    assert "titlesize" not in ddl and "orcase" not in ddl


@pytest.mark.parametrize("dialect, expected", [
    ("mysql", "CHECK (`inPrint` = true)"),
    ("mssql", "CHECK ([inPrint] = 1)"),
    ("oracle", 'CHECK ("inPrint" = 1)'),
])
def test_check_constraints_follow_the_dialect(tmpdir, dialect, expected):
    output_dir = tmpdir.mkdir("output")
    SQLGenerator(model=_model_with_ocl_invariants(), output_dir=str(output_dir), sql_dialect=dialect).generate()
    assert expected in _read_sql(output_dir, dialect)


def test_sqlite_check_constraints_are_enforced(tmpdir):
    import sqlite3

    output_dir = tmpdir.mkdir("output")
    SQLGenerator(model=_model_with_ocl_invariants(), output_dir=str(output_dir), sql_dialect="sqlite").generate()
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(_read_sql(output_dir, "sqlite"))
        conn.execute("INSERT INTO book (pages, title, \"inPrint\") VALUES (10, 't', 1)")
        with pytest.raises(sqlite3.IntegrityError, match="ck_book_minpages"):
            conn.execute("INSERT INTO book (pages, title, \"inPrint\") VALUES (0, 't', 1)")
    finally:
        conn.close()


def test_check_constraints_can_be_disabled(tmpdir):
    output_dir = tmpdir.mkdir("output")
    SQLGenerator(model=_model_with_ocl_invariants(), output_dir=str(output_dir), sql_dialect="postgresql",
                 ocl_check_constraints=False).generate()
    assert "CHECK" not in _read_sql(output_dir, "postgresql")


def _brand_model():
    """The shape of #751: mixed-case names, a reserved word, and a one-to-many association."""
    brand = Class(name="Brand", attributes={
        Property(name="name", type=StringType),
        Property(name="createdAt", type=DateType),
        Property(name="order", type=IntegerType),
    })
    brand_url = Class(name="BrandURL", attributes={Property(name="url", type=StringType)})
    owner = Property(name="brand", type=brand, multiplicity=Multiplicity(1, 1))
    urls = Property(name="urls", type=brand_url, multiplicity=Multiplicity(0, "*"))
    return DomainModel(name="Brands", types={brand, brand_url},
                       associations={BinaryAssociation(name="brand_urls", ends={owner, urls})})


def test_statements_end_without_blank_line_or_trailing_spaces(tmpdir):
    """#751: each statement closes with ``);`` and no line ends with a space."""
    output_dir = tmpdir.mkdir("output")
    SQLGenerator(model=_brand_model(), output_dir=str(output_dir), sql_dialect="sqlite").generate()
    ddl = _read_sql(output_dir, "sqlite")

    assert ddl.startswith("CREATE TABLE ")
    assert ddl.count(");\n") == 3  # two tables, and the index of the foreign key
    assert "\n;" not in ddl
    assert "\n\n\n" not in ddl and ddl.endswith(");\n")
    assert all(line == line.rstrip() for line in ddl.splitlines())


def test_sqlite_quotes_only_names_that_need_it(tmpdir):
    """#751: SQLite matches names case-insensitively, so ``createdAt`` needs no quotes; ``order`` still does."""
    import sqlite3

    output_dir = tmpdir.mkdir("output")
    SQLGenerator(model=_brand_model(), output_dir=str(output_dir), sql_dialect="sqlite").generate()
    ddl = _read_sql(output_dir, "sqlite")

    assert "\tcreatedAt DATE NOT NULL," in ddl
    assert '"createdAt"' not in ddl
    assert '\t"order" INTEGER NOT NULL,' in ddl
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(ddl)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(brand)")}
        assert {"createdAt", "order"} <= columns
        conn.execute('INSERT INTO brand (id, name, "createdAt", "order") VALUES (1, \'b\', \'2026-01-01\', 1)')
    finally:
        conn.close()


def test_postgresql_keeps_quoting_mixed_case_names(tmpdir):
    """PostgreSQL folds unquoted names to lower case, so ``createdAt`` must stay quoted there."""
    output_dir = tmpdir.mkdir("output")
    SQLGenerator(model=_brand_model(), output_dir=str(output_dir), sql_dialect="postgresql").generate()
    assert '\t"createdAt" DATE NOT NULL,' in _read_sql(output_dir, "postgresql")


def test_an_optional_one_to_one_is_unique_only_where_there_is_a_link(tmp_path):
    """SQL Server takes one empty value in a UNIQUE column: the second car without a driver was refused."""
    person, car = (Class(name, attributes={Property("name", StringType)}) for name in ("Person", "Car"))
    drives = BinaryAssociation("drives", ends={Property("driver", person, multiplicity=Multiplicity(0, 1)),
                                               Property("car", car, multiplicity=Multiplicity(0, 1))})
    model = DomainModel("Cars", types={person, car}, associations={drives})
    ddl = {}
    for dialect in ("mssql", "postgresql"):
        SQLGenerator(model, output_dir=str(tmp_path), sql_dialect=dialect).generate()
        ddl[dialect] = (tmp_path / f"tables_{dialect}.sql").read_text(encoding="utf-8")
    assert "UNIQUE (" not in ddl["mssql"]
    (table, column), = re.findall(
        r"CREATE UNIQUE INDEX \w+ ON (\w+) \((\w+)\) WHERE \2 IS NOT NULL", ddl["mssql"])
    assert f"UNIQUE ({column})" in ddl["postgresql"] and table in ("car", "person")


def test_an_enumeration_named_like_a_word_of_sql_is_quoted(tmp_path):
    """``CREATE TYPE order`` is a syntax error, and the columns had the name in quotes already."""
    order = Enumeration("Order", {EnumerationLiteral("ASC"), EnumerationLiteral("DESC")})
    mood = Enumeration("Mood", {EnumerationLiteral("GOOD")})
    sheet = Class("Sheet", attributes={Property("sorting", order), Property("mood", mood)})
    SQLGenerator(DomainModel("Sheets", types={order, mood, sheet}), output_dir=str(tmp_path),
                 sql_dialect="postgresql").generate()
    ddl = (tmp_path / "tables_postgresql.sql").read_text(encoding="utf-8")
    assert "CREATE TYPE \"order\" AS ENUM" in ddl and 'sorting "order" NOT NULL' in ddl
    assert "CREATE TYPE mood AS ENUM" in ddl


def _model_with_value_ranges():
    person = Class(name="Person", attributes={
        Property(name="name", type=StringType),
        Property(name="age", type=IntegerType, min_value=0, max_value=130),
        Property(name="balance", type=IntegerType, min_value=-100),
    })
    return DomainModel(name="People", types={person})


@pytest.mark.parametrize("dialect", ["postgresql", "mysql", "mssql", "sqlite"])
def test_value_ranges_become_check_constraints(tmpdir, dialect):
    output_dir = tmpdir.mkdir("output")
    SQLGenerator(model=_model_with_value_ranges(), output_dir=str(output_dir), sql_dialect=dialect).generate()
    ddl = _read_sql(output_dir, dialect)
    assert ddl.count("CHECK") == 2
    assert "130" in ddl and "-100" in ddl


def test_sqlite_value_ranges_are_enforced(tmpdir):
    import sqlite3

    output_dir = tmpdir.mkdir("output")
    SQLGenerator(model=_model_with_value_ranges(), output_dir=str(output_dir), sql_dialect="sqlite").generate()
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(_read_sql(output_dir, "sqlite"))
        conn.execute("INSERT INTO person (name, age, balance) VALUES ('a', 0, -100)")
        conn.execute("INSERT INTO person (name, age, balance) VALUES ('b', 130, 5)")
        for age, balance in ((-1, 0), (131, 0), (30, -101)):
            with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
                conn.execute("INSERT INTO person (name, age, balance) VALUES ('c', ?, ?)", (age, balance))
    finally:
        conn.close()


def test_value_ranges_follow_the_check_constraints_flag(tmpdir):
    output_dir = tmpdir.mkdir("output")
    SQLGenerator(model=_model_with_value_ranges(), output_dir=str(output_dir), sql_dialect="postgresql",
                 ocl_check_constraints=False).generate()
    assert "CHECK" not in _read_sql(output_dir, "postgresql")


@pytest.mark.parametrize("check_constraints", [True, False])
def test_a_unique_invariant_becomes_a_unique_column_in_the_ddl(tmpdir, check_constraints):
    import sqlite3

    customer = Class(name="Customer", attributes={Property(name="login", type=StringType)})
    model = DomainModel(name="Shop", types={customer}, constraints={Constraint(
        name="uniqueLogin", context=customer, language="OCL",
        expression="context Customer inv uniqueLogin: Customer.allInstances()->isUnique(login)")})
    output_dir = tmpdir.mkdir("output")
    SQLGenerator(model=model, output_dir=str(output_dir), sql_dialect="sqlite",
                 ocl_check_constraints=check_constraints).generate()
    ddl = _read_sql(output_dir, "sqlite")
    assert "UNIQUE (login)" in ddl
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(ddl)
        conn.execute("INSERT INTO customer (login) VALUES ('ann')")
        conn.execute("INSERT INTO customer (login) VALUES ('bob')")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO customer (login) VALUES ('ann')")
    finally:
        conn.close()


def _model_with_max_lengths():
    author = Class(name="Author", attributes={
        Property(name="code", type=StringType, is_id=True, max_length=20),
        Property(name="name", type=StringType, max_length=50),
        Property(name="bio", type=StringType),
    })
    book = Class(name="Book", attributes={
        Property(name="id", type=IntegerType, is_id=True),
        Property(name="isbn", type=StringType, is_external_id=True, max_length=13),
        Property(name="title", type=StringType, max_length=100),
        Property(name="summary", type=StringType, multiplicity=Multiplicity(0, 1)),
    })
    writes = BinaryAssociation(name="Writes", ends={
        Property(name="author", type=author, multiplicity=Multiplicity(1, 1)),
        Property(name="books", type=book, multiplicity=Multiplicity(0, "*")),
    })
    return DomainModel(name="Library", types={author, book}, associations={writes})


@pytest.mark.parametrize("dialect", ["postgresql", "mysql", "mssql", "sqlite"])
def test_max_length_becomes_varchar_n(tmpdir, dialect):
    output_dir = tmpdir.mkdir("output")
    SQLGenerator(model=_model_with_max_lengths(), output_dir=str(output_dir), sql_dialect=dialect).generate()
    ddl = _read_sql(output_dir, dialect)
    assert "name VARCHAR(50) NOT NULL" in ddl
    assert "title VARCHAR(100) NOT NULL" in ddl
    # A key column takes its own length, and the foreign key that references it keeps it
    assert "code VARCHAR(20) NOT NULL" in ddl
    assert "isbn VARCHAR(13) NOT NULL" in ddl
    assert "author_id VARCHAR(20) NOT NULL" in ddl
    # No length: unchanged
    assert "bio VARCHAR(" not in ddl.replace("VARCHAR(max)", "") and "summary VARCHAR(" not in ddl.replace("VARCHAR(max)", "")


def test_max_length_in_oracle_ddl(tmpdir):
    output_dir = tmpdir.mkdir("output")
    SQLGenerator(model=_model_with_max_lengths(), output_dir=str(output_dir), sql_dialect="oracle").generate()
    ddl = _read_sql(output_dir, "oracle")
    assert "VARCHAR2(50" in ddl and "VARCHAR2(100" in ddl
    assert "VARCHAR2(4000" in ddl  # the attributes without a length keep their type


def test_no_max_length_leaves_the_ddl_unchanged(tmpdir):
    plain = Class(name="Person", attributes={
        Property(name="id", type=IntegerType, is_id=True),
        Property(name="name", type=StringType),
    })
    output_dir = tmpdir.mkdir("output")
    SQLGenerator(model=DomainModel(name="P", types={plain}), output_dir=str(output_dir),
                 sql_dialect="postgresql").generate()
    ddl = _read_sql(output_dir, "postgresql")
    assert "name TEXT NOT NULL" in ddl and "VARCHAR" not in ddl


@pytest.mark.parametrize("dialect, max_length, column", [
    ("mysql", 4000, "VARCHAR(4000)"), ("mysql", 4001, "TEXT"), ("mariadb", 4001, "TEXT"),
    ("mssql", 8000, "VARCHAR(8000)"), ("mssql", 8001, "VARCHAR(max)"),
    ("oracle", 4000, "VARCHAR2(4000 CHAR)"), ("oracle", 4001, "VARCHAR2(4000 CHAR)"),
    ("postgresql", 20000, "VARCHAR(20000)"), ("sqlite", 20000, "VARCHAR(20000)"),
])
def test_a_max_length_the_database_cannot_hold_keeps_the_type_without_a_length(
        tmpdir, caplog, dialect, max_length, column):
    """VARCHAR(20000) was written for every database: MySQL refuses the table (error 1074)."""
    note = Class(name="Note", attributes={
        Property(name="id", type=IntegerType, is_id=True),
        Property(name="body", type=StringType, max_length=max_length)})
    SQLGenerator(model=DomainModel(name="Notes", types={note}), output_dir=str(tmpdir), sql_dialect=dialect).generate()

    ddl = tmpdir.join(f"tables_{dialect}.sql").read_text("utf-8")
    assert f"body {column} NOT NULL" in ddl
    assert ("max_length" in caplog.text and "Note.body" in caplog.text) == (max_length % 10 == 1)


@pytest.mark.parametrize("dialect, column", [
    ("mysql", "VARCHAR(768)"), ("mariadb", "VARCHAR(768)"), ("mssql", "VARCHAR(900)"), ("postgresql", "VARCHAR(1000)"),
])
def test_a_key_column_is_no_longer_than_the_database_can_index(tmpdir, caplog, dialect, column):
    """A primary key of VARCHAR(1000) made MySQL refuse the table (error 1071)."""
    author = Class(name="Author", attributes={Property(name="code", type=StringType, is_id=True, max_length=1000)})
    book = Class(name="Book", attributes={
        Property(name="id", type=IntegerType, is_id=True),
        Property(name="isbn", type=StringType, is_external_id=True, max_length=1000)})
    writes = BinaryAssociation(name="Writes", ends={
        Property(name="author", type=author, multiplicity=Multiplicity(1, 1)),
        Property(name="books", type=book, multiplicity=Multiplicity(0, "*"))})
    model = DomainModel(name="Keys", types={author, book}, associations={writes})
    SQLGenerator(model=model, output_dir=str(tmpdir), sql_dialect=dialect).generate()

    ddl = tmpdir.join(f"tables_{dialect}.sql").read_text("utf-8")
    assert all(f"{name} {column} NOT NULL" in ddl for name in ("code", "isbn", "author_id"))
    assert ("Author.code" in caplog.text) == (dialect != "postgresql")


def _model_with_decimals():
    item = Class(name="Item", attributes={
        Property(name="id", type=IntegerType, is_id=True),
        Property(name="price", type=FloatType, precision=10, scale=2, default_value=1.5, min_value=0, max_value=99),
        Property(name="ratio", type=FloatType, precision=5),
        Property(name="weight", type=FloatType),
    })
    return DomainModel(name="Shop", types={item})


@pytest.mark.parametrize("dialect", ["sqlite", "postgresql", "mysql", "mssql", "mariadb", "oracle"])
def test_a_float_with_a_precision_becomes_decimal(tmpdir, dialect):
    SQLGenerator(model=_model_with_decimals(), output_dir=str(tmpdir), sql_dialect=dialect).generate()
    ddl = _read_sql(tmpdir, dialect)
    assert "price DECIMAL(10, 2)" in ddl
    assert "ratio DECIMAL(5, 0) NOT NULL" in ddl  # a precision without a scale means scale 0
    plain = "DOUBLE" if dialect in ("mysql", "mariadb") else "FLOAT"
    assert f"weight {plain} NOT NULL" in ddl  # no precision: unchanged
    assert "DEFAULT" in _column_line(ddl, "price") and "1.5" in _column_line(ddl, "price")
    assert "CHECK (price >= 0 AND price <= 99)" in ddl


def test_a_decimal_column_of_sqlite_keeps_a_float_value(tmpdir):
    import sqlite3

    SQLGenerator(model=_model_with_decimals(), output_dir=str(tmpdir), sql_dialect="sqlite").generate()
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(_read_sql(tmpdir, "sqlite"))
        conn.execute("INSERT INTO item (id, ratio, weight) VALUES (1, 3, 2.5)")
        row = conn.execute("SELECT price, ratio FROM item").fetchone()
    finally:
        conn.close()
    assert row == (1.5, 3)


# --------------------------------------------------------------------------- #
# A modelled default is written as a DEFAULT clause of the DDL
# --------------------------------------------------------------------------- #
def _model_with_default(type_, default, extra=None):
    field = Property(name="field", type=type_)
    field.default_value = default
    attributes = {Property(name="id", type=IntegerType, is_id=True), field}
    types = {extra} if extra else set()
    book = Class(name="Book", attributes=attributes)
    return DomainModel(name="Defaults", types={book} | types)


def _column_line(ddl, name="field"):
    lines = [line.strip() for line in ddl.splitlines()
             if line.strip().strip('"`[]').startswith(name + " ") or line.strip().startswith(f'"{name}" ')]
    assert len(lines) == 1, ddl
    return lines[0]


_ALL_DIALECTS = ["sqlite", "postgresql", "mysql", "mssql", "mariadb", "oracle"]


@pytest.mark.parametrize("dialect", _ALL_DIALECTS)
@pytest.mark.parametrize("type_name, default, literal", [
    ("int", "42", {}),
    ("int", "-5", {}),
    ("float", "1.5", {}),
    ("str", "Untitled", {}),
    ("date", "2024-01-02", {"oracle": "DATE '2024-01-02'"}),
    ("datetime", "2024-01-02T03:04:05", {"oracle": "TIMESTAMP '2024-01-02 03:04:05'", "sqlite": "'2024-01-02 03:04:05.000000'"}),
    ("time", "03:04:05", {"oracle": "TIMESTAMP '1970-01-01 03:04:05'", "sqlite": "'03:04:05.000000'"}),
])
def test_a_default_is_written_as_a_default_clause(tmpdir, dialect, type_name, default, literal):
    from besser.BUML.metamodel.structural import PrimitiveDataType

    model = _model_with_default(PrimitiveDataType(type_name), default)
    SQLGenerator(model=model, output_dir=str(tmpdir), sql_dialect=dialect).generate()
    line = _column_line(_read_sql(tmpdir, dialect))
    shown = {"str": "('Untitled')", "date": "'2024-01-02'", "datetime": "'2024-01-02 03:04:05'",
             "time": "'03:04:05'", "int": default, "float": default}[type_name]
    clause = f"DEFAULT {literal.get(dialect, shown)}"
    # SQLite and MySQL wrap a number that is not a bare digit string, such as -5, in parentheses
    assert clause in line or f"DEFAULT ({shown})" in line


@pytest.mark.parametrize("dialect, true, false", [
    ("sqlite", "1", "0"), ("postgresql", "true", "false"), ("mysql", "true", "false"),
    ("mariadb", "true", "false"), ("mssql", "1", "0"), ("oracle", "1", "0"),
])
@pytest.mark.parametrize("default, expected_index", [("true", 0), ("False", 1), (True, 0), (False, 1)])
def test_a_bool_default_is_written_in_the_spelling_of_the_dialect(
        tmpdir, dialect, true, false, default, expected_index):
    model = _model_with_default(BooleanType, default)
    SQLGenerator(model=model, output_dir=str(tmpdir), sql_dialect=dialect).generate()
    assert f"DEFAULT {(true, false)[expected_index]}" in _column_line(_read_sql(tmpdir, dialect))


@pytest.mark.parametrize("name", ["Any", "TimeDelta"])
def test_an_enumeration_named_like_a_type_without_a_default_keeps_its_own(tmpdir, name):
    kind = Enumeration(name=name, literals={EnumerationLiteral(name="OPEN"), EnumerationLiteral(name="DONE")})
    SQLGenerator(model=_model_with_default(kind, "OPEN", extra=kind), output_dir=str(tmpdir)).generate()
    assert "DEFAULT 'OPEN'" in _column_line(_read_sql(tmpdir, "sqlite"))


@pytest.mark.parametrize("default", ["a\0b", "a\ud800b"])
def test_a_default_that_a_script_cannot_hold_stays_out_of_it(tmpdir, default):
    """SQLite refused the whole script (embedded null character); half a surrogate pair could not be written."""
    SQLGenerator(model=_model_with_default(StringType, default), output_dir=str(tmpdir)).generate()
    ddl = _read_sql(tmpdir, "sqlite")
    assert "\0" not in ddl and "DEFAULT" not in ddl


@pytest.mark.parametrize("type_, default", [(DateType, "now"), (DateTimeType, "31/01/2024"), (TimeType, "noon")])
def test_a_date_default_that_is_no_iso_text_stays_out_of_the_script_with_a_warning(tmpdir, caplog, type_, default):
    SQLGenerator(model=_model_with_default(type_, default), output_dir=str(tmpdir), sql_dialect="postgresql").generate()
    assert "DEFAULT" not in _read_sql(tmpdir, "postgresql")
    assert "Book.field" in caplog.text and default in caplog.text


@pytest.mark.parametrize("dialect", ["postgresql", "mariadb", "mssql", "oracle"])
def test_the_offset_of_a_date_default_is_left_out(tmpdir, dialect):
    """The column has no time zone, and MariaDB and SQL Server refuse the text."""
    model = _model_with_default(DateTimeType, "2024-01-31T10:30:00+02:00")
    SQLGenerator(model=model, output_dir=str(tmpdir), sql_dialect=dialect).generate()
    assert "'2024-01-31 10:30:00'" in _read_sql(tmpdir, dialect)


def test_a_text_default_does_not_take_the_oracle_check_of_an_enumeration(tmpdir):
    """The CHECK was written into the first line that held the name of the column and "VARCHAR"."""
    default = "first\n\tstatus VARCHAR NOT NULL, x"
    status = Enumeration(name="Status", literals={EnumerationLiteral(name="OPEN"), EnumerationLiteral(name="DONE")})
    model = _model_with_default(StringType, default, extra=status)
    book = next(iter(model.get_classes()))
    book.add_attribute(Property(name="status", type=status))
    SQLGenerator(model=model, output_dir=str(tmpdir), sql_dialect="oracle").generate()
    ddl = _read_sql(tmpdir, "oracle")
    assert f"DEFAULT ('{default}')" in ddl
    assert re.findall(r"CHECK \((\w+) IN \('OPEN', 'DONE'\)\)|CHECK \((\w+) IN \('DONE', 'OPEN'\)\)", ddl) in (
        [("status", "")], [("", "status")])


@pytest.mark.parametrize("dialect", _ALL_DIALECTS)
def test_an_enumeration_default_is_written_as_a_default_clause(tmpdir, dialect):
    status = Enumeration(name="Status", literals={EnumerationLiteral(name="OPEN"), EnumerationLiteral(name="CLOSED")})
    model = _model_with_default(status, "OPEN", extra=status)
    SQLGenerator(model=model, output_dir=str(tmpdir), sql_dialect=dialect).generate()
    assert "DEFAULT 'OPEN'" in _column_line(_read_sql(tmpdir, dialect))


@pytest.mark.parametrize("dialect", _ALL_DIALECTS)
def test_a_quote_and_a_percent_sign_in_a_default_are_escaped(tmpdir, dialect):
    model = _model_with_default(StringType, "it's 100%")
    SQLGenerator(model=model, output_dir=str(tmpdir), sql_dialect=dialect).generate()
    assert "DEFAULT ('it''s 100%')" in _column_line(_read_sql(tmpdir, dialect))


@pytest.mark.parametrize("dialect", _ALL_DIALECTS)
def test_a_default_of_several_lines_keeps_its_spaces_and_line_breaks(tmpdir, dialect):
    text = "one  \ntwo, \r\nthree \u2028four"
    model = _model_with_default(StringType, text)
    SQLGenerator(model=model, output_dir=str(tmpdir), sql_dialect=dialect).generate()
    with open(str(tmpdir.join(f"tables_{dialect}.sql")), encoding="utf-8", newline="") as file:
        # SQL Server marks a text outside ASCII with N
        assert f"DEFAULT ({'N' if dialect == 'mssql' else ''}'{text}')" in file.read()


@pytest.mark.parametrize("dialect", _ALL_DIALECTS)
def test_an_attribute_without_a_default_has_no_default_clause(tmpdir, dialect):
    model = _model_with_default(IntegerType, None)
    SQLGenerator(model=model, output_dir=str(tmpdir), sql_dialect=dialect).generate()
    assert "DEFAULT" not in _read_sql(tmpdir, dialect)


def test_a_duration_default_has_no_default_clause_and_a_warning(tmpdir, caplog):
    from besser.BUML.metamodel.structural import PrimitiveDataType

    model = _model_with_default(PrimitiveDataType("timedelta"), "1:00:00")
    SQLGenerator(model=model, output_dir=str(tmpdir), sql_dialect="postgresql").generate()
    assert "DEFAULT" not in _read_sql(tmpdir, "postgresql")
    assert "Book.field" in caplog.text and "DEFAULT" in caplog.text


def test_a_hostile_default_is_still_refused(tmpdir):
    from besser.generators.default_literals import InvalidDefaultValueError

    model = _model_with_default(IntegerType, '__import__("os").getcwd()')
    with pytest.raises(InvalidDefaultValueError):
        SQLGenerator(model=model, output_dir=str(tmpdir), sql_dialect="sqlite").generate()


def test_an_association_class_attribute_default_is_written_as_a_default_clause(tmpdir):
    from besser.BUML.metamodel.structural import AssociationClass

    student = Class(name="Student", attributes={Property(name="id", type=IntegerType, is_id=True)})
    course = Class(name="Course", attributes={Property(name="id", type=IntegerType, is_id=True)})
    association = BinaryAssociation(name="enrolment", ends={
        Property(name="student", type=student, multiplicity=Multiplicity(1, 1)),
        Property(name="course", type=course, multiplicity=Multiplicity(1, 1)),
    })
    grade = Property(name="grade", type=IntegerType)
    grade.default_value = "5"
    enrolment = AssociationClass(name="Enrolment", attributes={grade}, association=association)
    model = DomainModel(name="School", types={student, course, enrolment}, associations={association})
    SQLGenerator(model=model, output_dir=str(tmpdir), sql_dialect="postgresql").generate()
    assert "DEFAULT 5" in _column_line(_read_sql(tmpdir, "postgresql"), "grade")


def test_a_default_is_applied_by_sqlite_to_a_row_that_leaves_the_column_out(tmpdir):
    import sqlite3

    from besser.BUML.metamodel.structural import PrimitiveDataType

    book = Class(name="Book", attributes={Property(name="id", type=IntegerType, is_id=True)})
    for name, type_, default in (("pages", IntegerType, "7"), ("title", StringType, "it's"),
                                 ("inPrint", BooleanType, "false"), ("released", DateType, "2024-01-02"),
                                 ("price", PrimitiveDataType("float"), "-1.5")):
        attribute = Property(name=name, type=type_)
        attribute.default_value = default
        book.add_attribute(attribute)
    SQLGenerator(model=DomainModel(name="Shop", types={book}), output_dir=str(tmpdir), sql_dialect="sqlite").generate()
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(_read_sql(tmpdir, "sqlite"))
        conn.execute("INSERT INTO book (id) VALUES (1)")
        row = conn.execute('SELECT pages, title, "inPrint", released, price FROM book').fetchone()
    finally:
        conn.close()
    assert row == (7, "it's", 0, "2024-01-02", -1.5)


def test_an_oracle_table_with_an_enumeration_keeps_the_line_breaks_of_a_default(tmpdir):
    """The CHECK of the enumeration is added line by line."""
    text = "one \r\ntwo\u2028three"
    status = Enumeration(name="Status", literals={EnumerationLiteral(name="OPEN")})
    model = _model_with_default(StringType, text, extra=status)
    next(iter(model.get_classes())).add_attribute(Property(name="state", type=status))
    SQLGenerator(model=model, output_dir=str(tmpdir), sql_dialect="oracle").generate()
    with open(str(tmpdir.join("tables_oracle.sql")), encoding="utf-8", newline="") as file:
        ddl = file.read()
    assert f"DEFAULT ('{text}')" in ddl and "CHECK (state IN ('OPEN'))" in ddl


# --------------------------------------------------------------------------- #
# A default and a value range on the same attribute: the DEFAULT clause and the CHECK both come out
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dialect", _ALL_DIALECTS)
def test_a_default_is_written_next_to_a_value_range(tmpdir, dialect):
    attr = Property(name="attr", type=IntegerType, min_value=0, max_value=7)
    attr.default_value = 2
    model = DomainModel(name="M", types={Class(name="Class1", attributes={attr})})
    SQLGenerator(model=model, output_dir=str(tmpdir), sql_dialect=dialect).generate()
    ddl = _read_sql(tmpdir, dialect)
    assert "DEFAULT 2" in _column_line(ddl, "attr")
    assert "CHECK (attr >= 0 AND attr <= 7)" in ddl


@pytest.mark.parametrize("default", [2, "2", 0, "0"])
@pytest.mark.parametrize("dialect", ["sqlite", "postgresql"])
def test_an_editor_default_with_a_value_range_is_written_as_a_default_clause(tmpdir, dialect, default):
    """The editor sends ``defaultValue`` with ``minValue`` / ``maxValue``; the converter keeps all three."""
    from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.class_diagram_processor import (
        process_class_diagram,
    )

    diagram = {"title": "M", "model": {"version": "4.0.0", "type": "ClassDiagram", "edges": [], "nodes": [{
        "id": "c1", "type": "class", "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
        "data": {"name": "Class1", "methods": [], "attributes": [{
            "id": "a1", "name": "attr", "attributeType": "int", "visibility": "public",
            "defaultValue": default, "minValue": 0, "maxValue": 7}]}}]}}
    model = process_class_diagram(diagram)
    SQLGenerator(model=model, output_dir=str(tmpdir), sql_dialect=dialect).generate()
    ddl = _read_sql(tmpdir, dialect)
    assert f"DEFAULT {default}" in _column_line(ddl, "attr")
    assert "CHECK (attr >= 0 AND attr <= 7)" in ddl


@pytest.mark.parametrize("dialect", ["sqlite", "postgresql", "mysql", "mariadb", "mssql", "oracle"])
def test_a_foreign_key_has_its_index(domain_model_with_enums, tmp_path, dialect):
    """The script left out each ``index=True`` of the columns: SQLAlchemy keeps an index apart from its table."""
    SQLGenerator(model=domain_model_with_enums, output_dir=str(tmp_path), sql_dialect=dialect).generate()
    sql = (tmp_path / f"tables_{dialect}.sql").read_text(encoding="utf-8")
    indexes = re.findall(r"^CREATE INDEX (\S+) ON (\S+) \((.*)\);$", sql, re.M)
    assert [tuple(name.strip('"`[]') for name in index) for index in indexes] == [
        ("ix_book_locatedIn_id", "book", "locatedIn_id")]
    if dialect == "sqlite":
        connection = sqlite3.connect(":memory:")
        connection.executescript(sql)
        plan = connection.execute("EXPLAIN QUERY PLAN SELECT * FROM book WHERE locatedIn_id = 1").fetchall()
        assert "USING INDEX" in plan[0][-1]


def _order_with_lines(is_composite):
    order = Class("Order", attributes={Property("name", StringType)})
    line = Class("Line", attributes={Property("name", StringType)})
    return DomainModel("Sales", types={order, line}, associations={BinaryAssociation("has", {
        Property("order", order, multiplicity=Multiplicity(1, 1), is_composite=is_composite),
        Property("lines", line, multiplicity=Multiplicity(0, "*"))})})


@pytest.mark.parametrize("dialect, is_composite, cascades", [
    ("sqlite", True, True), ("postgresql", True, True), ("oracle", True, True),
    ("mssql", True, False),  # refuses a table that two such keys can reach
    ("postgresql", False, False)])
def test_the_parts_of_a_composition_are_deleted_with_their_whole(tmp_path, dialect, is_composite, cascades):
    SQLGenerator(_order_with_lines(is_composite), output_dir=str(tmp_path), sql_dialect=dialect).generate()
    ddl = (tmp_path / f"tables_{dialect}.sql").read_text(encoding="utf-8")
    assert ("ON DELETE CASCADE" in ddl) == cascades


def test_a_part_of_a_subclass_is_deleted_with_its_whole(tmp_path):
    """The key of the subclass to its parent kept the row, and the whole could not be deleted."""
    folder, doc, memo, note = (Class(name, attributes={Property("name", StringType)} if name != "Memo" else set())
                               for name in ("Folder", "Doc", "Memo", "Note"))
    holds = BinaryAssociation("holds", ends={Property("folder", folder, is_composite=True),
                                             Property("docs", doc, multiplicity=Multiplicity(0, "*"))})
    model = DomainModel("Files", types={folder, doc, memo, note}, associations={holds}, generalizations={
        Generalization(general=doc, specific=memo), Generalization(general=memo, specific=note)})
    SQLGenerator(model, output_dir=str(tmp_path)).generate()
    with contextlib.closing(sqlite3.connect(":memory:")) as database:
        database.executescript("PRAGMA foreign_keys = ON;" + (tmp_path / "tables_sqlite.sql").read_text(encoding="utf-8"))
        database.executescript("""
            INSERT INTO folder (id, name) VALUES (1, 'f');
            INSERT INTO doc (id, name, folder_id, type_spec) VALUES (1, 'd', 1, 'note');
            INSERT INTO memo (id, type_spec) VALUES (1, 'note');
            INSERT INTO note (id, name) VALUES (1, 'n');
            DELETE FROM folder;""")
        assert [database.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in ("doc", "memo", "note")] \
            == [0, 0, 0]


def test_the_key_of_a_subclass_that_is_no_part_stays_as_it_was(tmp_path):
    doc, memo = Class("Doc", attributes={Property("name", StringType)}), Class("Memo")
    model = DomainModel("Files", types={doc, memo}, generalizations={Generalization(general=doc, specific=memo)})
    SQLGenerator(model, output_dir=str(tmp_path)).generate()
    assert "CASCADE" not in (tmp_path / "tables_sqlite.sql").read_text(encoding="utf-8")


@pytest.mark.parametrize("dialect", ["sqlite", "mssql", "oracle"])
def test_an_enumeration_column_takes_its_literals_only(tmp_path, dialect):
    status = Enumeration("Status", {EnumerationLiteral("OPEN"), EnumerationLiteral("DONE")})
    task = Class("Task", attributes={Property("status", status)})
    SQLGenerator(DomainModel("Work", types={task, status}), output_dir=str(tmp_path), sql_dialect=dialect).generate()
    ddl = (tmp_path / f"tables_{dialect}.sql").read_text(encoding="utf-8")
    assert re.search(r"CHECK \(\[?\"?status\]?\"? IN \(N?'(OPEN|DONE)', N?'(OPEN|DONE)'\)\)", ddl), ddl


def _company(association="manages"):
    """An Employee with a required manager; a Head and a Dept that need each other; one enumeration in three columns."""
    level = Enumeration("Level", literals={EnumerationLiteral("LOW"), EnumerationLiteral("HIGH")})
    employee, head, dept = (Class(name, attributes={Property("name", StringType), Property("level", level)})
                            for name in ("Employee", "Head", "Dept"))
    one, many = Multiplicity(1, 1), Multiplicity(0, "*")
    return DomainModel("Company", types={employee, head, dept, level}, associations={
        BinaryAssociation(association, {Property("manager", employee, multiplicity=one),
                                        Property("reports", employee, multiplicity=many)}),
        BinaryAssociation("runs", {Property("head", head, multiplicity=one), Property("runs", dept, multiplicity=one)}),
        BinaryAssociation("works", {Property("dept", dept, multiplicity=one),
                                    Property("staff", head, multiplicity=many)})})


@pytest.mark.parametrize("association", ["manages", "manages_" + "a" * 60])
@pytest.mark.parametrize("dialect", ["sqlite", "postgresql", "mysql", "mariadb", "mssql", "oracle"])
def test_every_link_has_its_foreign_key(tmp_path, dialect, association):
    """The key that closes a circle of tables was left out of the script without a word."""
    SQLGenerator(_company(association), output_dir=str(tmp_path), sql_dialect=dialect).generate()
    sql = _read_sql(tmp_path, dialect)
    columns = set(re.findall(r"^\s*[\"`\[]?(\w+_id)[\"`\]]? \w+", sql, re.M))
    keys = re.findall(r"FOREIGN KEY\s*\([\"`\[]?(\w+)", sql)
    assert "manager_id" in columns and sorted(keys) == sorted(columns)
    # SQLite adds no key to a table that exists, and needs none: it takes one to a table that comes later
    added = re.findall(r"^ALTER TABLE .* ADD FOREIGN KEY.*;$", sql, re.M)
    assert bool(added) == (dialect != "sqlite")
    assert all(sql.index(line) > sql.rindex("CREATE TABLE") for line in added)


def test_the_type_of_an_enumeration_is_created_once(tmp_path):
    """PostgreSQL stopped at the second CREATE TYPE of the same name."""
    SQLGenerator(_company(), output_dir=str(tmp_path), sql_dialect="postgresql").generate()
    assert _read_sql(tmp_path, "postgresql").count("CREATE TYPE") == 1


@pytest.mark.parametrize("dialect", ["sqlite", "postgresql", "mysql", "mariadb", "mssql", "oracle"])
def test_tables_that_refer_to_each_other_by_optional_links(tmp_path, dialect):
    """Both keys were in CREATE TABLE: the first one named a table that did not exist yet."""
    employee, department, company = (Class(name, attributes={Property("name", StringType)})
                                     for name in ("Employee", "Department", "Company"))
    maybe, many = Multiplicity(0, 1), Multiplicity(0, "*")

    def link(name, one, other):
        return BinaryAssociation(name, {Property(one[0], one[1], multiplicity=maybe),
                                        Property(other[0], other[1], multiplicity=many)})

    SQLGenerator(DomainModel("Firm", types={employee, department, company}, associations={
        link("works_in", ("department", department), ("staff", employee)),
        link("manages", ("manager", employee), ("managed", department)),
        link("employs", ("company", company), ("people", employee))}),
        output_dir=str(tmp_path), sql_dialect=dialect).generate()

    sql = _read_sql(tmp_path, dialect).replace("`", "").replace('"', "").replace("[", "").replace("]", "")
    assert len(re.findall(r"FOREIGN KEY", sql)) == 3
    made = set()
    for statement in sql.split(";"):
        for table in re.findall(r"REFERENCES (\w+)", statement):
            assert dialect == "sqlite" or table in made, statement
        made |= set(re.findall(r"CREATE TABLE (\w+)", statement))


def _driver_and_car():
    person, car = (Class(name, attributes={Property("name", StringType)}) for name in ("Person", "Car"))
    drives = BinaryAssociation("drives", ends={Property("driver", person, multiplicity=Multiplicity(0, 1)),
                                               Property("car", car, multiplicity=Multiplicity(0, 1))})
    return DomainModel("Cars", types={person, car}, associations={drives})


def test_an_optional_one_to_one_is_read_back_from_sql_server(tmp_path):
    """The index that leaves out empty values was read as "unique for some rows", so a person got many cars."""
    pytest.importorskip("sqlglot")
    from besser.BUML.notations.sql import read_sql

    SQLGenerator(_driver_and_car(), output_dir=str(tmp_path), sql_dialect="mssql").generate()

    model, left_out = read_sql((tmp_path / "tables_mssql.sql").read_text(encoding="utf-8"))

    (drives,) = model.associations
    assert {(end.type.name.lower(), end.multiplicity.min, end.multiplicity.max) for end in drives.ends} == {
        ("person", 0, 1), ("car", 0, 1)}
    assert left_out == []


def test_a_sql_server_script_with_such_an_index_switches_on_what_it_needs(tmp_path):
    """sqlcmd starts with QUOTED_IDENTIFIER off, and SQL Server then refuses an index with a condition."""
    SQLGenerator(_driver_and_car(), output_dir=str(tmp_path), sql_dialect="mssql").generate()
    ddl = (tmp_path / "tables_mssql.sql").read_text(encoding="utf-8")
    assert ddl.startswith("SET QUOTED_IDENTIFIER ON;\n\nCREATE TABLE") and ddl.count("QUOTED_IDENTIFIER") == 1

    SQLGenerator(_brand_model(), output_dir=str(tmp_path), sql_dialect="mssql").generate()
    assert "QUOTED_IDENTIFIER" not in (tmp_path / "tables_mssql.sql").read_text(encoding="utf-8")


@pytest.mark.parametrize("dialect, create", [
    ("tsql", "CREATE TABLE [dbo].[car] ([id] INTEGER NOT NULL IDENTITY, [driver_id] INTEGER NULL, "
             "[plate] NVARCHAR(9) NULL, [sold] BIT NOT NULL, PRIMARY KEY ([id]));\nGO\n"
             "CREATE UNIQUE NONCLUSTERED INDEX [u] ON [dbo].[car]"),
    ("postgres", "CREATE TABLE car (id serial PRIMARY KEY, driver_id integer, plate text, sold smallint NOT NULL);\n"
                 "CREATE UNIQUE INDEX u ON car USING btree"),
])
@pytest.mark.parametrize("columns, condition, unique", [
    ("driver_id", "driver_id IS NOT NULL", True),
    ("driver_id", "(driver_id IS NOT NULL)", True),
    ("driver_id, plate", "DRIVER_ID IS NOT NULL AND (plate IS NOT NULL)", True),
    ("driver_id, plate", "driver_id IS NOT NULL", True),
    ("driver_id, plate", "driver_id IS NOT NULL OR plate IS NOT NULL", False),
    ("driver_id", "plate IS NOT NULL", False),
    ("driver_id", "driver_id IS NOT NULL AND sold = 0", False),
    ("driver_id", "driver_id IS NULL", False),
    ("driver_id", "NOT (driver_id IS NOT NULL)", False),
    ("driver_id", "sold = 0", False),
])
def test_only_an_index_for_all_rows_with_a_value_is_a_unique_rule(dialect, create, columns, condition, unique):
    """A condition on anything but the columns of the index leaves rows out, and is named."""
    pytest.importorskip("sqlglot")
    from besser.BUML.notations.sql.script import read_script

    script = read_script(f"{create} ({columns}) WHERE {condition};")

    assert script.dialect == dialect
    (car,) = script.tables
    assert car.uniques == ([columns.split(", ")] if unique else [])
    assert any("for some rows" in message for message in script.left_out.messages()) is not unique
