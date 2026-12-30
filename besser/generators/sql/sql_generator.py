import re
import subprocess
import os
import sys
import tempfile
import shutil
from besser.BUML.metamodel.structural import DomainModel
from besser.generators import GeneratorInterface
from besser.generators.generator_interface import require_valid_identifiers
from besser.generators.sql_alchemy import SQLAlchemyGenerator
from besser.utilities.generation_trace import FileTrace, TraceRegion, element_ref
from besser.utilities.subprocess_env import safe_subprocess_env

# Marker of the trailing "database connection" section of the SQLAlchemy module.
# Everything from here on (``create_engine(DATABASE_URL)``, the ``__main__``
# block) needs a DB driver and is irrelevant for DDL generation, so it is cut.
_DB_CONNECTION_MARKER = "\n# Database connection"

# SQLAlchemy URL whose dialect the DDL is compiled against. The DDL is compiled
# against a mock engine (``create_mock_engine``), which builds the dialect object
# without importing the DBAPI driver, so no database driver (pyodbc, psycopg2,
# oracledb, ...) has to be installed. The drivers match the default
# ``DATABASE_URL`` of the generated SQLAlchemy module so the DDL is unchanged.
DDL_DIALECT_URLS = {
    "sqlite": "sqlite://",
    "postgresql": "postgresql+psycopg2://",
    "mysql": "mysql+pymysql://",
    "mariadb": "mysql+pymysql://",
    "mssql": "mssql+pyodbc://",
    "oracle": "oracle+oracledb://",
}


# How the SQLAlchemy module names what the DDL creates: a class or association class by its ``__tablename__``,
# a many-to-many association by the first argument of its ``Table_(...)``.
_TABLE_NAME = re.compile(r'__tablename__ = "([^"]+)"|\bTable_\(\s*"([^"]+)"')

# First line of a DDL statement and the name it creates. Every dialect writes a statement's keywords in the
# first column, and a statement's last line ends with ";".
_CREATE_STATEMENT = re.compile(r'^CREATE (TABLE|TYPE) (?:IF NOT EXISTS )?[\["`]?([^\s\["`(\]]+)')

# The SQLAlchemy template blocks (their traced rules) whose code creates a table or an enumeration type.
_TABLE_BLOCKS = ("class", "association_class", "association_table")


class SQLGenerator(GeneratorInterface):
    """Generates SQL DDL (``CREATE TABLE`` statements) for a B-UML domain model.

    Args:
        model (DomainModel): The B-UML domain model.
        output_dir (str, optional): Output directory; defaults to ``<cwd>/output``.
        sql_dialect (str, optional): One of ``sqlite``, ``postgresql``, ``mysql``,
            ``mssql``, ``mariadb`` or ``oracle``. Defaults to ``sqlite``.
        ocl_check_constraints (bool, optional): Emit ``CHECK`` constraints for the simple
            OCL invariants of the model (an attribute compared with a literal, optionally
            joined by ``and``). Other constraints are skipped. Defaults to ``True``.

    Attributes:
        traced_files (dict[str, FileTrace]): After ``generate()``, ``tables_<dialect>.sql`` with the lines of
            each ``CREATE TABLE`` (of a class, association class or many-to-many association that has an ``id``)
            and ``CREATE TYPE`` (of an enumeration that has an ``id``) statement, and an abstract class with no
            table of its own on the ``CREATE TABLE`` of each subclass that holds its columns. The DDL is produced by running
            the generated SQLAlchemy module, so a statement is matched back to its element by the name of the
            table or type the SQLAlchemy generator gave it; a statement that matches no such name is left untraced.
    """

    regenerable = True

    @classmethod
    def _placing_options(cls, paths, read):
        return [{"sql_dialect": dialect} for dialect in DDL_DIALECT_URLS if f"tables_{dialect}.sql" in paths]

    def __init__(self, model: DomainModel, output_dir: str = None, sql_dialect: str = "sqlite",
                 ocl_check_constraints: bool = True):
        super().__init__(model, output_dir)
        self.sql_dialect = sql_dialect
        self.ocl_check_constraints = ocl_check_constraints

    def generate(self):
        """
        Generates SQL code based on the provided B-UML model and saves it to the specified output directory.
        If the output directory is not specified, the code will be stored in the <current directory>/output folder.

        Raises:
            ValueError: If the dialect is not supported.
            UnusableModelError: If the table of a class cannot extend that of its parents.
            RuntimeError: If the DDL could not be produced.
        """
        require_valid_identifiers(self.model)
        if self.sql_dialect not in DDL_DIALECT_URLS:
            raise ValueError(
                f"Invalid DBMS (SQL dialect '{self.sql_dialect}'). "
                f"Valid options are {', '.join(sorted(DDL_DIALECT_URLS))}."
            )

        # Determine output path
        final_output_dir = self.output_dir or os.path.join(os.getcwd(), "output")
        os.makedirs(final_output_dir, exist_ok=True)

        # Create temporary workspace
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_py_path = os.path.join(temp_dir, "sql_alchemy.py")

            # Generate SQLAlchemy code into the temporary folder
            alchemy_gen = SQLAlchemyGenerator(model=self.model, output_dir=temp_dir)
            # Without the methods: this module is run below, and a method's code comes from the model.
            alchemy_gen.generate(dbms=self.sql_dialect, ocl_check_constraints=self.ocl_check_constraints,
                                 methods=False)

            # Keep only the model definitions: drop the database connection
            # section (engine creation needs a driver, __main__ creates tables).
            with open(temp_py_path, "r", encoding="utf-8") as f:
                content = f.read()
            marker_idx = content.find(_DB_CONNECTION_MARKER)
            if marker_idx == -1:
                raise RuntimeError(
                    "SQL generation failed: could not locate the database connection "
                    "section in the generated SQLAlchemy module."
                )
            alchemy_regions = self._table_regions(alchemy_gen, content)
            content = content[:marker_idx]
            dialect = self.sql_dialect

            # Append DDL dump logic
            ddl_dump_code = '''

from sqlalchemy import (
    CheckConstraint as _CheckConstraint, Index as _Index, String as _String, UniqueConstraint as _UniqueConstraint,
    and_ as _and, column as _column, create_mock_engine as _create_mock_engine, literal as _literal,
)
from sqlalchemy.schema import AddConstraint, CreateIndex, CreateTable, sort_tables_and_constraints
import os
import re

# Dialect only: building it does not import the DBAPI driver.
_ddl_dialect = _create_mock_engine("DIALECT_URL_PLACEHOLDER", lambda *args, **kwargs: None).dialect
# The DDL goes into a .sql file, not through a driver: a "%" in a default or a constraint stays one.
# _double_percents is private SQLAlchemy API: test_a_quote_and_a_percent_sign_in_a_default_are_escaped says whether
# it still works after an upgrade.
_ddl_dialect.identifier_preparer._double_percents = False
if 'DIALECT_PLACEHOLDER' == 'postgresql':
    # Without a connection, SQLAlchemy 2.0.29 doubles a backslash, which PostgreSQL then stores twice.
    _ddl_dialect._backslash_escapes = False
if 'DIALECT_PLACEHOLDER' == 'mssql':
    # Without a connection the server version is unknown and SQL Server is assumed to
    # predate 2008 (DATE/TIME rendered as DATETIME). Target a current SQL Server.
    _ddl_dialect.server_version_info = (16,)
    _ddl_dialect.deprecate_large_types = True
if 'DIALECT_PLACEHOLDER' == 'sqlite':
    # SQLite matches names case-insensitively and keeps them as written, so a mixed-case name
    # ("createdAt") needs no quotes there; reserved words and illegal characters still get them.
    # _requires_quotes is private SQLAlchemy API: after an upgrade, test_sqlite_quotes_only_names_that_need_it
    # says whether it still exists.
    _preparer = _ddl_dialect.identifier_preparer
    _requires_quotes = _preparer._requires_quotes
    _preparer._requires_quotes = lambda value: _requires_quotes(value.lower())

if '_Several' in globals():
    from sqlalchemy.ext.compiler import compiles as _compiles

    @_compiles(_Several)
    def _several_type(type_, compiler, **options):
        """A text, with what its JSON list holds in a comment: besser.BUML.notations.sql reads it."""
        literals = ", ".join(getattr(type_.of, "__members__", ()))
        return (f"{compiler.process(type_.impl, **options)} "
                f"/* several values of {type_.of.__name__}{': ' if literals else ''}{literals} */")

current_directory = os.path.dirname(os.path.realpath(__file__))
sql_file_path = os.path.join(current_directory, "tables_DIALECT_PLACEHOLDER.sql")

ddl_statements = []

# --- Emit ENUM types: PostgreSQL only; MySQL and MariaDB render enums inline, the others get a CHECK ---
if 'DIALECT_PLACEHOLDER'.lower() == 'postgresql':
    for table in Base.metadata.tables.values():
        for col in table.columns:
            if isinstance(col.type, Enum):
                enum_name = _ddl_dialect.identifier_preparer.quote(  # as the column names it: an enumeration Order
                    getattr(col.type, 'name', None) or (getattr(col, 'name', 'unknown_enum') + '_enum'))
                enum_class = getattr(col.type, 'enum_class', None)
                if enum_class:
                    enum_values = [repr(e.value) for e in enum_class]
                    statement = f"CREATE TYPE {enum_name} AS ENUM ({', '.join(enum_values)})"
                    if statement not in ddl_statements:  # one type, however many columns have it
                        ddl_statements.append(statement)

# The keys of tables that refer to each other: neither table can come first.
for table, keys in sort_tables_and_constraints(sorted(Base.metadata.tables.values(), key=lambda table: table.name)):
    for key in keys if table is None else ():
        key.use_alter = True

for table in Base.metadata.sorted_tables:
    if 'DIALECT_PLACEHOLDER' in ('sqlite', 'mssql', 'oracle'):  # they have no type for an enumeration
        for col in table.columns:
            enum_class = getattr(col.type, 'enum_class', None)
            if enum_class:
                table.append_constraint(_CheckConstraint(
                    _column(col.name).in_([_literal(e.value, _String) for e in enum_class])))
    if 'DIALECT_PLACEHOLDER' == 'mssql':  # UNIQUE takes one row without a value there: an index can leave these out
        for key in [key for key in table.constraints if isinstance(key, _UniqueConstraint)]:
            optional = [col for col in key.columns if col.nullable]
            if optional:
                table.constraints.remove(key)
                _Index("_".join(["uq", table.name, *(col.name for col in key.columns)])[:128], *key.columns, unique=True,
                       mssql_where=_and(*(col.isnot(None) for col in optional)))
                # An index with a condition needs it, and sqlcmd starts with it off.
                if "SET QUOTED_IDENTIFIER ON" not in ddl_statements:
                    ddl_statements.insert(0, "SET QUOTED_IDENTIFIER ON")
    ddl_statements.append(str(CreateTable(table).compile(dialect=_ddl_dialect)))
    for index in sorted(table.indexes, key=lambda index: index.name):
        ddl_statements.append(str(CreateIndex(index).compile(dialect=_ddl_dialect)))
# CREATE TABLE leaves out a key that closes a circle of tables (use_alter): it is added once all of them exist.
# SQLite cannot add one, and has it in CREATE TABLE. The database names it, like the other keys: a name can be too long.
if _ddl_dialect.supports_alter:
    for table in Base.metadata.sorted_tables:
        for key in sorted((key for key in table.foreign_key_constraints if key.use_alter), key=lambda key: key.column_keys):
            key.name = None
            ddl_statements.append(str(AddConstraint(key).compile(dialect=_ddl_dialect)))

# CreateTable pads a statement with blank lines and leaves a space after each comma. A quoted text (a default)
# keeps its own spaces and line breaks.
tidy_statements = [re.sub(r"('(?:[^']|'')*')|[ \\t]+$", lambda match: match[1] or "", stmt.strip(), flags=re.M) + ";"
                   for stmt in ddl_statements]
with open(sql_file_path, "w", encoding="utf-8", newline="\\n") as f:
    f.write("\\n\\n".join(tidy_statements) + "\\n")
'''
            content += ddl_dump_code.replace(
                "DIALECT_URL_PLACEHOLDER", DDL_DIALECT_URLS[dialect]
            ).replace("DIALECT_PLACEHOLDER", dialect)

            # Write back modified file
            with open(temp_py_path, "w", encoding="utf-8") as f:
                f.write(content)

            from besser.generators.settings import subprocess_timeout  # pydantic-settings is slow to load

            # Run the temporary Python file (in the temp dir, so it leaves nothing behind). It is
            # generated from the model, so it gets no server secret (the agent's worker holds keys).
            result = subprocess.run(
                [sys.executable, temp_py_path], text=True, capture_output=True, cwd=temp_dir, check=False,
                timeout=subprocess_timeout(), env=safe_subprocess_env(),
            )
            src_sql = os.path.join(temp_dir, f"tables_{self.sql_dialect}.sql")
            if result.returncode != 0 or not os.path.isfile(src_sql):
                details = (result.stderr or result.stdout or "").strip() or "no output"
                raise RuntimeError(
                    f"SQL generation failed for dialect '{self.sql_dialect}': the DDL script "
                    f"exited with code {result.returncode}.\n{details}"
                )

            # Copy generated .sql file to final output location
            dst_sql = os.path.join(final_output_dir, f"tables_{self.sql_dialect}.sql")
            shutil.copyfile(src_sql, dst_sql)
            with open(dst_sql, encoding="utf-8") as ddl:
                regions = self._statement_regions(ddl.read(), alchemy_regions)
            regions += self._inherited_table_regions(alchemy_gen.get_concrete_table_inheritance(), regions)
            self.traced_files[os.path.basename(dst_sql)] = FileTrace(tuple(regions))

    def _inherited_table_regions(self, tableless: list, regions: list) -> list:
        """Link each abstract class without a table of its own (``tableless``: SQLAlchemy's concrete-table
        parents) to the ``CREATE TABLE`` of every direct subclass, which holds its columns. A deeper subclass
        joins its parent's table, so it holds none of them."""
        tables = {region.element_id: region for region in regions if region.rule.endswith("#create_table")}
        inherited = []
        for parent in self.model.get_classes():
            ref = element_ref(parent)
            if parent.name not in tableless or ref is None:
                continue
            for child in sorted(parent.specializations(), key=lambda c: c.name):
                table = tables.get(getattr(child, "id", None))
                if table:
                    inherited.append(TraceRegion(ref.element_id, ref.element_type, ref.element_name,
                                                 "sql_generator.py#inherited_columns",
                                                 table.start_line, table.end_line))
        return inherited

    @staticmethod
    def _table_regions(alchemy_gen: SQLAlchemyGenerator, module_code: str) -> dict:
        """The elements the SQLAlchemy module creates tables and enumeration types for, by lower-cased name.

        Args:
            alchemy_gen: The SQLAlchemy generator, after ``generate()``.
            module_code: The module it wrote, before the DDL logic was added.

        Returns:
            dict: ``name -> (region, "table" | "type")`` where region is the SQLAlchemy ``TraceRegion`` of the
            element. A class comes before an association table of the same name, which cannot create a table.
        """
        lines = module_code.split("\n")
        regions = alchemy_gen.traced_files.get("sql_alchemy.py", FileTrace()).regions
        found = {}
        for block in (*_TABLE_BLOCKS, "enumeration"):
            for region in regions:
                if region.rule.rsplit("#", 1)[-1] != block:
                    continue
                if block == "enumeration":
                    # SQLAlchemy names the type after the lower-cased enum class.
                    found.setdefault(region.element_name.lower(), (region, "type"))
                    continue
                match = _TABLE_NAME.search("\n".join(lines[region.start_line - 1:region.end_line]))
                if match:
                    found.setdefault((match.group(1) or match.group(2)).lower(), (region, "table"))
        return found

    @staticmethod
    def _statement_regions(ddl: str, elements: dict) -> list:
        """The ``TraceRegion`` of every ``CREATE TABLE``/``CREATE TYPE`` statement of ``ddl`` whose name is
        in ``elements`` (see :meth:`_table_regions`)."""
        regions = []
        start = name = kind = None
        for number, line in enumerate(ddl.split("\n"), start=1):
            match = _CREATE_STATEMENT.match(line)
            if match:
                start, kind, name = number, match.group(1), match.group(2).lower()
            if start is not None and line.endswith(";"):
                entry = elements.get(name)
                if entry and entry[1] == kind.lower():
                    source = entry[0]
                    regions.append(TraceRegion(
                        source.element_id, source.element_type, source.element_name,
                        f"sql_generator.py#create_{kind.lower()}", start, number))
                start = None
        return regions
