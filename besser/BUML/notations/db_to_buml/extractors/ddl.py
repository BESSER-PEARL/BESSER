"""Read the schema of a ``.sql`` dump (``CREATE TABLE`` and friends) with sqlglot.

The dump is parsed, never run: no database is needed and nothing is executed. The result is the
same :class:`SchemaSnapshot` the live reader gives, so the mapping, the trace and the fidelity
check are written once. Each item records the line of the dump it was read from.

Read: ``CREATE TABLE`` (columns, primary, foreign and unique keys, indexes, CHECK constraints,
comments, enumerations), ``CREATE [UNIQUE] INDEX``, ``ALTER TABLE ... ADD`` of a constraint, and
``CREATE VIEW`` (a reference only). Everything else a dump holds (``INSERT``, ``SET``, ``DROP``,
triggers, procedures) is skipped; a statement that could change the schema and is not read is
logged at warning level and kept in the snapshot (``unread``), so the result is never silently shorter than
the dump.

MySQL, SQLite and PostgreSQL dumps are accepted. MySQL is the one tested.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from besser.BUML.notations.db_to_buml.snapshot import (
    CheckInfo, ColumnInfo, ForeignKeyInfo, IndexInfo, SchemaSnapshot, SourceRef, TableInfo, UniqueInfo,
)

__all__ = ["read_ddl", "DDL_DIALECTS"]

logger = logging.getLogger(__name__)

# How much of an unread statement the snapshot (and so a deviation) keeps.
SKIPPED_TEXT_CHARS = 80

SOURCE_KIND = "ddl"
# The dialect name of the snapshot, by the name sqlglot reads it under.
DDL_DIALECTS = {"mysql": "mysql", "sqlite": "sqlite", "postgresql": "postgres", "postgres": "postgres"}
_SNAPSHOT_DIALECT = {"mysql": "mysql", "sqlite": "sqlite", "postgres": "postgresql"}
# A statement that changes nothing in the schema: skipped without a word.
_HARMLESS = (exp.Insert, exp.Drop, exp.Set, exp.Use, exp.Semicolon, exp.Transaction, exp.Commit, exp.Select)
_FK_ACTION = re.compile(r"^ON\s+(DELETE|UPDATE)\s+(.+)$", re.IGNORECASE)
# What ``Command`` statements are not worth a warning: session setup and locking in a dump.
_HARMLESS_COMMANDS = frozenset({"SET", "LOCK", "UNLOCK", "USE", "START", "BEGIN", "COMMIT", "PRAGMA"})
# A mysql client block ``DELIMITER //`` ... ``DELIMITER ;``: how a dump holds a trigger or a routine, whose body has
# semicolons of its own, so sqlglot cannot split it. It is not a statement the server runs.
_DELIMITER_BLOCK = re.compile(
    r"^[ \t]*DELIMITER[ \t]+(?P<end>;{2,}|[^\s;]\S*)[ \t]*\n(?P<body>.*?)(?:^[ \t]*DELIMITER[ \t]+;[ \t]*$|\Z)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL)


@dataclass
class _Table:
    """A table while the dump is read: ALTER TABLE and CREATE INDEX add to it after its CREATE."""
    name: str
    line: Optional[int]
    columns: List[ColumnInfo] = field(default_factory=list)
    primary_key: List[str] = field(default_factory=list)
    foreign_keys: List[ForeignKeyInfo] = field(default_factory=list)
    uniques: List[UniqueInfo] = field(default_factory=list)
    indexes: List[IndexInfo] = field(default_factory=list)
    checks: List[CheckInfo] = field(default_factory=list)
    comment: Optional[str] = None


def read_ddl(text: str, dialect: str = "mysql", name: str = "dump.sql") -> SchemaSnapshot:
    """Read the schema of the SQL ``text``.

    Args:
        text: The content of the dump.
        dialect: ``mysql``, ``sqlite`` or ``postgresql``.
        name: What to call the dump in the trace (a file name, never a path with credentials).

    Raises:
        ValueError: If the dialect is unknown or the text cannot be parsed as SQL.
    """
    read = DDL_DIALECTS.get(dialect.lower())
    if read is None:
        raise ValueError(f"Unknown SQL dialect {dialect!r}: expected one of {sorted(set(DDL_DIALECTS))}.")
    text, delimited = _blank_delimited_blocks(text)
    try:
        statements = sqlglot.parse(text, read=read)
    except SqlglotError as exc:
        raise ValueError(f"The SQL could not be parsed: {str(exc).splitlines()[0]}") from None
    reader = _Reader(read, name, text)
    for line, statement_text in delimited:
        reader.unread_text(statement_text, line)
    for statement in statements:
        if statement is not None:
            reader.read(statement)
    return reader.snapshot()


def _blank_delimited_blocks(text: str) -> Tuple[str, List[Tuple[int, str]]]:
    """``text`` with each ``DELIMITER`` block blanked (its newlines kept, so lines stay), and what the blocks held.

    Returns the text and the ``(line, statement text)`` of every statement in the blocks.
    """
    delimited: List[Tuple[int, str]] = []

    def blank(match: re.Match) -> str:
        end, body = match.group("end"), match.group("body")
        line = text.count("\n", 0, match.start("body")) + 1
        for chunk in body.split(end):
            if chunk.strip():
                leading = len(chunk) - len(chunk.lstrip())
                delimited.append((line + chunk.count("\n", 0, leading), chunk.strip()))
            line += chunk.count("\n") + end.count("\n")
        return re.sub(r"[^\n]", " ", match.group(0))

    return _DELIMITER_BLOCK.sub(blank, text), delimited


class _Reader:
    def __init__(self, dialect: str, uri: str, text: str = ""):
        self.dialect = dialect
        self.uri = uri
        self.text = text
        self.tables: Dict[str, _Table] = {}
        self.views: List[SourceRef] = []
        self.unread: List[SourceRef] = []

    def ref(self, obj: str, node=None) -> SourceRef:
        return SourceRef(SOURCE_KIND, self.uri, obj, _line(node) if node is not None else None)

    # -- statements -------------------------------------------------------------------------------------

    def read(self, statement: exp.Expression) -> None:
        if isinstance(statement, exp.Create):
            kind = (statement.args.get("kind") or "").upper()
            if kind == "TABLE":
                self.create_table(statement)
            elif kind == "INDEX":
                self.create_index(statement)
            elif kind == "VIEW":
                self.views.append(self.ref(statement.this.name, statement.this))
            else:
                self.skipped(statement)
        elif isinstance(statement, exp.Alter):
            self.alter_table(statement)
        elif isinstance(statement, exp.Command):
            if str(statement.this).split(" ")[0].upper() not in _HARMLESS_COMMANDS:
                self.skipped(statement)
        elif not isinstance(statement, _HARMLESS):
            self.skipped(statement)

    def unread_text(self, statement_text: str, line: int) -> None:
        """A statement kept as text (a trigger or routine from a ``DELIMITER`` block): logged and kept as unread."""
        shown = " ".join(statement_text.split())[:SKIPPED_TEXT_CHARS]
        logger.warning("The SQL statement %r is not read, so what it defines is missing from the model.", shown)
        self.unread.append(SourceRef(SOURCE_KIND, self.uri, shown, line))

    def skipped(self, statement: exp.Expression) -> None:
        """A statement (or part of one) that is not read: logged, and kept in the snapshot as a deviation."""
        text = statement.sql(dialect=self.dialect)[:SKIPPED_TEXT_CHARS]
        logger.warning("The SQL statement %r is not read, so what it defines is missing from the model.", text)
        self.record_unread(statement)

    def record_unread(self, statement: exp.Expression) -> None:
        """Keep ``statement`` in the snapshot. sqlglot gives a line to identifiers only, so a statement without
        one (a trigger, parsed as a raw command) is found in the dump by its own text."""
        text = statement.sql(dialect=self.dialect)[:SKIPPED_TEXT_CHARS]
        reference = self.ref(text, statement)
        if reference.line is None and isinstance(statement, exp.Command):
            start = self.text.find(statement.sql(dialect=self.dialect))
            if start >= 0:
                line = self.text.count("\n", 0, start) + 1
                reference = SourceRef(reference.kind, reference.uri, reference.object, line)
        self.unread.append(reference)

    def create_table(self, statement: exp.Create) -> None:
        schema = statement.this
        if not isinstance(schema, exp.Schema):  # CREATE TABLE ... AS SELECT: no column list
            self.skipped(statement)
            return
        name = schema.this.name
        table = _Table(name, _line(schema.this))
        self.tables[name] = table
        comment = statement.find(exp.SchemaCommentProperty)
        table.comment = comment.this.name if comment is not None else None
        for item in schema.expressions:
            if isinstance(item, exp.ColumnDef):
                self.column(table, item)
        for item in schema.expressions:
            if not isinstance(item, exp.ColumnDef):
                self.constraint(table, item)

    def column(self, table: _Table, node: exp.ColumnDef) -> None:
        name = node.name
        nullable, primary, default, comment, autoincrement = True, False, None, None, False
        text_options: List[str] = []
        for constraint in node.args.get("constraints") or []:
            kind = constraint.args["kind"]
            if isinstance(kind, (exp.CharacterSetColumnConstraint, exp.CollateColumnConstraint)):
                text_options.append(kind.sql(dialect=self.dialect))
            elif isinstance(kind, exp.AutoIncrementColumnConstraint):
                autoincrement = True
            elif isinstance(kind, exp.NotNullColumnConstraint):
                nullable = bool(kind.args.get("allow_null"))
            elif isinstance(kind, exp.PrimaryKeyColumnConstraint):
                primary = True
            elif isinstance(kind, exp.UniqueColumnConstraint):
                table.uniques.append(UniqueInfo(None, (name,), self.ref(f"{table.name}.unique({name})", node)))
            elif isinstance(kind, exp.DefaultColumnConstraint):
                default = _default(kind.this, self.dialect)
            elif isinstance(kind, exp.CommentColumnConstraint):
                comment = kind.this.name
            elif isinstance(kind, exp.Reference):
                self.foreign_key(table, None, (name,), kind, node)
            elif isinstance(kind, exp.CheckColumnConstraint):
                self.check(table, None, kind, node)
        if primary:
            table.primary_key.append(name)
        values = tuple(value.name for value in node.args["kind"].expressions) \
            if node.args["kind"].is_type(exp.DType.ENUM) else ()
        table.columns.append(ColumnInfo(
            name=name, type=_type_text(node.args["kind"], self.dialect, text_options), nullable=nullable and not primary,
            primary_key=primary, source=self.ref(f"{table.name}.{name}", node), default=default,
            enum_values=values, comment=comment, autoincrement=autoincrement))

    def constraint(self, table: _Table, item: exp.Expression) -> None:
        name = None
        node = item
        if isinstance(item, exp.Constraint):
            name = item.this.name
            node = item.expressions[0]
        if isinstance(node, exp.PrimaryKey):
            table.primary_key = [column.name for column in node.expressions]
            self.mark_primary(table)
        elif isinstance(node, exp.ForeignKey):
            self.foreign_key(table, name, tuple(column.name for column in node.expressions),
                             node.args["reference"], item)
        elif isinstance(node, exp.UniqueColumnConstraint):
            schema = node.this
            columns = tuple(column.name for column in schema.expressions)
            self.add_unique(table, name or (schema.this.name if schema.this is not None else None), columns, item)
        elif isinstance(node, exp.IndexColumnConstraint):
            columns = tuple(column.name for column in node.expressions)
            self.add_index(table, node.this.name if node.this is not None else None, columns, item)
        elif isinstance(node, exp.CheckColumnConstraint):
            self.check(table, name, node, item)
        else:
            self.skipped(item)

    def mark_primary(self, table: _Table) -> None:
        """Columns named by a table-level PRIMARY KEY are keys and never null."""
        table.columns = [
            ColumnInfo(**{**c.__dict__, "primary_key": True, "nullable": False}) if c.name in table.primary_key
            else c for c in table.columns]

    def foreign_key(self, table: _Table, name: Optional[str], columns: Tuple[str, ...], reference: exp.Reference,
                    node) -> None:
        target = reference.this
        referred = target.this.name if isinstance(target, exp.Schema) else target.name
        referred_columns = tuple(column.name for column in target.expressions) if isinstance(target, exp.Schema) \
            else ()
        actions = {"DELETE": None, "UPDATE": None}
        for option in reference.args.get("options") or []:
            match = _FK_ACTION.match(str(option))
            if match:
                actions[match.group(1).upper()] = match.group(2).upper()
        table.foreign_keys.append(ForeignKeyInfo(
            name=name, columns=columns, referred_table=referred, referred_columns=referred_columns,
            source=self.ref(f"{table.name}.fk({','.join(columns)})", node),
            on_delete=actions["DELETE"], on_update=actions["UPDATE"]))

    def add_unique(self, table: _Table, name: Optional[str], columns: Tuple[str, ...], node) -> None:
        table.uniques.append(UniqueInfo(name, columns, self.ref(f"{table.name}.unique({','.join(columns)})", node)))

    def add_index(self, table: _Table, name: Optional[str], columns: Tuple[str, ...], node) -> None:
        table.indexes.append(IndexInfo(name, columns, self.ref(f"{table.name}.index({','.join(columns)})", node)))

    def check(self, table: _Table, name: Optional[str], node: exp.CheckColumnConstraint, line_node) -> None:
        label = name or len(table.checks)
        table.checks.append(CheckInfo(name, node.this.sql(dialect=self.dialect),
                                      self.ref(f"{table.name}.check({label})", line_node)))

    def create_index(self, statement: exp.Create) -> None:
        index = statement.this
        table = self.tables.get(index.args["table"].name)
        if table is None:
            logger.warning("Index %r is on table %r, which the dump does not create: not read.",
                           index.name, index.args["table"].name)
            self.record_unread(statement)
            return
        columns = tuple(ordered.this.name for ordered in index.args["params"].args["columns"])
        if statement.args.get("unique"):
            self.add_unique(table, index.name, columns, statement)
        else:
            self.add_index(table, index.name, columns, statement)

    def alter_table(self, statement: exp.Alter) -> None:
        table = self.tables.get(statement.this.name)
        if table is None:
            self.skipped(statement)
            return
        for action in statement.args.get("actions") or []:
            if isinstance(action, exp.AddConstraint):
                for item in action.expressions:
                    self.constraint(table, item)
            else:
                logger.warning("ALTER TABLE %s: %r is not read, so the table may differ from the dump.",
                               table.name, action.sql(dialect=self.dialect)[:60])
                self.record_unread(statement)

    # -- result -----------------------------------------------------------------------------------------

    def snapshot(self) -> SchemaSnapshot:
        tables = tuple(self.freeze(table) for _, table in sorted(self.tables.items()))
        return SchemaSnapshot(dialect=_SNAPSHOT_DIALECT[self.dialect], schema=None, tables=tables,
                              source=self.ref(""), views=tuple(sorted(self.views, key=lambda v: v.object)),
                              unread=tuple(self.unread))

    def freeze(self, table: _Table) -> TableInfo:
        mysql = self.dialect == "mysql"
        foreign_keys = sorted((self.resolved(fk) for fk in table.foreign_keys),
                              key=lambda fk: (fk.columns, fk.referred_table))
        fk_columns = {fk.columns for fk in foreign_keys}
        uniques: List[UniqueInfo] = []
        for unique in table.uniques:  # one unique constraint per column list, as the live reader gives
            if unique.columns not in {u.columns for u in uniques}:
                uniques.append(unique)
        # MySQL adds an index to every foreign key, so the dump lists it too: not one the author wrote.
        indexes = [i for i in table.indexes if not (mysql and i.columns in fk_columns)]
        return TableInfo(
            name=table.name, columns=tuple(table.columns), source=self.ref(table.name) if table.line is None else
            SourceRef(SOURCE_KIND, self.uri, table.name, table.line),
            primary_key=tuple(table.primary_key), foreign_keys=tuple(foreign_keys),
            unique_constraints=tuple(sorted(uniques, key=lambda u: (u.columns, u.name or ""))),
            indexes=tuple(sorted(indexes, key=lambda i: (i.columns, i.name or ""))),
            checks=tuple(sorted(table.checks, key=lambda c: (c.name or "", c.sqltext))),
            comment=table.comment or None)

    def resolved(self, fk: ForeignKeyInfo) -> ForeignKeyInfo:
        """``REFERENCES parent`` with no column names points at the primary key of ``parent``."""
        if fk.referred_columns:
            return fk
        target = self.tables.get(fk.referred_table)
        if target is None or not target.primary_key:
            return fk
        return ForeignKeyInfo(**{**fk.__dict__, "referred_columns": tuple(target.primary_key)})


def _line(node) -> Optional[int]:
    """The line of the first identifier in ``node`` (sqlglot records it on identifiers only)."""
    identifier = node if isinstance(node, exp.Identifier) else node.find(exp.Identifier)
    return identifier.meta.get("line") if identifier is not None else None


def _default(node: exp.Expression, dialect: str) -> Optional[str]:
    """The default as a database reports it: ``DEFAULT NULL`` is no default, a string keeps its quotes."""
    if isinstance(node, exp.Null):
        return None
    return node.sql(dialect=dialect)


# The SQL dialects whose live reader (SQLAlchemy) writes a column's character set and collation into its type.
_TEXT_OPTION_DIALECTS = frozenset({"mysql", "mariadb"})


def _type_text(data_type: exp.DataType, dialect: str, text_options: Sequence[str] = ()) -> str:
    """The column type as the live reader reports it: ``text_options`` are the column's ``CHARACTER SET`` and
    ``COLLATE`` clauses, which sqlglot keeps apart from the type and SQLAlchemy keeps in it."""
    if data_type.is_type(exp.DType.ENUM):
        return "ENUM(" + ",".join("'" + value.name.replace("'", "''") + "'" for value in data_type.expressions) + ")"
    # SQLite's writer rewrites VARCHAR as TEXT and DECIMAL as REAL (its storage classes); the dump's own
    # spelling is what the live reader reports, so SQLite is written without its dialect.
    text = data_type.sql() if dialect == "sqlite" else data_type.sql(dialect=dialect)
    # sqlglot writes INTEGER as INT; SQLAlchemy, which the live reader asks, says INTEGER.
    text = re.sub(r"^INT(?![A-Z])", "INTEGER", text)
    return " ".join((text, *text_options)) if dialect in _TEXT_OPTION_DIALECTS else text
