"""The schema of a database as read from its source, before any mapping to B-UML.

Every extractor (a live connection, later a ``.sql`` dump) produces the same
:class:`SchemaSnapshot`, so the mapping and the trace are written once. Each item
carries a :class:`SourceRef` telling where it was read: the trace links the
recovered model elements back to it.

The records are frozen and their sequences are tuples in a fixed order (tables by
name, columns in table order), so two reads of an unchanged schema compare equal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

__all__ = [
    "SourceRef", "ColumnInfo", "ForeignKeyInfo", "UniqueInfo", "IndexInfo", "CheckInfo", "TableInfo",
    "SchemaSnapshot",
]


@dataclass(frozen=True)
class SourceRef:
    """Where an item of the schema was read.

    Attributes:
        kind: ``"db"`` for a live database (``"ddl"`` for a dump file, later).
        uri: The source, without credentials (``mysql+pymysql://db.example.org:3306/shop``).
        object: The item within it: ``orders``, ``orders.customer_id``, ``orders.fk(customer_id)``.
        line: The line of the item in a dump file (None for a live database).
    """
    kind: str
    uri: str
    object: str
    line: Optional[int] = None


@dataclass(frozen=True)
class ColumnInfo:
    """A column of a table.

    Attributes:
        name: Column name.
        type: The column type as the database reports it (``VARCHAR(50)``, ``INTEGER UNSIGNED``).
        nullable: Whether it accepts NULL.
        primary_key: Whether it is part of the table's primary key.
        default: The server default as the database reports it (None when it has none).
        enum_values: The values of an enumerated type, in declaration order (empty otherwise).
        enum_name: The name of a named enumerated type (a PostgreSQL type), None for an inline one.
        comment: The column comment (None when it has none).
        autoincrement: Whether the database numbers it itself (MySQL ``AUTO_INCREMENT``). A vendor feature the
            model does not hold, so it is left out of equality: two readers of one schema may differ on it.
        source: Where it was read.
    """
    name: str
    type: str
    nullable: bool
    primary_key: bool
    source: SourceRef
    default: Optional[str] = None
    enum_values: Tuple[str, ...] = ()
    enum_name: Optional[str] = None
    comment: Optional[str] = None
    autoincrement: bool = field(default=False, compare=False)


@dataclass(frozen=True)
class ForeignKeyInfo:
    """A foreign key of a table.

    Attributes:
        name: Constraint name (None when the database names none, as SQLite).
        columns: The constrained columns, in key order.
        referred_table: The table it references.
        referred_columns: The referenced columns, in key order.
        on_delete: The ON DELETE action (None for the database default).
        on_update: The ON UPDATE action (None for the database default).
        source: Where it was read.
    """
    name: Optional[str]
    columns: Tuple[str, ...]
    referred_table: str
    referred_columns: Tuple[str, ...]
    source: SourceRef
    on_delete: Optional[str] = None
    on_update: Optional[str] = None


@dataclass(frozen=True)
class UniqueInfo:
    """A unique constraint, or a unique index, of a table."""
    name: Optional[str]
    columns: Tuple[str, ...]
    source: SourceRef


@dataclass(frozen=True)
class IndexInfo:
    """A non-unique index of a table (not the one a database adds for a foreign key)."""
    name: Optional[str]
    columns: Tuple[str, ...]
    source: SourceRef


@dataclass(frozen=True)
class CheckInfo:
    """A CHECK constraint of a table."""
    name: Optional[str]
    sqltext: str
    source: SourceRef


@dataclass(frozen=True)
class TableInfo:
    """A table and its constraints."""
    name: str
    columns: Tuple[ColumnInfo, ...]
    source: SourceRef
    primary_key: Tuple[str, ...] = ()
    foreign_keys: Tuple[ForeignKeyInfo, ...] = ()
    unique_constraints: Tuple[UniqueInfo, ...] = ()
    indexes: Tuple[IndexInfo, ...] = ()
    checks: Tuple[CheckInfo, ...] = ()
    comment: Optional[str] = None


@dataclass(frozen=True)
class SchemaSnapshot:
    """The schema of one database.

    Attributes:
        dialect: The database dialect (``mysql``, ``sqlite``, ``postgresql``).
        schema: The schema (database) name, None when the source has none (SQLite).
        tables: The tables, by name.
        views: The views, as references only: they are not mapped.
        unread: What the reader did not understand (a trigger, a procedure, an ``ALTER`` it does not read), each
            a reference whose ``object`` is the start of the statement. Only a dump reports it: a live read
            asks the database for tables, views and their constraints only.
        source: The source as a whole.
    """
    dialect: str
    schema: Optional[str]
    tables: Tuple[TableInfo, ...]
    source: SourceRef
    views: Tuple[SourceRef, ...] = ()
    unread: Tuple[SourceRef, ...] = ()
