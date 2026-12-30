"""Read the schema of a live database through SQLAlchemy's inspector.

The source is a SQLAlchemy database URL (``env:NAME`` reads it from an environment variable), or
the path of a SQLite file (``.db``, ``.sqlite``, ``.sqlite3`` or ``.db3``). MySQL and SQLite are the databases this has been written for; another
database SQLAlchemy has a dialect and a driver for (PostgreSQL, ...) is read the same way but untested.
MySQL needs ``pymysql`` (the ``besser[db]`` extra), SQLite needs nothing. Only the default
schema is read. A SQLite file is opened read-only: reading never creates or changes it.
SQLAlchemy reports the ON DELETE / ON UPDATE action of a SQLite foreign
key only when it is a table constraint (``FOREIGN KEY (...) REFERENCES ...``), not an inline
``REFERENCES`` of a column.

The connection URL is a credential. It is never logged or stored: the snapshot
records it without user name, password or query (:func:`public_uri`), and an
error from the driver is redacted (the password literally, and any other database
URL password) before it is logged or raised.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Tuple, TypeVar

from sqlalchemy import create_engine, inspect
from urllib.parse import quote

from sqlalchemy.engine import URL, Inspector, make_url
from sqlalchemy.exc import ArgumentError, NoSuchModuleError, SQLAlchemyError
from sqlalchemy.pool import NullPool
from sqlalchemy.types import Enum as SqlEnum

from besser.BUML.notations.db_to_buml.snapshot import (
    CheckInfo, ColumnInfo, ForeignKeyInfo, IndexInfo, SchemaSnapshot, SourceRef, TableInfo, UniqueInfo,
)
from besser.utilities.secret_redaction import redact_text

__all__ = ["read_live", "public_uri"]

logger = logging.getLogger(__name__)

SOURCE_KIND = "db"
# A source that is a file path and not a URL: the file is a SQLite database.
SQLITE_SUFFIXES = (".db", ".sqlite", ".sqlite3", ".db3")
# ``env:NAME`` as a source reads the URL from that environment variable.
ENV_PREFIX = "env:"
# The column list an index on an expression reports, which has no column name.
EXPRESSION_COLUMN = "<expression>"

T = TypeVar("T")


def public_uri(url: URL) -> str:
    """``url`` without user name, password or query (which may hold a password).

    Built from the other parts: ``URL.set(password=None)`` leaves the password in place.
    """
    return URL.create(url.drivername, host=url.host, port=url.port, database=url.database).render_as_string(
        hide_password=False)


def _as_url(source: "str | os.PathLike[str]") -> URL:
    """``source`` as a URL: a SQLAlchemy URL, the path of a SQLite file, or ``env:NAME``, the name of an
    environment variable that holds the URL (so a password is not typed into a command line or a form)."""
    text = os.fspath(source)
    if text.startswith(ENV_PREFIX):
        variable = text[len(ENV_PREFIX):]
        text = os.environ.get(variable, "")
        if not text:
            raise ValueError(f"The environment variable {variable!r} is not set.")
    if "://" not in text and Path(text).suffix.lower() in SQLITE_SUFFIXES:
        return URL.create("sqlite", database=text)
    return make_url(text)


def _open_read_only(parsed: URL) -> URL:
    """The URL to connect to: a SQLite file is opened read-only, and one that is missing is an error.

    SQLite creates a file that does not exist when it is opened, so a mistyped path would give an
    empty model and leave an empty database behind.
    """
    database = parsed.database
    if parsed.get_backend_name() != "sqlite" or not database or database == ":memory:" or database.startswith("file:"):
        return parsed
    path = Path(database)
    if not path.is_file():
        raise ValueError(f"No SQLite database file at {path}.")
    return URL.create("sqlite", database=f"file:{quote(path.resolve().as_posix(), safe='/:')}",
                      query={"mode": "ro", "uri": "true"})


def read_live(url: "str | os.PathLike[str]") -> SchemaSnapshot:
    """Read the schema of the database at ``url`` (a SQLAlchemy URL, or the path of a SQLite file).

    Raises:
        ValueError: If ``url`` is not a database URL, its driver is not installed, or the
            database cannot be read. The message holds no credential.
    """
    try:
        parsed = _as_url(url)
    except ArgumentError:
        raise ValueError("Not a database URL: expected dialect+driver://user:password@host/database, "
                         "or the path of a .db, .sqlite, .sqlite3 or .db3 file.") from None
    uri = public_uri(parsed)
    secrets = [parsed.password] if parsed.password else []
    try:
        engine = create_engine(_open_read_only(parsed), poolclass=NullPool)
    except (NoSuchModuleError, ModuleNotFoundError) as exc:
        message, _ = redact_text(str(exc), env_style=False, secrets=secrets)
        raise ValueError(f"No driver to read {uri} ({message}); install the driver (besser[db] has MySQL's and PostgreSQL's).") from None
    try:
        with engine.connect() as connection:
            return _snapshot(inspect(connection), engine.dialect, uri)
    except SQLAlchemyError as exc:
        message, _ = redact_text(str(exc), env_style=False, secrets=secrets)
        logger.warning("Could not read the schema of %s: %s", uri, message)
        raise ValueError(f"Could not read the schema of {uri}: {message}") from None
    finally:
        engine.dispose()


def _optional(read: Callable[..., T], *args, default: T) -> T:
    """``read(*args)``, or ``default`` when the dialect does not support it."""
    try:
        return read(*args)
    except NotImplementedError:
        return default


def _ref(uri: str, obj: str) -> SourceRef:
    return SourceRef(SOURCE_KIND, uri, obj)


def _snapshot(inspector: Inspector, dialect, uri: str) -> SchemaSnapshot:
    schema = inspector.default_schema_name
    tables = tuple(_table(inspector, name, schema, uri, dialect) for name in sorted(inspector.get_table_names()))
    views = tuple(_ref(uri, name) for name in sorted(_optional(inspector.get_view_names, default=[])))
    return SchemaSnapshot(dialect=dialect.name, schema=schema, tables=tables, source=_ref(uri, schema or ""),
                          views=views)


def _type_text(sql_type, dialect) -> str:
    """The type as the database writes it. Compiled with the connection's dialect: ``str()`` alone loses
    MySQL's ``UNSIGNED`` and the ``(1)`` of ``TINYINT(1)``."""
    try:
        return sql_type.compile(dialect=dialect)
    except Exception:  # A dialect type that cannot compile.
        return type(sql_type).__name__


def _columns(names: Iterable[Optional[str]]) -> Tuple[str, ...]:
    return tuple(name if name else EXPRESSION_COLUMN for name in names)


def _table(inspector: Inspector, name: str, schema: Optional[str], uri: str, dialect) -> TableInfo:
    primary_key = tuple(inspector.get_pk_constraint(name).get("constrained_columns") or ())
    columns = tuple(_column(raw, name, primary_key, uri, dialect) for raw in inspector.get_columns(name))
    foreign_keys = sorted((_foreign_key(raw, name, schema, uri) for raw in inspector.get_foreign_keys(name)),
                          key=lambda fk: (fk.columns, fk.referred_table))
    fk_columns = {fk.columns for fk in foreign_keys}

    uniques: List[UniqueInfo] = []
    for raw in _optional(inspector.get_unique_constraints, name, default=[]):
        cols = _columns(raw.get("column_names") or ())
        uniques.append(UniqueInfo(raw.get("name"), cols, _ref(uri, f"{name}.unique({','.join(cols)})")))
    indexes: List[IndexInfo] = []
    for raw in _optional(inspector.get_indexes, name, default=[]):
        cols = _columns(raw.get("column_names") or ())
        if raw.get("unique"):
            if cols not in {u.columns for u in uniques}:
                uniques.append(UniqueInfo(raw.get("name"), cols, _ref(uri, f"{name}.unique({','.join(cols)})")))
        elif dialect.name != "mysql" or cols not in fk_columns:  # only MySQL adds an index to every foreign key
            indexes.append(IndexInfo(raw.get("name"), cols, _ref(uri, f"{name}.index({','.join(cols)})")))
    checks = [CheckInfo(raw.get("name"), str(raw.get("sqltext", "")),
                        _ref(uri, f"{name}.check({raw.get('name') or index})"))
              for index, raw in enumerate(_optional(inspector.get_check_constraints, name, default=[]))]
    comment = _optional(inspector.get_table_comment, name, default={}).get("text")
    return TableInfo(
        name=name, columns=columns, source=_ref(uri, name), primary_key=primary_key,
        foreign_keys=tuple(foreign_keys),
        unique_constraints=tuple(sorted(uniques, key=lambda u: (u.columns, u.name or ""))),
        indexes=tuple(sorted(indexes, key=lambda i: (i.columns, i.name or ""))),
        checks=tuple(sorted(checks, key=lambda c: (c.name or "", c.sqltext))),
        comment=comment or None,
    )


def _column(raw: dict, table: str, primary_key: Tuple[str, ...], uri: str, dialect) -> ColumnInfo:
    sql_type = raw["type"]
    enum_values: Tuple[str, ...] = ()
    enum_name = None
    if isinstance(sql_type, SqlEnum):
        enum_values = tuple(str(value) for value in sql_type.enums)
        enum_name = sql_type.name
    default = raw.get("default")
    return ColumnInfo(
        name=raw["name"], type=_type_text(sql_type, dialect),
        # SQLite reports an INTEGER PRIMARY KEY as nullable, but a key is never null.
        nullable=bool(raw.get("nullable", True)) and raw["name"] not in primary_key,
        primary_key=raw["name"] in primary_key, source=_ref(uri, f"{table}.{raw['name']}"),
        default=None if default is None else str(default), enum_values=enum_values, enum_name=enum_name,
        comment=raw.get("comment") or None, autoincrement=raw.get("autoincrement") is True,
    )


def _foreign_key(raw: dict, table: str, schema: Optional[str], uri: str) -> ForeignKeyInfo:
    columns = tuple(raw.get("constrained_columns") or ())
    referred = raw["referred_table"]
    if raw.get("referred_schema") and raw["referred_schema"] != schema:  # a table of another schema
        referred = f"{raw['referred_schema']}.{referred}"
    options = raw.get("options") or {}
    return ForeignKeyInfo(
        name=raw.get("name"), columns=columns, referred_table=referred,
        referred_columns=tuple(raw.get("referred_columns") or ()),
        source=_ref(uri, f"{table}.fk({','.join(columns)})"),
        on_delete=options.get("ondelete"), on_update=options.get("onupdate"),
    )
