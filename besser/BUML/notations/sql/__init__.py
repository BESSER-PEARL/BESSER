"""SQL scripts (``CREATE TABLE``) read as a B-UML class diagram: see :func:`read_sql`."""

from .script import SQLImportError
from .sql_to_buml import read_sql

__all__ = ["SQLImportError", "read_sql"]
