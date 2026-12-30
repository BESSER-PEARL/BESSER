"""Read the ``.sql`` schema of a cloned GitHub repository, for "Continue from GitHub".

A repo BESSER did not create has no model. When it holds a ``.sql`` file that creates tables, that file is the
exact source of its data model, so it is read before the code is (and before any AI reading is offered).
"""

__all__ = ["RepoSql", "read_repo_sql"]

import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from pydantic import SecretStr

from besser.BUML.metamodel.structural import DomainModel
from besser.utilities.web_modeling_editor.backend.models.db_import import DbImportRequest
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError
from besser.utilities.web_modeling_editor.backend.services.reverse_engineering.db_reverse import db_to_domain_model

logger = logging.getLogger(__name__)

# A schema dump of a large database is a few MB; a bigger file is not parsed on the server.
MAX_SQL_FILE_CHARS = 5_000_000
# Folders that hold other people's files or build output, never the repo's own schema.
_SKIPPED_DIRS = frozenset({".git", "node_modules", "venv", ".venv", "vendor", "target", "build", "dist", "__pycache__"})
_CREATES_TABLE = re.compile(r"\bCREATE\s+(?:\w+\s+)*TABLE\b", re.IGNORECASE)
# What tells a dialect apart in a dump; MySQL, the one tested, is the default.
_POSTGRESQL_MARKERS = re.compile(r"\b(?:SERIAL|BIGSERIAL|CREATE\s+TYPE|CREATE\s+EXTENSION)\b|::\w+", re.IGNORECASE)
_SQLITE_MARKERS = re.compile(r"\bAUTOINCREMENT\b|\bPRAGMA\b", re.IGNORECASE)


@dataclass(frozen=True)
class RepoSql:
    """What the repo's schema file gave: the model, its deviations, its trace and which file it was read from."""
    model: DomainModel
    warnings: List[Dict[str, Any]]
    trace: Dict[str, Any]
    dialect: str
    name: str
    others: List[str]


def _dialect_of(text: str) -> str:
    if _POSTGRESQL_MARKERS.search(text):
        return "postgresql"
    if _SQLITE_MARKERS.search(text):
        return "sqlite"
    return "mysql"


def _schema_files(root: str) -> List[str]:
    """Paths (relative, ``/``-separated) of the ``.sql`` files that create tables: shallowest first, then by name."""
    found = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in _SKIPPED_DIRS)
        for file_name in sorted(files):
            if not file_name.lower().endswith(".sql"):
                continue
            path = os.path.join(folder, file_name)
            if os.path.getsize(path) > MAX_SQL_FILE_CHARS:
                logger.warning("The SQL file %s is bigger than %d characters and is not read.", file_name, MAX_SQL_FILE_CHARS)
                continue
            found.append(os.path.relpath(path, root).replace(os.sep, "/"))
    return sorted((p for p in found if _creates_table(os.path.join(root, *p.split("/")))),
                  key=lambda p: (p.count("/"), p))


def _creates_table(path: str) -> bool:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return bool(_CREATES_TABLE.search(handle.read()))
    except OSError:
        return False


def read_repo_sql(root: str) -> Optional[RepoSql]:
    """The model of the repo's first schema file (the others are named in ``others``), or None without one.

    A file that cannot be parsed is logged and skipped, so the repo falls back to the code reading.
    """
    files = _schema_files(root)
    for position, relative in enumerate(files):
        with open(os.path.join(root, *relative.split("/")), "r", encoding="utf-8", errors="replace") as handle:
            text = handle.read()
        dialect = _dialect_of(text)
        try:
            model, warnings, trace = db_to_domain_model(
                DbImportRequest(kind="ddl", source=SecretStr(text), dialect=dialect, name=relative[-200:]))
        except ConversionError as exc:
            logger.warning("The SQL file %s could not be read: %s", relative, exc)
            continue
        return RepoSql(model, warnings, trace, dialect, relative, files[position + 1:])
    return None
