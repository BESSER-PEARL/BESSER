"""Recover a B-UML domain model from an existing database, with the trace of where each element came from.

>>> result = db_to_buml("sqlite:///shop.db")              # doctest: +SKIP
>>> result = db_to_buml(dump_text, kind="ddl")            # doctest: +SKIP
>>> result.model, result.trace, result.deviations              # doctest: +SKIP

Three steps, each usable on its own: an extractor reads the schema into a
:class:`SchemaSnapshot` (:func:`read_live` for a database, :func:`read_ddl` for a ``.sql`` dump), :func:`snapshot_to_buml` maps it to a model
and lists what the model cannot hold, and :func:`recovery_trace` records the trace
links from each database item to the elements recovered from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Tuple

from besser.BUML.metamodel.structural import DomainModel
from besser.BUML.metamodel.traceability import TraceModel
from besser.BUML.notations.db_to_buml.extractors.ddl import read_ddl
from besser.BUML.notations.db_to_buml.extractors.live import public_uri, read_live
from besser.BUML.notations.db_to_buml.mapping import (
    Deviation, DeviationKind, DeviationLimit, Provenance, Recovery, Rule, element_id, map_column_type, snapshot_to_buml,
)
from besser.BUML.notations.db_to_buml.snapshot import (
    CheckInfo, ColumnInfo, ForeignKeyInfo, IndexInfo, SchemaSnapshot, SourceRef, TableInfo, UniqueInfo,
)
from besser.BUML.notations.db_to_buml.trace import TOOL_NAME, recovery_trace
from besser.utilities.provenance import get_besser_version

__all__ = [
    "db_to_buml", "RecoveryResult", "read_live", "read_ddl", "public_uri", "snapshot_to_buml", "recovery_trace",
    "map_column_type", "element_id", "Deviation", "DeviationKind", "DeviationLimit", "Provenance", "Recovery", "Rule", "TOOL_NAME",
    "SchemaSnapshot", "TableInfo", "ColumnInfo", "ForeignKeyInfo", "UniqueInfo", "IndexInfo", "CheckInfo",
    "SourceRef",
]

SOURCE_KINDS = ("live", "ddl")


@dataclass(frozen=True)
class RecoveryResult:
    """A recovered model, its trace, what it deviates in and the snapshot it was mapped from."""
    model: DomainModel
    trace: TraceModel
    deviations: Tuple[Deviation, ...]
    snapshot: SchemaSnapshot


def db_to_buml(source: str, *, kind: str = "live", model_name: Optional[str] = None,
               actor_name: str = "user", dialect: str = "mysql", name: str = "dump.sql") -> RecoveryResult:
    """Recover a domain model from a database.

    Args:
        source: For ``kind="live"``, a SQLAlchemy database URL (``mysql+pymysql://user:pw@host/shop``) or
            the path of a SQLite file (``.db``, ``.sqlite``, ``.sqlite3``, ``.db3``). For ``kind="ddl"``,
            the text of a ``.sql`` dump.
        kind: How to read ``source``: ``"live"`` connects to the database, ``"ddl"`` parses a dump.
        model_name: Name of the model (the schema name when None).
        actor_name: Who ran the recovery, recorded in the trace.
        dialect: The SQL dialect of a dump (``mysql``, ``sqlite``, ``postgresql``); ignored for ``"live"``.
        name: What a dump is called in the trace (a file name); ignored for ``"live"``.

    Raises:
        ValueError: If ``kind`` is unknown or the database cannot be read (the message holds no
            credential).
    """
    if kind not in SOURCE_KINDS:
        raise ValueError(f"Unknown source kind {kind!r}; expected one of {', '.join(SOURCE_KINDS)}.")
    started_at = datetime.now(timezone.utc)
    snapshot = read_live(source) if kind == "live" else read_ddl(source, dialect, name)
    recovery = snapshot_to_buml(snapshot, model_name)
    trace = recovery_trace(snapshot, recovery, actor_name=actor_name, tool_version=get_besser_version(),
                           started_at=started_at, ended_at=datetime.now(timezone.utc),
                           source_text=source if kind == "ddl" else None)
    return RecoveryResult(recovery.model, trace, recovery.deviations, snapshot)
