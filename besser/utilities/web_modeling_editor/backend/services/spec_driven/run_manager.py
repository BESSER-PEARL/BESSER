"""Durable ownership and replay for spec-driven generation runs.

The LLM runner produces an asynchronous stream of SSE frames.  Historically
the HTTP response consumed that generator directly, which made the browser
connection the effective owner of the worker: closing the response closed the
generator and could release the run while its blocking worker was still
finishing.

This module inserts a durable boundary between the producer and subscribers:

* one background task consumes the runner until it really terminates;
* every redacted SSE frame is assigned a monotonically increasing sequence;
* frames and run status are stored in SQLite before subscribers see them;
* any number of short-lived HTTP subscribers can replay from a sequence;
* losing every subscriber starts a configurable grace period before the
  producer is cooperatively stopped, limiting unattended BYOK spend.

The SQLite store intentionally contains events and lifecycle metadata only.
It never stores the generation request or the user's API key.  A server restart
marks formerly-running records as ``interrupted``; the existing checkpoint
resume endpoint can then continue them when the client re-supplies its request.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Callable, Literal, Optional

try:
    import fcntl
except ImportError:  # Windows: no flock
    fcntl = None

from besser.utilities.web_modeling_editor.backend.services.cleanup import TEMP_DIR_MAX_AGE_HOURS
from besser.utilities.web_modeling_editor.backend.settings import BackendSettings

from .run_record import FINISHED_UNCLEAN
from .sse_events import ErrorEvent, format_sse

logger = logging.getLogger(__name__)


class RunStoreLocked(RuntimeError):
    """Another store, in this process or another, already has this run store open."""


class ServerStopping(RuntimeError):
    """The process is shutting down and starts no new run."""


RunStatus = Literal[
    "queued",
    "running",
    "succeeded",
    "completed_with_blockers",
    "completed_unverified",
    "partial",
    "failed",
    "cancelled",
    "abandoned",
    "interrupted",
]

TERMINAL_RUN_STATUSES = frozenset(
    {"succeeded", "completed_with_blockers", "completed_unverified", "partial", "failed",
     "cancelled", "abandoned", "interrupted"}
)
_NON_TERMINAL_ERROR_CODES = frozenset({"COST_CAP", "TIMEOUT", "INCOMPLETE"})
_DEFAULT_DB_NAME = "besser_spec_driven_runs.sqlite3"
_HEARTBEAT_SECONDS = 15.0
# Run rows outlive their events as long as services/cleanup.py keeps a run's
# (resumable) workspace, and a resume must continue its numbering.
_RUN_RECORD_RETENTION_SECONDS = TEMP_DIR_MAX_AGE_HOURS * 3600
_INTERRUPTED_MESSAGE = "The server restarted before this run finished."
_LOST_MESSAGE = "The server could not save this run's progress, so the run stopped before it finished."
# How long a frame the store refuses (a full disk, a held lock) is tried again before the run is stopped.
_STORE_RETRY_SECONDS = 30.0
_STORE_RETRY_INTERVAL_SECONDS = 1.0
_SHUTDOWN_MESSAGE = "The server is restarting, so this run stopped before it finished."


@dataclass(frozen=True)
class StoredRunEvent:
    run_id: str
    sequence: int
    event_type: str
    frame: bytes
    created_at: float
    payload: dict


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    status: RunStatus
    created_at: float
    updated_at: float
    last_sequence: int
    terminal_event: Optional[str] = None
    error: Optional[str] = None
    subscriber_count: int = 0
    last_subscriber_at: Optional[float] = None
    disconnected_at: Optional[float] = None
    abandonment_requested_at: Optional[float] = None
    resume_available: bool = False

    def to_api_dict(self) -> dict:
        """Camel-cased status payload for the runs API; carries no request secrets."""
        return {
            "runId": self.run_id,
            "status": self.status,
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
            "lastSequence": self.last_sequence,
            "terminalEvent": self.terminal_event,
            "error": self.error,
            "subscriberCount": self.subscriber_count,
            "lastSubscriberAt": self.last_subscriber_at,
            "disconnectedAt": self.disconnected_at,
            "abandonmentRequestedAt": self.abandonment_requested_at,
            "resumeAvailable": self.resume_available,
        }


@dataclass
class _AbandonmentPolicy:
    grace_seconds: float
    cancel: Callable[[], None]
    resume_available: Optional[Callable[[], bool]] = None
    #: ``time.monotonic()`` of the last ``events.json`` poll; a poller is present.
    last_polled_at: Optional[float] = None


def default_store_path(settings: Optional[BackendSettings] = None) -> str:
    """``BESSER_LLM_RUN_STORE_PATH`` (from ``settings``, else read now) or a DB file in the system temp dir."""
    configured = (settings or BackendSettings()).llm_run_store_path
    return configured or os.path.join(tempfile.gettempdir(), _DEFAULT_DB_NAME)


def _lock_store(path: str) -> Optional[int]:
    """Hold ``<path>.lock`` exclusively, so one store writes ``path``; the fd, or ``None`` without fcntl.

    ``flock`` belongs to the open file, not the process: a second store in the
    same process is refused too. Closing the fd, or the process exiting,
    releases it.
    """
    if fcntl is None:
        logger.warning("No file locking on this platform: nothing stops a second process opening %s", path)
        return None
    lock_path = f"{path}.lock"
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise RunStoreLocked(
            f"The run store {path} is already open, by another process or store (lock {lock_path}); "
            "a second opener would mark that process's live runs interrupted."
        ) from None
    return fd


def _parse_frame(frame: bytes) -> tuple[str, dict]:
    """Return the event name and JSON body from one canonical SSE frame."""
    text = frame.decode("utf-8", errors="replace")
    event_type = "message"
    data_lines: list[str] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        if line.startswith("event:"):
            event_type = line[6:].strip() or "message"
        elif line.startswith("data:"):
            value = line[5:]
            data_lines.append(value[1:] if value.startswith(" ") else value)
    payload: dict = {}
    if data_lines:
        try:
            decoded = json.loads("\n".join(data_lines))
            if isinstance(decoded, dict):
                payload = decoded
        except (TypeError, ValueError):
            logger.warning("Could not parse generated SSE frame for durable replay")
    if isinstance(payload.get("event"), str):
        event_type = payload["event"]
    return event_type, payload


# How the runner words a run a cancel request ended (``runner.py``), and what it says instead
# when the server cancelled the run because nobody was connected to it.
_CANCELLED_WORDING = "The run was cancelled before"
_ABANDONED_WORDING = "The run stopped before it finished: nobody was connected to it any more."


def _name_the_disconnect(event_type: str, payload: dict) -> Optional[bytes]:
    """A cancelled run's ``done`` frame, or the warning before it, saying that the server stopped the
    abandoned run and not the user; None for any other frame."""
    changed = {}
    if event_type == "done" and payload.get("cancelled"):
        changed["reason"] = "abandoned"
    text = {"done": "incompleteReason", "error": "message"}.get(event_type)
    if text and str(payload.get(text) or "").startswith(_CANCELLED_WORDING):
        changed[text] = _ABANDONED_WORDING
    if not changed:
        return None
    body = json.dumps({**payload, **changed}, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event_type}\ndata: {body}\n\n".encode("utf-8")


def _ends_run(event_type: Optional[str], payload: dict) -> bool:
    """Whether a stored frame is a run's terminal one: ``done``, or an ``error`` that is not a warning."""
    return event_type == "done" or (
        event_type == "error" and payload.get("code") not in _NON_TERMINAL_ERROR_CODES)


def _add_sequence(frame: bytes, sequence: int) -> tuple[bytes, str, dict]:
    """Add both SSE ``id`` and JSON ``sequence`` to a generated frame."""
    event_type, payload = _parse_frame(frame)
    payload = {**payload, "sequence": sequence}
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    sequenced = (
        f"id: {sequence}\n"
        f"event: {event_type}\n"
        f"data: {body}\n\n"
    ).encode("utf-8")
    return sequenced, event_type, payload


class SqliteRunEventStore:
    """Small synchronous SQLite event store protected by a process lock.

    SQLite calls are intentionally short (one indexed lookup/insert/update per
    emitted event).  WAL mode lets status/replay readers proceed while the
    producer appends.  The interface is kept independent from the run manager
    so a PostgreSQL implementation can replace it for a multi-instance deploy.
    """

    def __init__(
        self,
        path: Optional[str] = None,
        *,
        has_checkpoint: Optional[Callable[[str], bool]] = None,
    ) -> None:
        """Open (creating if needed) the SQLite store at ``path`` or the default path.

        Runs a previous process left unfinished are marked ``interrupted`` and
        given a terminal frame; ``has_checkpoint(run_id)`` says whether each can
        be resumed (``False`` for all when omitted).

        Raises ``RunStoreLocked`` when another store has the file open, before
        anything is written to it.
        """
        self.path = path or default_store_path()
        self._has_checkpoint = has_checkpoint
        self._lock_fd: Optional[int] = None
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self._lock_fd = _lock_store(self.path)
        self._lock = threading.RLock()
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = sqlite3.connect(
                self.path,
                timeout=10.0,
                check_same_thread=False,
            )
            self._conn = conn
            self._conn.row_factory = sqlite3.Row
            with self._lock, self._conn:
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA synchronous=NORMAL")
                self._conn.execute("PRAGMA foreign_keys=ON")
                self._conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS spec_runs (
                        run_id TEXT PRIMARY KEY,
                        status TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL,
                        last_sequence INTEGER NOT NULL DEFAULT 0,
                        terminal_event TEXT,
                        error TEXT,
                        subscriber_count INTEGER NOT NULL DEFAULT 0,
                        last_subscriber_at REAL,
                        disconnected_at REAL,
                        abandonment_requested_at REAL,
                        resume_available INTEGER NOT NULL DEFAULT 0,
                        events_swept_at REAL
                    );

                    CREATE TABLE IF NOT EXISTS spec_run_events (
                        run_id TEXT NOT NULL,
                        sequence INTEGER NOT NULL,
                        event_type TEXT NOT NULL,
                        frame BLOB NOT NULL,
                        payload_json TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        PRIMARY KEY (run_id, sequence),
                        FOREIGN KEY (run_id) REFERENCES spec_runs(run_id)
                            ON DELETE CASCADE
                    );

                    CREATE INDEX IF NOT EXISTS idx_spec_runs_updated_at
                        ON spec_runs(updated_at);
                    """
                )
                # Older run databases predate subscriber lifecycle columns.
                # SQLite has no ADD COLUMN IF NOT EXISTS, so inspect and migrate
                # each additive field explicitly.
                existing_columns = {
                    str(row["name"])
                    for row in self._conn.execute(
                        "PRAGMA table_info(spec_runs)"
                    ).fetchall()
                }
                additive_columns = {
                    "subscriber_count": "INTEGER NOT NULL DEFAULT 0",
                    "last_subscriber_at": "REAL",
                    "disconnected_at": "REAL",
                    "abandonment_requested_at": "REAL",
                    "resume_available": "INTEGER NOT NULL DEFAULT 0",
                    # Set by sweep_expired when it deletes the run's events.
                    "events_swept_at": "REAL",
                }
                for column, declaration in additive_columns.items():
                    if column not in existing_columns:
                        self._conn.execute(
                            f"ALTER TABLE spec_runs ADD COLUMN {column} {declaration}"
                        )
                if "events_swept_at" not in existing_columns:
                    # Older stores did not record a sweep: a finished run that had
                    # events and holds none was swept.
                    self._conn.execute(
                        """
                        UPDATE spec_runs SET events_swept_at = updated_at
                         WHERE status NOT IN ('queued', 'running') AND last_sequence > 0
                           AND run_id NOT IN (SELECT run_id FROM spec_run_events)
                        """
                    )
                # No producer can survive a Python process restart.  Preserve its
                # events/checkpoint but tell reconnecting clients the truth.
                now = time.time()
                self._conn.execute(
                    """
                    UPDATE spec_runs
                       SET status = 'interrupted', updated_at = ?,
                           terminal_event = 'interrupted', subscriber_count = 0,
                           disconnected_at = COALESCE(disconnected_at, ?)
                     WHERE status IN ('queued', 'running')
                    """,
                    (now, now),
                )
            self._finish_interrupted_runs()
        except BaseException:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            if self._lock_fd is not None:
                try:
                    os.close(self._lock_fd)
                finally:
                    self._lock_fd = None
            raise

    def _finish_interrupted_runs(self) -> None:
        """Give each ``interrupted`` run that lacks one a terminal ``error`` frame, cause ``worker_lost``.

        Without it a reconnecting client gets an empty stream and no outcome.
        A run whose events were already swept is left alone, and so is one a
        shutdown ended (its frame, cause ``shutdown``, is terminal).
        """
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT r.run_id, r.events_swept_at, e.event_type, e.payload_json
                  FROM spec_runs r
                  LEFT JOIN spec_run_events e
                    ON e.run_id = r.run_id AND e.sequence = r.last_sequence
                 WHERE r.status = 'interrupted'
                """
            ).fetchall()
        for row in rows:
            run_id = row["run_id"]
            if row["events_swept_at"] is not None:
                continue
            if _ends_run(row["event_type"], json.loads(row["payload_json"] or "{}")):
                continue
            self.append_worker_lost(run_id, _INTERRUPTED_MESSAGE)

    def append_worker_lost(self, run_id: str, message: str) -> None:
        """Give ``run_id`` a terminal ``error`` frame, cause ``worker_lost``, that says whether it can be resumed."""
        can_resume = False
        if self._has_checkpoint is not None:
            try:
                can_resume = bool(self._has_checkpoint(run_id))
            except Exception:
                logger.exception("Could not inspect checkpoint for interrupted run %s", run_id)
        self.append(run_id, format_sse(ErrorEvent(
            code="INTERNAL", message=message, resumeAvailable=can_resume, cause="worker_lost",
        )))
        self.set_resume_available(run_id, can_resume)

    def close(self) -> None:
        """Close the SQLite connection, then release the store's lock."""
        with self._lock:
            self._conn.close()
            if self._lock_fd is not None:
                os.close(self._lock_fd)
                self._lock_fd = None

    def writable(self) -> bool:
        """Whether a write transaction can start on the store now (for ``/health``)."""
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                self._conn.rollback()
            except sqlite3.Error:
                logger.warning("The run store %s cannot be written", self.path, exc_info=True)
                return False
        return True

    def begin_run(self, run_id: str, *, resume: bool = False) -> RunRecord:
        """Create a queued run, or with ``resume`` reset an existing one and its events."""
        now = time.time()
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT run_id FROM spec_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO spec_runs(
                        run_id, status, created_at, updated_at, last_sequence
                    ) VALUES (?, 'queued', ?, ?, 0)
                    """,
                    (run_id, now, now),
                )
            elif not resume:
                raise ValueError(f"Run {run_id} already exists")
            else:
                # A resume is a new attempt under the same capability ID.
                # Old terminal frames must not be replayed before the resumed
                # attempt's events, so drop them atomically. Numbering goes on
                # from the old high-water mark: a cursor a client kept from the
                # previous attempt is then below every new frame, and a client
                # that dedupes on ``sequence <= cursor`` drops none of them.
                self._conn.execute(
                    "DELETE FROM spec_run_events WHERE run_id = ?", (run_id,)
                )
                self._conn.execute(
                    """
                    UPDATE spec_runs
                       SET status = 'queued', updated_at = ?,
                           terminal_event = NULL, error = NULL,
                           subscriber_count = 0, disconnected_at = NULL,
                           abandonment_requested_at = NULL,
                           resume_available = 0, events_swept_at = NULL
                     WHERE run_id = ?
                    """,
                    (now, run_id),
                )
        record = self.get_run(run_id)
        if record is None:  # pragma: no cover - guarded by the transaction
            raise RuntimeError(f"Could not create run {run_id}")
        return record

    def append(self, run_id: str, frame: bytes) -> StoredRunEvent:
        """Store one SSE frame under the run's next sequence number and return it."""
        created_at = time.time()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT last_sequence FROM spec_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown run {run_id}")
            sequence = int(row["last_sequence"]) + 1
            sequenced, event_type, payload = _add_sequence(frame, sequence)
            self._conn.execute(
                """
                INSERT INTO spec_run_events(
                    run_id, sequence, event_type, frame, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    sequence,
                    event_type,
                    sequenced,
                    json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                    created_at,
                ),
            )
            self._conn.execute(
                """
                UPDATE spec_runs
                   SET last_sequence = ?, updated_at = ?
                 WHERE run_id = ?
                """,
                (sequence, created_at, run_id),
            )
        return StoredRunEvent(
            run_id=run_id,
            sequence=sequence,
            event_type=event_type,
            frame=sequenced,
            created_at=created_at,
            payload=payload,
        )

    def replay_floor(self, run_id: str) -> int:
        """The highest sequence no longer stored: a resume drops the previous
        attempt's frames but keeps numbering, so nothing at or below it exists."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT (SELECT MIN(sequence) FROM spec_run_events WHERE run_id = ?) AS first,
                       last_sequence
                  FROM spec_runs WHERE run_id = ?
                """,
                (run_id, run_id),
            ).fetchone()
        if row is None:
            return 0
        return int(row["last_sequence"]) if row["first"] is None else int(row["first"]) - 1

    def events_swept(self, run_id: str) -> bool:
        """True when ``sweep_expired`` deleted the run's events and no resume has begun since."""
        with self._lock:
            row = self._conn.execute(
                "SELECT events_swept_at FROM spec_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        return row is not None and row["events_swept_at"] is not None

    def set_status(
        self,
        run_id: str,
        status: RunStatus,
        *,
        terminal_event: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        """Record the run's lifecycle status and optional terminal event / error."""
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE spec_runs
                   SET status = ?, updated_at = ?, terminal_event = ?, error = ?
                 WHERE run_id = ?
                """,
                (status, time.time(), terminal_event, error, run_id),
            )

    def get_run(self, run_id: str) -> Optional[RunRecord]:
        """Return the stored run record, or None when unknown."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM spec_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        return RunRecord(
            run_id=row["run_id"],
            status=row["status"],
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            last_sequence=int(row["last_sequence"]),
            terminal_event=row["terminal_event"],
            error=row["error"],
            subscriber_count=int(row["subscriber_count"] or 0),
            last_subscriber_at=(
                float(row["last_subscriber_at"])
                if row["last_subscriber_at"] is not None
                else None
            ),
            disconnected_at=(
                float(row["disconnected_at"])
                if row["disconnected_at"] is not None
                else None
            ),
            abandonment_requested_at=(
                float(row["abandonment_requested_at"])
                if row["abandonment_requested_at"] is not None
                else None
            ),
            resume_available=bool(row["resume_available"]),
        )

    def set_subscriber_count(self, run_id: str, count: int) -> None:
        """Persist subscriber presence without exposing subscriber identity."""
        now = time.time()
        safe_count = max(0, count)
        with self._lock, self._conn:
            if safe_count > 0:
                self._conn.execute(
                    """
                    UPDATE spec_runs
                       SET subscriber_count = ?, last_subscriber_at = ?,
                           disconnected_at = NULL, updated_at = ?
                     WHERE run_id = ?
                    """,
                    (safe_count, now, now, run_id),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE spec_runs
                       SET subscriber_count = 0, last_subscriber_at = ?,
                           disconnected_at = ?, updated_at = ?
                     WHERE run_id = ?
                    """,
                    (now, now, now, run_id),
                )

    def mark_abandonment_requested(self, run_id: str) -> None:
        """Stamp the time a disconnected run was asked to cancel."""
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE spec_runs
                   SET abandonment_requested_at = ?, updated_at = ?
                 WHERE run_id = ?
                """,
                (now, now, run_id),
            )

    def set_resume_available(self, run_id: str, available: bool) -> None:
        """Record whether the run's workspace can still be resumed."""
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE spec_runs
                   SET resume_available = ?, updated_at = ?
                 WHERE run_id = ?
                """,
                (1 if available else 0, time.time(), run_id),
            )

    def events_after(
        self,
        run_id: str,
        sequence: int,
        *,
        limit: int = 250,
    ) -> list[StoredRunEvent]:
        """Return up to ``limit`` stored events with a sequence above ``sequence``."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT run_id, sequence, event_type, frame, payload_json, created_at
                  FROM spec_run_events
                 WHERE run_id = ? AND sequence > ?
                 ORDER BY sequence ASC
                 LIMIT ?
                """,
                (run_id, max(0, sequence), max(1, limit)),
            ).fetchall()
        events: list[StoredRunEvent] = []
        for row in rows:
            try:
                payload = json.loads(row["payload_json"])
            except (TypeError, ValueError):
                payload = {}
            events.append(
                StoredRunEvent(
                    run_id=row["run_id"],
                    sequence=int(row["sequence"]),
                    event_type=row["event_type"],
                    frame=bytes(row["frame"]),
                    created_at=float(row["created_at"]),
                    payload=payload,
                )
            )
        return events

    def sweep_expired(self, ttl_seconds: int, record_ttl_seconds: int = 0) -> int:
        """Delete the events of finished runs idle longer than ``ttl_seconds``; return how many runs.

        The small run row (with ``last_sequence``) stays until no workspace of
        the run can still be resumed, so a later resume keeps numbering, and at
        least ``record_ttl_seconds``.
        """
        now = time.time()
        events_cutoff = now - max(1, ttl_seconds)
        record_cutoff = now - max(ttl_seconds, record_ttl_seconds, _RUN_RECORD_RETENTION_SECONDS)
        with self._lock, self._conn:
            expired = """
                SELECT run_id FROM spec_runs
                 WHERE updated_at < ? AND status NOT IN ('queued', 'running')
            """
            swept = self._conn.execute(
                f"SELECT COUNT(DISTINCT run_id) FROM spec_run_events WHERE run_id IN ({expired})",
                (events_cutoff,),
            ).fetchone()[0]
            # Not updated_at: the record cutoff below is measured from it.
            self._conn.execute(
                f"""
                UPDATE spec_runs SET events_swept_at = ?
                 WHERE run_id IN (SELECT run_id FROM spec_run_events WHERE run_id IN ({expired}))
                """,
                (now, events_cutoff),
            )
            self._conn.execute(
                f"DELETE FROM spec_run_events WHERE run_id IN ({expired})",
                (events_cutoff,),
            )
            self._conn.execute(
                f"DELETE FROM spec_runs WHERE run_id IN ({expired})",
                (record_cutoff,),
            )
            return int(swept)

    def clear(self) -> None:
        """Remove all records. Intended for isolated tests only."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM spec_run_events")
            self._conn.execute("DELETE FROM spec_runs")


class DurableRunManager:
    """Own producer tasks and expose replayable event subscriptions."""

    def __init__(self, store: Optional[SqliteRunEventStore] = None) -> None:
        """Wrap ``store`` (a fresh SQLite store by default) with in-process run state."""
        self.store = store or SqliteRunEventStore()
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._conditions: dict[str, asyncio.Condition] = {}
        self._subscriber_counts: dict[str, int] = {}
        self._abandonment_policies: dict[str, _AbandonmentPolicy] = {}
        self._abandonment_tasks: dict[str, asyncio.Task[None]] = {}
        self._abandonment_triggered: set[str] = set()
        self._generations: dict[str, int] = {}
        #: ``run_id`` -> its ``cancel`` and ``resume_available`` callables, for ``shut_down``.
        self._stop_hooks: dict[str, tuple[Optional[Callable[[], None]], Optional[Callable[[], bool]]]] = {}
        #: Runs ``shut_down`` ended: their stored outcome is its frame, the source's later frames are dropped.
        self._shut_down_runs: set[str] = set()
        #: The final ``(status, terminal_event, error)`` of the runs whose store refused it (``get_run``).
        self._refused_statuses: dict[str, tuple[RunStatus, Optional[str], Optional[str]]] = {}
        #: Set by ``shut_down``: ``start`` raises ``ServerStopping``.
        self.stopping = False
        self._lock = asyncio.Lock()

    async def start(
        self,
        run_id: str,
        source: AsyncIterator[bytes],
        *,
        resume: bool = False,
        cancel: Optional[Callable[[], None]] = None,
        on_abandoned: Optional[Callable[[], None]] = None,
        resume_available: Optional[Callable[[], bool]] = None,
        disconnect_grace_seconds: float = 300.0,
    ) -> RunRecord:
        """Register the run and start draining ``source`` into the store in the background.

        ``cancel`` stops the run's worker; it is called when the drain stops
        before ``source`` ends (a store failure, shutdown), so no worker keeps
        spending once nothing records its events.

        Raises ``ServerStopping`` once ``shut_down`` has been called.
        """
        async with self._lock:
            if self.stopping:
                raise ServerStopping("The server is shutting down and starts no new run.")
            existing_task = self._tasks.get(run_id)
            if existing_task is not None and not existing_task.done():
                raise ValueError(f"Run {run_id} is already active")
            record = self.store.begin_run(run_id, resume=resume)
            self._refused_statuses.pop(run_id, None)
            # Before the task exists: a failure here reaches the caller, which
            # still owns the run's slot and reservation and releases them.
            self.store.set_status(run_id, "running")
            self.store.set_subscriber_count(run_id, 0)
            generation = self._generations.get(run_id, 0) + 1
            self._generations[run_id] = generation
            condition = asyncio.Condition()
            self._conditions[run_id] = condition
            task = asyncio.create_task(
                self._drive(run_id, source, condition, generation, cancel),
                name=f"spec-driven-run-{run_id[:8]}",
            )
            self._tasks[run_id] = task
            self._subscriber_counts[run_id] = 0
            self._stop_hooks[run_id] = (cancel, resume_available)
            if on_abandoned is not None:
                self._abandonment_policies[run_id] = _AbandonmentPolicy(
                    grace_seconds=max(0.0, float(disconnect_grace_seconds)),
                    cancel=on_abandoned,
                    resume_available=resume_available,
                )
                self._arm_abandonment_locked(run_id, generation)
            return record

    def _arm_abandonment_locked(self, run_id: str, generation: int) -> None:
        """Start/restart the grace timer. Caller must hold ``self._lock``."""
        previous = self._abandonment_tasks.pop(run_id, None)
        if previous is not None and not previous.done():
            previous.cancel()
        policy = self._abandonment_policies.get(run_id)
        producer = self._tasks.get(run_id)
        if (
            policy is None
            or self._generations.get(run_id) != generation
            or self._subscriber_counts.get(run_id, 0) > 0
            or producer is None
            or producer.done()
        ):
            return
        self._abandonment_tasks[run_id] = asyncio.create_task(
            self._cancel_if_still_abandoned(
                run_id, generation, policy.grace_seconds
            ),
            name=f"spec-driven-abandon-{run_id[:8]}",
        )

    def touch(self, run_id: str) -> None:
        """Record that a client polled the run: polling counts as presence."""
        policy = self._abandonment_policies.get(run_id)
        if policy is not None:
            policy.last_polled_at = time.monotonic()

    async def _cancel_if_still_abandoned(
        self,
        run_id: str,
        generation: int,
        grace_seconds: float,
    ) -> None:
        delay = grace_seconds
        callback: Optional[Callable[[], None]] = None
        while callback is None:
            try:
                await asyncio.sleep(delay)
            except asyncio.CancelledError:
                return
            async with self._lock:
                if self._abandonment_tasks.get(run_id) is not asyncio.current_task():
                    return
                producer = self._tasks.get(run_id)
                policy = self._abandonment_policies.get(run_id)
                if (
                    policy is None
                    or self._generations.get(run_id) != generation
                    or producer is None
                    or producer.done()
                    or self._subscriber_counts.get(run_id, 0) > 0
                ):
                    self._abandonment_tasks.pop(run_id, None)
                    return
                # A poll within the grace period: wait out the rest of it from that poll.
                if policy.last_polled_at is not None:
                    since_poll = time.monotonic() - policy.last_polled_at
                    if since_poll < grace_seconds:
                        delay = grace_seconds - since_poll
                        continue
                self._abandonment_tasks.pop(run_id, None)
                self._abandonment_triggered.add(run_id)
                self._note(self.store.mark_abandonment_requested, run_id)
                callback = policy.cancel

        try:
            callback()
        except Exception:
            logger.exception("Could not cancel abandoned run %s", run_id)

    async def _subscriber_joined(
        self, run_id: str, generation: Optional[int]
    ) -> bool:
        async with self._lock:
            if (
                generation is not None
                and self._generations.get(run_id) != generation
            ):
                return False
            count = self._subscriber_counts.get(run_id, 0) + 1
            self._subscriber_counts[run_id] = count
            timer = self._abandonment_tasks.pop(run_id, None)
            if timer is not None and not timer.done():
                timer.cancel()
            self._note(self.store.set_subscriber_count, run_id, count)
            return True

    async def _subscriber_left(
        self, run_id: str, generation: Optional[int]
    ) -> None:
        async with self._lock:
            if (
                generation is not None
                and self._generations.get(run_id) != generation
            ):
                return
            count = max(0, self._subscriber_counts.get(run_id, 0) - 1)
            self._subscriber_counts[run_id] = count
            self._note(self.store.set_subscriber_count, run_id, count)
            if count == 0:
                if run_id in self._tasks:
                    current_generation = self._generations.get(run_id)
                    if current_generation is not None:
                        self._arm_abandonment_locked(run_id, current_generation)
                else:
                    self._subscriber_counts.pop(run_id, None)

    @staticmethod
    def _note(write: Callable[..., None], run_id: str, *args) -> None:
        """A store write nothing depends on: refused, it must not end a stream or a run."""
        try:
            write(run_id, *args)
        except sqlite3.Error:
            logger.warning("Run %s: the store refused %s", run_id, write.__name__, exc_info=True)

    async def _append(self, run_id: str, frame: bytes) -> Optional[StoredRunEvent]:
        """``store.append``, tried again for a while when the store refuses it: the run is paid work.

        None when ``shut_down`` ended the run meanwhile. The wait is awaited, so
        the other runs go on; the frames behind this one wait in the runner's queue.
        """
        give_up = time.monotonic() + _STORE_RETRY_SECONDS
        while True:
            try:
                return self.store.append(run_id, frame)
            except sqlite3.OperationalError as exc:
                if time.monotonic() >= give_up:
                    raise
                logger.warning("Run %s: the store refused a frame (%s); trying again", run_id, exc)
            await asyncio.sleep(_STORE_RETRY_INTERVAL_SECONDS)
            if run_id in self._shut_down_runs:
                return None

    async def _notify(self, condition: asyncio.Condition) -> None:
        async with condition:
            condition.notify_all()

    async def _drive(
        self,
        run_id: str,
        source: AsyncIterator[bytes],
        condition: asyncio.Condition,
        generation: int,
        cancel: Optional[Callable[[], None]],
    ) -> None:
        terminal_status: Optional[RunStatus] = None
        terminal_event: Optional[str] = None
        terminal_error: Optional[str] = None
        try:
            await self._notify(condition)
            async for frame in source:
                if run_id in self._shut_down_runs:
                    # Its shutdown frame is stored; the cancelled worker's last frames are dropped.
                    continue
                source_event_type, source_payload = _parse_frame(frame)
                abandoned = run_id in self._abandonment_triggered
                if (
                    abandoned
                    and source_event_type == "error"
                    and source_payload.get("code") == "CANCELLED"
                ):
                    policy = self._abandonment_policies.get(run_id)
                    can_resume = False
                    if policy is not None and policy.resume_available is not None:
                        try:
                            can_resume = bool(policy.resume_available())
                        except Exception:
                            logger.exception(
                                "Could not inspect checkpoint for abandoned run %s",
                                run_id,
                            )
                    self.store.set_resume_available(run_id, can_resume)
                    frame = format_sse(
                        ErrorEvent(
                            code="CANCELLED",
                            reason="abandoned",
                            resumeAvailable=can_resume,
                            message=(
                                "Generation stopped after no browser reconnected "
                                "within the configured grace period. "
                                + (
                                    "A verified checkpoint was retained."
                                    if can_resume
                                    else "No resumable checkpoint was produced; "
                                    "start a new generation."
                                )
                            ),
                        )
                    )
                elif abandoned:
                    frame = _name_the_disconnect(source_event_type, source_payload) or frame
                stored = await self._append(run_id, frame)
                if stored is None:
                    continue
                event_type = stored.event_type
                payload = stored.payload
                if event_type == "done":
                    # The runner's flag is authoritative; blockerCount also counts
                    # checks that merely could not run. Older events lack the flag.
                    incomplete = payload.get("incomplete")
                    if incomplete is None:
                        incomplete = int(payload.get("blockerCount") or 0) > 0
                    # A run cancelled after it wrote files ends in ``done``, flagged ``cancelled``.
                    if payload.get("cancelled"):
                        terminal_status = "abandoned" if abandoned else "cancelled"
                    else:
                        # A finished run with blockers or not verified is stored as
                        # the run record's outcome, never as ``succeeded``.
                        outcome = payload.get("outcome")
                        terminal_status = (
                            "abandoned"
                            if abandoned and incomplete
                            else "partial" if incomplete
                            else outcome if outcome in FINISHED_UNCLEAN
                            else "succeeded"
                        )
                    terminal_event = "done"
                    if abandoned:
                        policy = self._abandonment_policies.get(run_id)
                        can_resume = False
                        if policy is not None and policy.resume_available is not None:
                            try:
                                can_resume = bool(policy.resume_available())
                            except Exception:
                                logger.exception(
                                    "Could not inspect checkpoint for abandoned run %s",
                                    run_id,
                                )
                        self.store.set_resume_available(run_id, can_resume)
                elif event_type == "error":
                    code = str(payload.get("code") or "INTERNAL")
                    if code not in _NON_TERMINAL_ERROR_CODES:
                        if code == "CANCELLED":
                            terminal_status = "abandoned" if abandoned else "cancelled"
                            terminal_event = "ABANDONED" if abandoned else code
                        else:
                            terminal_status = "failed"
                            terminal_event = code
                        terminal_error = str(payload.get("message") or "") or None
                await self._notify(condition)

            if terminal_status is None and run_id not in self._shut_down_runs:
                message = "Generation worker ended without a terminal result."
                await self._append(run_id, format_sse(ErrorEvent(code="INTERNAL", message=message)))
                terminal_status = "failed"
                terminal_event = "INTERNAL"
                terminal_error = message
        except asyncio.CancelledError:
            terminal_status = "interrupted"
            terminal_event = "interrupted"
            terminal_error = "Backend process stopped before the run completed."
            await self._stop_source(run_id, source, cancel)
            raise
        except Exception:  # a store failure, or belt-and-braces around producer adapters
            logger.exception("Durable producer failed for run %s", run_id)
            await self._stop_source(run_id, source, cancel)
            message = "Internal server error"
            try:
                self.store.append(
                    run_id,
                    format_sse(ErrorEvent(code="INTERNAL", message=message)),
                )
            except Exception:
                logger.exception("Could not persist terminal error for run %s", run_id)
            terminal_status = "failed"
            terminal_event = "INTERNAL"
            terminal_error = message
        finally:
            try:
                if run_id not in self._shut_down_runs:  # ``shut_down`` recorded it
                    self.store.set_status(
                        run_id,
                        terminal_status or "failed",
                        terminal_event=terminal_event,
                        error=terminal_error,
                    )
            except Exception:
                # The record says "running" until it is next read (``get_run``).
                self._refused_statuses[run_id] = (terminal_status or "failed", terminal_event, terminal_error)
                logger.exception("Could not record the final status of run %s", run_id)
            await self._notify(condition)
            async with self._lock:
                if (
                    self._tasks.get(run_id) is asyncio.current_task()
                    and self._generations.get(run_id) == generation
                ):
                    self._tasks.pop(run_id, None)
                    timer = self._abandonment_tasks.pop(run_id, None)
                    if timer is not None and not timer.done():
                        timer.cancel()
                    self._abandonment_policies.pop(run_id, None)
                    self._conditions.pop(run_id, None)
                    self._abandonment_triggered.discard(run_id)
                    self._stop_hooks.pop(run_id, None)
                    self._shut_down_runs.discard(run_id)
                    if self._subscriber_counts.get(run_id, 0) == 0:
                        self._subscriber_counts.pop(run_id, None)

    @staticmethod
    async def _stop_source(
        run_id: str,
        source: AsyncIterator[bytes],
        cancel: Optional[Callable[[], None]],
    ) -> None:
        """Stop a run whose drain ended before ``source`` did: signal its worker,
        then close ``source``, which returns once the worker has stopped."""
        logger.warning("Run %s ended abnormally; cancelling its worker", run_id)
        if cancel is not None:
            try:
                cancel()
            except Exception:
                logger.exception("Could not cancel run %s", run_id)
        aclose = getattr(source, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:
                logger.exception("Could not close the event source of run %s", run_id)

    def get_run(self, run_id: str) -> Optional[RunRecord]:
        """Return the stored run record, or None when unknown. Call it on the event loop.

        One process has the store, so a run stored as live that no task here
        drives has ended while the store refused the news: it is recorded now,
        with a terminal frame when it has none. While the store still refuses,
        the record is returned as it is stored.
        """
        record = self.store.get_run(run_id)
        task = self._tasks.get(run_id)
        if record is None or record.status in TERMINAL_RUN_STATUSES or (task is not None and not task.done()):
            return record
        ended = ("interrupted", "interrupted", _LOST_MESSAGE)
        try:
            if self._terminal_frame_stored(run_id):
                ended = self._refused_statuses.get(run_id, ended)
            else:
                self.store.append_worker_lost(run_id, _LOST_MESSAGE)
            status, terminal_event, error = ended
            self.store.set_status(run_id, status, terminal_event=terminal_event, error=error)
        except sqlite3.Error:
            logger.warning("Run %s ended, but the store still refuses its status", run_id, exc_info=True)
            return record
        self._refused_statuses.pop(run_id, None)
        return self.store.get_run(run_id)

    async def subscribe(
        self,
        run_id: str,
        *,
        after_sequence: int = 0,
    ) -> AsyncIterator[bytes]:
        """Replay stored frames, then follow the live producer until terminal."""
        if self.store.get_run(run_id) is None:
            return
        generation = self._generations.get(run_id)
        joined = await self._subscriber_joined(run_id, generation)
        if not joined:
            return
        cursor = max(0, after_sequence)

        # Sequences never skip or restart (a resume keeps numbering), so a
        # cursor ahead of the high-water mark was never issued for this run,
        # e.g. after the event store was reset: replay from the start rather
        # than leave the stream live-looking but blank forever.
        current = self.store.get_run(run_id)
        if current is not None and cursor > current.last_sequence:
            logger.info(
                "Run %s: cursor %d is ahead of last_sequence %d (stale cursor) "
                "- replaying from the beginning",
                run_id, cursor, current.last_sequence,
            )
            cursor = 0
        condition = self._conditions.get(run_id)
        if condition is None:
            # Replaying a record from a previous process needs no in-memory
            # producer condition.  A private condition still gives the loop a
            # uniform shape; interrupted/terminal records exit immediately.
            condition = asyncio.Condition()

        try:
            while True:
                # Skip a resumed run's dropped range, or the wait below would
                # see last_sequence above the cursor and spin.
                cursor = max(cursor, self.store.replay_floor(run_id))
                events = self.store.events_after(run_id, cursor)
                for event in events:
                    cursor = event.sequence
                    yield event.frame

                record = self.get_run(run_id)
                if record is None:
                    return
                if (
                    record.status in TERMINAL_RUN_STATUSES
                    and cursor >= record.last_sequence
                ):
                    return

                # Close the race between the status/sequence check above and
                # waiting: re-check under the same condition the producer uses to
                # notify.  The timeout emits a standards-compliant SSE heartbeat
                # without adding noise to the durable event log.
                heartbeat_due = False
                async with condition:
                    current = self.store.get_run(run_id)
                    if current is None:
                        return
                    if current.last_sequence > cursor:
                        continue
                    if current.status in TERMINAL_RUN_STATUSES:
                        return
                    try:
                        await asyncio.wait_for(
                            condition.wait(), timeout=_HEARTBEAT_SECONDS
                        )
                    except asyncio.TimeoutError:
                        heartbeat_due = True
                if heartbeat_due:
                    yield b": durable-run-heartbeat\n\n"
        finally:
            await self._subscriber_left(run_id, generation)

    async def wait(self, run_id: str) -> None:
        """Wait for an in-process producer. Useful for shutdown/tests."""
        async with self._lock:
            task = self._tasks.get(run_id)
        if task is not None:
            await asyncio.shield(task)

    async def shut_down(self) -> int:
        """Start no new run, and end each live one now; return how many it ended.

        Each live run gets its terminal ``error`` frame (``INTERNAL``, cause
        ``shutdown``, ``resumeAvailable``) and status ``interrupted``, and its
        worker is cancelled; the frames the worker still sends are dropped.
        Its subscribers' streams then end, so the server's wait for open
        connections ends too. A run whose terminal frame is already stored is
        left as it is. Call it on the event loop; a second call ends none.
        """
        # No await until every run is ended: ``start`` and ``_drive`` cannot interleave.
        self.stopping = True
        ended: list[str] = []
        for run_id, task in list(self._tasks.items()):
            if task.done() or run_id in self._shut_down_runs:
                continue
            cancel, resume_available = self._stop_hooks.get(run_id, (None, None))
            try:
                if self._terminal_frame_stored(run_id):
                    continue
                self._shut_down_runs.add(run_id)
                can_resume = False
                if resume_available is not None:
                    try:
                        can_resume = bool(resume_available())
                    except Exception:
                        logger.exception("Could not inspect checkpoint for run %s", run_id)
                self.store.append(run_id, format_sse(ErrorEvent(
                    code="INTERNAL", message=_SHUTDOWN_MESSAGE, resumeAvailable=can_resume, cause="shutdown",
                )))
                self.store.set_resume_available(run_id, can_resume)
                self.store.set_status(run_id, "interrupted", terminal_event="shutdown", error=_SHUTDOWN_MESSAGE)
            except Exception:
                # Its own drive records what the cancelled worker sends instead.
                logger.exception("Could not record the shutdown of run %s", run_id)
                self._shut_down_runs.discard(run_id)
            else:
                ended.append(run_id)
            if cancel is not None:
                try:
                    cancel()
                except Exception:
                    logger.exception("Could not cancel run %s", run_id)
        if ended:
            logger.warning("Shutting down: ended %d live run(s) with cause shutdown", len(ended))
        for run_id in ended:
            condition = self._conditions.get(run_id)
            if condition is not None:
                await self._notify(condition)
        return len(ended)

    def _terminal_frame_stored(self, run_id: str) -> bool:
        """Whether the run's last stored frame ends it (its drive has not recorded the status yet)."""
        record = self.store.get_run(run_id)
        if record is None or record.status in TERMINAL_RUN_STATUSES:
            return True
        last = self.store.events_after(run_id, record.last_sequence - 1, limit=1)
        return bool(last) and _ends_run(last[0].event_type, last[0].payload)

    async def periodic_sweep(
        self,
        ttl_seconds: int,
        interval_seconds: int = 60,
        record_ttl_seconds: int = 0,
    ) -> None:
        """Run ``sweep_expired`` every ``interval_seconds`` until cancelled."""
        while True:
            try:
                await asyncio.sleep(interval_seconds)
            except asyncio.CancelledError:
                raise
            try:
                # Off the loop: the store's lock and ``check_same_thread=False``
                # connection make it safe, and a slow disk must not stall requests.
                removed = await asyncio.to_thread(self.store.sweep_expired, ttl_seconds, record_ttl_seconds)
            except Exception:
                # A transient SQLite failure must not permanently disable TTL
                # cleanup for the lifetime of the backend process.
                logger.exception("Could not sweep durable spec-driven runs")
                continue
            if removed:
                logger.info("Swept %d expired durable spec-driven run(s)", removed)



__all__ = [
    "DurableRunManager",
    "RunRecord",
    "RunStatus",
    "ServerStopping",
    "SqliteRunEventStore",
    "StoredRunEvent",
    "TERMINAL_RUN_STATUSES",
]
