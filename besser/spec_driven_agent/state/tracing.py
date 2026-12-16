"""Structured per-turn trace logging for Spec-Driven Agent runs.

A ``TraceWriter`` appends JSON-lines records to ``.besser_trace.jsonl``
inside the run's output directory. Each line is a self-contained record
with a timestamp, an event type, and a typed payload — so post-run
tooling (the ZIP inspector, a replay UI, a bug-report bundler) can
rehydrate exactly what happened without replaying the LLM.

Design constraints:

* **Append-only, crash-safe.** Each call does ``open("ab")`` + one write so
  a process crash never loses events that were already emitted. We
  intentionally re-open the file on every write — cheap compared to the
  LLM round-trip, and avoids keeping a file handle open for the entire
  20-minute run.
* **Best-effort.** ``write()`` never raises: an I/O failure logs a
  warning and the run continues. Tracing is instrumentation, not a
  correctness concern.
* **Small surface.** One class, one method. We deliberately don't grow a
  DSL of event types here — callers pass an ``event`` string and a
  ``payload`` dict, and the writer stamps the rest (``ts``, ``run_id``,
  ``primary_kind``). Keeps the contract tight and easy to evolve.

The schema is documented alongside ``TRACE_FILENAME`` below and is the
public contract for anyone reading these files back.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any, Callable
from besser.utilities.workspace_fs import open_plain, open_plain_write

logger = logging.getLogger(__name__)

TRACE_FILENAME = ".besser_trace.jsonl"

# Parallel tool calls write from several threads. Two text-mode writes per
# record, each open handle appending on its own (Windows emulates append with
# seek + write), tore a line in a turn with six parallel calls.
_WRITE_LOCK = threading.Lock()

# Canonical event names. Use the constants below rather than inlining
# strings so typos are caught at import time.
EVENT_RUN_START = "run_start"
EVENT_PHASE_ENTER = "phase_enter"
EVENT_PHASE_EXIT = "phase_exit"
EVENT_TURN_START = "turn_start"
# The turn's LLM response arrived: what the client spends after it (validation, the requirements
# judge, a runtime gate's checks) is not the turn's.
EVENT_TURN_END = "turn_end"
EVENT_TOOL_CALL = "tool_call"
# A reply wrote a tool call as text (``tool``, ``phase``) and the model was asked
# to send it again (``resend``: the run's count so far).
EVENT_TEXT_TOOL_CALL = "text_tool_call"
EVENT_COST_UPDATE = "cost_update"
# One LLM call outside the Phase 2 tool loop (planner, requirements judge,
# repair, ...). Payload: ``purpose``, ``outcome``, the call's ``*_tokens``
# counters and ``cost_usd``, so a run's whole cost is visible in the trace.
EVENT_LLM_CALL = "llm_call"
# The loop's history was summarized (``tokens_before``/``tokens_after``) or had stale
# file bodies stubbed (``stubbed``) before the request of ``turn``: either rewrites the
# prefix the provider caches, so that turn's cache miss is expected.
EVENT_COMPACTION = "compaction"
EVENT_EVICTION = "eviction"
EVENT_SNAPSHOT = "snapshot"
EVENT_ROLLBACK = "rollback"
# A Phase 3 fix attempt's edit scope (``allowed``: the files it may edit, None
# when open), or one write outside it justified by ``needed_for``.
EVENT_EDIT_SCOPE = "edit_scope"
EVENT_REGENERATION = "regeneration"
EVENT_TARGET = "target"
EVENT_VALIDATION_ISSUE = "validation_issue"
# The fix agent's verified citation of a requirement (validate_app citations).
EVENT_REQUIREMENT_CITED = "requirement_cited"
EVENT_CHECKPOINT = "checkpoint"
EVENT_ERROR = "error"
EVENT_RUN_END = "run_end"
# A BESSER generator wrote files: its tool, generator key, the model kinds it
# read and, per file written, the SHA-256 and the regions/sources it recorded
# (``GeneratorInterface.traced_files``). Read back by ``state/trace_model.py``.
EVENT_GENERATOR_OUTPUT = "generator_output"
# The requirements ledger was built: its source ("editor" or "extracted"), its
# items and, for an extraction, the tokens that call used.
EVENT_REQUIREMENTS = "requirements"
# What Phase 2's fixed prefix is made of: ``system_chars`` and ``sections`` (characters per
# system prompt section, ``prompt_builder.prompt_sections``), ``tools_chars`` and ``tools``
# (per tool schema), ``recap_model`` and the estimated ``prefix_tokens``.
EVENT_PROMPT_PREFIX = "prompt_prefix"

# Events stamped with the LLM client's cumulative token counters (``usage``),
# when the writer has a ``usage`` source. They bound the run's LLM turns, so the
# tokens of one turn are the difference between two of them.
USAGE_EVENTS = frozenset({
    EVENT_RUN_START, EVENT_PHASE_ENTER, EVENT_PHASE_EXIT, EVENT_TURN_START, EVENT_TURN_END, EVENT_RUN_END,
})


class TraceWriter:
    """Append structured JSONL records to a per-run trace file.

    Parameters
    ----------
    output_dir
        The run's output directory. The trace file lives at
        ``<output_dir>/.besser_trace.jsonl``; it's created on the first
        successful write, not on construction — so orchestrators that
        never get to Phase 2 leave no stray trace file behind.
    run_id
        Optional run identifier stamped onto every record. Defaults to
        the empty string for CLI / script users who don't have one.
    primary_kind
        Optional primary-model kind ("class", "state_machine", ...)
        stamped onto every record so downstream tools don't have to
        cross-reference another file to know what kind of run produced
        the trace.
    usage
        Optional callable returning the LLM client's cumulative token
        counters; its result is stamped as ``usage`` on the
        :data:`USAGE_EVENTS`.
    mirror
        Optional callable given every record as well, with the ``uncut``
        fields of :meth:`write` in its payload. The backend keeps the
        run's full record server-side through it.
    """

    def __init__(
        self,
        output_dir: str,
        run_id: str = "",
        primary_kind: str | None = None,
        usage: Callable[[], dict[str, Any]] | None = None,
        mirror: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.output_dir = output_dir
        self.run_id = run_id
        self.primary_kind = primary_kind
        self._usage = usage
        self._mirror = mirror
        self._path = os.path.join(output_dir, TRACE_FILENAME)

    @property
    def path(self) -> str:
        return self._path

    def write(self, event: str, uncut: dict[str, Any] | None = None, **payload: Any) -> None:
        """Append a single trace record. Never raises.

        Extra keyword arguments become the ``payload`` object. The
        framing fields (``ts``, ``run_id``, ``primary_kind``, ``event``)
        are written unconditionally so every record is self-describing.
        ``uncut`` fields replace payload fields in the mirror's copy only.
        """
        if self._usage is not None and event in USAGE_EVENTS:
            try:
                payload = {**payload, "usage": self._usage()}
            except Exception as exc:
                logger.debug("Token counters unavailable for %s: %s", event, exc)
        record = {
            "ts": time.time(),
            "run_id": self.run_id,
            "primary_kind": self.primary_kind,
            "event": event,
            "payload": payload,
        }
        try:
            # Ensure the directory still exists — the orchestrator may
            # be midway through Phase 3 cleanup when an error is logged.
            os.makedirs(self.output_dir, exist_ok=True)
            line = (json.dumps(record, default=str) + "\n").encode("utf-8")
            # One complete line, one write, under one lock.
            with _WRITE_LOCK, open_plain_write(self._path, "ab", root=self.output_dir) as fh:
                fh.write(line)
        except Exception as exc:
            # Instrumentation must not break the run.
            logger.debug("Failed to write trace record (%s): %s", event, exc)
        if self._mirror is not None:
            try:
                self._mirror({**record, "payload": {**payload, **(uncut or {})}})
            except Exception as exc:
                logger.debug("Failed to mirror trace record (%s): %s", event, exc)

    def tail(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return the last ``limit`` records from the trace file.

        Used by the ``DoneEvent`` recipe to surface recent activity to
        the client without streaming the whole trace. Returns an empty
        list if the trace file doesn't exist or can't be parsed.
        """
        if not os.path.isfile(self._path):
            return []
        try:
            with open_plain(self._path, "r", root=self.output_dir, encoding="utf-8") as fh:
                lines = fh.readlines()
        except Exception:
            return []
        records: list[dict[str, Any]] = []
        for line in lines[-limit:]:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                # Corrupt line (partial write on crash?) — skip it,
                # don't poison the whole tail.
                continue
        return records


class NullTraceWriter:
    """No-op trace writer for tests / environments where tracing is off.

    Exposes the same ``write`` / ``tail`` interface as :class:`TraceWriter`
    so callers don't need conditional branches.
    """

    path = ""

    def write(self, event: str, uncut: dict[str, Any] | None = None, **payload: Any) -> None:  # noqa: D401
        return None

    def tail(self, limit: int = 50) -> list[dict[str, Any]]:
        return []
