"""Content-free counts of the Spec-Driven runs in a durable run store.

Usage::

    python -m tests.spec_driven_agent.scripts.run_counts STORE

STORE is the SQLite file of ``BESSER_LLM_RUN_STORE_PATH``. It is opened read-only and
never changed; on a live server, count a copy (with its ``-wal`` file, if any).

One row per combination of six columns, with the number of runs that have it:

* ``generator`` - the registry id of the generator the run used (``recipe.run.generator_id``
  of its ``done`` event, or of its ``generator`` tool in records older than that field),
  ``none`` when it used none;
* ``classes`` - the class count of the run's domain model (``recipe.model.classes``), as a bucket;
* ``outcome`` - the run record's outcome, or the store's status when the run has no ``done`` event;
* ``stop`` - what stopped the run (``recipe.run.stopped_by``), or ``error <code>`` of its last
  ``error`` event when it has no ``done`` event;
* ``interruption`` - ``shutdown`` or ``worker_lost`` (the server process stopped), ``user`` or
  ``abandoned`` (cancelled), ``interrupted`` (stopped with no cause recorded), ``-`` otherwise;
* ``tier`` - who paid for the model: ``free``, ``sponsored`` or ``own key`` (the ``start`` event's provider).

A resume replaces a run's events, so a resumed run is counted as it ended.
Every cell is a fixed string of ``VOCABULARY``: a value the code does not define is ``other``,
a value the run does not have is ``unknown`` (a run whose events were swept has only its
status). No request text, file content, message, name or id is printed.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import get_args

from besser.generators.registry import GENERATORS
from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_record
from besser.utilities.web_modeling_editor.backend.services.spec_driven.run_manager import RunStatus
from besser.utilities.web_modeling_editor.backend.services.spec_driven.sse_events import (
    ErrorCode,
    ErrorEvent,
    StartEvent,
)

OTHER, UNKNOWN, NONE = "other", "unknown", "-"
COLUMNS = ("generator", "classes", "outcome", "stop", "interruption", "tier")
# Upper bounds of the class-count buckets: coarse enough that no count names a model.
_CLASS_BUCKETS = ((0, "0"), (5, "1-5"), (10, "6-10"), (20, "11-20"), (50, "21-50"))
_MANY_CLASSES = "51+"

_OUTCOMES = frozenset({"completed", *run_record.FINISHED_UNCLEAN, run_record.NO_CHANGE, "cancelled",
                       "budget_stop", "failed"})
_STOPS = frozenset({run_record.FINISHED, run_record.TIME_LIMIT, run_record.COST_LIMIT, run_record.TURN_LIMIT,
                    run_record.PROVIDER_ERROR, run_record.INTERNAL_ERROR, run_record.CANCELLED,
                    run_record.STUCK, run_record.HANDED_OFF, run_record.OUTPUT_LIMIT,
                    run_record.CONTEXT_WINDOW, run_record.HARNESS_UNAVAILABLE, run_record.FINISHED_EARLY})
_ERROR_CODES = frozenset(get_args(ErrorCode))
_CAUSES = frozenset(get_args(get_args(ErrorEvent.model_fields["cause"].annotation)[0]))
_REASONS = frozenset(get_args(get_args(ErrorEvent.model_fields["reason"].annotation)[0]))
_PROVIDERS = frozenset(get_args(StartEvent.model_fields["provider"].annotation))
_GENERATOR_IDS = frozenset(spec.id for spec in GENERATORS)
# A generator tool's registry id: run records before ``generator_id`` name only the tool (``generator``).
_TOOL_GENERATOR_IDS = {spec.agent_tool.name: spec.id for spec in GENERATORS if spec.agent_tool is not None}
# The interruption of a run whose events say none, by its stored status.
_STATUS_INTERRUPTIONS = {"cancelled": "user", "abandoned": "abandoned", "interrupted": "interrupted"}

VOCABULARY = {
    "generator": frozenset({*_GENERATOR_IDS, "none", OTHER, UNKNOWN}),
    "classes": frozenset({*(label for _, label in _CLASS_BUCKETS), _MANY_CLASSES, UNKNOWN}),
    "outcome": frozenset({*_OUTCOMES, *get_args(RunStatus), OTHER, UNKNOWN}),
    "stop": frozenset({*_STOPS, *(f"error {code}" for code in _ERROR_CODES), f"error {OTHER}", f"error {UNKNOWN}",
                       OTHER, UNKNOWN}),
    "interruption": frozenset({*_CAUSES, *_REASONS, *_STATUS_INTERRUPTIONS.values(), NONE, OTHER}),
    "tier": frozenset({*(run_record.key_tier(provider) for provider in _PROVIDERS), OTHER, UNKNOWN}),
}


def _closed(value, allowed: frozenset) -> str:
    """``value`` when ``allowed`` holds it, ``unknown`` when there is none, else ``other``."""
    if value is None:
        return UNKNOWN
    return value if isinstance(value, str) and value in allowed else OTHER


def _class_bucket(classes) -> str:
    if not isinstance(classes, list):
        return UNKNOWN
    return next((label for bound, label in _CLASS_BUCKETS if len(classes) <= bound), _MANY_CLASSES)


def _row(status: str, events: list[tuple[str, dict]]) -> tuple[str, ...]:
    """The six cells of one run, from its stored status and its ``start``, ``done`` and ``error`` events."""
    start = next((payload for kind, payload in events if kind == "start"), None)
    done = next((payload for kind, payload in reversed(events) if kind == "done"), None)
    error = next((payload for kind, payload in reversed(events) if kind == "error"), None)

    recipe = done.get("recipe") if done and isinstance(done.get("recipe"), dict) else {}
    run = recipe.get("run") if isinstance(recipe.get("run"), dict) else None
    model = recipe.get("model") if isinstance(recipe.get("model"), dict) else {}
    if run is not None and "generator_id" in run:
        generator = "none" if run["generator_id"] is None else _closed(run["generator_id"], _GENERATOR_IDS)
    elif run is not None and "generator" in run:
        tool = run["generator"]
        generator = "none" if tool is None else _closed(
            _TOOL_GENERATOR_IDS.get(tool, OTHER) if isinstance(tool, str) else OTHER, _GENERATOR_IDS)
    else:
        generator = UNKNOWN

    if done is not None:
        outcome = _closed((run or {}).get("outcome") or done.get("outcome"), _OUTCOMES)
        stop = _closed((run or {}).get("stopped_by"), _STOPS) if run else UNKNOWN
    else:
        outcome = _closed(status, VOCABULARY["outcome"])
        stop = f"error {_closed(error.get('code'), _ERROR_CODES)}" if error else UNKNOWN

    if error and error.get("cause") is not None:
        interruption = _closed(error.get("cause"), _CAUSES)
    elif error and error.get("code") == "CANCELLED" and error.get("reason") is not None:
        interruption = _closed(error.get("reason"), _REASONS)
    else:
        interruption = _STATUS_INTERRUPTIONS.get(status, NONE)

    provider = _closed(start.get("provider"), _PROVIDERS) if start else UNKNOWN
    tier = run_record.key_tier(provider) if provider in _PROVIDERS else provider
    return generator, _class_bucket(model.get("classes")), outcome, stop, interruption, tier


def count_runs(path: str) -> Counter:
    """How many runs of the store at ``path`` have each combination of the six cells."""
    conn = sqlite3.connect(Path(path).absolute().as_uri() + "?mode=ro", uri=True)
    try:
        statuses = dict(conn.execute("SELECT run_id, status FROM spec_runs"))
        events: dict[str, list[tuple[str, dict]]] = {run_id: [] for run_id in statuses}
        for run_id, kind, payload in conn.execute(
                "SELECT run_id, event_type, payload_json FROM spec_run_events "
                "WHERE event_type IN ('start', 'done', 'error') ORDER BY run_id, sequence"):
            if run_id in events:
                try:
                    parsed = json.loads(payload)
                except ValueError:
                    parsed = {}
                events[run_id].append((kind, parsed if isinstance(parsed, dict) else {}))
    finally:
        conn.close()
    return Counter(_row(status, events[run_id]) for run_id, status in statuses.items())


def report(counts: Counter) -> str:
    """The counts table, most frequent combination first, and the number of runs."""
    lines = ["| " + " | ".join((*COLUMNS, "runs")) + " |", "|" + "---|" * (len(COLUMNS) + 1)]
    for cells, runs in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        lines.append("| " + " | ".join((*cells, str(runs))) + " |")
    lines.append(f"runs: {sum(counts.values())}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    if not os.path.isfile(argv[0]):
        print(f"no run store at {argv[0]}")
        return 1
    print(report(count_runs(argv[0])))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
