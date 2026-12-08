"""Content-free counts of a run store (S36): ``scripts/run_counts.py``.

The script reads the durable run store (the SQLite file of ``BESSER_LLM_RUN_STORE_PATH``)
and prints one count per combination of six closed-vocabulary columns: target generator,
class-count bucket, outcome, stop reason, interruption cause and key tier. Every cell it
prints is drawn from a fixed set the code defines, so no request text, file content, error
message, name or run id can reach its output, whatever the store holds.

The first test is the proof on a store written by the real backend: a scripted Shelf run
through ``SmartGenerationRunner`` drained by ``DurableRunManager`` into a SQLite file, plus a
run a killed worker left behind.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3

import pytest

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_record
from besser.utilities.web_modeling_editor.backend.services.spec_driven.run_manager import (
    DurableRunManager,
    SqliteRunEventStore,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runtime import SpecDrivenRuntime
from besser.utilities.web_modeling_editor.backend.services.spec_driven.sse_events import (
    DoneEvent,
    ErrorEvent,
    StartEvent,
    format_sse,
)
from besser.utilities.web_modeling_editor.backend.settings import get_settings
from tests.spec_driven_agent.scripted_rig import ScriptedAgent, run_through_runner
from tests.spec_driven_agent.scripts import run_counts
from tests.spec_driven_agent.test_fault_arm import _probe_boots_what_compiles, script
from tests.spec_driven_agent.test_scripted_loop_structure import TASKS

CANARY = "CANARY7f3e"
HEADER = ("generator", "classes", "outcome", "stop", "interruption", "tier")


def _frame(payload: dict) -> bytes:
    return f"event: {payload['event']}\ndata: {json.dumps(payload)}\n\n".encode()


def _drain(store: SqliteRunEventStore, run_id: str, frames: list[bytes]) -> None:
    """Store ``frames`` as the backend does: through ``DurableRunManager``, which also sets the status."""
    manager = DurableRunManager(store)

    async def exercise():
        async def source():
            for frame in frames:
                yield frame

        await manager.start(run_id, source())
        await manager.wait(run_id)

    asyncio.run(exercise())


def _table(output: str) -> tuple[list[tuple[str, ...]], int]:
    """The printed rows (six cells and a count each) and the total; fails on any other line."""
    lines = output.strip().splitlines()
    assert tuple(cell.strip() for cell in lines[0].strip("|").split("|")) == (*HEADER, "runs")
    assert set(lines[1]) <= set("|- ")
    rows = []
    for line in lines[2:-1]:
        *cells, count = (cell.strip() for cell in line.strip("|").split("|"))
        assert count.isdigit(), line
        rows.append((*cells, int(count)))
    total = lines[-1]
    assert total.startswith("runs: ") and total[len("runs: "):].isdigit(), total
    return rows, int(total[len("runs: "):])


def _printed(capsys, path) -> str:
    assert run_counts.main([str(path)]) == 0
    return capsys.readouterr().out


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    settings = get_settings()
    monkeypatch.setattr(settings, "llm_run_workspace_root", str(tmp_path / "runs"))
    monkeypatch.setattr(settings, "llm_enable_requirements_ledger", False)
    monkeypatch.setattr(LLMOrchestrator, "_runtime_probe_issues", _probe_boots_what_compiles)
    made = SpecDrivenRuntime.create(store=SqliteRunEventStore(":memory:"))
    yield made
    made.close()
    made.durable_runs.store.close()


def test_a_store_the_backend_wrote_is_counted_by_the_six_columns(runtime, monkeypatch, tmp_path, capsys):
    run = run_through_runner(monkeypatch, runtime, ScriptedAgent("", script(False), TASKS))
    assert run.done is not None and run.done["outcome"] == "completed"
    path = tmp_path / "store.sqlite3"
    store = SqliteRunEventStore(str(path))
    _drain(store, "run-finished", [_frame(frame) for frame in run.frames])
    # A worker killed after its start: the next store open ends it with a ``worker_lost`` frame.
    store.begin_run("run-killed")
    store.append("run-killed", format_sse(StartEvent(runId="run-killed", provider="free", llmModel="m",
                                                     maxCost=1.0, maxRuntime=60)))
    store.set_status("run-killed", "running")
    store.close()
    SqliteRunEventStore(str(path)).close()

    rows, total = _table(_printed(capsys, path))

    assert total == 2
    assert sorted(rows) == [
        ("backend", "1-5", "completed", "finished", "-", "own key", 1),
        ("unknown", "unknown", "interrupted", "error INTERNAL", "worker_lost", "free", 1),
    ]


def _write_canary_store(path) -> None:
    """A store whose every free-text place holds ``CANARY``, also the closed fields the script reads."""
    store = SqliteRunEventStore(str(path))
    recipe = {
        "model": {"name": CANARY, "classes": [f"{CANARY}{n}" for n in range(7)], "enumerations": [CANARY]},
        "run": {"generator_id": CANARY, "generator": CANARY, "outcome": CANARY, "stopped_by": CANARY,
                "stop_message": CANARY, "warnings": [CANARY], "key_tier": CANARY,
                "app_name": {"name": CANARY, "source": CANARY}, "run_id": CANARY,
                "not_done": [{"id": CANARY, "text": CANARY}]},
        "request": CANARY,
        "llm_model": CANARY,
    }
    _drain(store, f"run-{CANARY}-a", [
        _frame({"event": "start", "runId": CANARY, "provider": CANARY, "llmModel": CANARY,
                "maxCost": 1, "maxRuntime": 1}),
        _frame({"event": "text_delta", "text": CANARY}),
        _frame({"event": CANARY, "text": CANARY}),
        _frame({"event": "done", "runId": CANARY, "downloadUrl": CANARY, "fileName": CANARY, "isZip": True,
                "recipe": recipe, "outcome": CANARY, "topLevel": [CANARY]}),
    ])
    _drain(store, f"run-{CANARY}-b", [
        format_sse(StartEvent(runId=CANARY, provider="openai", llmModel=CANARY, maxCost=1.0, maxRuntime=1)),
        _frame({"event": "error", "code": CANARY, "message": CANARY, "cause": CANARY, "reason": CANARY}),
    ])
    _drain(store, f"run-{CANARY}-c", [
        format_sse(StartEvent(runId=CANARY, provider="sponsored", llmModel=CANARY, maxCost=1.0, maxRuntime=1)),
        format_sse(DoneEvent(runId=CANARY, downloadUrl=CANARY, fileName=CANARY, isZip=True, outcome="completed",
                             recipe={"model": {"classes": CANARY}, "run": {"generator_id": None,
                                                                          "outcome": "completed",
                                                                          "stopped_by": "finished"}})),
    ])
    _drain(store, f"run-{CANARY}-d", [
        format_sse(ErrorEvent(code="UPSTREAM_LLM", message=CANARY)),
    ])
    # A cancel whose reason is not one the code defines, and a provider that is not a string.
    _drain(store, f"run-{CANARY}-f", [
        _frame({"event": "start", "runId": CANARY, "provider": [CANARY], "llmModel": CANARY,
                "maxCost": 1, "maxRuntime": 1}),
        _frame({"event": "error", "code": "CANCELLED", "message": CANARY, "reason": CANARY}),
    ])
    # A record from before ``generator_id``: the generator tool's name only.
    _drain(store, f"run-{CANARY}-g", [
        format_sse(DoneEvent(runId=CANARY, downloadUrl=CANARY, fileName=CANARY, isZip=True,
                             recipe={"run": {"generator": CANARY, "outcome": "completed"}})),
    ])
    store.begin_run(f"run-{CANARY}-e")
    store.close()
    with sqlite3.connect(str(path)) as conn:
        conn.execute("UPDATE spec_runs SET status = ?, terminal_event = ?, error = ? WHERE run_id = ?",
                     (CANARY, CANARY, CANARY, f"run-{CANARY}-e"))
    conn.close()


def test_no_free_text_reaches_the_output(tmp_path, capsys):
    path = tmp_path / "store.sqlite3"
    _write_canary_store(path)

    output = _printed(capsys, path)

    assert CANARY not in output
    rows, total = _table(output)
    assert total == 7 and sum(row[-1] for row in rows) == 7
    for row in rows:
        for column, cell in zip(HEADER, row):
            assert cell in run_counts.VOCABULARY[column], (column, cell)
    # A value outside a closed column's vocabulary is ``other``; one the run does not have is ``unknown``.
    assert ("other", "6-10", "other", "other", "-", "other", 1) in rows
    assert ("unknown", "unknown", "failed", "error other", "other", "own key", 1) in rows
    assert ("none", "unknown", "completed", "finished", "-", "sponsored", 1) in rows
    assert ("unknown", "unknown", "failed", "error UPSTREAM_LLM", "-", "unknown", 1) in rows
    assert ("unknown", "unknown", "other", "unknown", "-", "unknown", 1) in rows
    assert ("unknown", "unknown", "cancelled", "error CANCELLED", "other", "other", 1) in rows
    assert ("other", "unknown", "completed", "unknown", "-", "unknown", 1) in rows


def _store_of(path, runs: dict[str, list]) -> None:
    store = SqliteRunEventStore(str(path))
    for run_id, events in runs.items():
        _drain(store, run_id, [format_sse(event) for event in events])
    store.close()


def test_interruptions_and_older_records_are_counted_as_what_they_are(tmp_path, capsys):
    """Each way the backend records an interruption, and a run record from before ``generator_id``."""
    path = tmp_path / "store.sqlite3"
    start = StartEvent(runId="r", provider="free", llmModel="m", maxCost=1.0, maxRuntime=60)

    def done(run: dict) -> DoneEvent:
        return DoneEvent(runId="r", downloadUrl="u", fileName="f", isZip=True, recipe={"run": run})

    _store_of(path, {
        "run-user": [start, ErrorEvent(code="CANCELLED", message="m", reason="user")],
        "run-abandoned": [start, ErrorEvent(code="CANCELLED", message="m", reason="abandoned")],
        "run-shutdown": [start, ErrorEvent(code="INTERNAL", message="m", cause="shutdown", resumeAvailable=True)],
        "run-old-tool": [start, done({"generator": "generate_fastapi_backend", "outcome": "completed",
                                      "stopped_by": "finished"})],
        "run-old-none": [start, done({"generator": None, "outcome": "completed", "stopped_by": "finished"})],
        "run-no-generator": [start, done({"outcome": "completed"})],
    })

    rows, total = _table(_printed(capsys, path))

    assert total == 6
    cells = {row[:-1] for row in rows}
    assert {row[4] for row in rows if row[3] == "error CANCELLED"} == {"user", "abandoned"}
    assert {row[4] for row in rows if row[3] == "error INTERNAL"} == {"shutdown"}
    assert ("backend", "unknown", "completed", "finished", "-", "free") in cells
    assert ("none", "unknown", "completed", "finished", "-", "free") in cells
    # No generator field and no stop recorded: not known, which is not "used none" and not "other".
    assert ("unknown", "unknown", "completed", "unknown", "-", "free") in cells


def test_every_vocabulary_is_closed_and_free_of_store_text():
    """Each column's cells are fixed strings of the code, none longer than a label."""
    assert set(run_counts.VOCABULARY) == set(HEADER)
    for column, cells in run_counts.VOCABULARY.items():
        assert isinstance(cells, frozenset) and {"other", "unknown"} & cells, column
        assert all(isinstance(cell, str) and 0 < len(cell) <= 40 and "|" not in cell for cell in cells), column


def test_the_vocabularies_cover_what_the_backend_records():
    """A stop reason, outcome or status the backend records is counted as itself, not as ``other``."""
    stops = {run_record.FINISHED, run_record.INTERNAL_ERROR, run_record.PROVIDER_ERROR, run_record.CANCELLED,
             run_record.TIME_LIMIT, run_record.COST_LIMIT, *run_record._STOP_REASONS.values()}
    assert stops <= run_counts.VOCABULARY["stop"]
    assert {"completed", "completed_with_blockers", "completed_unverified", run_record.NO_CHANGE,
            "cancelled", "budget_stop", "failed", "interrupted", "abandoned"} <= run_counts.VOCABULARY["outcome"]
    assert {"free", "sponsored", "own key"} <= run_counts.VOCABULARY["tier"]
    assert {"shutdown", "worker_lost", "user", "abandoned"} <= run_counts.VOCABULARY["interruption"]


def test_reading_leaves_the_store_as_it_was(tmp_path, capsys):
    """Opened read-only: a run still ``running`` is counted as such, not marked ``interrupted``."""
    path = tmp_path / "store.sqlite3"
    store = SqliteRunEventStore(str(path))
    store.begin_run("run-live")
    store.set_status("run-live", "running")
    store.close()
    before = hashlib.sha256(path.read_bytes()).hexdigest()

    rows, total = _table(_printed(capsys, path))

    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert total == 1 and rows == [("unknown", "unknown", "running", "unknown", "-", "unknown", 1)]


def test_a_missing_store_is_refused(tmp_path, capsys):
    assert run_counts.main([str(tmp_path / "absent.sqlite3")]) == 1
    assert not (tmp_path / "absent.sqlite3").exists()
