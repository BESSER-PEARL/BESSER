"""Generate and exercise the Shelf and Clinic backends offline, or live with --live.

Run with python -m from the repository root. Without --live nothing touches the network.
"""

import argparse
import json
import logging
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from unittest.mock import patch

import httpx

from besser.spec_driven_agent.agent import compaction
from besser.spec_driven_agent.outcome import RunOutcome
from besser.spec_driven_agent.pipeline import orchestrator
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.state.tracing import TRACE_FILENAME
from besser.spec_driven_agent.validation.api_probe import probe_api_scenario
from besser.spec_driven_agent.validation.issues import is_completion_issue, unresolved_defects
from besser.utilities.web_modeling_editor.backend.services.spec_driven.run_record import RunFacts
from tests.spec_driven_agent.run_transport import ScriptedModel, claude_run_client, openai_run_client, request_chars
from tests.spec_driven_agent.scripted_rig import MODEL_ID, REQUEST, ScriptedAgent
from tests.spec_driven_agent.scripts.benchmark_clinic import TASK as CLINIC_TASK, clinic_model, score_clinic
from tests.spec_driven_agent.scripts.trace_metrics import load_runs, metrics as trace_metrics, usage as trace_usage
from tests.spec_driven_agent.shelf_app import generate_backend, shelf_model
from tests.spec_driven_agent.test_scripted_loop_structure import MAX_TURNS, TASKS, shelf_script


TASK = """Extend this generated FastAPI application while preserving its existing CRUD API and model.
GET /book/stats/ must return an object with a pages field containing the sum of all books' pages.
GET /shelf/stats/ and GET /shelf/totals/ must return an object mapping every library name to the
sum of its books' pages. Include empty libraries with zero and count unassigned books only in the
global total. Read values from the database. Verify the behavior by exercising the API.
"""


SCENARIO = [
    {"method": "POST", "path": "/library/", "json": {"name": "Central"}, "expected_status": [200, 201]},
    {"method": "POST", "path": "/book/", "json": {"title": "Harness", "pages": 17, "library": "{{0.id}}"},
     "expected_status": [200, 201]},
    {"method": "POST", "path": "/library/", "json": {"name": "Harbor"}, "expected_status": [200, 201]},
    {"method": "POST", "path": "/book/", "json": {"title": "Second", "pages": 6, "library": "{{0.id}}"},
     "expected_status": [200, 201]},
    {"method": "POST", "path": "/book/", "json": {"title": "Unassigned", "pages": 5},
     "expected_status": [200, 201]},
    {"method": "GET", "path": "/book/stats/", "expected_fields": {"pages": 28}},
    {"method": "GET", "path": "/shelf/stats/", "expected_fields": {"Central": 23, "Harbor": 0}},
    {"method": "GET", "path": "/shelf/totals/", "expected_fields": {"Central": 23, "Harbor": 0}},
]


def score_workspace(workspace: Path) -> dict:
    return probe_api_scenario(str(workspace), SCENARIO)


@dataclass(frozen=True)
class BenchTask:
    model: Callable
    text: str
    score: Callable[[Path], dict]


BENCH_TASKS = {"shelf": BenchTask(shelf_model, TASK, score_workspace),
               "clinic": BenchTask(clinic_model, CLINIC_TASK, score_clinic)}
# Variant name -> orchestrator attribute overrides, applied after the orchestrator is built.
VARIANTS = {
    "default": {},
    "no-ledger": {"enable_requirements_ledger": False},
}
logger = logging.getLogger(__name__)
KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


@contextmanager
def offline_context():
    # Pin the estimator and catalog on both revisions, independent of network and local caches.
    with patch.object(compaction, "_TOKENIZER_LOADED", True), patch.object(compaction, "_TOKENIZER", None), \
            patch.object(compaction, "_CATALOG_LOADED", True), patch.object(compaction, "_CATALOG", {}):
        yield


def measure_context(workspace: Path) -> dict:
    scripted = ScriptedModel(str(workspace), phase2=[], tasks=[])
    client, _ = claude_run_client(MODEL_ID, scripted, with_thinking=False)
    agent = LLMOrchestrator(llm_client=client, domain_model=shelf_model(), output_dir=str(workspace))
    history = [{"role": "user", "content": "class Book: pages = 42\n" * 100} for _ in range(32)]
    samples = []
    with offline_context(), patch.object(orchestrator, "_HISTORY_EVICTION_ENABLED", True), \
            patch.object(agent, "_compaction_work_state", wraps=agent._compaction_work_state) as build_state:
        for _ in range(31):
            started = time.perf_counter()
            result = agent._maybe_compact(history)
            samples.append((time.perf_counter() - started) * 1000)
            assert result is history, "Fixture must remain below the compaction threshold"
        return {"estimated_tokens": compaction._estimate_tokens(history), "checks": len(samples),
                "work_state_builds": build_state.call_count, "warm_median_ms": statistics.median(samples[1:])}


def reject_large_request(provider, transport):
    """Simulate a smaller served window after two customization requests succeeded."""
    from anthropic import BadRequestError as AnthropicBadRequest
    from openai import BadRequestError as OpenAIBadRequest

    endpoint = transport.messages if provider == "anthropic" else transport.chat.completions
    create = endpoint.create
    observed = {}

    def limited(**kwargs):
        schemas = kwargs.get("tools") or []
        names = [tool.get("function", tool).get("name") for tool in schemas]
        if "task_list" in names and len(transport.of("phase2")) == 2:
            size = sum(request_chars(kwargs).values())
            if not observed:
                observed["rejected_chars"] = size
            if size >= observed["rejected_chars"]:
                observed["rejections"] = observed.get("rejections", 0) + 1
                response = httpx.Response(400, request=httpx.Request("POST", "https://fixture.invalid"))
                if provider == "anthropic":
                    raise AnthropicBadRequest("prompt is too long", response=response, body={
                        "type": "invalid_request_error", "message": "prompt is too long: served window exceeded"})
                raise OpenAIBadRequest("context length exceeded", response=response, body={
                    "code": "context_length_exceeded", "message": "input exceeds served window"})
            observed["retry_chars"] = size
        return create(**kwargs)

    endpoint.create = limited
    return observed


def apply_variant(orch, variant: str) -> None:
    for name, value in VARIANTS[variant].items():
        setattr(orch, name, value)


def measure(provider: str, workspace: Path, reject_context: bool = False, variant: str = "default") -> dict:
    agent = ScriptedAgent(str(workspace), shelf_script(), TASKS, calls_per_turn=4)
    if provider == "anthropic":
        client, transport = claude_run_client(MODEL_ID, agent, with_thinking=False)
    else:
        client, transport = openai_run_client("gpt-4o", agent)
    overflow = reject_large_request(provider, transport) if reject_context else {}
    agent.transport = transport
    first_event = None
    started = time.monotonic()

    def progress(turn, tool, status, detail=None):
        nonlocal first_event
        if first_event is None:
            first_event = time.monotonic() - started

    orch = LLMOrchestrator(llm_client=client, domain_model=shelf_model(), output_dir=str(workspace),
                           on_progress=progress, max_turns=MAX_TURNS, auto_fix_issues=True,
                           enable_requirements_ledger=False, use_streaming=False)
    apply_variant(orch, variant)
    agent.orchestrator = orch
    with offline_context():
        orch.run(REQUEST)
    outcome = orch.run_outcome()
    run_seconds = time.monotonic() - started
    scenario = score_workspace(workspace)
    end_to_end_seconds = time.monotonic() - started
    [trace] = load_runs(str(workspace))
    fixture_usage = client.usage.summary()
    return {
        "scripted_provider": provider, "variant": variant, "first_progress_seconds": first_event, "run_seconds": run_seconds,
        "end_to_end_seconds": end_to_end_seconds,
        "overflow": overflow, "requests": len(transport.requests) + overflow.get("rejections", 0),
        "request_chars": overflow.get("rejections", 0) * overflow.get("rejected_chars", 0) + sum(
            sum(request_chars(r.kwargs).values()) for r in transport.requests),
        "tool_calls": outcome.tool_calls, "compactions": outcome.compactions,
        "repair_requests": len(agent.sent["phase3"]), "phase2_stop": outcome.stop,
        "loop_tool_seconds": sum(turn.tool_seconds for turn in trace.turns),
        "fixture_usage": {key: fixture_usage[key] for key in (
            "input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens", "estimated_cost_usd")},
        "api_acceptance": scenario["status"], "diagnostics": scenario.get("assertion_failures") or scenario.get("error"),
        "validation_warnings": [i.message for i in outcome.findings if i.severity == "warning"],
        "blockers": [i.message for i in outcome.findings if i.severity == "blocker"],
    }


# ----------------------------------------------------------------------------------------------
# Live mode: the real orchestrator against a real provider, scored by the independent scorer
# ----------------------------------------------------------------------------------------------

def harness_revision() -> dict:
    root = Path(__file__).resolve().parents[3]

    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=30).stdout.strip()
    try:
        return {"git_revision": git("rev-parse", "HEAD") or None, "git_dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"git_revision": None, "git_dirty": None}


def trace_counts(workspace: Path) -> dict:
    """Context-window recoveries (a compaction after the provider rejected a request) and repair attempts of the
    log's last run (a modify run's workspace carries the log of the runs it was seeded from)."""
    counts = {"context_window_recoveries": 0, "repair_attempts": 0}
    try:
        lines = (workspace / TRACE_FILENAME).read_text(encoding="utf-8").splitlines()
    except OSError:
        return counts
    entries = []
    for line in lines:
        try:
            entries.append(json.loads(line))
        except ValueError:
            continue
        if entries[-1].get("event") == "run_start":
            entries = entries[-1:]
    for entry in entries:
        event, payload = entry.get("event"), entry.get("payload") or {}
        counts["context_window_recoveries"] += event == "compaction" and bool(payload.get("provider_overflow"))
        counts["repair_attempts"] += event == "phase_enter" and payload.get("phase") == "phase3_fix_attempt"
    return counts


def cost_of(usage: dict) -> tuple[float, str]:
    """The run's cost: the provider's own figure when every call reported one, else the catalog estimate."""
    calls = usage.get("api_calls") or 0
    if usage.get("provider_reported_api_calls") and usage["provider_reported_api_calls"] >= calls:
        return usage["provider_reported_cost_usd"], "provider-reported"
    return usage.get("estimated_cost_usd") or 0.0, "estimated"


def run_outcome(outcome: RunOutcome, *, wall_seconds: float, max_usd: float, max_runtime: float,
                cost: float) -> str:
    """The run's outcome as the product derives it: ``RunFacts.stop`` fed the way the runner feeds it."""
    stop_reason = outcome.stop
    exited_cleanly = outcome.phase2_clean or stop_reason == "validation_required"
    unfixed = [getattr(i, "message", str(i)) for i in outcome.findings if is_completion_issue(i)]
    cap_breach = cost > max_usd or wall_seconds > max_runtime
    gaps = outcome.gaps
    facts = RunFacts()
    facts.stop(stop_reason=stop_reason, cancelled=False, cap_breach=cap_breach, timed_out=wall_seconds > max_runtime,
               incomplete=(not exited_cleanly) or bool(unresolved_defects(unfixed)) or cap_breach,
               blocker_count=len(unfixed), cost=cost, gaps=gaps)
    return facts.outcome


def edit_metrics(workspace: Path) -> dict:
    """The repo's trace metrics of the log's last run, flattened; logged and skipped when the trace cannot be read."""
    try:
        [run] = _runs(workspace)[-1:]
        found = trace_metrics(run)
        return {"metric_refused": sum(found["refused"].values()),
                "metric_verification_share": found["verification_share"],
                "metric_off_target_attempts": list(found["off_target_attempts"] or []) or None,
                "metric_lossy": found["lossy"]}
    except (ValueError, OSError, KeyError, TypeError) as error:
        logger.warning("trace metrics unavailable: %s: %s", type(error).__name__, error)
        return {}


def phase2_cache_read_ratio(workspace: Path) -> float | None:
    """Phase 2's cache reads over all its input tokens in the log's last run; None when the run reports no cache or
    had no Phase 2 turn."""
    runs = _runs(workspace)
    if not runs:
        return None
    found = trace_usage(runs[-1])
    phase2 = found["phases"].get("P2")
    if found["misses"] is None or not phase2:
        return None
    prompt = phase2["fresh"] + phase2["cache_read"] + phase2["cache_write"]
    return phase2["cache_read"] / prompt if prompt else None


def headline_refusal(records: list[dict]) -> str | None:
    """Why the summary table is withheld: a row not measured on a committed tree (dirty or unknown)."""
    off = sum(r.get("git_dirty") is not False or not r.get("git_revision") for r in records)
    if off:
        return (f"no summary: {off} of {len(records)} row(s) ran on a dirty or unknown tree; "
                f"the rows are written, commit and rerun for a headline")
    return None


def scrub_key(root: Path, key: str) -> None:
    """Replace the API key in every kept file (defence in depth: the agent already redacts its own output)."""
    needle = key.encode()
    for path in root.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            if needle in data:
                path.write_bytes(data.replace(needle, b"[REDACTED]"))


def live_run(task_name, provider, model, repetition, *, key, max_usd, max_turns, timeout_seconds,
             client_factory, after_build=None, variant="default", keep_dir=None) -> dict:
    """One run. The harness's own budget settings (max_cost_usd, max_turns, max_runtime_seconds) are the caps."""
    task = BENCH_TASKS[task_name]
    record = {"task": task_name, "provider": provider, "model": model or "(provider default)", "repetition": repetition,
              "variant": variant, **harness_revision()}
    if keep_dir:
        label = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{task_name}-{model or 'default'}-{repetition}")
        kept, number = Path(keep_dir) / label, 1
        while kept.exists():
            number += 1
            kept = Path(keep_dir) / f"{label}-{number}"
        kept.mkdir(parents=True)
        root_context = nullcontext(str(kept))
    else:
        root_context = tempfile.TemporaryDirectory(prefix="besser_live_")
    with root_context as root:
        workspace = Path(root)
        first_event, started = None, time.monotonic()

        def progress(turn, tool, status, detail=None):
            nonlocal first_event
            if first_event is None:
                first_event = time.monotonic() - started

        orch = client = outcome = None
        try:
            client = client_factory(provider=provider, api_key=key, model=model)
            record["model"] = getattr(client, "model", None) or record["model"]
            options = {name: value for name, value in (("max_turns", max_turns),
                                                       ("max_runtime_seconds", timeout_seconds)) if value}
            orch = LLMOrchestrator(llm_client=client, domain_model=task.model(), output_dir=str(workspace),
                                   on_progress=progress, max_cost_usd=max_usd, auto_fix_issues=True, **options)
            apply_variant(orch, variant)
            if after_build:
                after_build(orch)
            orch.run(task.text)
            outcome = orch.run_outcome()
            record["phase2_stop"] = outcome.stop
        except Exception as error:  # a provider or harness failure is a result of this run, not of the session
            record["outcome"] = "error"
            record["error"] = f"{type(error).__name__}: {str(error).replace(key, '[REDACTED]')}"[:500]
        if outcome is None and orch is not None:  # the run raised: what it left behind
            outcome = orch.run_outcome()
        record["wall_seconds"] = time.monotonic() - started
        record["first_progress_seconds"] = first_event
        tracker = client.usage if client is not None else None
        usage = tracker.summary() if tracker is not None else {}
        record["cost_usd"], record["cost_basis"] = cost_of(usage)
        if "outcome" not in record:
            record["outcome"] = run_outcome(outcome, wall_seconds=record["wall_seconds"], max_usd=max_usd,
                                            max_runtime=timeout_seconds or orch.max_runtime_seconds,
                                            cost=record["cost_usd"])
        scored = time.monotonic()
        try:
            scenario = task.score(workspace)
        except Exception as error:
            scenario = {"status": "failed", "error": f"scorer {type(error).__name__}: {error}"}
        record["score_seconds"] = time.monotonic() - scored
        record["accepted"] = scenario.get("status") == "passed"
        if not record["accepted"]:
            record["scorer_diagnostics"] = scenario.get("assertion_failures") or scenario.get("error") or scenario
        findings = outcome.findings if outcome else ()
        warnings = [i.message for i in findings if i.severity == "warning"]
        blockers = [i.message for i in findings if i.severity == "blocker"]
        record.update(
            phase3_exit=outcome.phase3_exit if outcome else None,
            validation_warnings=warnings, blockers=blockers,
            blocker_count=len(blockers), warning_count=len(warnings),
            provider_requests=usage.get("api_calls", 0),
            tool_calls=outcome.tool_calls if outcome else 0,
            tool_seconds=sum(t.tool_seconds for run in _runs(workspace) for t in run.turns),
            compactions=outcome.compactions if outcome else 0,
            input_tokens=usage.get("input_tokens", 0), output_tokens=usage.get("output_tokens", 0),
            cache_read_tokens=usage.get("cache_read_tokens", 0), cache_creation_tokens=usage.get("cache_creation_tokens", 0),
            served_models=tracker.served_models if tracker is not None else [],
            price_table_sha256=(usage.get("pricing") or {}).get("table_sha256"),
            model_hops=usage.get("model_hops", []),
            phase3_seconds=outcome.phase3_seconds if outcome else None,
            cache_read_ratio=phase2_cache_read_ratio(workspace),
            gap_analysis=outcome.gap_analysis if outcome else None,
            checklist_size=outcome.checklist_size if outcome else 0,
            **trace_counts(workspace), **edit_metrics(workspace))
        if keep_dir:
            record["workspace"] = str(workspace)
            findings = {"task": task_name, "model": record["model"], "variant": variant, "outcome": record["outcome"],
                        "blockers": blockers, "warnings": warnings, "scorer": scenario}
            (workspace / "RUN_FINDINGS.json").write_text(json.dumps(findings, indent=2, default=str), encoding="utf-8")
            scrub_key(workspace, key)
    return record


def _runs(workspace: Path) -> list:
    try:
        return load_runs(str(workspace))
    except (OSError, ValueError):
        return []


def run_live_session(args, key, client_factory, out, after_build=None) -> list[dict]:
    """Every run of the matrix, stopping before one whose worst case would pass the total cap."""
    records, spent = [], 0.0
    for repetition in range(1, args.repeat + 1):
        for task_name in args.task:
            for model in args.model:
                if spent + args.max_usd_per_run > args.max_usd_total:
                    print(f"stop: ${spent:.4f} spent, another run could reach ${spent + args.max_usd_per_run:.2f}, "
                          f"over the ${args.max_usd_total:.2f} total cap", file=sys.stderr)
                    return records
                print(f"run {len(records) + 1}: {task_name} {model} repetition {repetition}", file=sys.stderr)
                record = live_run(task_name, args.provider, model, repetition, key=key, max_usd=args.max_usd_per_run,
                                  max_turns=args.max_turns, timeout_seconds=args.timeout_seconds,
                                  client_factory=client_factory, after_build=after_build, variant=args.variant,
                                  keep_dir=args.keep_workspaces)
                spent += record["cost_usd"]
                records.append(record)
                if out:
                    out.write(json.dumps(record, default=str) + "\n")
                    out.flush()
    return records


def summary_table(records: list[dict]) -> str:
    rows = [("variant", "task", "model", "accepted", "clean", "wall median (min-max) s", "mean cost $", "accepted per $")]
    for variant, task_name, model in sorted({(r["variant"], r["task"], r["model"]) for r in records}):
        group = [r for r in records if (r["variant"], r["task"], r["model"]) == (variant, task_name, model)]
        clean = sum(r["accepted"] and r["outcome"] == "completed" and r["blocker_count"] == 0 for r in group)
        wall, accepted, cost = [r["wall_seconds"] for r in group], sum(r["accepted"] for r in group), sum(
            r["cost_usd"] for r in group)
        rows.append((variant, task_name, model, f"{accepted}/{len(group)}", f"{clean}/{len(group)}",
                     f"{statistics.median(wall):.1f} ({min(wall):.1f}-{max(wall):.1f})",
                     f"{cost / len(group):.4f}", f"{accepted / cost:.1f}" if cost else "n/a"))
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(cell.ljust(width) for cell, width in zip(row, widths)) for row in rows)


def main(argv=None, client_factory=None, after_build=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", type=Path, help="Create a new comparison workspace with a shared scaffold and task")
    mode.add_argument("--score", type=Path, help="Exercise a completed comparison workspace (shelf: Linux sandbox)")
    mode.add_argument("--context", action="store_true", help="Measure the context check on stable history")
    mode.add_argument("--reject-context", action="store_true", help="Reject an oversized request during customization")
    mode.add_argument("--live", action="store_true", help="Run the real orchestrator against a real provider (spends money)")
    parser.add_argument("--task", action="append", choices=sorted(BENCH_TASKS), help="Comparison task (default shelf); "
                        "repeatable with --live")
    parser.add_argument("--unsandboxed", action="store_true", help="--score shelf without the Linux sandbox (macOS)")
    live = parser.add_argument_group("--live")
    live.add_argument("--provider", choices=sorted(KEY_ENV), default="anthropic")
    live.add_argument("--model", action="append", help="Model id; repeatable (default: the provider's default)")
    live.add_argument("--repeat", type=int, default=1)
    live.add_argument("--max-usd-per-run", type=float, default=1.00)
    live.add_argument("--max-usd-total", type=float, default=5.00)
    live.add_argument("--max-turns", type=int, default=None)
    live.add_argument("--timeout-seconds", type=int, default=None)
    live.add_argument("--out", type=Path, help="Append one JSON line per run to this file")
    live.add_argument("--keep-workspaces", type=Path, metavar="DIR", help="Keep each run's workspace under "
                      "DIR/<task>-<model>-<repetition>/ with a RUN_FINDINGS.json")
    parser.add_argument("--variant", default="default", help=f"Settings variant ({', '.join(VARIANTS)})")
    args = parser.parse_args(argv)
    args.task = args.task or ["shelf"]
    if args.variant not in VARIANTS:
        print(f"unknown --variant {args.variant!r}; choose from {', '.join(VARIANTS)}", file=sys.stderr)
        return 2
    if len(args.task) > 1 and not args.live:
        parser.error("several --task values need --live")
    task = BENCH_TASKS[args.task[0]]
    if args.live:
        key = os.environ.get(KEY_ENV[args.provider], "").strip()
        if not key:
            print(f"{KEY_ENV[args.provider]} is not set; --live reads the key only from the environment", file=sys.stderr)
            return 2
        if args.repeat < 1 or args.max_usd_per_run <= 0 or args.max_usd_per_run > args.max_usd_total:
            parser.error("need --repeat >= 1 and 0 < --max-usd-per-run <= --max-usd-total")
        if client_factory is None:
            from besser.spec_driven_agent.providers.llm_client import create_llm_client as client_factory
        args.model = args.model or [None]
        with (args.out.open("a", encoding="utf-8") if args.out else nullcontext()) as out:
            records = run_live_session(args, key, client_factory, out, after_build)
        if records and (refusal := headline_refusal(records)):
            print(refusal, file=sys.stderr)
        elif records:
            print(summary_table(records))
        print(f"{len(records)} run(s), ${sum(r['cost_usd'] for r in records):.4f} spent", file=sys.stderr)
        return 0
    if args.prepare:
        args.prepare.mkdir(parents=True, exist_ok=False)
        generate_backend(args.prepare, task.model())
        (args.prepare / "TASK.md").write_text(task.text, encoding="utf-8")
        return 0
    if args.score:
        if not args.score.is_dir():
            parser.error("--score requires an existing workspace")
        if args.task[0] == "shelf":
            from besser.spec_driven_agent.execution.sandbox import SANDBOX_POLICY_ENV, sandbox_selftest_error
            if (reason := sandbox_selftest_error()) and not args.unsandboxed:
                parser.error(f"{reason} (pass --unsandboxed to run the generated code unconfined)")
            with patch.dict(os.environ, {} if args.unsandboxed else {SANDBOX_POLICY_ENV: "auto"}):
                result = task.score(args.score.resolve())
        else:
            result = task.score(args.score.resolve())
        print(json.dumps(result, indent=2))
        return int(result["status"] != "passed")
    with tempfile.TemporaryDirectory() as root:
        if args.context:
            print(json.dumps(measure_context(Path(root)), indent=2))
            return 0
        rows = [measure(provider, Path(root) / provider, args.reject_context, args.variant) for provider in ("anthropic", "openai")]
    print(json.dumps(rows, indent=2))
    return int(any(row["api_acceptance"] != "passed" or row["blockers"] or
                   (args.reject_context and (not row["overflow"].get("retry_chars")
                                             or row["phase2_stop"] != "completed")) for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
