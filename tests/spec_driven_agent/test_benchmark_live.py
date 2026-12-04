"""The --live plumbing of the benchmark, with the scripted provider fixtures standing in for the provider. No network."""
import io
import json
from contextlib import redirect_stderr, redirect_stdout

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("sqlalchemy")

from besser.spec_driven_agent.validation.issues import ValidationIssue  # noqa: E402
from tests.spec_driven_agent.run_transport import claude_run_client  # noqa: E402
from tests.spec_driven_agent.scripted_rig import MODEL_ID, ScriptedAgent  # noqa: E402
from tests.spec_driven_agent.scripts import benchmark_shelf as bench  # noqa: E402
from tests.spec_driven_agent.test_scripted_loop_structure import MAX_TURNS, TASKS, shelf_script  # noqa: E402

SECRET = "sk-ant-SENTINEL-do-not-print-0123456789"
# Admits a run after one at ~$0.025 (0.025 + 0.30 <= 0.34), not after two (0.05 + 0.30 > 0.34).
PER_RUN_USD, TOTAL_USD = 0.30, 0.34
FIELDS = {"task", "provider", "model", "repetition", "accepted", "outcome", "phase3_exit", "validation_warnings",
          "blockers", "wall_seconds", "first_progress_seconds", "provider_requests", "tool_calls", "tool_seconds",
          "compactions", "context_window_recoveries", "repair_attempts", "input_tokens", "output_tokens",
          "cache_read_tokens", "cache_creation_tokens", "cost_usd", "cost_basis", "git_revision", "git_dirty",
          "variant", "phase2_stop", "blocker_count", "warning_count"}


class Scripted:
    """A client factory that serves every run from the scripted shelf model and remembers what it was given."""

    def __init__(self):
        self.keys, self.agents = [], []

    def __call__(self, provider, api_key, model):
        self.keys.append(api_key)
        agent = ScriptedAgent("", shelf_script(), TASKS, calls_per_turn=4)
        client, agent.transport = claude_run_client(MODEL_ID, agent, with_thinking=False)
        self.agents.append(agent)
        return client

    def after_build(self, orchestrator):
        self.agents[-1].orchestrator = orchestrator


def run_main(argv, factory):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = bench.main(argv, client_factory=factory, after_build=getattr(factory, "after_build", None))
    return code, out.getvalue(), err.getvalue()


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Three runs asked for; the scripted run costs about $0.025, so the total cap admits two at $0.30 each.

    The per-run cap must pay for each request's input plus a MIN_OUTPUT_TOKENS reply at the model's
    list price before it is sent (pre-call cost fit), so it is far above what the scripted run spends.
    """
    mp = pytest.MonkeyPatch()
    mp.setenv("ANTHROPIC_API_KEY", SECRET)
    factory, out_file = Scripted(), tmp_path_factory.mktemp("live") / "runs.jsonl"
    try:
        code, out, err = run_main(["--live", "--repeat", "3", "--max-usd-per-run", str(PER_RUN_USD),
                                   "--max-usd-total", str(TOTAL_USD),
                                   "--max-turns", str(MAX_TURNS), "--out", str(out_file)], factory)
    finally:
        mp.undo()
    return {"code": code, "stdout": out, "stderr": err, "factory": factory, "file": out_file,
            "records": [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]}


def test_budget_hard_stop_does_not_start_a_third_run(session):
    assert session["code"] == 0
    assert len(session["records"]) == 2 and len(session["factory"].keys) == 2
    spent = sum(r["cost_usd"] for r in session["records"])
    assert 0 < spent and spent + PER_RUN_USD > TOTAL_USD >= spent
    assert "stop:" in session["stderr"] and "total cap" in session["stderr"]
    assert session["stderr"].count("run ") >= 2 and "run 3:" not in session["stderr"]


def test_jsonl_schema(session):
    for number, record in enumerate(session["records"], 1):
        assert FIELDS <= set(record), FIELDS - set(record)
        assert record["task"] == "shelf" and record["provider"] == "anthropic" and record["repetition"] == number
        assert record["accepted"] is True and "scorer_diagnostics" not in record
        # The scripted runs skip the requirements ledger, so the product's rules call them unverified.
        assert record["outcome"] == "completed_unverified" and record["blockers"] == []
        assert record["provider_requests"] >= 7 and record["tool_calls"] == 16
        assert record["context_window_recoveries"] == 0 and record["repair_attempts"] == 0
        assert record["input_tokens"] > 0 and record["output_tokens"] > 0 and record["cache_read_tokens"] > 0
        assert record["cost_usd"] > 0 and record["cost_basis"] == "estimated"
        assert record["wall_seconds"] > 0 and record["first_progress_seconds"] is not None
        assert record["tool_seconds"] > 0
        assert record["git_revision"] is None or len(record["git_revision"]) == 40
        assert isinstance(record["git_dirty"], (bool, type(None)))


def test_summary_table(session):
    lines = session["stdout"].splitlines()
    assert lines[0].split() == ["variant", "task", "model", "accepted", "clean", "wall", "median", "(min-max)", "s",
                                "mean", "cost", "$", "accepted", "per", "$"]
    assert lines[1].split()[:2] == ["default", "shelf"] and lines[1].split()[3:5] == ["2/2", "0/2"]


def test_key_reaches_the_client_and_never_the_output(session):
    assert session["factory"].keys == [SECRET, SECRET]
    for text in (session["file"].read_text(encoding="utf-8"), session["stdout"], session["stderr"]):
        assert SECRET not in text


@pytest.mark.parametrize("provider, variable", [("anthropic", "ANTHROPIC_API_KEY"), ("openai", "OPENAI_API_KEY")])
def test_missing_key_exits_2_with_one_line(monkeypatch, provider, variable):
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    factory = Scripted()
    code, out, err = run_main(["--live", "--provider", provider], factory)
    assert code == 2 and out == "" and factory.keys == []
    assert len(err.strip().splitlines()) == 1 and variable in err


def test_blank_key_counts_as_missing(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "   ")
    assert run_main(["--live"], Scripted())[0] == 2


def test_a_failing_run_is_recorded_with_the_key_redacted(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)

    def failing(provider, api_key, model):
        raise RuntimeError(f"401 for key {api_key}")
    out_file = tmp_path / "runs.jsonl"
    code, out, err = run_main(["--live", "--out", str(out_file)], failing)
    [record] = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert code == 0 and record["outcome"] == "error" and record["accepted"] is False and record["cost_usd"] == 0
    assert "[REDACTED]" in record["error"]
    assert all(SECRET not in text for text in (out_file.read_text(encoding="utf-8"), out, err))


def test_caps_that_admit_no_run_are_refused(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    with pytest.raises(SystemExit) as stop:
        run_main(["--live", "--max-usd-per-run", "2", "--max-usd-total", "1"], Scripted())
    assert stop.value.code == 2


def test_the_harness_budget_settings_carry_the_caps(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    built = []

    def failing_after_build(orchestrator):
        built.append((orchestrator.max_cost_usd, orchestrator.max_turns, orchestrator.max_runtime_seconds))
        raise RuntimeError("stop before any model call")
    factory = Scripted()
    code, _, _ = run_main(["--live", "--max-usd-per-run", "0.5", "--max-turns", "7", "--timeout-seconds", "90"],
                          factory)
    assert code == 0
    bench.live_run("shelf", "anthropic", "m", 1, key=SECRET, max_usd=0.5, max_turns=7, timeout_seconds=90,
                   client_factory=factory, after_build=failing_after_build)
    assert built == [(0.5, 7, 90)]


class WithBlocker(Scripted):
    """After the scripted run, leaves one unresolved blocker behind, as a run that could not repair it does."""

    def after_build(self, orchestrator):
        super().after_build(orchestrator)
        run = orchestrator.run

        def run_then_leave_blocker(*args, **kwargs):
            result = run(*args, **kwargs)
            orchestrator._validation_issues = [ValidationIssue("blocker", "runtime: the app does not boot")]
            return result
        orchestrator.run = run_then_leave_blocker


def _records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_outcome_reflects_remaining_blockers_and_clean_column(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    out_file = tmp_path / "runs.jsonl"
    code, out, _ = run_main(["--live", "--max-turns", str(MAX_TURNS), "--out", str(out_file)], WithBlocker())
    [record] = _records(out_file)
    assert code == 0 and record["accepted"] is True
    assert record["outcome"] == "completed_with_blockers" and record["phase2_stop"] != "completed_with_blockers"
    assert record["blocker_count"] == 1 and record["blockers"] == ["runtime: the app does not boot"]
    row = out.splitlines()[1].split()
    assert row[3] == "1/1" and row[4] == "0/1"  # accepted by the scorer, not clean


def test_clean_column_needs_accepted_completed_and_no_blockers():
    base = {"variant": "default", "task": "shelf", "model": "m", "accepted": True, "outcome": "completed",
            "blocker_count": 0, "wall_seconds": 1.0, "cost_usd": 0.1}
    rows = [base, {**base, "outcome": "completed_with_blockers", "blocker_count": 2}, {**base, "accepted": False}]
    row = bench.summary_table(rows).splitlines()[1].split()
    assert row[3] == "2/3" and row[4] == "1/3"


def test_keep_workspaces_keeps_findings_without_the_key(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    out_file, keep = tmp_path / "runs.jsonl", tmp_path / "kept"
    code, out, err = run_main(["--live", "--max-turns", str(MAX_TURNS), "--out", str(out_file),
                               "--keep-workspaces", str(keep)], WithBlocker())
    [record] = _records(out_file)
    workspace = keep / "shelf-default-1"
    assert code == 0 and record["workspace"] == str(workspace) and workspace.is_dir()
    findings = json.loads((workspace / "RUN_FINDINGS.json").read_text(encoding="utf-8"))
    assert findings["blockers"] == ["runtime: the app does not boot"] and findings["scorer"]["status"] == "passed"
    assert findings["outcome"] == "completed_with_blockers"
    (workspace / "planted.txt").write_text(SECRET, encoding="utf-8")
    bench.scrub_key(workspace, SECRET)
    for path in keep.rglob("*"):
        if path.is_file():
            assert SECRET.encode() not in path.read_bytes(), path


def test_without_the_flag_nothing_is_kept(session):
    assert all("workspace" not in r for r in session["records"])


def test_variant_no_ledger_applies_the_override(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    seen = []
    factory = Scripted()

    def observe(orchestrator):
        seen.append(orchestrator.enable_requirements_ledger)
        factory.after_build(orchestrator)
    out_file = tmp_path / "runs.jsonl"
    code, out, err = run_main(["--live", "--variant", "no-ledger", "--max-turns", str(MAX_TURNS), "--out",
                               str(out_file)], factory)
    # run_main passes factory.after_build; call through bench directly to observe the override too.
    [record] = _records(out_file)
    assert code == 0 and record["variant"] == "no-ledger" and out.splitlines()[1].startswith("no-ledger")
    orch = type("O", (), {"enable_requirements_ledger": True})()
    bench.apply_variant(orch, "no-ledger")
    assert orch.enable_requirements_ledger is False
    bench.apply_variant(orch := type("O", (), {"enable_requirements_ledger": True})(), "default")
    assert orch.enable_requirements_ledger is True and seen == []


def test_the_override_is_in_place_before_the_run(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    seen = []
    factory = Scripted()

    def observe(orchestrator):
        seen.append(orchestrator.enable_requirements_ledger)
        raise RuntimeError("stop before any model call")
    bench.live_run("shelf", "anthropic", "m", 1, key=SECRET, max_usd=0.5, max_turns=7, timeout_seconds=90,
                   client_factory=factory, after_build=observe, variant="no-ledger")
    assert seen == [False]


def test_unknown_variant_exits_2(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    factory = Scripted()
    code, out, err = run_main(["--live", "--variant", "nope"], factory)
    assert code == 2 and factory.keys == [] and "nope" in err
