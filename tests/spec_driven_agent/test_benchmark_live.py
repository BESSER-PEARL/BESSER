"""The --live plumbing of the benchmark, with the scripted provider fixtures standing in for the provider. No network."""
import io
import json
import shutil
import subprocess
from contextlib import redirect_stderr, redirect_stdout

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("sqlalchemy")

import besser.spec_driven_agent.pipeline.orchestrator as orchestrator_module  # noqa: E402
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
# The stamp: what a row was measured on, and the run facts a later change is checked against.
STAMP = {"git_revision", "git_dirty", "served_models", "price_table_sha256", "model_hops", "phase3_seconds",
         "cache_read_ratio", "gap_analysis", "checklist_size"}
# A committed tree, so the summary is printed; the dirty-row refusal has its own test.
CLEAN = {"git_revision": "0" * 40, "git_dirty": False}
# The real stamp, kept before the autouse fixture below replaces it in every test.
REAL_REVISION = bench.harness_revision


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


@pytest.fixture(autouse=True)
def committed_tree(monkeypatch):
    """Rows stamped as from a committed tree, whatever the state of this checkout."""
    monkeypatch.setattr(bench, "harness_revision", lambda: dict(CLEAN))


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """Three runs asked for; the scripted run costs about $0.025, so the total cap admits two at $0.30 each.

    The per-run cap must pay for each request's input plus a MIN_OUTPUT_TOKENS reply at the model's
    list price before it is sent (pre-call cost fit), so it is far above what the scripted run spends.
    """
    mp = pytest.MonkeyPatch()
    mp.setenv("ANTHROPIC_API_KEY", SECRET)
    mp.setattr(bench, "harness_revision", lambda: dict(CLEAN))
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
        assert FIELDS | STAMP <= set(record), (FIELDS | STAMP) - set(record)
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
        # The row carries harness_revision's stamp; the real function has its own tests below.
        assert record["git_revision"] == CLEAN["git_revision"] and record["git_dirty"] is False
        # The planning model serves the gap analysis, the run's model the loop.
        assert MODEL_ID in record["served_models"] and record["model_hops"] == []
        assert record["price_table_sha256"].startswith("sha256:")
        assert record["phase3_seconds"] > 0 and record["phase3_seconds"] < record["wall_seconds"]
        assert 0 < record["cache_read_ratio"] < 1
        # The scripted planner returns the two TASKS; the harness adds one item per route the task names
        # (/book/stats/, /shelf/stats/, /shelf/totals/).
        assert record["gap_analysis"] == "tasks" and record["checklist_size"] == len(TASKS) + 3


def test_summary_table(session):
    lines = session["stdout"].splitlines()
    assert lines[0].split() == ["variant", "task", "model", "accepted", "clean", "wall", "median", "(min-max)", "s",
                                "mean", "cost", "$", "accepted", "per", "$"]
    assert lines[1].split()[:2] == ["default", "shelf"] and lines[1].split()[3:5] == ["2/2", "0/2"]


@pytest.mark.parametrize("stamp", [{"git_revision": "0" * 40, "git_dirty": True},
                                   {"git_revision": None, "git_dirty": None}])
def test_no_headline_from_a_row_off_a_committed_tree(monkeypatch, tmp_path, stamp):
    """A row from a dirty or unknown tree is still written, but the summary table is withheld."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    monkeypatch.setattr(bench, "harness_revision", lambda: dict(stamp))
    out_file = tmp_path / "runs.jsonl"
    code, out, err = run_main(["--live", "--max-turns", str(MAX_TURNS), "--out", str(out_file)], Scripted())
    [record] = _records(out_file)
    assert code == 0 and record["git_dirty"] is stamp["git_dirty"] and record["accepted"] is True
    assert out == "" and "no summary" in err and "1 of 1" in err


def test_harness_revision_reads_the_sha_and_a_dirty_tree(monkeypatch, tmp_path):
    """The real stamp, on a scratch repository: clean after a commit, dirty once a file changes.

    The refusal above trusts this stamp; a ``harness_revision`` that always said "clean" would let a dirty
    tree print a headline.
    """
    if shutil.which("git") is None:
        pytest.skip("git is not installed")

    def git(*args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], cwd=tmp_path,
                              capture_output=True, text=True, check=True).stdout.strip()
    git("init", "-q")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-q", "-m", "a")
    # harness_revision runs git in parents[3] of the module, the repository root.
    monkeypatch.setattr(bench, "__file__", str(tmp_path / "tests" / "spec_driven_agent" / "scripts" / "bench.py"))
    assert REAL_REVISION() == {"git_revision": git("rev-parse", "HEAD"), "git_dirty": False}
    (tmp_path / "a.txt").write_text("b", encoding="utf-8")
    stamp = REAL_REVISION()
    assert stamp["git_dirty"] is True and "1 of 1" in bench.headline_refusal([stamp])


def test_harness_revision_without_git_is_an_unknown_tree(monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")
    monkeypatch.setattr(bench.subprocess, "run", no_git)
    stamp = REAL_REVISION()
    assert stamp == {"git_revision": None, "git_dirty": None} and "1 of 1" in bench.headline_refusal([stamp])


@pytest.mark.parametrize("planned, kind", [(None, "failed"), ([], "empty")])
def test_gap_analysis_kind_keeps_failed_apart_from_empty(monkeypatch, planned, kind):
    """None (the analysis failed) and [] (the scaffold suffices) are different results, and the row says which."""
    monkeypatch.setattr(orchestrator_module, "analyze_gaps_via_llm", lambda **_: planned)
    factory = Scripted()
    record = bench.live_run("shelf", "anthropic", MODEL_ID, 1, key=SECRET, max_usd=PER_RUN_USD, max_turns=MAX_TURNS,
                            timeout_seconds=None, client_factory=factory, after_build=factory.after_build)
    # The harness's three route items still keep Phase 2 running, so the checklist holds them alone.
    assert record["gap_analysis"] == kind and record["checklist_size"] == 3


def test_a_failed_run_still_carries_the_stamp_columns(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)

    def failing(provider, api_key, model):
        raise RuntimeError("no client")
    out_file = tmp_path / "runs.jsonl"
    run_main(["--live", "--out", str(out_file)], failing)
    [record] = _records(out_file)
    assert STAMP <= set(record), STAMP - set(record)
    assert record["served_models"] == [] and record["model_hops"] == [] and record["price_table_sha256"] is None
    assert record["phase3_seconds"] is None and record["gap_analysis"] is None and record["checklist_size"] == 0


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
