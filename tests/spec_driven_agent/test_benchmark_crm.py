"""The CRM chain driver (``benchmark_crm``), offline: the scripted provider stands in for the model.

One chain of five runs goes through the backend runner: a create run, then four modify runs, each seeded from
the run before it. A stand-in benchmark folder has the internal benchmark's layout (intents, SPEC.md, and
acceptance tests marked by intent, one of them needing the ``ui`` fixture). The scripted runs:

* step 0 (create) verifies a company workflow with ``test_api``, which the run saves;
* step 1's model sync adds ``Deal.priority``, so the modify run regenerates the backend;
* step 2 moves the company create route, so replaying the saved workflow is a ``regression:`` blocker.
"""

import io
import json
import textwrap
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")

from besser.spec_driven_agent.providers import llm_client  # noqa: E402
from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module  # noqa: E402
from besser.utilities.web_modeling_editor.backend.settings import get_settings  # noqa: E402
from tests.spec_driven_agent.run_transport import FakeAnthropic, Step, request_chars  # noqa: E402
from tests.spec_driven_agent.scripted_rig import MODEL_ID, ScriptedAgent  # noqa: E402
from tests.spec_driven_agent.scripts import benchmark_crm as bench  # noqa: E402
from tests.spec_driven_agent.scripts import benchmark_shelf  # noqa: E402

SECRET = "sk-ant-SENTINEL-crm-do-not-print-0123456789"
CLEAN = {"git_revision": "0" * 40, "git_dirty": False}
STAMP = {"git_revision", "git_dirty", "served_models", "price_table_sha256", "model_hops", "phase3_seconds",
         "cache_read_ratio", "gap_analysis", "checklist_size"}
FIELDS = {"task", "provider", "model", "repetition", "chain_id", "step", "intent", "requested_mode", "mode", "seeded",
          "run_id",
          "base_run_id", "outcome", "stop_reason", "blockers", "warnings", "blocker_count", "warning_count",
          "regression_findings", "repair_attempts", "wall_seconds", "cost_usd", "cost_basis", "max_usd",
          "acceptance", "acceptance_counts", "workspace", "model_sync"}
# Characters per token of the scripted provider's token count.
CHARS_PER_TOKEN = 4
COMPANY_POST = '@router.post("/company/", response_model=None, tags=["Company"])'
TASK = "Carry out the request"
INTENTS = {
    "i00": "Build the CRM application described in SPEC.md.",
    "i01": "Add a priority to deals: `priority` is a string.",
    "i02": "Move the company create route.",
    "i03": "Show a contact's full name.",
    "i04": "A deal's `closeDate` becomes optional.",
}
CONFTEST = '''
import json
import os
import urllib.request

import pytest

API = os.environ["API_URL"].rstrip("/")
INTENT = int(os.environ["INTENT"])


def pytest_configure(config):
    config.addinivalue_line("markers", "intent(n): check introduced by intent n")


def pytest_collection_modifyitems(config, items):
    for item in items:
        mark = item.get_closest_marker("intent")
        if mark and mark.args[0] > INTENT:
            item.add_marker(pytest.mark.skip(reason=f"intent {mark.args[0]} not played yet"))


def call(method, path, body=None):
    request = urllib.request.Request(API + path, method=method, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


@pytest.fixture(scope="session")
def ui():
    raise AssertionError("the scorer must not run a test that needs the frontend")
'''
ACCEPTANCE = '''
import json

import pytest

from conftest import call

intent = pytest.mark.intent


@intent(0)
def test_company_create():
    assert "Acme" in json.dumps(call("POST", "/company/", {"name": "Acme", "industry": "i", "website": "w",
                                                           "phone": "p"}))


@intent(0)
def test_screens(ui):
    pass


@intent(1)
def test_priority():
    deal = {"title": "Big", "amount": 1.0, "stage": "LEAD", "closeDate": "2026-12-15", "priority": "HIGH"}
    assert "HIGH" in json.dumps(call("POST", "/deal/", deal))


@intent(3)
def test_full_name_column(ui):
    pass


@intent(9)
def test_not_played():
    pass
'''


def stand_in_benchmark(root):
    (root / "intents").mkdir(parents=True)
    for name, text in INTENTS.items():
        (root / "intents" / f"{name}.md").write_text(text + "\n", encoding="utf-8")
    (root / "spec").mkdir()
    (root / "spec" / "SPEC.md").write_text("# CRM\n\nCompanies, contacts, deals and activities.\n", encoding="utf-8")
    (root / "acceptance").mkdir()
    (root / "acceptance" / "conftest.py").write_text(textwrap.dedent(CONFTEST), encoding="utf-8")
    (root / "acceptance" / "test_acceptance.py").write_text(textwrap.dedent(ACCEPTANCE), encoding="utf-8")
    return root


def _close_task(path, quote):
    def build(agent):
        task = next(t["id"] for t in agent.orchestrator.executor.task_snapshot() if t["text"] == TASK)
        return "task_list", {"action": "done", "id": task, "evidence": [{"id": task, "path": path, "quote": quote}]}
    return build


ADD_COMPANY = ("test_api", {"scenario_id": "add-company", "requests": [
    {"method": "POST", "path": "/company/", "json": {"name": "Acme", "industry": "i", "website": "w", "phone": "p"}},
    {"method": "GET", "path": "/company/", "expected_status": 200}]})
BREAK_COMPANY_CREATE = ("modify_file", {"path": "backend/routers/company.py", "old_text": COMPANY_POST,
                                        "new_text": COMPANY_POST.replace('"/company/"', '"/companies/"')})
SCRIPTS = {
    0: [ADD_COMPANY, _close_task("backend/routers/company.py", COMPANY_POST)],
    1: [("read_file", {"path": "backend/sql_alchemy.py"}), _close_task("backend/sql_alchemy.py", "priority")],
    2: [BREAK_COMPANY_CREATE, _close_task("backend/routers/company.py", '"/companies/"')],
    3: [("read_file", {"path": "backend/main_api.py"}), _close_task("backend/main_api.py", "FastAPI")],
    4: [("read_file", {"path": "backend/main_api.py"}), _close_task("backend/main_api.py", "FastAPI")],
}
# Step 1's model sync: the attribute its request implies.
PRIORITY = {"new_classes": [], "new_attributes": [{"class": "Deal", "name": "priority", "type": "str"}],
            "new_literals": []}


class CrmAgent(ScriptedAgent):
    """The scripted model of one step; it answers the model-sync call too (with ``deltas``, or none)."""

    def __init__(self, step):
        super().__init__("", SCRIPTS[step], [TASK], calls_per_turn=2)
        self.deltas = PRIORITY if step == 1 else None

    def classify(self, tool_names):
        return "model_sync" if "derive_model_deltas" in tool_names else super().classify(tool_names)

    def reply(self, kind):
        if kind == "model_sync":
            return Step(calls=[("derive_model_deltas", self.deltas or {
                "new_classes": [], "new_attributes": [], "new_literals": []})], usage=self.usage(self.served))
        return super().reply(kind)


class Scripted:
    """Stands in for ``create_llm_client``: a fresh scripted model per run, step by step."""

    def __init__(self):
        self.keys, self.agents, self.counted = [], [], []

    def __call__(self, **kwargs):
        self.keys.append(kwargs["api_key"])
        agent = CrmAgent(len(self.agents) % len(bench.INTENTS))
        client = llm_client.ClaudeLLMClient(api_key="sk-ant-test", model=MODEL_ID)
        client._client = agent.transport = FakeAnthropic(agent, with_thinking=False)
        agent.transport.messages.count_tokens = self.count_tokens
        self.agents.append(agent)
        return client

    def count_tokens(self, **request):
        """The provider's free token count, as a character count of the request (``SpendGuard`` asks it)."""
        self.counted.append(request)
        return SimpleNamespace(input_tokens=sum(request_chars(request).values()) // CHARS_PER_TOKEN)

    def after_build(self, orchestrator):
        self.agents[-1].orchestrator = orchestrator


def run_main(argv, factory):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = bench.main(argv, client_factory=factory, after_build=factory.after_build)
    return code, out.getvalue(), err.getvalue()


def _listing(root):
    return sorted((p.relative_to(root).as_posix(), p.stat().st_mtime_ns) for p in root.rglob("*"))


def _session(tmp_path_factory, *extra, patches=(), interrupted=False):
    """One session of ``main``; ``patches`` are (object, attribute, value) set for its duration. ``interrupted``:
    the session is expected to end with KeyboardInterrupt."""
    root = tmp_path_factory.mktemp("crm")
    mp = pytest.MonkeyPatch()
    mp.setenv("ANTHROPIC_API_KEY", SECRET)
    mp.setattr(bench, "harness_revision", lambda: dict(CLEAN))
    mp.setattr(get_settings(), "llm_enable_requirements_ledger", False)
    mp.setattr(llm_client, "_backoff_seconds", lambda error, attempt: 0.0)
    for target, name, value in patches:
        mp.setattr(target, name, value)
    factory, out_file, kept = Scripted(), root / "runs.jsonl", root / "kept"
    benchmark = stand_in_benchmark(root / "bench")
    before = _listing(benchmark)
    argv = ["--live", "--benchmark", str(benchmark), "--out", str(out_file), "--keep-workspaces", str(kept), *extra]
    try:
        if interrupted:
            with pytest.raises(KeyboardInterrupt):
                run_main(argv, factory)
            code, out, err = None, "", ""
        else:
            code, out, err = run_main(argv, factory)
    finally:
        mp.undo()
    records = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    return {"code": code, "stdout": out, "stderr": err, "factory": factory, "records": records, "kept": kept,
            "benchmark_before": before, "benchmark_after": _listing(benchmark), "out_file": out_file}


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """One whole chain under caps that admit it: about $0.03 a run, $0.30 per run, $5.50 in all."""
    return _session(tmp_path_factory, "--max-usd-per-run", "0.30", "--max-usd-total", "5.50")


def test_the_chain_is_one_create_run_then_four_modify_runs_each_seeded_from_the_one_before(chain):
    records = chain["records"]
    assert chain["code"] == 0, chain["stderr"]
    assert [r["intent"] for r in records] == list(bench.INTENTS) and [r["step"] for r in records] == [0, 1, 2, 3, 4]
    assert len({r["chain_id"] for r in records}) == 1
    assert [r["mode"] for r in records] == ["generate"] + ["modify"] * 4
    assert [r["seeded"] for r in records] == [False] + [True] * 4
    assert [r["base_run_id"] for r in records] == [None] + [r["run_id"] for r in records[:-1]]
    assert [r["mode_reason"] for r in records[1:]] == ["edit of a previous result"] * 4
    # One project for the whole chain, as the editor sends it: a new one per run (new element ids) would read as
    # a model with every class replaced, and the request would retire every saved workflow.
    assert "unrelated" not in [r["model_change"] for r in records[1:]]


def test_the_modify_steps_run_the_orchestrators_modify(chain):
    """``modify()`` alone writes a run start of mode modify; the create run's ``run()`` writes none. The run log
    travels with the seed, so step k's log holds the starts of steps 0 to k."""
    for record in chain["records"]:
        trace = (bench.Path(record["workspace"]) / ".besser_trace.jsonl").read_text(encoding="utf-8")
        modes = [json.loads(line).get("payload", {}).get("mode") for line in trace.splitlines()
                 if json.loads(line).get("event") == "run_start"]
        assert modes == [None] + ["modify"] * record["step"], (record["step"], modes)


def test_rows_carry_the_stamp_and_the_run_facts(chain):
    for record in chain["records"]:
        assert FIELDS | STAMP <= set(record), (FIELDS | STAMP) - set(record)
        assert record["git_revision"] == CLEAN["git_revision"] and record["git_dirty"] is False
        assert record["task"] == "crm" and record["model"] == bench.DEFAULT_MODEL and record["max_usd"] == 0.30
        assert 0 < record["cost_usd"] < 0.30 and record["cost_basis"] == "estimated"
        assert record["wall_seconds"] > 0 and MODEL_ID in record["served_models"]
        assert record["price_table_sha256"].startswith("sha256:")


def test_model_sync_regenerates_and_a_broken_saved_workflow_is_a_regression_blocker(chain):
    records = chain["records"]
    assert records[1]["model_sync"]["status"] == "synced"
    assert "priority" in (bench.Path(records[1]["workspace"]) / "backend" / "sql_alchemy.py").read_text()
    assert [r["regression_findings"] for r in records] == [0, 0, 1, 0, 0]
    [regression] = [b for b in records[2]["blockers"] if b.startswith("regression:")]
    assert "add-company" in regression and records[2]["outcome"] == "completed_with_blockers"
    # Counted in the step's own run, although the log it carries holds the earlier steps too.
    assert [r["repair_attempts"] for r in records] == [0, 0, 1, 0, 0]
    # The editor does not apply step 1's model sync, so from step 2 the request's model lacks Deal.priority; the
    # run keeps it from the stored model (K1), so the code holds nothing the run's model lacks.
    assert [(r["model_sync"] or {}).get("kept_from_earlier_runs") for r in records] == [
        None, None, ["Deal.priority"], ["Deal.priority"], ["Deal.priority"]]
    assert [r["model_drift"] for r in records] == ["none"] * 5


def test_acceptance_per_test_of_the_intents_done_so_far(chain):
    status = [{name: test["status"] for name, test in r["acceptance"].items()} for r in chain["records"]]
    assert status[0] == {"test_company_create": "passed", "test_screens": "not-run"}
    assert status[1] == {"test_company_create": "passed", "test_screens": "not-run", "test_priority": "passed"}
    assert status[2]["test_company_create"] == "failed" and status[2]["test_priority"] == "passed"
    assert status[3]["test_full_name_column"] == "not-run" and "test_not_played" not in status[4]
    assert "frontend" in chain["records"][0]["acceptance"]["test_screens"]["reason"]
    assert chain["records"][2]["acceptance_counts"] == {"passed": 1, "failed": 1, "not-run": 1}


def test_every_step_keeps_its_own_workspace_copy(chain):
    kept = [bench.Path(r["workspace"]) for r in chain["records"]]
    assert [p.name for p in kept] == [f"{step:02d}-{intent}" for step, intent in enumerate(bench.INTENTS)]
    assert all(p.parent == chain["kept"] / chain["records"][0]["chain_id"] for p in kept)
    for path in kept:
        assert (path / ".besser_generator_output.json").is_file() and (path / "RUN_FINDINGS.json").is_file()
        assert bench.Path(str(path) + ".seal").is_dir()
    company = [(p / "backend" / "routers" / "company.py").read_text(encoding="utf-8") for p in kept]
    assert ['"/companies/"' in text for text in company] == [False, False, True, True, True]
    findings = json.loads((kept[1] / "RUN_FINDINGS.json").read_text(encoding="utf-8"))
    assert findings["intent"] == "i01" and findings["request"] == INTENTS["i01"]
    assert json.loads((kept[0] / "RUN_FINDINGS.json").read_text(encoding="utf-8"))["request"].endswith(
        "Companies, contacts, deals and activities.")


def test_the_key_reaches_the_client_and_never_the_rows_or_the_kept_files(chain):
    assert chain["factory"].keys == [SECRET] * 5
    assert SECRET not in chain["stdout"] + chain["stderr"]
    assert all(SECRET not in json.dumps(r) for r in chain["records"])
    assert not [p for p in chain["kept"].rglob("*") if p.is_file() and SECRET.encode() in p.read_bytes()]


def test_the_total_cap_stops_a_chain_before_a_run_it_might_not_cover(tmp_path_factory):
    """The scripted create run costs about $0.010 and the first modify run $0.015: a second run fits
    ($0.010 + $0.58 <= $0.60), a third does not ($0.025 + $0.58 > $0.60). No request is refused: the largest worst
    case, about $0.50, fits beside what these runs commit."""
    session = _session(tmp_path_factory, "--max-usd-per-run", "0.58", "--max-usd-total", "0.60")
    records = session["records"]
    assert [r["intent"] for r in records] == ["i00", "i01"]
    assert sum(r["cost_usd"] for r in records) + 0.58 > 0.60 >= records[0]["cost_usd"] + 0.58
    assert [r["session_cap_refusals"] for r in records] == [0, 0]
    assert "stop: budget" in session["stderr"] and len(session["factory"].keys) == 2
    assert sorted(p.name for p in (session["kept"] / records[0]["chain_id"]).iterdir()
                  if not p.name.endswith(".seal")) == ["00-i00", "01-i01"]


def test_the_total_cap_is_hard_a_request_that_could_pass_it_is_not_sent(tmp_path_factory):
    """Under a $0.30 per-run cap every run's last request still reserves about $0.50 (32,768 reply tokens the
    harness does not size to its dollars left), so the start check alone would let the session pass $0.535. The
    guard refuses that request once about $0.045 is committed (in step 2), and the session ends there."""
    session = _session(tmp_path_factory, "--max-usd-per-run", "0.30", "--max-usd-total", "0.535")
    records, factory = session["records"], session["factory"]
    refusals = [r["session_cap_refusals"] for r in records]
    assert len(records) < len(bench.INTENTS) and refusals[-1] >= 1 and not any(refusals[:-1])
    assert f"stop: budget: step {records[-1]['step']} ({records[-1]['intent']}) had" in session["stderr"]
    # The guard's ledger covers what the runs cost and stays within the cap.
    spent = 0.0
    for record in records:
        spent += record["cost_usd"]
        assert spent - 1e-9 <= record["session_committed_usd"] <= 0.535
    # Every request was counted before it was sent; the refused ones never reached the provider.
    sent = sum(len(agent.transport.requests) for agent in factory.agents)
    assert sent == len(factory.counted) - sum(refusals)


def _sdk(usage=None, fail=False, count=1_000):
    """An Anthropic SDK stand-in: what it was sent, one reply (or a failure), a fixed token count."""
    sent = []

    def create(**request):
        sent.append(request)
        if fail:
            raise TimeoutError("read timed out")
        return SimpleNamespace(usage=usage, content=[], stop_reason="end_turn")

    def stream(**request):
        reply = create(**request)

        class Manager:
            def __enter__(self):
                return SimpleNamespace(get_final_message=lambda: reply, text_stream=[])

            def __exit__(self, *exc):
                return False
        return Manager()
    count_tokens = (lambda **request: SimpleNamespace(input_tokens=count)) if count is not None else None
    return SimpleNamespace(sent=sent, messages=SimpleNamespace(create=create, stream=stream,
                                                               count_tokens=count_tokens))


def _usage(tokens, output, write=0, read=0):
    return SimpleNamespace(input_tokens=tokens, output_tokens=output, cache_creation_input_tokens=write,
                           cache_read_input_tokens=read)


REQUEST = {"model": MODEL_ID, "max_tokens": 1_000, "system": "s", "messages": [{"role": "user", "content": "hi"}]}
# claude-sonnet-4-6: $3 input, $3.75 cache write, $0.30 cache read, $15 output per million tokens. A counted
# 1,000-token request reserves (1,100 + 1,000 overhead) at $3.75 plus 1,000 reply tokens at $15.
WORST = (2_100 * 3.75 + 1_000 * 15) / 1e6


def test_the_guard_settles_replies_keeps_failed_attempts_and_refuses_what_could_pass_the_cap():
    guard = bench.SpendGuard(0.04)
    replied = bench._GuardedSdk(_sdk(_usage(100, 200, write=1_000, read=2_000)), guard)
    replied.messages.create(**REQUEST)
    cost = (100 * 3 + 200 * 15 + 1_000 * 3.75 + 2_000 * 0.30) / 1e6
    assert guard.committed == pytest.approx(cost)
    failing = _sdk(fail=True)
    with pytest.raises(TimeoutError):
        bench._GuardedSdk(failing, guard).messages.create(**REQUEST)
    assert guard.committed == pytest.approx(cost + WORST) and len(failing.sent) == 1
    # A third request's worst case would pass $0.04: refused, not sent, and nothing more committed.
    with pytest.raises(bench.SessionCapReached, match="session cost cap"):
        replied.messages.create(**REQUEST)
    assert guard.refused == 1 and guard.committed == pytest.approx(cost + WORST)


def test_a_streamed_reply_settles_when_it_is_read_and_one_without_usage_keeps_its_reservation():
    guard = bench.SpendGuard(1.0)
    with bench._GuardedSdk(_sdk(_usage(100, 200)), guard).messages.stream(**REQUEST) as stream:
        assert guard.committed == pytest.approx(WORST)
        stream.get_final_message()
    assert guard.committed == pytest.approx((100 * 3 + 200 * 15) / 1e6)
    # The zero usage the client puts on a stream that sent none is not a cost.
    guard = bench.SpendGuard(1.0)
    with bench._GuardedSdk(_sdk(_usage(0, 0)), guard).messages.stream(**REQUEST) as stream:
        stream.get_final_message()
    assert guard.committed == pytest.approx(WORST)


def test_without_a_token_count_a_request_is_bounded_by_its_bytes():
    sdk = _sdk(count=None)
    content = {name: REQUEST[name] for name in ("model", "system", "messages")}
    assert bench.input_bound(sdk.messages, REQUEST) == len(json.dumps(content).encode()) + 1_000
    assert bench.input_bound(_sdk().messages, REQUEST) == 1_100 + 1_000


def test_a_refused_request_fails_the_clients_call_once_without_a_retry():
    guard, sdk = bench.SpendGuard(0.001), _sdk(_usage(100, 200))

    def factory(**kwargs):
        client = llm_client.ClaudeLLMClient(api_key="sk-ant-test", model=MODEL_ID)
        client._client = sdk
        return client
    client = guard.wrapping(factory)()
    with pytest.raises(llm_client.UpstreamLLMError, match="session cost cap"):
        client.chat("s", [{"role": "user", "content": "hi"}], [])
    assert guard.refused == 1 and sdk.sent == [] and guard.committed == 0


def test_scoring_writes_nothing_into_the_benchmark_folder(chain):
    """No bytecode, no pytest cache, no report: the internal benchmark is read-only."""
    assert chain["benchmark_after"] == chain["benchmark_before"]


def test_the_trace_metrics_are_the_steps_own_run(chain):
    """Step 0 verifies with ``test_api``, the modify steps do not: a step's metric is not its seed's first run."""
    assert [r["metric_verification_share"] for r in chain["records"]] == [0.5, 0.0, 0.0, 0.0, 0.0]


def _seed_lost_at_step_2():
    """``modify_base`` as the runner calls it, except that step 2's base is gone (swept, as after the TTL)."""
    real, calls = runner_module.modify_base, []

    def modify_base(entry):
        calls.append(entry)
        return (None, None) if len(calls) == 2 else real(entry)
    return modify_base


def test_a_modify_step_that_ran_as_a_create_run_is_recorded_as_one_and_ends_the_chain(tmp_path_factory):
    session = _session(tmp_path_factory, "--max-usd-per-run", "0.30", "--max-usd-total", "5.50",
                       patches=[(runner_module, "modify_base", _seed_lost_at_step_2())])
    records = session["records"]
    assert [r["intent"] for r in records] == ["i00", "i01", "i02"]
    assert [r["requested_mode"] for r in records] == ["generate", "modify", "modify"]
    assert [r["mode"] for r in records] == ["generate", "modify", "generate"]
    assert records[2]["seeded"] is False and "rebuilt from scratch" in records[2]["mode_reason"]
    assert "stop: step 2 (i02) was not seeded" in session["stderr"]


def test_a_scoring_failure_keeps_the_row_and_the_chain_and_no_row_or_kept_file_holds_the_key(tmp_path_factory):
    """Step 0's scoring raises; step 1's app echoes the key in a failure message."""
    def acceptance(benchmark, workspace, intent_number):
        if intent_number == 0:
            raise RuntimeError("port in use")
        return {"tests": {"test_echo": {"status": "failed", "reason": f"server said {SECRET}"}}}

    session = _session(tmp_path_factory, "--max-usd-per-run", "0.58", "--max-usd-total", "0.60",
                       patches=[(bench, "acceptance", acceptance)])
    records = session["records"]
    assert [r["intent"] for r in records] == ["i00", "i01"]
    assert records[0]["acceptance_error"] == "scoring failed: RuntimeError: port in use"
    assert records[0]["acceptance"] == {} and bench.Path(records[0]["workspace"]).is_dir()
    assert records[1]["acceptance"]["test_echo"]["reason"] == "server said [REDACTED]"
    assert SECRET not in session["out_file"].read_text(encoding="utf-8")
    assert not [p for p in session["kept"].rglob("*") if p.is_file() and SECRET.encode() in p.read_bytes()]


def test_a_run_interrupted_while_it_is_scored_still_writes_its_row(tmp_path_factory):
    def acceptance(benchmark, workspace, intent_number):
        raise KeyboardInterrupt

    session = _session(tmp_path_factory, "--max-usd-per-run", "0.30", "--max-usd-total", "5.50",
                       patches=[(bench, "acceptance", acceptance)], interrupted=True)
    [record] = session["records"]
    assert record["intent"] == "i00" and record["cost_usd"] > 0 and record["outcome"] == "completed"


def test_a_missing_key_starts_nothing(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    factory = Scripted()
    code, _, err = run_main(["--live", "--benchmark", str(stand_in_benchmark(tmp_path))], factory)
    assert code == 2 and "ANTHROPIC_API_KEY is not set" in err and factory.keys == []


def test_the_shared_helpers_are_the_shelf_benchmarks():
    """The cost basis, stamp and trace counters are the Shelf benchmark's own, not copies."""
    assert bench.cost_of is benchmark_shelf.cost_of and bench.trace_counts is benchmark_shelf.trace_counts


def test_a_junit_report_reads_as_passed_failed_and_not_run():
    report = """<testsuites><testsuite>
      <testcase classname="t" name="test_ok"/>
      <testcase classname="t" name="test_bad"><failure message="assert 1 == 2"/></testcase>
      <testcase classname="t" name="test_setup"><error message="fixture company failed"/></testcase>
      <testcase classname="t" name="test_ui"><skipped message="not run: it needs the frontend"/></testcase>
      <testcase classname="t" name="test_later"><skipped message="intent 7 not played yet"/></testcase>
    </testsuite></testsuites>"""
    assert bench.junit_results(report) == {
        "test_ok": {"status": "passed"}, "test_bad": {"status": "failed", "reason": "assert 1 == 2"},
        "test_setup": {"status": "failed", "reason": "fixture company failed"},
        "test_ui": {"status": "not-run", "reason": "it needs the frontend"}}
