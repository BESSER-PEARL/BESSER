"""A run's recipe says what kind of run it was, and its log says when it started and ended.

A shared output folder could not say whether its run edited a previous result
or rebuilt from scratch because that result had expired, which key tier ran
it, or what stopped it; and the worker logged no line when a run started or
ended, so a user's runs could only be found from their download URLs.
"""
import asyncio
import hashlib
import json
import logging
import os
import re
import time
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from besser.spec_driven_agent.state import agent_trace
from besser.spec_driven_agent.validation.issues import ValidationIssue
from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_record
from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    SmartGenerationRunner,
    SmartRunEntry,
)
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven import test_modify_seed as seed
from tests.utilities.web_modeling_editor.backend.spec_driven.test_modify_seed import (
    _build_request, _make_base_dir, _parse,
)

KEY = "sk-ant-test-NEVER-LEAK-1234567890"
REQUEST = "Add a dark theme"


class _Orchestrator(seed._StubOrchestrator):
    """Counts its own work like the real one, and writes the recipe a run writes."""

    stop_reason = "completed"
    runtime_cap = 60

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.max_turns = kwargs.get("max_turns")
        self.max_runtime_seconds = type(self).runtime_cap
        self._phase2_stop_reason = type(self).stop_reason
        self._phase2_exited_cleanly = type(self).stop_reason == "completed"

    def _finish(self, method):
        time.sleep(0.05)  # past a time limit of a few milliseconds, at any clock resolution
        self.phase3_started_at = time.monotonic()
        out = super()._finish(method)
        self.total_turns = 4
        self._generator_used = "generate_fastapi_backend"
        self.target = SimpleNamespace(kind="backend")
        self.tool_calls_log = [{"tool": "write_file", "input": {"path": "a.py"}},
                               {"tool": "modify_file", "input": {"path": "b.py"}},
                               {"tool": "modify_file", "input": {"path": "a.py"}}]
        recipe_path = os.path.join(out, ".besser_recipe.json")
        recipe = json.load(open(recipe_path, encoding="utf-8")) if os.path.isfile(recipe_path) else {}
        recipe.update({"instructions": REQUEST, "llm_model": "claude-sonnet-4-5"})
        with open(recipe_path, "w", encoding="utf-8") as fh:
            json.dump(recipe, fh)
        return out


class _Usage(seed._FakeUsage):
    input_tokens, output_tokens, cache_creation_tokens, cache_read_tokens = 1200, 340, 5000, 42000

    def summary(self):
        return {"estimated_cost_usd": round(self.estimated_cost, 4), "model": "claude-sonnet-4-5"}


class _Client(seed._FakeClient):
    model = "claude-sonnet-4-5"

    def __init__(self):
        self.usage = _Usage()


@pytest.fixture(autouse=True)
def _clean():
    seed._CALLS.clear()
    asyncio.run(seed._clear_registry())
    _Orchestrator.stop_reason, _Orchestrator.runtime_cap = "completed", 60
    yield
    asyncio.run(seed._clear_registry())


@pytest.fixture
def orchestrator(monkeypatch):
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _Orchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _Client())


def _run(runner):
    frames = asyncio.run(seed._collect_frames(runner))
    parsed = [_parse(frame) for frame in frames]
    assert parsed[-1]["event"] == "done", parsed[-1]
    return parsed[-1]["recipe"]["run"]


def test_a_generate_run_records_a_fresh_project(orchestrator):
    run = _run(SmartGenerationRunner(_build_request(), runtime=current_runtime()))

    assert (run["mode"], run["mode_reason"], run["base_run_id"]) == ("generate", "fresh project", None)
    assert run["key_tier"] == "own key" and run["models"] == ["anthropic/claude-sonnet-4-5"]
    assert (run["target"], run["target_decided_by"], run["generator"]) == ("backend", "not decided",
                                                                           "generate_fastapi_backend")
    assert run["stopped_by"] == "finished" and run["outcome"] == "completed"
    assert run["counts"] == {"turns": 4, "tool_calls": 3, "files_written": 1, "files_edited": 1, "blockers": 0,
                             "not_confirmed": 0}
    assert run["limits"]["time_seconds"] == 60 and run["request_chars"] == len(REQUEST)
    assert run["estimated_cost_usd"] == 0.01 and run["besser_version"]


def test_the_section_counts_the_delivered_lines_by_author(orchestrator):
    run = _run(SmartGenerationRunner(_build_request(), runtime=current_runtime()))

    lines = run["lines"]
    assert list(lines) == ["total", "generator", "ai", "human", "unknown", "package_manager", "ai_external",
                           "ai_this_run"]
    assert lines["total"] > 0
    assert lines["total"] == sum(lines[kind] for kind in list(lines)[1:-1])
    assert 0 < lines["ai_this_run"] <= lines["ai"]


def test_a_modify_run_records_the_edited_base(tmp_path, orchestrator):
    base_dir, base_id = _make_base_dir(tmp_path), "a" * 32
    asyncio.run(current_runtime().registry.put(base_id, SmartRunEntry(
        file_path=os.path.join(base_dir, "app", "main.py"), file_name="main.py", is_zip=False,
        temp_dir=base_dir, created_at=time.time())))

    run = _run(SmartGenerationRunner(_build_request(mode="modify", base_run_id=base_id),
                                     runtime=current_runtime(), base_run_id=base_id, mode="modify"))

    assert (run["mode"], run["mode_reason"], run["base_run_id"]) == ("modify", "edit of a previous result",
                                                                     run_record.public_run_id(base_id))


def test_an_expired_base_records_the_rebuild_and_the_warning(orchestrator):
    missing = "f" * 32
    run = _run(SmartGenerationRunner(_build_request(mode="modify", base_run_id=missing),
                                     runtime=current_runtime(), base_run_id=missing, mode="modify"))

    assert run["mode"] == "generate"
    assert run["mode_reason"] == "previous result expired, rebuilt from scratch"
    assert run["base_run_id"] == run_record.public_run_id(missing)
    assert any("expired" in warning for warning in run["warnings"])


def test_a_run_past_its_time_limit_records_what_stopped_it(orchestrator):
    _Orchestrator.runtime_cap = 0.01
    run = _run(SmartGenerationRunner(_build_request(), runtime=current_runtime()))

    assert run["stopped_by"] == "time limit" and run["outcome"] == "budget_stop"
    assert run["stop_message"] == "The run reached its time limit and was stopped before it finished."


def test_a_cancelled_run_that_left_output_records_the_cancel(orchestrator):
    _Orchestrator.stop_reason = "cancelled"
    run = _run(SmartGenerationRunner(_build_request(), runtime=current_runtime()))

    assert run["stopped_by"] == "cancelled" and run["outcome"] == "cancelled"
    assert run["stop_message"] == "The run was cancelled before it finished."


def test_a_handoff_that_validation_did_not_complete_is_never_plain_completed(orchestrator):
    """Phase 3 promotes a handoff to "completed" only with no checklist item left open,
    so one still recorded as handed off left work undone."""
    _Orchestrator.stop_reason = "validation_required"
    run = _run(SmartGenerationRunner(_build_request(), runtime=current_runtime()))

    assert run["stopped_by"] == "handed off to validation"
    assert run["outcome"] == "completed_unverified"


def test_repeated_output_truncation_is_not_a_provider_error(orchestrator):
    _Orchestrator.stop_reason = "output_limit"
    run = _run(SmartGenerationRunner(_build_request(), runtime=current_runtime()))

    assert run["stopped_by"] == "output limit" and run["outcome"] != "failed"
    assert "output limit" in run["stop_message"]


class _BlockedOrchestrator(_Orchestrator):
    """Leaves two unresolved findings behind."""

    cancel = None
    severity, prefix = "blocker", "runtime: route"
    # Whether Phase 3 saw the cancel and stopped, or had already finished when it came.
    interrupted = True

    def _finish(self, method):
        out = super()._finish(method)
        cls = type(self)
        self._validation_issues = [ValidationIssue(cls.severity, f"{cls.prefix} {n} fails") for n in (1, 2)]
        self._phase3_interrupted = cls.interrupted
        if type(self).cancel is not None:
            type(self).cancel.set()  # the cancel arrives after Phase 2 ended cleanly
        return out


def test_a_run_cut_short_logs_and_records_its_real_blocker_count(monkeypatch, caplog):
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _BlockedOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _Client())
    _BlockedOrchestrator.stop_reason, _BlockedOrchestrator.cancel = "max_turns", None
    caplog.set_level(logging.INFO, logger=run_record.run_log.name)

    run = _run(SmartGenerationRunner(_build_request(), runtime=current_runtime()))

    assert (run["outcome"], run["counts"]["blockers"]) == ("budget_stop", 2)
    end = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("spec-driven run end"))
    assert " blockers=2 " in end


@pytest.mark.parametrize("interrupted", [True, False])
def test_a_cancel_after_a_clean_phase_2_is_incomplete_only_when_it_cut_validation(monkeypatch, interrupted):
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _BlockedOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _Client())
    _BlockedOrchestrator.stop_reason, _BlockedOrchestrator.cancel = "completed", asyncio.Event()
    monkeypatch.setattr(_BlockedOrchestrator, "interrupted", interrupted)
    # Checks that could not run: alone they leave a finished run complete.
    monkeypatch.setattr(_BlockedOrchestrator, "severity", "warning")
    monkeypatch.setattr(_BlockedOrchestrator, "prefix", "validation unverified: the boot check")
    try:
        runner = SmartGenerationRunner(_build_request(), runtime=current_runtime(),
                                       reserved_cancel_event=_BlockedOrchestrator.cancel)
        done = _parse(asyncio.run(seed._collect_frames(runner))[-1])
    finally:
        _BlockedOrchestrator.cancel = None

    assert done["cancelled"] is True and done["recipe"]["run"]["outcome"] == "cancelled"
    if interrupted:
        # Cut short, not "finished with N unresolved issues".
        assert (done["incomplete"], done["blockerCount"]) == (True, 0)
        assert done["incompleteReason"] == "The run was cancelled before it finished."
    else:
        # The cancel came after the work had finished: nothing was cut. Checks that could not
        # run are not confirmed, not blockers; the legacy blockerCount of a finished run shows them.
        assert (done["incomplete"], done["blockerCount"], done["incompleteReason"]) == (False, 2, None)
        assert done["notConfirmedCount"] == 2
        assert done["recipe"]["run"]["counts"] == {**done["recipe"]["run"]["counts"], "blockers": 0,
                                                   "not_confirmed": 2}


def test_a_cancel_after_a_clean_phase_2_with_defects_says_it_was_cancelled(monkeypatch):
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _BlockedOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _Client())
    _BlockedOrchestrator.stop_reason, _BlockedOrchestrator.cancel = "completed", asyncio.Event()
    try:
        runner = SmartGenerationRunner(_build_request(), runtime=current_runtime(),
                                       reserved_cancel_event=_BlockedOrchestrator.cancel)
        done = _parse(asyncio.run(seed._collect_frames(runner))[-1])
    finally:
        _BlockedOrchestrator.cancel = None

    assert (done["cancelled"], done["incomplete"], done["blockerCount"]) == (True, True, 0)
    reason = done["incompleteReason"]
    assert reason.startswith("The run was cancelled before it finished. ")
    assert "2 unresolved" in reason


def test_the_section_is_small_and_holds_no_key_path_or_request(orchestrator):
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    run = _run(runner)
    text = json.dumps(run)

    assert len(text) < 4096
    assert KEY not in text and "sk-" not in text and REQUEST not in text
    assert runner.temp_dir not in text and os.path.dirname(runner.temp_dir) not in text
    assert list(run)[:3] == ["mode", "mode_reason", "base_run_id"]


def test_a_free_run_publishes_its_route_not_the_served_model(monkeypatch, orchestrator):
    section = run_record.run_section(run_record.RunFacts(), None, provider="free",
                                     models=["vendor-x/private-model:free"], request_chars=3)
    assert section["key_tier"] == "free" and section["models"] == ["free"]


def test_the_section_says_who_pays_for_the_estimate(orchestrator):
    """teachvideo@664bc14 (free tier, $2.1872 on org credits) and rectracker@2f30c28 (own key, $0.1276)
    told the payer apart only through billed_to_user, which a sponsored run also leaves true."""
    run = _run(SmartGenerationRunner(_build_request(), runtime=current_runtime()))
    assert run["payer"] == "user" and list(run).index("payer") == list(run).index("key_tier") + 1

    def section(provider, cost):
        facts = run_record.RunFacts()
        facts.estimated_cost_usd = cost
        return run_record.run_section(facts, None, provider=provider, models=[], request_chars=1)["payer"]

    assert (section("free", 2.1872), section("sponsored", 0.5), section("local", 0.0)) == ("org", "org", "none")


def test_the_log_says_when_a_run_starts_and_ends_without_its_request(orchestrator, caplog):
    caplog.set_level(logging.INFO, logger=run_record.run_log.name)
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    _run(runner)

    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("spec-driven run ")]
    start = next(line for line in lines if line.startswith("spec-driven run start"))
    end = next(line for line in lines if line.startswith("spec-driven run end"))
    assert f"run_id={runner.run_id}" in start and "mode=generate" in start and "key_tier=own_key" in start
    assert "model=anthropic/claude-sonnet-4-5" in start
    assert f"run_id={runner.run_id}" in end and "outcome=completed" in end and "archive_written=true" in end
    assert "estimated_cost_usd=0.0100" in end and "blockers=0" in end
    assert "input_tokens=1200 output_tokens=340 cache_creation_tokens=5000 cache_read_tokens=42000" in end
    assert re.search(r"lines_total=[1-9]\d* lines_generator=\d+ lines_ai=[1-9]\d* lines_human=0 lines_unknown=\d+ "
                     r"lines_package_manager=\d+ lines_ai_external=0 lines_ai_this_run=[1-9]\d* ", end), end
    for line in (start, end):
        assert REQUEST not in line and KEY not in line


_HOST = "llm.gateway.example-corp.internal"
_LEAKY = (f"Error code: 404 - model not found at https://{_HOST}/v1/chat/completions org-Zx9Q81 "
          "while reading /srv/runs/besser_llm_0f/backend/main.py")


class _FailingModify(_Orchestrator):
    """The provider fails after files exist: the recipe on disk is still the seeded base's."""

    def modify(self, instructions):
        self.client.usage.estimated_cost = 0.07
        self.total_turns, self.tool_calls_log = 2, [{"tool": "write_file", "input": {"path": "new.py"}}]
        with open(os.path.join(self.output_dir, "NEW.md"), "w", encoding="utf-8") as fh:
            fh.write("x\n")
        raise RuntimeError(_LEAKY)


def _base_with_recipe(tmp_path):
    base_dir, base_id = _make_base_dir(tmp_path), "b" * 32
    recipe_path = os.path.join(base_dir, ".besser_recipe.json")
    recipe = json.load(open(recipe_path, encoding="utf-8"))
    recipe.update({"turns": 40, "tool_calls_count": 200, "usage": {"estimated_cost_usd": 2.34},
                   "tool_calls": [{"tool": "write_file", "input": {"path": f"f{i}.py"}} for i in range(30)]})
    json.dump(recipe, open(recipe_path, "w", encoding="utf-8"))
    asyncio.run(current_runtime().registry.put(base_id, SmartRunEntry(
        file_path=os.path.join(base_dir, "app", "main.py"), file_name="main.py", is_zip=False,
        temp_dir=base_dir, created_at=time.time())))
    return base_id


def test_a_modify_run_that_fails_records_its_own_facts_and_no_error_text(tmp_path, monkeypatch, orchestrator):
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _FailingModify)
    base_id = _base_with_recipe(tmp_path)
    frames = asyncio.run(seed._collect_frames(SmartGenerationRunner(
        _build_request(mode="modify", base_run_id=base_id), runtime=current_runtime(),
        base_run_id=base_id, mode="modify")))
    recipe = _parse(frames[-1])["recipe"]
    run = recipe["run"]

    assert (run["stopped_by"], run["outcome"]) == ("provider error", "failed")
    assert run["counts"]["turns"] == 2 and run["counts"]["tool_calls"] == 1 and run["counts"]["files_written"] == 1
    assert run["estimated_cost_usd"] == recipe["usage"]["estimated_cost_usd"] == 0.07
    text = json.dumps(run)
    # The error's own words, not a bare "404": a random run id or hash can contain those digits.
    for leaked in (_HOST, "org-Zx9Q81", "/srv/runs", "Error code: 404", "model not found"):
        assert leaked not in text, leaked
    # The status code on its own, not the digits inside a hex run id or hash (a random
    # run id holds "404" about once in 140 runs) nor inside a number such as 0.404.
    assert not re.search(r"(?<![0-9a-f.])404(?![0-9a-f])", text), text
    assert run["stop_message"] == "The model provider failed, so the output may be incomplete."


def test_a_run_that_fails_before_any_recipe_still_logs_its_end(monkeypatch, caplog):
    class _Crashing(_Orchestrator):
        def run(self, instructions):
            raise RuntimeError("provider down")

    caplog.set_level(logging.INFO, logger=run_record.run_log.name)
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _Crashing)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _Client())
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    asyncio.run(seed._collect_frames(runner))

    ends = [r.getMessage() for r in caplog.records if r.getMessage().startswith("spec-driven run end")]
    assert len(ends) == 1 and f"run_id={runner.run_id}" in ends[0] and "outcome=failed" in ends[0]
    assert "archive_written=false" in ends[0]


def test_validation_is_timed_from_where_it_starts():
    facts = run_record.RunFacts()
    facts.phase_started = {"customize": 100.0, "validate": 160.0}  # Phase 3 reported 60 s after it began
    orchestrator = SimpleNamespace(phase3_started_at=130.0)
    section = run_record.run_section(facts, orchestrator, provider="openai", models=[], request_chars=1)
    assert section["phase_seconds"]["customise"] == 30.0


def test_the_run_log_has_its_own_handler_once_the_backend_enables_it():
    """The backend sets up no handler for the package's loggers, so an INFO record on them is
    written nowhere; the run log gets one of its own at startup, and only one."""
    import io

    package_log = logging.getLogger("besser")
    before = (list(run_record.run_log.handlers), run_record.run_log.level, list(package_log.handlers))
    try:
        run_record.enable_run_log()
        run_record.enable_run_log()
        [handler] = [h for h in run_record.run_log.handlers if getattr(h, "is_run_log", False)]
        handler.setStream(written := io.StringIO())
        run_record.run_log.info("spec-driven run start run_id=abc")
        assert written.getvalue().splitlines() == ["INFO:     spec-driven run start run_id=abc"]
    finally:
        run_record.run_log.handlers[:], run_record.run_log.level, package_log.handlers[:] = before


def test_the_backend_enables_the_run_log_at_startup():
    import inspect

    from besser.utilities.web_modeling_editor.backend import backend

    assert "enable_run_log()" in inspect.getsource(backend.lifespan)


# ---- Each run's own record: identity, wall-clock times and the per-run ledger ----

def _trace(workspace, run_id):
    path = os.path.join(workspace, agent_trace.TRACE_DIRNAME, f"{run_id}.json")
    return json.load(open(path, encoding="utf-8"))["metadata"][agent_trace.METADATA_KEY]


def test_the_section_names_its_run_and_when_it_ran(orchestrator):
    """rectracker 5a070bc..4f22b98: 8 commits pushed at 14:44-14:47 UTC for runs that ended
    12:37-14:32 UTC; the section had a duration but no start, no end and no run id."""
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    run = _run(runner)

    started, ended = (datetime.fromisoformat(run[key]) for key in ("started_at", "ended_at"))
    assert run["run_id"] == runner.public_run_id and run["seed_source"] is None
    assert started.utcoffset() == ended.utcoffset() == timedelta(0) and started <= ended
    assert run["request_sha256"] == "sha256:" + hashlib.sha256(REQUEST.encode("utf-8")).hexdigest()


def test_each_run_keeps_its_cost_tokens_and_models_in_its_own_trace_record(orchestrator):
    """quizapplication@8a840f4 folds runs d227c631, a9fcc47f and 553d63f2 into one push, and its
    recipe holds one cost (0.1993): the other runs' spend was overwritten."""
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    frames = asyncio.run(seed._collect_frames(runner))
    recipe = _parse(frames[-1])["recipe"]

    ledger = _trace(runner.temp_dir, runner.public_run_id)
    assert ledger["run"] == recipe["run"] and ledger["usage"] == recipe["usage"]
    assert ledger["run"]["estimated_cost_usd"] == 0.01 and ledger["run"]["models"] == ["anthropic/claude-sonnet-4-5"]


def test_a_modify_run_records_its_seed_and_leaves_the_base_runs_record_as_it_was(tmp_path, orchestrator):
    """quizapplication@989fde5 names base run 4660bea2, which no history entry or trace explains."""
    base_dir, base_id = _make_base_dir(tmp_path), "a" * 32
    base_record = {"timestamp": "2026-11-20T12:00:00+00:00",
                   "metadata": {agent_trace.METADATA_KEY: {"run_id": base_id, "run": {"estimated_cost_usd": 0.2}}}}
    os.makedirs(os.path.join(base_dir, agent_trace.TRACE_DIRNAME))
    with open(os.path.join(base_dir, agent_trace.TRACE_DIRNAME, f"{base_id}.json"), "w", encoding="utf-8") as fh:
        json.dump(base_record, fh)
    asyncio.run(current_runtime().registry.put(base_id, SmartRunEntry(
        file_path=os.path.join(base_dir, "app", "main.py"), file_name="main.py", is_zip=False,
        temp_dir=base_dir, created_at=time.time())))
    runner = SmartGenerationRunner(_build_request(mode="modify", base_run_id=base_id),
                                   runtime=current_runtime(), base_run_id=base_id, mode="modify")
    run = _run(runner)

    assert run["seed_source"] == {"kind": "workspace", "run_id": run_record.public_run_id(base_id), "commit_sha": None}
    trace_dir = os.path.join(runner.temp_dir, agent_trace.TRACE_DIRNAME)
    assert json.load(open(os.path.join(trace_dir, f"{base_id}.json"), encoding="utf-8")) == base_record
    index = json.load(open(os.path.join(trace_dir, agent_trace.TRACE_INDEX_FILENAME), encoding="utf-8"))
    assert [entry["run_id"] for entry in index] == [base_id, runner.public_run_id]


def test_a_run_seeded_from_a_github_import_names_the_commit(tmp_path, orchestrator):
    """A GitHub import mints a run id that has no trace and no spend (github_sync._import_repo_as_run)."""
    base_dir, base_id, sha = _make_base_dir(tmp_path), "c" * 32, "d" * 40
    with open(os.path.join(base_dir, runner_module.GITHUB_SOURCE_FILENAME), "w", encoding="utf-8") as fh:
        json.dump({"owner": "me", "repo": "app", "commitSha": sha, "paths": {}}, fh)
    asyncio.run(current_runtime().registry.put(base_id, SmartRunEntry(
        file_path=os.path.join(base_dir, runner_module.GITHUB_SOURCE_FILENAME),
        file_name=runner_module.GITHUB_SOURCE_FILENAME, is_zip=False, temp_dir=base_dir, created_at=time.time())))
    run = _run(SmartGenerationRunner(_build_request(mode="modify", base_run_id=base_id),
                                     runtime=current_runtime(), base_run_id=base_id, mode="modify"))

    assert run["seed_source"] == {"kind": "github", "run_id": run_record.public_run_id(base_id), "commit_sha": sha}


def test_a_failed_run_says_its_recipe_was_written_by_the_base_run(tmp_path, monkeypatch, orchestrator):
    """runner._package_result ships the base's recipe when this run failed before writing its own:
    instructions and history are the base's, the run section is this run's."""
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _FailingModify)
    base_id = _base_with_recipe(tmp_path)
    base_dir = asyncio.run(current_runtime().registry.get(base_id)).temp_dir
    recipe_path = os.path.join(base_dir, ".besser_recipe.json")
    recipe = json.load(open(recipe_path, encoding="utf-8"))
    recipe["history"] = [{"instructions": "build it", "mode": "create", "run_id": base_id}]
    json.dump(recipe, open(recipe_path, "w", encoding="utf-8"))
    runner = SmartGenerationRunner(_build_request(mode="modify", base_run_id=base_id), runtime=current_runtime(),
                                   base_run_id=base_id, mode="modify")
    recipe = _parse(asyncio.run(seed._collect_frames(runner))[-1])["recipe"]

    assert recipe["record_run_id"] == base_id and recipe["run"]["run_id"] == runner.public_run_id


# ---- Authorship: status, anchor, churn and named authors ----

def _modify_from(tmp_path, base_dir, base_id="a" * 32):
    asyncio.run(current_runtime().registry.put(base_id, SmartRunEntry(
        file_path=os.path.join(base_dir, "app", "main.py"), file_name="main.py", is_zip=False,
        temp_dir=base_dir, created_at=time.time())))
    runner = SmartGenerationRunner(_build_request(mode="modify", base_run_id=base_id),
                                   runtime=current_runtime(), base_run_id=base_id, mode="modify")
    return runner, _run(runner)


def test_the_section_says_how_attribution_went(tmp_path, orchestrator, monkeypatch):
    """runner._package_result discarded the state when attribution failed, and a seed with no or an
    untrusted state reset every line to unknown: no field said so, or why."""
    run = _run(SmartGenerationRunner(_build_request(), runtime=current_runtime()))
    assert run["attribution"] == {"status": "ok", "reason": None, "previous_state_run_id": None}

    _, run = _modify_from(tmp_path, _make_base_dir(tmp_path))       # a base with no state
    assert run["attribution"]["status"] == "reset_unknown"
    assert run["attribution"]["reason"] == "the seed has no attribution state"

    failed_base = _make_base_dir(tmp_path / "failed")
    recipe_path = os.path.join(failed_base, ".besser_recipe.json")
    recipe = json.load(open(recipe_path, encoding="utf-8"))
    recipe["run"] = {"run_id": "b" * 32, "attribution": {"status": "failed", "reason": "x"}}
    with open(recipe_path, "w", encoding="utf-8") as fh:
        json.dump(recipe, fh)
    _, run = _modify_from(tmp_path, failed_base, "b" * 32)
    assert run["attribution"] == {"status": "reset_unknown", "reason": "the base run's attribution failed",
                                  "previous_state_run_id": "b" * 32}

    def boom(*_args, **_kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(agent_trace, "reconcile_workspace", boom)
    run = _run(SmartGenerationRunner(_build_request(), runtime=current_runtime()))
    assert run["attribution"]["status"] == "failed" and run["lines"] is None
    assert run["attribution"]["reason"] == "attributing the run's lines failed"


def test_the_delivered_state_names_its_run_and_file_hashes(orchestrator):
    """rectracker@9fd6ba6: .besser_attribution.json held no run id and no file hash to tell which tree it described."""
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    _run(runner)
    with open(os.path.join(runner.temp_dir, agent_trace.ATTRIBUTION_FILENAME), encoding="utf-8") as fh:
        state = json.load(fh)
    assert state["run_id"] == runner.public_run_id and state["base_commit_sha"] is None
    with open(os.path.join(runner.temp_dir, "NEW.md"), "rb") as fh:
        assert state["files_sha256"]["NEW.md"] == hashlib.sha256(fh.read()).hexdigest()


def test_each_run_records_its_churn_and_bytes_by_author(tmp_path, orchestrator):
    """A run's trace held only the surviving lines per author, so what it rewrote or deleted was lost."""
    base_dir = _make_base_dir(tmp_path)
    agent_trace.record_generated_files(base_dir, ["app/main.py"], "backend")
    runner, _ = _modify_from(tmp_path, base_dir)
    meta = _trace(runner.temp_dir, runner.public_run_id)
    assert meta["churn"]["files_added"] == 1 and meta["churn"]["added"]["ai"] == 1
    assert meta["churn"]["removed_from"]["generator"] == 0 and meta["churn"]["files_deleted"] == 0
    assert meta["bytes"]["generator"] == len("print('base app')\n") and meta["files"]["generator"] == 1


def test_lines_changed_in_a_named_commit_since_the_last_run_go_to_its_author(tmp_path, orchestrator):
    """The import fetched commits_since_run (sha, author) for the recap only; the seed credited
    every changed line to one anonymous {kind: human}."""
    base_dir = _make_base_dir(tmp_path)
    agent_trace.record_generated_files(base_dir, ["app/main.py"], "backend")
    with open(os.path.join(base_dir, "app", "main.py"), "a", encoding="utf-8") as fh:
        fh.write("print('by hand')\n")
    recipe_path = os.path.join(base_dir, ".besser_recipe.json")
    recipe = json.load(open(recipe_path, encoding="utf-8"))
    recipe["commits_since_run"] = [{"sha": "1" * 40, "message": "tweak", "author": "Ana",
                                    "committed_at": "2026-11-01T10:00:00Z",
                                    "contributor": {"kind": "human", "login": "ana"}, "files": ["app/main.py"]}]
    with open(recipe_path, "w", encoding="utf-8") as fh:
        json.dump(recipe, fh)
    runner, _ = _modify_from(tmp_path, base_dir)
    state = agent_trace.AttributionState.load(runner.temp_dir)
    owners = [state.contributors[i] for i in state.files["app/main.py"][1]]
    assert owners[1] == {"kind": "human", "login": "ana", "commit_sha": "1" * 40,
                         "committed_at": "2026-11-01T10:00:00Z"}


# ---- A run that changed nothing ----

def test_a_run_that_left_every_file_as_seeded_is_recorded_as_no_change(tmp_path, orchestrator):
    """rectracker@2f30c28 and @4695c47: counts files_written 0 and files_edited 0, outcome "completed",
    and BESSER_GENERATION.md "Verification: 3 checked and working" for a run that changed nothing."""
    base_dir = _make_base_dir(tmp_path)
    with open(os.path.join(base_dir, "NEW.md"), "w", encoding="utf-8") as fh:
        fh.write("# added by stub\n")  # what the stub writes: the run leaves it as it was
    runner, run = _modify_from(tmp_path, base_dir)

    assert run["changed_files"] == 0
    assert run["outcome"] == "no_change"
    assert run["stop_message"].startswith("The run changed no file")
    with open(os.path.join(runner.temp_dir, "BESSER_GENERATION.md"), encoding="utf-8") as fh:
        summary = fh.read()
    assert "- Changed: nothing" in summary


def test_a_run_that_changed_a_file_counts_it_from_the_attribution(tmp_path, orchestrator):
    """The tool log counted 1 written and 1 edited file here, of which only NEW.md exists: the count of
    changed files comes from the seed's state and the delivered tree, not from tool calls."""
    _, run = _modify_from(tmp_path, _make_base_dir(tmp_path))

    assert run["changed_files"] == 1
    assert run["outcome"] == "completed"


@pytest.mark.parametrize("logo_bytes, logo_entry, changed", [
    (b"\x89PNG\x00new", {"source": "llm"}, True),
    (None, {"source": "llm"}, True),                    # the run deleted it
    (b"\x89PNG\x00old", {"source": "llm", "seeded": True}, False),
    # A modify run replays the seed's generator files into the recipe without ``seeded``, written or not
    # (e.g. the React generator's agent_back.png): the untouched file is not a change.
    (b"\x89PNG\x00old", {"source": "generator"}, False),
])
def test_a_run_that_only_changed_a_binary_file_changed_a_file(tmp_path, orchestrator, monkeypatch,
                                                              logo_bytes, logo_entry, changed):
    """Review of #858: a binary or over-size file has no lines to diff, so a modify run that only
    rewrote one was recorded as no_change and BESSER_GENERATION.md said "Changed: nothing"; counting
    it by its recipe source instead made a run that changed nothing completed."""
    base_dir = _make_base_dir(tmp_path)
    with open(os.path.join(base_dir, "NEW.md"), "w", encoding="utf-8") as fh:
        fh.write("# added by stub\n")
    with open(os.path.join(base_dir, "logo.png"), "wb") as fh:
        fh.write(b"\x89PNG\x00old")

    class _TouchesTheLogo(_Orchestrator):
        def _finish(self, method):
            out = super()._finish(method)
            if logo_bytes is None:
                os.remove(os.path.join(out, "logo.png"))
            else:
                with open(os.path.join(out, "logo.png"), "wb") as fh:
                    fh.write(logo_bytes)
            recipe_path = os.path.join(out, ".besser_recipe.json")
            recipe = json.load(open(recipe_path, encoding="utf-8"))
            recipe["output_files"] = [{"path": "NEW.md", "source": "llm", "seeded": True},
                                      {"path": "logo.png", **logo_entry}]
            with open(recipe_path, "w", encoding="utf-8") as fh:
                json.dump(recipe, fh)
            return out

    monkeypatch.setattr(runner_module, "LLMOrchestrator", _TouchesTheLogo)
    runner, run = _modify_from(tmp_path, base_dir)

    assert run["changed_files"] == (1 if changed else 0)
    assert run["outcome"] == ("completed" if changed else "no_change")
    with open(os.path.join(runner.temp_dir, "BESSER_GENERATION.md"), encoding="utf-8") as fh:
        assert ("- Changed: nothing" in fh.read()) is not changed


def test_a_file_that_ends_the_run_as_it_started_is_not_listed_as_changed(tmp_path, orchestrator, monkeypatch):
    """BESSER rewrote a README the agent had edited back to the seed's text, and the done event still
    listed it among the files the run changed."""
    class _EditsAndRestores(_Orchestrator):
        def _finish(self, method):
            out = super()._finish(method)
            recipe_path = os.path.join(out, ".besser_recipe.json")
            recipe = json.load(open(recipe_path, encoding="utf-8"))
            recipe["tool_calls"] = [{"tool": "modify_file", "input": {"path": "app/main.py"}},
                                    {"tool": "write_file", "input": {"path": "NEW.md"}}]
            with open(recipe_path, "w", encoding="utf-8") as fh:
                json.dump(recipe, fh)
            return out

    monkeypatch.setattr(runner_module, "LLMOrchestrator", _EditsAndRestores)
    base_id = "a" * 32
    base_dir = _make_base_dir(tmp_path)
    asyncio.run(current_runtime().registry.put(base_id, SmartRunEntry(
        file_path=os.path.join(base_dir, "app", "main.py"), file_name="main.py", is_zip=False,
        temp_dir=base_dir, created_at=time.time())))
    runner = SmartGenerationRunner(_build_request(mode="modify", base_run_id=base_id),
                                   runtime=current_runtime(), base_run_id=base_id, mode="modify")
    done = _parse(asyncio.run(seed._collect_frames(runner))[-1])

    assert done["changedFiles"] == ["NEW.md"] and done["changedFileCount"] == 1


# ---- Open items across runs ----

def test_open_items_keep_their_id_and_record_when_they_opened_and_closed():
    """runner._capped and _SUMMARY_ITEMS_PER_STATE rebuilt every run's lists from its own recipe:
    whether a blocker was fixed, carried over or dropped could not be told from the repo."""
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.sse_events import VerificationItem

    def item(kind, what):
        return VerificationItem(kind=kind, what=what)

    r1, r2 = "1" * 32, "2" * 32
    first = runner_module.open_items_ledger(
        {"shippedUnenforced": [item("requirement", "Six cards"), item("requirement", "Pie chart")],
         "notVerified": [item("check", "runtime behaviour of the delivered app")]}, [], r1)
    assert [(i["state"], i["first_seen_run"], i["last_seen_run"]) for i in first] == [("not_met", r1, r1)] * 2 + [
        ("not_confirmed", r1, r1)]
    assert len({i["id"] for i in first}) == 3

    second = runner_module.open_items_ledger(
        {"shippedUnenforced": [item("requirement", "Six cards")],
         "failed": [item("api_workflow", "Test workflow 'orders'")]}, first, r2)
    by_what = {i["what"]: i for i in second}
    assert by_what["Six cards"]["id"] == first[0]["id"]
    assert (by_what["Six cards"]["first_seen_run"], by_what["Six cards"]["last_seen_run"]) == (r1, r2)
    assert by_what["Test workflow 'orders'"]["state"] == "failed"
    assert (by_what["Pie chart"]["state"], by_what["Pie chart"]["closed_in_run"]) == ("closed", r2)
    assert by_what["Pie chart"]["last_seen_run"] == r1

    third = runner_module.open_items_ledger({"shippedUnenforced": [item("requirement", "Pie chart")]}, second, "3" * 32)
    reopened = next(i for i in third if i["what"] == "Pie chart")
    assert reopened["state"] == "not_met" and "closed_in_run" not in reopened and reopened["first_seen_run"] == r1


def test_an_open_item_whose_checklist_item_this_run_dropped_is_dropped_not_closed():
    """An edit dropped the seeded item of an open rule as out of scope; the ledger recorded it as
    closed in that run, although nothing was done or checked."""
    task = "Report the modeled rule 'lines_at_least_1' of Order - OCL: context Order inv lines_at_least_1"
    seed = [{"id": "oi-0123456789ab", "kind": "check", "state": "not_confirmed",
             "what": f"A planned change could not be confirmed as done: {task} (the agent marked it done)",
             "first_seen_run": "1" * 32, "last_seen_run": "1" * 32},
            {"id": "oi-ba9876543210", "kind": "requirement", "state": "not_met", "what": "Orders can be exported",
             "first_seen_run": "1" * 32, "last_seen_run": "1" * 32}]
    dropped = [{"id": 1, "text": task + ". Never refuse creating an Order.", "reason": "Out of scope for this edit."}]

    ledger = {entry["id"]: entry for entry in runner_module.open_items_ledger({}, seed, "2" * 32, dropped)}

    assert ledger["oi-0123456789ab"]["state"] == "dropped"
    assert ledger["oi-0123456789ab"]["reason"] == "Out of scope for this edit."
    assert "closed_in_run" not in ledger["oi-0123456789ab"]
    assert (ledger["oi-ba9876543210"]["state"], ledger["oi-ba9876543210"]["closed_in_run"]) == ("closed", "2" * 32)
    again = {entry["id"]: entry for entry in runner_module.open_items_ledger({}, list(ledger.values()), "3" * 32)}
    assert again["oi-0123456789ab"]["state"] == "dropped" and again["oi-0123456789ab"]["reason"]


def test_a_modify_run_carries_the_open_items_of_its_seed(tmp_path, orchestrator):
    base_dir = _make_base_dir(tmp_path)
    recipe_path = os.path.join(base_dir, ".besser_recipe.json")
    recipe = json.load(open(recipe_path, encoding="utf-8"))
    recipe["open_items"] = [{"id": "oi-0123456789ab", "kind": "requirement", "state": "not_met",
                             "what": "Six cards", "first_seen_run": "1" * 32, "last_seen_run": "1" * 32}]
    with open(recipe_path, "w", encoding="utf-8") as fh:
        json.dump(recipe, fh)
    runner, _ = _modify_from(tmp_path, base_dir)

    with open(os.path.join(runner.temp_dir, ".besser_recipe.json"), encoding="utf-8") as fh:
        [carried] = json.load(fh)["open_items"]
    assert carried["id"] == "oi-0123456789ab"
    assert (carried["state"], carried["closed_in_run"]) == ("closed", runner.public_run_id)


def test_a_cancelled_edit_leaves_the_requirements_and_open_items_of_its_seed_as_they_were(tmp_path, orchestrator):
    """A cancelled edit recorded an empty requirement ledger and closed every open item of its seed
    unchecked, so the next edit started from nothing and reported its own two requirements only."""
    base_dir = _make_base_dir(tmp_path)
    recipe_path = os.path.join(base_dir, ".besser_recipe.json")
    recipe = json.load(open(recipe_path, encoding="utf-8"))
    requirements = [{"id": 1, "text": "Orders list their items", "kind": "data", "status": "missing"}]
    open_items = [{"id": "oi-0123456789ab", "kind": "requirement", "state": "not_met",
                   "what": "Orders list their items", "first_seen_run": "1" * 32, "last_seen_run": "1" * 32}]
    recipe.update({"instructions": "build the shop", "requirements": requirements, "open_items": open_items})
    with open(recipe_path, "w", encoding="utf-8") as fh:
        json.dump(recipe, fh)
    _Orchestrator.stop_reason = "cancelled"
    runner, run = _modify_from(tmp_path, base_dir)
    assert run["outcome"] == "cancelled"

    with open(os.path.join(runner.temp_dir, ".besser_recipe.json"), encoding="utf-8") as fh:
        written = json.load(fh)
    assert written["open_items"] == open_items
    carried = {"instructions": "build the shop", "requirements": requirements}
    assert written[runner_module.CARRIED_REQUIREMENTS] == carried

    # A cancelled edit of a cancelled edit still carries the last ledger that was not cancelled.
    runner, _ = _modify_from(tmp_path, runner.temp_dir, "e" * 32)
    with open(os.path.join(runner.temp_dir, ".besser_recipe.json"), encoding="utf-8") as fh:
        written = json.load(fh)
    assert written[runner_module.CARRIED_REQUIREMENTS] == carried and written["open_items"] == open_items


@pytest.mark.parametrize("interrupted", [True, False])
def test_a_cancel_keeps_the_seed_ledger_only_when_it_cut_the_edit_short(tmp_path, monkeypatch, interrupted):
    """Review of a7e894b61: a cancel that landed after Phase 3 had finished every check still restored
    the seed's open items and requirements, so what the finished edit built and checked was dropped."""
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _BlockedOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _Client())
    monkeypatch.setattr(_BlockedOrchestrator, "interrupted", interrupted)
    monkeypatch.setattr(_BlockedOrchestrator, "severity", "warning")
    monkeypatch.setattr(_BlockedOrchestrator, "prefix", "validation unverified: the boot check")
    base_dir = _make_base_dir(tmp_path)
    recipe_path = os.path.join(base_dir, ".besser_recipe.json")
    recipe = json.load(open(recipe_path, encoding="utf-8"))
    open_items = [{"id": "oi-0123456789ab", "kind": "requirement", "state": "not_met",
                   "what": "Orders list their items", "first_seen_run": "1" * 32, "last_seen_run": "1" * 32}]
    recipe.update({"instructions": "build the shop", "open_items": open_items,
                   "requirements": [{"id": 1, "text": "Orders list their items", "kind": "data", "status": "missing"}]})
    with open(recipe_path, "w", encoding="utf-8") as fh:
        json.dump(recipe, fh)
    base_id = "a" * 32
    asyncio.run(current_runtime().registry.put(base_id, SmartRunEntry(
        file_path=os.path.join(base_dir, "app", "main.py"), file_name="main.py", is_zip=False,
        temp_dir=base_dir, created_at=time.time())))
    _BlockedOrchestrator.stop_reason, _BlockedOrchestrator.cancel = "completed", asyncio.Event()
    try:
        runner = SmartGenerationRunner(_build_request(mode="modify", base_run_id=base_id), runtime=current_runtime(),
                                       base_run_id=base_id, mode="modify",
                                       reserved_cancel_event=_BlockedOrchestrator.cancel)
        done = _parse(asyncio.run(seed._collect_frames(runner))[-1])
    finally:
        _BlockedOrchestrator.cancel = None

    assert (done["cancelled"], done["incomplete"]) == (True, interrupted)
    with open(os.path.join(runner.temp_dir, ".besser_recipe.json"), encoding="utf-8") as fh:
        written = json.load(fh)
    if interrupted:
        assert written["open_items"] == open_items and runner_module.CARRIED_REQUIREMENTS in written
    else:
        # Every check ran to the end: this edit's ledger stands.
        assert runner_module.CARRIED_REQUIREMENTS not in written
        seed_item = next(i for i in written["open_items"] if i["id"] == "oi-0123456789ab")
        assert (seed_item["state"], seed_item["closed_in_run"]) == ("closed", runner.public_run_id)


def test_an_unverified_run_that_changed_nothing_still_says_it_was_not_verified(tmp_path, orchestrator):
    """Review of 66d22b100: completed_unverified with 0 changed files became no_change, and
    BESSER_GENERATION.md lost its '- Not verified:' line."""
    _Orchestrator.stop_reason = "validation_required"
    base_dir = _make_base_dir(tmp_path)
    with open(os.path.join(base_dir, "NEW.md"), "w", encoding="utf-8") as fh:
        fh.write("# added by stub\n")
    runner, run = _modify_from(tmp_path, base_dir)

    assert run["outcome"] == "no_change" and run["outcome_before_no_change"] == "completed_unverified"
    with open(os.path.join(runner.temp_dir, "BESSER_GENERATION.md"), encoding="utf-8") as fh:
        summary = fh.read()
    assert "- Not verified:" in summary and "- Changed: nothing" in summary


def test_a_gui_left_out_for_another_class_diagram_is_a_warning_of_the_run(monkeypatch, orchestrator):
    """Review of 5688c2137: a GUI bound to another class diagram left the run with only a log line,
    so the user's GUI vanished from the app with no word in the run card, the recipe or the summary."""
    import dataclasses

    assemble = runner_module.assemble_models_from_project
    monkeypatch.setattr(runner_module, "assemble_models_from_project",
                        lambda *args: dataclasses.replace(assemble(*args), gui_left_out="gui1"))
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    frames = [_parse(frame) for frame in asyncio.run(seed._collect_frames(runner))]
    run = frames[-1]["recipe"]["run"]

    assert any(frame["event"] == "error" and frame["code"] == "INCOMPLETE" and "GUI" in frame["message"]
               for frame in frames)
    assert run_record.GUI_LEFT_OUT_WARNING in run["warnings"]
    assert run["outcome"] == "completed"  # a warning, not a blocker
    with open(os.path.join(runner.temp_dir, "BESSER_GENERATION.md"), encoding="utf-8") as fh:
        assert run_record.GUI_LEFT_OUT_WARNING in fh.read()


def test_the_recipe_keeps_ordinary_text_that_looks_like_an_env_line(monkeypatch, orchestrator):
    """Review of G43: the recipe went through the .env name heuristic, which rewrote a request line
    such as PASSWORD_MIN_LENGTH=8 that the next modify run matches requirements against."""
    request_text = "Add a signup form.\nPASSWORD_MIN_LENGTH=8\nTOKEN_BUDGET=50000"
    monkeypatch.setitem(globals(), "REQUEST", request_text)  # what the stub orchestrator records
    runner = SmartGenerationRunner(_build_request(instructions=request_text), runtime=current_runtime())
    _run(runner)

    with open(os.path.join(runner.temp_dir, ".besser_recipe.json"), encoding="utf-8") as fh:
        recipe = json.load(fh)
    assert recipe["instructions"] == request_text


def test_the_trace_records_copy_of_the_run_is_redacted_like_the_recipe(orchestrator):
    """Review: .agent-trace/<run>.json took the run section before the recipe's last redaction, so a
    diagram titled with the user's own key (no known prefix) stayed in the pushed trace record."""
    key = "plainkey0123456789abcdefNOPREFIX"
    request = _build_request(api_key=key)
    request.project.diagrams["ClassDiagram"][0].title = f"Library {key}"
    runner = SmartGenerationRunner(request, runtime=current_runtime())
    run = _run(runner)

    assert key not in json.dumps(run)
    with open(os.path.join(runner.temp_dir, agent_trace.TRACE_DIRNAME, f"{runner.public_run_id}.json"),
              encoding="utf-8") as fh:
        record = fh.read()
    assert "Library" in record and key not in record



def test_the_section_counts_the_workflows_that_ran_against_the_app():
    """Run e7f2b1ad's section said ``completed`` and nothing about workflows: none had run."""
    orchestrator = SimpleNamespace(_api_scenarios={
        "named:create": {"report": {"status": "passed"}},
        "named:refuse": {"report": {"status": "failed"}},
        "named:offline": {"report": {"status": "unverified"}},
    })
    section = run_record.run_section(run_record.RunFacts(), orchestrator, provider="openai", models=[],
                                     request_chars=1)
    assert section["workflows_run"] == 2
    assert run_record.run_section(run_record.RunFacts(), SimpleNamespace(), provider="openai", models=[],
                                  request_chars=1)["workflows_run"] == 0


def test_the_workflows_an_edit_replayed_on_the_delivered_tree_ran_against_the_app():
    """An edit that replayed the previous version's passing workflows said no test workflow ran."""
    orchestrator = SimpleNamespace(_api_scenarios={}, _replayed_seed_workflows=[
        {"scenario": {}, "report": {"status": "passed"}, "revision": "r"}])
    section = run_record.run_section(run_record.RunFacts(), orchestrator, provider="openai", models=[],
                                     request_chars=1)
    assert section["workflows_run"] == 1


def test_the_section_splits_tokens_and_cost_by_phase(monkeypatch):
    """Run e7f2b1ad's recipe had one usage total: which phase spent its $0.30 (the requirement
    judge in validation, on the planning model) could only be read off the event stream."""
    import itertools

    from besser.spec_driven_agent.providers.llm_client import UsageTracker

    clock = itertools.count(100, 10)
    monkeypatch.setattr(run_record.time, "monotonic", lambda: next(clock))
    tracker = UsageTracker("claude-sonnet-5-5", billed=True)

    def call(inp, out, cache_read=0, model=None):
        tracker.record(SimpleNamespace(input_tokens=inp, output_tokens=out, cache_creation_input_tokens=0,
                                       cache_read_input_tokens=cache_read), model=model)

    facts = run_record.RunFacts()
    facts.saw_phase("select", None)  # the first event comes before the client exists
    call(3000, 100, model="claude-haiku-5-5")
    facts.saw_phase("generate", tracker)
    facts.saw_phase("generate", tracker)  # a phase's later events do not move its start
    facts.saw_phase("gap", tracker)
    call(5000, 400, model="claude-haiku-5-5")
    facts.saw_phase("validate", tracker)
    call(40000, 2000, model="claude-haiku-5-5")
    call(10, 500, cache_read=20000)

    usage = run_record.run_section(facts, SimpleNamespace(), provider="anthropic", models=[], request_chars=1,
                                   usage=tracker)["phase_usage"]
    assert list(usage) == ["select", "generate", "plan", "validate"]
    assert usage["select"] == {"api_calls": 1, "input_tokens": 3000, "output_tokens": 100,
                               "cache_creation_tokens": 0, "cache_read_tokens": 0, "estimated_cost_usd": 0.00035}
    assert usage["generate"]["api_calls"] == 0 and usage["generate"]["estimated_cost_usd"] == 0
    assert usage["plan"]["input_tokens"] == 5000 and usage["plan"]["output_tokens"] == 400
    assert usage["validate"]["api_calls"] == 2 and usage["validate"]["cache_read_tokens"] == 20000
    assert usage["validate"]["input_tokens"] == 40010
    assert round(sum(phase["estimated_cost_usd"] for phase in usage.values()), 6) == round(tracker.estimated_cost, 6)


def test_a_run_records_its_usage_per_phase(orchestrator):
    run = _run(SmartGenerationRunner(_build_request(), runtime=current_runtime()))

    assert run["phase_usage"] and set(run["phase_usage"]) <= set(run["phase_seconds"])
    assert set(run["phase_usage"]["select"]) == {"api_calls", "input_tokens", "output_tokens",
                                                 "cache_creation_tokens", "cache_read_tokens",
                                                 "estimated_cost_usd"}


def test_the_packaging_readme_rewrite_follows_a_renamed_project(tmp_path, monkeypatch):
    """Review of ef9f2fe9a: the README BESSER wrote kept the previous project name after a rename."""
    from besser.spec_driven_agent.repair.scaffold_repair import ensure_run_instructions
    from tests.spec_driven_agent.test_run_instructions import _backend

    class _Seeded(_Orchestrator):
        _seed_app_name = "Order Desk"

    monkeypatch.setattr(runner_module, "LLMOrchestrator", _Seeded)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _Client())
    base_dir = _make_base_dir(tmp_path)
    _backend(type(tmp_path)(base_dir))
    ensure_run_instructions(base_dir, app_name="Order Desk")
    request = _build_request(mode="modify", base_run_id="a" * 32)
    request.project.name = "Order Hub"
    asyncio.run(current_runtime().registry.put("a" * 32, SmartRunEntry(
        file_path=os.path.join(base_dir, "app", "main.py"), file_name="main.py", is_zip=False,
        temp_dir=base_dir, created_at=time.time())))
    runner = SmartGenerationRunner(request, runtime=current_runtime(), base_run_id="a" * 32, mode="modify")
    _run(runner)

    with open(os.path.join(runner.temp_dir, "README.md"), encoding="utf-8") as fh:
        assert fh.readline().strip() == "# Order Hub"


def test_packaging_keeps_the_readme_the_agent_wrote(tmp_path, monkeypatch):
    """A run stopped before its first check meets the README rewrite in packaging only."""
    from besser.spec_driven_agent.repair.scaffold_repair import README_MARKER, besser_readmes, ensure_run_instructions
    from tests.spec_driven_agent.test_run_instructions import _backend

    class _RewritesTheReadme(_Orchestrator):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.own_readmes = besser_readmes(self.output_dir)

        def _finish(self, method):
            with open(os.path.join(self.output_dir, "README.md"), "w", encoding="utf-8") as fh:
                fh.write(f"# Order Desk\n\nPrint labels with F8.\n\n{README_MARKER}\n")
            return super()._finish(method)

    monkeypatch.setattr(runner_module, "LLMOrchestrator", _RewritesTheReadme)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _Client())
    base_dir = _make_base_dir(tmp_path)
    _backend(type(tmp_path)(base_dir))
    ensure_run_instructions(base_dir, app_name="Order Desk")
    asyncio.run(current_runtime().registry.put("a" * 32, SmartRunEntry(
        file_path=os.path.join(base_dir, "app", "main.py"), file_name="main.py", is_zip=False,
        temp_dir=base_dir, created_at=time.time())))
    runner = SmartGenerationRunner(_build_request(mode="modify", base_run_id="a" * 32), runtime=current_runtime(),
                                   base_run_id="a" * 32, mode="modify")
    _run(runner)

    with open(os.path.join(runner.temp_dir, "README.md"), encoding="utf-8") as fh:
        assert fh.read() == "# Order Desk\n\nPrint labels with F8.\n"


class _FinishedEarly(_Orchestrator):
    """Phase 2 ended by "Finish now" with one checklist item done, one open and one dropped."""

    stop_reason = "validation_required"
    tasks = [{"id": 1, "text": "Restyle the order list.", "done": True},
             {"id": 2, "text": "Add a footer with the shop's address.", "done": False},
             {"id": 3, "text": "Add a sitemap.", "done": False, "dropped": "not asked for"}]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        from besser.spec_driven_agent.pipeline.orchestrator import FINISH_NOW_DETAIL

        self._phase2_stop_detail = FINISH_NOW_DETAIL
        self.executor = SimpleNamespace(task_snapshot=lambda: [dict(task) for task in type(self).tasks])


def test_a_run_finished_early_records_the_users_request_and_what_was_not_done(monkeypatch):
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _FinishedEarly)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _Client())
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    done = [_parse(frame) for frame in asyncio.run(seed._collect_frames(runner))][-1]
    run = done["recipe"]["run"]

    assert done["finishedEarly"] is True and done["cancelled"] is False
    assert run["stopped_by"] == "finished early at the user's request"
    assert run["stop_message"].startswith("The run finished early at the user's request")
    assert run["outcome"] == "completed_unverified"
    assert run["not_done"] == [{"id": 2, "text": "Add a footer with the shop's address."}]
    entry = asyncio.run(current_runtime().registry.get(done["runId"]))
    [summary_path] = [os.path.join(folder, "BESSER_GENERATION.md") for folder, _, names in os.walk(entry.temp_dir)
                      if "BESSER_GENERATION.md" in names]
    summary = open(summary_path, encoding="utf-8").read()
    assert "ended: finished early at the user's request" in summary
    assert "- Not done: `Add a footer with the shop's address.`" in summary


def test_a_run_finished_early_whose_checks_closed_every_item_is_completed(monkeypatch):
    monkeypatch.setattr(_FinishedEarly, "stop_reason", "completed")  # Phase 3 found the checklist closed
    monkeypatch.setattr(_FinishedEarly, "tasks", [{"id": 1, "text": "Restyle the order list.", "done": True}])
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _FinishedEarly)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _Client())
    run = _run(SmartGenerationRunner(_build_request(), runtime=current_runtime()))

    assert run["stopped_by"] == "finished early at the user's request"
    assert run["outcome"] == "completed" and run["not_done"] == []


def test_a_run_not_finished_early_lists_no_items(orchestrator):
    run = _run(SmartGenerationRunner(_build_request(), runtime=current_runtime()))
    assert run["not_done"] is None


def test_the_runs_finish_now_request_reaches_its_orchestrator(monkeypatch):
    seen: list[bool] = []

    class _Asked(_Orchestrator):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.should_finish = kwargs["should_finish"]

        def run(self, instructions):
            seen.append(self.should_finish())
            current_runtime().active_runs.finish_event(runner.run_id).set()
            seen.append(self.should_finish())
            return super().run(instructions)

    monkeypatch.setattr(runner_module, "LLMOrchestrator", _Asked)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _Client())
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    _run(runner)
    assert seen == [False, True]


def test_the_limits_are_the_loops_own_guards(orchestrator, monkeypatch):
    """``limits.turns`` said 120, the request's max_turns, while the loop stops at four times that
    many turns and tool calls (``_turn_guard``, ``_call_budget``; harness audit F10, 9 December 2026)."""
    from besser.spec_driven_agent.pipeline.constants import _CALLS_PER_TURN
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator

    monkeypatch.setattr(_Orchestrator, "_turn_guard", LLMOrchestrator._turn_guard, raising=False)
    monkeypatch.setattr(_Orchestrator, "_call_budget", LLMOrchestrator._call_budget, raising=False)
    request = _build_request()
    run = _run(SmartGenerationRunner(request, runtime=current_runtime()))

    assert run["limits"]["turns"] == request.max_turns * _CALLS_PER_TURN
    assert run["limits"]["tool_calls"] == request.max_turns * _CALLS_PER_TURN


def test_diagrams_of_a_type_no_run_reads_are_a_warning_of_the_run(orchestrator):
    """A project's Component and User diagrams were ignored with no word in the run card or the summary."""
    from besser.utilities.web_modeling_editor.backend.models.diagram import DiagramInput

    request = _build_request()
    for key in ("ComponentDiagram", "UserDiagram"):
        request.project.diagrams[key] = [DiagramInput(title=key, model={
            "nodes": [{"id": "n1", "type": "component", "data": {"name": "Payments"}}], "edges": []})]
    runner = SmartGenerationRunner(request, runtime=current_runtime())
    frames = [_parse(frame) for frame in asyncio.run(seed._collect_frames(runner))]
    run = frames[-1]["recipe"]["run"]

    said = "Diagrams this run does not read: Component, User."
    assert any(frame["event"] == "error" and frame["message"].startswith(said) for frame in frames)
    assert any(warning.startswith(said) for warning in run["warnings"])
    assert run["outcome"] == "completed"  # a note, not a gap in the verification
    with open(os.path.join(runner.temp_dir, "BESSER_GENERATION.md"), encoding="utf-8") as fh:
        assert f"- Left out: {said}" in fh.read()
