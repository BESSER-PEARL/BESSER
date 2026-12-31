"""A run with two AI models: the second one does the simple steps, the first one everything else.

The models are scripted (``run_transport``): the real provider clients and the whole pipeline run, no key is
needed and nothing is spent.
"""
import asyncio
import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from besser.spec_driven_agent.execution import deadline
from besser.spec_driven_agent.generator import LLMGenerator
from besser.spec_driven_agent.pipeline import model_router
from besser.spec_driven_agent.pipeline.model_router import SIMPLE_STEPS, SecondModel
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UsageTracker, create_llm_client
from tests.spec_driven_agent.run_transport import CRASH, FakeAnthropic, FakeOpenAI, ScriptedModel, Step, Usage
from tests.spec_driven_agent.shelf_app import shelf_model

FIRST, SECOND = "claude-sonnet-5", "mistral-small-latest"
FIRST_KEY, SECOND_KEY = "sk-ant-first-0123456789abcdef", "mistral-second-0123456789abcdef"
REQUEST = "A REST API for a library. GET /health answers ok."
HEALTH = ('from fastapi import APIRouter\n\nrouter = APIRouter()\n\n\n@router.get("/health")\n'
          'def health(): return {"status": "ok"}\n')
STEPS = {"choose_generator": "routing", "choose_options": "generator_options",
         "submit_requirements": "requirements_extraction",
         "submit_architecture": "architecture", "submit_tasks": "gap_analysis",
         "submit_verdicts": "requirements_judge", "derive_model_deltas": "model_deltas"}
IMPLEMENTED = {"id": 1, "status": "implemented", "note": "",
               "evidence": [{"path": "backend/health.py", "line": 'def health(): return {"status": "ok"}'}]}
_REPO = Path(model_router.__file__).parents[3]


class Script(ScriptedModel):
    """Answers every planning step; ``wrong`` maps a step to the Step it answers instead, or to an exception."""

    def __init__(self, phase2=(), wrong=None, usage=None):
        super().__init__("", list(phase2), [], usage=usage)
        self.wrong = wrong or {}
        self.asked: list[str] = []

    def classify(self, tool_names):
        return next((step for tool, step in STEPS.items() if tool in tool_names), "customization")

    def reply(self, kind):
        self.asked.append(kind)
        answer = self.wrong.get(kind)
        if isinstance(answer, Exception):
            raise answer
        if answer is None:
            answer = {
                "routing": lambda: super(Script, self).reply("routing"),
                "generator_options": lambda: super(Script, self).reply("options"),
                "requirements_extraction": lambda: Step(calls=[("submit_requirements", {"requirements": [
                    {"text": "GET /health answers ok", "kind": "action", "subject": "app", "met_by": "code"}],
                    "states_nothing": False})]),
                "architecture": lambda: Step(calls=[("submit_architecture", {
                    "add_components": [], "add_connections": [], "remove_components": []})]),
                "gap_analysis": lambda: Step(calls=[("submit_tasks", {"tasks": [
                    {"task": "Add the health endpoint", "kind": "change"}]})]),
                "requirements_judge": lambda: Step(calls=[("submit_verdicts", {"verdicts": [IMPLEMENTED]})]),
                "model_deltas": lambda: Step(calls=[("derive_model_deltas", {"new_classes": []})]),
                "customization": lambda: self.phase2.pop(0) if self.phase2 else Step(text="Done."),
            }[kind]()
        if answer == CRASH:
            return CRASH
        answer.usage = answer.usage or self.usage(self.served)
        self.served += 1
        return answer


class CutOpenAI(FakeOpenAI):
    """Ends a reply that calls no tool for ``finish`` ("length", "content_filter")."""

    finish = "stop"

    def _create(self, **kwargs):
        reply = super()._create(**kwargs)
        if self.finish != "stop":
            reply.choices[0].finish_reason = self.finish
        return reply


def write_health():
    """The first model writes the endpoint and closes its task."""
    line = HEALTH.splitlines()[-1]
    return [Step(calls=[("write_file", {"path": "backend/health.py", "content": HEALTH})]),
            Step(calls=[("task_list", {"action": "done", "id": 1, "evidence": [
                {"id": 1, "path": "backend/health.py", "quote": line}]})])]


def scripted(client, script):
    """``client`` with its SDK replaced by one that answers from ``script``."""
    fake = (FakeAnthropic(script, False) if type(client).__name__ == "ClaudeLLMClient"
            else CutOpenAI(script, client.model))
    client._client = fake
    return client, fake


def first_model(script=None):
    return scripted(create_llm_client("anthropic", FIRST_KEY, FIRST, max_retries=0), script or Script(write_health()))


def second_model(script=None, provider="mistral", model=SECOND):
    second = SecondModel.create(provider=provider, llm_model=model, api_key=SECOND_KEY)
    _client, fake = scripted(second.client, script or Script())
    return second, fake


def orchestrator(tmp_path, client, second=None, **options):
    options = {"use_streaming": False, "max_runtime_seconds": 300, "domain_model": shelf_model(), **options}
    return LLMOrchestrator(llm_client=client, simple_llm=second, output_dir=str(tmp_path / "app"), **options)


def recipe_of(orch):
    return json.loads(Path(orch.output_dir, ".besser_recipe.json").read_text(encoding="utf-8"))


def llm_calls(orch):
    lines = Path(orch.output_dir, ".besser_trace.jsonl").read_text(encoding="utf-8").splitlines()
    return [entry["payload"] for entry in map(json.loads, lines) if entry["event"] == "llm_call"]


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    monkeypatch.setattr("besser.spec_driven_agent.planning.requirements_ledger._JUDGE_RETRY_BACKOFF_SECONDS", 0)


# ── who does what ───────────────────────────────────────────────────────────


def test_each_step_goes_to_the_model_the_table_names(tmp_path):
    client, first = first_model()
    second, simple = second_model()
    orch = orchestrator(tmp_path, client, second, plan_architecture=True)
    orch.run(REQUEST)

    assert set(simple.model.asked) == set(SIMPLE_STEPS) == {"gap_analysis", "requirements_judge"}
    assert set(first.model.asked) == {"routing", "generator_options", "architecture",
                                      "requirements_extraction", "customization"}
    # Exactly two models: the first one's provider picks no cheap sibling of its own.
    assert {request.kwargs["model"] for request in first.requests} == {FIRST}
    assert {request.kwargs["model"] for request in simple.requests} == {SECOND}
    assert {(call["purpose"], call["model"]) for call in llm_calls(orch)} == {
        ("routing", FIRST), ("generator_options", FIRST), ("architecture", FIRST), ("requirements_extraction", FIRST),
        ("gap_analysis", SECOND), ("requirements_judge", SECOND)}
    assert not any("planning_model" in call for call in llm_calls(orch))
    assert recipe_of(orch)["requirements"][0]["status"] == "implemented"
    assert recipe_of(orch)["simple_llm"] == {"provider": "mistral", "model": SECOND, "key_refused": False,
                                             "steps_done_by_first_model": []}


def test_a_step_a_deterministic_tool_does_asks_no_model(tmp_path):
    """A plan the user approved binds the generator, and the editor sent the requirements."""
    client, first = first_model()
    second, simple = second_model()
    orch = orchestrator(tmp_path, client, second, target_generator="generate_fastapi_backend",
                        stated_requirements=[{"id": "r1", "text": "GET /health answers ok", "kind": "functional"}])
    orch.run(REQUEST)
    assert (Path(orch.output_dir) / "backend" / "main_api.py").is_file()
    assert "requirements_extraction" not in first.model.asked + simple.model.asked
    assert "generate_fastapi_backend" == recipe_of(orch)["generator_used"]


def test_the_plan_of_a_project_without_a_generator_is_the_first_model_s(tmp_path):
    client, first = first_model()
    second, simple = second_model()
    orch = orchestrator(tmp_path, client, second, target_generator=None, target_generator_bound=True)
    orch.run("A command line tool in Go for a library.")
    assert "gap_analysis" in first.model.asked and "gap_analysis" not in simple.model.asked


def test_what_the_second_model_finds_missing_is_judged_again_by_the_first(tmp_path):
    missing = {"id": 1, "status": "missing", "note": "no route", "evidence": []}
    client, first = first_model()
    second, simple = second_model(Script(wrong={
        "requirements_judge": Step(calls=[("submit_verdicts", {"verdicts": [missing]})])}))
    orch = orchestrator(tmp_path, client, second)
    orch.run(REQUEST)
    assert simple.model.asked.count("requirements_judge") == first.model.asked.count("requirements_judge") == 1
    assert ("requirements_rejudge", FIRST) in {(call["purpose"], call["model"]) for call in llm_calls(orch)}
    assert recipe_of(orch)["requirements"][0]["status"] == "implemented"


def test_the_documented_table_is_the_router_s():
    text = (_REPO / "docs/source/spec_driven_agent/models.rst").read_text(encoding="utf-8")
    table = text.partition(".. _two-models-table:")[2].partition(".. end of the two-models table")[0]
    rows = dict(re.findall(r"\* - ``(\w+)``[^\n]*\n     - (first|second)\b", table))
    assert {step for step, model in rows.items() if model == "second"} == set(SIMPLE_STEPS)
    source = "".join((_REPO / f"besser/spec_driven_agent/pipeline/{name}.py").read_text(encoding="utf-8")
                     for name in ("orchestrator", "modify_run"))
    routed = set(re.findall(r'_step_client\("(\w+)"', source)) | {"project_plan"}
    assert routed - {"judge_digest"} == set(rows)  # judge_digest asks nobody: it sizes the judge's code


# ── the second model fails ──────────────────────────────────────────────────


def openai_error(name, status, message):
    import httpx
    import openai

    response = httpx.Response(status, request=httpx.Request("POST", "http://model"), json={"error": {"message": message}})
    return getattr(openai, name)(message, response=response, body={"error": {"message": message}})


FAILURES = {
    "error": lambda: ({step: openai_error("InternalServerError", 500, "down") for step in SIMPLE_STEPS}, "stop",
                      "the call failed"),
    "limit": lambda: ({step: openai_error("RateLimitError", 429, "slow down") for step in SIMPLE_STEPS}, "stop",
                      "the call failed"),
    "refusal": lambda: ({step: Step(text="I cannot help with that.") for step in SIMPLE_STEPS}, "content_filter",
                        "it refused to answer"),
    "cut off": lambda: ({step: Step(text='{"tasks": [') for step in SIMPLE_STEPS}, "length",
                        "its answer was cut off"),
    "prose": lambda: ({step: Step(text="All good!") for step in SIMPLE_STEPS}, "stop", "its answer was not usable"),
    "empty": lambda: ({"gap_analysis": Step(calls=[("submit_tasks", {"tasks": []})]),
                       "requirements_judge": Step(calls=[("submit_verdicts", {"verdicts": []})])}, "stop",
                      "its answer was not usable"),
    "nonsense": lambda: ({"gap_analysis": Step(calls=[("submit_tasks", {"tasks": [{"kind": "change"}, 7]})]),
                          "requirements_judge": Step(calls=[("submit_verdicts", {"verdicts": ["yes"]})])}, "stop",
                         "its answer was not usable"),
}


@pytest.mark.parametrize("failure", FAILURES)
def test_a_step_the_second_model_fails_goes_to_the_first_once(tmp_path, failure):
    wrong, finish, reason = FAILURES[failure]()
    client, first = first_model()
    second, simple = second_model(Script(wrong=wrong))
    simple.finish = finish
    told = []
    orch = orchestrator(tmp_path, client, second, on_progress=lambda turn, tool, status, detail=None: told.append(
        (tool, status)))
    orch.run(REQUEST)

    for step in SIMPLE_STEPS:
        assert (simple.model.asked.count(step), first.model.asked.count(step)) == (1, 1), step
    recipe = recipe_of(orch)
    assert orch.run_outcome().phase2_clean and recipe["requirements"][0]["status"] == "implemented"
    assert recipe["simple_llm"]["steps_done_by_first_model"] == [
        {"step": SIMPLE_STEPS[step].label, "reason": reason} for step in ("gap_analysis", "requirements_judge")]
    # The user reads one line, whatever the number of steps.
    notices = [status for tool, status in told if tool == "__second_model__"]
    assert len(notices) == 1 and "mistral/mistral-small-latest" in notices[0] and reason in notices[0]
    failed = [call for call in llm_calls(orch) if call.get("second_model_failed")]
    assert [(call["model"], call["asked"]) for call in failed] == [(FIRST, [SECOND, FIRST])] * 2


BESIDE_THE_POINT = {
    # Passes the router's first look; only the step finds nothing in it to use.
    "verdicts on requirements nobody asked about": ("requirements_judge", Step(calls=[("submit_verdicts", {
        "verdicts": [{"id": 99, "status": "implemented"}]})])),
    "all implemented, no line cited": ("requirements_judge", Step(calls=[("submit_verdicts", {
        "verdicts": [{"id": number, "status": "implemented"} for number in (1, 2)]})])),
    "tasks that fight the scaffold": ("gap_analysis", Step(calls=[("submit_tasks", {
        "tasks": [{"task": "Delete the backend", "kind": "removes_scaffold"}]})])),
}


@pytest.mark.parametrize("answer", BESIDE_THE_POINT)
def test_an_answer_the_step_cannot_use_is_told_and_redone_once(tmp_path, answer):
    step, reply = BESIDE_THE_POINT[answer]
    two = [{"text": f"GET /health answers ok{more}", "kind": "action", "subject": "app", "met_by": "code"}
           for more in ("", ", also twice")]
    client, first = first_model(Script(write_health(), wrong={
        "requirements_extraction": Step(calls=[("submit_requirements", {"requirements": two, "states_nothing": False})]),
        "requirements_judge": Step(calls=[("submit_verdicts", {"verdicts": [IMPLEMENTED, {**IMPLEMENTED, "id": 2}]})])}))
    second, simple = second_model(Script(wrong={step: reply}))
    orch = orchestrator(tmp_path, client, second)
    orch.run(REQUEST)

    assert simple.model.asked.count(step) == 1 and step in first.model.asked
    assert second.failures[0] == {"step": SIMPLE_STEPS[step].label, "reason": "its answer was not usable"}
    assert len(second.notices) == 1 and "its answer was not usable" in second.notices[0]
    recipe = recipe_of(orch)
    assert recipe["simple_llm"]["steps_done_by_first_model"] == second.failures
    assert recipe["requirements"][0]["status"] == "implemented"
    call = next(call for call in llm_calls(orch) if call["purpose"] == step)
    assert (call["asked"], call["second_model_failed"], call["outcome"]) == (
        [SECOND, FIRST], "its answer was not usable", "ok")


def test_a_request_too_long_for_the_second_model_goes_to_the_first(tmp_path, monkeypatch):
    from besser.spec_driven_agent.agent import compaction

    window = compaction.served_window
    monkeypatch.setattr(compaction, "served_window", lambda model: 2_000 if model == SECOND else window(model))
    client, first = first_model()
    second, simple = second_model()
    orch = orchestrator(tmp_path, client, second)
    orch.run(REQUEST)
    assert simple.requests == []
    assert first.model.asked.count("gap_analysis") == first.model.asked.count("requirements_judge") == 1
    assert {failure["reason"] for failure in second.failures} == {"the request is too long for it"}
    assert recipe_of(orch)["requirements"][0]["status"] == "implemented"


def test_a_refused_key_is_named_and_not_tried_again(tmp_path, caplog):
    error = openai_error("AuthenticationError", 401, f"Incorrect API key provided: {SECOND_KEY}")
    client, first = first_model()
    second, simple = second_model(Script(wrong={step: error for step in SIMPLE_STEPS}))
    told = []
    orch = orchestrator(tmp_path, client, second, on_progress=lambda turn, tool, status, detail=None: told.append(
        (tool, status)))
    with caplog.at_level(logging.DEBUG):
        orch.run(REQUEST)

    assert simple.model.asked == ["gap_analysis"]  # the judge does not try the refused key again
    notices = [status for tool, status in told if tool == "__second_model__"]
    assert notices == ["The second model's API key was refused (mistral/mistral-small-latest): the first model does "
                       "the simple steps of this run instead. Check that key before the next run."]
    recipe = recipe_of(orch)
    assert recipe["simple_llm"]["key_refused"] and recipe["requirements"][0]["status"] == "implemented"
    assert recipe["simple_llm"]["steps_done_by_first_model"] == [
        {"step": SIMPLE_STEPS[step].label, "reason": "its API key was refused"}
        for step in ("gap_analysis", "requirements_judge")]
    assert_no_key(orch.output_dir, caplog.text, json.dumps(told))


def assert_no_key(folder, *texts):
    for path in Path(folder).rglob("*"):
        if path.is_file():
            texts += (path.read_bytes().decode("utf-8", "replace"),)
    for key in (FIRST_KEY, SECOND_KEY):
        assert not any(key in text for text in texts)


# ── the cost ────────────────────────────────────────────────────────────────


def test_the_record_shows_each_model_s_share_and_they_add_up(tmp_path):
    client, _first = first_model()
    second, _simple = second_model(Script(usage=lambda n: Usage(200_000, 3_000, 0, 50_000)))
    orch = orchestrator(tmp_path, client, second)
    orch.run(REQUEST)
    usage = recipe_of(orch)["usage"]
    shares = usage["by_model"]
    assert set(shares) == {FIRST, SECOND} and shares[SECOND]["provider"] == "mistral"
    for counter in ("api_calls", "input_tokens", "output_tokens", "cache_creation_tokens", "cache_read_tokens"):
        assert usage[counter] == sum(share[counter] for share in shares.values()) > 0 or counter.startswith("cache")
    price = shares[SECOND]["pricing"]
    assert shares[SECOND]["api_calls"] == 2
    assert shares[SECOND]["estimated_cost_usd"] == pytest.approx(
        2 * (200_000 * price["input"] + 3_000 * price["output"] + 50_000 * price["cache_read"]) / 1e6, abs=1e-4)
    assert usage["estimated_cost_usd"] == pytest.approx(
        sum(share["estimated_cost_usd"] for share in shares.values()), abs=2e-4)
    # What the cost cap reads.
    assert client.usage.estimated_cost == pytest.approx(usage["estimated_cost_usd"], abs=1e-4)


@pytest.mark.parametrize("planning, cheaper", [(None, False), ("primary", True)])
def test_a_second_model_saves_money_only_without_a_planning_model(tmp_path, monkeypatch, planning, cheaper):
    """What the documentation and the option's help say of the price, with equal tokens in every call."""
    if planning:
        monkeypatch.setenv("BESSER_LLM_PLANNING_MODEL", planning)

    def cost(name, second=None):
        client, _first = first_model()
        orchestrator(tmp_path / name, client, second).run(REQUEST)
        return client.usage.estimated_cost

    alone, both = cost("one"), cost("two", second_model()[0])
    assert (both < alone) is cheaper and both != alone


def test_every_place_that_offers_a_second_model_says_it_can_cost_more(capsys):
    from besser.cli.main import main
    from besser.utilities.web_modeling_editor.backend.models.spec_driven import SimpleLLM, SmartGenerateRequest

    with pytest.raises(SystemExit):
        main(["spec-driven", "--help"])
    texts = {"help": capsys.readouterr().out, "LLMGenerator": LLMGenerator.__doc__,
             "request": SmartGenerateRequest.__doc__, "SimpleLLM": SimpleLLM.__doc__}
    for page in ("cli/spec_driven", "spec_driven_agent/models", "spec_driven_agent/api", "spec_driven_agent/usage",
                 "releases/v9/v9.1.0"):
        texts[page] = (_REPO / f"docs/source/{page}.rst").read_text(encoding="utf-8")
    for place, text in texts.items():
        assert re.search(r"cost\s+more,\s+not\s+less|usually\s+costs?\s+more", text), place


def test_the_second_model_s_cost_reaches_the_cap(tmp_path):
    client, first = first_model()
    second, _simple = second_model(Script(usage=lambda n: Usage(50_000_000, 0)))
    orch = orchestrator(tmp_path, client, second, max_cost_usd=0.5)
    orch.run(REQUEST)
    assert second.client.usage.estimated_cost > 0.5
    assert "customization" not in first.model.asked and orch.run_outcome().stop == "cost_cap"


def tracker(model, **options):
    return UsageTracker(model, billed=True, **options)


def test_two_models_of_one_id_keep_a_share_each():
    run, second = tracker(FIRST), tracker(FIRST)
    second.count_into(run, "gateway")
    run.record(SimpleNamespace(input_tokens=1_000_000))
    second.record(SimpleNamespace(input_tokens=1_000_000))
    assert {name: share["api_calls"] for name, share in run.summary()["by_model"].items()} == {
        FIRST: 1, f"{FIRST} (second model)": 1}
    assert run.estimated_cost == pytest.approx(2 * second.estimated_cost)
    assert run.served_models == [FIRST] and run.second_model_calls == 1


@pytest.mark.parametrize("first_paid, second_paid, share", [(True, True, "all"), (True, False, "first"),
                                                            (False, True, "second"), (False, False, "none")])
def test_the_user_s_cost_leaves_out_what_the_server_pays(first_paid, second_paid, share):
    run, second = tracker(FIRST, billed_to_user=first_paid), tracker("claude-haiku-5-5", billed_to_user=second_paid)
    second.count_into(run, "anthropic")
    run.record(SimpleNamespace(input_tokens=1_000_000))
    second.record(SimpleNamespace(input_tokens=1_000_000))
    first_cost = run.estimated_cost - second.estimated_cost
    assert run.user_cost == pytest.approx({"all": run.estimated_cost, "first": first_cost,
                                           "second": second.estimated_cost, "none": 0}[share])


# ── resumed, repeated, and without a second model ───────────────────────────


def test_a_resumed_run_routes_the_same_way(tmp_path):
    class Stopped(BaseException):
        """The process dies."""

    def dies(_model):
        raise Stopped

    client, first = first_model(Script(write_health()))
    second, _simple = second_model()
    orch = orchestrator(tmp_path, client, second)
    original, first.model.phase2 = first.model.reply, write_health()

    def reply(kind):
        if kind == "customization" and not first.model.phase2:
            raise Stopped
        return original(kind)
    first.model.reply = reply
    with pytest.raises(Stopped):
        orch.run(REQUEST)
    checkpoint = Path(orch.output_dir, ".besser_checkpoint.json")
    assert checkpoint.is_file()
    assert_no_key(orch.output_dir)
    spent = client.usage.estimated_cost

    client, first = first_model(Script())
    second, simple = second_model()
    resumed = orchestrator(tmp_path, client, second)
    resumed.resume(REQUEST)
    assert set(simple.model.asked) == {"requirements_judge"} and set(first.model.asked) == {"customization"}
    usage = recipe_of(resumed)["usage"]
    assert usage["seeded_cost_usd"] == pytest.approx(spent, abs=1e-3)
    assert usage["estimated_cost_usd"] == pytest.approx(
        usage["seeded_cost_usd"] + sum(share["estimated_cost_usd"] for share in usage["by_model"].values()), abs=3e-4)


def test_without_a_second_model_the_requests_are_as_before(tmp_path):
    """The start commit's requests: the provider's own cheap model plans, the first one writes."""
    client, first = first_model()
    orch = orchestrator(tmp_path, client)
    assert orch._step_client("gap_analysis") is client
    orch.run(REQUEST)
    sent = [(request.kind, request.kwargs["model"]) for request in first.requests]
    assert [entry for entry in sent if entry[0] != "customization"] == [
        ("routing", "claude-haiku-5-5"), ("generator_options", "claude-haiku-5-5"),
        ("requirements_extraction", "claude-haiku-5-5"),
        ("gap_analysis", "claude-haiku-5-5"), ("requirements_judge", "claude-haiku-5-5")]
    assert {model for kind, model in sent if kind == "customization"} == {FIRST}
    recipe = recipe_of(orch)
    assert "simple_llm" not in recipe
    assert not any("provider" in share for share in recipe["usage"]["by_model"].values())
    assert {call["planning_model"] for call in llm_calls(orch)} == {"claude-haiku-5-5"}


# ── from Python ─────────────────────────────────────────────────────────────


def test_llm_generator_takes_the_second_model(tmp_path):
    generator = LLMGenerator(
        shelf_model(), REQUEST, api_key=FIRST_KEY, llm_model=FIRST, output_dir=str(tmp_path / "app"),
        simple_llm={"provider": "mistral", "llm_model": SECOND, "api_key": SECOND_KEY})
    scripted(generator.llm_client, Script(write_health()))
    _client, simple = scripted(generator.simple_llm.client, Script())
    generator.generate()
    assert set(simple.model.asked) == set(SIMPLE_STEPS)
    assert_no_key(tmp_path)


def test_llm_generator_names_the_second_model_whose_key_is_missing(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    with pytest.raises(ValueError, match="the second model.*Mistral API key"):
        LLMGenerator(shelf_model(), REQUEST, api_key=FIRST_KEY, simple_llm={"provider": "mistral"})


# ── through the web editor's backend ────────────────────────────────────────

SIMPLE = {"provider": "mistral", "llm_model": SECOND, "api_key": SECOND_KEY}


@pytest.fixture
def backend(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from tests.utilities.web_modeling_editor.backend import _runtime
    from tests.utilities.web_modeling_editor.backend.spec_driven import test_runner

    monkeypatch.setattr(test_runner.runner_module, "_run_workspace_root", lambda: str(tmp_path))
    runtime = _runtime.app.state.spec_driven = _runtime.make_runtime()
    yield test_runner
    runtime.close()
    runtime.durable_runs.store.close()
    del _runtime.app.state.spec_driven


def request_with(backend, simple=SIMPLE, **fields):
    # Not the 60 s of _build_request: the last 50 start no model call, so a slow machine's runs were never judged.
    return backend._build_request(**{"api_key": FIRST_KEY, "llm_model": FIRST, "instructions": REQUEST,
                                     "simple_llm": simple, "max_runtime_seconds": 300, **fields})


def run_in_backend(backend, monkeypatch, request, second_script=None, first_script=None):
    """The run's events, its raw stream, its recipe, its folder and the scripted models."""
    made = {}

    def create(provider, **options):
        client = create_llm_client(provider=provider, **options)
        script = first_script or Script(write_health()) if provider == "anthropic" else second_script or Script()
        made[provider] = scripted(client, script)[1]
        return client

    monkeypatch.setattr(backend.runner_module, "create_llm_client", create)
    runner = backend.SmartGenerationRunner(request, runtime=backend.current_runtime())
    frames = asyncio.run(backend._collect_frames(runner))
    folder = Path(runner.temp_dir or "removed")
    recipe = folder / ".besser_recipe.json"
    return SimpleNamespace(
        events=[backend._parse_frame(frame) for frame in frames], stream=b"".join(frames).decode(), models=made,
        folder=folder, recipe=json.loads(recipe.read_text(encoding="utf-8")) if recipe.is_file() else None)


@pytest.mark.parametrize("lost", [0, 45], ids=["usual", "slow machine"])
def test_a_backend_run_records_both_models_and_neither_key(backend, monkeypatch, caplog, lost):
    """``lost``: the seconds of the run's cap that a slow machine needs for the steps without a model."""
    monkeypatch.setattr(deadline, "PACKAGING_RESERVE_SECONDS", deadline.PACKAGING_RESERVE_SECONDS + lost)
    with caplog.at_level(logging.DEBUG):
        run = run_in_backend(backend, monkeypatch, request_with(backend))
    assert run.events[-1]["event"] == "done"
    assert set(run.models["mistral"].model.asked) == set(SIMPLE_STEPS)
    shares = run.recipe["usage"]["by_model"]
    assert set(shares) == {"anthropic/claude-sonnet-5", "mistral/mistral-small-latest"}
    assert run.recipe["usage"]["estimated_cost_usd"] == pytest.approx(
        sum(share["estimated_cost_usd"] for share in shares.values()), abs=2e-4)
    assert run.recipe["simple_llm"]["model"] == "mistral/mistral-small-latest"
    assert run.recipe["run"]["models"] == list(shares)
    assert_no_key(run.folder, run.stream, caplog.text)


def test_the_start_event_names_the_second_model(backend, monkeypatch):
    """Under ``simpleLlm``, which the editor's run card reads; a run with one model has no such field."""
    first = {"provider": "anthropic", "llmModel": FIRST}
    both = run_in_backend(backend, monkeypatch, request_with(backend)).events[0]
    alone = run_in_backend(backend, monkeypatch, request_with(backend, None)).events[0]
    assert both["event"] == "start" and both.items() >= first.items()
    assert both.pop("simpleLlm") == {"provider": "mistral", "llmModel": SECOND}
    assert set(both) == set(alone) == {"event", "runId", "provider", "llmModel", "maxCost", "maxRuntime"}


@pytest.mark.parametrize("simple, model", [
    ({"provider": "mistral", "api_key": SECOND_KEY}, "mistral-default"),
    ({"provider": "free"}, "acme/hosted:free"),
    ({"provider": "free", "llm_model": "not-offered"}, "acme/hosted:free"),
    ({"provider": "sponsored", "llm_model": "acme/large"}, "acme/large"),
])
def test_the_start_event_names_the_model_that_serves_the_second(backend, monkeypatch, simple, model):
    """As it does for the first: the provider's default, and in the free tier the one the server has."""
    monkeypatch.setenv("BESSER_FREE_LLM_BASE_URL", "https://cloud.example/v1")
    monkeypatch.setenv("BESSER_FREE_LLM_MODEL", "acme/hosted:free")
    monkeypatch.setattr(backend.runner_module, "default_model", lambda provider: f"{provider}-default")
    start = run_in_backend(backend, monkeypatch, request_with(backend, simple)).events[0]
    assert start["simpleLlm"] == {"provider": simple["provider"], "llmModel": model}


@pytest.mark.parametrize("planning, simple, told", [(None, SIMPLE, 1), ("primary", SIMPLE, 0), (None, None, 0)])
def test_a_run_says_when_its_second_model_usually_costs_more(backend, monkeypatch, planning, simple, told):
    if planning:
        monkeypatch.setenv("BESSER_LLM_PLANNING_MODEL", planning)
    run = run_in_backend(backend, monkeypatch, request_with(backend, simple))
    said = [event["code"] for event in run.events if "costs more, not less" in (event.get("message") or "")]
    assert said == ["INCOMPLETE"] * told
    assert run.events[-1]["event"] == "done" and not run.events[-1].get("incomplete")


def test_a_wrong_second_key_is_said_and_the_app_is_delivered(backend, monkeypatch, caplog):
    error = openai_error("AuthenticationError", 401, f"Incorrect API key provided: {SECOND_KEY}")
    with caplog.at_level(logging.DEBUG):
        run = run_in_backend(backend, monkeypatch, request_with(backend),
                             Script(wrong={step: error for step in SIMPLE_STEPS}))
    said = [event["message"] for event in run.events if event["event"] == "error"]
    assert [text for text in said if text.startswith("The second model's API key was refused (mistral/")]
    assert not any(event.get("code") == "INVALID_KEY" for event in run.events)
    assert run.events[-1]["event"] == "done"
    assert "The second model's API key was refused: the first model did the simple steps too." in (
        run.recipe["run"]["warnings"])
    assert_no_key(run.folder, run.stream, caplog.text)


def test_a_wrong_first_key_is_invalid_though_the_second_model_answered(backend, monkeypatch):
    error = openai_error("AuthenticationError", 401, "Incorrect API key")
    monkeypatch.setattr("besser.spec_driven_agent.providers.llm_client._is_auth_error", lambda exc: exc is error)
    refused = {step: error for step in (*STEPS.values(), "customization")}
    run = run_in_backend(backend, monkeypatch, request_with(
        backend, target_generator_override="generate_fastapi_backend"), first_script=Script(wrong=refused))
    assert run.models["mistral"].requests
    assert [event["code"] for event in run.events if event["event"] == "error"][-1] == "INVALID_KEY"


@pytest.mark.parametrize("simple, message", [
    ({"provider": "mistral"}, "api_key is required for provider 'mistral'"),
    ({"provider": "mistral", "api_key": "  "}, "api_key is required for provider 'mistral'"),
    ({}, "api_key is required for provider 'anthropic'"),
    ({"provider": "acme", "api_key": "k"}, "Input should be"),
    ({"provider": "mistral", "api_key": "k", "llm_model": "a b"}, "llm_model must contain only"),
    ({"provider": "openai", "api_key": "k", "base_url": "file:///etc/passwd"}, "base_url must be an http"),
    ([SIMPLE, SIMPLE], "Input should be"),
])
def test_the_second_model_s_fields_follow_the_first_one_s_rules(backend, simple, message):
    from pydantic import ValidationError

    with pytest.raises(ValidationError) as refused:
        request_with(backend, simple)
    assert all("simple_llm" in error["loc"] for error in refused.value.errors()) and message in str(refused.value)


def test_a_keyless_second_model_drops_a_key_and_a_null_one_is_none(backend):
    assert request_with(backend, {"provider": "free", "api_key": "stray"}).resolved_api_keys() == (FIRST_KEY, "")
    assert request_with(backend, None).llm_choices()[1:] == []


def test_the_gates_of_the_first_model_hold_for_the_second(backend, monkeypatch):
    from fastapi import HTTPException

    from besser.utilities.web_modeling_editor.backend.routers import spec_driven_router as router

    monkeypatch.setenv("BESSER_DEMO_TOKEN", "demo-secret")
    sponsored = {"provider": "sponsored", "llm_model": "gpt-6-luna"}
    with pytest.raises(HTTPException) as refused:
        router._require_demo_token(request_with(backend, sponsored))
    assert refused.value.status_code == 403
    router._require_demo_token(request_with(backend, sponsored, demo_token="demo-secret"))

    monkeypatch.setattr(router, "switched_off_tiers", lambda settings: {"free"})
    with pytest.raises(HTTPException) as refused:
        router._refuse_switched_off_tier(request_with(backend, {"provider": "free"}), None)
    assert refused.value.detail == {"code": "tier_disabled", "tier": "free"}
    router._refuse_switched_off_tier(request_with(backend), None)


def test_a_second_model_at_an_own_endpoint_needs_the_servers_consent(backend, monkeypatch):
    request = request_with(backend, {"provider": "openai", "api_key": SECOND_KEY, "base_url": "http://10.0.0.1/v1"})
    run = SimpleNamespace(events=[], models={})
    runner = backend.SmartGenerationRunner(request, runtime=backend.current_runtime())
    monkeypatch.setattr(backend.runner_module, "create_llm_client", lambda **_: pytest.fail("a client was built"))
    run.events = [backend._parse_frame(frame) for frame in asyncio.run(backend._collect_frames(runner))]
    assert run.events[-1]["code"] == "BAD_REQUEST" and "Custom LLM endpoints" in run.events[-1]["message"]


def test_a_repeated_start_with_another_second_key_is_another_request(backend):
    from besser.utilities.web_modeling_editor.backend.routers.spec_driven_router import _request_fingerprint

    def digest(simple):
        return _request_fingerprint(request_with(backend, simple), b"s" * 32)

    assert digest(SIMPLE) == digest(dict(SIMPLE))
    assert len({digest(SIMPLE), digest({**SIMPLE, "api_key": "another"}), digest({**SIMPLE, "llm_model": "m"}),
                digest(None)}) == 4


@pytest.mark.parametrize("providers, by_model, labels", [
    (("anthropic", "anthropic"), {"m": {"api_calls": 1}, "m (second model)": {"api_calls": 2, "provider": "anthropic"}},
     {"anthropic/m": 1, "anthropic/m (second model)": 2}),
    (("anthropic", "mistral"), {"s": {"api_calls": 2, "provider": "mistral"}, "m": {"api_calls": 1}},
     {"mistral/s": 2, "anthropic/m": 1}),
])
def test_the_published_record_labels_each_model_with_its_provider(backend, providers, by_model, labels):
    recipe = {"usage": {"by_model": by_model}, "simple_llm": {"provider": providers[1], "model": "s"}}
    backend.runner_module.redact_recipe_models(recipe, providers[0])
    assert {name: share["api_calls"] for name, share in recipe["usage"]["by_model"].items()} == labels
    assert recipe["simple_llm"]["model"] == f"{providers[1]}/s"


# ── from the command line ───────────────────────────────────────────────────


@pytest.fixture
def command(tmp_path, monkeypatch):
    from besser.cli import spec_driven_command
    from tests.cli.conftest import LIBRARY_MODEL

    for name in ("BESSER_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "MISTRAL_API_KEY", "OPENAI_API_KEY",
                 "ANTHROPIC_BASE_URL", "MISTRAL_BASE_URL", "OPENAI_BASE_URL", "BESSER_OUTPUT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    Path("model.py").write_text(LIBRARY_MODEL, encoding="utf-8")
    return spec_driven_command


def cli(capsys, *arguments):
    from besser.cli.main import main

    status = main(["spec-driven", "run", "--model", "model.py", "--spec", REQUEST, "-o", "app", *arguments, "--json"])
    out, err = capsys.readouterr()
    return status, json.loads(out), err


def test_the_command_takes_a_second_model(command, monkeypatch, capsys):
    from besser.spec_driven_agent.providers import llm_client

    monkeypatch.setenv("ANTHROPIC_API_KEY", FIRST_KEY)
    monkeypatch.setenv("MISTRAL_API_KEY", SECOND_KEY)
    real, made = llm_client.create_llm_client, {}

    def create(provider, **options):
        client, made[provider] = scripted(real(provider=provider, **options),
                                          Script(write_health() if provider == "anthropic" else ()))
        return client

    monkeypatch.setattr(llm_client, "create_llm_client", create)
    status, result, err = cli(capsys, "--llm", FIRST, "--simple-provider", "mistral", "--simple-llm", SECOND)
    assert (status, result["outcome"], result["errors"]) == (0, "delivered", [])
    assert set(made["mistral"].model.asked) == set(SIMPLE_STEPS)
    assert "anthropic claude-sonnet-5, key from ANTHROPIC_API_KEY; simple steps: mistral mistral-small-latest, " \
           "key from MISTRAL_API_KEY; at most $2.00" in err
    assert err.count("costs more, not less") == 1
    assert_no_key("app", err, json.dumps(result))


@pytest.mark.parametrize("variables, arguments, message", [
    (["ANTHROPIC_API_KEY"], ["--simple-provider", "mistral"],
     "the second model: no API key for mistral: set MISTRAL_API_KEY or BESSER_API_KEY in the environment"),
    # The shared key is the first provider's: it is not sent to another one.
    (["BESSER_API_KEY"], ["--simple-provider", "mistral"],
     "the second model: no API key for mistral: set MISTRAL_API_KEY, BESSER_API_KEY holds the key of the first model"),
    (["ANTHROPIC_API_KEY"], ["--simple-provider", "acme"], "the second model: unknown provider 'acme'"),
])
def test_a_second_model_the_command_cannot_ask_is_named(command, monkeypatch, capsys, variables, arguments, message):
    for name in variables:
        monkeypatch.setenv(name, FIRST_KEY)
    status, result, _err = cli(capsys, *arguments)
    assert status == 2 and message in result["errors"][0] and not Path("app").exists()


def test_the_command_reuses_the_endpoint_and_key_of_the_same_provider(command, monkeypatch):
    from besser.cli.main import build_parser

    monkeypatch.setenv("BESSER_API_KEY", FIRST_KEY)
    args = build_parser().parse_args(["spec-driven", "run", "--model", "m", "--spec", "s", "-o", "o", "--provider",
                                      "local", "--base-url", "http://127.0.0.1:1/v1", "--simple-llm", "small:1b"])
    second, about = command._second_model(args, command._client(args)[1])
    assert (second.name, about) == ("local/small:1b", {"base_url": "http://127.0.0.1:1/v1", "key_from": "BESSER_API_KEY"})
    args.simple_provider, args.provider = "local", "anthropic"
    args.base_url = None
    second, about = command._second_model(args, command._client(args)[1])
    assert about == {"base_url": "http://localhost:11434/v1", "key_from": None}
