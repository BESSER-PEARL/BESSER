"""The requirements judge's request fits the served context window; the specification is never cut.

The judge digest was capped at 200,000 characters whatever the model served (capability matrix X3).
The self-hosted qwen3/qwen4 deployments serve 60,000 tokens and Ollama cuts an over-long prompt
from the FRONT, silently: the "Original user specification" heading and the first files of the
digest went first, and the judge, missing the code that enforces a rule, reported it missing. That
is a ``requirement:`` blocker driving repair against correct code.

Now the digest is sized to the served window minus the judge's fixed instructions, the
specification, the requirement listing and the reply's reservation, dropping files by
``_digest_priority`` from the end, and the request goes through ``fitted_output`` like every
other planning call. On a hosted window (Claude, 1M) nothing changes: the 200,000-character cap is
the smaller bound. Measured before (reduced E0 baseline, ``harness-out/live/e0-clinic.jsonl``, 4
Clinic runs on Claude Sonnet 5.5 at 1cc9eca49): the judge request was 13.2k-13.5k tokens by the
estimator (23.1k-23.6k served), far under the window, so the live fit there is unchanged.
"""
from __future__ import annotations

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel
from besser.spec_driven_agent.agent import compaction
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.validation.issues import _classify_issue, is_completion_issue

# A measured self-hosted row (compaction._SMALL_CONTEXT_WINDOWS): served at 60,000 tokens.
SMALL_MODEL = "qwen3-coder:30b"
WINDOW = 60_000
# A long request (about 36,000 characters of background): with it, the fixed 200,000-character
# digest cannot fit the window even with the smallest reply, so only sizing the digest gets a verdict.
SPEC = ("Extend this generated FastAPI application while preserving its existing CRUD API and model. "
        "Creating an appointment must be refused with HTTP 409 when it overlaps another non-cancelled "
        "appointment of the same doctor. "
        + " ".join(f"Room {i} is open on weekdays from 8:00 to 18:00 and is shared by the doctors of ward {i % 7}."
                   for i in range(400)))
SPEC_HEADING = "## Original user specification (scope authority)"
RULE_LINE = 'raise HTTPException(status_code=409, detail="The doctor already has an appointment at that time")'
REQUIREMENT = {"id": 1, "kind": "rule", "met_by": "check",
               "text": "Creating an appointment that overlaps another appointment of the same doctor is refused."}
ROUTER = f'''from fastapi import APIRouter, HTTPException

router = APIRouter()


@router.post("/appointment/")
async def create_appointment(appointment_data, database):
    if overlapping(database, appointment_data):
        {RULE_LINE}
    database.add(appointment_data)
    return appointment_data
'''


class _OllamaClient:
    """A real provider to the ledger, served like the self-hosted qwen3 deployment: a prompt and
    reply over the window are cut from the front of the prompt. The scripted judge then answers
    from what it was left: the rule line with the specification shown is implemented, anything
    else missing (the fabricated blocker)."""

    model = SMALL_MODEL
    planning_model = None

    def __init__(self, max_tokens: int = 32_768):
        self._client = object()
        self.usage = UsageTracker(SMALL_MODEL)
        self.max_tokens = max_tokens
        self.sent: list[dict] = []

    def chat(self, system, messages, tools, force_tool=None, model_override=None):
        prompt = messages[-1]["content"]
        prefix = compaction.estimate_prefix_tokens(system, tools)
        history = compaction._estimate_tokens(messages) + compaction._framing_tokens(messages)
        self.sent.append({"prompt": prompt, "tokens": prefix + history, "max_tokens": self.max_tokens})
        allowed = WINDOW - self.max_tokens - prefix
        tokens = compaction._count_tokens(prompt)
        visible = prompt if tokens <= allowed else prompt[-max(0, len(prompt) * allowed // tokens):]
        seen = SPEC_HEADING in visible and RULE_LINE in visible
        verdict = ({"id": 1, "status": "implemented", "note": "create_appointment refuses an overlap",
                    "evidence": [{"path": "backend/routers/appointment.py", "line": RULE_LINE}]} if seen else
                   {"id": 1, "status": "missing", "note": "no overlap check found in the code"})
        block = type("B", (), {"type": "tool_use", "name": force_tool, "input": {"verdicts": [verdict]}})()
        return {"stop_reason": "tool_use", "content": [block]}


def _write(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _app(root) -> None:
    """A correct app whose source is far larger than a 60,000-token window: the edited router
    with the rule, then generated routers for other entities."""
    _write(root, "backend/pydantic_classes.py", "class AppointmentCreate:\n    doctor_id: int\n")
    _write(root, "backend/sql_alchemy.py", "class Appointment:\n    doctor_id = None\n")
    _write(root, "backend/routers/appointment.py", ROUTER)
    for index in range(24):
        body = "".join(f"def h{index}_{i}(item):\n    return (item.v{i} * {i * 7919 % 10007}, item.w{i} - {i * 31})\n"
                       for i in range(160))
        _write(root, f"backend/routers/entity_{index:02d}.py", body)


@pytest.fixture(autouse=True)
def no_real_backoff(monkeypatch):
    monkeypatch.setattr(ledger.time, "sleep", lambda seconds: None)


@pytest.fixture
def orch(tmp_path):
    _app(tmp_path)
    orchestrator = LLMOrchestrator(llm_client=_OllamaClient(), domain_model=DomainModel(name="Clinic", types={
        Class(name="Appointment")}), output_dir=str(tmp_path), enable_tracing=False, enable_checkpointing=False)
    orchestrator._instructions = SPEC
    orchestrator._generator_used = "generate_fastapi_backend"
    orchestrator._requirements = [dict(REQUIREMENT)]
    return orchestrator


def test_the_fixture_overflows_a_60k_window_unfitted(tmp_path):
    _app(tmp_path)
    digest, _gaps = ledger.build_app_digest_and_gaps(str(tmp_path))
    assert compaction.served_window(SMALL_MODEL) == WINDOW
    assert compaction._count_tokens(digest) + _OllamaClient().max_tokens > WINDOW


def test_the_judge_request_fits_the_window_with_the_specification_first(orch):
    issues = orch._collect_requirement_issues()
    [request] = orch.client.sent
    assert request["tokens"] + request["max_tokens"] <= WINDOW, request["tokens"]
    assert request["prompt"].startswith(f"{SPEC_HEADING}\n\n{SPEC}\n\n## Generated code")
    assert "### backend/routers/appointment.py" in request["prompt"]
    assert "Omitted files:" in request["prompt"]  # the fit left the lowest-priority files out, and says so
    assert not [issue for issue in issues if is_completion_issue(_classify_issue(issue))], issues
    assert orch._requirement_verdicts[0]["status"] == "implemented"


def test_the_client_output_limit_is_restored_after_the_judge(orch):
    orch._collect_requirement_issues()
    assert orch.client.sent[0]["max_tokens"] < 32_768
    assert orch.client.max_tokens == 32_768


def test_a_specification_the_window_cannot_hold_is_not_sent_cut(tmp_path):
    """The specification is never cut: when it alone overflows the window no request is sent, and
    the judge returns nothing (the caller's warning, never a requirement blocker)."""
    _app(tmp_path)
    client = _OllamaClient()
    spec = SPEC + " " + " ".join(f"Note {i}: the clinic keeps every record for audit." for i in range(8_000))
    digest, _gaps, _shown = ledger.judge_digest_details(str(tmp_path), [REQUIREMENT], client, original_spec=spec)
    assert digest is None  # no source file fits (S15b)
    assert ledger.judge_coverage([REQUIREMENT], digest, client, original_spec=spec) is None
    assert client.sent == []


@pytest.mark.parametrize("reply", [compaction.MIN_OUTPUT_TOKENS, 8_192])
def test_fitting_input_tokens_is_the_edge_of_the_pre_send_fit(reply):
    """At ``fitting_input_tokens`` the pre-send fit still leaves the whole reply; two tokens more
    (the rounding of the 5% margin) and it does not. The judge fixtures above leave a file's worth
    of slack, so without this a bound that ignored the margin would pass them all."""
    system, tools = "s" * 4_000, []  # the estimator under the tests is characters/4
    prefix = compaction.estimate_prefix_tokens(system, tools)
    room = compaction.fitting_input_tokens(WINDOW, reply) - prefix

    def fitted(tokens):
        return compaction.fit_output_tokens(SMALL_MODEL, reply, system, tools,
                                            [{"role": "user", "content": "abcd" * tokens}])
    assert fitted(room) == reply
    if reply > compaction.MIN_OUTPUT_TOKENS:
        assert fitted(room + 2) < reply
    else:
        with pytest.raises(compaction.ContextBudgetExceeded):
            fitted(room + 2)


def test_the_smaller_of_the_primary_and_planning_windows_sizes_the_digest(tmp_path):
    _app(tmp_path)
    small = _OllamaClient()
    hosted_with_small_planning = _OllamaClient()
    hosted_with_small_planning.model, hosted_with_small_planning.planning_model = "claude-sonnet-5-5", SMALL_MODEL
    assert ledger.judge_digest_details(str(tmp_path), [REQUIREMENT], hosted_with_small_planning, original_spec=SPEC) \
        == ledger.judge_digest_details(str(tmp_path), [REQUIREMENT], small, original_spec=SPEC) \
        != ledger.build_app_digest_details(str(tmp_path))


def test_a_rule_in_a_file_the_fitted_digest_left_out_is_settled_by_the_focused_rejudge(tmp_path):
    """The router with the rule ranks last and is far larger than the window: the first digest
    leaves it out, the judge names it, and the focused round (the orchestrator's second digest
    call site) shows it cut to fit, the specification still first."""
    _app(tmp_path)
    _write(tmp_path, "backend/routers/appointment.py", "from fastapi import APIRouter\n\nrouter = APIRouter()\n")
    rule_file = "backend/routers/zz_booking.py"
    _write(tmp_path, rule_file, ROUTER + "".join(
        f"def z_{i}(item):\n    return (item.v{i} * {i * 7919 % 10007}, item.w{i} - {i * 31})\n" for i in range(3_000)))

    class Judge(_OllamaClient):
        def chat(self, system, messages, tools, force_tool=None, model_override=None):
            prompt = messages[-1]["content"]
            if RULE_LINE not in prompt:  # what the judge is told to answer for code it was not shown
                self.sent.append({"prompt": prompt, "max_tokens": self.max_tokens, "tokens": 0})
                block = type("B", (), {"type": "tool_use", "name": force_tool, "input": {"verdicts": [
                    {"id": 1, "status": "unverified", "note": f"{rule_file} was not shown",
                     "inspection_paths": [rule_file]}]}})()
                return {"stop_reason": "tool_use", "content": [block]}
            response = super().chat(system, messages, tools, force_tool, model_override)
            verdict = response["content"][0].input["verdicts"][0]
            if verdict["status"] == "implemented":
                verdict["evidence"][0]["path"] = rule_file
            return response

    orchestrator = LLMOrchestrator(llm_client=Judge(), domain_model=DomainModel(name="Clinic", types={
        Class(name="Appointment")}), output_dir=str(tmp_path), enable_tracing=False, enable_checkpointing=False)
    orchestrator._instructions = SPEC
    orchestrator._generator_used = "generate_fastapi_backend"
    orchestrator._requirements = [dict(REQUIREMENT)]
    issues = orchestrator._collect_requirement_issues()
    first, rejudge = orchestrator.client.sent
    assert f"### {rule_file}" not in first["prompt"]
    assert rejudge["tokens"] + rejudge["max_tokens"] <= WINDOW, rejudge["tokens"]
    assert rejudge["prompt"].startswith(f"{SPEC_HEADING}\n\n{SPEC}\n\n## Generated code")
    assert f"[DIGEST TRUNCATED: {rule_file}" in rejudge["prompt"]
    assert orchestrator._requirement_verdicts[0]["status"] == "implemented", issues
    assert not [issue for issue in issues if is_completion_issue(_classify_issue(issue))], issues


def _spec_leaving(tokens: int, previous_verdicts: list[dict] | None = None) -> str:
    """SPEC padded so the judge's request without code leaves ``tokens`` of the digest budget:
    room for the coverage footer, none for a source file."""
    budget = (compaction.fitting_input_tokens(WINDOW, compaction.MIN_OUTPUT_TOKENS)
              - compaction.estimate_prefix_tokens(ledger._JUDGE_SYSTEM_PROMPT, [ledger._SUBMIT_VERDICTS_TOOL]))
    used = compaction._count_tokens(ledger.judge_prompt([REQUIREMENT], "", original_spec=SPEC,
                                                        previous_verdicts=previous_verdicts))
    return SPEC + (" The clinic keeps every record for audit." * WINDOW)[:4 * (budget - tokens - used)]


def _orchestrator(tmp_path, client, spec) -> LLMOrchestrator:
    orchestrator = LLMOrchestrator(llm_client=client, domain_model=DomainModel(name="Clinic", types={
        Class(name="Appointment")}), output_dir=str(tmp_path), enable_tracing=False, enable_checkpointing=False)
    orchestrator._instructions = spec
    orchestrator._generator_used = "generate_fastapi_backend"
    orchestrator._requirements = [dict(REQUIREMENT)]
    return orchestrator


def _judge_not_asked(issues: list[str]) -> None:
    assert any(issue.startswith("validation unverified: the requirements judge") for issue in issues), issues
    assert not [issue for issue in issues if is_completion_issue(_classify_issue(issue))], issues


def test_a_specification_that_leaves_no_room_for_a_file_is_not_judged(tmp_path):
    """S15b. A specification just under what the window holds: the request fits, but sizing
    leaves the digest no source file. The judge would answer from no code, and a pessimistic one
    answers "missing", a ``requirement:`` blocker on correct code. Not sent; the judge counts as
    having returned nothing, as when the specification itself overflows."""
    _app(tmp_path)
    orchestrator = _orchestrator(tmp_path, _OllamaClient(), _spec_leaving(20))
    issues = orchestrator._collect_requirement_issues()
    assert orchestrator.client.sent == []
    _judge_not_asked(issues)


def test_a_focused_rejudge_that_leaves_no_room_for_a_file_is_not_sent(tmp_path):
    """S15b, the second call site: the first judge saw files and named one it was not shown; the
    re-judge's feedback then leaves the focused digest no source file. It is not sent and the
    first verdict stands."""
    _app(tmp_path)
    rule_file = "backend/routers/appointment.py"
    note = f"{rule_file} was not shown. " + "The overlap rule needs the create route to be read. " * 26
    first = {"id": 1, "status": "unverified", "note": note, "inspection_paths": [rule_file]}

    class Judge(_OllamaClient):
        def chat(self, system, messages, tools, force_tool=None, model_override=None):
            self.sent.append({"prompt": messages[-1]["content"]})
            verdict = first if len(self.sent) == 1 else {"id": 1, "status": "missing", "note": "no overlap check"}
            block = type("B", (), {"type": "tool_use", "name": force_tool, "input": {"verdicts": [verdict]}})()
            return {"stop_reason": "tool_use", "content": [block]}

    orchestrator = _orchestrator(tmp_path, Judge(), _spec_leaving(20, previous_verdicts=[{**first, "evidence": ""}]))
    issues = orchestrator._collect_requirement_issues()
    [request] = orchestrator.client.sent
    assert "### backend/" in request["prompt"]  # the first judge was shown code
    assert orchestrator._requirement_verdicts[0]["status"] == "unverified", issues
    assert not [issue for issue in issues if is_completion_issue(_classify_issue(issue))], issues


def test_an_app_with_no_source_file_is_still_judged(tmp_path):
    """S15b holds back only a judge that sizing left without the code: an app with no source
    file at all is judged as before, and its "missing" stays a finding."""
    client = _OllamaClient()
    digest, _gaps, shown = ledger.judge_digest_details(str(tmp_path), [REQUIREMENT], client, original_spec=SPEC)
    assert shown == frozenset() and digest is not None
    [verdict] = ledger.judge_coverage([REQUIREMENT], digest, client, original_spec=SPEC)
    assert len(client.sent) == 1
    assert verdict["status"] == "missing"


def test_an_unknown_window_keeps_the_fixed_digest(tmp_path):
    _app(tmp_path)
    client = _OllamaClient()
    client.model = "mock-model"
    assert ledger.judge_digest_details(str(tmp_path), [REQUIREMENT], client, original_spec=SPEC) == \
        ledger.build_app_digest_details(str(tmp_path))


def test_a_hosted_window_keeps_the_fixed_digest(tmp_path):
    _app(tmp_path)
    client = _OllamaClient()
    client.model = "claude-sonnet-5-5"
    assert ledger.judge_digest_details(str(tmp_path), [REQUIREMENT], client, original_spec=SPEC) == \
        ledger.build_app_digest_details(str(tmp_path))
