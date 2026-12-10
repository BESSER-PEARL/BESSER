"""A "partial" verdict blocks only with a counterexample that names a route or a file of the app.

Live evidence: the judge answered "partial" while its own note concluded the
requirement was implemented, or said it lacked the files; every such answer became a
``requirement partial:`` blocker no code edit could retire, and a later round that
answered "unverified" kept the older "partial". Only an observed gap blocks: the judge's
tool now carries a counterexample (the route or file, and what it does wrong), and a
partial without one that names something the app has is not confirmed.
"""
import json

import pytest

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator, _classify_issue
from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers.llm_client import UsageTracker, _anthropic_tools_to_openai, _strict_tool
from besser.spec_driven_agent.providers.tool_input import coerce_to_schema
from besser.spec_driven_agent.validation.issues import is_not_confirmed

ROUTER = '''from fastapi import APIRouter

router = APIRouter(prefix="/order")


@router.put("/{order_id}/")
def update_order(order_id: int, body: dict):
    return body
'''
REQUIREMENT = {"id": 1, "text": "An order's quantity is at least one", "kind": "rule"}


def _write(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def app(tmp_path):
    _write(tmp_path, "backend/routers/order.py", ROUTER)
    _write(tmp_path, "frontend/src/OrderForm.jsx", "export const OrderForm = () => <form />;\n")
    return tmp_path


def _partial(counterexample=None, note="the quantity check may be missing"):
    verdict = {**REQUIREMENT, "status": "partial", "evidence": "", "note": note}
    if counterexample is not None:
        verdict[ledger.COUNTEREXAMPLE] = counterexample
    return verdict


def _status(app, verdict):
    [checked] = ledger.verify_evidence([verdict], str(app))
    return checked


def test_a_partial_without_a_counterexample_is_not_confirmed(app):
    checked = _status(app, _partial(note="Keeping partial for caution? It is implemented."))
    assert checked["status"] == "unverified" and checked[ledger.GAP_NOT_SHOWN]
    [issue] = ledger.ledger_issues([checked])
    assert issue.startswith("requirement unverified: R1")
    assert is_not_confirmed(issue) and _classify_issue(issue).severity != "blocker"


@pytest.mark.parametrize("counterexample", [
    {"operation": "PUT /order/{id}/", "expected": "refuses a quantity of 0", "outcome": "accepts a quantity of 0"},
    # mounted under a prefix
    {"operation": "PUT /api/order/7/", "expected": "refuses a quantity of 0", "outcome": "accepts a quantity of 0"},
    {"operation": "frontend/src/OrderForm.jsx", "expected": "a quantity field", "outcome": "has no quantity field"},
    {"operation": "OrderForm.jsx", "expected": "a quantity field", "outcome": "has no quantity field"},
])
def test_a_partial_whose_counterexample_names_the_app_blocks(app, counterexample):
    checked = _status(app, _partial(counterexample))
    assert checked["status"] == "partial"
    [issue] = ledger.ledger_issues([checked])
    assert issue.startswith("requirement partial: R1")
    assert _classify_issue(issue).severity == "blocker"
    assert "counterexample: " in issue


# Each not-confirmed case below states an expected result that differs from its outcome, so it
# fails only for the reason it names (test_partial_counterexample_states_a_different_result).
@pytest.mark.parametrize("counterexample", [
    {"operation": "DELETE /order/{id}/", "expected": "refuses to delete a shipped order",
     "outcome": "deletes a shipped order"},  # no such route
    {"operation": "POST /invoice/", "expected": "refuses a quantity of 0", "outcome": "accepts a quantity of 0"},
    {"operation": "backend/routers/invoice.py", "expected": "checks the quantity",
     "outcome": "has no check"},  # no such file
    {"operation": "the order schema", "expected": "refuses zero", "outcome": "may accept zero"},  # names nothing
])
def test_a_partial_whose_counterexample_names_nothing_the_app_has_is_not_confirmed(app, counterexample):
    assert _status(app, _partial(counterexample))["status"] == "unverified"


@pytest.mark.parametrize("counterexample", [
    {"operation": "POST /order/ (base route)", "expected": "OrderForm.jsx sends the quantity",
     "outcome": "OrderForm.jsx sends no quantity"},
    # Was sent as a string, which states no expected result and so could no longer fail for the route.
    {"operation": "DELETE /order/{id}/", "expected": "refuses to delete a shipped order",
     "outcome": "in backend/routers/order.py deletes a shipped order"},
])
def test_a_file_the_app_has_does_not_vouch_for_a_route_it_does_not_declare(app, counterexample):
    # The named route is the gap's claim; a file token beside it shows nothing about that route.
    assert _status(app, _partial(counterexample))["status"] == "unverified"


CANCELLING_FORM = ("import api from './api';\n"
                   "export const cancel = (id) => api.post(`/order/${id}/cancel/`);\n"
                   "export const reload = () => api.get('/order/1/refresh/');\n")


@pytest.mark.parametrize("counterexample", [
    {"operation": "frontend/src/OrderForm.jsx", "expected": "cancels the order",
     "outcome": "calls POST /order/{id}/cancel/, which no route serves (404)"},
    {"operation": "POST /order/{id}/cancel/", "expected": "cancels the order",
     "outcome": "is not declared in backend/routers/order.py"},
])
@pytest.mark.parametrize("client", [
    "import axios from 'axios';\nexport default axios.create({ baseURL: '/' });\n",
    # The shape agent-written apps use: a plain object of fetch wrappers.
    "const request = (method, path, body) => fetch(`${BASE}${path}`, { method, body });\n"
    "export default { get: (p) => request('GET', p), post: (p, b) => request('POST', p, b) };\n",
], ids=["axios-instance", "fetch-wrapper-object"])
def test_an_undeclared_route_a_page_calls_is_an_observed_gap(app, counterexample, client):
    """The page calls a route nobody serves: the missing route is itself what the code shows."""
    _write(app, "frontend/src/api.js", client)
    _write(app, "frontend/src/OrderForm.jsx", CANCELLING_FORM)
    assert _status(app, _partial(counterexample))["status"] == "partial"


@pytest.mark.parametrize("counterexample", [
    # the page calls it with GET
    {"operation": "PUT /order/{id}/refresh/", "expected": "refreshes the order", "outcome": "is not served"},
    {"operation": "POST /order/{id}/archive/", "expected": "archives the order",
     "outcome": "is not declared in backend/routers/order.py"},
])
def test_an_undeclared_route_no_page_calls_with_that_method_is_not_confirmed(app, counterexample):
    _write(app, "frontend/src/api.js", "const request = (method, path) => fetch(path, { method });\n"
                                       "export default { get: (p) => request('GET', p) };\n")
    _write(app, "frontend/src/OrderForm.jsx", CANCELLING_FORM)
    assert _status(app, _partial(counterexample))["status"] == "unverified"


def test_a_declared_route_with_a_file_still_blocks(app):
    counterexample = {"operation": "PUT /order/{id}/", "expected": "refuses quantity 0",
                      "outcome": "backend/routers/order.py stores quantity 0"}
    assert _status(app, _partial(counterexample))["status"] == "partial"


def test_a_route_is_taken_as_named_when_the_app_declares_no_route_the_check_can_read(tmp_path):
    _write(tmp_path, "server/index.js", "app.put('/order/:id', handler);\n")
    checked = _status(tmp_path, _partial({"operation": "PUT /order/{id}", "expected": "refuses 0",
                                          "outcome": "accepts 0"}))
    assert checked["status"] == "partial"


def test_missing_still_blocks_without_a_counterexample(app):
    checked = _status(app, {**REQUIREMENT, "status": "missing", "evidence": "", "note": "no check"})
    assert checked["status"] == "missing"


def test_the_judge_tool_carries_a_counterexample_the_judge_answer_keeps(app):
    schema = ledger._SUBMIT_VERDICTS_TOOL["input_schema"]
    item = schema["properties"]["verdicts"]["items"]
    counterexample = item["properties"][ledger.COUNTEREXAMPLE]
    assert counterexample["required"] == ["operation", "outcome"]
    # A model that sends the object as a JSON string is decoded like every other argument.
    raw = {"verdicts": [{"id": 1, "status": "partial", "note": "n",
                         ledger.COUNTEREXAMPLE: json.dumps({"operation": "PUT /order/1/", "outcome": "accepts 0"})}]}
    payload = coerce_to_schema(raw, schema)
    assert payload["verdicts"][0][ledger.COUNTEREXAMPLE] == {"operation": "PUT /order/1/", "outcome": "accepts 0"}

    class Client:
        model = "tool-model"
        _client = object()

        def __init__(self):
            self.usage = UsageTracker("tool-model")

        def chat(self, system, messages, tools, force_tool=None, model_override=None):
            block = type("B", (), {"type": "tool_use", "name": force_tool, "input": raw})()
            return {"stop_reason": "tool_use", "content": [block]}

    [verdict] = ledger.judge_coverage([REQUIREMENT], "### backend/routers/order.py", Client())
    assert verdict[ledger.COUNTEREXAMPLE] == {"operation": "PUT /order/1/", "outcome": "accepts 0"}


def _keys(node) -> set:
    if isinstance(node, dict):
        return set(node) | {key for value in node.values() for key in _keys(value)}
    return {key for value in node for key in _keys(value)} if isinstance(node, list) else set()


def test_the_providers_accept_the_changed_judge_tool():
    tool = ledger._SUBMIT_VERDICTS_TOOL
    # Claude's forced-via-auto path sends it strict: every object closed, nested ones included.
    strict = _strict_tool(tool)
    assert strict is not None
    nested = strict["input_schema"]["properties"]["verdicts"]["items"]["properties"][ledger.COUNTEREXAMPLE]
    assert nested["additionalProperties"] is False and nested["required"] == ["operation", "outcome"]
    assert not _keys(strict["input_schema"]) & {"if", "then", "else", "dependentRequired"}
    # OpenAI-compatible clients send the schema as the function's parameters, unchanged.
    [converted] = _anthropic_tools_to_openai([tool])
    assert converted["function"]["parameters"] is tool["input_schema"]


def test_a_stored_partial_keeps_its_counterexample_and_an_old_one_is_not_confirmed(app):
    recorded = [
        {**_partial({"operation": "PUT /order/{id}/", "expected": "refuses 0", "outcome": "accepts 0"}), "id": 1},
        {"id": 2, "text": "Orders list their lines", "status": "partial", "kind": "", "note": "lines not shown"},
    ]
    shown, old = ledger.previous_run_verdicts(recorded, str(app))
    assert shown["status"] == "partial"
    assert old["status"] == "unverified" and old[ledger.GAP_NOT_SHOWN]


# ----------------------------------------------------------------- the re-judge


class _Client:
    model = "mock-model"
    max_tokens = 4096

    def __init__(self):
        self.usage = UsageTracker("mock-model")

    def chat(self, **kwargs):  # pragma: no cover - judge_coverage is replaced
        raise AssertionError("no LLM call expected")


@pytest.fixture
def orch(app):
    from besser.BUML.metamodel.structural import DomainModel

    orchestrator = LLMOrchestrator(llm_client=_Client(), domain_model=DomainModel(name="Shop"),
                                   output_dir=str(app), enable_tracing=False, enable_checkpointing=False)
    orchestrator._instructions = "Orders have a quantity of at least one."
    orchestrator._generator_used = "generate_fastapi_backend"
    orchestrator._requirements = [dict(REQUIREMENT)]
    return orchestrator


def _judge(monkeypatch, *answers):
    calls = []
    script = list(answers)

    def judge(requirements, digest, client, **kwargs):
        calls.append(digest)
        return [dict(REQUIREMENT, **script.pop(0))]

    monkeypatch.setattr(ledger, "judge_coverage", judge)
    return calls


def test_a_rejudge_that_answers_unverified_replaces_a_partial(orch, monkeypatch):
    # The first partial names a file left out of the digest, so it is judged once more.
    monkeypatch.setattr(ledger, "_DIGEST_MAX_TOTAL_CHARS", 300)
    first = {"status": "partial", "evidence": "", "note": "see backend/routers/order.py",
             "inspection_paths": ["backend/routers/order.py"],
             ledger.COUNTEREXAMPLE: {"operation": "PUT /order/{id}/", "expected": "refuses 0", "outcome": "accepts 0"}}
    calls = _judge(monkeypatch, first, {"status": "unverified", "evidence": "", "note": "cannot tell"})
    issues = orch._collect_requirement_issues()
    assert len(calls) == 2
    assert orch._requirement_verdicts[0]["status"] == "unverified"
    assert not any(_classify_issue(issue).severity == "blocker" for issue in issues), issues


def test_a_rejudge_partial_with_a_counterexample_restores_the_blocker(orch, monkeypatch):
    shown = {"operation": "PUT /order/{id}/", "expected": "refuses quantity 0", "outcome": "stores quantity 0"}
    calls = _judge(monkeypatch, {"status": "partial", "evidence": "", "note": "unsure"},
                   {"status": "partial", "evidence": "", "note": "the update has no check",
                    ledger.COUNTEREXAMPLE: shown})
    issues = orch._collect_requirement_issues()
    assert len(calls) == 2
    assert orch._requirement_verdicts[0]["status"] == "partial"
    assert any(issue.startswith("requirement partial: R1") and "stores quantity 0" in issue for issue in issues)


def test_the_rejudge_is_told_why_a_partial_was_not_confirmed(orch, monkeypatch):
    sent = []
    script = [{"status": "partial", "evidence": "", "note": "the update path looks unchecked"},
              {"status": "partial", "evidence": "", "note": "still unchecked",
               ledger.COUNTEREXAMPLE: {"operation": "PUT /order/{id}/", "expected": "refuses quantity 0",
                                       "outcome": "stores quantity 0"}}]

    def judge(requirements, digest, client, previous_verdicts=None, **kwargs):
        sent.append(previous_verdicts)
        return [dict(REQUIREMENT, **script.pop(0))]

    monkeypatch.setattr(ledger, "judge_coverage", judge)
    orch._collect_requirement_issues()
    [feedback] = sent[1]
    assert "needs a counterexample naming a route" in feedback["note"]
    assert orch._requirement_verdicts[0]["status"] == "partial"


@pytest.mark.parametrize("counterexample, blocks", [
    ({"operation": "PUT /order/{id}/", "expected": "refuses quantity 0", "outcome": "stores quantity 0"}, True),
    (None, False),
    ({"operation": "PATCH /nowhere/", "expected": "refuses quantity 0", "outcome": "stores quantity 0"}, False),
])
def test_a_rejudge_missing_settles_a_partial_that_showed_no_gap_like_a_partial(orch, monkeypatch,
                                                                              counterexample, blocks):
    # A stronger answer naming a declared route blocks; one naming nothing checkable stays unconfirmed.
    answer = {"status": "missing", "evidence": "", "note": "no quantity check anywhere"}
    calls = _judge(monkeypatch, {"status": "partial", "evidence": "", "note": "unsure"},
                   {**answer, **({ledger.COUNTEREXAMPLE: counterexample} if counterexample else {})})
    issues = orch._collect_requirement_issues()
    assert len(calls) == 2
    assert orch._requirement_verdicts[0]["status"] == ("partial" if blocks else "unverified")
    assert any(_classify_issue(issue).severity == "blocker" for issue in issues) is blocks, issues
    if blocks:
        assert any(issue.startswith("requirement partial: R1") and "stores quantity 0" in issue for issue in issues)
