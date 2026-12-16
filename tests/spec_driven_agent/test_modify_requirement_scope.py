"""A follow-up run answers for its own request and for what it broke, not for the whole app again.

Live evidence (2026-11-19, free tier, a follow-up asking to fix one ``TypeError``):
the fix landed by turn 7, then Phase 3 extracted the whole original request
again, judged all 35 requirements, reported 23 of them as blockers and spent 20
minutes editing six files the request did not concern, until the user cancelled.
The same happened in every follow-up run of that day.

A modify run now keeps the previous run's requirements and its verdicts on the
tree it delivered, and extracts only the messages the previous run did not have,
with the earlier conversation as context. Those messages may replace or remove a
previous requirement, or only ask to retry or finish earlier work. A verdict whose
files the run left unchanged is not judged again; a requirement the previous run
had left unmet and that is still unmet is reported as still open from that run (a
warning) unless the messages ask to finish earlier work; one that was implemented
and no longer is stays a blocker.
"""

import json
import re
from types import SimpleNamespace

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, PrimitiveDataType, Property
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.planning.specification import MAX_REQUIREMENTS
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.validation.issues import _classify_issue, is_completion_issue

ORDERS_PY = (
    "from fastapi import APIRouter, HTTPException\n\n"
    "router = APIRouter()\n\n"
    "def create_order(order):\n"
    "    if order.quantity < 1:\n"
    "        raise HTTPException(422)\n"
    "    return order\n"
)
CUSTOMERS_PY = "from fastapi import APIRouter\n\nrouter = APIRouter()\n\ndef list_customers():\n    return []\n"
REPORTS_PY = "def monthly_total(orders):\n    return 0\n"
MAIN_API_PY = (
    "from fastapi import FastAPI\n"
    "from routers import orders, customers\n\n"
    "app = FastAPI()\n"
    "app.include_router(orders.router)\n"
    "app.include_router(customers.router)\n"
)
ORIGINAL = "An order needs a quantity of at least one. Customers can be listed. A report shows the monthly total."
EXPORT = "Add a CSV export of orders."
LATEST = "Creating an order without a quantity raises TypeError. Fix this error."
RETRY = "Can you retry the previous step? It got stuck."


def _instructions(*messages):
    text = ORIGINAL
    for message in messages:
        text += (f"\n\n{ledger.LATER_REQUEST_MARKER}\n\n"
                 "This later request takes precedence where it changes earlier requirements.\n\n" + message)
    return text


INSTRUCTIONS = _instructions(LATEST)

PREVIOUS = [
    {"id": 1, "text": "An order needs a quantity of at least one", "kind": "validation", "status": "implemented",
     "evidence": [{"path": "backend/routers/orders.py", "line": "if order.quantity < 1:"}], "note": "",
     "verification": "unverified", "verification_note": "Found in the source"},
    {"id": 2, "text": "Customers can be listed", "kind": "action", "status": "implemented",
     "evidence": [{"path": "backend/routers/customers.py", "line": "def list_customers():"}], "note": ""},
    {"id": 3, "text": "A report shows the monthly total", "kind": "computed", "status": "missing",
     "evidence": "", "note": "monthly_total returns 0", "inspection_paths": ["backend/services/reports.py"]},
]
NEW = {"text": "Creating an order without a quantity is refused, not a server error", "kind": "validation"}
FIXED_LINE = [{"path": "backend/routers/orders.py", "line": "if order.quantity is None:"}]


class _Client:
    """A real provider whose extraction answers with ``reply`` through the follow-up tool."""

    model = "mock-model"
    planning_model = None

    def __init__(self, reply=None):
        self._client = object()
        self.usage = UsageTracker("mock-model")
        self.reply = reply if reply is not None else {}
        self.prompts = []

    def chat(self, system, messages, tools, force_tool=None, model_override=None):
        self.prompts.append(messages[0]["content"])
        block = SimpleNamespace(type="tool_use", name=tools[0]["name"], input=self.reply)
        return {"stop_reason": "tool_use", "content": [block]}


def _write(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _model():
    order = Class(name="Order")
    order.attributes = {Property(name="quantity", type=PrimitiveDataType("int"))}
    return DomainModel(name="Shop", types={order})


def _seed(root, previous=PREVIOUS, instructions=ORIGINAL):
    _write(root, "backend/main_api.py", MAIN_API_PY)
    _write(root, "backend/routers/orders.py", ORDERS_PY)
    _write(root, "backend/routers/customers.py", CUSTOMERS_PY)
    _write(root, "backend/services/reports.py", REPORTS_PY)
    (root / ".besser_recipe.json").write_text(
        json.dumps({"instructions": instructions, "requirements": previous}), encoding="utf-8")


def _orchestrator(root, client, instructions=INSTRUCTIONS, **kwargs):
    orch = LLMOrchestrator(llm_client=client, domain_model=_model(), output_dir=str(root),
                           enable_tracing=False, enable_checkpointing=False, **kwargs)
    orch._instructions = instructions
    orch._generator_used = "generate_fastapi_backend"
    orch._modify_mode = True
    orch._seed_source_hashes = ledger.source_hashes(str(root))
    orch._previous_verdicts = orch._load_previous_verdicts()
    return orch


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A modify run seeded with a previous run's app and recipe; the judge's answers and calls."""
    _seed(tmp_path)
    client = _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False})
    orch = _orchestrator(tmp_path, client)
    answers = {4: {"status": "implemented", "evidence": FIXED_LINE}}
    calls = []

    def judge(requirements, digest, client, **kwargs):
        calls.append([item["id"] for item in requirements])
        return [{**item, "note": "", "evidence": "", "status": "missing", **answers.get(item["id"], {})}
                for item in requirements]

    monkeypatch.setattr(ledger, "judge_coverage", judge)
    return SimpleNamespace(orch=orch, root=tmp_path, answers=answers, calls=calls, client=client)


def test_an_edit_after_a_cancelled_edit_continues_the_ledger_before_the_cancel(tmp_path):
    """The cancelled edit's recipe held no requirement, so the next edit (the same request sent again)
    judged only its own two requirements and reported the run completed against them."""
    from besser.spec_driven_agent.run_recap import CARRIED_REQUIREMENTS
    _seed(tmp_path, previous=[], instructions=EXPORT)
    recipe_path = tmp_path / ".besser_recipe.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    recipe[CARRIED_REQUIREMENTS] = {"instructions": ORIGINAL, "requirements": PREVIOUS}
    recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
    client = _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False})
    orch = _orchestrator(tmp_path, client, instructions=EXPORT)

    orch._extract_requirements(EXPORT)

    assert orch._previous_instructions == ORIGINAL
    assert [item["text"] for item in orch._requirements] == [*(item["text"] for item in PREVIOUS), NEW["text"]]


def _fix_the_reported_error(root):
    _write(root, "backend/routers/orders.py", ORDERS_PY.replace(
        "    if order.quantity < 1:", "    if order.quantity is None:\n        raise HTTPException(422)\n"
                                     "    if order.quantity < 1:"))


def _blockers(issues):
    return [issue for issue in issues if _classify_issue(issue).severity == "blocker"]


def _about(issues, rid):
    return [issue for issue in issues if f"R{rid} " in issue]


# ------------------------------------------------------------------ the ledger


def test_the_ledger_is_the_previous_runs_plus_the_new_messages(run):
    run.orch._extract_requirements(run.orch._instructions)

    assert [(item["id"], item["text"]) for item in run.orch._requirements] == [
        (1, PREVIOUS[0]["text"]), (2, PREVIOUS[1]["text"]), (3, PREVIOUS[2]["text"]), (4, NEW["text"])]
    [prompt] = run.client.prompts
    new_part = prompt.split("## The new user messages", 1)[1]
    assert LATEST in new_part and ORIGINAL not in new_part


def test_every_message_the_previous_run_did_not_have_is_extracted(tmp_path, monkeypatch):
    """A cancelled run's message is not in the base's request: the retry after it brings both."""
    _seed(tmp_path, instructions=_instructions(EXPORT))
    client = _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False})
    orch = _orchestrator(tmp_path, client, instructions=_instructions(EXPORT, LATEST, RETRY))

    orch._extract_requirements(orch._instructions)

    earlier, new = client.prompts[0].split("## The new user messages", 1)
    assert LATEST in new and RETRY in new and EXPORT not in new
    assert EXPORT in earlier and ORIGINAL in earlier


def test_a_retry_puts_the_open_items_in_scope(run):
    """Nothing new is stated, the messages ask to finish earlier work: R3 is judged and a blocker."""
    run.client.reply = {"requirements": [], "replaces": [], "continues_earlier_work": True}
    run.orch._instructions = _instructions("Can you retry fixing the requirements?")

    issues = run.orch._collect_requirement_issues()

    assert run.calls == [[3]]
    [r3] = _about(issues, 3)
    assert r3.startswith("requirement: R3") and _classify_issue(r3).severity == "blocker"
    assert not any("previous run" in issue for issue in issues)


def test_a_retry_with_the_editor_requirements_puts_the_open_items_in_scope(tmp_path, monkeypatch):
    """The assistant's verdict that the newest message states nothing new asks to finish earlier
    work: the previous run's unmet R3 is judged and a blocker, not inherited as still open."""
    _seed(tmp_path)
    stated = [{"id": f"call-1:R{item['id']}", "text": item["text"], "kind": item["kind"]} for item in PREVIOUS]
    client = _Client()
    orch = _orchestrator(tmp_path, client, instructions=_instructions(RETRY),
                         stated_requirements=stated, followup_states_nothing_new=True)
    monkeypatch.setattr(ledger, "judge_coverage", lambda requirements, digest, client, **kwargs: [
        {**item, "note": "", "evidence": "", "status": "missing"} for item in requirements])

    issues = orch._collect_requirement_issues()

    assert orch._requirements_source == "editor" and client.prompts == []
    [r3] = _about(issues, 3)
    assert r3.startswith("requirement: R3") and _classify_issue(r3).severity == "blocker"


@pytest.mark.parametrize("change",["remove", "change"])
def test_a_requirement_the_new_message_replaces_is_not_a_regression(run, change):
    if change == "remove":
        run.orch._instructions = _instructions("Remove the customer list, nobody uses it.")
        run.client.reply = {"requirements": [{"text": "The app has no customer list", "kind": "absence"}],
                            "replaces": [2], "continues_earlier_work": False}
        _write(run.root, "backend/routers/customers.py", CUSTOMERS_PY.replace("def list_customers():", "def _x():"))
        run.answers[4] = {"status": "implemented",
                          "evidence": [{"path": "backend/routers/customers.py", "line": "def _x():"}]}
        replaced = 2
    else:
        run.orch._instructions = _instructions("An order needs a quantity of at least two.")
        run.client.reply = {"requirements": [{"text": "An order needs a quantity of at least two",
                                              "kind": "validation"}],
                            "replaces": [1], "continues_earlier_work": False}
        _write(run.root, "backend/routers/orders.py", ORDERS_PY.replace("< 1", "< 2"))
        run.answers[4] = {"status": "implemented",
                          "evidence": [{"path": "backend/routers/orders.py", "line": "if order.quantity < 2:"}]}
        replaced = 1

    issues = run.orch._collect_requirement_issues()

    [changed] = _about(issues, replaced)
    assert changed.startswith(f"requirement changed by your newest message: R{replaced}")
    assert _classify_issue(changed).severity == "warning"
    assert _blockers(issues) == []


def test_an_extraction_that_replaces_every_requirement_keeps_them_all_judged(run):
    """An over-broad answer must not empty the ledger: the requirements stay and are judged."""
    run.client.reply = {"requirements": [], "replaces": [1, 2, 3], "continues_earlier_work": False}
    _write(run.root, "backend/routers/customers.py", CUSTOMERS_PY.replace("def list_customers():", "def _x():"))

    issues = run.orch._collect_requirement_issues()

    assert [item["id"] for item in run.orch._requirements] == [1, 2, 3]
    assert 2 in sum(run.calls, [])
    [r2] = _about(issues, 2)
    assert r2.startswith("requirement changed by your newest message: R2")
    assert _blockers(issues) == []


def test_a_message_repeated_after_the_previous_run_is_new(tmp_path):
    _seed(tmp_path, instructions=_instructions(LATEST))
    client = _Client({"requirements": [], "replaces": [], "continues_earlier_work": False})
    orch = _orchestrator(tmp_path, client, instructions=_instructions(LATEST, EXPORT, LATEST))

    orch._extract_requirements(orch._instructions)

    new = client.prompts[0].split("## The new user messages", 1)[1]
    assert f"1. {EXPORT}" in new and f"2. {LATEST}" in new


def test_the_same_request_again_continues_earlier_work_without_a_call(tmp_path):
    """A content-free retry used to re-send the previous request unchanged, and the
    extractor was shown that whole request as the new message."""
    _seed(tmp_path, instructions=_instructions(LATEST))
    client = _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False})
    orch = _orchestrator(tmp_path, client, instructions=_instructions(LATEST))

    orch._extract_requirements(orch._instructions)

    assert client.prompts == []
    assert orch._follow_up_continues is True
    assert [item["id"] for item in orch._requirements] == [1, 2, 3]


REMOVE_EXPORT = "Remove the CSV export, we do not need it."


@pytest.mark.parametrize("before, again", [
    ((EXPORT, REMOVE_EXPORT), EXPORT),
    ((EXPORT,), ORIGINAL),
])
def test_an_older_message_asked_again_is_extracted(tmp_path, before, again):
    """Only the previous run's newest message sent again continues its work: an older one
    asked again after a change (or a reversal) states a requirement anew."""
    _seed(tmp_path, instructions=_instructions(*before))
    client = _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False})
    orch = _orchestrator(tmp_path, client, instructions=_instructions(*before, again))

    orch._extract_requirements(orch._instructions)

    [prompt] = client.prompts
    assert f"1. {again}" in prompt.split("## The new user messages", 1)[1]
    assert orch._follow_up_continues is False


def test_a_retry_the_conversation_did_not_keep_does_not_make_earlier_messages_new(tmp_path):
    """The previous run was a retry: its newest message is not in the next request,
    so the previous run's messages are no longer a prefix of the conversation."""
    _seed(tmp_path, instructions=_instructions(EXPORT, RETRY))
    client = _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False})
    orch = _orchestrator(tmp_path, client, instructions=_instructions(EXPORT, LATEST))

    orch._extract_requirements(orch._instructions)

    earlier, new = client.prompts[0].split("## The new user messages", 1)
    assert LATEST in new and EXPORT not in new and EXPORT in earlier


@pytest.mark.parametrize("before, now", [
    ((RETRY,), ()),
    ((EXPORT, RETRY), (EXPORT,)),
])
def test_the_request_before_a_retry_the_conversation_did_not_keep_needs_no_call(tmp_path, before, now):
    """The next run re-sends the request as it was before the retry: no message is new."""
    _seed(tmp_path, instructions=_instructions(*before))
    client = _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False})
    orch = _orchestrator(tmp_path, client, instructions=_instructions(*now))

    orch._extract_requirements(orch._instructions)

    assert client.prompts == []
    assert orch._follow_up_continues is True


def test_a_new_request_without_later_messages_is_still_extracted(tmp_path):
    _seed(tmp_path)
    client = _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False})
    orch = _orchestrator(tmp_path, client, instructions="A shop that sells gift cards.")

    orch._extract_requirements(orch._instructions)

    assert "1. A shop that sells gift cards." in client.prompts[0]


# ------------------------------------------------------------------ the judge's scope authority


def _judged_authority(orch, monkeypatch):
    """The ``original_spec`` every judge call of one requirement pass was given."""
    seen = []

    def judge(requirements, digest, client, **kwargs):
        seen.append(kwargs.get("original_spec") or "")
        return [{**item, "note": "", "evidence": "", "status": "missing"} for item in requirements]

    monkeypatch.setattr(ledger, "judge_coverage", judge)
    orch._collect_requirement_issues()
    assert seen, "the judge was not asked"
    assert len(set(seen)) == 1, "the judge and the re-judge were given different authorities"
    return seen[0]


def test_a_bare_follow_up_request_still_puts_the_carried_requirements_in_the_judges_scope(tmp_path, monkeypatch):
    """s34 CRM chain 1: each modify step sent its message alone (no LATER_REQUEST_MARKER), and the
    judge's "scope authority" was that message only. It answered "Outside fullName scope", or
    nothing, for the requirements carried from earlier runs (i03: 39 of 53, i04: 50 of 57), and
    each became a "requirement unverified" warning."""
    _seed(tmp_path)
    client = _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False})
    orch = _orchestrator(tmp_path, client, instructions=LATEST)  # the new message alone, as benchmark_crm sends it
    _fix_the_reported_error(tmp_path)

    authority = ledger.original_request(_judged_authority(orch, monkeypatch))

    assert LATEST in authority
    assert ORIGINAL in authority
    # The shape the editor composes: the bare message reads as the later request it is.
    assert authority == ledger.original_request(_instructions(LATEST))


def test_an_old_recipe_without_the_authority_falls_back_to_its_request(tmp_path, monkeypatch):
    """A recipe written before the authority was recorded: its request (here the editor's composed
    one) is the previous authority, and the bare message is appended to it."""
    _seed(tmp_path, instructions=_instructions(EXPORT))
    client = _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False})
    orch = _orchestrator(tmp_path, client, instructions=LATEST)

    authority = ledger.original_request(_judged_authority(orch, monkeypatch))

    assert authority == ledger.original_request(_instructions(EXPORT, LATEST))


def test_an_editor_composed_request_is_its_own_authority_and_is_not_composed_again(tmp_path, monkeypatch):
    """The editor sends the conversation (original + later requests): the judge gets it as today,
    with no message added twice."""
    _seed(tmp_path, instructions=_instructions(EXPORT))
    recipe_path = tmp_path / ".besser_recipe.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    recipe["scope_authority"] = ledger.original_request(_instructions(EXPORT))
    recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
    client = _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False})
    composed = _instructions(EXPORT, LATEST)
    orch = _orchestrator(tmp_path, client, instructions=composed)

    authority = _judged_authority(orch, monkeypatch)

    assert authority == composed
    shown = ledger.original_request(authority)
    assert shown.count(ORIGINAL) == shown.count(EXPORT) == shown.count(LATEST) == 1


def _run_step(root, monkeypatch, message):
    """One modify run of a chain on ``root`` sent ``message`` alone; returns the authority the
    judge got, after the run saved its recipe."""
    client = _Client({"requirements": [{"text": f"Asked: {message}", "kind": "action"}], "replaces": [],
                      "continues_earlier_work": False})
    orch = _orchestrator(root, client, instructions=message)
    authority = _judged_authority(orch, monkeypatch)
    orch._save_recipe(message, elapsed=1.0)
    return ledger.original_request(authority)


def test_the_authority_accumulates_over_a_chain_of_bare_follow_ups(tmp_path, monkeypatch):
    """The recipe's history keeps 300 characters of each request, so the chain's authority is
    recorded whole under its own key: step 3 is judged against steps 1 and 2 and its own message,
    each once; a message sent again is not added twice."""
    _seed(tmp_path)  # step 1, a create run's recipe: its request alone

    step2 = _run_step(tmp_path, monkeypatch, EXPORT)
    recipe = json.loads((tmp_path / ".besser_recipe.json").read_text(encoding="utf-8"))
    step3 = _run_step(tmp_path, monkeypatch, LATEST)
    again = _run_step(tmp_path, monkeypatch, LATEST)  # the same message sent again (a retry)

    assert recipe["instructions"] == EXPORT
    assert recipe["scope_authority"] == step2 == ledger.original_request(_instructions(EXPORT))
    assert step3 == again == ledger.original_request(_instructions(EXPORT, LATEST))
    assert step3.count(ORIGINAL) == step3.count(EXPORT) == step3.count(LATEST) == 1


def test_a_resumed_modify_run_keeps_the_previous_authority(tmp_path):
    _seed(tmp_path, instructions=EXPORT)
    recipe_path = tmp_path / ".besser_recipe.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    recipe["scope_authority"] = ledger.original_request(_instructions(EXPORT))
    recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
    orch = _orchestrator(tmp_path, _Client(), instructions=LATEST)
    state = json.loads(json.dumps(orch._modify_checkpoint_state()))
    resumed = LLMOrchestrator(llm_client=_Client(), domain_model=_model(), output_dir=str(tmp_path),
                              enable_tracing=False, enable_checkpointing=False)
    resumed._instructions = LATEST

    resumed._restore_modify_state(state)

    assert resumed._judge_scope_authority() == orch._judge_scope_authority()
    assert ledger.original_request(resumed._judge_scope_authority()) == ledger.original_request(
        _instructions(EXPORT, LATEST))


def test_a_cancelled_edit_carries_the_authority_to_the_next_edit(tmp_path):
    """A cancelled edit's recipe carries the last completed run's ledger; its authority goes with it."""
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import _recipe_ledgers
    _seed(tmp_path, instructions=EXPORT)
    recipe_path = tmp_path / ".besser_recipe.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    recipe["scope_authority"] = ledger.original_request(_instructions(EXPORT))
    recipe_path.write_text(json.dumps(recipe), encoding="utf-8")

    _, carried = _recipe_ledgers(str(tmp_path))

    assert carried["scope_authority"] == recipe["scope_authority"]
    assert carried["instructions"] == EXPORT


def test_the_composed_authority_is_bounded_and_drops_the_oldest_later_request_first():
    from besser.spec_driven_agent.planning.specification import MAX_SPECIFICATION_CHARS
    oldest, older = "A" * 30_000, "B" * 30_000
    previous = ledger.original_request(_instructions(oldest, older))
    newest = "C" * 10_000

    authority = ledger.judge_scope_authority(newest, previous)

    assert len(authority) <= MAX_SPECIFICATION_CHARS
    assert ledger.later_messages(authority) == [older, newest]
    assert authority.startswith(ORIGINAL)


# ------------------------------------------------------------------ a verdict the judge did not return


# judge_coverage's padding, as the mocked judge returns it (the real one: _judge_by_round below).
PADDED = {"status": "unverified", "evidence": "", "note": "no verdict returned", ledger.NO_VERDICT: True}


def _touch_the_app_entry(root):
    """An edit to main_api.py, which mounts every router: R1 and R2 rest on it, so both are judged again."""
    _write(root, "backend/main_api.py", MAIN_API_PY + "\n# health check below\n")


def test_an_implemented_requirement_the_judge_skipped_on_unchanged_files_keeps_its_verdict(run):
    """s34 CRM chain 1, i04: 11 requirements implemented when the previous run ended came back
    only as judge_coverage's padding ("no verdict returned", no evidence) and became "requirement
    unverified ... It was implemented when the previous run ended" warnings, then still-open ones."""
    _touch_the_app_entry(run.root)
    run.answers.update({1: dict(PADDED), 2: dict(PADDED)})

    issues = run.orch._collect_requirement_issues()

    assert 2 in run.calls[0], "R2 was not judged again"
    assert _about(issues, 2) == [] and _about(issues, 1) == []
    r2 = next(item for item in run.orch._requirement_verdicts if item["id"] == 2)
    assert r2["status"] == "implemented"
    assert r2["evidence"] == PREVIOUS[1]["evidence"]


def test_an_implemented_requirement_the_judge_skipped_after_its_cited_file_changed_is_unverified(run):
    _write(run.root, "backend/routers/customers.py", CUSTOMERS_PY + "\ndef count_customers():\n    return 0\n")
    run.answers[2] = dict(PADDED)

    [r2] = _about(run.orch._collect_requirement_issues(), 2)

    assert r2.startswith("requirement unverified: R2")
    assert "implemented when the previous run ended" in r2


@pytest.mark.parametrize("answer", [
    {"status": "missing", "evidence": "", "note": "list_customers is not mounted"},
    {"status": "partial", "evidence": "", "note": "only some customers",
     ledger.COUNTEREXAMPLE: {"route": "GET /customers", "observed": "[]", "expected": "the customers"}},
    {"status": "unverified", "evidence": "", "note": "the router file was not shown"},
])
def test_a_judge_answer_on_unchanged_files_is_never_replaced_by_the_previous_verdict(run, answer):
    _touch_the_app_entry(run.root)
    run.answers[2] = answer

    issues = run.orch._collect_requirement_issues()

    r2 = next(item for item in run.orch._requirement_verdicts if item["id"] == 2)
    assert r2["status"] != "implemented"
    assert _about(issues, 2)


_REAL_JUDGE = ledger.judge_coverage
R1_CITED = {"status": "implemented", "evidence": [{"path": "backend/routers/orders.py", "line": "if order.quantity < 1:"}]}


def _judge_by_round(monkeypatch, rounds):
    """The real ``judge_coverage``, whose model answers its n-th call with ``rounds[n]`` ({id: answer});
    an id an answer leaves out gets judge_coverage's own padding."""
    real_call = ledger._call_with_tool
    asked = []

    def call(llm_client, system, prompt, tool, **kwargs):
        if tool["name"] != ledger._SUBMIT_VERDICTS_TOOL["name"]:
            return real_call(llm_client, system, prompt, tool, **kwargs)
        answers = rounds[min(len(asked), len(rounds) - 1)]
        asked.append(prompt)
        return {"verdicts": [{"id": rid, "note": "", "evidence": "", **answer} for rid, answer in answers.items()]}

    monkeypatch.setattr(ledger, "judge_coverage", _REAL_JUDGE)
    monkeypatch.setattr(ledger, "_call_with_tool", call)
    return asked


@pytest.mark.parametrize("first", [
    # Only the confirming re-judge skipped it: the first judge's counterexample must not be hidden.
    {"status": "partial", "note": "only some customers",
     ledger.COUNTEREXAMPLE: {"operation": "GET /customers", "outcome": "returns an empty list, not the customers"}},
    # The first judge's own unverified, which the re-judge then skipped.
    {"status": "unverified", "note": "the router file was not shown"},
])
def test_a_first_judgment_the_re_judge_skipped_is_never_replaced_by_the_previous_verdict(run, monkeypatch, first):
    _touch_the_app_entry(run.root)
    asked = _judge_by_round(monkeypatch, [{1: R1_CITED, 2: first}, {4: {"status": "missing", "note": "not done"}}])

    issues = run.orch._collect_requirement_issues()

    assert len(asked) >= 2, "R2 was not judged again"
    r2 = next(item for item in run.orch._requirement_verdicts if item["id"] == 2)
    assert r2["status"] != "implemented", r2["note"]
    assert _about(issues, 2)


def test_a_re_judge_answer_a_later_round_skipped_is_never_replaced_by_the_previous_verdict(run, monkeypatch):
    """The first judge skipped R2; the re-judge's first round answered it, naming a file that round did
    not show; its second round skipped it. One judge answered: that answer is not the padding."""
    _touch_the_app_entry(run.root)
    asked = _judge_by_round(monkeypatch, [
        {1: R1_CITED},
        {2: {"status": "unverified", "note": "the report service decides it",
             "inspection_paths": ["backend/services/reports.py"]},
         4: {"status": "missing", "note": "not done", "inspection_paths": ["backend/services/reports.py"]}},
        {4: {"status": "missing", "note": "not done"}}])

    run.orch._collect_requirement_issues()

    assert len(asked) == 3, "the re-judge had no second round"
    r2 = next(item for item in run.orch._requirement_verdicts if item["id"] == 2)
    assert r2["status"] != "implemented", r2["note"]


def test_an_implemented_requirement_both_judges_skipped_keeps_its_verdict(run, monkeypatch):
    """The cascade guard through the real padding: no judge answered R2 this run."""
    _touch_the_app_entry(run.root)
    _judge_by_round(monkeypatch, [{1: R1_CITED}, {4: {"status": "missing", "note": "not done"}}])

    issues = run.orch._collect_requirement_issues()

    r2 = next(item for item in run.orch._requirement_verdicts if item["id"] == 2)
    assert r2["status"] == "implemented" and _about(issues, 2) == []


def test_a_requirement_the_new_message_replaces_never_keeps_its_previous_verdict(run):
    """The previous verdict answered the old text: a skipped replaced requirement is not kept."""
    run.orch._instructions = _instructions("Remove the customer list, nobody uses it.")
    run.client.reply = {"requirements": [{"text": "The app has no customer list", "kind": "absence"}],
                        "replaces": [2], "continues_earlier_work": False}
    _touch_the_app_entry(run.root)
    run.answers[2] = dict(PADDED)

    issues = run.orch._collect_requirement_issues()

    r2 = next(item for item in run.orch._requirement_verdicts if item["id"] == 2)
    assert r2["status"] != "implemented"
    [changed] = _about(issues, 2)
    assert changed.startswith("requirement changed by your newest message: R2")


def test_a_failed_follow_up_extraction_falls_back_to_the_whole_request(tmp_path, monkeypatch):
    _seed(tmp_path)
    orch = _orchestrator(tmp_path, _Client({"unexpected": True}))
    extracted = []
    monkeypatch.setattr(ledger, "extract_requirements",
                        lambda instructions, client, **kw: extracted.append(instructions) or [{"id": 1, **NEW}])

    orch._extract_requirements(orch._instructions)

    assert extracted == [INSTRUCTIONS]
    assert orch._requirements == [{"id": 1, **NEW}] and orch._previous_verdicts is None


def test_a_new_requirement_with_the_text_of_an_open_one_is_judged_as_this_runs(run):
    run.client.reply = {"requirements": [{"text": PREVIOUS[2]["text"], "kind": "computed"}],
                        "replaces": [], "continues_earlier_work": False}
    run.answers.pop(4)

    issues = run.orch._collect_requirement_issues()

    assert 4 in sum(run.calls, [])
    [r4] = _about(issues, 4)
    assert r4.startswith("requirement: R4") and _classify_issue(r4).severity == "blocker"


# ------------------------------------------------------------------ what is judged


def test_only_the_new_request_and_the_requirements_on_changed_files_are_judged(run):
    """orders.py changed: R1 (cited there) and the new R4 are judged; R2 and R3 are not."""
    _fix_the_reported_error(run.root)

    run.orch._collect_requirement_issues()

    assert run.calls == [[1, 4]]


def test_a_requirement_the_previous_run_left_open_is_reported_not_repaired(run):
    _fix_the_reported_error(run.root)
    run.answers[1] = {"status": "implemented",
                      "evidence": [{"path": "backend/routers/orders.py", "line": "if order.quantity < 1:"}]}

    issues = run.orch._collect_requirement_issues()

    [open_item] = _about(issues, 3)
    assert open_item.startswith("requirement still open from the previous run: R3")
    assert _classify_issue(open_item).severity == "warning"
    assert not is_completion_issue(_classify_issue(open_item))
    assert _blockers(issues) == []
    [r3] = [item for item in run.orch._requirement_verdicts if item["id"] == 3]
    assert r3["status"] == "missing" and r3[ledger.INHERITED]


def test_a_requirement_left_open_and_still_open_after_its_files_changed_is_still_inherited(run):
    _write(run.root, "backend/services/reports.py", REPORTS_PY.replace("return 0", "return -1"))

    issues = run.orch._collect_requirement_issues()

    assert run.calls[0] == [3, 4]
    [open_item] = _about(issues, 3)
    assert open_item.startswith("requirement still open from the previous run: R3")


def test_a_requirement_the_run_broke_is_a_blocker(run):
    _write(run.root, "backend/routers/customers.py", CUSTOMERS_PY.replace("def list_customers():", "def _gone():"))

    issues = run.orch._collect_requirement_issues()

    [broken] = _about(issues, 2)
    assert broken.startswith("requirement: R2") and _classify_issue(broken).severity == "blocker"
    assert "implemented when the previous run ended" in broken


def test_the_new_request_unmet_is_a_blocker(run):
    run.answers.pop(4)

    issues = run.orch._collect_requirement_issues()

    [new] = _about(issues, 4)
    assert _classify_issue(new).severity == "blocker"


def test_a_recorded_implemented_whose_citation_no_longer_matches_is_judged_and_can_regress(tmp_path, monkeypatch):
    previous = json.loads(json.dumps(PREVIOUS))
    previous[1]["evidence"] = [{"path": "backend/routers/customers.py", "line": "def all_customers():"}]
    _seed(tmp_path, previous=previous)
    orch = _orchestrator(tmp_path, _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False}))
    calls = []
    monkeypatch.setattr(ledger, "judge_coverage", lambda reqs, digest, client, **kw: calls.append(
        [r["id"] for r in reqs]) or [{**r, "note": "", "evidence": "", "status": "missing"} for r in reqs])
    _write(tmp_path, "backend/routers/customers.py", CUSTOMERS_PY.replace("def list_customers():", "def _gone():"))

    issues = orch._collect_requirement_issues()

    assert 2 in calls[0]
    [r2] = _about(issues, 2)
    assert r2.startswith("requirement: R2") and "implemented when the previous run ended" in r2


def test_the_incomplete_extraction_marker_is_never_inherited(tmp_path, monkeypatch):
    marker = {"id": 4, "text": ledger._EXTRACTION_INCOMPLETE, "kind": "verification", "status": "unverified",
              "evidence": "", "note": ""}
    _seed(tmp_path, previous=[*PREVIOUS, marker])
    orch = _orchestrator(tmp_path, _Client({"requirements": [], "replaces": [], "continues_earlier_work": False}))
    monkeypatch.setattr(ledger, "judge_coverage", lambda reqs, digest, client, **kw: [
        {**r, "note": "", "evidence": "", "status": "unverified"} for r in reqs])

    issues = orch._collect_requirement_issues()

    [gate] = _about(issues, 4)
    # Not confirmed here, never re-labelled as a requirement still open from the previous run.
    assert gate.startswith("requirement unverified: R4") and _classify_issue(gate).severity == "warning"


# ------------------------------------------------------------------ the recipe it reads


def test_malformed_recorded_verdicts_are_skipped_not_fatal(tmp_path):
    previous = [*json.loads(json.dumps(PREVIOUS)),
                {"id": 4, "text": "Bad shape", "kind": 7, "status": "missing", "evidence": {"path": 1},
                 "inspection_paths": 5, "note": None},
                {"id": "5", "text": "no int id", "status": "missing"}, "not a verdict", None]
    _seed(tmp_path, previous=previous)

    orch = _orchestrator(tmp_path, _Client())

    assert [item["id"] for item in orch._previous_verdicts] == [1, 2, 3, 4]
    assert orch._previous_verdicts[3]["evidence"] == "" and orch._previous_verdicts[3]["inspection_paths"] == []


def test_a_recipe_that_cannot_be_used_falls_back_to_the_whole_request(tmp_path, monkeypatch):
    _seed(tmp_path)

    def broken(recorded, output_dir):
        raise ValueError("unexpected recipe")

    monkeypatch.setattr("besser.spec_driven_agent.pipeline.modify_run.previous_run_verdicts", broken)
    assert _orchestrator(tmp_path, _Client())._previous_verdicts is None


def test_the_carried_requirements_are_capped(tmp_path):
    previous = [{"id": n, "text": f"Requirement {n}", "kind": "rule", "status": "missing", "evidence": "",
                 "note": ""} for n in range(1, MAX_REQUIREMENTS + 50)]
    _seed(tmp_path, previous=previous)

    assert len(_orchestrator(tmp_path, _Client())._previous_verdicts) == MAX_REQUIREMENTS


def test_the_editor_ledger_takes_previous_verdicts_by_text_not_by_number(tmp_path, monkeypatch):
    _seed(tmp_path)
    stated = [{"id": "a", "text": "Orders can be exported as CSV", "kind": "action"},
              {"id": "b", "text": PREVIOUS[2]["text"], "kind": "computed"}]
    orch = _orchestrator(tmp_path, _Client(), instructions=ORIGINAL, stated_requirements=stated)
    monkeypatch.setattr(ledger, "judge_coverage", lambda reqs, digest, client, **kw: [
        {**r, "note": "", "evidence": "", "status": "missing"} for r in reqs])

    issues = orch._collect_requirement_issues()

    [export] = [issue for issue in issues if "exported as CSV" in issue]
    assert export.startswith("requirement: R1") and _classify_issue(export).severity == "blocker"
    [report] = [issue for issue in issues if PREVIOUS[2]["text"] in issue]
    assert report.startswith("requirement still open from the previous run: R2")


# ------------------------------------------------------------------ what is planned
# An edit asking for two small changes was handed every requirement of its base run as open work:
# the planner re-planned features the base run had delivered and verified, and the edit worked
# through them for twenty minutes. Only the request's own requirements and what the base left
# unmet are work; the rest is shown as delivered, and Phase 3 still judges the whole ledger.

PLANNED_HEADING = "## Requirements the user stated (each is verified after generation)\n\n"
DELIVERED_LINE = "Delivered by the previous run"


def _planner_ids(orch):
    """The requirement ids the planner gets as work, and those it gets as delivered."""
    text = orch._planner_instructions(orch._instructions)
    stated = text.split(PLANNED_HEADING, 1)[1] if PLANNED_HEADING in text else ""
    work, _, delivered = stated.partition(DELIVERED_LINE)

    def ids(block):
        return [int(found.group(1)) for found in re.finditer(r"^R(\d+)\. ", block, re.M)]
    return ids(work), ids(delivered)


def test_an_edit_plans_its_request_and_what_the_previous_run_left_open(run):
    work, delivered = _planner_ids(run.orch)

    assert work == [3, 4]
    assert delivered == [1, 2]
    assert [item["id"] for item in run.orch._requirements_to_judge()][:4] == [1, 2, 3, 4]


def test_the_phase2_prompt_shows_the_delivered_requirements_as_delivered(run):
    run.orch._planner_instructions(run.orch._instructions)

    rendered = run.orch._rendered_requirements(run.orch._requirements_for_validation())

    work, _, delivered = rendered.partition(DELIVERED_LINE)
    assert re.findall(r"^R(\d+)\. ", work, re.M) == ["3", "4"]
    assert re.findall(r"^R(\d+)\. ", delivered, re.M) == ["1", "2"]


def test_the_planning_call_records_what_it_handed_over_as_delivered(run, monkeypatch):
    import besser.spec_driven_agent.pipeline.orchestrator as orchestrator_module
    from tests.spec_driven_agent.test_gap_planner_knows_the_target import _EndsTurn

    run.orch._extract_requirements(run.orch._instructions)
    run.orch.client = _EndsTurn()
    run.orch.max_turns = 1
    seen, written = {}, []
    monkeypatch.setattr(orchestrator_module, "analyze_gaps_via_llm", lambda **kwargs: seen.update(kwargs))
    monkeypatch.setattr(run.orch._trace, "write", lambda event, **fields: written.append((event, fields)))

    run.orch._run_phase2(run.orch._instructions)

    [planning] = [fields for _, fields in written if fields.get("purpose") == "gap_analysis"]
    assert planning["delivered_requirements"] == [1, 2]
    assert DELIVERED_LINE in seen["instructions"]


@pytest.mark.parametrize("continues", [False, True])
def test_a_delivered_requirement_the_new_message_changes_is_planned(run, continues):
    run.orch._instructions = _instructions("Remove the customer list, nobody uses it.")
    run.client.reply = {"requirements": [{"text": "The app has no customer list", "kind": "absence"}],
                        "replaces": [2], "continues_earlier_work": continues}

    work, delivered = _planner_ids(run.orch)

    assert work == [2, 3, 4] and delivered == [1]
    rendered = run.orch._rendered_requirements(run.orch._requirements_for_validation())
    assert re.findall(r"^R(\d+)\. ", rendered.partition(DELIVERED_LINE)[2], re.M) == ["1"]


def test_a_requirement_an_earlier_message_retired_is_planned_not_delivered(tmp_path):
    """An earlier edit asked to remove the customer list and did not get to it: its R2 is still
    implemented but retired, and the removal (R4) is open. Neither is work done."""
    previous = json.loads(json.dumps(PREVIOUS))
    previous[1][ledger.RETIRED_IN_RUN] = "e" * 32
    previous.append({"id": 4, "text": "The app has no customer list", "kind": "absence", "status": "missing",
                     "evidence": "", "note": "", "inspection_paths": ["backend/routers/customers.py"]})
    removal = _instructions("Remove the customer list.")
    _seed(tmp_path, previous=previous, instructions=removal)
    orch = _orchestrator(tmp_path, _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False}),
                         instructions=removal + f"\n\n{ledger.LATER_REQUEST_MARKER}\n\n{LATEST}")

    work, delivered = _planner_ids(orch)

    assert work == [2, 3, 4, 5] and delivered == [1]
    # Its old form is no work: the planner is told the newer request won.
    planned = orch._planner_instructions(orch._instructions)
    assert re.search(r"^R2\. .*do not bring back what they removed\)$", planned, re.M)


def _with_recipe_key(root, key, value):
    recipe_path = root / ".besser_recipe.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    recipe[key] = value
    recipe_path.write_text(json.dumps(recipe), encoding="utf-8")


def test_a_cancelled_edits_carried_ledger_plans_everything(tmp_path):
    """The carried verdicts were given on the tree before the cancelled edit changed it."""
    from besser.spec_driven_agent.run_recap import CARRIED_REQUIREMENTS
    _seed(tmp_path, previous=[], instructions=EXPORT)
    _with_recipe_key(tmp_path, CARRIED_REQUIREMENTS, {"instructions": ORIGINAL, "requirements": PREVIOUS})
    orch = _orchestrator(tmp_path, _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False}),
                         instructions=EXPORT)

    work, delivered = _planner_ids(orch)

    assert work == [1, 2, 3, 4] and delivered == []


def test_a_repository_with_commits_since_its_run_plans_everything(tmp_path):
    from besser.spec_driven_agent.run_recap import COMMITS_SINCE_RUN
    _seed(tmp_path)
    _with_recipe_key(tmp_path, COMMITS_SINCE_RUN, [{"sha": "a" * 40, "message": "Edit the list", "author": "x"}])
    orch = _orchestrator(tmp_path, _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False}))

    work, delivered = _planner_ids(orch)

    assert work == [1, 2, 3, 4] and delivered == []


@pytest.mark.parametrize("change", [
    {"removed": ("Order.quantity",)}, {"renamed": (("Order.quantity", "Order.amount"),)},
    {"added": ("Order.note",), "changes": ("Order.note added",)}, "model sync"])
def test_a_model_change_plans_everything(run, change):
    """A requirement cited only in a frontend file keeps its fingerprint when the backend it calls
    is regenerated from the changed model."""
    from besser.spec_driven_agent.planning.model_change import ModelChange
    if change == "model sync":
        run.orch._model_sync_deltas = {"classes": [{"name": "Invoice"}]}
    else:
        run.orch._model_change = ModelChange(**{"verdict": "small", "basis": "full", "gone": 0.0,
                                               "removed": (), "added": (), **change})

    work, delivered = _planner_ids(run.orch)

    assert work == [1, 2, 3, 4] and delivered == []


def test_an_unchanged_model_keeps_the_split(run):
    from besser.spec_driven_agent.planning.model_change import ModelChange
    run.orch._model_change = ModelChange("small", "full", 0.0, (), ())

    assert _planner_ids(run.orch) == ([3, 4], [1, 2])


def test_a_resumed_edit_keeps_whether_the_verdicts_were_given_on_its_tree(run):
    from besser.spec_driven_agent.run_recap import COMMITS_SINCE_RUN
    _with_recipe_key(run.root, COMMITS_SINCE_RUN, [{"sha": "a" * 40, "message": "Edit", "author": "x"}])
    run.orch._previous_verdicts = run.orch._load_previous_verdicts()
    run.orch._extract_requirements(run.orch._instructions)
    resumed = LLMOrchestrator(llm_client=_Client(), domain_model=_model(), output_dir=str(run.root),
                              enable_tracing=False, enable_checkpointing=False)
    resumed._restore_modify_state(json.loads(json.dumps(run.orch._modify_checkpoint_state())))
    resumed._requirements = run.orch._requirements

    assert resumed._split_delivered(resumed._requirements_for_validation())[1] == []
    resumed._previous_verdicts_on_seed = True
    resumed._restore_modify_state(json.loads(json.dumps(run.orch._modify_checkpoint_state())))
    assert resumed._previous_verdicts_on_seed is False


def test_a_rejected_model_rule_judged_implemented_before_is_planned(tmp_path):
    """Only the carried ledger items are delivered: a requirement derived from the model is re-derived
    each run and seeded as its own checklist item."""
    _seed(tmp_path)
    client = _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False})
    orch = _orchestrator(tmp_path, client)
    orch.domain_model.conversion_issues = [{"id": "c1", "name": "positive_quantity", "context": "Order",
                                            "kind": "constraint", "expression": "self.quantity > 0",
                                            "reason": "unsupported", "source": {}}]
    [rule] = orch._requirements_for_validation()
    _seed(tmp_path, previous=[*PREVIOUS, {"id": 4, "text": rule["text"], "kind": "rule", "status": "implemented",
                                          "evidence": [{"path": "backend/routers/orders.py",
                                                        "line": "if order.quantity < 1:"}], "note": ""}])
    orch._previous_verdicts = orch._load_previous_verdicts()

    work, delivered = _planner_ids(orch)

    assert [item["id"] for item in orch._previous_verdicts if item["status"] == "implemented"] == [1, 2, 5]
    assert work == [3, 4, 5] and delivered == [1, 2]


def test_a_delivered_requirement_whose_files_changed_since_is_planned(run):
    """A file it rests on changed before planning (the regeneration, the model sync): not known delivered."""
    _write(run.root, "backend/routers/customers.py", CUSTOMERS_PY + "\n# regenerated\n")

    work, delivered = _planner_ids(run.orch)

    assert work == [2, 3, 4] and delivered == [1]


def test_a_recorded_implemented_whose_citation_no_longer_matches_is_planned(tmp_path):
    previous = json.loads(json.dumps(PREVIOUS))
    previous[1]["evidence"] = [{"path": "backend/routers/customers.py", "line": "def all_customers():"}]
    _seed(tmp_path, previous=previous)
    orch = _orchestrator(tmp_path, _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False}))

    work, delivered = _planner_ids(orch)

    assert work == [2, 3, 4] and delivered == [1]


@pytest.mark.parametrize("status", ["partial", "unverified"])
def test_a_requirement_the_previous_run_left_partial_or_unverified_is_planned(tmp_path, status):
    previous = json.loads(json.dumps(PREVIOUS))
    previous[0]["status"] = status
    _seed(tmp_path, previous=previous)
    orch = _orchestrator(tmp_path, _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False}))

    work, delivered = _planner_ids(orch)

    assert work == [1, 3, 4] and delivered == [2]


def test_a_base_without_recorded_verdicts_plans_the_whole_ledger_as_before(tmp_path):
    """An imported repository or an older recipe records no verdict: every requirement is work."""
    _seed(tmp_path, previous=[])
    orch = _orchestrator(tmp_path, _Client({"requirements": [NEW, {"text": "Customers can be listed",
                                                                   "kind": "action"}]}))

    text = orch._planner_instructions(orch._instructions)

    assert text == f"{INSTRUCTIONS}\n\n{PLANNED_HEADING}R1. {NEW['text']}\nR2. Customers can be listed"


def test_a_create_run_hands_the_planner_the_ledger_unchanged(tmp_path):
    orch = LLMOrchestrator(llm_client=_Client(), domain_model=_model(), output_dir=str(tmp_path),
                           enable_tracing=False, enable_checkpointing=False)
    orch._requirements = [{"id": 1, **NEW}, {"id": 2, "text": "Customers can be listed", "kind": "action"}]

    text = orch._planner_instructions(ORIGINAL)

    assert text == f"{ORIGINAL}\n\n{PLANNED_HEADING}R1. {NEW['text']}\nR2. Customers can be listed"
    assert orch._rendered_requirements(orch._requirements) == ledger.render_requirements(orch._requirements)


# ------------------------------------------------------------------ create runs, resume, report


def test_a_create_run_extracts_and_judges_the_whole_request(tmp_path, monkeypatch):
    _write(tmp_path, "backend/routers/orders.py", ORDERS_PY)
    orch = LLMOrchestrator(llm_client=_Client(), domain_model=_model(), output_dir=str(tmp_path),
                           enable_tracing=False, enable_checkpointing=False)
    orch._instructions = INSTRUCTIONS
    extracted = []
    monkeypatch.setattr(ledger, "extract_requirements",
                        lambda instructions, client, **kw: extracted.append(instructions) or [{"id": 1, **NEW}])

    orch._extract_requirements(orch._instructions)

    assert extracted == [INSTRUCTIONS]


def test_a_resumed_modify_run_keeps_what_it_carried(run):
    run.orch._extract_requirements(run.orch._instructions)
    state = json.loads(json.dumps(run.orch._modify_checkpoint_state()))
    resumed = LLMOrchestrator(llm_client=_Client(), domain_model=_model(), output_dir=str(run.root),
                              enable_tracing=False, enable_checkpointing=False)
    resumed._instructions = run.orch._instructions
    resumed._generator_used = run.orch._generator_used
    resumed._restore_modify_state(state)
    resumed._requirements = json.loads(json.dumps(run.orch._requirements))

    resumed._collect_requirement_issues()

    assert 3 not in sum(run.calls, []), "a requirement carried before the resume was judged again"


def test_the_report_says_the_open_item_is_from_the_previous_run(run):
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import build_verification_report

    run.orch._collect_requirement_issues()
    recipe = {"requirements": ledger.without_fingerprints(run.orch._requirement_verdicts)}

    report = build_verification_report(recipe)

    [r3] = [item for item in report.shippedUnenforced if item.id == "R3"]
    assert r3.why.startswith("open since the previous run")


def test_a_modify_run_judges_its_request_and_its_changes_only(tmp_path, monkeypatch):
    """Through ``modify()``: the fix edits orders.py; the open report requirement is not a blocker."""
    _seed(tmp_path)
    client = _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False})
    orch = LLMOrchestrator(llm_client=client, domain_model=_model(), output_dir=str(tmp_path),
                           enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False)
    calls, found = [], {}

    def judge(requirements, digest, client, **kwargs):
        calls.append([item["id"] for item in requirements])
        cited = {1: "if order.quantity < 1:", 2: "def list_customers():", 4: "if order.quantity is None:"}
        return [{**item, "note": "", "status": "implemented" if item["id"] in cited else "missing",
                 "evidence": [{"path": "backend/routers/orders.py" if item["id"] != 2 else
                               "backend/routers/customers.py", "line": cited[item["id"]]}]
                 if item["id"] in cited else ""} for item in requirements]

    monkeypatch.setattr(ledger, "judge_coverage", judge)
    for name in ("_route_modify_request", "_derive_and_apply_model_deltas", "_regenerate_generated_files",
                 "_create_snapshot", "_save_recipe", "_remove_snapshot"):
        monkeypatch.setattr(orch, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(orch, "_validate_phase1_output", lambda: [])
    monkeypatch.setattr(orch, "_run_phase2", lambda instructions, extra_issues=None: _fix_the_reported_error(tmp_path))
    monkeypatch.setattr(orch, "_run_phase3_validation",
                        lambda: found.update(issues=orch._collect_requirement_issues()))

    orch.modify(INSTRUCTIONS)

    assert calls == [[1, 4]]
    assert _blockers(found["issues"]) == []
    assert any(issue.startswith("requirement still open from the previous run: R3") for issue in found["issues"])


@pytest.mark.parametrize("rid, before", [(2, "implemented"), (3, "missing")])
def test_a_changed_requirement_says_whether_it_was_implemented_before(run, rid, before):
    """A deliberate change and a break both read 'changed': the note tells which one was working."""
    run.client.reply = {"requirements": [], "replaces": [rid], "continues_earlier_work": False}
    _write(run.root, "backend/routers/customers.py", CUSTOMERS_PY.replace("def list_customers():", "def _x():"))
    _write(run.root, "backend/services/reports.py", REPORTS_PY.replace("return 0", "return -1"))

    [changed] = _about(run.orch._collect_requirement_issues(), rid)

    assert changed.startswith(f"requirement changed by your newest message: R{rid}")
    assert ("It was implemented when the previous run ended." in changed) is (before == "implemented")


# ------------------------------------------------------------------ life cycle

EARLIER_RUN, THIS_RUN = "e" * 32, "f" * 32
# R3 was replaced by a message of an earlier run: its recipe recorded the run that retired it.
RETIRED_EARLIER = [*PREVIOUS[:2], {**PREVIOUS[2], ledger.RETIRED_IN_RUN: EARLIER_RUN}]


@pytest.mark.parametrize("continues", [False, True])
def test_a_requirement_an_earlier_message_replaced_stays_replaced(tmp_path, monkeypatch, continues):
    """The replaces list names only what the newest messages change, and the recipe kept no mark:
    one run later the replaced requirement was open again, and a blocker on a retry (pockindle,
    "delete EUR overview" after "six cards in this order", as built on 8.10.1)."""
    _seed(tmp_path, previous=RETIRED_EARLIER)
    client = _Client({"requirements": [] if continues else [NEW], "replaces": [], "continues_earlier_work": continues})
    orch = _orchestrator(tmp_path, client, instructions=_instructions(RETRY if continues else LATEST))
    monkeypatch.setattr(ledger, "judge_coverage", lambda requirements, digest, client, **kwargs: [
        {**item, "note": "", "evidence": "", "status": "missing"} for item in requirements])

    issues = orch._collect_requirement_issues()

    [r3] = _about(issues, 3)
    assert r3.startswith("requirement changed by an earlier message: R3")
    assert _classify_issue(r3).severity == "warning"


def test_each_requirement_records_when_it_came_in_was_last_judged_and_was_retired(run):
    """quizapplication's ledger went from some requirements to 0 between runs, and nothing in a
    recipe said when a requirement first appeared, was last judged or was dropped."""
    recipe_path = run.root / ".besser_recipe.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    for item in recipe["requirements"]:
        item.update({ledger.INTRODUCED_IN_RUN: EARLIER_RUN, ledger.LAST_JUDGED_IN_RUN: EARLIER_RUN})
    recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
    run.orch._previous_verdicts = run.orch._load_previous_verdicts()
    run.client.reply = {"requirements": [NEW], "replaces": [2], "continues_earlier_work": False}
    _fix_the_reported_error(run.root)

    run.orch._collect_requirement_issues()
    recorded = {item["id"]: item for item in ledger.with_life_cycle(
        run.orch._requirement_verdicts, run.orch._previous_verdicts, THIS_RUN, run.orch._replaced_ids)}

    assert recorded[2][ledger.INTRODUCED_IN_RUN] == EARLIER_RUN
    assert recorded[2][ledger.RETIRED_IN_RUN] == THIS_RUN
    assert recorded[4][ledger.INTRODUCED_IN_RUN] == THIS_RUN
    assert recorded[4][ledger.LAST_JUDGED_IN_RUN] == THIS_RUN
    assert ledger.RETIRED_IN_RUN not in recorded[4]
    assert recorded[3][ledger.LAST_JUDGED_IN_RUN] == EARLIER_RUN  # its files unchanged: not judged again


def test_a_met_requirement_a_newer_message_replaced_is_not_reported_as_implemented():
    """Run 519276c8 (2026-12-02) retired R2 "category is one of: seven values" for R23 (ten values),
    and its report still listed R2 as found in the code beside R23, counted among the results."""
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import build_verification_report

    cited = [{"path": "backend/models.py", "line": "Podcast = 'Podcast'"}]
    recipe = {"requirements": [
        {"id": 2, "text": "category is one of: seven values", "status": "implemented", "evidence": cited,
         "verification": "unverified", ledger.RETIRED_IN_RUN: THIS_RUN},
        {"id": 3, "text": "a report shows the monthly total", "status": "missing", "evidence": "",
         ledger.RETIRED_IN_RUN: THIS_RUN, ledger.CHANGED_LATER: True},
        {"id": 23, "text": "category is one of: ten values", "status": "implemented", "evidence": cited,
         "verification": "unverified"}]}

    report = build_verification_report(recipe)

    assert [item.id for item in report.foundInCode] == ["R23"]
    assert report.counts.foundInCode == 1 and report.counts.verified == 0


def test_what_the_request_removed_or_renamed_is_retired_not_reported_as_not_met():
    """A request that removed a part of the app reported each requirement and test workflow of that
    part as checked and not met, as a regression and again among the findings seen."""
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import build_verification_report

    recipe = {"requirements": [
        {"id": 3, "text": "a report shows the monthly total", "status": "missing", "evidence": "",
         ledger.RETIRED_IN_RUN: THIS_RUN, ledger.CHANGED_LATER: True},
        {"id": 4, "text": "orders can be exported", "status": "missing", "evidence": "",
         ledger.RETIRED_IN_RUN: EARLIER_RUN, ledger.CHANGED_LATER: True, ledger.CHANGED_EARLIER: True},
        {"id": 5, "text": "a customer has a name", "status": "missing", "evidence": ""}],
        "validation_issues": [
            {"severity": "warning", "message": "requirement changed by your newest message: R3 — a report shows "
                                               "the monthly total (missing)"},
            {"severity": "warning", "message": "requirement changed by an earlier message: R4 — orders can be "
                                               "exported (missing)"}],
        "api_scenarios_retired": [
            {"scenario_id": "report-flow", "last_status": "failed", "retired_by": "request",
             "reason": "this run's request removed or renamed Report, where it first fails"},
            {"scenario_id": "old-flow", "last_status": "passed", "reason": "replaced by new-flow"}]}

    report = build_verification_report(recipe)

    assert [item.id for item in report.shippedUnenforced] == ["R5"]
    assert report.advisory == []
    assert [item.id for item in report.notVerified if item.kind == "api_workflow"] == ["old-flow"]


# ------------------------------------------- what the model change removed or renamed

MODEL_EDIT = "Update the generated app with these model changes."
# Recorded shape: the requirement names a field the model change removed from the abstract parent class.
WITH_FAX = [PREVIOUS[0], {**PREVIOUS[1], "text": "Customers can be listed with their name and fax number"},
            PREVIOUS[2], {"id": 4, "text": "Suppliers have a fax number", "kind": "action", "status": "implemented",
                          "evidence": [{"path": "backend/routers/customers.py", "line": "def list_customers():"}],
                          "note": ""}]


def _fax_removed():
    from besser.spec_driven_agent.planning.model_change import compare_models

    def model(fax):
        return {"classes": {
            "Party": {"abstract": True, "parents": [], "attributes": {
                "name": {"type": "str"}, **({"fax": {"type": "str"}} if fax else {})}},
            "Customer": {"abstract": False, "parents": ["Party"], "attributes": {}},
            "Supplier": {"abstract": False, "parents": [], "attributes": {"fax": {"type": "str"}}}}}
    return compare_models(model(True), model(False))


@pytest.mark.parametrize("source", ["extracted", "editor"])
def test_a_requirement_naming_what_the_model_change_removed_is_retired_not_a_regression(
        tmp_path, monkeypatch, source):
    """A model edit removed an inherited attribute; the requirement naming it, judged partial, was a
    blocker that the next run 'completed' by adding the attribute back to the code."""
    _seed(tmp_path, previous=WITH_FAX)
    instructions = _instructions(MODEL_EDIT)
    stated = ([{"id": f"call-1:R{item['id']}", "text": item["text"], "kind": item["kind"]} for item in WITH_FAX]
              if source == "editor" else None)
    client = _Client({"requirements": [], "replaces": [], "continues_earlier_work": False})
    orch = _orchestrator(tmp_path, client, instructions=instructions, stated_requirements=stated,
                         followup_states_nothing_new=source == "editor")
    orch._model_change = _fax_removed()
    # The run removed the field from the code its requirements cite.
    _write(tmp_path, "backend/routers/customers.py", CUSTOMERS_PY.replace("return []", "return [None]"))
    monkeypatch.setattr(ledger, "judge_coverage", lambda requirements, digest, client, **kwargs: [
        {**item, "note": "", "evidence": "", "status": "partial",
         "counterexample": {"operation": "POST /customer/", "outcome": "fax is not part of the schema",
                            "expected": "stores the fax number"}}
        for item in requirements])

    issues = orch._collect_requirement_issues()

    [r2] = _about(issues, 2)
    assert r2.startswith("requirement changed by your newest message: R2")
    assert _classify_issue(r2).severity == "warning"
    assert orch._replaced_ids == {2}
    [r4] = _about(issues, 4)  # Suppliers' own fax is not the one removed
    assert _classify_issue(r4).severity == "blocker"
    recorded = {item["id"]: item for item in ledger.with_life_cycle(
        orch._requirement_verdicts, orch._previous_verdicts, THIS_RUN, orch._replaced_ids)}
    assert recorded[2][ledger.RETIRED_IN_RUN] == THIS_RUN and ledger.RETIRED_IN_RUN not in recorded[4]
    planned = orch._planner_instructions(instructions)
    assert re.search(r"^R2\. .*do not bring back what they removed\)$", planned, re.M)
    assert re.search(r"^R4\. Suppliers have a fax number$", planned, re.M)


def test_requirements_the_previous_run_never_judged_are_carried_and_judged_again(tmp_path, monkeypatch):
    """A previous run whose judge never answered records its requirements unverified with no
    evidence (run 2a886baa). The edit keeps that ledger, and judges them all again: no file
    hash makes one of them "unchanged since the last check"."""
    unjudged = [{"id": item["id"], "text": item["text"], "kind": item["kind"], "status": "unverified",
                 "evidence": "", "note": "not judged: the requirements check returned no verdict"}
                for item in PREVIOUS]
    _seed(tmp_path, previous=unjudged)
    orch = _orchestrator(tmp_path, _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False}))
    calls = []

    def judge(requirements, digest, client, **kwargs):
        calls.append([item["id"] for item in requirements])
        return [{**item, "note": "", "evidence": "", "status": "missing"} for item in requirements]

    monkeypatch.setattr(ledger, "judge_coverage", judge)
    orch._extract_requirements(orch._instructions)
    issues = orch._collect_requirement_issues()

    assert [item["text"] for item in orch._requirements] == [item["text"] for item in PREVIOUS] + [NEW["text"]]
    assert calls == [[1, 2, 3, 4]]
    assert [issue for issue in _blockers(issues)] == _about(issues, 4)


# Review of 863d17c6a (repro a_unjudged_carry_hides_regressions.py): requirements a judge-less run
# recorded "unverified / not judged" came back as unmet then, so a requirement this edit broke was
# "still open from the previous run" (a warning) where a judged run makes it a regression blocker.
_JUDGE_RETURNED_NOTHING = (
    "validation unverified: the requirements judge did not run completely (it returned no verdicts; coverage "
    "of the original specification has not been verified) - required verification was SKIPPED")
_NOT_JUDGED_BEFORE = "requirement the previous run did not judge, not tied to a file this edit changed:"
_NAMED = {1: "backend/routers/orders.py", 2: "backend/routers/customers.py", 3: "backend/services/reports.py",
          4: "backend/routers/orders.py"}


def _judgeless_first_run(root):
    """Run 1 extracted R1..R3 and its judge never answered; its own recipe writer records them."""
    _seed(root, previous=[])
    first = _orchestrator(root, _Client(), instructions=ORIGINAL)
    first._modify_mode = False
    first._requirements = [{"id": item["id"], "text": item["text"], "kind": item["kind"]} for item in PREVIOUS]
    first._validation_issues = [_classify_issue(_JUDGE_RETURNED_NOTHING)]
    first._save_recipe(ORIGINAL, 1.0)


def _edit_breaking_customers(root, monkeypatch, verdict):
    orch = _orchestrator(root, _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False}))
    _write(root, "backend/routers/customers.py", CUSTOMERS_PY.replace("def list_customers():", "def _gone():"))

    def judge(requirements, digest, client, **kwargs):
        return [{**item, "note": "", "evidence": "", **verdict(item["id"])} for item in requirements]

    monkeypatch.setattr(ledger, "judge_coverage", judge)
    orch._extract_requirements(orch._instructions)
    return orch, orch._collect_requirement_issues()


def test_a_requirement_the_previous_run_never_judged_blocks_when_this_edit_changed_its_files(tmp_path,
                                                                                             monkeypatch):
    _judgeless_first_run(tmp_path)
    orch, issues = _edit_breaking_customers(
        tmp_path, monkeypatch, lambda rid: {"status": "missing", "inspection_paths": [_NAMED[rid]]})

    assert [item["text"] for item in orch._requirements] == [item["text"] for item in PREVIOUS] + [NEW["text"]]
    assert _blockers(issues) == _about(issues, 2) + _about(issues, 4)
    assert "this run changed the files it names" in _about(issues, 2)[0]
    for rid in (1, 3):
        assert _about(issues, rid)[0].startswith(_NOT_JUDGED_BEFORE)
    assert not [issue for issue in issues if issue.startswith("requirement still open from the previous run:")]


def test_a_requirement_the_previous_run_never_judged_is_a_warning_when_no_changed_file_is_named(tmp_path,
                                                                                               monkeypatch):
    """A missing verdict usually names no file: nothing ties it to this edit, so it does not
    make the edit answer for the whole earlier request again (the 2026-11-19 scoping)."""
    _judgeless_first_run(tmp_path)
    _orch, issues = _edit_breaking_customers(tmp_path, monkeypatch, lambda rid: {"status": "missing"})

    assert _blockers(issues) == _about(issues, 4)
    assert all(_about(issues, rid)[0].startswith(_NOT_JUDGED_BEFORE) for rid in (1, 2, 3))


def test_a_judge_that_answers_nothing_again_does_not_block_on_requirements_never_judged(tmp_path, monkeypatch):
    _judgeless_first_run(tmp_path)
    _orch, issues = _edit_breaking_customers(tmp_path, monkeypatch, lambda rid: {
        "status": "unverified", "note": ledger.NO_VERDICT_NOTE, ledger.NO_VERDICT: True,
        "inspection_paths": [_NAMED[rid]]})

    assert not [issue for rid in (1, 2, 3) for issue in _blockers(_about(issues, rid))]


def test_a_requirement_no_judge_answered_in_two_runs_is_still_not_open_since_the_previous_one(tmp_path,
                                                                                            monkeypatch):
    """Run 1's judge never answered, the first edit's judge skipped R1..R3 too: the second edit
    must still not read them as unmet when the first edit ended."""
    _judgeless_first_run(tmp_path)
    first_edit, _issues = _edit_breaking_customers(tmp_path, monkeypatch, lambda rid: {
        "status": "unverified", "note": ledger.NO_VERDICT_NOTE, ledger.NO_VERDICT: True} if rid < 4
        else {"status": "missing"})
    first_edit._validation_issues = []
    first_edit._save_recipe(INSTRUCTIONS, 1.0)

    orch = _orchestrator(tmp_path, _Client({"requirements": [], "replaces": [], "continues_earlier_work": False}),
                         instructions=_instructions(LATEST, EXPORT))
    monkeypatch.setattr(ledger, "judge_coverage", lambda requirements, digest, client, **kwargs: [
        {**item, "note": "", "evidence": "", "status": "missing"} for item in requirements])
    orch._extract_requirements(orch._instructions)
    issues = orch._collect_requirement_issues()

    for rid in (1, 2, 3):
        assert _about(issues, rid)[0].startswith(_NOT_JUDGED_BEFORE)
    assert _about(issues, 4)[0].startswith("requirement still open from the previous run:")  # judged missing


def test_an_edit_stopped_before_its_judge_records_the_previous_verdicts_unchanged(tmp_path):
    """Repro b_stopped_edit_overwrites_previous_verdicts.py: the stopped edit recorded run 1's
    implemented verdicts, citations included, as "unverified / not judged"."""
    _seed(tmp_path)
    orch = _orchestrator(tmp_path, _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False}))
    orch._extract_requirements(orch._instructions)
    orch._validation_issues = [_classify_issue(_JUDGE_RETURNED_NOTHING)]

    orch._save_recipe(INSTRUCTIONS, 1.0)
    recorded = {item["id"]: item for item in
                json.loads((tmp_path / ".besser_recipe.json").read_text(encoding="utf-8"))["requirements"]}

    for previous in PREVIOUS:
        assert {key: recorded[previous["id"]][key] for key in ("text", "status", "evidence")} == {
            key: previous[key] for key in ("text", "status", "evidence")}
        assert not recorded[previous["id"]].get(ledger.NEVER_JUDGED)
    assert recorded[4]["status"] == "unverified" and recorded[4][ledger.NEVER_JUDGED] is True
    assert ledger.LAST_JUDGED_IN_RUN not in recorded[4]


def test_a_stopped_edit_does_not_report_the_previous_verdict_on_files_it_changed_as_this_versions(tmp_path):
    """The previous run found R2 implemented; this edit broke customers.py and judged nothing.
    The report must not say R2 was found in the delivered code."""
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
        build_verification_report,
    )

    _seed(tmp_path)
    orch = _orchestrator(tmp_path, _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False}))
    orch._extract_requirements(orch._instructions)
    _write(tmp_path, "backend/routers/customers.py", CUSTOMERS_PY.replace("def list_customers():", "def _gone():"))
    orch._validation_issues = [_classify_issue(_JUDGE_RETURNED_NOTHING)]

    orch._save_recipe(INSTRUCTIONS, 1.0)
    recipe = json.loads((tmp_path / ".besser_recipe.json").read_text(encoding="utf-8"))
    report = build_verification_report(recipe)

    assert [item["status"] for item in recipe["requirements"]][:2] == ["implemented", "implemented"]
    assert [item.id for item in report.foundInCode + report.verified if item.kind == "requirement"] == ["R1"]
    assert "R2" in {item.id for item in report.notVerified}


def test_an_edit_whose_judge_returns_nothing_keeps_the_previous_verdicts_and_every_requirement(tmp_path,
                                                                                            monkeypatch):
    """Phase 3 seeds run 1's implemented verdicts, then the judge returns nothing: the recipe held
    only R1 and R2, downgraded to unverified, and dropped R3 (still missing) and R4 (new)."""
    _seed(tmp_path)
    orch = _orchestrator(tmp_path, _Client({"requirements": [NEW], "replaces": [], "continues_earlier_work": False}))
    monkeypatch.setattr(ledger, "judge_coverage", lambda requirements, digest, client, **kwargs: None)
    orch._extract_requirements(orch._instructions)
    orch._validation_issues = [_classify_issue(issue) for issue in orch._collect_requirement_issues()]

    orch._save_recipe(INSTRUCTIONS, 1.0)
    recorded = json.loads((tmp_path / ".besser_recipe.json").read_text(encoding="utf-8"))["requirements"]

    assert [(item["id"], item["status"]) for item in recorded] == [
        (1, "implemented"), (2, "implemented"), (3, "missing"), (4, "unverified")]
    assert recorded[3][ledger.NEVER_JUDGED] is True
