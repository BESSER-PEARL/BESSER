"""The requirements judge is sent what somebody wrote, and of generated files what they offer.

A scripted run of a six-class web app sent the judge 200,391 characters, 197,000 of them files a generator
wrote and nobody had touched: its budget was full before the app's own pages, which it listed as omitted. The
check after a repair sent 199,376 characters, all but 597 of them the same. Now an untouched generated file is
sent as its contract, and a later check leaves it out unless an open verdict names it. Files somebody wrote or
changed are sent whole, and a verdict naming a contract is judged again with the whole file.
What a contract leaves out may not hide a fault: the code of the user's model stays whole in it, and what the
judge finds missing in a file it had to ask for blocks as if it had been shown the file at once.
"""
import json
import re

import pytest

from besser.BUML.metamodel.structural import (
    Class, DomainModel, FloatType, IntegerType, Method, MethodImplementationType, Parameter, Property,
)
from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.state import agent_trace, record_seal
from besser.spec_driven_agent.validation.issues import _classify_issue
from besser.utilities.provenance import ATTRIBUTION_FILENAME, GENERATOR_OUTPUT_FILENAME
from tests.spec_driven_agent.test_regenerate_web_app import CHANGED, STAYS, _build

BACKEND, SRC = "web_app/backend/", "web_app/frontend/src/"
ROUTER, MAIN, EXTENSIONS = BACKEND + "routers/room.py", BACKEND + "main_api.py", BACKEND + "extensions.py"
PAGE, APP = SRC + "pages/Room.tsx", SRC + "App.tsx"
SERVICE = BACKEND + "pricing.py"
TABLE = SRC + "components/table/TableComponent.tsx"


@pytest.fixture
def app(tmp_path):
    root = tmp_path / "app"
    root.mkdir()
    _build(root, CHANGED, STAYS)
    (root / SERVICE).write_text("def price(nights):\n    return nights * 80\n\n\ndef tax(total):\n"
                                "    return total * 0.17\n", encoding="utf-8")
    return root


def _details(root, **options):
    return ledger.build_app_digest_details(str(root), **options)


def _whole(root, rel):
    return f"### {rel}\n" + ledger._compact((root / rel).read_text(encoding="utf-8"), rel)


def _shown(digest, rel):
    """What the digest shows of ``rel``; None when it does not show it."""
    match = re.search(rf"^### {re.escape(rel)}\n(.*?)(?=\n\n(?:###|##) |\Z)", digest, re.M | re.S)
    return match and match.group(1)


def test_untouched_generated_files_are_contracts_and_everything_else_is_whole(app):
    digest, gaps, _ = _details(app)

    for rel in (SERVICE, PAGE, BACKEND + "pydantic_classes.py", BACKEND + "sql_alchemy.py"):
        assert _whole(app, rel) in digest and rel not in gaps
    router = _shown(digest, ROUTER)
    assert router.startswith("[contract]\n") and ROUTER in gaps
    for line in ('@router.post("/room/"', "def create_room(", "    if db_room is None:\n        raise HTTPException("
                 'status_code=404, detail="Room not found")'):
        assert line in router
    source = {line.strip() for line in (app / ROUTER).read_text(encoding="utf-8").splitlines()}
    assert {line.strip() for line in router.splitlines()[1:]} <= source  # each can be cited
    assert 'path="/room"' in _shown(digest, APP)
    # Fixed library code is named, not shown.
    assert _shown(digest, SRC + "components/runtime/useRecords.ts") is None
    assert "useRecords.ts" in digest and SRC + "components/runtime/useRecords.ts" in gaps
    whole = sum(len(_whole(app, rel)) for rel in ledger._source_files(str(app))
                if not rel.endswith((".css", "bal_stdlib.py", "database_update.py")))
    assert len(digest) < min(whole, ledger._DIGEST_MAX_TOTAL_CHARS) / 2


def _replace(rel, pattern, new):
    def edit(root):
        text = (root / rel).read_text(encoding="utf-8")
        changed = re.sub(pattern, new, text, count=1, flags=re.S)
        assert changed != text, rel
        (root / rel).write_text(changed, encoding="utf-8")
    return edit


def _write(rel, text):
    return lambda root: (root / rel).write_text(text, encoding="utf-8")


FAULTS = {
    "a missing route": (ROUTER, _replace(ROUTER, r'@router\.get\("/room/\{room_id\}/".*?return response_data\n', "")),
    "a lost check": (ROUTER, _replace(ROUTER, r"    if db_room is None:\n        raise [^\n]*\n", "")),
    "a stubbed route": (ROUTER, _replace(ROUTER, r"    database\.add\(db_room\)\n", "    raise NotImplementedError\n")),
    "a wrong rule": (EXTENSIONS, _write(EXTENSIONS, "def setup(app):\n    app.state.most_guests = 0  # should be 4\n")),
    "a wrong amount": (SERVICE, _replace(SERVICE, "0.17", "17")),
    "lost own code": (SERVICE, _replace(SERVICE, r"\n\n\ndef tax.*", "\n")),
    "a dead button": (PAGE, _replace(PAGE, r"<PageExtras", "<button>{'Book'}</button>\n      <PageExtras")),
    "a page without a route": (APP, _replace(APP, r' *<Route path="/room"[^\n]*\n', "")),
    "a page without its table": (PAGE, _replace(PAGE, r" *<TableBlock.*?/>\n", "")),
    "an unchecked field": (BACKEND + "pydantic_classes.py",
                           _replace(BACKEND + "pydantic_classes.py", r"number: int", "number: object")),
    "a table that never saves": (TABLE, _replace(TABLE, r"\.post\(", ".get(")),
    "a broken start": (MAIN, _replace(MAIN, r"app\.include_router\(room_router\.router\)\n", "")),
}


@pytest.mark.parametrize("recheck", [None, []], ids=["the first check", "a later check"])
@pytest.mark.parametrize("fault", FAULTS)
def test_a_fault_somebody_wrote_reaches_every_check(app, fault, recheck):
    rel, plant = FAULTS[fault]
    plant(app)

    digest = _details(app, recheck_paths=recheck)[0]

    shown = _shown(digest, rel)
    assert shown is not None and not shown.startswith("[contract]")
    whole = _whole(app, rel)
    assert whole in digest or (len(whole) > ledger._DIGEST_MAX_FILE_CHARS and "generator lines" not in shown), fault


def test_a_file_that_is_gone_is_neither_shown_nor_named(app):
    (app / SERVICE).unlink()
    assert "pricing.py" not in _details(app)[0]


def test_a_later_check_leaves_out_untouched_files_no_open_verdict_names(app):
    first = _details(app)[0]
    digest, gaps, shown = _details(app, recheck_paths=[ROUTER])

    assert len(digest) < len(first) * 0.7
    assert _shown(digest, ROUTER) == _shown(first, ROUTER)  # named
    assert _whole(app, SERVICE) in digest and MAIN in shown and APP in shown  # written, and where routes are declared
    guest = BACKEND + "routers/guest.py"
    assert guest not in shown and guest in gaps and PAGE in gaps
    assert "guest.py" in digest.split("Also omitted, generated files nobody changed", 1)[1]


def test_an_app_without_a_record_of_its_generator_is_sent_whole(app, caplog):
    for name in (ATTRIBUTION_FILENAME, GENERATOR_OUTPUT_FILENAME):
        (app / name).unlink()
    assert "[contract]" not in _details(app)[0]
    (app / ATTRIBUTION_FILENAME).write_text("{", encoding="utf-8")
    assert "[contract]" not in _details(app)[0] and "line attribution is not used" in caplog.text


def _untouched(root):
    return set(ledger._untouched_files(str(root), ledger._source_files(str(root))))


def test_a_file_with_lines_removed_in_an_earlier_run_counts_as_changed(app):
    """Every line left is still the generator's: only the record that it is whole tells."""
    assert {PAGE, APP} <= _untouched(app)
    FAULTS["a page without a route"][1](app)
    agent_trace.reconcile_workspace(str(app), agent_trace.ai_contributor("m", "run1"))
    assert APP not in _untouched(app) and PAGE in _untouched(app)
    # The same when the harness writes the file after the model cut it.
    _replace(PAGE, r" *<PageExtras[^\n]*\n", "")(app)
    with agent_trace.harness_writes(str(app), "frontend_scaffold_repair"):
        _replace(PAGE, r"import React", "import  React")(app)
    assert PAGE not in _untouched(app)


def test_a_state_written_by_an_older_version_vouches_for_no_file(app):
    state = json.loads((app / ATTRIBUTION_FILENAME).read_text(encoding="utf-8"))
    assert state.pop("untouched")
    (app / ATTRIBUTION_FILENAME).write_text(json.dumps(state), encoding="utf-8")
    assert _untouched(app) == set()


def test_the_routes_of_a_project_from_an_older_version_stay_in_a_full_digest(app, monkeypatch):
    """Its pages and scripts count as possibly written; they must not push out the routes' contracts."""
    state = json.loads((app / ATTRIBUTION_FILENAME).read_text(encoding="utf-8"))
    del state["untouched"]
    (app / ATTRIBUTION_FILENAME).write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(ledger, "_DIGEST_MAX_TOTAL_CHARS", 90_000)

    digest, gaps, _ = _details(app)

    assert len(digest) > 75_000 and any(rel.startswith(SRC) for rel in gaps)  # not everything fits
    for rel in (ROUTER, BACKEND + "routers/guest.py", MAIN):
        assert _shown(digest, rel).startswith("[contract]\n"), rel

    for fault in ("a missing route", "a broken start"):  # only lines lost: shown whole, not as excerpts of its edits
        FAULTS[fault][1](app)
        assert _whole(app, FAULTS[fault][0]) in _details(app)[0], fault


def test_a_state_that_came_with_the_app_from_outside_stays_untrusted(app):
    record_seal.start_seal(str(app), [ATTRIBUTION_FILENAME])  # no earlier run vouches for these bytes
    agent_trace.seed_attribution(str(app))
    assert PAGE in agent_trace.AttributionState.load(str(app)).untouched
    assert _untouched(app) == set()


METHOD = """def total(self, days: int) -> float:
    rate = 0.5
    if self.fee > 100:
        return self.fee * 0.9
    for extra in range(days):
        rate += save(extra)
    total = self.fee * days * rate
    return total"""


def _model(code=METHOD):
    booking = Class(name="Booking", attributes={Property(name="fee", type=FloatType)}, methods={
        Method(name="total", parameters=[Parameter(name="days", type=IntegerType)], type=FloatType, code=code,
               implementation_type=MethodImplementationType.CODE)})
    return DomainModel(name="Hotel", types={booking})


@pytest.mark.parametrize("generator, holds", [
    ("generate_python_classes", "classes.py"), ("generate_django", "models.py"),
    ("generate_fastapi_backend", "routers/booking_methods.py")])
def test_the_code_of_the_users_model_is_whole_in_the_check_of_a_generated_app(tmp_path, generator, holds):
    if generator == "generate_django":
        pytest.importorskip("django")
    reply = json.loads(ToolExecutor(str(tmp_path), domain_model=_model()).execute(generator, {}))
    assert not reply.get("error"), reply

    digest = _details(tmp_path)[0]

    [rel] = [rel for rel in _untouched(tmp_path) if rel.endswith(holds)]
    shown = _shown(digest, rel)
    assert shown.startswith("[contract]\n") == (generator != "generate_python_classes")  # nothing to cut there
    assert METHOD.split("\n", 1)[1] in "\n".join(  # its body, at whatever depth it was written
        line[min(len(own) - len(own.lstrip()) for own in shown.splitlines() if "rate = 0.5" in own) - 4:]
        for line in shown.splitlines())


def test_a_cut_function_shows_what_ends_it_early_under_its_conditions():
    source = '''@app.get("/x")
def route(x):
    """Prose."""
    y = load(x)
    if x.a > 1:
        y = 2
        return x.b * 2
    elif x.b:
        log(x)
    else:
        raise Refused(
            "no")
    try:
        send(y)
    except Broken:
        raise
    return y


def helper(x):
    """Prose."""
    y = save(x)
    return y'''
    assert ledger._python_contract(source) == '''@app.get("/x")
def route(x):
    if x.a > 1:
        return x.b * 2
    elif x.b:
    else:
        raise Refused(
            "no")
    try:
    except Broken:
        raise
def helper(x):
    y = save(x)
    return y'''


@pytest.mark.parametrize("source", ["", "def f(:\n", "x = 1", "def f(): return 1", "class A: pass",
                                    "@a\ndef f(): return 1", "@a\ndef f():\n    if x: raise Y\n    else: z()\n",
                                    "def f(\n    a,\n):\n    return g(\n        a)\n", "match x:\n    case 1:\n        y()\n"])
def test_a_contract_never_invents_a_line(source):
    contract = ledger._python_contract(source)
    assert contract is None or set(contract.splitlines()) <= set(source.splitlines())


REQUIREMENT = {"id": 1, "text": "The list of rooms is ordered", "kind": "action"}
ORDERED = {"path": ROUTER, "line": "query = query.order_by(Room.id)"}


class _Client:
    model = "mock-model"
    max_tokens = 4096

    def __init__(self):
        self.usage = UsageTracker("mock-model")

    def chat(self, **kwargs):  # pragma: no cover - judge_coverage is replaced
        raise AssertionError("no LLM call expected")


@pytest.fixture
def orch(app):
    domain = _build(app, CHANGED, STAYS)
    orchestrator = LLMOrchestrator(llm_client=_Client(), domain_model=domain, output_dir=str(app),
                                   enable_tracing=False, enable_checkpointing=False)
    orchestrator._instructions = "The list of rooms is ordered."
    orchestrator._generator_used = "generate_web_app"
    orchestrator._requirements = [dict(REQUIREMENT)]
    return orchestrator


def _judge(monkeypatch, *answers):
    digests, script = [], list(answers)

    def judge(requirements, digest, client, **kwargs):
        digests.append(digest)
        return [dict(REQUIREMENT, **script.pop(0))]

    monkeypatch.setattr(ledger, "judge_coverage", judge)
    return digests


UNSURE = {"status": "unverified", "evidence": "", "note": "the contract does not show the order",
          "inspection_paths": [ROUTER]}


def test_the_judge_asks_for_a_contracts_file_and_gets_it_whole(orch, app, monkeypatch):
    digests = _judge(monkeypatch, UNSURE, {"status": "implemented", "evidence": [ORDERED], "note": "ordered"})

    orch._collect_requirement_issues()

    assert ORDERED["line"] not in digests[0] and _whole(app, ROUTER) in digests[1]
    assert _shown(digests[1], MAIN).startswith("[contract]")  # shown for its routes, named by nobody
    assert orch._requirement_verdicts[0]["status"] == "implemented"


GAP = {"operation": "GET /room/", "expected": "the newest room first", "outcome": "the rooms by id"}
ABSENT = {"status": "missing", "evidence": "", "note": "the list is ordered by id, not by date", "inspection_paths": []}


def _severities(issues):
    return [_classify_issue(issue).severity for issue in issues]


@pytest.mark.parametrize("found", [ABSENT, {**ABSENT, "status": "partial", ledger.COUNTEREXAMPLE: GAP}],
                         ids=["missing", "partial"])
@pytest.mark.parametrize("asked", [UNSURE, {**UNSURE, "inspection_paths": [], "note": f"not shown in {ROUTER}"},
                                   {**UNSURE, "kind": ledger.ABSENCE_KIND}], ids=["path", "note", "absence"])
def test_a_fault_in_a_file_nobody_touched_blocks_once_the_judge_asked_for_it(orch, app, monkeypatch, asked, found):
    kind = {"kind": asked["kind"]} if "kind" in asked else {}
    digests = _judge(monkeypatch, asked, {**found, **kind}, asked, {**found, **kind})

    assert _severities(orch._collect_requirement_issues()) == ["blocker"]
    assert _whole(app, ROUTER) in digests[1] and orch._requirement_verdicts[0]["status"] == found["status"]

    _replace(SERVICE, "80", "90")(app)  # a repair elsewhere does not settle it
    assert _severities(orch._collect_requirement_issues()) == ["blocker"]


def test_a_fault_in_a_page_a_later_check_left_out_blocks_once_the_judge_asked_for_it(orch, app, monkeypatch):
    page = {**UNSURE, "inspection_paths": [PAGE]}
    digests = _judge(monkeypatch, UNSURE, UNSURE, page, ABSENT)
    assert _severities(orch._collect_requirement_issues()) == ["warning"]
    _replace(SERVICE, "80", "90")(app)

    assert _severities(orch._collect_requirement_issues()) == ["blocker"]
    assert _shown(digests[2], PAGE) is None and _whole(app, PAGE) in digests[3]


def test_a_file_asked_for_in_the_second_look_counts_as_well(orch, app, monkeypatch):
    digests = _judge(monkeypatch, {**UNSURE, "inspection_paths": [SERVICE]}, UNSURE, ABSENT)
    assert _severities(orch._collect_requirement_issues()) == ["blocker"]
    assert _whole(app, ROUTER) not in digests[1] and _whole(app, ROUTER) in digests[2]


def test_a_missing_without_the_file_asked_for_shown_whole_stays_a_warning(orch, app, monkeypatch):
    _judge(monkeypatch, UNSURE, ABSENT)
    monkeypatch.setattr(ledger, "_DIGEST_MAX_TOTAL_CHARS", 9_000)
    assert _severities(orch._collect_requirement_issues()) == ["warning"]


def test_a_repair_elsewhere_buys_a_small_check_and_no_second_look_at_the_same_code(orch, app, monkeypatch):
    digests = _judge(monkeypatch, UNSURE, UNSURE, UNSURE)
    orch._collect_requirement_issues()
    _replace(SERVICE, "80", "90")(app)

    orch._collect_requirement_issues()

    assert len(digests) == 3  # the second look would show the same files for the same doubt
    assert "nights * 90" in digests[2] and len(digests[2]) < len(digests[0]) * 0.7
    assert orch._requirement_verdicts[0]["status"] == "unverified"


def test_a_repair_of_the_doubted_file_is_looked_at_again(orch, app, monkeypatch):
    digests = _judge(monkeypatch, UNSURE, UNSURE, UNSURE, UNSURE)
    orch._collect_requirement_issues()
    _replace(ROUTER, r"Room\.id\)", "Room.number)")(app)

    orch._collect_requirement_issues()

    assert len(digests) == 4 and "Room.number)" in digests[2] and "Room.number)" in digests[3]


def test_a_requirement_nobody_judged_yet_gets_the_whole_app(orch, app, monkeypatch):
    digests = _judge(monkeypatch, {**UNSURE, "inspection_paths": [], ledger.NO_VERDICT: True},
                     {**UNSURE, "inspection_paths": [], ledger.NO_VERDICT: True}, UNSURE, UNSURE)
    orch._collect_requirement_issues()
    _replace(SERVICE, "80", "90")(app)
    orch._collect_requirement_issues()
    assert "no open verdict names" not in digests[2] and _shown(digests[2], PAGE)
