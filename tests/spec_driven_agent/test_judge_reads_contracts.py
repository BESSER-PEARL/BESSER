"""The requirements judge is sent what somebody wrote, and of generated files what they offer.

A scripted run of a six-class web app sent the judge 200,391 characters, 197,000 of them files a generator
wrote and nobody had touched: its budget was full before the app's own pages, which it listed as omitted. The
check after a repair sent 199,376 characters, all but 597 of them the same. Now an untouched generated file is
sent as its contract, and a later check leaves it out unless an open verdict names it. Files somebody wrote or
changed are sent whole, and a verdict naming a contract is judged again with the whole file.
"""
import json
import re

import pytest

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.state import agent_trace, record_seal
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
    for line in ('@router.post("/room/"', "def create_room(", "database.add(db_room)", "database.delete(db_room)",
                 'raise HTTPException(status_code=404, detail="Room not found")'):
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


@pytest.mark.parametrize("source", ["", "def f(:\n", "x = 1", "def f(): return 1", "class A: pass",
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
