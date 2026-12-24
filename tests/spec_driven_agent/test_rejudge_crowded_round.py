"""A focused re-judge round with more files than one digest shows asks every requirement with its own files.

Live evidence, CRM chain at ``a26ca0afe`` (s34 chain-b11, step i02): the first judge answered
"implemented" for 45 requirements with no citation the check could verify, so all 45 went to
the focused re-judge. One focused digest shows ``_MAX_FOCUS_FILES`` (10) files, taken one per
requirement in turn: round 1 (45 requirements) and round 2 (26) each showed the same ten files
to every requirement, and the 12 whose files came after the tenth slot ended the run as
"requirement unverified ... the cited evidence '' does not verify it (Judged again with
<ten files> shown: routers/product.py was omitted ...)", while every acceptance test passed.
Five of them were the generic "POST /<entity>/ ..." requirements, which name five router
files each. The previous run's citation of each of the eight carried ones still verified on
the delivered tree.
"""
import json

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel
from besser.spec_driven_agent.pipeline import orchestrator as orchestrator_module
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers.llm_client import UsageTracker

# 25 requirements about one file each, then one generic requirement about five routers.
SINGLE = {rid: [f"backend/handlers/h{rid}.py"] for rid in range(1, 26)}
ROUTERS = [f"backend/routers/r{index}.py" for index in range(1, 6)]
ENTITY = 26
NEEDS = {**SINGLE, ENTITY: ROUTERS}
REQS = [{"id": rid, "text": f"Requirement {rid}", "kind": "action"} for rid in SINGLE] + [
    {"id": ENTITY, "text": "POST /<entity>/ creates an entity", "kind": "action"}]


def _line(path: str) -> str:
    return f"return x + {sum(map(ord, path))}"


class _Usage:
    input_tokens, output_tokens, cache_creation_input_tokens, cache_read_input_tokens = 100, 10, 0, 0


class _Client:
    model = "mock-model"
    max_tokens = 4096

    def __init__(self):
        self.usage = UsageTracker("mock-model")

    def chat(self, **kwargs):  # pragma: no cover - judge_coverage is replaced
        raise AssertionError("no LLM call expected")


def _write(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def orch(tmp_path):
    _write(tmp_path, "backend/pydantic_classes.py", "class A:\n    x: int\n")
    for path in {path for paths in NEEDS.values() for path in paths}:
        _write(tmp_path, path, f"def handle(x):\n    {_line(path)}\n")
    orchestrator = LLMOrchestrator(llm_client=_Client(), domain_model=DomainModel(name="R", types={Class(name="A")}),
                                   output_dir=str(tmp_path), enable_checkpointing=False)
    orchestrator._instructions = "A small CRM."
    orchestrator._generator_used = "generate_fastapi_backend"
    orchestrator._requirements = [dict(item) for item in REQS]
    return orchestrator


def _scripted_judge(monkeypatch, *, first_answer=None, unsure=frozenset(), gap=frozenset()):
    """The first judge answers every requirement implemented with a citation the check refutes
    (the live i02 judgment cited nothing it could verify). A focused round answers implemented,
    citing the real lines, when every file the requirement needs is shown, and otherwise
    unverified, naming the files it was not shown, as the live answers did. A requirement in
    ``unsure`` is answered unverified even with its files shown; one in ``gap`` partial, with a
    counterexample on its first file."""
    calls: list[tuple[set[int], str]] = []

    def judge(requirements, digest, client, **kwargs):
        client.usage.record(_Usage())
        asked = {item["id"] for item in requirements}
        calls.append((asked, digest))
        if len(calls) == 1:
            return first_answer(requirements) if first_answer else [
                {**req, "status": "implemented", "note": "",
                 "evidence": [{"path": NEEDS[req["id"]][0], "line": "return x + 0"}]} for req in requirements]
        answers = []
        for req in requirements:
            missing = [path for path in NEEDS[req["id"]] if f"### {path}\n" not in digest]
            if missing or req["id"] in unsure:
                answers.append({**req, "status": "unverified", "evidence": "",
                                "note": f"{', '.join(missing) or 'the handler'} omitted, cannot be checked",
                                "inspection_paths": NEEDS[req["id"]]})
            elif req["id"] in gap:
                answers.append({**req, "status": "partial", "evidence": "", "note": "the update path is absent",
                                "counterexample": {"operation": NEEDS[req["id"]][0], "expected": "updates it",
                                                   "outcome": "returns 404"}})
            else:
                answers.append({**req, "status": "implemented", "note": "shown",
                                "evidence": [{"path": path, "line": _line(path)} for path in NEEDS[req["id"]]]})
        return answers

    monkeypatch.setattr(ledger, "judge_coverage", judge)
    return calls


def _unverified(issues):
    return sorted(int(issue.split(" ")[2][1:]) for issue in issues if issue.startswith("requirement unverified: R"))


def test_every_requirement_is_judged_again_with_its_own_files_shown(orch, monkeypatch):
    calls = _scripted_judge(monkeypatch)
    issues = orch._collect_requirement_issues()

    rejudged = calls[1:]
    for rid, needed in NEEDS.items():
        assert any(rid in asked and all(f"### {path}\n" in digest for path in needed) for asked, digest in rejudged), \
            f"R{rid} was never asked with {needed} shown"
    # Before: R21-R25 and the five-router requirement ended "unverified ... omitted".
    assert _unverified(issues) == []
    assert all(v["status"] == "implemented" for v in orch._requirement_verdicts if v["id"] in NEEDS)


def test_the_extra_calls_are_bounded_and_counted_like_every_other_call(orch, monkeypatch):
    calls = _scripted_judge(monkeypatch)
    orch._collect_requirement_issues()

    bound = 1 + orchestrator_module._REJUDGE_ROUNDS * orchestrator_module._REJUDGE_CALLS_PER_ROUND
    assert len(calls) <= bound
    events = [json.loads(line) for line in open(orch._trace.path, encoding="utf-8")]
    judged = [e["payload"] for e in events if e["event"] == "llm_call"
              and e["payload"]["purpose"] in ("requirements_judge", "requirements_rejudge")]
    assert sum(item["api_calls"] for item in judged) == len(calls) == orch.client.usage.api_calls
    assert all(item["requirements"] == len(asked) for item, (asked, _) in zip(judged, calls))


def test_a_round_that_fits_one_digest_is_still_one_call(orch, monkeypatch):
    """Six requirements about six files: as before, the first judge and one focused call."""
    orch._requirements = [dict(item) for item in REQS[:6]]
    calls = _scripted_judge(monkeypatch)
    issues = orch._collect_requirement_issues()

    assert len(calls) == 2 and _unverified(issues) == []


def test_more_files_than_the_calls_can_show_stay_unverified_with_their_reason(orch, monkeypatch, tmp_path):
    """Past the bound nothing is padded or kept: a requirement whose files no call showed is
    still asked, and its answer, that the file was not shown, stays a warning."""
    many = {rid: [f"backend/more/m{rid}.py"] for rid in range(100, 180)}  # 60 shown in 6 calls, 20 not
    for paths in many.values():
        _write(tmp_path, paths[0], f"def handle(x):\n    {_line(paths[0])}\n")
    NEEDS.update(many)
    try:
        orch._requirements = [{"id": rid, "text": f"Requirement {rid}", "kind": "action"} for rid in many]
        calls = _scripted_judge(monkeypatch)
        issues = orch._collect_requirement_issues()
    finally:
        for rid in many:
            NEEDS.pop(rid)
    bound = 1 + orchestrator_module._REJUDGE_ROUNDS * orchestrator_module._REJUDGE_CALLS_PER_ROUND
    assert len(calls) == bound
    left = _unverified(issues)
    assert left and all("omitted, cannot be checked" in issue for issue in issues
                        if issue.startswith("requirement unverified: R"))
    assert set(left) | {v["id"] for v in orch._requirement_verdicts if v["status"] == "implemented"} == set(many)


def test_an_unsure_answer_with_the_files_shown_stays_a_warning(orch, monkeypatch):
    """Batching shows the files; it never turns the judge's own unverified into implemented."""
    _scripted_judge(monkeypatch, unsure=frozenset({ENTITY}))
    issues = orch._collect_requirement_issues()

    assert _unverified(issues) == [ENTITY]


def test_a_missing_with_a_counterexample_is_not_hidden(orch, monkeypatch):
    """A first "missing" with a counterexample naming a file of the app is a blocker, not re-judged away."""
    def first(requirements):
        return [{**req, "status": "implemented", "note": "",
                 "evidence": [{"path": NEEDS[req["id"]][0], "line": "return x + 0"}]} for req in requirements
                if req["id"] != 3] + [{**REQS[2], "status": "missing", "evidence": "", "note": "no handler",
                                       "counterexample": {"operation": SINGLE[3][0], "expected": "creates it",
                                                          "outcome": "returns 404"}}]
    _scripted_judge(monkeypatch, first_answer=first)
    issues = orch._collect_requirement_issues()

    assert [issue for issue in issues if issue.startswith("requirement: R3 ")]
    assert _unverified(issues) == []


def test_focus_batches_packs_the_requirements_by_their_own_files():
    files = {path: path for paths in NEEDS.values() for path in paths}
    own = {rid: list(paths) for rid, paths in NEEDS.items()}

    batches = ledger.focus_batches(own, files, 3)

    assert [len(batch) for batch in batches] == [10, 10, 6]
    for batch in batches:
        assert len({path for rid in batch for path in own[rid]}) <= ledger._MAX_FOCUS_FILES
    assert ledger.focus_batches({1: SINGLE[1], 2: SINGLE[2]}, files, 3) == [[1, 2]]
    # Past the bound the rest join the last call, as one call took them all before.
    assert [len(batch) for batch in ledger.focus_batches(own, files, 2)] == [10, 16]


# Review of M2: guards the implementer's tests did not reach (each found by a mutation that left them green).

def _needs(monkeypatch, tmp_path, needs: dict[int, list[str]], *, extra=()):
    """Write each needed file and ``extra`` ones (path, text), and register what each requirement needs."""
    for paths in needs.values():
        for path in paths:
            _write(tmp_path, path, f"def handle(x):\n    {_line(path)}\n")
    for path, text in extra:
        _write(tmp_path, path, text)
    for rid, paths in needs.items():
        monkeypatch.setitem(NEEDS, rid, paths)
    return [{"id": rid, "text": f"Requirement {rid}", "kind": "action"} for rid in needs]


def test_an_answer_of_an_earlier_call_naming_a_file_it_was_not_shown_gets_the_second_round(
        orch, monkeypatch, tmp_path):
    """The second round takes the answers of every call of the first, not only of its last call.
    R200 (five files, its first citation names one) is in the first call, which shows it one."""
    wide = [f"backend/wide/w{index}.py" for index in range(1, 6)]
    orch._requirements = _needs(monkeypatch, tmp_path, {
        200: wide, **{rid: [f"backend/narrow/n{rid}.py"] for rid in range(201, 221)}})
    calls = _scripted_judge(monkeypatch)
    issues = orch._collect_requirement_issues()

    assert 200 in calls[1][0] and len(calls[1][0]) < 21, "R200 is asked in the first of several calls"
    assert _unverified(issues) == []


def test_each_call_shows_its_requirements_own_files_before_the_routing_files(orch, monkeypatch, tmp_path):
    """Ten own files and six routing files: the one call shows all ten, so no second round is needed.
    Interleaved with the routing files (as before M2), R300's fifth and sixth file were left out."""
    many = [f"backend/svc/s{index}.py" for index in range(1, 7)]
    routing = [(f"backend/app_{index}.py", "app.include_router(r)\n") for index in range(1, 7)]
    orch._requirements = _needs(monkeypatch, tmp_path, {
        300: many, **{rid: [f"backend/one/o{rid}.py"] for rid in range(301, 305)}}, extra=routing)

    def cite_all(requirements):
        return [{**req, "status": "implemented", "note": "",
                 "evidence": [{"path": path, "line": "return x + 0"} for path in NEEDS[req["id"]]]}
                for req in requirements]
    calls = _scripted_judge(monkeypatch, first_answer=cite_all)
    issues = orch._collect_requirement_issues()

    assert all(f"### {path}\n" in calls[1][1] for path in many)
    assert len(calls) == 2 and _unverified(issues) == []


def test_a_stop_between_the_calls_of_a_round_sends_no_more_and_hides_nothing(orch, monkeypatch):
    """The stop and spend check is asked before each further call of a round; the requirements not
    asked keep their first, checked verdict (a refuted citation: unverified), never implemented."""
    calls = _scripted_judge(monkeypatch)
    monkeypatch.setattr(orch, "_verification_call_allowed", lambda: len(calls) < 2)
    issues = orch._collect_requirement_issues()

    assert len(calls) == 2
    not_asked = {req["id"] for req in REQS} - calls[1][0]
    assert not_asked and set(_unverified(issues)) >= not_asked


def test_a_confirmed_partial_in_a_later_call_still_blocks(orch, monkeypatch):
    """A first partial with a counterexample joins the re-judge to be confirmed; asked in the third
    call and answered partial again with its file shown, it stays a blocker."""
    def first(requirements):
        return [{**req, "status": "implemented", "note": "",
                 "evidence": [{"path": NEEDS[req["id"]][0], "line": "return x + 0"}]} for req in requirements
                if req["id"] != 25] + [{**REQS[24], "status": "partial", "evidence": "", "note": "no update",
                                        "counterexample": {"operation": SINGLE[25][0], "expected": "updates it",
                                                           "outcome": "returns 404"}}]
    calls = _scripted_judge(monkeypatch, first_answer=first, gap=frozenset({25}))
    issues = orch._collect_requirement_issues()

    assert any(25 in asked for asked, _ in calls[2:]), "R25 is asked in a later call of the round"
    assert [issue for issue in issues if issue.startswith("requirement partial: R25 ")]
