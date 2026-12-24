"""The authorization findings that show their effect go to Phase 3's repair, and stay warnings.

Campaign 2026-12-09 (U1): both marketplace builds that asked for login, b06-a4
(worker run ad74edd8d1ca42e1bba6000ce4da3acb) and b16-a4
(aababdf8caad4ad98259ee2e59794bdb), and the modify runs m06, m20, m25 and m27
on them, let a caller who is not logged in reset any account's password and
forge records through the bulk routes. The check reported most of it, but every
authorization finding was a warning that never reached repair, so each run
ended ``completed`` with the holes in it. Whether a finding that survives repair
should also block is the user's decision: it stays a warning here.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from besser.spec_driven_agent.pipeline.orchestrator import ValidationIssue
from besser.spec_driven_agent.validation.issues import _classify_issue, is_completion_issue
from tests.spec_driven_agent.test_phase3_findings_report import _cycle, orch  # noqa: F401

# Verbatim from b06-a4's recipe, plus the two findings this change adds.
_B06 = "authorization: backend: "
SENT = [
    _B06 + "another account could change Listing.owner_id through POST /user/; PUT /listing/{listing_id}/ refused "
           "that account",
    _B06 + "another account could change User.email, User.username through PUT /user/{user_id}/; User.email, "
           "User.username identify the account",
    _B06 + "GET /listing/, GET /listing/{listing_id}/favouritedBy/, GET /message/, GET /offer/, GET /user/, "
           "GET /user/paginated/ (+2 more) returned an account's `passwordHash` to other callers",
    _B06 + "a caller who is not logged in could set an account's password through PUT /user/{user_id}/, and that "
           "account then logged in with the password sent",
    _B06 + "a caller who is not logged in could successfully send POST /listing/bulk/, POST /message/bulk/, where "
           "POST /listing/, POST /message/ refused such a caller",
    _B06 + "after another account's request through PUT /user/{user_id}/ was accepted, the account could no longer "
           "read its own record",
    _B06 + "another account could delete a User account through DELETE /user/{user_id}/",
]
NOT_SENT = [
    # Only a status was seen, on records the app refuses no caller on: possibly the app's design.
    _B06 + "a caller who is not logged in could successfully send POST /category/, POST /category/bulk/",
    _B06 + "a caller who is not logged in could read an account's email and phone through GET /listing/, GET /user/",
    _B06 + "GET /member/ returned an account's `apiToken` to other callers",
    _B06 + "POST /project/, POST /task/ still accepted the token of an account that had deleted itself and could no "
           "longer log in",
    "authorization coverage: backend: records of Favourite (its record cannot be read back by id) could not be set "
    "up for the check, so what other accounts can do to them was not checked",
    "open account writes: backend: PUT /user/{user_id}/, DELETE /user/{user_id}/ changed a User record for a request "
    "with no credentials, in an app with its own login (POST /login/)",
]


@pytest.mark.parametrize("message, sent", [(m, True) for m in SENT] + [(m, False) for m in NOT_SENT])
def test_what_goes_to_repair_is_what_shows_its_effect(message, sent):
    from besser.spec_driven_agent.pipeline.phase3_repair import _repair_targets

    issue = _classify_issue(message)
    assert issue.severity == "warning" and not is_completion_issue(issue)
    assert _repair_targets([issue]) == ([issue] if sent else [])


def test_an_authorization_finding_is_repaired_and_survives_as_a_warning(orch):  # noqa: F811
    """b06-a4's first check: no blocker, the password reset and a note. The fix loop now runs on the
    reset alone; it survives the attempt, and the run still ends with no blocker and no rollback note."""
    reset, note = (_classify_issue(SENT[3]), _classify_issue(NOT_SENT[0]))
    with patch.object(orch, "_complete_repair_if_verified") as completed:
        _cycle(orch, [[reset, note], [reset, note], [reset, note]])
    assert orch.reported[0] == (0, [reset.message, note.message], False)
    assert len(orch.reported) > 1, "the fix loop never ran"
    assert completed.called
    assert all(issue.severity == "warning" for issue in orch._validation_issues if "authorization" in issue.message)
    assert not [issue for issue in orch._validation_issues if is_completion_issue(issue)]


def test_a_note_alone_never_starts_the_fix_loop(orch):  # noqa: F811
    note = _classify_issue(NOT_SENT[0])
    with patch.object(orch, "_invoke_phase3_fix_loop") as fix:
        _cycle(orch, [[note]])
        fix.assert_not_called()
    assert orch._phase3_exit_reason == "no blocker-class issues"


@pytest.mark.parametrize("after", [
    ["authorization coverage: backend: two accounts could not be registered and logged in through the app's own "
     "routes (POST /register/ answered 500); what one account can do to another's records was not checked"],
    ["authorization coverage: backend: the check did not run (the app did not start: ImportError: x); what one "
     "account can do to another's records was not checked"],
    ["application startup: backend: ImportError: x"],
])
def test_a_finding_the_check_could_not_look_for_again_is_not_retired(orch, after):  # noqa: F811
    """Breaking registration, or the app, makes every authorization finding disappear: that is no repair."""
    before = [_classify_issue(SENT[3])]
    after_issues = [_classify_issue(message) for message in after]
    assert orch._retired(before, [], after_issues=after_issues) == []


def test_closing_one_route_of_several_is_progress(orch):  # noqa: F811
    """A finding names every route it saw; an attempt that closes one rewrites it, and is kept."""
    before = [_classify_issue(SENT[4])]
    after = [_classify_issue(_B06 + "a caller who is not logged in could successfully send POST /message/bulk/, "
                                    "where POST /message/ refused such a caller")]
    score = (0, 0, 0, 0, 1)
    assert orch._attempt_not_kept(before, after, set(), True, True, True, score, score, after_issues=after) is None


def test_the_run_card_does_not_call_them_blockers():
    from besser.spec_driven_agent.pipeline.phase3_repair import _fixing_blockers

    reset = _classify_issue(SENT[3])
    assert _fixing_blockers([reset], [reset]) == "fixing 1 authorization finding"
    blocker = ValidationIssue("blocker", "Syntax error in backend/models.py line 3: invalid syntax")
    assert _fixing_blockers([blocker, reset], [blocker, reset]) == "fixing 1 blocker and 1 authorization finding"


def test_closing_an_authorization_finding_never_pays_for_a_blocker(orch):  # noqa: F811
    """Closing an anonymous route can break an agent-written workflow that called it without a token. The
    attempt then trades a warning for a blocker, and a `completed` run would end with blockers."""
    before = [_classify_issue(SENT[3]), _classify_issue(SENT[4])]
    after = [_classify_issue(SENT[3]),
             ValidationIssue("blocker", "api scenario: listing-flow failed: expected HTTP 200, got 401")]
    score = (0, 0, 0, 0, 2)
    assert orch._attempt_not_kept(before, after, set(), True, True, True, score, score,
                                  after_issues=after) == "it left more blockers (0 -> 1)"


def _no_outcome_change(issues) -> bool:
    """What decides the run's outcome: no blocker counted and nothing counted not confirmed."""
    from besser.spec_driven_agent.validation.issues import is_not_confirmed

    return not [issue for issue in issues if is_completion_issue(issue) or is_not_confirmed(issue)]


def test_a_reverted_attempt_leaves_the_run_as_it_was(orch):  # noqa: F811
    """The likeliest exit for a weak model: the attempt changes nothing it faced and is rolled back for real
    (``_revert_attempt`` not mocked). The run keeps the same findings plus the rollback note, a plain warning."""
    reset = _classify_issue(SENT[3])
    revisions = iter(f"rev{n}" for n in range(100))
    with patch.object(orch, "_collect_validation_issues", side_effect=[[reset], [reset], [reset]]), \
            patch.object(orch, "_create_snapshot", return_value=True), \
            patch.object(orch, "_restore_snapshot", return_value=True), \
            patch.object(orch, "_workspace_revision", side_effect=lambda: next(revisions)), \
            patch.object(orch, "_repair_obligations_revision", return_value="obl"), \
            patch.object(orch, "_invoke_phase3_fix_loop", return_value=1):
        orch._run_phase3_repair_cycle()
    assert orch._phase3_exit_reason.startswith("attempt 1 reverted: it retired none")
    assert [issue.message for issue in orch._validation_issues][0] == reset.message
    assert _no_outcome_change(orch._validation_issues), orch._validation_issues


def test_an_attempt_stopped_midway_leaves_the_run_as_it_was(orch):  # noqa: F811
    reset = _classify_issue(SENT[3])
    revisions = iter(f"rev{n}" for n in range(100))
    stops = iter([None, None, "runtime budget exhausted"])
    with patch.object(orch, "_collect_validation_issues", side_effect=[[reset]]), \
            patch.object(orch, "_create_snapshot", return_value=True), \
            patch.object(orch, "_restore_snapshot", return_value=True), \
            patch.object(orch, "_workspace_revision", side_effect=lambda: next(revisions)), \
            patch.object(orch, "_phase3_stop_requested", side_effect=lambda **kwargs: next(stops, None)), \
            patch.object(orch, "_invoke_phase3_fix_loop", return_value=1):
        orch._run_phase3_repair_cycle()
    assert orch._phase3_exit_reason == "runtime budget exhausted"
    assert _no_outcome_change(orch._validation_issues), orch._validation_issues


class _Recording:
    """A model that ends its turn at once, keeping the prompt it was sent."""

    model = "mock-model"
    max_tokens = 4096

    def __init__(self) -> None:
        from besser.spec_driven_agent.providers.llm_client import UsageTracker

        self.usage = UsageTracker("mock-model")
        self.prompts: list[str] = []

    def chat(self, messages=None, **kwargs):
        self.prompts.append(str(messages[0]["content"]))
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text": "done"}]}


def test_the_fix_attempt_is_told_the_check_is_not_validate_apps(simple_library_book_model, tmp_path):
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator

    client = _Recording()
    orchestrator = LLMOrchestrator(llm_client=client, domain_model=simple_library_book_model,
                                   output_dir=str(tmp_path), enable_checkpointing=False, enable_tracing=False,
                                   auto_fix_issues=True)
    orchestrator._invoke_phase3_fix_loop([_classify_issue(SENT[3])], True)
    [prompt] = client.prompts[:1]
    assert "validate_app reporting no blocker does not settle them" in prompt
    assert "this is not inventing authentication" in prompt
    assert "and the routes the authorization findings name are changed as said above, end this attempt" in prompt


# The authorization check on b06-a4's delivered tree with one seeded defect (POST /listing/ answers 500), then on
# the intact tree (review of 2026-12-10, S1). Messages verbatim but for the create's long input, cut.
_B06_LISTING_BROKEN = [
    "create contract: backend: POST /listing/ - observed a server/persistence failure creating Listing (500: "
    "{\"error\":\"seeded defect\"}). This is one observed failure, not proof that every valid request fails. Fix "
    "site: create_listing in backend/routers/listing.py line 250. Dependent create probes for Favourite, Message, "
    "Offer could not run without a Listing id",
    SENT[1],
    _B06 + "another account could delete a User account through DELETE /user/{user_id}/",
    _B06 + "a caller who is not logged in could successfully send POST /listing/bulk/, where POST /listing/ refused "
           "such a caller",
    _B06 + "GET /user/, GET /user/paginated/, GET /user/search/, GET /user/{user_id}/ returned an account's "
           "`passwordHash` to other callers",
    SENT[3],
    "authorization coverage: backend: records of Favourite (POST /favourite/ needs a record that could not be "
    "created); Listing (POST /listing/ answered 500); Message (POST /message/ needs a record that could not be "
    "created); Offer (POST /offer/ needs a record that could not be created) could not be set up for the check, so "
    "what other accounts can do to them was not checked",
]
_B06_LISTING_FIXED = [
    _B06 + "another account could change Listing.category_id through POST /category/; PUT /listing/{listing_id}/ "
           "refused that account",
    _B06 + "another account could change Listing.category_id through PUT /category/{category_id}/; "
           "PUT /listing/{listing_id}/ refused that account",
    _B06 + "another account could change Listing.locations_id through POST /location/; PUT /listing/{listing_id}/ "
           "refused that account",
    _B06 + "another account could change Listing.locations_id through PUT /location/{location_id}/; "
           "PUT /listing/{listing_id}/ refused that account",
    SENT[0],
    SENT[1],
    _B06 + "a caller who is not logged in could successfully send POST /listing/bulk/, POST /message/bulk/, "
           "POST /offer/bulk/, PUT /offer/{offer_id}/, where POST /listing/, POST /message/, POST /offer/, "
           "PUT /listing/{listing_id}/ refused such a caller",
    SENT[2],
    SENT[3],
    "authorization coverage: backend: records of Favourite (its record cannot be read back by id) could not be set "
    "up for the check, so what other accounts can do to them was not checked",
]


def test_fixing_the_only_blocker_is_kept_when_the_check_then_sees_more(orch):  # noqa: F811
    """Creating a Listing again lets the authorization check test Listing, Offer and Message records, so the
    findings sent to repair go from 1 blocker + 5 to 0 + 9. The attempt fixed the only blocker: it is kept."""
    from besser.spec_driven_agent.pipeline.phase3_repair import _repair_targets

    before_all = [_classify_issue(message) for message in _B06_LISTING_BROKEN]
    after_all = [_classify_issue(message) for message in _B06_LISTING_FIXED]
    before, after = _repair_targets(before_all), _repair_targets(after_all)
    assert [len(before), len([i for i in before if i.severity == "blocker"]), len(after)] == [6, 1, 9]
    score = (0, 0, 0, 0, 0)
    assert orch._attempt_not_kept(before, after, set(), True, True, True, score, score,
                                  after_issues=after_all) is None


def test_the_fix_cycle_ships_the_blocker_fix_whatever_the_check_then_sees(orch):  # noqa: F811
    """The whole loop on those findings: every attempt leaves the tree with the Listing create fixed, a snapshot
    and its restore are modelled. Before the fix both attempts were rolled back (`it left more blockers (6 -> 9)`)
    and the run shipped the create blocker."""
    first = [_classify_issue(message) for message in _B06_LISTING_BROKEN]
    fixed = [_classify_issue(message) for message in _B06_LISTING_FIXED]
    tree = {"now": first, "snapshot": first}

    def snapshot(*_args, **_kwargs):
        tree["snapshot"] = tree["now"]
        return True

    def restore(*_args, **_kwargs):
        tree["now"] = tree["snapshot"]
        return True

    def attempt(*_args, **_kwargs):
        tree["now"] = fixed
        return 1

    revisions = iter(f"rev{n}" for n in range(100))
    with patch.object(orch, "_collect_validation_issues", side_effect=lambda: list(tree["now"])), \
            patch.object(orch, "_create_snapshot", side_effect=snapshot), \
            patch.object(orch, "_restore_snapshot", side_effect=restore), \
            patch.object(orch, "_workspace_revision", side_effect=lambda: next(revisions)), \
            patch.object(orch, "_repair_obligations_revision", return_value="obl"), \
            patch.object(orch, "_invoke_phase3_fix_loop", side_effect=attempt):
        orch._run_phase3_repair_cycle()
    assert not [issue for issue in orch._validation_issues if issue.severity == "blocker"], orch._phase3_exit_reason
    assert "attempt 1 was rolled back" not in " ".join(issue.message for issue in orch._validation_issues)


def test_at_an_equal_blocker_count_more_authorization_findings_are_not_kept(orch):  # noqa: F811
    """Warnings break a tie: an attempt that leaves the blocker as it was and adds a finding is rolled back."""
    blocker = ValidationIssue("blocker", "api scenario: listing-flow failed: expected HTTP 200, got 500")
    before = [blocker, _classify_issue(SENT[3])]
    after = [ValidationIssue("blocker", "api scenario: listing-flow failed: expected HTTP 200, got 422"),
             _classify_issue(SENT[3]), _classify_issue(SENT[6])]
    score = (0, 0, 0, 0, 2)
    assert orch._attempt_not_kept(before, after, set(), True, True, True, score, score,
                                  after_issues=after) == "it left more findings to repair (2 -> 3)"
