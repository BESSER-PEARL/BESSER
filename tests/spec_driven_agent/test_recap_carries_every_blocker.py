"""Every blocker of the last run reaches the next run's open items, whatever check found it.

Campaign 2026-12-09: b15-n1 (run cb6af8634382be28cd80ec148bb2aaae) ended with a frontend
that neither compiled nor built, and the next run's notes named neither: open items were the
not-met and not-confirmed lists and the screen and authorization findings, and a ``tsc`` or
``frontend build`` blocker is in none of them. The same held for the failed workflows of
b09-a1 and b17-a5, b05-n1's ``frontend contract`` blocker, and m05-n1's defect open since
the previous version, listed as "Not checked" behind seven other items.
"""
from besser.spec_driven_agent.run_recap import build_recap, next_run_notes, records_index

# b15-n1's two blockers, the build output shortened (its first line is verbatim).
BUILD = ("frontend build [web_app/frontend]: configured npm run build failed (exit 1): m\ntransforming...\n"
         "\x1b[31mx\x1b[39m Build failed in 354ms\nweb_app/frontend/src/pages/DocumentUpload.tsx:117:258: ERROR: "
         "The character \">\" is not valid inside a JSX element")
TSC = ("tsc [web_app/frontend]: src/pages/DocumentUpload.tsx(117,259): error TS1382: Unexpected token. Did you mean "
       "`{'>'}` or `&gt;`?")
OCL = ("OCL invariant 'noSkippingDuringSession' on QuizSession: context QuizSession inv noSkippingDuringSession: "
       "self.userAnswers->size() = self.currentIndex")
# b15-n1's report listed 44 items it could not confirm; ten of them are enough to fill the eight items.
UNCONFIRMED = [f"The Quiz screen shows requirement {n}." for n in range(1, 11)]


def _b15_recipe(*extra: dict) -> dict:
    return {
        "history": [{"instructions": "A quiz app from an uploaded JSON or PDF", "mode": "create"}],
        "validation_issues": [{"severity": "blocker", "message": BUILD},
                              {"severity": "warning", "message": "rule unverified: web_app/backend: POST /question/"},
                              {"severity": "blocker", "message": TSC}, *extra],
        "verification": {"shippedUnenforced": [{"what": OCL}], "notVerified": [{"what": t} for t in UNCONFIRMED],
                         "failed": [], "counts": {"shippedUnenforced": 1, "notVerified": 44}},
    }


def test_the_next_run_is_told_the_frontend_does_not_build():
    notes = next_run_notes(_b15_recipe())
    assert "- Failing: frontend build [web_app/frontend]: configured npm run build failed (exit 1)" in notes
    assert "- Failing: tsc [web_app/frontend]: src/pages/DocumentUpload.tsx(117,259): error TS1382" in notes
    recap = build_recap(_b15_recipe(), for_agent=True)
    # Ahead of what could not be confirmed, which would otherwise fill the eight items.
    assert [item["kind"] for item in recap["open_items"][:3]] == ["missing", "failing", "failing"]
    assert recap["open_item_count"] == 1 + 2 + 44


def test_the_user_reads_them_in_plain_words():
    block = records_index(build_recap(_b15_recipe()))
    assert "- Failing: `The user interface does not build.`" in block
    assert "- Failing: `The user interface does not compile.`" in block
    assert "TS1382" not in block


def test_a_blocker_of_any_check_is_carried():
    """No list of known checks decides what is carried: a check added later is carried too."""
    new_check = {"severity": "blocker", "message": "export check: the archive lists no entry file"}
    no_colon = {"severity": "blocker", "message": "Dockerfile references requirements.txt but it doesn't exist"}
    notes = next_run_notes(_b15_recipe(new_check, no_colon))
    assert "- Failing: export check: the archive lists no entry file" in notes
    assert "- Failing: Dockerfile references requirements.txt but it doesn't exist" in notes


def test_a_failed_workflow_is_carried():
    """b09-a1: the report lists a failed workflow under ``failed``, which the open items never read."""
    failed = ("api scenario: geo-full-flow failed: {\"assertion_failures\": [{\"index\": 11, \"message\": "
              "\"JSON path '0.citedSources.0.title' was not present\"}]}")
    recipe = {"history": [{"instructions": "Track brand visibility", "mode": "create"}],
              "validation_issues": [{"severity": "blocker", "message": failed}],
              "verification": {"failed": [{"kind": "api_workflow", "id": "geo-full-flow",
                                           "what": "Test workflow 'geo-full-flow'"}], "counts": {"failed": 1}}}
    assert "- Failing: api scenario: geo-full-flow failed" in next_run_notes(recipe)
    assert build_recap(recipe)["open_items"] == [
        {"kind": "failing", "text": "The test workflow 'geo-full-flow' ran and failed."}]


def test_a_defect_open_since_the_previous_version_is_failing_not_unchecked():
    """m05-n1 (run of the b05-n1 app): the seed's frontend contract blocker, stored as a warning under
    ``open since the previous version:``, was item 7 of 8, as "Not checked"."""
    inherited = ("open since the previous version: frontend contract: web_app/frontend/src/pages/DocumentUpload.tsx "
                 "has a form whose onSubmit does nothing (an empty or preventDefault-only handler)")
    sentence = "Open since the previous version: The user interface has a defect that leaves part of it unusable."
    recipe = {"history": [{"instructions": "Submit the quiz when the time runs out", "mode": "modify"}],
              "validation_issues": [{"severity": "warning", "message": inherited}],
              "verification": {"notVerified": [{"what": t} for t in UNCONFIRMED[:6]] + [{"what": sentence}],
                               "counts": {"notVerified": 25}}}
    for for_agent in (True, False):
        recap = build_recap(recipe, for_agent=for_agent)
        assert recap["open_items"][0]["kind"] == "failing"
        assert [item for item in recap["open_items"] if item["kind"] == "not_checked"] == [
            {"kind": "not_checked", "text": text} for text in UNCONFIRMED[:6]]
        assert recap["open_item_count"] == 25
    assert build_recap(recipe)["open_items"][0]["text"] == sentence
    assert "- Failing: frontend contract: web_app/frontend/src/pages/DocumentUpload.tsx" in next_run_notes(recipe)


def test_a_blocker_the_report_lists_is_listed_once():
    """A requirement the judge found missing, a planned change not done and a blank screen are
    already items; they are not listed again, nor counted twice."""
    requirement = "Users can book a room for a date range"
    issues = [f"requirement: R3 — {requirement} is not implemented; counterexample: POST /booking/ answered 201",
              "task incomplete: task 2: add the booking calendar",
              "screen crash: [frontend] every one of the 3 opened screen(s) threw an uncaught error while loading "
              "and showed nothing"]
    recipe = {"history": [{"instructions": "Book rooms", "mode": "create"}],
              "validation_issues": [{"severity": "blocker", "message": m} for m in issues],
              "verification": {"shippedUnenforced": [{"what": requirement}, {"what": "A planned change is not done."}],
                               "counts": {"shippedUnenforced": 2}}}
    for for_agent in (True, False):
        recap = build_recap(recipe, for_agent=for_agent)
        assert [item["kind"] for item in recap["open_items"]] == ["missing", "missing", "seen"]
        assert recap["open_item_count"] == 3
