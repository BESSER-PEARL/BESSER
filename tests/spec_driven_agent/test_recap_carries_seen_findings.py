"""What the screen and authorization checks saw reaches the next run's open items.

Campaign 2026-12-09, F10: "regenerate with fixes." on m04-a3, whose every screen
answered 404 (m13-a3, run 433c2838a5964ced8d3892b05e3f1a2b), changed nothing;
on the a4 marketplace (m27-a4, d887704b075b475d8fac2e12b3cb18c9) it loosened
mandatory fields and left the account takeover and the blank UI. The next
run's open items were built from the verification report's not-met and
not-confirmed lists only, and the screen and authorization findings are in
neither, so neither run was told about them.
"""
from besser.spec_driven_agent.run_recap import build_recap, next_run_notes, records_index

# Shortened from b06-a4's recipe (the seed of m06, m25 and m27).
CRASH = ("screen warning: [frontend] route {route} (frontend/src/pages/{page}.jsx): an uncaught TypeError: Cannot "
         "destructure property 'user' of 'tt(...)' as it is null. was thrown and the page showed nothing")
RESET = ("authorization: backend: a caller who is not logged in could set an account's password through "
         "PUT /user/{user_id}/, and that account then logged in with the password sent")
NOTE = ("screen warning: [frontend] not checked: records on the screens: Location (it has no text field to look "
        "for); Offer (GET /offer/ does not return it)")
ALL_CRASH = ("screen crash: [frontend] every one of the 3 opened screen(s) threw an uncaught error while loading "
             "and showed nothing")


def _recipe() -> dict:
    issues = [{"severity": "warning", "message": CRASH.format(route=route, page=page)}
              for route, page in (("/", "Home"), ("/listings", "BrowseListings"), ("/offers", "Offers"))]
    issues += [{"severity": "warning", "message": RESET}, {"severity": "warning", "message": NOTE},
               {"severity": "blocker", "message": ALL_CRASH},
               {"severity": "warning", "message": "acceptance: entity Offer — no page"}]
    return {"history": [{"instructions": "Users register and log in", "mode": "create"}],
            "validation_issues": issues,
            "verification": {"notVerified": [{"what": NOTE}], "counts": {"notVerified": 1}}}


def test_the_next_run_is_told_what_the_checks_saw():
    notes = next_run_notes(_recipe())
    assert "set an account's password through PUT /user/{user_id}/" in notes
    assert "every one of the 3 opened screen(s) threw" in notes
    assert "Cannot destructure property 'user'" in notes


def test_the_same_failure_on_several_screens_is_one_item():
    texts = [item["text"] for item in build_recap(_recipe(), for_agent=True)["open_items"]]
    assert sum("Cannot destructure property 'user'" in text for text in texts) == 1
    # What a check could not look at stays a "not checked" item, and an advisory note is no open item.
    assert not [text for text in texts if text.startswith("acceptance") or "no page" in text]


def test_the_user_reads_them_in_plain_words():
    block = records_index(build_recap(_recipe()))
    assert "Cannot destructure" not in block
    assert "password" in block


# b07-a5 (no login; its frontend calls /api, which nothing routes): 17 screens answered 404 and 8 created records
# were on no screen. Recipe messages verbatim, 10 of the 17 and 3 of the 8.
_B07_404 = [f"screen warning: [frontend] route {route} (frontend/src/pages/{page}.jsx): {calls}" for route, page, calls in (
    ("/multiplechoicequestion", "EntityList", "GET /api/multiplechoicequestion/ answered 404"),
    ("/multiplechoicequestion/new", "EntityForm", "GET /api/teacher/ answered 404"),
    ("/option", "EntityList", "GET /api/option/ answered 404"),
    ("/quiz", "EntityList", "GET /api/quiz/ answered 404"),
    ("/quizattempt", "EntityList", "GET /api/quizattempt/ answered 404"),
    ("/quizquestion", "EntityList", "GET /api/quizquestion/ answered 404"),
    ("/quizquestion/new", "EntityForm", "GET /api/question/ answered 404, GET /api/quiz/ answered 404"),
    ("/shortanswerquestion", "EntityList", "GET /api/shortanswerquestion/ answered 404"),
    ("/student", "EntityList", "GET /api/student/ answered 404"),
    ("/take", "TakeQuiz", "GET /api/quiz/ answered 404"),
)]
_B07_NOT_SHOWN = [
    "screen warning: [frontend] created a MultipleChoiceQuestion through the API (POST /multiplechoicequestion/) and "
    "the API lists it, but its text (p7-multiplechoicequestion-correctanswerrepresentation, "
    "p7-multiplechoicequestion-correctoptionid (+1 more)) was not found in the page text or form fields of any of the "
    "22 opened screen(s); no opened screen loads GET /multiplechoicequestion/",
    "screen warning: [frontend] created a Quiz through the API (POST /quiz/) and the API lists it, but its text "
    "(p4-quiz-description, p4-quiz-title) was not found in the page text or form fields of any of the 22 opened "
    "screen(s); no opened screen loads GET /quiz/",
    "screen warning: [frontend] created an Option through the API (POST /option/) and the API lists it, but its text "
    "(p8-option-text) was not found in the page text or form fields of any of the 22 opened screen(s); no opened "
    "screen loads GET /option/",
]
_B07_NOT_CHECKED = "Creating QuizAttempt (POST /quizattempt/) could not be tested automatically: it needs an existing Quiz first."


def _b07_recipe() -> dict:
    return {"history": [{"instructions": "A quiz app for teachers and students", "mode": "create"}],
            "validation_issues": [{"severity": "warning", "message": m} for m in _B07_404 + _B07_NOT_SHOWN],
            "verification": {"notVerified": [{"what": _B07_NOT_CHECKED}], "counts": {"notVerified": 22}}}


def test_one_cause_on_many_screens_does_not_fill_the_recap():
    """Review of 2026-12-10 (N3): b07-a5's 8 open items were 8 copies of the /api 404, for the agent and the
    user alike, and its "Not checked" items no longer showed. One cause is one item, saying how many more."""
    for for_agent in (True, False):
        recap = build_recap(_b07_recipe(), for_agent=for_agent)
        texts = [item["text"] for item in recap["open_items"] if item["kind"] == "seen"]
        assert len(texts) == 2, texts
        assert _B07_NOT_CHECKED in [item["text"] for item in recap["open_items"] if item["kind"] == "not_checked"]
        # Still counted: the agent's 12 distinct findings (the same 404 on two screens is one), the user's 4.
        assert recap["open_item_count"] == (12 if for_agent else 4) + 22
    agent = [item["text"] for item in build_recap(_b07_recipe(), for_agent=True)["open_items"]]
    assert agent[0].endswith("GET /api/multiplechoicequestion/ answered 404 (and 8 more like it)")
    assert "(and 2 more like it)" in agent[1]
    user = [item["text"] for item in build_recap(_b07_recipe())["open_items"]]
    assert user[1].endswith("any screen that was opened. (and 2 more like it)")
