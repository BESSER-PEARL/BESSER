"""What the screen and authorization checks saw reaches the next run's open items.

Campaign 2026-12-09, F10: "regenerate with fixes." on m04-a3, whose every screen
answered 404 (m13-a3, run 433c2838a5964ced8d3892b05e3f1a2b), changed nothing;
on the a4 marketplace (m27-a4, d887704b075b475d8fac2e12b3cb18c9) it loosened
mandatory fields and left the account takeover and the blank UI. The next
run's open items were built from the verification report's not-met and
not-confirmed lists only, and the screen and authorization findings are in
neither, so neither run was told about them.
"""
from besser.spec_driven_agent.run_recap import agents_block, build_recap, next_run_notes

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
    block = agents_block(build_recap(_recipe()))
    assert "Cannot destructure" not in block
    assert "password" in block
