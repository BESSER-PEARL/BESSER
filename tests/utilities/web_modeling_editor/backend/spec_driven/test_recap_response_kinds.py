"""The GitHub import and push responses accept every kind of open item the recap gives.

433a84c8 (2026-12-10) made the recap list what the screen and authorization checks saw, as items of
kind ``seen``, and ``RecapOpenItem.kind`` did not allow it: for 20 of the 52 campaign recipes of
2026-12-09, building the import response (``github_sync.py``, ``recap=build_recap(...)``) raised,
so the repository did not open, and a push answered with an error after its commits were on GitHub.
"""
from besser.spec_driven_agent.run_recap import build_recap
from besser.utilities.web_modeling_editor.backend.models.spec_driven import RepoRecap

# b07-a5's recipe (run of the campaign's quiz app), shortened: one of its screen warnings, verbatim.
_B07 = {
    "history": [{"instructions": "A quiz app for teachers and students", "mode": "create"}],
    "validation_issues": [{"severity": "warning", "message": (
        "screen warning: [frontend] created a Quiz through the API (POST /quiz/) and the API lists it, but its "
        "text (p4-quiz-description, p4-quiz-title) was not found in the page text or form fields of any of the "
        "22 opened screen(s); no opened screen loads GET /quiz/")}],
    "verification": {"notVerified": [{"what": "Creating QuizAttempt (POST /quizattempt/) could not be tested "
                                              "automatically: it needs an existing Quiz first."}],
                     "counts": {"notVerified": 22}},
}


def test_the_recap_of_a_run_whose_screens_were_checked_is_a_valid_response():
    recap = RepoRecap.model_validate(build_recap(_B07))
    assert [item.kind for item in recap.open_items] == ["seen", "not_checked"]


def test_the_recap_of_a_run_whose_frontend_did_not_build_is_a_valid_response():
    """b15-n1: its tsc blocker is carried as a ``failing`` item."""
    recipe = {"history": [{"instructions": "A quiz app", "mode": "create"}],
              "validation_issues": [{"severity": "blocker", "message": (
                  "tsc [web_app/frontend]: src/pages/DocumentUpload.tsx(117,259): error TS1382: Unexpected token.")}]}
    recap = RepoRecap.model_validate(build_recap(recipe))
    assert [item.kind for item in recap.open_items] == ["failing"]
