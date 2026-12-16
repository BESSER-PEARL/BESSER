"""The report gives an unmet requirement's verdict and the counterexample that shows it.

Live evidence: "Checked and not met" showed the judge's deliberation as the reason
("... Keeping partial for caution? The validator is effective for all public routes, so
implemented is more accurate."), next to verified workflows that tested exactly that rule.
"""
from besser.spec_driven_agent.planning.requirements_ledger import COUNTEREXAMPLE, GAP_NOT_SHOWN
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import build_verification_report

DELIBERATION = "Marked partial only because of the bulk route. Keeping partial for caution? Probably implemented."


def _report(verdict):
    return build_verification_report({"requirements": [{"id": 3, "text": "An order needs a quantity",
                                                         "kind": "rule", **verdict}]})


def test_a_partial_shows_its_counterexample_not_the_judges_reasoning():
    report = _report({"status": "partial", "evidence": "", "note": DELIBERATION,
                      COUNTEREXAMPLE: {"operation": "POST /order/bulk/", "outcome": "accepts an order with no quantity"}})
    [item] = report.shippedUnenforced
    assert "POST /order/bulk/: accepts an order with no quantity" in item.why
    assert "Keeping partial" not in item.why


def test_a_partial_that_showed_no_gap_is_listed_as_not_confirmed_without_the_reasoning():
    report = _report({"status": "unverified", "evidence": "", "note": DELIBERATION, GAP_NOT_SHOWN: True})
    assert report.shippedUnenforced == []
    [item] = [entry for entry in report.notVerified if entry.id == "R3"]
    assert "Keeping partial" not in item.why


def test_a_verdict_recorded_before_counterexamples_keeps_its_note():
    report = _report({"status": "missing", "evidence": "", "note": "no check of the quantity anywhere"})
    [item] = report.shippedUnenforced
    assert "no check of the quantity anywhere" in item.why
