"""Fail-closed finding default (step-up plan S21, WS3).

``validation/issues.py::_classify_issue`` used to end with "unknown shape -> conservative
default: warning": a finding a new validator emitted under a prefix no row knew became a plain
warning that counted nowhere, neither in ``blockerCount`` nor in ``notConfirmedCount``. Now an
unknown shape is counted not confirmed in production (logged at warning level) and raises under
pytest, so a new prefix cannot ship unclassified. The coverage test checks every prefix of the
S14 list (``fixtures/calibration/finding_prefixes.json``, itself checked against a static scan
of the validator modules) is classified explicitly.
"""

import json
import logging
from pathlib import Path

import pytest

from besser.spec_driven_agent.validation import issues
from besser.spec_driven_agent.validation.issues import (
    ValidationIssue,
    _classify_issue,
    is_completion_issue,
    is_not_confirmed,
)

PREFIXES = json.loads((Path(__file__).parent / "fixtures" / "calibration" / "finding_prefixes.json")
                      .read_text(encoding="utf-8"))
UNKNOWN = "brand new check: the widget is misaligned"


def _sample(prefix: str) -> str:
    return f"{prefix}p]: x" if prefix.endswith("[") else f"{prefix} x"


def test_an_unknown_finding_prefix_is_not_confirmed(monkeypatch, caplog):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    with caplog.at_level(logging.WARNING, logger="besser.spec_driven_agent.validation.issues"):
        issue = _classify_issue(UNKNOWN)
    assert issue.severity == "warning"
    # Counted not confirmed (notConfirmedCount), never a blocker (blockerCount).
    assert is_not_confirmed(issue)
    assert is_not_confirmed(UNKNOWN)
    assert not is_completion_issue(issue)
    assert any("unclassified finding" in record.getMessage() for record in caplog.records)


def test_an_unknown_finding_prefix_raises_under_pytest():
    with pytest.raises(Exception, match="brand new check") as raised:
        _classify_issue(UNKNOWN)
    assert isinstance(raised.value, issues.UnclassifiedFinding)


def test_a_stored_blocker_of_unknown_shape_stays_a_blocker_and_is_not_counted_twice():
    issue = ValidationIssue("blocker", UNKNOWN)
    assert is_completion_issue(issue)
    assert not is_not_confirmed(issue)


def test_every_listed_prefix_is_classified_explicitly():
    """Coverage over the S14 prefix list: no listed finding reaches the unknown default."""
    findings = [prefix for prefix, entry in PREFIXES["prefixes"].items() if "severity" in entry]
    assert findings
    unknown = [prefix for prefix in findings if not issues.is_known_finding(_sample(prefix))]
    assert unknown == []
    for marker in PREFIXES["markers"]:
        assert issues.is_known_finding(f"x {marker}"), marker
    # The '(advisory)' variants of data contract are a warning row of their own.
    assert _classify_issue("data contract (advisory): x").severity == "warning"


@pytest.mark.parametrize("prefix", [p for p, e in PREFIXES["prefixes"].items() if e.get("severity") == "warning"
                                    and not p.endswith(("unverified:", "previous version:", "to confirm:"))])
def test_a_known_warning_is_not_counted_not_confirmed(prefix):
    assert not is_not_confirmed(_classify_issue(_sample(prefix))), prefix


def test_the_shapes_planning_and_validate_app_emit_are_plain_warnings():
    """Emitted outside the validator modules (so the S14 scan does not see them); before S21
    they relied on the unknown default, and the blast-radius run raised on each."""
    from besser.spec_driven_agent.pipeline.orchestrator import _ADVISORY_PREFIX
    from besser.spec_driven_agent.planning.requirements_ledger import (
        CHANGED_EARLIER_PREFIX,
        CHANGED_LATER_PREFIX,
        INHERITED,
        ledger_issues,
    )

    inherited = ledger_issues([{"id": 3, "text": "A report shows the monthly total", "status": "missing",
                                INHERITED: True}])
    assert inherited and inherited[0].startswith("requirement still open from the previous run:")
    samples = [f"{CHANGED_EARLIER_PREFIX} R1 — x (missing)", f"{CHANGED_LATER_PREFIX} R1 — x (missing)",
               "requirement still open from the previous run: R3 — x (missing)",
               f"{_ADVISORY_PREFIX}acceptance: entity Book — no frontend page", *inherited]
    for sample in samples:
        issue = _classify_issue(sample)
        assert issue.severity == "warning", sample
        assert not is_not_confirmed(issue), sample
