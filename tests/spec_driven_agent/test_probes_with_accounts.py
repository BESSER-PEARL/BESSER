"""The probes of a run on a backend generated with ``accounts``: every route needs a signed-in account.

The create probe meets the wall on its first request. It must get past it the way a visitor would, through
the app's own routes, and then check the classes as it does without accounts.
"""
import pytest

from besser.generators.backend import BackendGenerator
from besser.spec_driven_agent.validation import authorization_probe
from besser.spec_driven_agent.validation.constructibility import (
    collect_constructibility_issues, collect_constructibility_report,
)


@pytest.fixture
def backends(library_book_author_model, tmp_path):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    for name, options in (("open", {}), ("closed", {"accounts": True})):
        BackendGenerator(library_book_author_model, output_dir=str(tmp_path / name / "backend"), **options).generate()
    return tmp_path


def _verdicts(report) -> dict:
    return {name: entity["verdict"] for name, entity in report["backends"][0]["entities"].items()}


def test_the_create_probe_signs_in_and_checks_every_class(backends):
    closed = collect_constructibility_report(str(backends / "closed"))
    backend = closed["backends"][0]
    assert backend["boot"] == "ok"
    assert backend["auth"]["anonymous_status"] == 401
    assert backend["auth"]["identity"] == "a new account the probe registered"
    assert _verdicts(closed) == _verdicts(collect_constructibility_report(str(backends / "open")))
    assert set(_verdicts(closed).values()) == {"created"}
    assert collect_constructibility_issues(str(backends / "closed")) == []


def test_the_authorization_probe_says_what_it_could_not_check_and_nothing_else(backends):
    report = collect_constructibility_report(str(backends / "closed"))
    issues = authorization_probe.authorization_issues(str(backends / "closed"), report["backends"])
    # Accounts are made by the administrator, so the probe cannot open two of its own: one line says so.
    assert len(issues) == 1 and issues[0].startswith("authorization coverage:"), issues
    assert "POST /auth/sign-up answered 403" in issues[0]
