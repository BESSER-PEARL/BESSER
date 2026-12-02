"""An empty requirements extraction of a request that says something is asked once more,
and if it stays empty the run says the requirements could not be extracted, not that the
request stated none: the same request gave requirements on another run.
"""

import pytest

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.run_recap import NO_RULES_STATED
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import build_verification_report

REQUEST = "Build only the REST API for this model, with automated tests for every endpoint."


class _Client:
    model = "mock-model"
    usage = UsageTracker("mock-model")

    def chat(self, **kwargs):  # pragma: no cover - the extraction is replaced
        raise AssertionError("no LLM call expected")


@pytest.fixture
def orch(simple_library_book_model, tmp_path):
    return LLMOrchestrator(llm_client=_Client(), domain_model=simple_library_book_model, output_dir=str(tmp_path),
                           enable_checkpointing=False, enable_requirements_ledger=True)


def _extractions(monkeypatch, *results):
    answers = iter(results)
    calls = []

    def extract(instructions, client, **_kwargs):
        calls.append(instructions)
        return next(answers)

    monkeypatch.setattr(ledger, "extract_requirements", extract)
    return calls


def test_an_empty_extraction_is_asked_once_more_then_reported_as_not_extracted(orch, monkeypatch):
    calls = _extractions(monkeypatch, [], [])

    orch._extract_requirements(REQUEST)

    assert len(calls) == 2
    assert orch._requirements == []
    assert orch._requirements_source == ledger.EXTRACTION_RETURNED_NOTHING
    assert orch._business_rules_stated() is None
    report = build_verification_report({"requirements": [], "business_rules_stated": None,
                                        "requirements_source": ledger.EXTRACTION_RETURNED_NOTHING})
    whats = [item.what for item in report.notVerified]
    assert NO_RULES_STATED not in whats
    assert any("could not be extracted" in what for what in whats)


def test_a_second_extraction_that_finds_requirements_is_kept(orch, monkeypatch):
    found = [{"id": 1, "text": "Every endpoint has a test", "kind": ""}]
    calls = _extractions(monkeypatch, [], list(found))

    orch._extract_requirements(REQUEST)

    assert len(calls) == 2
    assert orch._requirements == found
    assert orch._requirements_source == "extracted"


def test_a_first_extraction_with_requirements_is_not_repeated(orch, monkeypatch):
    calls = _extractions(monkeypatch, [{"id": 1, "text": "Every endpoint has a test", "kind": ""}])
    orch._extract_requirements(REQUEST)
    assert len(calls) == 1
