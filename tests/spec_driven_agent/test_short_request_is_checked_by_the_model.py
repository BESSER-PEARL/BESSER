"""A request that only names the app ("an app for my library") states no requirement. Each of the
recorded runs of it paid for the extraction twice and told the user that the requirements could not
be extracted. The empty answer is taken when the extraction confirms it, and the report shows what
the class diagram asks for: create, list, change and delete for each class."""
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel
from besser.generators.backend import BackendGenerator
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.validation.model_operations import IN_CODE, RAN, class_operations
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import build_verification_report

FOLDER = Path(__file__).parent / "fixtures" / "run_library_short_request"
RECORD = json.loads((FOLDER / "run.json").read_text(encoding="utf-8"))
CONFIRMED = {**RECORD["runs"][0]["answers"][0], ledger.STATES_NOTHING_FIELD: True}
STATED = {"requirements": [{"text": "The app only lists books", "kind": "absence", "subject": "app",
                            "met_by": "check"}], ledger.STATES_NOTHING_FIELD: False}


class _Client:
    """Answers each forced call with the next payload."""

    model = "tool-model"

    def __init__(self, *payloads):
        self.usage = UsageTracker(self.model)
        self._client = object()
        self.payloads, self.calls = list(payloads), 0

    def chat(self, system, messages, tools, force_tool=None, model_override=None):
        self.calls += 1
        payload = self.payloads.pop(0)
        return {"content": [] if payload is None else [
            SimpleNamespace(type="tool_use", name=force_tool, input=payload)]}


@pytest.fixture(scope="module")
def model():
    return next(value for value in runpy.run_path(str(FOLDER / "domain_model.py")).values()
                if type(value).__name__ == "DomainModel")


@pytest.fixture(scope="module")
def app(model, tmp_path_factory):
    folder = tmp_path_factory.mktemp("library")
    BackendGenerator(model, output_dir=str(folder / "backend")).generate()
    return folder


def _run(model, app, *payloads, reports=()):
    client = _Client(*payloads)
    orch = LLMOrchestrator(llm_client=client, domain_model=model, output_dir=str(app),
                           enable_checkpointing=False, enable_requirements_ledger=True)
    orch._extract_requirements(RECORD["instructions"])
    orch._runtime_evidence = lambda: ([], list(reports))
    return orch, client


def _report(orch):
    return build_verification_report({
        "requirements": orch._recorded_verdicts(), "business_rules_stated": orch._business_rules_stated(),
        "requirements_source": orch._requirements_source, "class_operations": orch._class_operations()})


def _said(report):
    return " | ".join(f"{item.what} {item.why or ''}" for item in report.notVerified)


def test_a_confirmed_empty_answer_costs_one_call_and_plans_and_judges_nothing(model, app):
    orch, client = _run(model, app, CONFIRMED)
    assert client.calls == 1 and orch._requirements == []
    assert orch._requirements_to_judge() == [] and orch._collect_requirement_issues() == []
    assert client.calls == 1, "nothing derived reaches the judge or the repair loop"
    assert "could not be extracted" not in _said(_report(orch))


@pytest.mark.parametrize("run", RECORD["runs"])
def test_the_recorded_answers_no_longer_frighten_the_user(model, app, run):
    """The recorded answers predate the confirmation: asked twice still, but told in calm words."""
    orch, client = _run(model, app, *run["answers"], reports=[{"responses": run["responses"]}])
    assert client.calls == 2
    report = _report(orch)
    assert "could not be extracted" not in _said(report) and "against your class diagram" in _said(report)
    classes = [item for item in report.verified + report.foundInCode if "class diagram" in item.what]
    assert sorted(name for item in classes for name in ("Author", "Book", "Loan", "Member") if name in item.what) == [
        "Author", "Book", "Loan", "Member"]


def test_each_operation_says_whether_it_ran(model, app):
    first, second, _ = ({"responses": run["responses"]} for run in RECORD["runs"])
    found = class_operations(str(app), model, [], [first])
    assert found["Loan"] == {"create": RAN, "list": IN_CODE, "change": RAN, "delete": RAN}
    assert found["Author"] == {"create": RAN, "list": IN_CODE, "change": IN_CODE, "delete": IN_CODE}
    assert found["Book"]["list"] == IN_CODE, "GET /book/count/ lists no book"
    refused = {"responses": [{"method": "DELETE", "path": "/author/1/", "status": 409, "failures": []},
                             {"method": "DELETE", "path": "/book/1/authors/1/", "status": 200, "failures": []}]}
    assert class_operations(str(app), model, [], [refused])["Author"]["delete"] == IN_CODE, "unlinking deletes no author"
    probed = [{"entities": {"Member": {"verdict": "created"}, "Book": {"verdict": "rejected"}}}]
    found = class_operations(str(app), model, probed, [])
    assert (found["Member"]["create"], found["Book"]["create"]) == (RAN, IN_CODE)


def test_a_missing_route_is_told_as_a_fact(model, app, tmp_path):
    (tmp_path / "main.py").write_text(
        "from fastapi import FastAPI\napp = FastAPI()\n@app.get('/books')\ndef books(): ...\n", encoding="utf-8")
    orch, _ = _run(model, tmp_path, CONFIRMED)
    report = _report(orch)
    assert "no route found: create, change and delete" in _said(report)
    assert not report.shippedUnenforced and not report.failed


def test_routes_named_otherwise_than_their_class_are_found_through_its_create_check(tmp_path):
    names = {"Person": "people", "Child": "children", "BookLoan": "loans"}
    (tmp_path / "main.py").write_text("from fastapi import FastAPI\napp = FastAPI()\n" + "".join(
        f"@app.{method}('/{path}{one}')\ndef {path}_{method}(): ...\n" for path in (*names.values(), "shelves")
        for method, one in (("post", ""), ("get", ""), ("put", "/{id}"), ("delete", "/{id}"))), encoding="utf-8")
    people = DomainModel(name="People", types={Class(name=name) for name in (*names, "Rack")})
    probed = [{"entities": {name: {"path": f"/{path}", "verdict": "created"} for name, path in names.items()}}]

    found = class_operations(str(tmp_path), people, probed, [])

    # Rack is served as /shelves: nothing says so, and nothing is said about it.
    assert found == {name: {"create": RAN, "list": IN_CODE, "change": IN_CODE, "delete": IN_CODE} for name in names}


def test_an_app_whose_routes_cannot_be_read_gets_no_claim(model, tmp_path):
    (tmp_path / "main.go").write_text("package main\n", encoding="utf-8")
    orch, _ = _run(model, tmp_path, CONFIRMED)
    assert orch._class_operations() is None


def test_a_request_that_narrows_the_app_is_held_to_its_own_words(model, app):
    orch, client = _run(model, app, STATED)
    assert client.calls == 1 and [item["text"] for item in orch._requirements] == ["The app only lists books"]
    assert orch._class_operations() is None


def test_an_extraction_that_failed_is_still_told(model, app):
    orch, client = _run(model, app, *[None] * 8)
    assert orch._requirements is None and orch._class_operations() is None
    assert any("requirement extraction failed" in issue for issue in orch._collect_requirement_issues())
