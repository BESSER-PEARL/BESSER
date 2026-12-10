"""The API workflows a run verified travel with the app, and a modify run replays them.

Before: a modify run started with no workflow, and the recipe, once over its size budget,
kept a workflow's method and path only. Now ``.besser_api_workflows.json`` keeps each
definition whole within its own bound. A workflow that passed on the previous version and
fails on the delivered tree was a regression to confirm, never a blocker and never repaired;
since S22 every Phase 3 sweep of a modify run replays them, and one that fails is a
blocker the repair loop works on, unless this run's request removed what it tests.
"""

from __future__ import annotations

import json
import logging

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, PrimitiveDataType, Property
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator, ValidationIssue
from besser.spec_driven_agent.state import api_workflows
from besser.spec_driven_agent.state.api_workflows import WORKFLOWS_FILENAME, load_workflows, save_workflows
from besser.spec_driven_agent.validation import api_probe
from besser.spec_driven_agent.validation.issues import (
    OPEN_SINCE_PREVIOUS,
    _classify_issue,
    is_completion_issue,
    is_not_confirmed,
)


class _Usage:
    estimated_cost = 0.0

    def summary(self) -> dict:
        return {"api_calls": 0, "cost_usd": 0.0}


class _Client:
    model = "test-model"
    usage = _Usage()
    max_tokens = 4096

    def chat(self, **kwargs):
        raise AssertionError("no LLM call expected")


def _orch(tmp_path, **kwargs) -> LLMOrchestrator:
    cls = Class(name="Book")
    cls.attributes = {Property(name="title", type=PrimitiveDataType("str"), is_id=True)}
    return LLMOrchestrator(
        llm_client=_Client(), domain_model=DomainModel(name="Library", types={cls}), output_dir=str(tmp_path),
        enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False, **kwargs,
    )


def _requests(title="Dune"):
    return [{"method": "POST", "path": "/book/", "json": {"title": title, "pages": 412}, "expected_status": 201},
            {"method": "GET", "path": "/book/{{0.id}}/", "expected_fields": {"title": title}}]


def _workflow(scenario_id, status="passed", title="Dune", backend=None):
    return {"scenario_id": scenario_id, "scenario": {"requests": _requests(title), "backend": backend},
            "status": status}


def _record(scenario_id, title="Dune", revision="r1"):
    """A ``test_api`` record as the run retains it."""
    return {"scenario_id": scenario_id, "scenario": {"requests": _requests(title), "backend": None},
            "revision": revision, "report": {"status": "passed", "boot": "ok", "responses": [
                {"method": "POST", "path": "/book/", "status": 201, "json": {"id": 1, "title": title}}]}}


def test_the_workflows_file_keeps_request_bodies_and_reads_back(tmp_path):
    save_workflows(str(tmp_path), [_workflow("add-book"), _workflow("old", status="failed")])

    assert load_workflows(str(tmp_path)) == [_workflow("add-book"), _workflow("old", status="failed")]


def test_the_workflows_file_is_bounded_whole_workflow_by_whole_workflow(tmp_path, monkeypatch):
    monkeypatch.setattr(api_workflows, "MAX_WORKFLOWS_BYTES", 900)
    big = _workflow("big", title="x" * 1000)

    save_workflows(str(tmp_path), [_workflow("first"), big, _workflow("third")])

    assert [w["scenario_id"] for w in load_workflows(str(tmp_path))] == ["first", "third"]


@pytest.mark.parametrize("content", [
    "not json", json.dumps({"workflows": [{"scenario_id": "x", "scenario": {"requests": "rm -rf"}}]}),
    json.dumps({"workflows": [_workflow("a")]}) + " " * (api_workflows.MAX_WORKFLOWS_BYTES + 1),
], ids=["not-json", "invalid-definition", "oversized"])
def test_a_planted_or_oversized_workflows_file_is_not_read(tmp_path, content):
    (tmp_path / WORKFLOWS_FILENAME).write_text(content, encoding="utf-8")

    assert load_workflows(str(tmp_path)) == []


def test_a_recipe_over_its_budget_still_leaves_the_workflow_bodies(tmp_path):
    """Before: the size cuts left {'method': 'POST', 'path': '/book/'} and nothing to replay."""
    orch = _orch(tmp_path)
    orch._api_scenarios = {"named:add-book": _record("add-book", revision=orch._workspace_revision())}
    # Kept by the first cut (a path), so the recipe is still over its budget at the second.
    orch.tool_calls_log = [{"tool": "read_file", "input": {"path": f"{'d/' * 150}f{i}.py"}, "success": True}
                           for i in range(600)]

    orch._save_recipe("add books", elapsed=1.0)

    recipe = json.loads((tmp_path / ".besser_recipe.json").read_text(encoding="utf-8"))
    assert recipe["recipe_shortened"]["api_bodies_cut"] > 0
    assert "json" not in recipe["api_scenarios"][0]["scenario"]["requests"][0]
    [kept] = load_workflows(str(tmp_path))
    assert kept["scenario"]["requests"][0]["json"] == {"title": "Dune", "pages": 412}
    assert kept["status"] == "passed"


def _replayed(monkeypatch, report):
    calls = []

    def probe(output_dir, requests, backend=None):
        calls.append(requests)
        return report

    monkeypatch.setattr(api_probe, "probe_api_scenario", probe)
    return calls


_FAILED = {"status": "failed", "boot": "ok", "assertion_failures": [
    {"request": 1, "field": "title", "expected": "Dune", "actual": None}], "responses": []}


def test_a_workflow_the_change_broke_is_a_blocker_named_as_a_regression(tmp_path, monkeypatch):
    """Before S22: a ``regression to confirm:`` warning, not confirmed, never a blocker."""
    orch = _orch(tmp_path)
    orch._modify_mode = True
    orch._seed_baseline = []
    orch._seed_workflows = [_workflow("add-book"), _workflow("never-passed", status="failed")]
    calls = _replayed(monkeypatch, _FAILED)

    orch._modify_end_checks()

    assert calls == [_requests()]
    [issue] = orch._validation_issues
    assert issue.message.startswith("regression: api scenario add-book passed on the previous version "
                                    "and fails now: ")
    assert issue.severity == "blocker" and is_completion_issue(issue) and not is_not_confirmed(issue)
    # What the agent needs to repair it, or to replace a workflow the request changed.
    assert '"path": "/book/"' in issue.message and "scenario_id 'add-book'" in issue.message
    assert orch._seed_regressions == [issue.message]
    assert orch._api_workflows_to_keep() == []


def test_the_phase3_sweep_replays_the_seeds_workflows_and_validate_app_does_not(tmp_path, monkeypatch):
    orch = _orch(tmp_path, enable_requirements_ledger=False)
    orch._modify_mode = True
    orch._seed_workflows = [_workflow("add-book")]
    calls = _replayed(monkeypatch, _FAILED)

    assert not any(i.message.startswith("regression:") for i in orch._verify_workspace())
    assert calls == []
    swept = [i for i in orch._collect_validation_issues() if i.message.startswith("regression:")]
    assert [i.severity for i in swept] == ["blocker"] and len(calls) == 1
    # The same tree is not replayed twice.
    orch._collect_validation_issues()
    assert len(calls) == 1


@pytest.mark.parametrize("repaired", [True, False], ids=["repaired", "not-repaired"])
def test_a_regression_found_in_phase3_is_repaired_or_stays_a_blocker(tmp_path, monkeypatch, repaired):
    """Scripted modify run whose edit broke the create flow of a workflow that passed before.
    Before S22 the replay ran after Phase 3: no fix attempt ever saw the regression."""
    orch = _orch(tmp_path, enable_requirements_ledger=False, auto_fix_issues=True)
    orch._modify_mode = True
    orch._seed_baseline = []
    orch._seed_workflows = [_workflow("add-book")]
    (tmp_path / "notes.md").write_text("broken\n", encoding="utf-8")
    monkeypatch.setattr(api_probe, "probe_api_scenario", lambda output_dir, requests, backend=None: (
        {"status": "passed", "boot": "ok", "responses": []}
        if (tmp_path / "notes.md").read_text(encoding="utf-8") == "fixed\n" else _FAILED))
    handed = []

    def fix(blockers, is_first_attempt):
        handed.extend(b.message for b in blockers)
        (tmp_path / "notes.md").write_text("fixed\n" if repaired else "still broken\n", encoding="utf-8")
        return 1

    monkeypatch.setattr(orch, "_invoke_phase3_fix_loop", fix)

    orch._run_phase3_repair_cycle()
    orch._modify_end_checks()

    assert any(message.startswith("regression: api scenario add-book") for message in handed)
    regressions = [i for i in orch._validation_issues if i.message.startswith("regression:")]
    if repaired:
        assert regressions == [] and orch._seed_regressions == []
        assert orch._phase3_exit_reason == "all blockers fixed"
        assert orch._api_workflows_to_keep() == [_workflow("add-book")]
    else:
        assert [i.severity for i in regressions] == ["blocker"]
        assert orch._seed_regressions == [regressions[0].message]
        assert orch._api_workflows_to_keep() == []


def test_a_workflow_this_run_replaced_under_its_id_in_phase3_is_not_a_regression(tmp_path, monkeypatch):
    """The request changed what the workflow tests: the agent ran the corrected workflow under its id."""
    orch = _orch(tmp_path, enable_requirements_ledger=False)
    orch._modify_mode = True
    orch._seed_workflows = [_workflow("add-book")]
    _replayed(monkeypatch, _FAILED)
    assert any(i.message.startswith("regression:") for i in orch._collect_validation_issues())

    orch._api_scenarios = {"named:add-book": _record("add-book", title="Emma",
                                                     revision=orch._workspace_revision())}

    assert not any(i.message.startswith("regression:") for i in orch._collect_validation_issues())


def test_the_phase3_sweep_does_not_report_a_workflow_about_what_the_request_removed(tmp_path, monkeypatch):
    """A workflow whose first failing request is about a class the model change removed is retired, not a blocker."""
    orch = _orch(tmp_path, enable_requirements_ledger=False)
    orch._modify_mode = True
    orch._model_change = _model_change(removed=("Book",))
    orch._seed_workflows = [_workflow("add-book")]
    calls = _replayed(monkeypatch, _NOT_FOUND)

    assert not any(i.message.startswith("regression:") for i in orch._collect_validation_issues())
    assert len(calls) == 1


def test_the_phase3_sweep_does_not_replay_on_a_tree_whose_backend_does_not_start(tmp_path, monkeypatch):
    """The sweep's own startup finding says the workflows cannot run; it is reported on its own."""
    orch = _orch(tmp_path, enable_requirements_ledger=False)
    orch._modify_mode = True
    orch._seed_workflows = [_workflow("add-book")]
    calls = _replayed(monkeypatch, _FAILED)
    monkeypatch.setattr(orch, "_collect_execution_issues", lambda: [_STARTUP])

    issues = orch._collect_validation_issues()

    assert calls == [] and not any(i.message.startswith("regression:") for i in issues)


def test_a_regression_names_no_header_value_of_its_requests(tmp_path, monkeypatch):
    """The blocker quotes the workflow's requests; a header value may be a credential (``redact_scenario_headers``)."""
    orch = _orch(tmp_path, enable_requirements_ledger=False)
    orch._modify_mode = True
    workflow = _workflow("add-book")
    workflow["scenario"]["requests"][0]["headers"] = {"X-API-Key": "k-417-secret", "Accept": "application/json"}
    orch._seed_workflows = [workflow]
    _replayed(monkeypatch, _FAILED)

    [regression] = [i.message for i in orch._collect_validation_issues() if i.message.startswith("regression:")]

    assert "k-417-secret" not in regression and '"X-API-Key": "[REDACTED]"' in regression
    assert '"Accept": "application/json"' in regression


@pytest.mark.parametrize("report", [{"status": "passed", "boot": "ok", "responses": []},
                                    {"status": "error", "boot": "timeout", "responses": []},
                                    {"status": "error", "boot": "not_started",
                                     "error": "Select exactly one generated FastAPI backend"}])
def test_a_workflow_that_passes_or_could_not_run_is_kept_for_the_next_run(tmp_path, monkeypatch, report):
    orch = _orch(tmp_path)
    orch._modify_mode = True
    orch._seed_workflows = [_workflow("add-book")]
    _replayed(monkeypatch, report)

    orch._modify_end_checks()

    assert orch._validation_issues == []
    assert orch._api_workflows_to_keep() == [_workflow("add-book")]


def test_a_replayed_workflow_that_passes_confirms_the_requirements_it_checks(tmp_path, monkeypatch):
    """Before: a modify run downgraded to unverified the requirements the previous version's
    workflows confirmed, though they were replayed on the delivered tree and passed."""
    router = tmp_path / "backend" / "routers" / "book.py"
    router.parent.mkdir(parents=True)
    router.write_text("from fastapi import APIRouter, HTTPException\nrouter = APIRouter(prefix='/book')\n\n\n"
                      "@router.post('/')\ndef create_book(book: dict):\n    if not book.get('title'):\n"
                      "        raise HTTPException(status_code=400, detail='a book needs a title')\n"
                      "    return book\n", encoding="utf-8")
    orch = _orch(tmp_path)
    orch._modify_mode = True
    orch._seed_workflows = [_workflow("add-book")]
    orch._requirement_verdicts = [{
        "id": 1, "text": "A book needs a title", "kind": "rule", "status": "implemented", "note": "",
        "evidence": [{"path": "backend/routers/book.py", "line": "if not book.get('title'):"}]}]
    _replayed(monkeypatch, {"status": "passed", "boot": "ok", "responses": [
        {"index": 0, "method": "POST", "path": "/book/", "status": 201, "json": {"id": 1, "title": "Dune"}}]})

    assert orch._checks_that_ran()["exercised"] == set()
    orch._modify_end_checks()

    assert orch._checks_that_ran()["exercised"] == {("POST", "/book/")}
    orch._save_recipe("rename a field", elapsed=1.0)
    recipe = json.loads((tmp_path / ".besser_recipe.json").read_text(encoding="utf-8"))
    assert recipe["requirements"][0]["verification"] == "verified"


_STARTUP = "application startup: backend: ImportError: cannot import name 'Book'"


@pytest.mark.parametrize("startup", [ValidationIssue("blocker", _STARTUP),
                                     ValidationIssue("warning", OPEN_SINCE_PREVIOUS + _STARTUP)],
                         ids=["new", "open-since-previous"])
def test_a_workflow_is_not_replayed_on_a_tree_whose_backend_does_not_start(tmp_path, monkeypatch, startup):
    """Before: each replay booted again and repeated the startup failure as its own regression;
    and a startup failure the previous version already had, once labelled, did not stop it."""
    orch = _orch(tmp_path)
    orch._modify_mode = True
    orch._seed_workflows = [_workflow("add-book")]
    orch._validation_issues = [startup]
    calls = _replayed(monkeypatch, {"status": "error", "boot": "failed", "error": "ImportError", "responses": []})

    orch._modify_end_checks()

    assert calls == [] and orch._validation_issues == [startup]
    assert orch._api_workflows_to_keep() == [_workflow("add-book")]


@pytest.mark.parametrize("present", [True, False], ids=["backend-present", "backend-removed"])
def test_a_workflow_whose_backend_folder_is_gone_is_dropped(tmp_path, monkeypatch, caplog, present):
    """Before: the probe found no such service, so the workflow counted as not run and was carried forever."""
    if present:
        (tmp_path / "services" / "api").mkdir(parents=True)
    orch = _orch(tmp_path)
    orch._modify_mode = True
    orch._seed_workflows = [_workflow("add-book", backend="services/api")]
    calls = _replayed(monkeypatch, {"status": "passed", "boot": "ok", "responses": []})

    with caplog.at_level(logging.INFO):
        orch._modify_end_checks()

    assert orch._validation_issues == []
    if present:
        assert len(calls) == 1 and orch._api_workflows_to_keep() == [_workflow("add-book", backend="services/api")]
    else:
        assert calls == [] and orch._api_workflows_to_keep() == []
        assert "add-book" in caplog.text and "services/api" in caplog.text


def test_a_pass_on_an_earlier_tree_is_saved_without_the_passed_claim(tmp_path):
    """Before: the last report's status was saved whatever tree it ran on, and the next run replayed it."""
    orch = _orch(tmp_path)
    current = orch._workspace_revision()
    orch._api_scenarios = {"named:add-book": _record("add-book", revision=current),
                           "named:old": _record("old", revision="an-earlier-tree")}

    assert [(w["scenario_id"], w["status"]) for w in orch._api_workflows_to_keep()] == [
        ("add-book", "passed"), ("old", None)]


def test_a_workflow_saved_without_a_status_is_carried_and_not_replayed(tmp_path, monkeypatch):
    """Before: it was skipped and so left out of the next file, gone after one run."""
    orch = _orch(tmp_path)
    orch._modify_mode = True
    orch._seed_workflows = [_workflow("old", status=None)]
    calls = _replayed(monkeypatch, _FAILED)

    orch._modify_end_checks()

    assert calls == [] and orch._validation_issues == []
    assert orch._api_workflows_to_keep() == [_workflow("old", status=None)]


def test_a_workflow_this_run_kept_under_the_same_id_is_not_replayed(tmp_path, monkeypatch):
    orch = _orch(tmp_path)
    orch._modify_mode = True
    orch._seed_workflows = [_workflow("add-book")]
    orch._api_scenarios = {"named:add-book": _record("add-book", title="Emma")}
    calls = _replayed(monkeypatch, _FAILED)

    orch._modify_end_checks()

    assert calls == [] and orch._validation_issues == []
    assert [w["scenario"]["requests"][0]["json"]["title"] for w in orch._api_workflows_to_keep()] == ["Emma"]


def test_a_modify_run_replays_the_seeds_workflows_on_the_delivered_tree(tmp_path, monkeypatch):
    save_workflows(str(tmp_path), [_workflow("add-book")])
    orch = _orch(tmp_path)
    for name, stub in {"_validate_phase1_output": lambda: [], "_run_phase2": lambda instr, extra_issues=None: None,
                       "_create_snapshot": lambda: None, "_remove_snapshot": lambda: None,
                       "_run_phase3_validation": lambda: None}.items():
        monkeypatch.setattr(orch, name, stub)
    _replayed(monkeypatch, _FAILED)

    orch.modify("Rename the book title field")

    assert any(i.message.startswith("regression: api scenario add-book") for i in orch._validation_issues)
    # Not carried: the next run does not replay a workflow the change broke.
    assert load_workflows(str(tmp_path)) == []


_NOT_FOUND = {"status": "failed", "boot": "ok", "responses": [], "assertion_failures": [
    {"index": 0, "message": "expected HTTP 2xx, got 404"}, {"index": 1, "message": "expected HTTP 2xx, got 422"}]}


def _model_change(**kwargs):
    from besser.spec_driven_agent.planning.model_change import ModelChange
    return ModelChange("small", "attributes", 0.0, kwargs.get("removed", ()), (), kwargs.get("renamed", ()))


@pytest.mark.parametrize("change", [
    {"renamed": (("Book.pages", "Book.pageCount"),)}, {"removed": ("Book",)}], ids=["attribute-renamed", "class-removed"])
def test_a_workflow_about_what_the_model_change_removed_or_renamed_is_retired_by_the_request(
        tmp_path, monkeypatch, change):
    """A request that removed or renamed a part of the app reported the workflows of that part as
    regressions, although failing was what the request asked for."""
    orch = _orch(tmp_path)
    orch._modify_mode = True
    orch._model_change = _model_change(**change)
    orch._seed_workflows = [_workflow("add-book")]
    _replayed(monkeypatch, _NOT_FOUND)

    orch._modify_end_checks()

    assert orch._validation_issues == [] and orch._api_workflows_to_keep() == []
    [retired] = orch._retired_api_scenarios
    assert retired["scenario_id"] == "add-book" and retired["retired_by"] == "request"


def _with_removed_router(tmp_path, replaced):
    router = tmp_path / "backend" / "routers" / "book.py"
    router.parent.mkdir(parents=True)
    router.write_text("router = None\n", encoding="utf-8")
    orch = _orch(tmp_path)
    router.unlink()
    orch._modify_mode = True
    orch._previous_verdicts = [{"id": 4, "text": "Books can be managed", "status": "implemented",
                                "evidence": [{"path": "backend/routers/book.py", "line": "router = None"}]}]
    orch._replaced_ids = replaced
    orch._seed_workflows = [_workflow("add-book")]
    return orch


def test_a_workflow_on_the_route_of_a_file_a_replaced_requirement_cited_is_retired(tmp_path, monkeypatch):
    orch = _with_removed_router(tmp_path, {4})
    _replayed(monkeypatch, _NOT_FOUND)

    orch._modify_end_checks()

    assert orch._validation_issues == [] and orch._retired_api_scenarios[0]["retired_by"] == "request"


@pytest.mark.parametrize("change", [None, {"removed": ("Author",)}], ids=["no-change", "another-class"])
def test_a_workflow_whose_file_went_without_a_request_for_it_stays_a_regression(tmp_path, monkeypatch, change):
    """The file is gone but nothing the request replaced cited it, and the model change is elsewhere:
    the failure may be a real regression, so it is still reported as one."""
    orch = _with_removed_router(tmp_path, set())
    orch._model_change = _model_change(**change) if change else None
    _replayed(monkeypatch, _NOT_FOUND)

    orch._modify_end_checks()

    [issue] = orch._validation_issues
    assert issue.message.startswith("regression: api scenario add-book")
    assert orch._retired_api_scenarios == []


@pytest.mark.parametrize("removed", [("Author", "Author.title"), ("Author.title",)],
                         ids=["class-removed", "attribute-removed"])
def test_a_workflow_of_another_class_with_a_field_of_the_same_name_stays_a_regression(
        tmp_path, monkeypatch, removed):
    """Review of de1c919e9: removing Author (which the model change lists with Author.title) retired a
    failing add-book workflow because its body has a 'title' key, hiding a real regression."""
    orch = _orch(tmp_path)
    orch._modify_mode = True
    orch._model_change = _model_change(removed=removed)
    orch._seed_workflows = [_workflow("add-book")]
    _replayed(monkeypatch, _NOT_FOUND)

    orch._modify_end_checks()

    [issue] = orch._validation_issues
    assert issue.message.startswith("regression: api scenario add-book")
    assert orch._retired_api_scenarios == []


def _summary(contact_fax=True, statuses=("CANCELLED", "DONE", "OPEN"), visit_customer=True, visit_ref=True):
    """A recorded ``user_model``: Customer and Agent inherit Contact's fields; Supplier has its own fax."""
    def cls(attributes, parents=(), abstract=False):
        return {"abstract": abstract, "parents": list(parents),
                "attributes": {name: {"type": kind, "optional": False} for name, kind in attributes.items()}}

    contact = {"name": "str", **({"fax": "str"} if contact_fax else {})}
    ends = ["Customer.visits[0..*] - Visit.customer[1..1]"] if visit_customer else []
    return {"classes": {"Contact": cls(contact, abstract=True), "Customer": cls({"birthDate": "date"}, ["Contact"]),
                        "Agent": cls({"desk": "str"}, ["Contact"]), "Supplier": cls({"fax": "str"}),
                        "Visit": cls({"status": "VisitStatus", "note": "str",
                                      **({"external_id": "str"} if visit_ref else {})})},
            "enumerations": {"VisitStatus": {"literals": list(statuses)}},
            "associations": {f"assoc_{i}": {"ends": e} for i, e in enumerate(ends)}}


def _changed(**new):
    from besser.spec_driven_agent.planning.model_change import compare_models
    return compare_models(_summary(), _summary(**new))


# A recorded replay: the subclass route still answers, without the field the parent class lost.
_CUSTOMER_FAX = [
    {"method": "POST", "path": "/customer/", "json": {"name": "Ann", "birthDate": "1990-04-15", "fax": "+1 555"},
     "expected_status": 200, "expected_fields": {"customer.name": "Ann", "customer.fax": "+1 555"}},
    {"method": "GET", "path": "/customer/{{0.customer.id}}/", "expected_fields": {"customer.fax": "+1 555"}}]
_FAX_MISSING = {"status": "failed", "boot": "ok", "responses": [], "assertion_failures": [
    {"index": 0, "message": "JSON path 'customer.fax' was not present; the top-level keys are 'customer'"},
    {"index": 1, "message": "JSON path 'customer.fax' was not present; the top-level keys are 'customer'"}]}


def _replay_one(tmp_path, monkeypatch, change, requests, report):
    orch = _orch(tmp_path)
    orch._modify_mode = True
    orch._model_change = change
    orch._seed_workflows = [{"scenario_id": "flow", "scenario": {"requests": requests, "backend": None},
                             "status": "passed"}]
    _replayed(monkeypatch, report)
    orch._modify_end_checks()
    return orch


@pytest.mark.parametrize("requests", [_CUSTOMER_FAX, _CUSTOMER_FAX[1:]], ids=["body-and-fields", "fields-only"])
def test_a_workflow_about_an_attribute_removed_from_a_parent_class_is_retired_on_a_subclass_route(
        tmp_path, monkeypatch, requests):
    """A model change removed an attribute of an abstract parent class: the subclass's workflow failed on
    that field and was reported as a regression to restore, so the next run put the attribute back."""
    orch = _replay_one(tmp_path, monkeypatch, _changed(contact_fax=False), requests, _FAX_MISSING)

    assert orch._validation_issues == [] and orch._seed_regressions == []
    [retired] = orch._retired_api_scenarios
    assert retired["retired_by"] == "request" and "Contact.fax" in retired["reason"]


@pytest.mark.parametrize("change, request_", [
    ({"statuses": ("DONE", "OPEN")},
     {"method": "POST", "path": "/visit/", "json": {"note": "n", "status": "CANCELLED"}, "expected_status": 200}),
    ({"visit_customer": False},
     {"method": "POST", "path": "/visit/", "json": {"note": "n", "status": "OPEN", "customer": 1},
      "expected_fields": {"visit.customer_id": 1}}),
    ({"visit_ref": False},
     {"method": "POST", "path": "/visit/", "json": {"note": "n", "status": "OPEN", "external_id": "x-1"}}),
], ids=["literal-removed", "association-end-removed", "attribute-named-like-a-key"])
def test_a_workflow_about_a_removed_literal_or_association_end_is_retired(tmp_path, monkeypatch, change, request_):
    report = {"status": "failed", "boot": "ok", "responses": [],
              "assertion_failures": [{"index": 0, "message": "expected HTTP 2xx, got 422"}]}

    orch = _replay_one(tmp_path, monkeypatch, _changed(**change), [request_], report)

    assert orch._validation_issues == [] and orch._retired_api_scenarios[0]["retired_by"] == "request"


def test_a_workflow_of_a_class_that_does_not_inherit_the_removed_attribute_stays_a_regression(
        tmp_path, monkeypatch):
    """Supplier has a fax of its own: losing it on the supplier route is not what the change asked for."""
    requests = [{**request, "path": request["path"].replace("customer", "supplier")} for request in _CUSTOMER_FAX]

    orch = _replay_one(tmp_path, monkeypatch, _changed(contact_fax=False), requests, _FAX_MISSING)

    [issue] = orch._validation_issues
    assert issue.message.startswith("regression: api scenario flow") and orch._retired_api_scenarios == []


def test_a_workflow_on_the_route_of_a_file_this_runs_checklist_removed_is_retired(tmp_path, monkeypatch):
    """The request removed a class without a model change: its checklist deleted the class's router,
    and the workflows that first fail on that route were reported as regressions."""
    orch = _with_removed_router(tmp_path, set())
    (tmp_path / "backend" / "routers" / "book.py").write_text("router = None\n", encoding="utf-8")
    orch.executor.set_tasks(["Delete backend/routers/book.py and its include from backend/main.py"])
    assert json.loads(orch.executor.execute("delete_file", {"path": "backend/routers/book.py"}))["status"] == "deleted"
    orch.executor.execute("task_list", {"done": [1]})
    _replayed(monkeypatch, _NOT_FOUND)

    orch._modify_end_checks()

    assert orch._validation_issues == []
    [retired] = orch._retired_api_scenarios
    assert retired["retired_by"] == "request" and "backend/routers/book.py" in retired["reason"]


def test_a_checklist_item_that_only_names_the_file_that_went_does_not_retire_its_workflow(tmp_path, monkeypatch):
    """Live-shaped mirror: the request edits the book router, which is gone at the end by mistake.
    An item that merely names the file did not remove it: the failure stays a regression."""
    orch = _with_removed_router(tmp_path, set())
    orch.executor.set_tasks(["Add a title filter to the list endpoint in backend/routers/book.py"])
    orch.executor.execute("task_list", {"done": [1]})
    _replayed(monkeypatch, _NOT_FOUND)

    orch._modify_end_checks()

    [issue] = orch._validation_issues
    assert issue.message.startswith("regression: api scenario add-book")
    assert orch._retired_api_scenarios == []


def test_a_dropped_checklist_item_does_not_retire_the_workflow_of_a_file_that_went(tmp_path, monkeypatch):
    orch = _with_removed_router(tmp_path, set())
    orch.executor.set_tasks(["Delete backend/routers/book.py"])
    orch.executor.execute("task_list", {"drop": [{"id": 1, "reason": "not requested"}]})
    _replayed(monkeypatch, _NOT_FOUND)

    orch._modify_end_checks()

    [issue] = orch._validation_issues
    assert issue.message.startswith("regression: api scenario add-book")


_CREATED_AND_READ = {"status": "passed", "boot": "ok", "backend": "backend", "responses": [
    {"method": "POST", "path": "/book/", "status": 201, "json": {"id": 1, "title": "Dune"}},
    {"method": "GET", "path": "/book/1/", "status": 200, "json": {"id": 1, "title": "Dune"}}]}


def test_a_replayed_workflow_that_created_a_record_settles_the_create_the_probe_could_not_try(
        tmp_path, monkeypatch):
    """The probe could not build a create and listed it as not tested, while a workflow this edit
    replayed on the delivered tree created and read that record."""
    orch = _orch(tmp_path)
    orch._modify_mode = True
    orch._seed_workflows = [_workflow("add-book")]
    other = ("runtime unverified: create unverified: backend: POST /author/ - no request could be "
             "constructed; unresolved related IDs")
    orch._validation_issues = [
        ValidationIssue("warning", "runtime unverified: create unverified: backend: POST /book/ - no request "
                                   "could be constructed; unresolved related IDs"),
        ValidationIssue("warning", other)]
    _replayed(monkeypatch, _CREATED_AND_READ)

    orch._modify_end_checks()

    assert [issue.message for issue in orch._validation_issues] == [other]


_OLD_REGRESSION = ("regression to confirm: api scenario add-book passed on the previous version and fails now: "
                   '{"assertion_failures": []}')


def test_a_modify_run_from_a_run_saved_before_s22_reads_its_regression_to_confirm_as_a_warning(
        tmp_path, monkeypatch):
    """Review of S22: a run saved before S22 holds a ``regression to confirm:`` warning, and a modify
    run starting from it read that as an unclassified finding (an error under pytest)."""
    (tmp_path / ".besser_recipe.json").write_text(json.dumps({"validation_issues": [
        {"severity": "warning", "message": _OLD_REGRESSION}]}), encoding="utf-8")
    orch = _orch(tmp_path)
    for name, stub in {"_validate_phase1_output": lambda: [], "_create_snapshot": lambda: None,
                       "_remove_snapshot": lambda: None, "_run_phase3_validation": lambda: None}.items():
        monkeypatch.setattr(orch, name, stub)
    monkeypatch.setattr(orch, "_run_phase2", lambda instr, extra_issues=None: orch._modify_opening_issues([]))

    orch.modify("Rename the book title field")

    assert orch._seed_baseline == [_OLD_REGRESSION] and orch._seed_regressions == []
    issue = _classify_issue(_OLD_REGRESSION)
    # As it was classified when it was written: a warning, not confirmed, never a blocker.
    assert issue.severity == "warning" and is_not_confirmed(issue) and not is_completion_issue(issue)


def _cancelled_by_the_first_replay(orch, monkeypatch):
    """A probe that cancels the run while it replays its first workflow, as Stop does mid-boot."""
    calls = []

    def probe(output_dir, requests, backend=None):
        calls.append(requests)
        orch.deadline.cancel()
        return _FAILED

    monkeypatch.setattr(api_probe, "probe_api_scenario", probe)
    return calls


def test_a_cancel_during_the_seed_replay_stops_it_before_the_next_workflow(tmp_path, monkeypatch):
    """Review of S22: the cancel check ran once per check, so a cancel waited for up to 10 app boots."""
    orch = _orch(tmp_path, enable_requirements_ledger=False)
    orch._modify_mode = True
    orch._seed_workflows = [_workflow("add-book"), _workflow("add-author"), _workflow("add-loan")]
    calls = _cancelled_by_the_first_replay(orch, monkeypatch)

    regressions = orch._seed_regression_issues([])

    assert len(calls) == 1 and len(regressions) == 1
    orch._modify_end_checks()
    # The one replayed on this tree keeps its result; the two not run are not lost: the next run replays them.
    assert len(calls) == 1
    assert [i.message for i in orch._validation_issues] == regressions
    assert [w["scenario_id"] for w in orch._carried_seed_workflows] == ["add-author", "add-loan"]


def test_a_cancel_during_the_replay_of_the_runs_own_workflows_stops_it_before_the_next(tmp_path, monkeypatch):
    orch = _orch(tmp_path)
    orch._api_scenarios = {f"named:{name}": _record(name, revision="an-earlier-tree")
                           for name in ("add-book", "add-author", "add-loan")}
    calls = _cancelled_by_the_first_replay(orch, monkeypatch)

    issues = orch._collect_api_scenario_issues()

    assert len(calls) == 1
    assert issues[0].startswith("api scenario: add-book failed")
    # The two not replayed are unknowns on this tree, not the earlier tree's pass, and stay due a replay.
    assert all(is_not_confirmed(issue) and "add-" in issue for issue in issues[1:]) and len(issues) == 3
    assert [record["revision"] for record in orch._api_scenarios.values()][1:] == ["an-earlier-tree"] * 2


def _registration_models(ticket_type_optional=False, name="ticketType"):
    """Run 1999a327's model change: the association class Registration (Attendee - Event) gains a
    required ``ticketType``. ``(base summary, new domain model)``."""
    from besser.BUML.metamodel.structural import (
        AssociationClass,
        BinaryAssociation,
        DateTimeType,
        Enumeration,
        EnumerationLiteral,
        Multiplicity,
        StringType,
    )
    from besser.spec_driven_agent.planning.model_change import model_summary

    def build(with_ticket_type):
        event, attendee = Class(name="Event"), Class(name="Attendee")
        event.attributes = {Property(name="title", type=StringType)}
        attendee.attributes = {Property(name="name", type=StringType)}
        link = BinaryAssociation(name="attendeeEvent", ends={
            Property(name="attendeeEvent", type=event, multiplicity=Multiplicity(0, "*")),
            Property(name="attendees", type=attendee, multiplicity=Multiplicity(0, "*"))})
        attributes = {Property(name="registrationDate", type=DateTimeType)}
        types = {event, attendee}
        if with_ticket_type:
            ticket = Enumeration(name="TicketType", literals={EnumerationLiteral(name="STANDARD")})
            attributes.add(Property(name=name, type=ticket, is_optional=ticket_type_optional))
            types.add(ticket)
        registration = AssociationClass(name="Registration", attributes=attributes, association=link)
        return DomainModel(name="Events", types={*types, registration}, associations={link})

    return model_summary(build(False)), build(True)


# The previous version's workflow and its replay on the delivered tree (event_registration c28ae30).
_LINK_UNLINK = [
    {"method": "POST", "path": "/event/", "expected_status": 200,
     "json": {"capacity": 30, "date": "2025-09-01T09:00:00", "title": "Link Event", "venue": "Hall C"}},
    {"method": "POST", "path": "/attendee/", "expected_status": 200,
     "json": {"email": "lin@example.com", "name": "Lin Link", "organisation": "Linkers"}},
    {"method": "POST", "path": "/event/{{0.event.id}}/attendees/{{1.attendee.id}}/", "expected_status": 422,
     "json": {"checkedIn": "NO"}},
    {"method": "POST", "path": "/event/{{0.event.id}}/attendees/{{1.attendee.id}}/", "expected_status": 200,
     "json": {"checkedIn": "NO", "registrationDate": "2025-08-15T12:00:00"}},
    {"method": "GET", "path": "/registration/{{0.event.id}}/{{1.attendee.id}}/",
     "expected_fields": {"checkedIn": "NO", "registrationDate": "2025-08-15T12:00:00"}},
    {"method": "POST", "path": "/attendee/{{1.attendee.id}}/attendeeEvent/{{0.event.id}}/", "expected_status": 400,
     "json": {"checkedIn": "YES", "registrationDate": "2025-08-15T12:00:00"}},
    {"method": "DELETE", "path": "/attendee/{{1.attendee.id}}/attendeeEvent/{{0.event.id}}/", "expected_status": 200},
]


def _refused(detail):
    return {"status": 422, "json": {"error": detail, "message": detail, "detail": detail}}


def _link_unlink_replay(detail="Registration requires ticketType"):
    return {"status": "failed", "boot": "ok", "assertion_failures": [
        {"index": 3, "message": "expected HTTP 200, got 422"},
        {"index": 4, "message": "expected HTTP 2xx, got 404"},
        {"index": 5, "message": "expected HTTP 400, got 422"},
        {"index": 6, "message": "expected HTTP 200, got 404"}], "responses": [
        {"index": 0, "method": "POST", "path": "/event/", "status": 200, "failures": [],
         "json": {"event": {"id": 1, "title": "Link Event", "venue": "Hall C"}, "attendees_ids": []}},
        {"index": 1, "method": "POST", "path": "/attendee/", "status": 200, "failures": [],
         "json": {"attendee": {"id": 1, "name": "Lin Link"}, "attendeeEvent_ids": []}},
        {"index": 2, "method": "POST", "path": "/event/1/attendees/1/", "failures": [],
         **_refused("Registration requires registrationDate, ticketType")},
        {"index": 3, "method": "POST", "path": "/event/1/attendees/1/", "failures": ["expected HTTP 200, got 422"],
         **_refused(detail)}]}


def _replay_link_unlink(tmp_path, monkeypatch, requests=_LINK_UNLINK, report=None, ticket_type_optional=False,
                        name="ticketType"):
    from besser.spec_driven_agent.planning.model_change import compare_models, model_summary

    base, new_model = _registration_models(ticket_type_optional, name)
    orch = LLMOrchestrator(
        llm_client=_Client(), domain_model=new_model, output_dir=str(tmp_path),
        enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False)
    orch._modify_mode = True
    orch._model_change = compare_models(base, model_summary(new_model))
    orch._seed_workflows = [{"scenario_id": "relationship-link-unlink-paths",
                             "scenario": {"requests": requests, "backend": None}, "status": "passed"}]
    _replayed(monkeypatch, report or _link_unlink_replay())
    orch._modify_end_checks()
    return orch


def test_a_link_workflow_without_an_attribute_the_model_change_made_required_is_retired(tmp_path, monkeypatch):
    """Run 1999a327: the model change added a required ``ticketType`` to the association class
    Registration. The previous version's link workflow, which links without it, got the 422 the model
    asks for and was reported as a regression to restore, which only breaking the model would fix."""
    orch = _replay_link_unlink(tmp_path, monkeypatch)

    assert orch._validation_issues == [] and orch._seed_regressions == []
    [retired] = orch._retired_api_scenarios
    assert retired["retired_by"] == "request" and "Registration.ticketType" in retired["reason"]


_WITH_TICKET = [*_LINK_UNLINK[:3], {**_LINK_UNLINK[3], "json": {**_LINK_UNLINK[3]["json"], "ticketType": "STANDARD"}},
                *_LINK_UNLINK[4:]]


@pytest.mark.parametrize("case", [
    {"ticket_type_optional": True},
    {"requests": _WITH_TICKET},
    {"report": _link_unlink_replay("Registration requires notes")},
    {"name": "detail", "report": _link_unlink_replay("Registration requires notes")},
], ids=["added-optional", "body-carries-it", "refusal-names-another-field", "named-like-an-error-key"])
def test_a_link_workflow_refused_for_another_reason_stays_a_regression(tmp_path, monkeypatch, case):
    orch = _replay_link_unlink(tmp_path, monkeypatch, **case)

    [issue] = orch._validation_issues
    assert issue.message.startswith("regression: api scenario relationship-link-unlink-paths")
    assert orch._retired_api_scenarios == []


def _link_unlink_regression(tmp_path, monkeypatch):
    """Run c71d5fbe (1999a327): the previous version's link workflow fails on this run's tree, unexplained by
    the request. A corrected workflow (``ticketType`` in the link body) passes."""
    orch = _orch(tmp_path, enable_requirements_ledger=False)
    orch._modify_mode = True
    orch._seed_workflows = [{"scenario_id": "relationship-link-unlink-paths",
                             "scenario": {"requests": _LINK_UNLINK, "backend": None}, "status": "passed"}]
    monkeypatch.setattr(api_probe, "probe_api_scenario", lambda output_dir, requests, backend=None: (
        {"status": "passed", "boot": "ok", "responses": []} if requests == _WITH_TICKET else _link_unlink_replay()))
    [regression] = [i.message for i in orch._collect_validation_issues() if i.message.startswith("regression:")]
    return orch, regression


def test_the_agent_can_read_and_replace_a_previous_versions_workflow_the_regression_names(tmp_path, monkeypatch):
    """Run c71d5fbe: the regression told the agent to restore or replace the workflow, and three
    ``test_api(action='get')`` calls on its id failed with "Unknown scenario_id": get, list and a
    correction knew only the workflows of this run."""
    orch, regression = _link_unlink_regression(tmp_path, monkeypatch)

    got = orch._test_api({"action": "get", "scenario_id": "relationship-link-unlink-paths"})
    assert "error" not in got, got
    assert "scenario_id 'relationship-link-unlink-paths' and a correction_reason" in regression
    assert "action='get'" in regression
    assert got["requests"] == _LINK_UNLINK and got["last_report"] == _link_unlink_replay()
    assert got["current_revision"] is True and "previous version" in got["previous_version"]
    [listed] = orch._test_api({"action": "list"})["scenarios"]
    assert listed["scenario_id"] == "relationship-link-unlink-paths" and listed["previous_version"] is True

    # A changed definition needs the reason, as for a workflow of this run.
    refused = orch._test_api({"scenario_id": "relationship-link-unlink-paths", "requests": _WITH_TICKET})
    assert "correction_reason" in refused["error"]
    report = orch._test_api({"scenario_id": "relationship-link-unlink-paths", "requests": _WITH_TICKET,
                             "correction_reason": "The model change made Registration.ticketType required."})
    assert report["status"] == "passed"
    assert orch._api_scenarios["named:relationship-link-unlink-paths"]["correction_history"][0][
        "previous_status"] == "failed"

    assert not any(i.message.startswith("regression:") for i in orch._collect_validation_issues())


def test_a_previous_versions_workflow_replayed_as_it_is_stays_a_regression(tmp_path, monkeypatch):
    """Run c71d5fbe replayed workflows by id alone (turn 79): a replay that still fails is no correction,
    so the workflow stays the previous version's and its failure a regression."""
    orch, _ = _link_unlink_regression(tmp_path, monkeypatch)

    report = orch._test_api({"action": "run", "scenario_id": "relationship-link-unlink-paths"})

    assert report["status"] == "failed" and orch._api_scenarios == {}
    assert any(i.message.startswith("regression: api scenario relationship-link-unlink-paths")
               for i in orch._collect_validation_issues())


def test_a_previous_versions_workflow_the_agent_retired_is_no_regression(tmp_path, monkeypatch):
    orch, _ = _link_unlink_regression(tmp_path, monkeypatch)

    retired = orch._test_api({"action": "retire", "scenario_id": "relationship-link-unlink-paths",
                              "correction_reason": "Replaced by registration-ticket-type-flow."})

    assert retired["retired"] == "relationship-link-unlink-paths"
    assert not any(i.message.startswith("regression:") for i in orch._collect_validation_issues())
    assert orch._test_api({"action": "list"})["scenarios"] == []
    assert "error" in orch._test_api({"action": "get", "scenario_id": "relationship-link-unlink-paths"})


def _checked_in_removed(tmp_path, monkeypatch, request_, event_checked_in=False):
    """A model change removes ``checkedIn`` from the association class Registration (event_registration's
    Attendee - Event link). The previous version's workflow tested it on a link route, whose path names
    the association's ends, not Registration, and the app refuses the field it no longer has."""
    from besser.BUML.metamodel.structural import (
        AssociationClass,
        BinaryAssociation,
        DateTimeType,
        Multiplicity,
        StringType,
    )
    from besser.spec_driven_agent.planning.model_change import compare_models, model_summary

    def build(with_checked_in):
        event, attendee = Class(name="Event"), Class(name="Attendee")
        event.attributes = {Property(name="title", type=StringType),
                            *([Property(name="checkedIn", type=StringType)] if event_checked_in else [])}
        attendee.attributes = {Property(name="name", type=StringType)}
        link = BinaryAssociation(name="attendeeEvent", ends={
            Property(name="attendeeEvent", type=event, multiplicity=Multiplicity(0, "*")),
            Property(name="attendees", type=attendee, multiplicity=Multiplicity(0, "*"))})
        attributes = {Property(name="registrationDate", type=DateTimeType),
                      *([Property(name="checkedIn", type=StringType)] if with_checked_in else [])}
        registration = AssociationClass(name="Registration", attributes=attributes, association=link)
        return DomainModel(name="Events", types={event, attendee, registration}, associations={link})

    new_model = build(False)
    orch = LLMOrchestrator(
        llm_client=_Client(), domain_model=new_model, output_dir=str(tmp_path),
        enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False)
    orch._modify_mode = True
    orch._model_change = compare_models(model_summary(build(True)), model_summary(new_model))
    orch._seed_workflows = [{"scenario_id": "relationship-link-unlink-paths",
                             "scenario": {"requests": [*_LINK_UNLINK[:2], request_], "backend": None},
                             "status": "passed"}]
    _replayed(monkeypatch, {"status": "failed", "boot": "ok", "responses": [], "assertion_failures": [
        {"index": 2, "message": "expected HTTP 200, got 422"}]})
    orch._modify_end_checks()
    return orch


@pytest.mark.parametrize("request_", [
    _LINK_UNLINK[3],
    {**_LINK_UNLINK[5], "expected_status": 200},
    {"method": "POST", "path": "/attendee/", "expected_status": 200,
     "json": {"name": "Pat", "attendeeEvent": [{"target": 1, "checkedIn": "NO",
                                                "registrationDate": "2025-05-01T10:00:00"}]}},
], ids=["event-link-route", "attendee-link-route", "nested-link-payload"])
def test_a_workflow_about_a_removed_association_class_attribute_on_a_link_route_is_retired(
        tmp_path, monkeypatch, request_):
    """cd1f4118a retired a workflow about a removed attribute only on its class's route (/registration/);
    an association class's links live on its ends' routes, so the same workflow on a link route was a
    regression to restore, which only putting the attribute back would clear."""
    orch = _checked_in_removed(tmp_path, monkeypatch, request_)

    assert orch._validation_issues == [] and orch._seed_regressions == []
    [retired] = orch._retired_api_scenarios
    assert retired["retired_by"] == "request" and "Registration.checkedIn" in retired["reason"]


def test_a_link_route_whose_class_has_its_own_attribute_of_that_name_stays_a_regression(tmp_path, monkeypatch):
    """Event has a checkedIn of its own: a failing create of an event that sends it is not about the link."""
    request_ = {"method": "POST", "path": "/event/", "expected_status": 200,
                "json": {"title": "Launch", "checkedIn": "NO"}}

    orch = _checked_in_removed(tmp_path, monkeypatch, request_, event_checked_in=True)

    [issue] = orch._validation_issues
    assert issue.message.startswith("regression: api scenario relationship-link-unlink-paths")
    assert orch._retired_api_scenarios == []


# Live run 2ec34a46 (9 December 2026, modify of c86449f8): the previous version's workflow
# ``capacity-and-checkin`` created its "today" event with the date of the day it passed,
# 2026-12-08, and checked in to it. Replayed the next day, the app's own rule "check-in only on
# the event's day" answered 409, on the unchanged previous version too: a ``regression:`` blocker
# that the change did not cause, handed to a fix attempt. Every probe runs on a fresh copy and
# database, so no leftover data or order was involved. This app keeps that rule.
_TODAY_RULE_APP = '''
import datetime
from fastapi import FastAPI, HTTPException

app = FastAPI()
EVENTS = {}


@app.post("/event/")
def create_event(body: dict):
    event = {"id": len(EVENTS) + 1, "title": body["title"], "date": body["date"], "checkedIn": "NO"}
    EVENTS[event["id"]] = event
    return event


@app.post("/event/{event_id}/check-in/")
def check_in(event_id: int):
    event = EVENTS[event_id]
    if datetime.date.fromisoformat(event["date"][:10]) != datetime.date.today():
        raise HTTPException(status_code=409, detail="Check-in is only allowed on the day of the event")
    event["checkedIn"] = "YES"
    return event


@app.get("/event/{event_id}/")
def read_event(event_id: int):
    return EVENTS[event_id]
'''


def _date_pinned_workflow():
    """Saved as passed on the day it ran: its "today" event holds that day's date, long gone."""
    return {"scenario_id": "capacity-and-checkin", "status": "passed", "scenario": {"backend": None, "requests": [
        {"method": "POST", "path": "/event/", "json": {"title": "Today Conf", "date": "2020-01-01T10:00:00"},
         "expected_fields": {"title": "Today Conf"}},
        {"method": "POST", "path": "/event/{{0.id}}/check-in/", "expected_status": 200},
        {"method": "GET", "path": "/event/{{0.id}}/", "expected_fields": {"checkedIn": "YES"}}]}}


@pytest.mark.parametrize("edit", ["unrelated", "breaks-create", "breaks-check-in"])
def test_a_workflow_that_fails_on_the_previous_version_too_is_no_regression(tmp_path, monkeypatch, edit):
    """Before: ``regression: api scenario capacity-and-checkin passed on the previous version and fails
    now`` on a run whose edit had nothing to do with it. Now the previous version's own tree is run first:
    a workflow that fails there no earlier and the same way is carried, not a blocker and not evidence. An
    edit that makes it fail earlier (the event create), or otherwise (the check-in), is still a regression."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    backend = tmp_path / "web_app" / "backend"
    backend.mkdir(parents=True)
    (backend / "main_api.py").write_text(_TODAY_RULE_APP, encoding="utf-8")
    (backend / "sql_alchemy.py").write_text("", encoding="utf-8")
    workflow = _date_pinned_workflow()
    save_workflows(str(tmp_path), [workflow])
    orch = _orch(tmp_path)

    def phase2(instructions, extra_issues=None):
        # The run changes the tree, as the live run's regeneration and edit did.
        source = _TODAY_RULE_APP + '\n\n@app.get("/venue/")\ndef venues():\n    return []\n'
        if edit == "breaks-create":
            source = source.replace('"title": body["title"]', '"title": body["name"]')
        if edit == "breaks-check-in":
            source = source.replace("status_code=409", "status_code=400")
        (backend / "main_api.py").write_text(source, encoding="utf-8")

    for name, stub in {"_validate_phase1_output": lambda: [], "_run_phase2": phase2,
                       "_create_snapshot": lambda: None, "_remove_snapshot": lambda: None,
                       "_run_phase3_validation": lambda: None}.items():
        monkeypatch.setattr(orch, name, stub)

    orch.modify("Make Venue.capacity required")

    regressions = [i.message for i in orch._validation_issues if i.message.startswith("regression:")]
    # What a Phase 3 sweep of the delivered tree adds (the live run's path).
    swept = orch._seed_regression_issues([])
    assert orch._replayed_seed_workflows == []
    if edit == "unrelated":
        assert regressions == [] and swept == [] and orch._seed_regressions == []
        assert load_workflows(str(tmp_path)) == [workflow]
    else:
        assert len(regressions) == 1 and regressions[0].startswith("regression: api scenario capacity-and-checkin")
        assert swept == regressions
        assert load_workflows(str(tmp_path)) == []
    # The check-in (request 1) is refused on the previous version's own tree too.
    assert orch._seed_control_failures == {"capacity-and-checkin": {
        "index": 1, "failures": ["expected HTTP 200, got 409"]}}


def test_the_previous_versions_failures_survive_a_resume(tmp_path):
    """A resume reads the workflows again on a tree the run already changed: the control result is kept."""
    orch = _orch(tmp_path)
    orch._modify_mode = True
    control = {"capacity-and-checkin": {"index": 1, "failures": ["expected HTTP 200, got 409"]}}
    orch._seed_control_failures = control
    state = json.loads(json.dumps(orch._modify_checkpoint_state()))

    resumed = _orch(tmp_path)
    resumed._restore_modify_state(state)

    assert resumed._seed_control_failures == control
