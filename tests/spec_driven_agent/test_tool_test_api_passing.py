"""A passing test_api run returns counts and ids, not every response body; failures stay in full.

Campaign 2026-12-09 (52 qwen4 runs): passing test_api results were 4.1% of all tool-result
characters, the bodies of checks that all passed. The retained report (action=get, the
judge, repair prompts, the recipe) keeps every response; only the tool result shrinks.
"""

from __future__ import annotations

import copy
import json

from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.agent.tools import dumps_for_model

# b01-n2's passing scenario as its recipe recorded it (.besser_recipe.json api_scenarios[0].report).
PASSED = json.loads(r'''{"status": "passed", "boot": "ok", "responses": [{"index": 0, "method": "GET", "path": "/health", "failures": [], "status": 200, "json": {"status": "healthy", "timestamp": "2026-12-09T21:19:44.472767", "database": "connected"}, "truncated": false, "reads_back": [], "failure_count": 0}, {"index": 1, "method": "POST", "path": "/recommendation/", "failures": [], "status": 200, "json": {"title": "Dune", "id": 1, "note": "Arrakis", "status": "ToTry", "category": "Film", "added_on": "2024-05-01"}, "truncated": false, "failure_count": 0}, {"index": 2, "method": "POST", "path": "/recommendation/", "failures": [], "status": 200, "json": {"title": "Piranesi", "id": 2, "note": null, "status": "Done", "category": "Book", "added_on": "2024-06-02"}, "truncated": false, "failure_count": 0}, {"index": 3, "method": "POST", "path": "/recommendation/", "failures": [], "status": 422, "json": {"detail": [{"type": "enum", "loc": ["body", "category"], "msg": "Input should be 'Book', 'Film', 'Place', 'Article', 'Restaurant', 'Recipe' or 'Other'", "input": "Bogus", "ctx": {"expected": "'Book', 'Film', 'Place', 'Article', 'Restaurant', 'Recipe' or 'Other'"}}]}, "truncated": false, "failure_count": 0}, {"index": 4, "method": "POST", "path": "/recommendation/", "failures": [], "status": 422, "json": {"detail": [{"type": "missing", "loc": ["body", "title"], "msg": "Field required", "input": {"added_on": "2024-01-01", "category": "Book", "status": "ToTry"}}]}, "truncated": false, "failure_count": 0}, {"index": 5, "method": "GET", "path": "/recommendation/search/?category=Film", "failures": [], "status": 200, "json": [{"title": "Dune", "id": 1, "note": "Arrakis", "status": "ToTry", "category": "Film", "added_on": "2024-05-01"}], "truncated": false, "reads_back": [1], "failure_count": 0}, {"index": 6, "method": "GET", "path": "/recommendation/search/?status=Done", "failures": [], "status": 200, "json": [{"title": "Piranesi", "id": 2, "note": null, "status": "Done", "category": "Book", "added_on": "2024-06-02"}], "truncated": false, "reads_back": [2], "failure_count": 0}, {"index": 7, "method": "GET", "path": "/recommendation/1/", "failures": [], "status": 200, "json": {"recommendation": {"title": "Dune", "id": 1, "note": "Arrakis", "status": "ToTry", "category": "Film", "added_on": "2024-05-01"}}, "truncated": false, "reads_back": [1], "failure_count": 0}, {"index": 8, "method": "PUT", "path": "/recommendation/1/", "failures": [], "status": 200, "json": {"title": "Dune (updated)", "id": 1, "note": "Arrakis", "status": "Done", "category": "Film", "added_on": "2024-05-01"}, "truncated": false, "failure_count": 0}, {"index": 9, "method": "GET", "path": "/recommendation/1/", "failures": [], "status": 200, "json": {"recommendation": {"title": "Dune (updated)", "id": 1, "note": "Arrakis", "status": "Done", "category": "Film", "added_on": "2024-05-01"}}, "truncated": false, "reads_back": [1], "failure_count": 0}, {"index": 10, "method": "GET", "path": "/recommendation/count/", "failures": [], "status": 200, "json": {"count": 2}, "truncated": false, "reads_back": [], "failure_count": 0}, {"index": 11, "method": "GET", "path": "/recommendation/paginated/?skip=0&limit=5", "failures": [], "status": 200, "json": {"total": 2, "skip": 0, "limit": 5, "data": [{"title": "Dune (updated)", "id": 1, "note": "Arrakis", "status": "Done", "category": "Film", "added_on": "2024-05-01"}, {"title": "Piranesi", "id": 2, "note": null, "status": "Done", "category": "Book", "added_on": "2024-06-02"}]}, "truncated": false, "reads_back": [1, 2], "failure_count": 0}, {"index": 12, "method": "DELETE", "path": "/recommendation/2/", "failures": [], "status": 200, "json": {"id": 2, "title": "Piranesi", "category": "Book", "status": "Done", "note": null, "added_on": "2024-06-02"}, "truncated": false, "failure_count": 0}, {"index": 13, "method": "GET", "path": "/recommendation/count/", "failures": [], "status": 200, "json": {"count": 1}, "truncated": false, "reads_back": [], "failure_count": 0}, {"index": 14, "method": "GET", "path": "/recommendation/2/", "failures": [], "status": 404, "json": {"error": "Recommendation not found", "message": "Recommendation not found", "detail": "Recommendation not found"}, "truncated": false, "reads_back": [], "failure_count": 0}], "assertion_failures": [], "scope": "Only the submitted scenario was checked; this is not complete specification verification.", "backend": "web_app/backend", "scenario_id": "recommendation-crud-workflow"}''')


def _executor(tmp_path, report: dict) -> ToolExecutor:
    ex = ToolExecutor(workspace=str(tmp_path), per_write_diagnostics=False)
    ex.api_tester = lambda args: report
    return ex


def test_passing_run_returns_counts_and_ids_and_leaves_the_retained_report_whole(tmp_path):
    retained = copy.deepcopy(PASSED)
    result = _executor(tmp_path, retained).execute_typed(
        "test_api", {"scenario_id": "recommendation-crud-workflow"})
    assert result.succeeded
    payload = result.payload
    assert retained == PASSED  # the orchestrator stores this very object
    assert payload["status"] == "passed" and payload["scenario_id"] == "recommendation-crud-workflow"
    assert payload["requests_passed"] == 15 and "responses" not in payload
    assert payload["answers"][0] == "0 GET /health -> 200"
    assert payload["answers"][1] == "1 POST /recommendation/ -> 200 id=1"
    assert payload["answers"][14] == "14 GET /recommendation/2/ -> 404"
    assert "action=get" in payload["responses_omitted"]
    assert "Dune" not in dumps_for_model(payload)
    assert len(dumps_for_model(payload)) < len(dumps_for_model(PASSED)) / 2


def test_failing_run_and_other_actions_are_returned_in_full(tmp_path):
    failed = copy.deepcopy(PASSED)
    failed["status"] = "failed"
    failed["responses"][3]["failures"] = ["expected HTTP 422, got 200"]
    failed["assertion_failures"] = [{"index": 3, "message": "expected HTTP 422, got 200"}]
    assert _executor(tmp_path, failed).execute_typed("test_api", {"scenario_id": "x"}).payload == failed
    got = {"scenario_id": "x", "last_report": PASSED}
    ex = _executor(tmp_path, got)
    assert ex.execute_typed("test_api", {"action": "get", "scenario_id": "x"}).payload == got


def test_reference_notes_of_a_passing_run_are_kept(tmp_path):
    noted = copy.deepcopy(PASSED)
    noted["responses"][2]["notes"] = ["`{{1.id}}` resolved as `{{1.recommendation.id}}`"]
    payload = _executor(tmp_path, noted).execute_typed("test_api", {"scenario_id": "x"}).payload
    assert payload["notes"] == ["2: `{{1.id}}` resolved as `{{1.recommendation.id}}`"]
