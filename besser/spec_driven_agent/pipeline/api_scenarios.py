"""The ``test_api`` tool: the API scenarios the model writes, run against the delivered backend.

Running a scenario, keeping its passing requests across reruns, retiring one, and turning the
recorded scenarios into Phase 3 findings.

Mixed into ``LLMOrchestrator``; all run state is reached through ``self``. Moved verbatim from
``orchestrator.py``, which re-exports the module-level helpers.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import TYPE_CHECKING, Any

from besser.spec_driven_agent.validation.issues import runtime_check_unverified

logger = logging.getLogger(__name__)


def _scenario_request_label(request: dict) -> str:
    """``METHOD path -> expected status`` for one test_api request."""
    expected = request.get("expected_status")
    shown = ("2xx" if expected is None else "|".join(map(str, expected)) if isinstance(expected, list)
             else str(expected))
    return f"{request.get('method')} {request.get('path')} -> {shown}"


def _failed_requests(report: dict) -> set[int]:
    """Indices of a test_api report's requests that errored, answered no status or failed an assertion."""
    failed = {item.get("index") for item in report.get("responses") or [] if isinstance(item, dict)
              and (not isinstance(item.get("status"), int) or item.get("failures") or "error" in item)}
    failed |= {item.get("index") for item in report.get("assertion_failures") or [] if isinstance(item, dict)}
    return failed


def _with_requests_appended(new: list, old: list, indices: list[int]) -> list | None:
    """``new`` with ``old[i]`` for each of ``indices`` appended, references renumbered: onto
    the appended copy, or onto the request ``new`` keeps with the same method and route
    and body (at the same index, or the only one; r13-web1). None when one reads a response that
    neither gives."""
    from besser.spec_driven_agent.validation.api_probe import _REFERENCE

    position = {index: len(new) + offset for offset, index in enumerate(indices)}
    for index, request in enumerate(old):
        # The same request: method, route and body. Another body is another record (review 11).
        same = [kept for kept, candidate in enumerate(new)
                if isinstance(candidate, dict) and isinstance(request, dict)
                and _request_route(candidate) == _request_route(request)
                and candidate.get("json") == request.get("json")]
        if index not in position and same:
            if index in same:
                position[index] = index
            elif len(same) == 1:
                position[index] = same[0]
    appended = []
    for index in indices:
        text = json.dumps(old[index])
        if not {int(ref) for ref, _ in _REFERENCE.findall(text)} <= position.keys():
            return None
        appended.append(json.loads(_REFERENCE.sub(
            lambda match: "{{" + str(position[int(match.group(1))])
            + (f".{match.group(2)}" if match.group(2) else "") + "}}", text)))
    return [*new, *appended]


def _dropped_passing_requests(old: list, report: dict, new: list) -> list[int]:
    """Indices of ``old`` requests that passed in ``report`` and whose route ``new`` no longer calls.

    A request that failed, or reads (``{{N...}}``) a response that failed, may be
    dropped. Requests match on method and normalised path only (references and
    numeric ids are one placeholder; query string and trailing slash ignored), so
    fixing an id, a status, a slash or a query value is a correction, not a drop.
    """
    from besser.spec_driven_agent.validation.api_probe import _REFERENCE

    responses = {item.get("index"): item for item in report.get("responses") or [] if isinstance(item, dict)}
    failed: set[int] = set()
    for index, request in enumerate(old):
        response = responses.get(index) or {}
        if (not isinstance(response.get("status"), int) or response.get("failures") or "error" in response
                or {int(ref) for ref, _ in _REFERENCE.findall(json.dumps(request))} & failed):
            failed.add(index)
    kept = {_request_route(request) for request in new if isinstance(request, dict)}
    return [index for index, request in enumerate(old)
            if index not in failed and isinstance(request, dict) and _request_route(request) not in kept]


def _request_route(request: dict) -> tuple[str, str]:
    """A test_api request's method and normalised path: references and numeric ids are one
    placeholder; query string and trailing slash ignored."""
    from besser.spec_driven_agent.validation.api_probe import _REFERENCE

    path = _REFERENCE.sub("{id}", str(request.get("path", ""))).split("?", 1)[0].rstrip("/")
    return (str(request.get("method", "")).upper(),
            "/".join("{id}" if segment.isdigit() else segment for segment in path.split("/")))


class ApiScenarioMixin:
    """The API-scenario checks of ``LLMOrchestrator``."""

    # Set by LLMOrchestrator (its __init__ or class body); declared here for the type checker only.
    output_dir: str
    run_id: str
    enable_import_smoke_check: bool
    _api_scenarios: dict[str, dict]
    _retired_api_scenarios: list[dict]
    _DROPPED_CHECKS_SHOWN: int

    if TYPE_CHECKING:
        def _workspace_revision(self) -> str: ...

        def _checks_allowed(self) -> bool: ...

    def _test_api(self, args: dict) -> dict:
        """Run and retain bounded declarative workflow checks, never arbitrary commands."""
        action = args.get("action", "run")
        if action not in ("run", "list", "get", "retire"):
            return {"error": "action must be run, list, get, or retire"}
        scenario_id = args.get("scenario_id")
        if scenario_id is not None and (not isinstance(scenario_id, str) or not scenario_id.strip() or len(scenario_id) > 80):
            return {"error": "scenario_id must be a nonempty workflow name of at most 80 characters."}
        if action == "retire":
            return self._retire_api_scenario(scenario_id, args.get("correction_reason"))
        if action == "list":
            revision = self._workspace_revision()
            return {"scenarios": [{"scenario_id": record.get("scenario_id"),
                                   "backend": record["scenario"].get("backend"),
                                   "request_count": len(record["scenario"]["requests"]),
                                   "last_status": record["report"].get("status"),
                                   "current_revision": record["revision"] == revision}
                                  for record in self._api_scenarios.values()],
                    "next_step": "Use action=get with scenario_id to inspect exact expectations before a repair."}
        previous = self._api_scenarios.get("named:" + scenario_id) if scenario_id else None
        if action == "get":
            if previous is None:
                return {"error": "Unknown scenario_id; use action=list to find retained workflows."}
            # Return a detached snapshot; inspecting a test must not mutate it or
            # turn a stale report into fresh verification.
            from besser.spec_driven_agent.validation.api_probe import (
                redact_scenario_headers,
            )

            return json.loads(json.dumps({
                "scenario_id": scenario_id, **previous["scenario"],
                "requests": redact_scenario_headers(previous["scenario"]["requests"]),
                "last_report": previous["report"],
                "current_revision": previous["revision"] == self._workspace_revision(),
                "correction_history": previous.get("correction_history", []),
                "authority": "Original user specification. A generated assertion can be wrong; explain any correction against that specification.",
            }))
        if not self.enable_import_smoke_check:
            return {"error": "Runtime execution is disabled; API workflows have not been verified."}
        from besser.spec_driven_agent.validation.api_probe import (
            _MAX_REQUESTS as _MAX_SCENARIO_REQUESTS,
            probe_api_scenario,
        )

        if args.get("requests") == []:
            return {"error": "A scenario needs at least one request; to rerun a saved one, give only its scenario_id."}
        if "requests" not in args:
            if previous is None:
                return {"error": "Provide requests for a new workflow, or scenario_id to replay a retained one."}
            if "backend" in args and args["backend"] != previous["scenario"].get("backend"):
                return {"error": "Changing a scenario backend requires its requests and correction_reason."}
            args = {**args, **previous["scenario"]}
        # Freeze the caller's values: later argument mutations must not silently
        # weaken retained assertions or bypass explicit scenario correction.
        try:
            scenario = json.loads(json.dumps({"requests": args.get("requests"), "backend": args.get("backend")}, allow_nan=False))
        except (ValueError, TypeError, RecursionError):
            return {"error": "Scenario arguments must be finite JSON values."}
        scenario_id = scenario_id or "scenario-" + hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest()[:16]
        key = "named:" + scenario_id
        previous = self._api_scenarios.get(key)
        if (previous is not None and previous.get("submitted_requests") == scenario["requests"]
                and previous["scenario"].get("backend") == scenario["backend"]):
            # The model's own list again after a restore: the same scenario, restored checks kept.
            scenario = json.loads(json.dumps(previous["scenario"]))
        changed = previous is not None and previous["scenario"] != scenario
        reason = args.get("correction_reason")
        if changed and (not isinstance(reason, str) or not reason.strip()):
            return {"error": "Changing a saved scenario requires correction_reason explaining the mistaken test; do not relax the original specification."}
        old_requests = previous["scenario"]["requests"] if changed else []
        dropped = _dropped_passing_requests(old_requests, previous["report"], scenario["requests"]) if changed else []
        restored = [_scenario_request_label(old_requests[index]) for index in dropped]
        shown = "; ".join(restored[:self._DROPPED_CHECKS_SHOWN]) + (
            f" (+{len(restored) - self._DROPPED_CHECKS_SHOWN} more)"
            if len(restored) > self._DROPPED_CHECKS_SHOWN else "")
        refused = (f"Correction refused: it drops checks that passed in this scenario's last run: "
                   f"{shown}. Resubmit the full scenario with only the failing requests fixed, or "
                   "run those checks under their own scenario_id.")
        submitted = scenario["requests"]
        if dropped:
            # The checks that passed go back at the end, so the correction costs no turn (r12-p61).
            requests = _with_requests_appended(submitted, old_requests, dropped)
            if requests is None or len(requests) > _MAX_SCENARIO_REQUESTS:
                return {"error": refused}
            scenario["requests"] = requests
        if key not in self._api_scenarios and len(self._api_scenarios) >= 10:
            return {"error": "Ten workflow scenarios are already retained. Rerun an existing scenario or use validate_app."}
        revision = self._workspace_revision()
        report = probe_api_scenario(self.output_dir, scenario["requests"], backend=scenario["backend"])
        ran = report.get("boot") != "not_started"
        if dropped and ran and report.get("boot") != "ok":
            # The re-added checks did not run (the app did not boot): saved, they would read
            # as failing and the next correction could drop them. Keep the saved scenario.
            return {"error": f"{refused} The app did not boot, so the re-added checks did not run and the "
                             "correction was not saved.", "report": report}
        if dropped and _failed_requests(report) & set(range(len(submitted), len(scenario["requests"]))):
            # Re-added after the corrected requests changed the state, a check that passed in
            # its own place can fail on a correct app; saving that would let the next correction
            # drop it as failing. Keep the saved scenario, as before the restore existed.
            return {"error": f"{refused} Re-added at the end they failed, so the correction was not saved.",
                    "report": report}
        # Invalid tool arguments must not become impossible-to-repair app failures.
        if ran:
            history = list(previous.get("correction_history", [])) if previous else []
            if changed:
                report["correction"] = {"reason": reason[:1000], "previous_status": previous["report"].get("status")}
                history.append(report["correction"])
            self._api_scenarios[key] = {"scenario": scenario, "scenario_id": scenario_id, "revision": revision,
                                        "report": report, "correction_history": history[-5:]}
            # Run again under its id, a retired workflow is a retained one again.
            self._retired_api_scenarios = [entry for entry in self._retired_api_scenarios
                                           if entry["scenario_id"] != scenario_id]
            if dropped:
                self._api_scenarios[key]["submitted_requests"] = submitted
            elif previous is not None and not changed and previous.get("submitted_requests") is not None:
                self._api_scenarios[key]["submitted_requests"] = previous["submitted_requests"]
            self._app_validation_cache = None
        if scenario_id:
            report["scenario_id"] = scenario_id
        if dropped and ran:  # ran here means it booted: anything else returned above
            report["restored_checks"] = (f"Your correction left out checks that passed last run; they were "
                                         f"added back at the end and passed: {shown}. Rerun this scenario "
                                         "by scenario_id alone; resending your own list keeps them too.")
        return report

    def _retire_api_scenario(self, scenario_id: str | None, reason: Any) -> dict:
        """Stop replaying a workflow another one replaced; the report still lists it, with the reason."""
        record = self._api_scenarios.get("named:" + scenario_id) if scenario_id else None
        if record is None:
            return {"error": "Unknown scenario_id; use action=list to find retained workflows."}
        if not isinstance(reason, str) or not reason.strip():
            return {"error": "Retiring a workflow requires correction_reason: why it no longer tests the "
                             "specification, e.g. the scenario that replaced it."}
        del self._api_scenarios["named:" + scenario_id]
        self._retired_api_scenarios.append({"scenario_id": scenario_id, "reason": reason.strip()[:1000],
                                            "last_status": record["report"].get("status")})
        self._app_validation_cache = None
        logger.warning("Run %s: test workflow %r retired by the agent (%s)", self.run_id, scenario_id,
                       reason.strip()[:200])
        return {"retired": scenario_id,
                "note": "It no longer runs or blocks completion; the run's report lists it as retired, with this reason."}

    def _collect_api_scenario_issues(self) -> list[str]:
        """Replay retained scenarios against changed source so old green results cannot hide regressions."""
        from besser.spec_driven_agent.validation.api_probe import DID_NOT_RUN_BOOTS

        revision = self._workspace_revision()
        issues = []
        for index, record in enumerate(list(self._api_scenarios.values()), 1):
            if record["revision"] != revision:
                # Asked before each boot: a cancel must not wait for every replay. Not replayed, the
                # workflow is an unknown on this tree and keeps its old revision, so it is replayed later.
                if not self._checks_allowed():
                    issues.append(runtime_check_unverified(
                        f"api scenario {record.get('scenario_id') or f'workflow {index}'}",
                        "validation was stopped or its budget exhausted"))
                    continue
                record["report"] = self._test_api({**record["scenario"], "scenario_id": record.get("scenario_id")})
                record["revision"] = revision
            report = record["report"]
            if report.get("status") != "passed":
                detail = report.get("error") or json.dumps({
                    "assertion_failures": report.get("assertion_failures", []),
                    "request_errors": [{"path": response.get("path"), "error": response["error"]}
                                       for response in report.get("responses", []) if response.get("error")],
                })
                scenario_id = record.get("scenario_id") or f"workflow {index}"
                if report.get("boot") in DID_NOT_RUN_BOOTS:
                    # Kept and replayed on the next revision, but a scenario
                    # that never ran is no evidence the app is wrong.
                    issues.append(runtime_check_unverified(f"api scenario {scenario_id}", detail[:500]))
                    continue
                issues.append(
                    f"api scenario: {scenario_id} failed: {detail[:2500]}. "
                    "Inspect its exact requests and expected values with test_api(action='get', "
                    f"scenario_id={scenario_id!r}). The original specification is authoritative: "
                    "fix the application if its behavior is wrong; if the generated test is wrong, "
                    "resubmit this scenario with correction_reason grounded in the specification; "
                    "if another scenario replaced it, retire it with test_api(action='retire', "
                    f"scenario_id={scenario_id!r}, correction_reason=...)."
                )
        return issues
