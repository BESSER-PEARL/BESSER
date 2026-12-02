"""What the run was asked for, and whether the tree delivers it.

The requirements ledger behind Phase 2's checklist and Phase 3's judge (extraction, the LLM judge
and its re-judge rounds, the cache key), the deterministic gap tasks, and the frontend checks that
decide whether a web frontend is required and present.

Mixed into ``LLMOrchestrator``; all run state is reached through ``self``. Moved verbatim from
``orchestrator.py``, which re-exports the module-level helpers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import TYPE_CHECKING, Any

from besser.spec_driven_agent.pipeline.constants import _APPLICATION_OUTPUT_DIRS
from besser.spec_driven_agent.pipeline.phase3_repair import counted
from besser.spec_driven_agent.planning import (
    requirements_ledger as _requirements_ledger,
)
from besser.spec_driven_agent.planning.action_inventory import (
    action_gap_tasks,
    action_implementation_issues,
    collect_action_endpoints,
)
from besser.spec_driven_agent.planning.agent_wiring import (
    AGENT_DOMAIN_TASK,
    agent_data_requirement,
    agent_left_out_note,
    gui_uses_agent,
)
from besser.spec_driven_agent.planning.gap_analyzer import (
    _placement_advice,
    derived_attribute_tasks,
)
from besser.spec_driven_agent.planning.model_rules import (
    RENAMED,
    is_dropped_by_model_change,
)
from besser.spec_driven_agent.planning.requested_routes import requested_route_tasks
from besser.spec_driven_agent.planning.target import entity_requirements
from besser.spec_driven_agent.state.tracing import (
    EVENT_REQUIREMENT_CITED,
    EVENT_REQUIREMENTS,
)
from besser.spec_driven_agent.validation.frontend_contract import (
    collect_frontend_contract_issues,
)
from besser.spec_driven_agent.validation.issues import (
    REQUIREMENTS_NOT_EXTRACTED,
    _check_did_not_run,
    required_check_unverified,
)
from besser.spec_driven_agent.validation.python_source import walk_app_tree

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
    from besser.spec_driven_agent.execution.deadline import Deadline
    from besser.spec_driven_agent.planning.target import Target
    from besser.spec_driven_agent.providers.llm_client import ClaudeLLMClient
    from besser.spec_driven_agent.state.tracing import NullTraceWriter, TraceWriter

logger = logging.getLogger(__name__)


# Frontend source larger than this is a bundle, not a screen (frontend_contract's cap).
_FRONTEND_SOURCE_MAX_BYTES = 1_000_000


# Focused re-judge rounds per judged source: the first, and one more for files it left out.
_REJUDGE_ROUNDS = 2
# Findings that say no requirement verdict exists for the delivered tree (see ``verification_gaps``).
_REQUIREMENTS_NOT_CHECKED = "requirement unverified: not checked,"
_REQUIREMENTS_NOT_EXTRACTED = REQUIREMENTS_NOT_EXTRACTED


def _named_file_edits(task: dict, workspace: str) -> str:
    """Whether the run edited the files a checklist item names, as a sentence ('' when it names none).

    A named path that is not a workspace file (``routers/x.py`` for ``backend/routers/x.py``)
    is said to be absent, not untouched.
    """
    written = task.get("written") or ()
    named = task.get("files") or []
    absent = [path for path in named
              if path not in written and not os.path.isfile(os.path.join(workspace, path))]
    files = [path for path in named if path not in absent]
    note = f"No workspace file is at {', '.join(absent)}. " if absent else ""
    if not files:
        return note
    edited = [path for path in files if path in written]
    if len(edited) == len(files):
        said = f"Every file it names was edited ({', '.join(files)}); that alone does not show it is done. "
    elif edited:
        rest = [path for path in files if path not in edited]
        said = (f"Some of the files it names were edited. Edited: {', '.join(edited)}; "
                f"not touched: {', '.join(rest)}. ")
    else:
        said = f"The files it names were not touched ({', '.join(files)}). "
    return said + note


def _action_already_reported(action, reported) -> bool:
    """An ``action contract:`` finding already names the stub handler of this item."""
    if not action:
        return False
    path, _function, method, route = action
    head, served = f"action contract: {path} line ", f": {method} {route} ("
    return any(str(message).startswith(head) and served in str(message) for message in reported)


def _check_reason(note: str) -> str:
    """The ``[reason]`` verify_evidence appended to a verdict's note ("" when none); the
    reason may itself hold brackets (``LEVEL_ORDER["medium"]``)."""
    if not note.endswith("]"):
        return ""
    at = note.rfind(" [citation ")
    at = at if at >= 0 else note.rfind(" [")
    return note[at + 1:] if at >= 0 else ""


def _citation_outcome(verdicts: list[dict], checked: list[dict]) -> dict:
    """For a judge's trace event: how many "implemented" citations the check verified,
    and per requirement id why one failed (the unlocated label, or the check's reason)."""
    claimed = [item for item in verdicts if item.get("status") == "implemented"]
    failures = {}
    for raw, item in zip(verdicts, checked):
        if raw.get("status") == "implemented" and item.get("status") != "implemented":
            reason = _check_reason(str(item.get("note") or ""))[1:-1]
            failures[str(item.get("id"))] = item.get(_requirements_ledger.EVIDENCE_UNLOCATED) or reason[:120]
    return {"citations": {"claimed": len(claimed), "verified": len(claimed) - len(failures)}, "failures": failures}


def _judge_outcome(requirements: list[dict], verdicts: list[dict] | None) -> dict:
    """A judge call's trace outcome: failed, or the verdict count per status."""
    if verdicts is None:
        return {"outcome": "failed", "requirements": len(requirements)}
    statuses: dict[str, int] = {}
    for item in verdicts:
        statuses[item.get("status", "?")] = statuses.get(item.get("status", "?"), 0) + 1
    return {"outcome": "ok", "requirements": len(requirements), "verdicts": statuses}


class RequirementChecksMixin:
    """Requirement, gap-task and frontend-presence checks of ``LLMOrchestrator``."""

    # Set by LLMOrchestrator (its __init__ or class body); declared here for the type checker only.
    client: ClaudeLLMClient
    executor: ToolExecutor
    output_dir: str
    domain_model: Any  # untyped in LLMOrchestrator.__init__
    gui_model: Any
    _gui_left_out: bool
    agent_model: Any
    target: Target | None
    max_cost_usd: float
    max_runtime_seconds: int
    enable_requirements_ledger: bool
    _instructions: str
    _modify_mode: bool
    _start_time: float | None
    _generator_used: str | None
    _should_continue: Callable[[], bool] | None
    _requirement_judgments: dict[str, list[dict]]
    _requirement_judge_failures: set[str]
    _requirement_evidence_retries: set[str]
    _FRONTEND_CHECKLIST_TASK: str
    _FRONTEND_TASK_FILES_CLAUSE: str
    _FRONTEND_TASK_PREFIX: str
    tool_calls_log: list[dict]
    primary_kind: str
    target_generator: str | None
    deadline: Deadline
    _trace: TraceWriter | NullTraceWriter
    _followup_states_nothing_new: bool
    _seed_source_hashes: dict[str, str] | None
    _previous_instructions: str | None

    if TYPE_CHECKING:
        def _scaffold_family(self) -> str | None: ...

        def _frontend_task_text(self) -> str: ...

        def _report_round_step(self, step: str) -> None: ...

        def _budget_stop_reason(self) -> str: ...

        def _safe_usage_counters(self) -> dict[str, Any]: ...

        def _traced_llm_call(self, purpose: str) -> AbstractContextManager[dict]: ...

    def _asks_for_frontend(self) -> bool:
        """The run must author a web frontend: a ``web_app`` target, or, with no target
        decided, a GUI model."""
        if self.target is not None:
            return self.target.is_web_app
        return self.gui_model is not None

    def _has_frontend_files(self) -> bool:
        for root, files in walk_app_tree(self.output_dir):
            # Not the harness's folders: a snapshot, the tree a rollback parks.
            if os.path.relpath(root, self.output_dir).replace("\\", "/").startswith(".besser_"):
                continue
            for fname in files:
                if fname.endswith((".js", ".jsx", ".ts", ".tsx", ".html")) or fname == "package.json":
                    return True
        return False

    def _routed_entity_pages(self) -> dict[str, bool]:
        """{class: has a frontend page} for each model class with a backend route
        (acceptance matrix), association classes left out: they are edited inline."""
        from besser.BUML.metamodel.structural import AssociationClass
        from besser.spec_driven_agent.validation.acceptance import (
            build_acceptance_matrix,
        )

        linked = {cls.name for cls in self.domain_model.get_classes() if isinstance(cls, AssociationClass)}
        matrix = build_acceptance_matrix(self.output_dir, self.domain_model) or {}
        return {cls: bool(cells.get("page")) for cls, cells in sorted(matrix.items())
                if cells.get("route") and cls not in linked}

    def _frontend_checklist_task(self) -> dict:
        """The 'build the frontend' item. With no GUI model the LLM authors the
        screens: the item names the routed classes, and closes on an app with at
        least one entity screen, not on its first file. Classes left without a page
        stay acceptance warnings. With a GUI model (or no routes yet) any frontend
        file closes it."""
        routed = list(self._routed_entity_pages()) if self.gui_model is None and self.domain_model else []
        if not routed:
            return {"text": self._frontend_task_text(), "verify": self._has_frontend_files}
        text = self._frontend_task_text().replace(self._FRONTEND_TASK_FILES_CLAUSE, (
            f"Build a screen for each class with backend routes ({', '.join(routed)}) unless the request "
            "scopes the UI to fewer screens, in which case the request wins."))
        return {"text": text, "verify": self._frontend_has_entity_screen}

    def _reattach_frontend_verifier(self) -> None:
        """Give a restored frontend item its verifier, matched on the stable prefix.

        ``restore_tasks`` matches verifiers by exact text, and the text names the
        routed classes (and changed between versions); the item is also seeded only
        while no frontend file exists, so a frontend written before the crash would
        leave it with none.
        """
        if not self._asks_for_frontend():
            return
        verify = self._frontend_checklist_task()["verify"]
        # The text both variants start with: the routed classes follow it.
        prefix = self._frontend_task_text().split(self._FRONTEND_TASK_FILES_CLAUSE)[0].rstrip()
        for task in getattr(self.executor, "_tasks", []):
            if task.get("verify") is None and task["text"].startswith(prefix):
                task["verify"] = verify

    def _frontend_has_entity_screen(self) -> bool:
        """Frontend files exist, at least one routed class has a page, and the app
        renders a route that can serve home (files alone, if no class is routed).

        The route check: an ``entities.js`` naming every class marks each one as a
        page in the matrix, before any screen exists (r10-p81, r11-p81).
        """
        if not self._has_frontend_files():
            return False
        pages = self._routed_entity_pages()
        return not pages or (any(pages.values()) and self._frontend_route_serves_home())

    def _frontend_route_serves_home(self) -> bool:
        """``frontend_contract``'s home-route signal: a route that is an index, "/" or computed."""
        from besser.spec_driven_agent.validation.frontend_contract import (
            _CodeFiles,
            _route_may_serve_home,
        )

        files = []
        for root, names in walk_app_tree(self.output_dir):
            for name in names:
                if not name.endswith((".js", ".jsx", ".ts", ".tsx")):
                    continue
                path = os.path.join(root, name)
                try:
                    if os.path.getsize(path) > _FRONTEND_SOURCE_MAX_BYTES:
                        continue
                    with open(path, encoding="utf-8", errors="ignore") as handle:
                        files.append((os.path.relpath(path, self.output_dir).replace("\\", "/"), handle.read()))
                except OSError:
                    continue
        return bool(_route_may_serve_home(_CodeFiles(files)))

    def _agent_left_out_issues(self) -> list[str]:
        """``agent left out:`` when the web app generator's output on disk has no agents folder
        while the project has an agent: what was generated, whatever the GUI model says now."""
        generated = self._generator_used == "generate_web_app" or any(
            call.get("tool") == "generate_web_app" and call.get("success") for call in self.tool_calls_log)
        web_app = os.path.join(self.output_dir, _APPLICATION_OUTPUT_DIRS["generate_web_app"])
        if (generated and self.agent_model is not None and os.path.isdir(web_app)
                and not os.path.isdir(os.path.join(web_app, "agents"))):
            return [agent_left_out_note(self.agent_model.name)]
        return []

    def _app_agent(self):
        """The agent model when it is part of the app: without a GUI, when a screen
        uses it, or when the run targets the agent (as its primary kind or through
        the BAF generator); else None. A GUI left out as another class diagram's
        still counts as a GUI that does not use the agent."""
        targets_agent = (self.primary_kind == "agent"
                         or "generate_baf" in (self._generator_used, self.target_generator))
        if self.agent_model is None or targets_agent:
            return self.agent_model
        if self.gui_model is None:
            return None if self._gui_left_out else self.agent_model
        return self.agent_model if gui_uses_agent(self.gui_model) else None

    def _deterministic_gap_tasks(self) -> list[str]:
        """Checklist items the harness ADDS regardless of the planner.

        With a backend-only scaffold, no layer
        explicitly ORDERS the frontend — the gap planner assumes the
        scaffold has screens, and prompt Rule 15 is prose a terse model
        skips. Making it a checklist item puts it behind the end_turn
        gate, which is enforcement, not prose.
        """
        tasks: list = []
        if self._asks_for_frontend() and not self._has_frontend_files():
            # Cheat-proof: done is refused until the frontend exists.
            tasks.append(self._frontend_checklist_task())
        if not self._modify_mode and agent_data_requirement(self._app_agent(), self.domain_model):
            # The requirements judge checks it in Phase 3 (agent_data); a modify
            # run's app already has an agent, so only the judge applies there.
            tasks.append(AGENT_DOMAIN_TASK.format(agent=self.agent_model.name))
        tasks.extend(action_gap_tasks(self.output_dir, self._expected_action_endpoints()))
        # No other check covers these two kinds of item (see _collect_task_issues).
        tasks.extend({"text": text, "unchecked": True} for text in self._unenforced_rule_tasks())
        if not self._modify_mode and self._scaffold_family() == "fastapi":
            tasks.extend({"text": text, "unchecked": True} for text in derived_attribute_tasks(self.domain_model))
            # A path the user wrote must exist verbatim, whatever the planner judged.
            tasks.extend(requested_route_tasks(
                self.output_dir, _requirements_ledger.original_request(self._instructions)))
        tasks.extend(self._conversion_recovery_tasks())
        return tasks

    def _conversion_recovery_tasks(self) -> list:
        """The one checklist item per rejected model constraint.

        The text is the requirement's own, so the requirements judge can close
        it (``_collect_task_issues``). On a FastAPI scaffold a planning note says
        where the check can run: a rule reading related rows needs the router
        handler and the database session, not a Pydantic validator.
        """
        tasks: list = []
        for item in self._requirements_for_validation():
            if not item.get("conversion_issue_id"):
                continue
            if self._scaffold_family() == "fastapi":
                tasks.append({"text": item["text"], "planning_notes": [
                    _placement_advice(item["text"], "the generated Pydantic schemas (pydantic_classes.py)")]})
            else:
                tasks.append(item["text"])
        return tasks

    def _expected_action_endpoints(self):
        # Keep initial obligations even if a handler is deleted, and discover
        # handlers introduced after an initially empty/from-scratch scaffold.
        known = {(item.path, item.http_method, item.route, item.router_binding, item.router_prefix): item
                 for item in self._action_endpoints or []}
        for item in collect_action_endpoints(self.output_dir):
            known.setdefault((item.path, item.http_method, item.route, item.router_binding, item.router_prefix), item)
        self._action_endpoints = list(known.values())
        return self._action_endpoints

    def _collect_task_issues(self) -> list[str]:
        """A finding per checklist item no check closed."""
        conversion_requirements = [item for item in self._requirements_for_validation()
                                   if item.get("conversion_issue_id")]
        verified_conversion_texts = set()
        if self.enable_requirements_ledger and conversion_requirements:
            # Phase 3 may implement a rule without closing its Phase 2 task.
            # Only the current source+requirements judgment can discharge it;
            # a stale verdict or a task_list claim cannot.
            verdicts = self._requirement_judgments.get(
                self._requirement_cache_key(self._requirements_to_judge()), [],
            )
            verified_ids = {item["id"] for item in _requirements_ledger.verify_evidence(
                verdicts, self.output_dir,
            ) if item["status"] == "implemented"}
            verified_conversion_texts = {item["text"] for item in conversion_requirements
                                         if item["id"] in verified_ids}
        # A Phase 3 edit can satisfy a formerly open or blocked item: settle
        # every item from the current tree first, never from a claim.
        self.executor.autoclose_verified_tasks()
        issues = []
        stubs: list[str] | None = None  # the ``action contract:`` findings, read once if needed
        for task in self.executor.open_tasks() + self.executor.blocked_tasks():
            if task["text"] in verified_conversion_texts:
                task.update(done=True, blocked=False, verification="evidence_checked")
                task.pop("blocked_reason", None)
                continue
            text = task["text"]  # Verbatim: the fix prompt cites a requirement's exact text by id.
            verify = task.get("verify")
            try:
                failed = verify is not None and not verify()
            except Exception:
                failed = False  # The check could not run: unknown, not a defect.
            if failed:
                if task.get("_action_contract") and stubs is None:
                    stubs = action_implementation_issues(self.output_dir, self._expected_action_endpoints())
                if not _action_already_reported(task.get("_action_contract"), stubs or ()):
                    issues.append(
                        f"task incomplete: task {task['id']} is not done: {text}. Its deterministic "
                        "check fails on the current source; implement the required work."
                    )
                continue
            blocked = (f" The agent recorded it as blocked: {task['blocked_reason']}."
                       if task.get("blocked_reason") else "")
            # Only an observed failure blocks: an item nothing closed is reported, not repaired.
            issues.append(
                f"task unverified: task {task['id']} was not confirmed: {text}.{blocked} "
                f"{_named_file_edits(task, self.output_dir)}Nothing closed it; the other checks still cover the app."
            )
        # An item seeded unchecked has no other check: a close on the model's word alone is said.
        for task in self.executor.unverified_tasks():
            if task.get("unchecked"):
                issues.append(
                    f"task unverified: task {task['id']} was closed by the agent, not checked: "
                    f"{task['text']}. No other check covers this item."
                )
        return issues

    def _unenforced_rule_tasks(self) -> list[str]:
        """One task per modeled OCL rule the generators could not enforce.

        The pydantic generator declines a constraint that spans relationships
        and leaves a NOTE in the schema (pydantic_classes_template.py.j2). The
        rule is the user's own words in the model, so it is checklist work,
        not a comment that can be shipped unimplemented. FastAPI scaffolds
        only - the placement names a router file.
        """
        if self._scaffold_family() != "fastapi" or self.domain_model is None:
            return []
        from besser.generators.pydantic_classes.ocl_utils import parse_ocl_constraint
        from besser.spec_driven_agent.planning.model_rules import (
            deferred_collection_minimum,
        )
        tasks: list[str] = []
        for constraint in list(getattr(self.domain_model, "constraints", None) or []):
            context = getattr(constraint, "context", None)
            if context is None or getattr(constraint, "language", "OCL") != "OCL":
                continue
            try:
                parsed = parse_ocl_constraint(constraint, self.domain_model)
            except Exception:
                parsed = None
            if not (isinstance(parsed, dict) and parsed.get("skipped")):
                continue
            cls = context.name
            deferred = deferred_collection_minimum(constraint)
            enforced = constraint.expression
            if deferred is not None:
                end, others = deferred
                if not others:
                    enforced = None
                else:
                    enforced = (f"{' and '.join(others)} (the rest of the rule; its minimum on "
                                f"{end.name} is reported, not enforced)")
            if enforced is not None:
                tasks.append(
                    f"Enforce the modeled rule '{constraint.name}' of {cls} - OCL: "
                    f"{enforced}. The generators could not express it "
                    "(it spans relationships), so nothing enforces it yet: implement "
                    f"the check in the create and update endpoints of routers/{cls.lower()}.py "
                    "and in every modeled method that changes the values involved, and "
                    "refuse a violating request with HTTP 400 naming the rule."
                )
            if deferred is not None:
                # Refused at creation, the record could never be created; refused
                # at removal, its related records could never be deleted or moved.
                tasks.append(
                    f"Report the modeled rule '{constraint.name}' of {cls} - OCL: "
                    f"{constraint.expression}. Each {end.type.name} belongs to one {cls} and needs it "
                    f"first, so a {cls} exists before any of its {end.name}: never refuse creating or "
                    f"editing a {cls}, or deleting or moving one of its {end.name}, because of this "
                    f"minimum, and show a {cls} below it as incomplete wherever it is listed. A later "
                    f"step that needs a complete {cls} (submitting, confirming or starting it) may "
                    "refuse an incomplete one with HTTP 400 naming the rule."
                )
        return tasks

    def _collect_missing_frontend_issue(self) -> list[str]:
        """BLOCKER when the user asked for a web app and got no frontend.

        Otherwise 'build a hotel reservation web app' can ship an API-only
        tree — presence of a backend reads as success.
        Fires only when the request asks for a UI (``_asks_for_frontend``)
        AND the workspace holds not a single frontend artifact
        (js/ts/tsx/jsx/html or a package.json).
        """
        if not self._asks_for_frontend() or self._has_frontend_files():
            return []
        return [
            "frontend contract: the instructions request a web app / "
            "frontend, but the output contains no frontend files at all "
            "(no js/ts/html, no package.json). Build the frontend — a "
            "backend-only tree does not satisfy a web-app request."
        ]

    def _collect_data_contract_issues(self) -> list[str]:
        """Sweep the workspace with the model-derived data-contract lint.

        Same checks the executor already ran per-write (contract_checks
        module) — this catches what slipped through anyway: files the
        model wrote before a violation pattern existed in them, Phase 1
        scaffold output, and violations introduced by one edit into
        another file's assumptions. Blocker findings feed the Phase 3
        fix loop via the ``data contract:`` prefix; advisory findings
        are reported as warnings.
        """
        try:
            from besser.spec_driven_agent.validation.contract_checks import (
                build_data_contract,
                collect_inverted_end_issues,
                collect_undeclared_attribute_issues,
                lint_file,
            )
            contract = build_data_contract(self.domain_model)
        except Exception as exc:
            # Returning [] here reported "no data-contract violations" when the
            # truth was that the contract could not be built and nothing was
            # checked. Say which it is.
            logger.warning("Data-contract check could not run: %s", exc, exc_info=True)
            return [_check_did_not_run("the data-contract check", str(exc)[:200])]
        if contract is None:
            # A legitimately empty contract (no domain model / no classes):
            # nothing to check, not a failure.
            return []

        issues: list[str] = []
        exts = (".py", ".js", ".jsx", ".ts", ".tsx")
        for root, files in walk_app_tree(self.output_dir):
            for fname in files:
                if not fname.endswith(exts):
                    continue
                fpath = os.path.join(root, fname)
                rel = os.path.relpath(fpath, self.output_dir).replace("\\", "/")
                if rel.startswith(".besser_"):
                    continue
                try:
                    if os.path.getsize(fpath) > 1_000_000:
                        continue
                    with open(fpath, encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                except Exception:
                    continue
                for finding in lint_file(rel, content, contract):
                    prefix = "data contract:" if finding.blocker else "data contract (advisory):"
                    issues.append(
                        f"{prefix} {finding.path} line {finding.line}: {finding.message}"
                    )

        # Two workspace-wide sweeps, not per-file lints: the bad read and the
        # declaration that would excuse it live in different files, so neither
        # can be decided from one file's text. Both score zero false positives
        # on known-working apps, and both return finished ``data contract:``
        # messages.
        issues.extend(collect_inverted_end_issues(self.output_dir, contract))
        issues.extend(collect_undeclared_attribute_issues(self.output_dir, contract))
        return issues

    def _planner_instructions(self, instructions: str) -> str:
        """The request, then the requirements ledger as numbered lines.

        The planner already reads the verbatim spec and still skips
        requirements. A numbered list is something to diff against, not
        prose to skim. The
        extraction happens here, once per run, so Phase 2 and Phase 3 hold
        the model to the same list.
        """
        if self.enable_requirements_ledger and self._requirements is None:
            self._extract_requirements(instructions)
        requirements = self._requirements_for_validation()
        if not requirements:
            return instructions
        return (
            f"{instructions}\n\n"
            "## Requirements the user stated (each is verified after generation)\n\n"
            f"{_requirements_ledger.render_requirements(requirements)}"
        )

    def _requirements_for_validation(self) -> list[dict]:
        """Keep rejected model rules as obligations, independent of LLM extraction.

        Do not insert them into the executable model or turn failed extraction
        into a successful empty ledger. Model losses remain visible even when
        the planner omits them or a checklist item is dropped.
        """
        requirements = list(self._requirements or [])
        next_id = max((item["id"] for item in requirements), default=0) + 1
        for issue in getattr(self.domain_model, "conversion_issues", []) or []:
            if not isinstance(issue, dict) or is_dropped_by_model_change(issue):
                continue  # dropped by the user's model change: reported, not recovered
            expression = issue.get("expression") or issue.get("original_text") or ""
            source = issue.get("source") or {}
            label = issue.get("name") or issue.get("context") or issue.get("id") or "unnamed rule"
            contract_kind = issue.get("kind") or "constraint"
            target = issue.get("context") or "unknown context"
            if issue.get("method"):
                target += f"::{issue['method']}"
            if contract_kind == "postcondition":
                obligation = "The action must guarantee the intended state or result after successful execution. "
            elif contract_kind == "precondition":
                obligation = "The action must check the intended condition before execution and refuse when it fails. "
            else:
                obligation = "The application must enforce the intended behavior and reject violations. "
            rename = issue.get(RENAMED)
            follow = (f"The model renamed {rename['from']} to {rename['to']} since the last run: "
                      "keep the rule and enforce it on the new name. " if rename else "")
            text = (
                f"Recover model constraint '{label}' rejected during conversion. "
                f"Contract: {contract_kind} on {target}. {obligation}{follow}"
                "Use the actual model/API relationship names. "
                "Resolve conflicts in favor of the original user specification "
                "and its requirements above; the rejected expression is source "
                "intent, not executable code. "
                f"Original OCL: {expression}. Conversion reason: {issue.get('reason', 'unknown')}. "
                f"Source diagram: {source.get('diagram_title') or source.get('diagram_id') or 'unknown'}; "
                f"element: {source.get('element_id') or 'unknown'}. "
                "Verify the runtime enforcement, not just the presence of a model, "
                "comment, task completion claim, or renamed expression. If the "
                "intended behavior cannot be recovered from the original spec and "
                "model, keep it unresolved rather than inventing a rule."
            )
            requirements.append({
                "id": next_id, "kind": "action" if contract_kind == "postcondition" else "rule",
                "text": text,
                "conversion_issue_id": issue.get("id") or f"conversion-{next_id}",
            })
            next_id += 1
        return requirements

    def _requirements_to_judge(self) -> list[dict]:
        """What Phase 3 judges: the validation list, the agent's use of the
        model's data, and the per-entity checks of a non-web app (reported,
        never planned as obligations)."""
        requirements = self._requirements_for_validation()
        derived = [item for item in [agent_data_requirement(self._app_agent(), self.domain_model)] if item]
        if not self._generator_used:
            # A BESSER generator built the base (a BAF chatbot, Python classes):
            # per-entity screens are not what it delivers.
            derived += entity_requirements(self.target, self.domain_model)
        next_id = max((item["id"] for item in requirements), default=0) + 1
        return requirements + [{"id": next_id + i, **item} for i, item in enumerate(derived)]

    def _collect_requirement_issues(self) -> list[str]:
        """``requirement:`` blockers for what the user asked for and the code
        does not do: the check of the app against the request itself, which
        catches planned-but-unimplemented and never-planned requirements.
        """
        if not self.enable_requirements_ledger:
            findings = ([required_check_unverified(
                "original-specification coverage", "requirements ledger is disabled",
            )] if _requirements_ledger.original_request(self._instructions).strip() else [])
            findings.extend(
                required_check_unverified("model conversion recovery", f"{item['text']} Requirements ledger is disabled")
                for item in self._requirements_for_validation() if item.get("conversion_issue_id")
            )
            return findings
        if self._requirements is None:
            self._report_round_step("listing the requirements in the request")
            self._extract_requirements(self._instructions)
        if self._requirements is None:
            if (_requirements_ledger._is_real_provider(self.client)
                    or getattr(self.domain_model, "conversion_issues", None)):
                return [
                    f"{_REQUIREMENTS_NOT_EXTRACTED}; "
                    "the original specification has not been checked. Do not "
                    "treat this as an empty requirement list or verified completion."
                ]
            return []  # Offline clients cannot run the optional LLM judge.
        requirements = self._requirements_to_judge()
        if not requirements:
            return []
        digest, digest_gaps = _requirements_ledger.build_app_digest_and_gaps(
            self.output_dir, stylesheets=_requirements_ledger.shows_stylesheets(requirements))
        cache_key = self._requirement_cache_key(requirements)
        imports = self._import_index(cache_key)
        scope = self._requirement_scope(requirements)
        if self._previous_verdicts and not self._requirement_verdicts_scope:
            self._seed_previous_verdicts(requirements)  # first pass, also after a resume
        verdicts = self._requirement_judgments.get(cache_key)
        checked = None  # the check of a fresh judgment, reused below when nothing was kept
        # A judge outage is an unknown no code edit settles: a warning that
        # still refuses verified completion, not a blocker that buys repair rounds.
        judge_failed = required_check_unverified(
            "the requirements judge",
            "it returned no verdicts; coverage of the original specification has not been verified",
        )
        cuts = self.deadline.cuts  # a judge call the deadline stopped is not a judge failure

        def judge_stopped() -> str:
            reason = (self._budget_stop_reason()
                      or (self.deadline.last_cut if self.deadline.cuts != cuts else "verification stopped"))
            return (f"{_REQUIREMENTS_NOT_CHECKED} {reason}; "
                    "original-specification coverage is not verified.")
        if verdicts is None:
            if not self._verification_call_allowed():
                return [judge_stopped()]
            if cache_key in self._requirement_judge_failures:
                return [judge_failed]  # the same prompt already failed; asking again re-rolls a full-price call
            if len(self._requirement_judge_failures) >= _requirements_ledger.JUDGE_FAILED_ROUNDS_PER_RUN:
                logger.warning("Requirements ledger: the judge returned nothing on %d revisions; "
                               "not asked again this run", len(self._requirement_judge_failures))
                return [f"{judge_failed} It failed on {len(self._requirement_judge_failures)} "
                        "revisions and is not asked again this run."]
            kept = self._requirements_still_verified(scope, imports)
            to_judge = [item for item in requirements if item["id"] not in kept]
            if to_judge:
                self._report_round_step(
                    f"checking {len(to_judge)} of {counted(len(requirements), 'requirement')} against the code "
                    f"({len(kept)} unchanged since the last check)" if kept else
                    f"checking {counted(len(to_judge), 'requirement')} against the code")
            with self._traced_llm_call("requirements_judge") as call:
                verdicts = _requirements_ledger.judge_coverage(
                    to_judge, digest, self.client, original_spec=self._instructions,
                    can_call=self._verification_call_allowed,
                ) if to_judge else []
                call.update(_judge_outcome(to_judge, verdicts))
                if verdicts:
                    checked = _requirements_ledger.verify_evidence(verdicts, self.output_dir, imports)
                    call.update(_citation_outcome(verdicts, checked))
            if verdicts is not None and kept:
                logger.info("Requirements ledger: %d verdict(s) kept, their cited files are unchanged; "
                            "%d judged again", len(kept), len(to_judge))
                verdicts = sorted([*kept.values(), *verdicts], key=lambda item: item["id"])
                checked = None
        if verdicts is None:
            if not self._verification_call_allowed() or self.deadline.cuts != cuts:
                return [judge_stopped()]  # a stop mid-judgment is not a judge failure
            self._requirement_judge_failures.add(cache_key)
            return [judge_failed]
        # Cache successful judgments only, keyed to the full bytes of the judged
        # source, not the clipped prompt. An unchanged app must not 'improve' by chance.
        self._requirement_judgments[cache_key] = verdicts
        if len(self._requirement_judgments) > 8:
            self._requirement_judgments.pop(next(iter(self._requirement_judgments)))
        self._requirement_verdicts = checked if checked is not None else _requirements_ledger.verify_evidence(
            verdicts, self.output_dir, imports,
        )
        # A partial/missing/unverified verdict about a file the digest left out or cut
        # was not judged on the code; it joins the focused round with that file shown
        # (the judge is told to answer unverified for code it was not shown).
        # An unverified absence is settled below, never by showing more code.
        # Nor is a verdict carried from the previous run on files this run left unchanged.
        carried = self._carried_previous_verdicts()
        rejudgeable = [item for item in self._requirement_verdicts
                       if not (item.get("kind") == _requirements_ledger.ABSENCE_KIND and item["status"] == "unverified")
                       and item["id"] not in carried]
        unseen = {item["id"]: _requirements_ledger.named_digest_gaps(item, digest_gaps)
                  for item in rejudgeable if item["status"] in ("partial", "missing", "unverified")}
        unseen = {rid: paths for rid, paths in unseen.items() if paths}
        unknown_ids = {item["id"] for item in rejudgeable if item["status"] == "unverified"} | set(unseen)
        if (unknown_ids and cache_key not in self._requirement_evidence_retries
                and len(self._requirement_judge_failures) < _requirements_ledger.JUDGE_FAILED_ROUNDS_PER_RUN
                and self._verification_call_allowed()):
            # Bad citations and unseen files need a bounded way to recover without
            # gratuitous code edits. Rejudge only those entries once per revision;
            # never reroll other missing/verified judgments on unchanged source.
            self._requirement_evidence_retries.add(cache_key)
            replacements = self._rejudge_unknown(requirements, unknown_ids, unseen, imports)
            if replacements:
                verdicts = [replacements.get(item["id"], item) for item in verdicts]
                self._requirement_judgments[cache_key] = verdicts
                self._requirement_verdicts = _requirements_ledger.verify_evidence(verdicts, self.output_dir, imports)
        self._requirement_verdicts = _requirements_ledger.scope_to_output(
            _requirements_ledger.settle_uncitable(self._requirement_verdicts, self.output_dir, imports,
                                                  self._seed_source_hashes),
            self._ui_in_scope())
        if self._previous_verdicts:
            self._requirement_verdicts = _requirements_ledger.mark_inherited(
                self._requirement_verdicts,
                [item for item in self._previous_verdicts if item["id"] in self._previous_ids],
                inherit=not self._follow_up_continues, changed=frozenset(self._replaced_ids))
        self._requirement_verdicts_scope = scope
        self._requirement_verdicts_key = cache_key
        return _requirements_ledger.ledger_issues(self._requirement_verdicts)

    def _cite_requirements(self, citations) -> list[dict]:
        """``validate_app`` citations: the agent's ``{requirement, path, line}`` source lines for a
        requirement the judge found implemented whose citation quoted only part of one line
        (``CITED_FRAGMENT_LINES``). Each must be that whole line, and is checked like the
        judge's; verified, they replace its citation in the current judgment. A refuted
        citation (``EVIDENCE_REFUTED``) cannot be replaced: any working line would verify, so
        a missing implementation could be cleared by citing unrelated code."""
        key = self._requirement_verdicts_key
        judged = self._requirement_judgments.get(key) or []
        stale = judged and self._requirement_cache_key(self._requirements_to_judge()) != key
        cited: dict = {}
        results = []
        for index, citation in enumerate(citations[:20] if isinstance(citations, list) else [citations]):
            rid = _requirements_ledger._verdict_id(citation.get("requirement")) if isinstance(citation, dict) else None
            if rid is None or not all(isinstance(citation.get(k), str) and citation[k].strip() for k in ("path", "line")):
                results.append({"citation": index, "accepted": False,
                                "reason": "a citation is {requirement: <id>, path: <file>, line: <whole source line>}"})
                continue
            cited.setdefault(rid, []).append({"path": citation["path"].strip(), "line": citation["line"]})
        for rid, evidence in cited.items():
            raw = next((item for item in judged if item["id"] == rid), None)
            current = next((item for item in self._requirement_verdicts if item["id"] == rid), None)
            if not judged:
                reason = "the requirements have not been judged yet; there is no citation to replace"
            elif stale:
                reason = "the source changed since the last judgment; it is judged again when this attempt ends"
            elif not (raw and current and raw.get("status") == "implemented" and current.get("status") == "unverified"):
                reason = "only a requirement the judge found implemented, whose citation was rejected, can be cited"
            else:
                reason = _requirements_ledger.cites_fragment_lines(current, evidence, self.output_dir)
            if not reason:
                [checked] = _requirements_ledger.verify_evidence(
                    [{**raw, "evidence": evidence, "note": ""}], self.output_dir, self._import_index(key))
                reason = checked["note"] if checked["status"] != "implemented" else ""
            results.append({"requirement": rid, "accepted": not reason, **({"reason": reason} if reason else {})})
            if reason:
                continue
            self._trace.write(EVENT_REQUIREMENT_CITED, requirement=rid, evidence=evidence)
            note = " ".join(f"{raw.get('note') or ''} The fix agent supplied the citation.".split())
            judged = [{**raw, "evidence": evidence, "note": note} if item["id"] == rid else item for item in judged]
            self._requirement_judgments[key] = judged
            self._requirement_verdicts = [{**checked, "note": note} if item["id"] == rid else item
                                          for item in self._requirement_verdicts]
        return results

    def _rejudge_unknown(self, requirements: list[dict], unknown_ids: set[int], unseen: dict[int, list[str]],
                         imports: _requirements_ledger.ImportIndex) -> dict[int, dict]:
        """The focused re-judge of the unknown verdicts: their files shown, each requirement's
        taken in turn; one more round for an answer naming a file that round left out
        (``_REJUDGE_ROUNDS``). Returns the raw verdicts that replace the first judge's.

        Only a verified "implemented" replaces a verdict as it is: the focused digest omits
        most of the app, so a missing/partial from it proves no absence, except about a
        refuted citation (``EVIDENCE_REFUTED``), whose file it shows whole. Otherwise the
        CHECKED first verdict keeps its status and takes the re-judge's citation (when it
        gave one), note and inspection paths: the first judge's note ("risk_service.py was
        not provided") is stale (r12-p81), and a raw first "implemented" with the re-judge's
        empty citation is not a verdict anyone gave (r13-p81).
        """
        files = _requirements_ledger._source_files(self.output_dir)
        checked = {item["id"]: item for item in self._requirement_verdicts}
        first = dict(checked)
        focus = {rid: [*unseen.get(rid, []), *checked[rid].get("inspection_paths", []),
                       *_requirements_ledger.cited_paths(checked[rid].get("evidence"))] for rid in sorted(unknown_ids)}
        replacements: dict[int, dict] = {}
        for round_number in range(1, _REJUDGE_ROUNDS + 1):
            focus_paths = _requirements_ledger.focus_paths_in_turn(list(focus.values()))
            shown_files = _requirements_ledger.resolved_focus_paths(files, focus_paths)
            focused_digest, gaps, shown = _requirements_ledger.build_app_digest_details(
                self.output_dir, focus_paths=focus_paths)
            to_rejudge = [item for item in requirements if item["id"] in focus]
            self._report_round_step(
                f"checking {counted(len(to_rejudge), 'requirement')} again with the relevant files shown")
            with self._traced_llm_call("requirements_rejudge") as call:
                repair = _requirements_ledger.judge_coverage(
                    to_rejudge, focused_digest, self.client, original_spec=self._instructions,
                    previous_verdicts=[checked[rid] for rid in focus], can_call=self._verification_call_allowed,
                )
                call.update(_judge_outcome(to_rejudge, repair), round=round_number)
                repaired = _requirements_ledger.verify_evidence(repair or [], self.output_dir, imports)
                if repair:
                    call.update(_citation_outcome(repair, repaired))
            valid_ids = {item["id"] for item in repaired if item["status"] == "implemented"}
            where = f"Judged again with {', '.join(shown_files)} shown" if shown_files else "Judged again on the whole app"
            for item, verified in zip(repair or [], repaired):
                rid = item["id"]
                if rid in valid_ids:
                    replacements[rid] = item
                    continue
                base = {key: value for key, value in first[rid].items()
                        if key not in (*_requirements_ledger.VERDICT_FINGERPRINT_KEYS, _requirements_ledger.EVIDENCE_UNLOCATED,
                                       _requirements_ledger.CITED_FRAGMENT_LINES, _requirements_ledger.EVIDENCE_REFUTED)}
                cited = bool(_requirements_ledger.render_evidence(item.get("evidence")).strip(": "))
                # Its own "implemented" is kept and re-checked, so the reason is about its citation.
                # Its missing or partial settles a refuted citation, whose file it was shown whole.
                status = ("implemented" if item.get("status") == "implemented" and cited
                          else item["status"] if first[rid].get(_requirements_ledger.EVIDENCE_REFUTED)
                          and item.get("status") in ("missing", "partial")
                          else base["status"])
                # Without a citation of its own the first one stays, and so does why it failed.
                reason = "" if cited else _check_reason(str(first[rid].get("note") or ""))
                replacements[rid] = {**base, "status": status,
                                     "evidence": item["evidence"] if cited else base.get("evidence", ""),
                                     "inspection_paths": item.get("inspection_paths", []),
                                     "note": f"{where}: {item.get('note') or 'no note'}"
                                             + (f" {reason}" if reason else "")}
                checked[rid] = verified
            # A file this round did not show whole (left out or cut), named by an answer that is
            # not a verified implemented. The schema files a focused digest shows are not.
            left_out = (frozenset(files) - shown) | gaps
            answers = {item["id"]: item for item in repaired if item["id"] not in valid_ids}
            named = {rid: _requirements_ledger.named_digest_gaps(item, left_out) for rid, item in answers.items()}
            named = {rid: paths for rid, paths in named.items() if paths}
            if not named or not self._verification_call_allowed():
                break
            # The files the answer relied on stay shown, also those this round showed for another requirement.
            focus = {rid: [*paths, *_requirements_ledger.named_digest_gaps(answers[rid], frozenset(files)), *focus[rid]]
                     for rid, paths in named.items()}
        return replacements

    def _requirements_still_verified(self, scope: str,
                                     imports: _requirements_ledger.ImportIndex) -> dict[int, dict]:
        """The last pass's verified verdicts whose cited files, and the files
        those import or are mounted by, are byte-identical (no call): an edit
        elsewhere must not re-roll them. An edit to a cited file can break the
        behaviour while the cited line survives. In a modify run, also the
        previous run's unmet verdicts on files this run left unchanged."""
        if scope != self._requirement_verdicts_scope:
            return {}
        # A verdict recorded before dependency hashes existed has none to check.
        previous = [item for item in self._requirement_verdicts
                    if item.get("status") == "implemented" and self._fingerprint_unchanged(item)]
        kept = {item["id"]: item for item in _requirements_ledger.verify_evidence(previous, self.output_dir, imports)
                if item["status"] == "implemented"}
        return {**self._carried_previous_verdicts(), **kept}

    def _carried_previous_verdicts(self) -> dict[int, dict]:
        """A modify run's unmet verdicts of the previous run whose named files, and the files
        those rest on, this run left byte-identical: kept as they were, without a judge call.
        None when the new messages ask to finish earlier work: then they are judged and repaired."""
        if self._follow_up_continues:
            return {}
        return {item["id"]: item for item in self._previous_verdicts or []
                if item["id"] in self._previous_ids and item["status"] != "implemented"
                and self._fingerprint_unchanged(item)}

    def _fingerprint_unchanged(self, verdict: dict) -> bool:
        """The verdict records file hashes, and every one of them still matches."""
        hashes = {**(verdict.get("dependency_file_hashes") or {}), **(verdict.get("cited_file_hashes") or {})}
        return bool(verdict.get("cited_file_hashes")) and all(
            digest and _requirements_ledger.cited_file_hash(os.path.join(self.output_dir, rel)) == digest
            for rel, digest in hashes.items())

    def _ui_in_scope(self) -> bool:
        """A UI the user asked for but the tree lacks keeps UI requirements in scope."""
        return bool(
            self._has_frontend_files() or self._asks_for_frontend()
            or (self.target is not None and self.target.has_user_interface))

    def _collect_frontend_contract_issues(self) -> list[str]:
        # Its route and HTTP-write checks describe a React web app.
        if self.target is not None and not self.target.is_web_app:
            return []
        return collect_frontend_contract_issues(self.output_dir)

    def _import_index(self, cache_key: str) -> _requirements_ledger.ImportIndex:
        """The import index of the judged tree ``cache_key`` names (it carries the
        tree's fingerprint), reused until that tree changes."""
        if self._import_index_cache is None or self._import_index_cache[0] != cache_key:
            self._import_index_cache = (cache_key, _requirements_ledger.ImportIndex(self.output_dir))
        return self._import_index_cache[1]

    def _requirement_cache_key(self, requirements: list[dict]) -> str:
        """What the judge answers: the source it reads, the requirements and
        the specification. An edit elsewhere (README, a pin, a test) cannot
        change its verdicts, so it must not pay for a new judgment."""
        return hashlib.sha256(json.dumps([
            _requirements_ledger.judged_source_fingerprint(self.output_dir),
            requirements, self._instructions,
        ], sort_keys=True).encode("utf-8")).hexdigest()

    def _extract_requirements(self, instructions: str) -> None:
        if self._stated_requirements is not None:
            self._requirements = _requirements_ledger.stated_requirements_ledger(
                self._stated_requirements, instructions,
                newest_states_nothing_new=self._followup_states_nothing_new)
            self._stated_requirements = None  # decided once: used, or extract below
            if self._requirements is not None:
                self._requirements_source = "editor"
                # The assistant's verdict that the newest message only asks to retry or fix.
                self._follow_up_continues = self._followup_states_nothing_new and bool(
                    _requirements_ledger.later_messages(instructions))
                self._adopt_previous_verdicts(self._matched_previous_ids(self._requirements))
                self._trace.write(EVENT_REQUIREMENTS, source="editor", items=self._requirements)
                return
        # One initial attempt and one recovery attempt; failed extraction stays
        # unknown instead of being cached forever as a successful empty list.
        if self._requirement_extraction_attempts >= 2 or not self._verification_call_allowed():
            return
        # A modify run keeps the previous run's requirements and extracts only the messages since.
        previous = self._previous_requirements()
        follow_up = None
        self._requirement_extraction_attempts += 1
        before = self._safe_usage_counters()
        with self._traced_llm_call("requirements_extraction") as call:
            if previous:
                follow_up = _requirements_ledger.extract_follow_up(
                    previous, instructions, self._previous_instructions, self.client,
                    can_call=self._verification_call_allowed)
                self._requirements = follow_up["requirements"] if follow_up else None
            if previous and follow_up is None and self._verification_call_allowed():
                # The follow-up call failed: judge the whole request, as a run without a previous ledger.
                logger.warning("Requirements ledger: the follow-up extraction returned nothing; "
                               "extracting the whole request instead")
                self._previous_verdicts = None
                self._requirement_extraction_attempts += 1
                self._requirements = _requirements_ledger.extract_requirements(
                    instructions, self.client, can_call=self._verification_call_allowed)
            elif not previous:
                self._requirements = _requirements_ledger.extract_requirements(
                    instructions, self.client, can_call=self._verification_call_allowed)
            call["outcome"] = "failed" if self._requirements is None else "ok"
            call["requirements"] = len(self._requirements or [])
        if follow_up is not None:
            self._continue_previous_ledger(previous, follow_up)
        if self._requirements is not None:
            self._requirements_source = "extracted"
            after = self._safe_usage_counters()
            # The extraction's own tokens, so the run trace can give the
            # RequirementExtraction its LLM call (and not count them twice).
            self._trace.write(
                EVENT_REQUIREMENTS, source="extracted", items=self._requirements,
                extraction_usage={key: after[key] - before.get(key, 0)
                                  for key in after if isinstance(after[key], int)},
                model=after.get("model"),
            )
        else:
            # extract_requirements has five silent None paths; an empty list
            # in the recipe would read as "the user asked for nothing" rather
            # than "we never looked".
            logger.warning(
                "Requirements ledger: extraction returned nothing on attempt %d "
                "(model %s); requirement verification will not run",
                self._requirement_extraction_attempts, getattr(self.client, "model", "?"),
            )

    def _derived_requirement_texts(self) -> set[str]:
        """The texts of the requirements a run derives from the model and the agent, not the request."""
        requirements, self._requirements = self._requirements, []
        try:
            return {item["text"] for item in self._requirements_to_judge()}
        finally:
            self._requirements = requirements

    def _previous_requirements(self) -> list[dict]:
        """The previous run's own requirements (its ledger without the items this run derives
        again from the model and the agent): ``[]`` outside a modify run or without a ledger."""
        if not self._previous_verdicts:
            return []
        derived = self._derived_requirement_texts()
        return [{key: item[key] for key in ("id", "text", "kind", "ref") if key in item}
                for item in self._previous_verdicts if item["text"] not in derived]

    def _continue_previous_ledger(self, previous: list[dict], follow_up: dict) -> None:
        """The ledger: the previous run's requirements, then the new messages' own, numbered
        after them. One a new message changes or removes stays, judged as usual: unmet, it is
        reported as changed by that message, never as a regression (an extraction that names
        too many must not empty the ledger)."""
        next_id = max(item["id"] for item in previous) + 1
        self._requirements = previous + [{**item, "id": next_id + i} for i, item in enumerate(self._requirements)]
        self._follow_up_continues = follow_up["continues"]
        self._replaced_ids = set(follow_up["replaces"])
        if self._replaced_ids:
            logger.info("Requirements ledger: the new messages change R%s of the previous run",
                        ", R".join(map(str, sorted(self._replaced_ids))))
        self._adopt_previous_verdicts({item["id"]: item["id"] for item in previous})

    def _matched_previous_ids(self, requirements: list[dict]) -> dict[int, int]:
        """Previous id -> id in ``requirements`` (the editor's) of the same requirement: the
        same trace artifact when the previous one names one, else the same text."""
        by_ref = {item["ref"]: item["id"] for item in requirements if item.get("ref")}
        by_text = {item["text"]: item["id"] for item in requirements}
        matched = {item["id"]: by_ref.get(item["ref"]) if item.get("ref") else by_text.get(item["text"])
                   for item in self._previous_requirements()}
        return {old: new for old, new in matched.items() if new is not None}

    def _adopt_previous_verdicts(self, current_id: dict[int, int]) -> None:
        """Keep the previous verdicts of the requirements this run still holds, under their ids
        here (``current_id``: previous id -> id), and of the derived requirements by text."""
        if not self._previous_verdicts:
            return
        derived = self._derived_requirement_texts()
        derived_ids = {item["text"]: item["id"] for item in self._requirements_to_judge() if item["text"] in derived}
        ledger = [item for item in self._previous_verdicts if item["text"] not in derived]
        self._previous_ids = {current_id[item["id"]] for item in ledger
                              if item["id"] in current_id and item.get("kind") != "verification"}
        self._previous_verdicts = (
            [{**item, "id": current_id[item["id"]]} for item in ledger if item["id"] in current_id]
            + [{**item, "id": derived_ids[item["text"]]} for item in self._previous_verdicts
               if item["text"] in derived_ids])

    def _seed_previous_verdicts(self, requirements: list[dict]) -> None:
        """Start the kept-verdict check from the previous run's verdicts on the tree it
        delivered: a requirement whose files this run leaves unchanged is not judged again."""
        self._requirement_verdicts = [item for item in self._previous_verdicts or []
                                      if item["status"] == "implemented"]
        self._requirement_verdicts_scope = self._requirement_scope(requirements)

    def _requirement_scope(self, requirements: list[dict]) -> str:
        """What a set of verdicts answered: the requirements and the request."""
        return json.dumps([requirements, self._instructions], sort_keys=True)

    def _checks_allowed(self) -> bool:
        """A deterministic check may start: not cancelled, and time before the cap
        for it. Checks are free, so spend does not stop them (LLM calls need more,
        see ``_budget_stop_reason``)."""
        return not (self.deadline.cancelled or self.deadline.checks_out_of_time())

    def _verification_call_allowed(self) -> bool:
        """Do not start a paid extraction/judgment after a stop or spend cap,
        or with too little time left for it to finish."""
        return not self._budget_stop_reason()
