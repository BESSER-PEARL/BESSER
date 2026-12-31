"""The modify run: re-enter a finished workspace and change it in place.

A modify differs from a fresh run in what it must NOT do. The tree already
holds a working app, so Phase 1 is skipped, the recipe's generator files are
seeded back into context rather than regenerated, and a fix-target request is
scoped to the findings it names instead of the whole issue list. The model
deltas exist because a modify often implies classes the original diagram never
had, and Phase 2's inventory is only as good as the model behind it.

Mixed into ``LLMOrchestrator``; all run state is reached through ``self``.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import logging
import os
import posixpath
import re
import tempfile
import time
from collections import Counter
from pathlib import Path

from besser.llm.retry import is_quota_exhausted, is_rate_limit, status_code
from besser.spec_driven_agent.agent.prompt_builder import build_inventory
from besser.spec_driven_agent.agent.runbook import find_backend
from besser.spec_driven_agent.agent.tool_executor import ends_shell_session
from besser.spec_driven_agent.errors import EmptyInstructionsError
from besser.spec_driven_agent.execution.deadline import under_deadline
from besser.spec_driven_agent.model_serializer import association_ends, association_lines, multiplicity_label
from besser.spec_driven_agent.pipeline.model_names import model_name_refusal
from besser.spec_driven_agent.pipeline.phase3_repair import _RUNTIME_TARGET_RE, _finding_text
from besser.spec_driven_agent.pipeline.regeneration import (
    MAX_REASON_CHARS,
    SAME_SCREENS,
    follow_screens,
    generate_new_screens,
    generate_web_app_frontend,
    regenerate,
    screen_output,
    sign_in_differs,
)
from besser.spec_driven_agent.planning.architecture import recorded_plan
from besser.spec_driven_agent.planning.gap_analyzer import task_paths
from besser.spec_driven_agent.planning.model_change import (
    FULL_MODEL,
    UNRELATED,
    association_class_links,
    compare_with_base,
    gone_elements,
    model_change_from_dict,
    newly_required,
)
from besser.spec_driven_agent.planning.model_rules import (
    is_dropped_by_model_change,
    mark_rules_broken_by_model_change,
)
from besser.spec_driven_agent.planning.requirements_ledger import (
    cited_paths,
    latest_user_message,
    ledger_issues,
    original_request,
    previous_run_verdicts,
    SCOPE_AUTHORITY,
    source_hashes,
)
from besser.spec_driven_agent.planning.user_request import user_request
from besser.spec_driven_agent.planning.specification import validate_specification
from besser.spec_driven_agent.planning.stack_metadata import (
    is_scaffold_stack,
    replaces_scaffold,
    routed_frontend_framework,
    scaffold_stack,
)
from besser.spec_driven_agent.planning.target import (
    MODIFY_RULES,
    OTHER,
    STACK_RULES,
    TARGET_RULES,
    Target,
    answer_text,
)
from besser.spec_driven_agent.providers.llm_client import MODIFY_MAX_TOKENS
from besser.spec_driven_agent.repair.scaffold_repair import _find_vite_react_frontends
from besser.spec_driven_agent.run_recap import (
    CARRIED_REQUIREMENTS,
    COMMITS_SINCE_RUN,
    NO_REQUEST,
    load_recipe,
    MAX_RUNS,
    RECORD_NOT_INSTRUCTIONS,
    next_run_notes,
    one_line,
    recorded_requests,
    records_notes,
    repo_notes,
)
from besser.spec_driven_agent.state.api_workflows import load_workflows, workflow_entries
from besser.spec_driven_agent.state.trace_model import generator_output_record
from besser.spec_driven_agent.state.tracing import (
    EVENT_PHASE_ENTER,
    EVENT_PHASE_EXIT,
    EVENT_REGENERATION,
    EVENT_RUN_END,
    EVENT_RUN_START,
    EVENT_SNAPSHOT,
    EVENT_VALIDATION_ISSUE,
)
from besser.spec_driven_agent.validation.issues import (
    OPEN_SINCE_PREVIOUS,
    RECORDS_DO_NOT_FIT,
    RECORDS_NEED_THE_USER,
    SEED_REGRESSION,
    ValidationIssue,
    _check_did_not_run,
    _classify_issue,
    could_not_run,
    hidden_families,
    is_completion_issue,
    is_not_confirmed,
    unresolved_defects,
)
from besser.spec_driven_agent.validation.model_conformance import model_conformance_issues
from besser.spec_driven_agent.validation.user_wording import user_sentence
from besser.utilities.provenance import get_besser_version
from besser.utilities.utils import sort_by_timestamp
from besser.utilities.workspace_fs import is_plain_relpath, open_plain

logger = logging.getLogger(__name__)

# Why a model-sync call failed, as the recipe publishes it: a code and a fixed message,
# never the provider's own error text.
MODEL_SYNC_ERRORS = {
    "quota_exhausted": "The provider's quota for this key is used up.",
    "rate_limited": "The provider rate-limited the call.",
    "key_refused": "The provider refused the key.",
    "model_not_found": "The provider does not offer the model to this key.",
    "request_rejected": "The provider rejected the call.",
    "provider_error": "The provider failed to answer.",
    "failed": "The model-sync call failed.",
}


# A create the probe could not try (Phase 3 re-prefixes it): its backend and route.
_CREATE_NOT_TRIED = re.compile(r"(?:runtime unverified: )?create unverified: (.+?): POST (\S+) -")


# What model sync never changes: it adds enumerations, classes, attributes (optional or derived ones
# too), literals and binary associations, and changes an existing attribute's optionality, nothing else.
MODEL_SYNC_NOT_COVERED = ("removals", "renames", "type_changes", "changes_to_existing_associations",
                          "generalizations", "methods", "constraints", "derived_values", "gui", "other_diagrams")
# The model-sync answer's lists, by the recipe key of the names each adds or changes. Applied in this
# order: an attribute may be typed by a new enumeration, an association may join new classes.
_MODEL_SYNC_DELTAS = {"new_enumerations": "added_enumerations", "new_classes": "added_classes",
                      "new_attributes": "added_attributes", "new_literals": "added_literals",
                      "new_associations": "added_associations", "optionality_changes": "changed_optionality"}
_MODEL_SYNC_FLAGS = ("optional", "derived", "navigable", "required_by_user")
# What ``model_sync.left_out`` keeps of an element's name (the LLM's text, unbounded) and of its type.
_LEFT_OUT_CHARS = 120
_LEFT_OUT_TYPE_CHARS = 80
_METAMODEL_REFUSED = "the metamodel refused it"
_NAME_TAKEN = "the generated id, the class, a parent or a child already holds that name"
# An association end's multiplicity as the answer writes it: ``1``, ``0..1``, ``0..*``, ``*``, ``2..5``.
_MULTIPLICITY = re.compile(r"(\d+)(?:\.\.(\d+|\*))?|\*")


def _with_booleans(answer):
    """The model-sync answer with its true-or-false fields as booleans: MiniMax sends them as text, and "true" was read
    as not set. Any other value stays, to be refused where it is read."""
    if isinstance(answer, list):
        return [_with_booleans(value) for value in answer]
    if not isinstance(answer, dict):
        return answer
    words = {"true": True, "false": False}
    return {key: words.get(value.strip().lower(), value) if key in _MODEL_SYNC_FLAGS and isinstance(value, str)
            else _with_booleans(value) for key, value in answer.items()}


def _type_not_held(type_name) -> str:
    """Why model sync leaves out an attribute typed ``type_name`` (``_sync_attribute_type`` gave None)."""
    return f"its type {str(type_name)[:_LEFT_OUT_TYPE_CHARS]!r} is no primitive or enumeration"


def _multiplicity(text):
    """The ``Multiplicity`` an association end's ``multiplicity`` text names, or None: not a string of
    ``_MULTIPLICITY``, a maximum of 0 or below the minimum (``2..1``)."""
    from besser.BUML.metamodel.structural import Multiplicity

    match = _MULTIPLICITY.fullmatch(text) if isinstance(text, str) else None
    if match is None:
        return None
    low, high = (0, "*") if text == "*" else (int(match[1]), match[2] or int(match[1]))
    try:
        return Multiplicity(low, high if high == "*" else int(high))
    except ValueError:
        return None


def _association_spec(association, renames: dict) -> dict:
    """A binary association as a ``new_associations`` entry, its name kept."""
    return {"name": association.name, "ends": [
        {"class": renames.get(holder, holder), "name": end.name,
         "multiplicity": multiplicity_label(end.multiplicity), "navigable": end.is_navigable}
        for holder, end in association_ends(association)]}


def model_sync_record(status: str, reason: str | None, added: dict[str, list[str]] | None = None,
                      **extra) -> dict:
    """The recipe's ``model_sync``. ``status``: ``synced``, ``skipped``, ``empty``, ``failed`` or
    ``not_applicable``; ``reason``: ``from_scratch``, ``no_class_diagram``, ``client_unsupported``,
    ``no_new_elements`` (the answer proposed nothing), ``all_left_out`` (it proposed only elements the
    run left out), ``no_answer``, ``llm_error`` or ``serialise_failed`` (None when synced).
    ``added`` holds the names added or changed, by recipe key (``added_enumerations``: ``Enumeration``,
    ``added_classes``: ``Class``, ``added_attributes``: ``Class.attribute``, ``added_literals``:
    ``Enumeration.LITERAL``, ``added_associations``: the association's name, ``changed_optionality``:
    ``Class.attribute: optional`` or ``Class.attribute: required``).
    Only when not empty, ``extra`` adds ``left_out`` (``{"element", "reason"}`` of each proposed
    element the run did not add), ``kept_from_earlier_runs`` (the names of the stored model the
    request's model lacked and the run kept, see ``earlier_sync_elements``), ``without_value``
    (``Class.attribute`` or ``Class.end`` the user wants in every record, which the records that exist lack) and
    ``made_optional`` (the additions the answer did not call optional, which the run made so for those records)."""
    return {"status": status, "reason": reason,
            **{key: list((added or {}).get(key) or []) for key in _MODEL_SYNC_DELTAS.values()},
            "not_covered": list(MODEL_SYNC_NOT_COVERED), **extra}


def earlier_sync_elements(stored, model, user_model: dict, renames=()) -> dict:
    """What ``stored`` has, ``model`` lacks and ``user_model`` lacks too, as a model-sync answer
    (the keys of ``_MODEL_SYNC_DELTAS``) that adds it to ``model``.

    ``stored`` is the model the stored generator output came from (the user's model plus what earlier
    runs' model sync added); ``user_model`` is the seed recipe's ``model_summary`` of the model the user
    sent, against which ``compare_with_base`` reads the user's change. An element of ``user_model`` that
    ``model`` lacks was removed or renamed by the user, so it is never brought back. A class the user
    renamed (``renames``: the change's ``(old, new)`` class renames) is matched by its new name.
    Attributes and literals come in ``stored``'s order (by timestamp, the generators' order), so the
    regenerated files keep them where the stored ones have them; an attribute keeps its optional and
    derived flags, an association its name, ends and multiplicities. An attribute of both models whose
    optionality ``stored`` has changed (the user's model and ``model`` agree on it) gets ``stored``'s.
    No enumeration or literal is kept when ``user_model`` (an older recipe) lists no enumerations, and no
    association when it lists none. Nothing is kept when ``model`` carries the editor id of an element
    only an earlier sync added: the user loaded the synced model, so what of it ``model`` lacks the user
    removed or renamed.
    """
    renames = dict(renames)
    user_classes = {name.lower(): entry for name, entry in (user_model.get("classes") or {}).items()}
    classes = {cls.name.lower(): cls for cls in model.get_classes()}
    kept: dict[str, list] = {key: [] for key in _MODEL_SYNC_DELTAS}
    if _earlier_sync_ids(stored, user_model) & _element_ids(model):
        logger.info("modify: the request's model holds elements of an earlier run's synced model; "
                    "what of that model it lacks is the user's change, nothing is kept")
        return kept

    def spec(attribute) -> dict:
        return {"name": attribute.name, "type": attribute.type.name, "optional": bool(attribute.is_optional),
                "derived": bool(attribute.is_derived)}

    for cls in sorted(stored.get_classes(), key=lambda c: c.name):
        user = user_classes.get(cls.name.lower())
        target = classes.get(renames.get(cls.name, cls.name).lower())
        if target is None:
            if user is None:
                kept["new_classes"].append({"name": cls.name, "attributes": [
                    spec(a) for a in sort_by_timestamp(cls.attributes)]})
            continue
        user_attributes = {name.lower(): entry for name, entry in ((user or {}).get("attributes") or {}).items()}
        has = {a.name.lower(): a for a in target.attributes}
        for attribute in sort_by_timestamp(cls.attributes):
            entry, current = user_attributes.get(attribute.name.lower()), has.get(attribute.name.lower())
            if current is None and entry is None:
                kept["new_attributes"].append({"class": target.name, **spec(attribute)})
            elif (current is not None and isinstance(entry, dict)
                  and bool(entry.get("optional")) == current.is_optional != attribute.is_optional):
                kept["optionality_changes"].append(
                    {"class": target.name, "name": current.name, "optional": attribute.is_optional})
    if isinstance(user_model.get("enumerations"), dict):
        user_enumerations = {name.lower(): entry for name, entry in user_model["enumerations"].items()}
        enumerations = {e.name.lower(): e for e in model.get_enumerations()}
        for enumeration in sorted(stored.get_enumerations(), key=lambda e: e.name):
            target = enumerations.get(enumeration.name.lower())
            if target is None:
                if enumeration.name.lower() not in user_enumerations:
                    kept["new_enumerations"].append({"name": enumeration.name, "literals": [
                        lit.name for lit in sort_by_timestamp(enumeration.literals)]})
                continue
            had = {str(name).lower() for name in
                   (user_enumerations.get(enumeration.name.lower()) or {}).get("literals") or ()}
            has = {lit.name.lower() for lit in target.literals}
            literals = [lit.name for lit in sort_by_timestamp(enumeration.literals)
                        if lit.name.lower() not in has | had]
            if literals:
                kept["new_literals"].append({"enumeration": target.name, "literals": literals})
    if isinstance(user_model.get("associations"), dict):
        user_associations = {name.lower() for name in user_model["associations"]}
        present = {a.name.lower() for a in model.associations}
        for association in sorted(stored.associations, key=lambda a: a.name):
            if len(association.ends) == 2 and association.name.lower() not in user_associations | present:
                kept["new_associations"].append(_association_spec(association, renames))
    return kept


def _element_ids(model) -> set[str]:
    """The editor ids of ``model``'s classes, attributes, enumerations, literals and associations."""
    elements = [*model.get_classes(), *model.get_enumerations(), *model.associations]
    elements += [a for cls in model.get_classes() for a in cls.attributes]
    elements += [lit for enumeration in model.get_enumerations() for lit in enumeration.literals]
    return {element.id for element in elements if getattr(element, "id", None)}


def _earlier_sync_ids(stored, user_model: dict) -> set[str]:
    """The editor ids of the classes, attributes, enumerations, literals and associations of ``stored``
    that ``user_model`` lacks (what earlier runs' model sync added, see ``earlier_sync_elements``)."""
    user_classes = {name.lower(): entry for name, entry in (user_model.get("classes") or {}).items()}
    enumerations = user_model.get("enumerations")
    user_enumerations = {name.lower(): entry for name, entry in
                         (enumerations if isinstance(enumerations, dict) else {}).items()}
    added = []
    for cls in stored.get_classes():
        user = user_classes.get(cls.name.lower())
        if user is None:
            added.append(cls)
        had = {name.lower() for name in ((user or {}).get("attributes") or {})}
        added += [a for a in cls.attributes if a.name.lower() not in had]
    for enumeration in stored.get_enumerations():
        user = user_enumerations.get(enumeration.name.lower())
        if user is not None:
            had = {str(name).lower() for name in user.get("literals") or ()}
            added += [lit for lit in enumeration.literals if lit.name.lower() not in had]
        elif isinstance(enumerations, dict):
            added.append(enumeration)
    if isinstance(user_model.get("associations"), dict):
        user_associations = {name.lower() for name in user_model["associations"]}
        added += [a for a in stored.associations if a.name.lower() not in user_associations]
    return {element.id for element in added if getattr(element, "id", None)}


def _tool_deleted_paths(tool_calls) -> set[str]:
    """The workspace paths successful ``delete_file`` calls removed."""
    paths = {posixpath.normpath(call["input"]["path"].strip().replace("\\", "/")) for call in tool_calls or ()
             if isinstance(call, dict) and call.get("tool") == "delete_file" and call.get("success") is not False
             and isinstance(call.get("input"), dict) and isinstance(call["input"].get("path"), str)}
    return {rel for rel in paths if is_plain_relpath(rel)}


def _first_failing(requests: list[dict], report: dict) -> int | None:
    """The index of the first of ``requests`` that failed in a probe ``report``, or None."""
    failing = [item.get("index") for item in report.get("assertion_failures") or [] if isinstance(item, dict)]
    failing += [item.get("index") for item in report.get("responses") or []
                if isinstance(item, dict) and (item.get("error") or item.get("failures"))]
    return min((index for index in failing if type(index) is int and 0 <= index < len(requests)), default=None)


def _failures_at(report: dict, index: int) -> list[str]:
    """The failure messages of request ``index`` in a probe ``report``, sorted."""
    return sorted(str(item.get("message")) for item in report.get("assertion_failures") or []
                  if isinstance(item, dict) and item.get("index") == index)


def _json_parts(value, keys: bool) -> list[str]:
    """The keys (``keys``) or the string values of a JSON value, at any depth."""
    if isinstance(value, dict):
        return [*(str(key) for key in value if keys), *(part for item in value.values() for part in _json_parts(item, keys))]
    if isinstance(value, list):
        return [part for item in value for part in _json_parts(item, keys)]
    return [] if keys or not isinstance(value, str) else [value]


def _rejects_forced_tool(error: Exception) -> bool:
    """A 400 that refuses ``tool_choice`` naming a tool (an endpoint that allows only "auto")."""
    return status_code(error) == 400 and "tool_choice" in str(error).lower()


def model_sync_error_code(error: Exception) -> str:
    """The ``MODEL_SYNC_ERRORS`` code of a failed model-sync call."""
    status = status_code(error)
    if is_quota_exhausted(error):
        return "quota_exhausted"
    if is_rate_limit(error):
        return "rate_limited"
    if status in (401, 403):
        return "key_refused"
    if status == 404:
        return "model_not_found"
    if status is not None and 400 <= status < 500:
        return "request_rejected"
    if status is not None and status >= 500:
        return "provider_error"
    return "failed"


# Never promoted to the reported failure on a fix run, and never held against it by the
# gate. A user's report can corroborate an OBSERVATION of the running app (a guessed create
# or action the app refused: ``create``/``action``/``runtime unverified:``), never "no
# conclusion about the code" (a citation not located), "the check did not run", or a
# checklist item nothing closed. The first entry is ``_FIX_TARGET_PREFIX``. Leaving the
# screen check out is a policy choice: its findings stay warnings until calibrated.
_NEVER_PROMOTED = (
    "reported-failure: ",
    "requirement unverified:",
    "validation unverified:",
    "task unverified:",
    "screen:",
    "screen warning:",
    "screens: not run",
)

# How a seed run's forwarded blocker opens this run's issues.
_SEED_FORWARD_PREFIX = "Unresolved from the previous run: "
# A blocker of these kinds that the previous version did not have is a regression: the app no
# longer starts, creates a record or builds, or a workflow that passed on it fails now.
_REGRESSION_PREFIXES = (
    "application startup:", "mapper config:", "missing module:",
    "create contract:", "read contract:", "action call:", "tsc [", "frontend build [", SEED_REGRESSION.strip(),
)
# What a seed workflow's regression quotes of its failure and of its requests, so the fix prompt
# (``_FIX_PROMPT_BLOCKER_CHARS``) keeps both.
_SEED_REGRESSION_DETAIL_CHARS = 450
_SEED_REGRESSION_REQUESTS_CHARS = 400


class ModifyRunMixin:
    """modify and friends; see the module docstring."""

    @ends_shell_session
    @under_deadline
    def modify(self, instructions: str) -> str:
        """Edit a seeded workspace in place instead of rebuilding it.

        Modelled on ``run()`` (NOT ``resume()``): there is no checkpoint
        load, no fingerprint gate, and no crash-recovery replay. The runner
        has already copied a previous run's generated files into
        ``self.output_dir`` (stripping that run's checkpoint + snapshot but
        KEEPING its ``.besser_recipe.json``). This method:

          * SKIPS Phase 1 entirely — the deterministic generator would
            overwrite the customised files the user wants to keep.
          * Re-derives the inventory + generator-file tags from the seed
            so Phase 2 sees the real on-disk state.
          * Drives Phase 2 with ``modify_mode=True`` so the system prompt
            biases the LLM toward the smallest surgical change.
          * Runs Phase 1.5 validation, Phase 3 validation, and the recipe
            save exactly like ``run()``; drops the checkpoint on clean exit.

        The user may also have edited the model between runs;
        ``self.domain_model`` reflects that. The inventory and gap analyzer
        surface the model's classes vs. the files on disk, so Phase 2
        authors any deltas via write_file / modify_file (no scaffold merge).

        Returns the path to ``self.output_dir``.
        """
        if not instructions or not instructions.strip():
            raise EmptyInstructionsError("Instructions cannot be empty")
        validate_specification(instructions)
        self._instructions = instructions

        self._start_time = time.monotonic()
        # The previous version, before this run's model sync and regeneration change it.
        self._seed_source_hashes = source_hashes(self.output_dir)
        self._previous_verdicts = self._load_previous_verdicts()
        # Before the model-sync below adds classes: a resume re-checks it
        # against the model in the request.
        self._project_fingerprint = self._compute_project_fingerprint(instructions)
        self._modify_mode = True
        # Edit-first guardrail: in a modify run, whole-file rewrites of
        # existing files are rejected until targeted edits were tried —
        # rewrites are where modify-run regressions come from.
        self.executor.enable_modify_guard()

        # Give the modify/fix path the wider per-call output ceiling: a
        # single-turn file rewrite here overruns the client's default cap
        # and truncates mid-file. Set once, before Phase 2. Cost/runtime
        # caps are untouched; only the response-size ceiling is raised.
        self._apply_modify_budget()

        # Re-hydrate generator-file tags + the seed's generator name from
        # the copied recipe BEFORE building the inventory (which needs a
        # generator name for its framing line).
        self._seed_generator_files_from_recipe()
        self._seed_workflows = load_workflows(self.output_dir)
        # The previous version is replayed with its packages, as the changed tree will be: a
        # backend that cannot import one is no control, and every later failure reads as a regression.
        installed = None
        if self.enable_import_smoke_check and any(w["status"] == "passed" for w in self._seed_workflows):
            installed = self._backend_requirements()
            self._install_backend_requirements()
        # Before the model sync and regeneration change the tree.
        self._seed_control_failures = self._replay_on_previous_version()
        # One routing call: does the request change the target, does it report a failure.
        self._route_modify_request()
        # Frame the run as editing an existing project. When the seed came
        # from a deterministic generator we adopt that name (accurate — the
        # base + prior LLM edits descend from it) so gap analysis, the
        # scaffold-snapshot inlining, and the saved recipe all line up.
        self._generator_used = self._seed_generator_used
        self.executor.set_scaffold_family(
            self._scaffold_family(), self._instructions)

        # How the user's model relates to the one the seed app was built from,
        # read before the model-sync below adds classes of its own.
        self._model_change = compare_with_base(self.output_dir, self.domain_model)
        if self._model_change is not None and not self._model_change.base:
            logger.warning(
                "The base run's recipe records only class names (it predates "
                "user_model): verdict %s, no model change list for this run",
                self._model_change.verdict)
        # Before the model sync, which may extend a class an earlier sync added.
        self._keep_elements_of_earlier_runs()

        # -- Model-sync: derive + apply class-diagram deltas implied by the
        # instruction BEFORE building the inventory, so a genuinely new
        # domain entity (e.g. a ``User`` class for "add authentication")
        # flows into Phase 2's inventory AND the updated model reaches the
        # push path. Fully guarded (see the method): an empty/failed/bad
        # delta leaves the run proceeding unchanged — no model
        # change, no crash. Scoped to modify() only; run()/_run_phase1
        # never invoke it, so from-scratch output is byte-identical.
        self._derive_and_apply_model_deltas(instructions)
        if self._kept_from_earlier_runs:
            self._model_sync["kept_from_earlier_runs"] = self._kept_from_earlier_runs
        self._mark_rules_broken_by_model_change()
        # Before the inventory, so Phase 2 sees the regenerated files.
        self._regenerate_generated_files()
        self._generate_new_screens()
        if installed != self._backend_requirements():  # not twice for the same files
            self._requirements_not_installed = None
            self._install_backend_requirements()
        self._install_scaffold_frontend_dependencies(require_sandbox=True)

        self._inventory = self._options_note() + build_inventory(
            self.output_dir,
            self.domain_model,
            self._seed_generator_used,
            self._generator_options,
        )
        # Session memory: open the run knowing what was asked and changed
        # in every previous run on this app (recipe history), instead of
        # rediscovering it from file contents.
        # A repo whose recipe was lost still has the records a push keeps in .besser/.
        session_recap = self._render_seed_history() or records_notes(self.output_dir)
        if session_recap:
            self._inventory = f"{self._inventory}\n{session_recap}"
        notes = repo_notes(self.output_dir)
        if notes:
            self._inventory = f"{self._inventory}\n\n{notes}"
        model_note = self._render_model_change()
        regeneration_note = self._regeneration_note()
        if model_note:
            self._inventory = (
                f"{self._inventory}\n\n## Model change since the last run\n{model_note}")
        if regeneration_note:
            self._inventory = f"{self._inventory}\n\n## Regenerated files\n{regeneration_note}"

        # -- Fix/modify success gate: parse the user-reported failure ------
        # A modify run seeded by a reported error (traceback / broken
        # endpoint) makes that failure the run's success criterion. Detect
        # + parse it once here; every downstream branch is gated on
        # ``_is_fix_run`` so run()/resume() stay byte-identical.
        self._detect_fix_target(instructions)

        self._trace.write(
            EVENT_RUN_START,
            mode="modify",
            # bounded: trace display only, never a decision input
            instructions=original_request(instructions)[:500],
            max_cost_usd=self.max_cost_usd,
            max_runtime_seconds=self.max_runtime_seconds,
            max_turns=self.max_turns,
            fix_run=self._is_fix_run,
            fix_target=(self._fix_target.descriptor if self._fix_target else None),
            model_change=(self._model_change.to_dict() if self._model_change else None),
            model_sync_error=self._model_sync_error,
        )

        # -- Phase 0: the model itself ------------------------------------
        # Runs after the model-sync deltas above, so it checks the model this
        # run will actually build against. A user who edited the diagram
        # between runs can introduce a mandatory creation cycle here.
        self._collect_model_contract_issues()

        # -- Phase 1.5: Validate the seeded output (no Phase 1 run) --------
        phase1_issues = self._validate_phase1_output()
        for issue in phase1_issues:
            self._trace.write(EVENT_VALIDATION_ISSUE, phase="phase1_5", message=issue)

        self._plan_architecture(instructions)

        # -- Phase 2: LLM edits the seeded files in place ------------------
        # Forward the seed run's unresolved blockers: they ride along
        # with the fresh Phase 1.5 findings so the modify run pays down
        # the known debt instead of preserving it forever.
        if self._seed_unresolved_issues:
            logger.info(
                "Forwarding %d unresolved blocker(s) from the seed run",
                len(self._seed_unresolved_issues),
            )
            for issue in self._seed_unresolved_issues:
                self._trace.write(
                    EVENT_VALIDATION_ISSUE, phase="seed_forward", message=issue,
                )
        self._trace.write(EVENT_PHASE_ENTER, phase="phase2_modify", compact_threshold=self._compact_threshold())
        self._run_phase2(instructions, extra_issues=self._modify_scoped_issues(phase1_issues))
        self._trace.write(
            EVENT_PHASE_EXIT, phase="phase2_modify", turns=self.total_turns,
            stop_reason=self._phase2_stop_reason,
            stop_detail=self._phase2_stop_detail,
        )

        # -- Snapshot BEFORE Phase 3 (preserves all Phase 2 edits) --------
        self._create_snapshot()
        self._trace.write(EVENT_SNAPSHOT, before_phase="phase3")

        # -- Phase 3: Validate & fix --------------------------------------
        if self._phase2_exited_cleanly or self._phase2_stop_reason == "validation_required":
            self._save_phase3_checkpoint()
        self._trace.write(EVENT_PHASE_ENTER, phase="phase3")
        self._run_phase3_validation()
        self._settle_open_setup()
        self._trace.write(
            EVENT_PHASE_EXIT,
            phase="phase3",
            unresolved_blockers=sum(1 for i in self._validation_issues if is_completion_issue(i)),
            not_confirmed=sum(1 for i in self._validation_issues if is_not_confirmed(i)),
            exit_reason=self._phase3_exit_reason,
        )

        # -- Against the previous version, and the fix/modify success gate --
        self._modify_end_checks()

        elapsed = time.monotonic() - self._start_time
        logger.info(
            "LLM modify finished: %d turns, %.1fs, %d tool calls, "
            "seed_generator=%s, compactions=%d",
            self.total_turns, elapsed, len(self.tool_calls_log),
            self._seed_generator_used or "none", self._compaction_count,
        )
        logger.info("Cost: %s", self.client.usage)

        self._save_recipe(instructions, elapsed)
        self._remove_snapshot()

        self._finish_checkpoint()

        self._trace.write(
            EVENT_RUN_END,
            mode="modify",
            elapsed_seconds=round(elapsed, 2),
            total_turns=self.total_turns,
            estimated_cost_usd=float(self.client.usage.estimated_cost),
            validation_issues=len(self._validation_issues),
        )
        return self.output_dir

    def _modify_scoped_issues(self, phase1_issues: list[str]) -> list[str]:
        """The issues a modify run's Phase 2 opens with; its resume rebuilds them."""
        # The tool's OWN structural findings that match the reported target,
        # as explicit fix instructions, so the LLM acts on the concrete defect
        # (e.g. "the Watchlist create form is not wired") instead of only the
        # user's paraphrase. Empty on a non-fix modify run.
        fix_seed_issues = self._fix_run_scoped_issues()
        for issue in fix_seed_issues:
            self._trace.write(EVENT_VALIDATION_ISSUE, phase="fix_target_seed", message=issue)
        # The model change leads the issues, after the reported failure's
        # headline in a fix run. A resume has no regeneration note: the
        # restored inventory carries it.
        regeneration_note = self._regeneration_note()
        leading = [note for note in (self._render_model_change(), regeneration_note) if note]
        if leading and fix_seed_issues:
            leading = fix_seed_issues[:1] + leading
            fix_seed_issues = fix_seed_issues[1:]
        return leading + phase1_issues + self._seed_unresolved_issues + fix_seed_issues

    def _modify_opening_issues(self, issues: list[str]) -> list[str]:
        """Phase 2's opening issues of a modify run, before validate_app adds its blockers on
        the tree Phase 2 starts from: each fact once.

        The checks validate_app runs, unclipped (the probe's result is cached for its call):
        a forwarded seed blocker they find again is left out. On a fresh run (not a resume)
        the seed recipe's findings are the previous version's (``_seed_baseline``), and these
        checks' too unless this run already changed the model or the tree.
        """
        opening = [issue.message for issue in self._verify_workspace()]
        if self._seed_baseline is None and self._resume_messages is None:
            change = getattr(self, "_model_change", None)
            unchanged = (not ((change is not None and change.changes) or self._model_sync_deltas)
                         and self._seed_source_hashes == source_hashes(self.output_dir))
            self._seed_baseline = [*(opening if unchanged else []), *self._seed_recorded_issues]
        current = {self._seed_identity(issue) for issue in opening
                   if _classify_issue(issue).severity == "blocker"}
        return list(dict.fromkeys(
            issue for issue in issues
            if not (issue.startswith(_SEED_FORWARD_PREFIX)
                    and self._seed_identity(issue[len(_SEED_FORWARD_PREFIX):]) in current)))

    def _seed_identity(self, message: str) -> tuple:
        """What a finding tests, as Phase 3 attempts compare them (``_blocker_key``), and for a
        runtime finding its error too: a new error on the same route is a new finding."""
        return (self._blocker_key(ValidationIssue("blocker", message)),
                _finding_text(message) if _RUNTIME_TARGET_RE.match(message) else None)

    def _seed_defects(self) -> list[str]:
        """The previous version's observed defects: blockers of ``_seed_baseline`` that are no unknown."""
        return unresolved_defects([message for message in self._seed_baseline or []
                                   if _classify_issue(message).severity == "blocker"])

    def _label_seed_findings(self, issues: list[ValidationIssue]) -> list[ValidationIssue]:
        """A modify run's defect the previous version already had, matched by identity (not
        text), becomes ``open since the previous version:``: listed, not a blocker, not
        repaired. A fix run keeps the severity of a finding that matches its reported failure,
        or that stops other checks from running (so the failure cannot be checked past it),
        and of every finding when the failure names no entity to tell them apart."""
        old = Counter(self._seed_identity(message) for message in self._seed_defects())
        if not self._modify_mode or not old:
            return issues
        if self._is_fix_run and (self._fix_target is None or not self._fix_target.entities):
            return issues
        from besser.spec_driven_agent.planning.fix_target import finding_matches_target

        labelled = []
        for issue in issues:
            if (is_completion_issue(issue) and unresolved_defects([issue])
                    and not issue.message.startswith(self._FIX_TARGET_PREFIX)
                    and not (self._is_fix_run and (finding_matches_target(issue.message, self._fix_target)
                                                   or hidden_families([issue])))):
                key = self._seed_identity(issue.message)
                if old[key] > 0:
                    old[key] -= 1
                    labelled.append(ValidationIssue("warning", OPEN_SINCE_PREVIOUS + issue.message))
                    continue
            labelled.append(issue)
        return labelled

    def _note_seed_regressions(self) -> None:
        """The hard blockers (no start, no create, no build, a workflow that passed before) the run
        ends with that the previous version did not have, where that check could run on it:
        regressions (``_seed_regressions``), named first in the incomplete reason."""
        if self._seed_baseline is None:
            return
        old = {self._seed_identity(message) for message in self._seed_defects()}
        hidden = hidden_families(self._seed_baseline)
        self._seed_regressions = [
            issue.message for issue in self._validation_issues
            if is_completion_issue(issue) and issue.message.lower().startswith(_REGRESSION_PREFIXES)
            and self._seed_identity(issue.message) not in old and not could_not_run(issue.message, hidden)]
        for message in self._seed_regressions:
            logger.warning("Modify run: new since the previous version, a regression: %s", message[:300])
            self._trace.write(EVENT_VALIDATION_ISSUE, phase="seed_regression", message=message[:1000])

    def _seed_workflow_replays(self, issues: list) -> list[tuple[str, dict, dict | None, str | None]]:
        """Each workflow that passed on the previous version, run once on the current tree unless this
        run kept one under its id: ``(outcome, workflow, report, why)``. ``dropped``: the tree no
        longer has its backend folder. ``carried``: no check could run it (none runs when ``issues``
        show the backend does not start, which is reported on its own, and none after a cancel or once
        the checks are out of time), or it was saved without a status and claims nothing to compare
        with. ``passed``. ``retired``: it first fails on what this run's request removed or renamed, or
        made required (``why``, ``_retired_by_request``). ``failed``: a regression, unless it fails
        no earlier on the previous version's own tree run now (``_fails_on_previous_version``): then it
        is ``carried``, with that ``why``. A replay is kept per tree, so a re-check of the same tree, or
        of a restored one, does not boot it again."""
        if not self._seed_workflows:
            return []
        from besser.spec_driven_agent.validation.api_probe import DID_NOT_RUN_BOOTS, probe_api_scenario

        # Those this run ran or retired under their id: a retired one no longer runs.
        own = {record.get("scenario_id") for record in [*self._api_scenarios.values(), *self._retired_api_scenarios]}
        runnable = self.enable_import_smoke_check and ("runtime", "") not in hidden_families(issues)
        revision = self._workspace_revision() if runnable else None
        replays = []
        for workflow in self._seed_workflows:
            if workflow["scenario_id"] in own or workflow["status"] not in ("passed", None):
                continue
            scenario = workflow["scenario"]
            backend = scenario.get("backend")
            if backend is not None and not os.path.isdir(os.path.join(self.output_dir, backend)):
                replays.append(("dropped", workflow, None, None))
                continue
            if not runnable or workflow["status"] is None:
                replays.append(("carried", workflow, None, None))
                continue
            key = (revision, workflow["scenario_id"])
            report = self._seed_replay_reports.get(key)
            # Asked before each boot, not once per check: a cancel must not wait for every replay.
            if report is None and not self._checks_allowed():
                replays.append(("carried", workflow, None, None))
                continue
            report = report or probe_api_scenario(self.output_dir, scenario["requests"], backend=backend)
            if report.get("status") == "passed":
                outcome, why = "passed", None
            # ``not_started``: the probe found nothing to boot or failed itself, so the workflow did not run.
            elif report.get("boot") in (*DID_NOT_RUN_BOOTS, "not_started"):
                replays.append(("carried", workflow, report, None))
                continue
            else:
                why = self._retired_by_request(scenario["requests"], report)
                outcome = "retired" if why else "failed"
                if outcome == "failed" and self._fails_on_previous_version(workflow, report):
                    outcome, why = "carried", "it fails on the previous version too when run now"
            self._seed_replay_reports[key] = report
            replays.append((outcome, workflow, report, why))
        return replays

    def _backend_requirements(self) -> dict[str, str]:
        """``{backend folder: its requirements.txt}`` of the backends ``_install_backend_requirements`` installs."""
        try:
            backends = self._probeable_backends()
        except Exception:
            return {}
        found = {}
        for folder in backends:
            try:
                with open(os.path.join(folder, "requirements.txt"), encoding="utf-8") as handle:
                    found[folder] = handle.read()
            except (OSError, UnicodeDecodeError):
                continue
        return found

    def _replay_on_previous_version(self) -> dict[str, dict]:
        """Each workflow that passed on the previous version, run on that version's tree as this run
        finds it, before its model sync and regeneration change it: the first failing request of each
        one that fails there now, and its failures. Such a workflow depends on more than the code (a
        date it holds that is no longer today, say). One the probe could not run is left out, so its
        failure stays a regression."""
        if not self.enable_import_smoke_check:
            return {}
        from besser.spec_driven_agent.validation.api_probe import probe_api_scenario

        failures = {}
        models = self._database_models()
        data = tempfile.TemporaryDirectory(prefix="besser_previous_data_") if models else None
        for workflow in self._seed_workflows:
            if workflow["status"] != "passed":
                continue
            if not self._checks_allowed():
                break
            requests, backend = workflow["scenario"]["requests"], workflow["scenario"].get("backend")
            keep = data and not self._previous_records and os.path.join(data.name, "records.db")
            report = probe_api_scenario(self.output_dir, requests, backend=backend,
                                        **({"keep_database": keep} if keep else {}))
            created = {request["path"] for request in requests if str(request.get("method")).upper() == "POST"
                       and "{" not in request["path"]}
            if keep and report.get("status") == "passed" and created and os.path.isfile(keep):
                self._previous_records = {"folder": data, "database": keep, "models": models, "backend": backend,
                                          "requests": [{"method": "GET", "path": path} for path in sorted(created)]}
            first = _first_failing(requests, report)
            if report.get("boot") != "ok":
                logger.info("Modify run: API workflow %r could not run on the previous version (%s): "
                            "a failure on the changed tree stays a regression",
                            workflow["scenario_id"], report.get("boot"))
            elif report.get("status") != "passed" and first is not None:
                failures[workflow["scenario_id"]] = {"index": first, "failures": _failures_at(report, first)}
                logger.warning("Modify run: API workflow %r fails on the previous version too when run now "
                               "(request %d first)", workflow["scenario_id"], first)
        return failures

    def _fails_on_previous_version(self, workflow: dict, report: dict) -> bool:
        """Whether a workflow that fails on the current tree (``report``) failed on the previous version's
        tree run now earlier, or at the same request the same way: no regression of this run."""
        before = self._seed_control_failures.get(workflow["scenario_id"])
        now = _first_failing(workflow["scenario"]["requests"], report)
        if before is None or now is None:
            return False
        return before["index"] < now or (before["index"] == now and before["failures"] == _failures_at(report, now))

    @staticmethod
    def _seed_regression(workflow: dict, report: dict) -> str:
        """The blocker for a workflow that passed on the previous version and fails now, with what the
        fix attempt needs: the failure, the requests (header values hidden: one may be a credential), and how
        to replace a workflow the request changed."""
        from besser.spec_driven_agent.validation.api_probe import redact_scenario_headers

        detail = report.get("error") or json.dumps({
            "assertion_failures": report.get("assertion_failures", []),
            "request_errors": [{"path": response.get("path"), "error": response["error"]}
                               for response in report.get("responses", []) if response.get("error")],
        })
        scenario_id = workflow["scenario_id"]
        requests = json.dumps(redact_scenario_headers(workflow["scenario"]["requests"]))
        return (f"{SEED_REGRESSION}api scenario {scenario_id} passed on the previous version and fails now: "
                f"{detail[:_SEED_REGRESSION_DETAIL_CHARS]}. Its requests: "
                f"{requests[:_SEED_REGRESSION_REQUESTS_CHARS]}. Restore that behaviour; if this run's request "
                f"changed it, run the corrected workflow with test_api under scenario_id {scenario_id!r} and a "
                "correction_reason, which replaces this one (action='get' with that scenario_id shows it).")

    def _previous_version_workflow(self, scenario_id: str) -> dict | None:
        """The previous version's workflow ``scenario_id`` as a ``test_api`` record, so the agent can read,
        replay, correct (with ``correction_reason``) or retire it like its own; None once this run ran or
        retired one under that id (a replay as it is does not count). Its report is its replay on the tree
        as it is, else its latest, else its status on the previous version."""
        if ("named:" + scenario_id in self._api_scenarios
                or any(entry["scenario_id"] == scenario_id for entry in self._retired_api_scenarios)):
            return None
        workflow = next((item for item in self._seed_workflows if item["scenario_id"] == scenario_id), None)
        if workflow is None:
            return None
        replays = [(revision, report) for (revision, replayed), report in self._seed_replay_reports.items()
                   if replayed == scenario_id]
        current = self._workspace_revision()
        revision, report = next((replay for replay in replays if replay[0] == current),
                                replays[-1] if replays else (None, {"status": workflow["status"]}))
        return {"scenario": workflow["scenario"], "scenario_id": scenario_id, "report": report,
                "revision": revision, "correction_history": [], "previous_version": True}

    def _seed_regression_issues(self, issues: list) -> list[str]:
        """The Phase 3 sweep's replay of the previous version's workflows on the tree ``issues``
        describe: a regression, a blocker the fix attempts work on, for each one that fails."""
        return [self._seed_regression(workflow, report)
                for outcome, workflow, report, _ in self._seed_workflow_replays(issues) if outcome == "failed"
                ] + self._previous_records_issues(issues)

    def _database_models(self) -> bytes | None:
        """The generated backend's ``sql_alchemy.py``, which says what its database holds; None without one."""
        backend = find_backend(self.output_dir)
        try:
            return backend and Path(self.output_dir, backend, "sql_alchemy.py").read_bytes()
        except OSError:
            return None

    def _previous_records_issues(self, issues: list) -> list[str]:
        """A regression when the app does not start on, or cannot list, the records that a workflow saved with
        the previous version (``_replay_on_previous_version``), although this run changed the database models. A
        warning when the app leaves a decision to the user (a rename, another type): that is no defect.

        Every other check starts on an empty database: an edit that made each request on a changed class answer
        500 on the user's data ended "completed" (25 December 2026). Not checked when the user wants a value in every
        record (``_without_value``: the app then says so and stops), nor without the Alembic the app needs."""
        from besser.spec_driven_agent.validation.api_probe import DID_NOT_RUN_BOOTS, probe_api_scenario

        previous, backend = self._previous_records, find_backend(self.output_dir)
        if (previous is None or backend is None or self._without_value() or self._database_models() == previous["models"]
                or ("runtime", "") in hidden_families(issues) or importlib.util.find_spec("alembic") is None):
            return []
        key = (self._workspace_revision(), "records of the previous version")
        report = self._seed_replay_reports.get(key)
        if report is None:
            if not self._checks_allowed():
                return []
            report = self._seed_replay_reports[key] = probe_api_scenario(
                self.output_dir, previous["requests"], backend=previous["backend"], database=previous["database"])
        if report.get("boot") in (*DID_NOT_RUN_BOOTS, "not_started"):
            return []
        failed = [f"GET {response.get('path')} answers {response['status']}: {json.dumps(response.get('json'))}"
                  for response in report.get("responses") or [] if (response.get("status") or 0) >= 500]
        error = report.get("error") or "" if report.get("boot") != "ok" else "; ".join(failed)
        # The list of differences in the refusal of database_update.py; a missing value is one the code can solve.
        decisions = [line[4:] for line in error.splitlines() if line.startswith("  - ")]
        if decisions and not any(" no value for " in decision for decision in decisions):
            return [f"{RECORDS_NEED_THE_USER}on a database of the previous version, the app changes nothing and does "
                    f"not start until you decide: {' '.join(decisions)}"]
        detail = " ".join(error.split())
        if not detail:
            return []
        if not os.path.isfile(os.path.join(self.output_dir, backend, "database_update.py")):
            return [f"{RECORDS_NEED_THE_USER}the app does not work with a database of its previous version: an earlier "
                    "version of BESSER generated it, and it does not change its database. Generate it again, or add "
                    "the new columns to the database yourself."]
        return [f"{SEED_REGRESSION}{RECORDS_DO_NOT_FIT}: {detail[:_SEED_REGRESSION_DETAIL_CHARS]}. Records that exist "
                "have no value for what this run added: make it optional or give it a default value in sql_alchemy.py "
                "and pydantic_classes.py. database_update.py then changes the database when the app starts"
                + ("." if self._updates_its_database() else
                   ", but database.py does not use it: let init_db() call its fit_database(engine, Base).")]

    def _replay_seed_workflows(self) -> None:
        """After Phase 3, the previous version's workflows on the delivered tree
        (``_seed_workflow_replays``). One that passes is evidence for the requirements its calls
        check, like this run's own (``_checks_that_ran``). One that fails is a regression the
        sweep reported, added here if no sweep checked this tree (Phase 3 skipped). Those that
        pass, and those no check could run, are kept for the next run (``_carried_seed_workflows``)."""
        reported = {issue.message for issue in self._validation_issues}
        for outcome, workflow, report, why in self._seed_workflow_replays(self._validation_issues):
            if outcome == "dropped":
                logger.info("Modify run: API workflow %r dropped: its backend %s is no longer in the app",
                            workflow["scenario_id"], workflow["scenario"].get("backend"))
            elif outcome in ("carried", "passed"):
                if why:
                    logger.warning("Modify run: API workflow %r is no regression: %s", workflow["scenario_id"], why)
                self._carried_seed_workflows.append(workflow)
                if outcome == "passed":
                    # It ran on the delivered tree: what it checked holds for this version.
                    self._replayed_seed_workflows.append({"scenario": workflow["scenario"], "report": report,
                                                          "revision": self._workspace_revision()})
            elif outcome == "retired":
                # Not a regression: the request changed what the workflow tests.
                logger.info("Modify run: API workflow %r retired: this run's request %s",
                            workflow["scenario_id"], why)
                self._retired_api_scenarios.append({
                    "scenario_id": workflow["scenario_id"], "last_status": "failed", "retired_by": "request",
                    "reason": f"this run's request {why}, where it first fails"})
            elif (message := self._seed_regression(workflow, report)) not in reported:
                logger.warning("Modify run: %s", message[:300])
                self._validation_issues.append(_classify_issue(message))
                self._trace.write(EVENT_VALIDATION_ISSUE, phase="seed_workflow_replay", message=message[:1000])
        for message in self._previous_records_issues(self._validation_issues):
            if message not in reported:
                self._validation_issues.append(_classify_issue(message))
                self._trace.write(EVENT_VALIDATION_ISSUE, phase="previous_records", message=message[:1000])
        self._settle_creates_replayed()

    def _settle_creates_replayed(self) -> None:
        """Drop each create the probe could not try that a replayed workflow created and read back
        on the delivered tree, as a ``test_api`` workflow of this run settles it."""
        from besser.spec_driven_agent.planning.mutation_inventory import route_serves
        from besser.spec_driven_agent.validation.api_probe import confirmed_create_paths

        confirmed = {(record["report"].get("backend"), path) for record in self._replayed_seed_workflows
                     for path in confirmed_create_paths(record["report"])}
        if not confirmed:
            return

        def settled(issue) -> bool:
            match = _CREATE_NOT_TRIED.match(issue.message)
            return bool(match) and any(backend == match.group(1) and route_serves(match.group(2), path)
                                       for backend, path in confirmed)

        self._validation_issues = [issue for issue in self._validation_issues if not settled(issue)]

    def _retired_by_request(self, requests: list[dict], report: dict) -> str | None:
        """Why this run's request retires a replayed workflow that fails, or None: a regression."""
        if removed := self._removed_by_request(requests, report):
            return f"removed or renamed {removed}"
        if required := self._required_by_request(requests, report):
            return f"made {required} required, which it leaves out"
        return None

    def _required_by_request(self, requests: list[dict], report: dict) -> str | None:
        """What this run's model change made required (``newly_required``) that the first failing request
        of a replayed workflow leaves out: a write expected to succeed, on a route of a class that holds
        the attribute, without it in the body, that the app refused (400 or 422) naming it."""
        first = _first_failing(requests, report)
        change = getattr(self, "_model_change", None)
        if first is None or change is None:
            return None
        request = requests[first]
        expected = request.get("expected_status")
        response = next((item for item in report.get("responses") or []
                         if isinstance(item, dict) and item.get("index") == first), None)
        if (str(request.get("method") or "").upper() not in ("POST", "PUT", "PATCH")
                or not (expected is None or (type(expected) is int and 200 <= expected < 300))
                or response is None or response.get("status") not in (400, 422)):
            return None
        segments = {part.lower() for part in str(request.get("path") or "").split("?", 1)[0].split("/")
                    if part and "{" not in part}
        keys = {key.lower() for key in _json_parts(request.get("json"), keys=True)}
        # The values only: an error body's own keys (``detail``, ``type``) name no attribute.
        answer = " ".join([*_json_parts(response.get("json"), keys=False), str(response.get("text") or "")])
        for label, member, routes in newly_required(change, self.domain_model):
            if (segments & routes and member.lower() not in keys
                    and re.search(rf"\b{re.escape(member)}\b", answer, re.IGNORECASE)):
                return label
        return None

    def _removed_by_request(self, requests: list[dict], report: dict) -> str | None:
        """What this run's request removed or renamed that the first failing request of a replayed
        workflow is about, or None: a class the model change removed or renamed named by a segment
        of its path; an attribute or association end by a body key or expected field, and a literal by a
        value, on the path of a class that holds it (``gone_elements``), an association class's attribute
        also by a body key at any depth on a link route (``association_class_links``); or a file the run
        removed, cited by a
        requirement the request replaces or deleted by a checklist item it closed, named by a segment of its
        path."""
        first = _first_failing(requests, report)
        if first is None:
            return None
        request = requests[first]
        segments = {part.lower() for part in str(request.get("path") or "").split("?", 1)[0].split("/")
                    if part and "{" not in part}
        body = request.get("json") if isinstance(request.get("json"), dict) else {}
        expected = request.get("expected_fields") if isinstance(request.get("expected_fields"), dict) else {}
        # A field is a body key or a part of an expected field's path; ``x_id`` / ``x_ids`` also name the end ``x``.
        parts = {part.lower() for key in [*body, *expected] for part in str(key).split(".")}
        fields = parts | {re.sub(r"_ids?$", "", part) for part in parts}
        values = {value.lower() for value in [*body.values(), *expected.values()] if isinstance(value, str)}
        change = getattr(self, "_model_change", None)
        links = association_class_links(change, self.domain_model) if change is not None else {}
        nested = fields | {key.lower() for key in _json_parts(body, keys=True)}
        for element in gone_elements(change) if change is not None else ():
            # A member counts only on the path of a class that holds it: another class may have one of that name.
            named = {"class": segments, "field": fields, "literal": values}[element.kind]
            holders = {holder.lower() for holder in element.holders}
            if segments & holders and element.member.lower() in named:
                return element.label
            # An association class's attribute also on a link route (its ends' and their classes'), in the
            # body at any depth, unless a class the path names has an attribute of that name.
            routes = {route for holder in holders for route in links.get(holder, ())}
            if (element.kind == "field" and segments & routes and element.member.lower() in nested
                    and not self._attribute_on_path(segments, element.member)):
                return element.label
        cited = {path for verdict in self._previous_verdicts or [] if verdict.get("id") in self._replaced_ids
                 for path in (*cited_paths(verdict.get("evidence")), *verdict.get("inspection_paths", ()))}
        cited |= {path for task in self.executor.task_snapshot() if task["done"] and not task.get("dropped")
                  for path in task.get("deleted", ())}
        for rel in sorted(cited & self._files_at_start):
            stem = os.path.splitext(os.path.basename(rel))[0].lower()
            if stem in segments and not os.path.exists(os.path.join(self.output_dir, rel)):
                return rel
        return None

    def _attribute_on_path(self, segments: set[str], member: str) -> bool:
        """Whether a class of the run's model named by a path segment has an attribute ``member``."""
        return any(cls.name.lower() in segments and any(attribute.name.lower() == member.lower()
                                                        for attribute in cls.all_attributes())
                   for cls in (self.domain_model.get_classes() if self.domain_model is not None else ()))

    def _superseded_by_model_change(self) -> set[int]:
        """The previous requirements whose text names what this run's model change removed or renamed
        (``GoneElement.named_in``): changed by the request, like those a new message replaces, so an
        unmet one is no regression and no work, and later runs know it was retired."""
        change = getattr(self, "_model_change", None)
        elements = gone_elements(change) if change is not None else []
        superseded = {}
        for item in self._previous_verdicts or []:
            if item["id"] in self._previous_ids:
                names = [element.label for element in elements if element.named_in(item["text"])]
                if names:
                    superseded[item["id"]] = names
        for rid, names in sorted(superseded.items()):
            logger.info("Requirements ledger: R%d names %s, which the model change removed or renamed",
                        rid, ", ".join(names))
        return set(superseded)

    def _api_workflows_to_keep(self) -> list[dict]:
        """This run's retained workflows, then the previous version's it carried."""
        own = workflow_entries(self._api_scenarios.values(), self._workspace_revision())
        ids = {entry["scenario_id"] for entry in own}
        return own + [workflow for workflow in self._carried_seed_workflows if workflow["scenario_id"] not in ids]

    def _modify_end_checks(self) -> None:
        """After Phase 3 of a modify run: compare with the previous version, then the fix gate."""
        if not self._modify_mode:
            return
        self._replay_seed_workflows()
        self._note_seed_regressions()
        # After Phase 3, decide whether the reported failure is plausibly
        # addressed. A matching finding still present marks the run
        # incomplete with an honest, target-specific message instead of a
        # clean "success / 0 blockers".
        self._evaluate_fix_target_gate()

    def _runbook_in_scope(self, gap_tasks: list | None, scoped_issues: list[str]) -> bool:
        """Whether Phase 2's prompt carries the runtime runbook. A modify run loses it only when
        every task is known to be frontend work: it names files only under the frontend folder
        (or, naming none, that folder itself) and never the backend folder. A fix run, a model
        change, a regenerated backend, an opening blocker or an empty checklist keeps it."""
        if not self._modify_mode or not gap_tasks:
            return True
        change = getattr(self, "_model_change", None)
        if (self._is_fix_run or (change is not None and change.changes) or self._model_sync_deltas
                or getattr(self, "_regeneration", None) is not None or self._seed_unresolved_issues
                or any(_classify_issue(issue).severity == "blocker" for issue in scoped_issues)):
            return True
        backend = find_backend(self.output_dir)
        frontends = [os.path.relpath(folder, self.output_dir).replace("\\", "/")
                     for folder, _ in _find_vite_react_frontends(self.output_dir)]
        frontends = [rel for rel in frontends if rel != "."]
        if backend in (None, ".") or not frontends:
            return True

        def names(folder: str, text: str) -> bool:
            return re.search(rf"\b{re.escape(os.path.basename(folder))}\b", text, re.IGNORECASE) is not None

        for task in gap_tasks:
            text = task.get("text", "") if isinstance(task, dict) else str(task)
            paths = task_paths(text)
            frontend_only = (all(any(path.startswith(rel + "/") for rel in frontends) for path in paths)
                             if paths else any(names(rel, text) for rel in frontends))
            if names(backend, text) or not frontend_only:
                return True
        return False

    def _render_model_change(self) -> str:
        """Every model change since the seed run, so the edit follows the new
        model instead of keeping old and new elements side by side."""
        change = getattr(self, "_model_change", None)
        # An older recipe lists the run's classes, model-sync additions included:
        # a class missing from the editor may never have been the user's.
        if change is None or not change.changes:
            return ""
        return (
            "The class model changed since the last run. Model change: "
            + "; ".join(change.changes)
            + ". Update the code (generated and hand-written files) to this model "
            "change. The new model wins: do not bring back removed or renamed elements."
        )

    def _regeneration_note(self) -> str:
        """The agent's view of this run's regeneration (none on a resume, whose restored inventory
        carries it): what model sync put in the class model, whose code regeneration wrote, then the
        regeneration's own note of the files, then the pages it generated for new screens."""
        notes = [self._model_sync_note(), self._regeneration.note()] if self._regeneration else []
        followed = self._screens_followed.note() if self._screens_followed else ""
        if followed:
            notes.append("The screens BESSER generated, where the GUI model or the class model changes them:\n"
                         + followed)
        if self._screens:
            notes.append(self._screens.note())
        notes.append(self._saved_records_note())
        return "\n".join(note for note in notes if note)

    def _saved_records_note(self) -> str:
        """What becomes of the records of the app when the model changed, where the generated backend changes
        its database itself: runs wrote a migration by hand, or told the user to delete the database."""
        change = getattr(self, "_model_change", None)
        if not ((change is not None and change.changes) or self._model_sync_deltas) or not self._updates_its_database():
            return ""
        note = ("When the app starts, its database_update.py brings an existing database to the model and keeps the "
                "records. Write no migration, and tell the user neither to run a command nor to delete the database.")
        if required := self._without_value():
            note += (f" Exception: {', '.join(required)} must have a value in every record, and the records that exist "
                     "have none. The app does not start on a database with such records until the model gives it a "
                     "default value or makes it optional. Say this in your last message, and do not work around it.")
        return note

    def _updates_its_database(self) -> bool:
        """Whether the backend brings an existing database to its model when it starts. An app that an earlier
        version of BESSER generated, or whose edited ``database.py`` was kept, does not."""
        backend = find_backend(self.output_dir)
        try:
            return backend is not None and "database_update" in Path(
                self.output_dir, backend, "database.py").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False

    def _without_value(self) -> list[str]:
        """What the user's own model change (``newly_required``) or this request made every record need, which the
        records that exist lack."""
        change = getattr(self, "_model_change", None)
        return list(dict.fromkeys([label for label, *_ in (newly_required(change, self.domain_model) if change else ())]
                                  + (self._model_sync.get("without_value") or [])))

    def _model_sync_note(self) -> str:
        """Each element model sync added or changed (``model_sync``), with its flags, literals or ends,
        and that its generated code is written: on the live CRM chains the agent rewrote by hand the
        foreign keys, Create fields and router lines regeneration had just written for them."""
        sync = self._model_sync if self._model_sync.get("status") == "synced" else {}
        model, items, derived = self.domain_model, [], False

        def attribute(name: str):
            cls_name, _, attr_name = name.partition(".")
            cls = model.get_class_by_name(cls_name)
            return next((a for a in cls.attributes if a.name == attr_name), None) if cls else None

        for name in sync.get("added_enumerations") or []:
            enumeration = model.get_type_by_name(name)
            literals = ", ".join(lit.name for lit in sort_by_timestamp(getattr(enumeration, "literals", set())))
            items.append(f"enumeration {name} ({literals})")
        for name in sync.get("added_classes") or []:
            items.append(f"class {name}")
            cls = model.get_class_by_name(name)
            derived |= any(a.is_derived for a in (cls.attributes if cls else ()))
        for name in sync.get("added_attributes") or []:
            found = attribute(name)
            flags = [flag for flag, on in (("optional", found and found.is_optional),
                                           ("derived", found and found.is_derived)) if on]
            derived |= "derived" in flags
            items.append(name + (f" ({', '.join(flags)})" if flags else ""))
        items += sync.get("added_literals") or []
        associations = {a.name: a for a in model.associations}
        for name in sync.get("added_associations") or []:
            ends = ", ".join(f"{holder}.{end.name} [{multiplicity_label(end.multiplicity)}]"
                             for holder, end in association_ends(associations[name])) if name in associations else ""
            items.append(f"association {name} ({ends})")
        items += ["{} made {}".format(*change.rsplit(": ", 1)) for change in sync.get("changed_optionality") or []]
        if not items:
            return ""
        # Where regeneration kept an edited file as it was (``to_update``), the change is the agent's.
        regeneration, kept_as_is = self._regeneration, " where you apply the change yourself."
        if regeneration.written or regeneration.merged or regeneration.moved:
            written = ("BESSER regenerated their code from the model (database model, API schemas and routes, in "
                       "the files below): do not write it again"
                       + (", except in the edited files below that were kept as they are," + kept_as_is
                          if regeneration.to_update else "."))
        else:
            written = "BESSER wrote none of their code: the files below say" + kept_as_is
        return ("Model sync added to the class model from this request: " + "; ".join(items) + ". " + written
                + (" A derived attribute is left out of the Create schema and stored with a default; the code "
                   "that computes its value is yours." if derived else ""))

    def _collect_model_conformance_issues(self) -> list[str]:
        """Phase 3: the FastAPI backend's ORM and schemas against the model change."""
        change = getattr(self, "_model_change", None)
        if not self._modify_mode or change is None or not change.changes:
            return []
        try:
            issues = model_conformance_issues(self.output_dir, change.base, change.new)
        except Exception as exc:
            logger.warning("Model conformance check failed", exc_info=True)
            return [_check_did_not_run(
                "the model conformance check", f"it crashed: {type(exc).__name__}")]
        if issues is None:
            logger.warning("Model conformance check skipped: no FastAPI backend in the app")
            return [_check_did_not_run(
                "the model conformance check",
                "the app has no FastAPI backend (sql_alchemy.py / pydantic_classes.py)")]
        return issues

    def _generated_files_change(self) -> bool:
        """Whether the generator now writes the backend for another class model or, in a web app,
        for another sign-in."""
        change = getattr(self, "_model_change", None)
        return bool((change is not None and change.changes) or self._model_sync_deltas) or (
            self._seed_generator_used == "generate_web_app" and self.gui_model is not None
            and self.domain_model is not None and sign_in_differs(self.output_dir, self.gui_model))

    def _regenerate_generated_files(self) -> None:
        """Bring the generated files up to the new model, merging into edited ones (#659).

        Only when the class model changed, or whether and how people sign in, which the screens
        of a web app say: with the same model it would at most bring in a newer generator's
        output, which the modify request did not ask for.
        """
        change = getattr(self, "_model_change", None)
        if not self._generated_files_change():
            return
        generator = self._seed_generator_used
        if not generator:
            # Nothing to regenerate: the app was written without a BESSER generator.
            logger.info("Model changed; the app has no generator output to regenerate")
            self._trace.write(EVENT_REGENERATION, generator=None, skipped="the app has no generator output")
            return
        started = time.time()
        try:
            regeneration, reason = regenerate(
                self.output_dir, generator, self.domain_model, self._seed_output_files,
                change.class_renames if change else (), self._previous_domain_model, self.executor.app_name,
                self.gui_model, self.executor.agent_model, self._generator_options)
        except Exception as exc:
            # The run goes on as before: the agent applies the whole model change.
            logger.warning("Regenerating generated files failed", exc_info=True)
            regeneration, reason = None, f"it failed: {type(exc).__name__}: {exc}"[:MAX_REASON_CHARS]
        if regeneration is None:
            logger.warning("Generated files not regenerated for the model change: %s", reason)
            self._trace.write(EVENT_REGENERATION, generator=generator, skipped=reason)
            return
        self._regeneration = regeneration
        self._left_to_agent = regeneration.left_to_agent()
        self._sign_in_removed = regeneration.sign_in_removed
        # A moved file counts once, under its new path.
        self._regenerated_files = sorted({
            *regeneration.written, *regeneration.merged, *regeneration.removed,
            *(new for _, new in regeneration.moved)})
        moved_from = [old for old, _ in regeneration.moved]
        self.executor.update_generator_files(
            regeneration.written + [new for _, new in regeneration.moved], regeneration.removed + moved_from)
        # Regenerated files hold the generator's text again; a moved file keeps its edits.
        self._seed_llm_modified.difference_update(regeneration.written)
        self._seed_llm_modified.update(new for old, new in regeneration.moved if old in self._seed_llm_modified)
        self._seed_llm_modified.difference_update(moved_from)
        self._trace.write(
            EVENT_REGENERATION, generator=generator, method=regeneration.method,
            replaced=regeneration.replaced, added=regeneration.added, merged=regeneration.merged,
            moved=[list(pair) for pair in regeneration.moved], removed=regeneration.removed,
            kept_in_use=regeneration.kept_in_use, to_update=[u.path for u in regeneration.to_update],
            left_to_agent=self._left_to_agent, caught_up=regeneration.caught_up,
            overwritten=[u.path for u in regeneration.overwritten],
            not_restored=regeneration.not_restored, not_checked=regeneration.not_checked,
            upgraded_from=regeneration.upgraded_from, base_rebuilt=regeneration.base_rebuilt,
            merge_warning=regeneration.merge_warning or None)
        # The regenerated and merged files, as a generator call of the run trace
        # (file level: a merged file's lines are no longer the template's).
        regenerated = regeneration.written + regeneration.merged + [new for _, new in regeneration.moved]
        if regenerated:
            self._record_generator_output(generator_output_record(
                self.output_dir, self.output_dir, regenerated, {}, generator, started))

    def _generate_new_screens(self) -> None:
        """Generate the pages of the screens the GUI model gained since the previous run (web app only)."""
        if self._seed_generator_used != "generate_web_app" or self.gui_model is None or self.domain_model is None:
            return
        if routed_frontend_framework(self._unsupported_stack) not in ("", "React"):
            logger.info("No screens generated: the user asked for them in %s", self._unsupported_stack)
            return
        started = time.time()
        delivered = (None if self._seed_output_files is None
                     else self._seed_output_files | self._seed_deleted_files)
        generated = None
        try:
            if delivered is not None:
                generated, reason = generate_web_app_frontend(self.domain_model, self.gui_model,
                                                              self.executor.app_name, self._generator_options)
            if generated is not None:
                # First: an untouched App.tsx then already holds the routes of the new pages.
                self._follow_screens(generated, delivered, started)
            screens, reason = (None, reason) if delivered is not None and generated is None else (
                generate_new_screens(self.output_dir, self.domain_model, self.gui_model, delivered,
                                     self.executor.app_name, generated))
        except Exception as exc:
            logger.warning("Generating the pages of new screens failed", exc_info=True)
            screens, reason = None, f"it failed: {type(exc).__name__}: {exc}"[:MAX_REASON_CHARS]
        if screens is None:
            logger.info("No new screen pages generated: %s", reason)
            self._trace.write(EVENT_REGENERATION, generator="generate_web_app", screens=[], skipped=reason)
            return
        self._screens = screens
        routed = ["web_app/frontend/src/App.tsx"] if screens.routed else []
        self._regenerated_files = sorted({*self._regenerated_files, *screens.written, *routed})
        self._left_to_agent = self._left_to_agent + screens.left_to_agent()
        self.executor.update_generator_files(screens.written, [])
        self._trace.write(EVENT_REGENERATION, generator="generate_web_app", screens=screens.pages,
                          components=screens.components, routed=screens.routed,
                          left_to_agent=screens.left_to_agent())
        self._record_generator_output(generator_output_record(
            self.output_dir, self.output_dir, screens.written + routed, {}, "generate_web_app", started))

    def _follow_screens(self, generated: dict[str, bytes], delivered: set[str], started: float) -> None:
        """Bring the screens the generator wrote up to the GUI and class model, where its output for
        them changed since the previous run recorded it (``follow_screens``), and record this run's.

        Not after a BESSER upgrade, nor for an app whose recipe has no such record: there a newer
        template, not the user's change, would be what differs, and the next run compares with this
        one. Where the screens could not be brought up, the previous record is kept instead, so a
        later run still sees the difference."""
        recorded = self._seed_screen_output
        now = {"besser_version": get_besser_version(), "files": screen_output(generated)}
        followed, reason = None, ""
        if recorded is None or recorded["besser_version"] != now["besser_version"]:
            self._screen_output = now
            reason = ("the previous run recorded no screens to compare with" if recorded is None
                      else "BESSER was upgraded since the previous run recorded the screens")
        elif self._regeneration is None and self._generated_files_change():
            # The new pages are written for the new backend and typed client.
            self._screen_output = recorded
            reason = "the class model or the sign-in changed and the generated files were not regenerated"
        else:
            try:
                followed, reason = follow_screens(self.output_dir, generated, recorded["files"], delivered)
                self._screen_output = now if followed is not None or reason == SAME_SCREENS else recorded
            except Exception as exc:
                logger.warning("Bringing the screens up to the models failed", exc_info=True)
                self._screen_output = recorded
                reason = f"it failed: {type(exc).__name__}: {exc}"[:MAX_REASON_CHARS]
        if self._regeneration is not None:
            self._regeneration.screens_followed = followed is not None
        if followed is None:
            logger.info("Screens not regenerated: %s", reason)
            self._trace.write(EVENT_REGENERATION, generator="generate_web_app", followed_screens=[], skipped=reason)
            return
        self._screens_followed = followed
        changed = [*followed.written, *followed.removed]
        self._regenerated_files = sorted({*self._regenerated_files, *changed})
        self._left_to_agent = self._left_to_agent + followed.left_to_agent()
        self.executor.update_generator_files(followed.written, followed.removed)
        # A replaced file holds the generator's text again.
        self._seed_llm_modified.difference_update(followed.written)
        self._trace.write(
            EVENT_REGENERATION, generator="generate_web_app", followed_screens=followed.replaced,
            added=followed.added, removed=followed.removed, kept_in_use=followed.kept_in_use,
            to_update=[u.path for u in followed.to_update], left_to_agent=followed.left_to_agent(),
            not_restored=followed.not_restored, not_checked=followed.not_checked)
        if followed.written:
            self._record_generator_output(generator_output_record(
                self.output_dir, self.output_dir, followed.written, {}, "generate_web_app", started))

    def _deleted_files(self) -> list[str]:
        """The recipe's ``deleted_files``: what this run and earlier ones deleted and the app does not
        have again. A later run then does not take a deleted page for a new screen's."""
        removed = {rel for rel in self.executor.shell_edits.added_or_removed()
                   if not os.path.lexists(os.path.join(self.output_dir, rel))}
        deleted = self._seed_deleted_files | _tool_deleted_paths(self.tool_calls_log) | removed
        return sorted(rel for rel in deleted if not os.path.lexists(os.path.join(self.output_dir, rel)))

    def _render_seed_history(self) -> str:
        """Format the seed recipe's session history for the inventory."""
        recipe_path = os.path.join(self.output_dir, ".besser_recipe.json")
        history = self._load_recipe_history(recipe_path)
        if not history:
            return ""
        recipe = load_recipe(self.output_dir)
        lines = ["\nPrevious work on this app (oldest first):", RECORD_NOT_INSTRUCTIONS]
        if len(history) > MAX_RUNS:
            lines.append(f"({len(history) - MAX_RUNS} earlier runs are not shown.)")
            history = history[-MAX_RUNS:]
        requests = recorded_requests(history, recipe)
        any_removed = False
        for i, (entry, request) in enumerate(zip(history, requests), 1):
            request = request or NO_REQUEST
            # The recipe can come from any repository: nothing of it reaches the prompt as it is.
            mode = entry.get("mode") if entry.get("mode") in ("create", "modify") else "run"
            files = entry.get("files_touched")
            files = [one_line(f) for f in files if isinstance(f, str)] if isinstance(files, list) else []
            file_note = ""
            if files:
                shown = ", ".join(files[:8])
                more = f" (+{len(files) - 8} more)" if len(files) > 8 else ""
                file_note = f" — touched: {shown}{more}"
            removed = entry.get("model_removed")
            removed = [one_line(name) for name in removed if isinstance(name, str)] if isinstance(removed, list) else []
            if removed:
                any_removed = True
                file_note += f" — removed or renamed in the model: {', '.join(removed[:8])}"
            lines.append(f"  {i}. [{mode}] \"{request}\"{file_note}")
        lines.append(
            "Those changes are in the code: keep them working unless the new request says otherwise."
            + (" What a run removed or renamed in the model is gone on purpose: do not bring it back."
               if any_removed else "")
        )
        notes = next_run_notes(recipe)
        if notes:
            lines.append(notes)
        return "\n".join(lines)

    def _seed_verified_tasks(self) -> frozenset[str]:
        """The texts of the previous run's checklist items a check verified, and of those it
        carried as verified by an earlier run. An item of the same text describes the same
        rule of an unchanged model, so an edit need not do it again."""
        recipe = load_recipe(self.output_dir)
        recipe = recipe if isinstance(recipe, dict) else {}
        carried = recipe.get("settled_checklist_items")
        return frozenset([task["text"] for task in recipe.get("tasks") or [] if isinstance(task, dict)
                          and isinstance(task.get("text"), str) and task.get("done") is True
                          and not task.get("dropped") and task.get("verification") == "verified"]
                         + [text for text in carried or [] if isinstance(text, str)])

    def _load_previous_verdicts(self) -> list[dict] | None:
        """The seed recipe's requirement verdicts on the seeded tree (see
        ``previous_run_verdicts``), and its request; None without a ledger or a recorded one.
        Best-effort: the recipe can come from a repository anyone edited."""
        recipe = load_recipe(self.output_dir)
        carried = recipe.get(CARRIED_REQUIREMENTS) if isinstance(recipe, dict) else None
        # Judged on the tree seeded here: not a cancelled edit's ledger, nor a repository's with commits since.
        self._previous_verdicts_on_seed = isinstance(recipe, dict) and not isinstance(carried, dict) and not (
            recipe.get(COMMITS_SINCE_RUN))
        recipe = carried if isinstance(carried, dict) else recipe  # a cancelled seed: the ledger before it
        recorded = recipe.get("requirements") if isinstance(recipe, dict) else None
        if not self.enable_requirements_ledger or not isinstance(recorded, list) or not recorded:
            return None
        try:
            verdicts = previous_run_verdicts(recorded, self.output_dir)
        except Exception:
            logger.warning("Seed recipe requirements unreadable; judging the whole request", exc_info=True)
            return None
        instructions = recipe.get("instructions")
        self._previous_instructions = instructions if isinstance(instructions, str) else None
        # A recipe written before the authority was recorded: its request is the authority.
        authority = recipe.get(SCOPE_AUTHORITY)
        self._previous_scope_authority = (authority if isinstance(authority, str) and authority.strip()
                                          else self._previous_instructions)
        return verdicts or None

    def _seed_generator_files_from_recipe(self) -> None:
        """Pre-load generator-file tags from a seeded run's recipe.

        ``modify()`` runs against ``output_dir`` copied from a previous
        run, and that copy KEEPS the previous ``.besser_recipe.json`` whose
        ``output_files`` entries are tagged ``source: generator|llm``. We
        replay the ``generator`` tags into
        ``self.executor._generator_files`` so the write-tool guardrail
        still protects deterministically-generated files, and
        ``_save_recipe`` re-tags them ``generator`` for the new run. Also
        records ``generator_used`` so the caller can frame the run.

        Best-effort: a missing / unreadable / malformed recipe just leaves
        every file tagged ``llm`` (harmless — the guardrail relaxes and the
        LLM can still edit anything).
        """
        recipe_path = os.path.join(self.output_dir, ".besser_recipe.json")
        if not os.path.isfile(recipe_path):
            return
        try:
            with open_plain(recipe_path, "r", root=self.output_dir, encoding="utf-8") as fh:
                recipe = json.load(fh)
        except Exception:
            logger.debug(
                "Seed recipe unreadable; treating all seeded files as llm",
                exc_info=True,
            )
            return
        if not isinstance(recipe, dict):
            return
        self._seed_generator_used = recipe.get("generator_used")
        self._take_recorded_options(recipe.get("generator_options"), self._seed_generator_used)
        recorded = recipe.get("screen_output")
        if (isinstance(recorded, dict) and isinstance(recorded.get("besser_version"), str)
                and isinstance(recorded.get("files"), dict)):
            # This run's own record too, until it brings the screens up to the models: a run that
            # does not must not lose it, or no later run could.
            self._screen_output = self._seed_screen_output = {"besser_version": recorded["besser_version"], "files": {
                rel: digest for rel, digest in recorded["files"].items()
                if is_plain_relpath(rel) and isinstance(digest, str)}}
        run = recipe.get("run")
        app_name = run.get("app_name") if isinstance(run, dict) else None
        name = app_name.get("name") if isinstance(app_name, dict) else None
        self._seed_app_name = name if isinstance(name, str) else ""
        self._seed_target = self.target = Target.from_payload(recipe.get("target"))
        self._seed_architecture = recorded_plan(recipe.get("architecture"))
        if isinstance(recipe.get("routed_stack"), str):
            self._routed, self._unsupported_stack = True, answer_text(recipe["routed_stack"])
        converted = (recipe.get("model") or {}).get("converted_rules")
        if isinstance(converted, list):
            self._seed_converted_rules = set(converted)
            self._seed_dropped_rules = [
                i for i in recipe.get("model_conversion_issues") or [] if is_dropped_by_model_change(i)]
        # Seed-issue forwarding: defects the seed run could not fix are
        # THIS run's opening tasks. Blockers only — warnings/style would
        # bloat the prompt with ruff noise and dilute the real debt. Not
        # forwarded either: unknowns (``unresolved_defects``), the model
        # contract (Phase 0 checks the current model) and the runtime gate's
        # verdict (it quotes findings forwarded on their own).
        try:
            recorded = [i for i in recipe.get("validation_issues", [])
                        if isinstance(i, dict) and isinstance(i.get("message"), str) and i["message"]]
            # A defect an earlier modify run found open since its previous version is still one.
            self._seed_recorded_issues = [i["message"].removeprefix(OPEN_SINCE_PREVIOUS) for i in recorded]
            seed_blockers = [
                ValidationIssue("blocker", i["message"].removeprefix(OPEN_SINCE_PREVIOUS))
                for i in recorded
                if i.get("severity") == "blocker" or i["message"].startswith(OPEN_SINCE_PREVIOUS)
            ]
            forwarded = [
                i for i in unresolved_defects(seed_blockers)
                if not i.message.startswith(("model contract:", self._RUNTIME_GATE_PREFIX))
            ]
            if len(forwarded) < len(seed_blockers):
                logger.info(
                    "Seed run: %d of %d blocker(s) not forwarded (unknowns, model contract, runtime gate)",
                    len(seed_blockers) - len(forwarded), len(seed_blockers))
            self._seed_unresolved_issues = [f"{_SEED_FORWARD_PREFIX}{i.message}" for i in forwarded]
        except Exception:
            logger.debug("Seed recipe validation_issues malformed", exc_info=True)
        try:
            self._seed_output_files = {
                entry["path"] for entry in recipe.get("output_files", [])
                if isinstance(entry, dict) and isinstance(entry.get("path"), str)}
            # A recipe written before ``deleted_files``: the seed run's own deletes.
            recorded = recipe.get("deleted_files")
            self._seed_deleted_files = _tool_deleted_paths(recipe.get("tool_calls")) | {
                path for path in (recorded if isinstance(recorded, list) else ()) if is_plain_relpath(path)}
            for entry in recipe.get("output_files", []):
                if (
                    isinstance(entry, dict)
                    and entry.get("source") == "generator"
                    and isinstance(entry.get("path"), str)
                ):
                    self.executor._generator_files.add(entry["path"])
                    # Edited by an earlier run: this run's tool calls alone would forget it.
                    if entry.get("llm_modified"):
                        self._seed_llm_modified.add(entry["path"])
        except Exception:
            logger.debug("Seed recipe output_files malformed", exc_info=True)

    def _route_modify_request(self) -> None:
        """Decide what this modify run changes with one forced ``choose_generator`` call.

        The answer says whether the request turns the app into another kind of
        software (a new target, built next to the existing project) and whether
        the newest message reports a failure (``_detect_fix_target``). A failed
        call keeps the seed's target and leaves the run ungated, with a warning.
        """
        seed = self._seed_target
        routing = None
        if self._can_route():
            with self._traced_llm_call("routing", step="Routing the request") as call:
                routing = self._select_generator_structured(self._modify_routing_prompt(seed), [], modify=True)
                call["outcome"] = "failed" if routing is None or routing.target is None else "ok"
        if routing is None or routing.target is None:
            logger.warning(
                "Modify run: the routing call failed; keeping the existing target (%s) "
                "and treating the request as a change, not a failure report",
                seed.description if seed else "none recorded")
            return
        self._modify_routing = routing
        # A feature is sometimes answered as a change: the same kind of app in the same stack is none.
        # "other" holds many kinds of software, so there the answer decides.
        stack = routing.unsupported_stack
        family = self._SCAFFOLD_FAMILIES.get(self._seed_generator_used or "")
        same_stack = stack.lower() in ("", self._unsupported_stack.lower()) or (
            not self._unsupported_stack and is_scaffold_stack(family, stack))
        changed = routing.changes_target and (
            routing.target.kind == OTHER
            or (seed is not None and seed.kind != routing.target.kind)
            or not same_stack)
        if changed and replaces_scaffold(family, stack):
            logger.info("Modify run: the app is rebuilt in %s; it is no longer %s output", stack, self._seed_generator_used)
            self._seed_generator_used, self._generator_options = None, {}
        elif same_stack and not self._unsupported_stack:
            routing = dataclasses.replace(routing, unsupported_stack="")
        if changed:
            # An imported project has no recorded target; the request still replaces its stack.
            self._previous_target = seed or dataclasses.replace(routing.target, description="project")
        elif routing.changes_target:
            logger.info("Modify run: a target change was answered for the same kind of app and stack; keeping both")
        if changed or (seed is None and not self._routed):
            self._record_routing(routing)
        elif seed is None:
            self._record_target(routing.target)

    def _modify_routing_prompt(self, seed: Target | None) -> str:
        instructions = self._instructions
        existing = (
            f"The existing app was built as: {seed.description or seed.kind} ({seed.kind}).\n"
            if seed is not None else "The existing app's target was not recorded.\n"
        )
        stack = self._unsupported_stack or scaffold_stack(self._SCAFFOLD_FAMILIES.get(self._seed_generator_used or ""))
        if stack:
            existing += f"Its stack: {stack}.\n"
        try:
            classes = sorted(c.name for c in self.domain_model.get_classes()) if self.domain_model else []
        except Exception:
            classes = []
        return (
            f"Conversation so far (context only): {user_request(instructions)}\n\n"
            f"Newest user message: {latest_user_message(instructions)}\n\n"
            f"{TARGET_RULES}\n{STACK_RULES}\n{MODIFY_RULES}\n\n"
            f"{existing}Model classes: {', '.join(classes) or 'none'}\n"
            "The generator is already settled: answer generator=NONE."
        )

    def _mark_rules_broken_by_model_change(self) -> None:
        """Mark rejected model rules whose element this model change removed or renamed.

        Needs the previous run's converted-rule fingerprints and full model (an
        older recipe's class names cannot show an attribute was removed);
        without either, every rejected rule keeps the normal recovery path.
        """
        change = getattr(self, "_model_change", None)
        converted = getattr(self, "_seed_converted_rules", None)
        if change is None or change.basis != FULL_MODEL or converted is None:
            return
        mark_rules_broken_by_model_change(
            getattr(self.domain_model, "conversion_issues", None), change,
            converted_before=converted, dropped_before=self._seed_dropped_rules,
        )

    def _detect_fix_target(self, instructions: str) -> None:
        """MODIFY-only: turn a reported failure into the run's success target.

        Sets ``self._fix_target`` and ``self._is_fix_run`` from the routing
        call's ``is_failure_report`` / ``reported_entity``. A feature request,
        or a failed routing call, leaves the run ungated. NEVER invoked from
        run()/resume(); from-scratch generation is untouched.
        """
        from besser.spec_driven_agent.planning.fix_target import parse_reported_target
        routing = self._modify_routing
        self._fix_target = (
            parse_reported_target(instructions, self.domain_model, routing.reported_entity)
            if routing is not None and routing.is_failure_report else None
        )
        self._is_fix_run = self._fix_target is not None
        if self._is_fix_run:
            logger.info(
                "Fix/modify run: reported target = %s (kind=%s, entities=%s)",
                self._fix_target.descriptor,
                self._fix_target.kind,
                ", ".join(self._fix_target.entities) or "none",
            )

    def _modify_checkpoint_state(self) -> dict | None:
        """What a resume needs to continue this run as a modify run; ``None`` for a create run."""
        if not self._modify_mode:
            return None
        change = getattr(self, "_model_change", None)
        converted = getattr(self, "_seed_converted_rules", None)
        return {
            "seed_generator_used": self._seed_generator_used,
            "seed_app_name": self._seed_app_name,
            "screen_output": self._screen_output,
            "seed_target": self._seed_target.to_dict() if self._seed_target else None,
            "seed_architecture": self._seed_architecture,
            "seed_llm_modified": sorted(self._seed_llm_modified),
            # What the seed's recipe says was deleted on request: the run's own recipe repeats it.
            "seed_deleted_files": sorted(self._seed_deleted_files),
            # A workflow the request made obsolete stays retired: replayed again, it would be a regression.
            "retired_api_scenarios": self._retired_api_scenarios,
            # The agent may have moved one out before the resume looks for them.
            "inherited_folders": list(self._inherited_folders),
            # The seed recipe's findings. The run's own recipe may replace it before a resume.
            "seed_unresolved_issues": self._seed_unresolved_issues,
            "seed_baseline": self._seed_baseline,
            "seed_converted_rules": sorted(converted) if converted is not None else None,
            "seed_dropped_rules": getattr(self, "_seed_dropped_rules", []),
            "fix_target": dataclasses.asdict(self._fix_target) if self._fix_target else None,
            "previous_target": self._previous_target.to_dict() if self._previous_target else None,
            "model_change": (
                {**change.to_dict(), "base": change.base, "new": change.new} if change else None),
            # Model sync is an LLM call: its result is replayed, not asked again.
            "model_sync_deltas": self._model_sync_deltas,
            # A resume has no stored model to read them from: regeneration replaced the store.
            "kept_deltas": getattr(self, "_kept_deltas", None),
            "updated_project_export": self._updated_project_export,
            "model_sync_error": self._model_sync_error,
            "model_sync": self._model_sync,
            "seed_source_hashes": self._seed_source_hashes,
            "seed_control_failures": self._seed_control_failures,
            "regenerated_files": self._regenerated_files,
            "left_to_agent": self._left_to_agent,
            "sign_in_removed": self._sign_in_removed,
            "previous_verdicts": self._previous_verdicts,
            "previous_verdicts_on_seed": self._previous_verdicts_on_seed,
            "previous_instructions": self._previous_instructions,
            "previous_scope_authority": self._previous_scope_authority,
            "previous_ids": sorted(self._previous_ids),
            "follow_up_continues": self._follow_up_continues,
            "replaced_ids": sorted(self._replaced_ids),
        }

    def _restore_modify_state(self, state: dict) -> None:
        """Continue a checkpointed modify run as one (the inverse of ``_modify_checkpoint_state``)."""
        from besser.spec_driven_agent.planning.fix_target import ReportedTarget
        self._modify_mode = True
        self.executor.enable_modify_guard()
        self._seed_generator_used = state.get("seed_generator_used")
        name = state.get("seed_app_name")
        self._seed_app_name = name if isinstance(name, str) else ""
        recorded = state.get("screen_output")
        self._screen_output = recorded if isinstance(recorded, dict) else None
        self._seed_target = Target.from_payload(state.get("seed_target"))
        self._seed_architecture = recorded_plan(state.get("seed_architecture"))
        self._seed_llm_modified.update(
            p for p in state.get("seed_llm_modified") or [] if isinstance(p, str))
        self._seed_deleted_files = {p for p in state.get("seed_deleted_files") or [] if is_plain_relpath(p)}
        self._retired_api_scenarios = [
            entry for entry in state.get("retired_api_scenarios") or []
            if isinstance(entry, dict) and isinstance(entry.get("scenario_id"), str)]
        if isinstance(inherited := state.get("inherited_folders"), list):
            self._set_inherited_folders(tuple(folder for folder in inherited if is_plain_relpath(folder)))
        fix_target = state.get("fix_target")
        self._fix_target = (
            ReportedTarget(**{**fix_target, "entities": tuple(fix_target.get("entities") or ()),
                              "stated": tuple(fix_target.get("stated") or ())})
            if isinstance(fix_target, dict) else None)
        self._is_fix_run = self._fix_target is not None
        self._previous_target = Target.from_payload(state.get("previous_target"))
        self._model_change = model_change_from_dict(state.get("model_change"))
        self._seed_unresolved_issues = [
            i for i in state.get("seed_unresolved_issues") or [] if isinstance(i, str)]
        baseline = state.get("seed_baseline")
        self._seed_baseline = [i for i in baseline if isinstance(i, str)] if isinstance(baseline, list) else None
        # Still the seed's file: a run writes its own when it saves its recipe.
        self._seed_workflows = load_workflows(self.output_dir)
        converted = state.get("seed_converted_rules")
        self._seed_converted_rules = set(converted) if isinstance(converted, list) else None
        self._seed_dropped_rules = [
            i for i in state.get("seed_dropped_rules") or [] if isinstance(i, dict)]
        self._mark_rules_broken_by_model_change()
        kept = state.get("kept_deltas")
        if isinstance(kept, dict) and any(kept.values()) and self.domain_model is not None:
            self._kept_deltas = kept  # before the sync's, which may extend a kept class
            self._apply_model_deltas(kept)
        deltas = state.get("model_sync_deltas")
        if isinstance(state.get("model_sync_classes"), list):  # an older checkpoint: classes only
            deltas = {"new_classes": state["model_sync_classes"]}
        if isinstance(deltas, dict) and any(deltas.values()) and self.domain_model is not None:
            self._model_sync_deltas = deltas
            self._apply_model_deltas(deltas)
        export = state.get("updated_project_export")
        self._updated_project_export = export if isinstance(export, dict) else None
        self._model_sync_error = state.get("model_sync_error")
        sync = state.get("model_sync")
        if isinstance(sync, dict):
            self._model_sync = sync
        hashes = state.get("seed_source_hashes")
        self._seed_source_hashes = hashes if isinstance(hashes, dict) else None
        control = state.get("seed_control_failures")
        self._seed_control_failures = {
            key: value for key, value in control.items()
            if isinstance(key, str) and isinstance(value, dict) and type(value.get("index")) is int
            and isinstance(value.get("failures"), list)} if isinstance(control, dict) else {}
        self._regenerated_files = [
            p for p in state.get("regenerated_files") or [] if isinstance(p, str)]
        self._left_to_agent = [
            e for e in state.get("left_to_agent") or [] if isinstance(e, dict)
            and isinstance(e.get("path"), str) and isinstance(e.get("reason"), str)]
        self._sign_in_removed = state.get("sign_in_removed") is True
        verdicts = state.get("previous_verdicts")
        self._previous_verdicts = verdicts if isinstance(verdicts, list) and verdicts else None
        self._previous_verdicts_on_seed = state.get("previous_verdicts_on_seed") is True
        previous = state.get("previous_instructions")
        self._previous_instructions = previous if isinstance(previous, str) else None
        authority = state.get("previous_scope_authority")  # absent from an older checkpoint
        self._previous_scope_authority = authority if isinstance(authority, str) else self._previous_instructions
        self._previous_ids = {rid for rid in state.get("previous_ids") or [] if type(rid) is int}
        self._follow_up_continues = state.get("follow_up_continues") is True
        self._replaced_ids = {rid for rid in state.get("replaced_ids") or [] if type(rid) is int}

    def _acceptance_seed_issues(self) -> list[str]:
        """Acceptance-matrix findings on the current (seed) workspace."""
        try:
            from besser.spec_driven_agent.validation.acceptance import (
                build_acceptance_matrix,
                matrix_issues,
            )
            matrix = build_acceptance_matrix(self.output_dir, self.domain_model,
                                             gui_model=self.gui_model)
            return matrix_issues(matrix)
        except Exception:
            logger.debug("Seed acceptance computation failed", exc_info=True)
            return []

    def _fix_run_scoped_issues(self) -> list[str]:
        """Explicit Phase-2 fix instructions derived from the reported target.

        Always leads with a headline naming the reported failure (so the
        LLM knows the success criterion even when nothing structural
        matched), then appends the tool's OWN structural findings on the
        SEED workspace that match the target (acceptance matrix +
        data-contract lint). Empty on a non-fix run and on run().
        """
        if not self._is_fix_run or self._fix_target is None:
            return []
        from besser.spec_driven_agent.planning.fix_target import finding_matches_target

        issues: list[str] = [
            "The user reported this failure and it must be resolved in this "
            f"run: {self._fix_target.descriptor}. Reproduce the cause, fix "
            "it, and confirm the reported request/flow now succeeds; do not "
            "end the run while it is unresolved."
        ]
        raw = list(self._acceptance_seed_issues()) + list(
            self._collect_data_contract_issues()
        )
        for finding in raw:
            if finding_matches_target(finding, self._fix_target):
                issues.append(
                    "Concrete defect behind the reported failure — "
                    f"{finding}. Repair this so the reported request succeeds."
                )
        return issues

    def _promote_fix_target_findings(
        self, issues: list[ValidationIssue],
    ) -> list[ValidationIssue]:
        """Promote target-matching findings from warning to blocker.

        Scoped to a fix run only; a no-op otherwise (so from-scratch
        Phase 3 classification is identical). A promoted finding is
        rewritten with a stable prefix + the target descriptor so it reads
        honestly in the recipe and the end-of-run gate can identify it.
        Then, on any modify run, the previous version's defects are
        labelled (``_label_seed_findings``).
        """
        if not self._is_fix_run or self._fix_target is None:
            return self._label_seed_findings(issues)
        from besser.spec_driven_agent.planning.fix_target import finding_matches_target

        earlier = self._earlier_requirement_findings()
        # Only what the report itself names ties a finding to it, not the routing call's guess.
        stated = dataclasses.replace(self._fix_target, entities=self._fix_target.stated)
        promoted: list[ValidationIssue] = []
        for issue in issues:
            # A refusal the probe observed is corroborated when it matches what the user reported.
            if (
                issue.severity != "blocker"
                and issue.message not in earlier
                and not issue.message.startswith(_NEVER_PROMOTED)
                and finding_matches_target(issue.message, stated)
            ):
                promoted.append(ValidationIssue(
                    "blocker",
                    f"{self._FIX_TARGET_PREFIX}{issue.message} "
                    f"(matches the reported failure: {self._fix_target.descriptor})",
                ))
            else:
                promoted.append(issue)
        return self._label_seed_findings(promoted)

    def _earlier_requirement_findings(self) -> frozenset[str]:
        """The ledger's findings on requirements of earlier runs: they judge those requests and
        name their entities, so they say nothing about the failure reported now."""
        return frozenset(message for verdict in self._requirement_verdicts if verdict["id"] in self._previous_ids
                         for message in ledger_issues([verdict]))

    def _evaluate_fix_target_gate(self) -> None:
        """Decide whether the reported failure is plausibly addressed.

        Sets ``_fix_target_resolved`` / ``_fix_target_message`` from the
        FINAL Phase-3 issue list. A blocker that matches the target (either
        one we promoted or a pre-existing data-contract blocker about the
        same entity) means the run must NOT claim a clean success. With no
        such finding it is ``True`` only when a check exercised the target on
        the delivered tree (``_fix_target_exercised``), else ``None``.

        A soft target (no entities we could ground) is left as ``None`` —
        we neither confirm nor deny a specific defect, rather than
        over-claiming either way.
        """
        if not self._is_fix_run or self._fix_target is None:
            return
        if self._fix_target.is_soft:
            self._fix_target_resolved = None
            logger.info(
                "Fix run: soft target %s — no structural signal to verify",
                self._fix_target.descriptor,
            )
            return
        from besser.spec_driven_agent.planning.fix_target import finding_matches_target

        earlier = self._earlier_requirement_findings()
        # A not-confirmed observation that matches the report is the failure persisting too.
        unresolved = [
            i for i in self._validation_issues
            if (is_completion_issue(i) or (is_not_confirmed(i) and not i.message.startswith(_NEVER_PROMOTED)))
            and i.message not in earlier
            and (
                i.message.startswith(self._FIX_TARGET_PREFIX)
                or finding_matches_target(i.message, self._fix_target)
            )
        ]
        if unresolved:
            self._fix_target_resolved = False
            detail = unresolved[0].message
            if detail.startswith(self._FIX_TARGET_PREFIX):
                detail = detail[len(self._FIX_TARGET_PREFIX):]
            self._fix_target_message = (
                "I changed the app, but could not confirm the reported "
                f"failure is fixed ({self._fix_target.descriptor}). "
                f"Outstanding issue: {user_sentence(detail)}"
            )
            logger.warning(
                "Fix run: reported target NOT confirmed fixed — %s",
                self._fix_target.descriptor,
            )
        else:
            # No finding left is not evidence: resolved only when a check exercised the target.
            self._fix_target_evidence = self._fix_target_exercised()
            self._fix_target_resolved = True if self._fix_target_evidence else None
            logger.info(
                "Fix run: no finding matches the reported target %s; %s",
                self._fix_target.descriptor,
                self._fix_target_evidence or "no check exercised it on the delivered tree",
            )
        self._trace.write(
            EVENT_PHASE_EXIT,
            phase="fix_target_gate",
            resolved=self._fix_target_resolved,
            target=self._fix_target.descriptor,
            evidence=self._fix_target_evidence,
        )

    def _fix_target_exercised(self) -> str | None:
        """The check that created a record of a target entity on the delivered tree, or None:
        the boot-and-create probe, or a ``test_api`` workflow that created and read back a
        record on the probe's route for it."""
        from besser.spec_driven_agent.planning.mutation_inventory import route_serves
        from besser.spec_driven_agent.validation.api_probe import confirmed_create_paths

        revision = self._workspace_revision()
        facts = getattr(self, "_runtime_probe_facts", None)
        routes = []
        for backend in (facts[1] if facts and facts[0] == revision else None) or []:
            for name, entry in (backend.get("entities") or {}).items():
                if name not in self._fix_target.entities:
                    continue
                if entry.get("verdict") == "created":
                    return f"the boot-and-create probe created {name} on the delivered tree"
                if entry.get("verdict") == "registered":
                    return f"the boot-and-create probe signed up as a {name} on the delivered tree"
                routes.append((backend.get("backend"), entry.get("path"), name))
        for record in self._api_scenarios.values():
            report = record["report"]
            if record["revision"] != revision:
                continue
            for path in confirmed_create_paths(report):
                for backend, route, name in routes:
                    if backend == report.get("backend") and isinstance(route, str) and route_serves(route, path):
                        return (f"test_api workflow {record.get('scenario_id')} created {name} "
                                "on the delivered tree")
        return None

    def _leave_out(self, element, reason: str) -> None:
        """Leave a proposed element out of model sync: a warning in the server log and an entry of
        ``model_sync.left_out`` (``_apply_model_deltas`` starts the list)."""
        element = str(element)[:_LEFT_OUT_CHARS]
        logger.warning("modify: model sync left out %s: %s", element, reason)
        left_out = getattr(self, "_model_sync_left_out", None)
        if left_out is not None:
            left_out.append({"element": element, "reason": reason})

    def _refuses_model_name(self, name, owner: str = "") -> bool:
        """Whether model sync leaves out ``name``, the LLM's name for a new class (no ``owner``) or a new
        attribute or literal of ``owner`` (see ``model_names``)."""
        reason = model_name_refusal(name)
        if reason:
            self._leave_out(f"{owner}.{name}" if owner else name, reason)
        return reason is not None

    def _sync_attribute_type(self, type_name):
        """The type of an attribute model sync adds, typed ``type_name``: a primitive or an enumeration of
        the model. None for any other type (a class, ``list[str]``, ``Optional[str]``), never a ``str``."""
        from besser.BUML.metamodel.structural import Enumeration, PrimitiveDataType

        type_name = type_name if isinstance(type_name, str) else ""
        named = self.domain_model.get_type_by_name(type_name)
        if isinstance(named, Enumeration):
            return named
        primitive = self._PRIMITIVE_TYPE_ALIASES.get(type_name.strip().lower())
        return PrimitiveDataType(primitive) if primitive else None

    def _keep_elements_of_earlier_runs(self) -> None:
        """Keep in this run's model what earlier runs' model sync added and the request's model lacks.

        An editor user who did not load a run's synced model sends their own diagram again, while the
        stored generator output came from the synced one: regeneration read the synced classes,
        attributes and literals as deleted, stripped their routers from main_api.py, API.md and
        api_contract.json and reported the files edited for them as conflicts (CRM chain s34, i03). An
        element of the seed recipe's ``user_model`` that the request lacks is the user's deletion and
        stays deleted (``earlier_sync_elements``). Needs the stored model and a full ``user_model``: an
        older recipe does not tell the user's elements from model sync's. A model unrelated to the
        stored one (another app) keeps nothing. The kept elements reach the
        regeneration, the drift check, the push export and the model stored with the new output.
        """
        self._kept_from_earlier_runs: list[str] = []
        change = getattr(self, "_model_change", None)
        stored = self._previous_domain_model
        if (stored is None or self.domain_model is None or change is None or change.basis != FULL_MODEL
                or change.verdict == UNRELATED):  # another app's model starts over
            return
        kept = earlier_sync_elements(stored, self.domain_model, change.base, change.class_renames)
        if not any(kept.values()):
            return
        added = self._apply_model_deltas(kept)
        self._kept_from_earlier_runs = [name for names in added.values() for name in names]
        if not self._kept_from_earlier_runs:
            return
        self._kept_deltas = kept
        logger.info("modify: kept what earlier runs' model sync added and the request's model lacks: %s",
                    ", ".join(self._kept_from_earlier_runs))
        self._export_updated_model()

    def _export_updated_model(self) -> bool:
        """Re-serialise the (mutated) model into ``_updated_project_export``, from which the push writes
        ``buml/`` and the runner stores the model of the generator output; False when that fails (both
        fall back to the request's export)."""
        try:
            from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.class_diagram_converter import (
                class_buml_to_json,
            )

            updated_class_json = class_buml_to_json(self.domain_model)
            self._updated_project_export = self._build_updated_project_export(
                updated_class_json
            )
        except Exception:
            logger.warning(
                "modify: failed to serialise updated model; the push will "
                "fall back to the request's projectExport", exc_info=True,
            )
            self._updated_project_export = None
            return False
        return True

    def _derive_and_apply_model_deltas(self, instructions: str) -> None:
        """MODIFY-only: sync the domain model with the modification intent.

        Asks the orchestrator's LLM for genuinely-new domain entities
        implied by ``instructions`` (e.g. "add authentication" → a ``User``
        class), new enumerations, new attributes (optional or derived ones too), new literals, new
        binary associations and optionality changes of existing attributes (``_MODEL_SYNC_DELTAS``),
        applies them to ``self.domain_model`` IN PLACE, and
        re-serialises an updated project export onto
        ``self._updated_project_export`` so the GitHub push writes
        ``buml/diagrams.json`` + ``buml/*.py`` from the UPDATED model.

        Fully guarded — this is the load-bearing safety contract:
          * Skipped entirely when there is no class diagram to sync
            (``self.domain_model is None``) or the client is a test/mock
            double (same ``_client`` gate the generator selector uses), so
            unit tests driving the full ``modify()`` loop with a scripted
            client are unaffected.
          * Any failure (LLM error, malformed delta, serialisation error)
            is logged as a warning: ``modify()`` proceeds exactly as without
            it — no model change beyond what already applied, no crash. A
            failed LLM call is also kept in ``_model_sync_error`` for the
            trace and the recipe. An empty result is the common, expected
            case.

        NEVER invoked from ``run()`` / ``resume()`` / ``_run_phase1`` — the
        from-scratch path is untouched and byte-identical.
        """
        # Class-diagram only: nothing to sync without a domain model.
        if self.domain_model is None:
            self._model_sync = model_sync_record("not_applicable", "no_class_diagram")
            return
        # Skip mock/duck-typed clients that don't look like a real provider
        # (mirrors _select_generator_with_llm's gate). Keeps the full
        # modify() loop deterministic under a scripted test client.
        if not hasattr(self.client, "_client") or not self._client_supports_structured_chat():
            self._model_sync = model_sync_record("skipped", "client_unsupported")
            return

        try:
            with self._traced_llm_call("model_deltas", step="Syncing the model"):
                deltas = self._request_model_deltas(instructions)
        except Exception as exc:
            logger.warning(
                "modify: model-sync LLM call failed; proceeding without "
                "model sync: %s", exc, exc_info=True,
            )
            self._model_sync_error = model_sync_error_code(exc)
            self._model_sync = model_sync_record("failed", "llm_error", error_code=self._model_sync_error)
            return

        if deltas is None:
            logger.warning("modify: the model-sync answer called no tool; proceeding without model sync")
            self._model_sync = model_sync_record("failed", "no_answer")
            return
        existing = {c.name for c in self.domain_model.get_classes()}
        weakened = self._make_additions_optional(deltas, existing)
        added_names = self._apply_model_deltas(deltas)
        left_out = {"left_out": self._model_sync_left_out} if self._model_sync_left_out else {}
        if made_optional := self._made_optional(added_names, weakened):
            left_out["made_optional"] = made_optional
        if without_value := self._required_of_existing_records(added_names, existing):
            left_out["without_value"] = without_value
        if not any(added_names.values()):
            self._model_sync = model_sync_record(
                "empty", "all_left_out" if left_out else "no_new_elements", **left_out)
            return
        self._model_sync_deltas = deltas
        self._model_sync = model_sync_record("synced", None, added_names, **left_out)

        logger.info("modify: model-sync added %s", "; ".join(
            f"{key}: {', '.join(names)}" for key, names in added_names.items() if names))

        # Re-serialise the (now-mutated) model and slot it into the run's
        # original project export for the push path. A failure here still
        # leaves the domain-model mutation in place (it already improved
        # Phase 2's inventory) — only the push export falls back.
        if not self._export_updated_model():
            self._model_sync = model_sync_record("failed", "serialise_failed", added_names, **left_out)

    @staticmethod
    def _make_additions_optional(deltas: dict, existing: set[str]) -> set[tuple[str, str]]:
        """Make what the answer adds to a class the model holds optional, in place, unless it says the user
        wants it in every record (``required_by_user``). Returns the (class, name) of each addition it changed.

        The records that exist have no value for it, so an app that requires it cannot start on their
        database. Two runs of "add a due date and a list of overdue loans" (25 December 2026) answered
        ``Loan.dueDate`` without ``optional``, and it became required. A derived attribute is left as it is: the
        generated column holds a zero or nothing until the server computes it."""
        weakened = set()
        for spec in deltas.get("new_attributes") or []:
            if (isinstance(spec, dict) and spec.get("class") in existing and spec.get("derived") is not True
                    and spec.get("optional", False) is False and spec.get("required_by_user") is not True):
                spec["optional"] = True
                weakened.add((spec["class"], str(spec.get("name"))))
        for spec in deltas.get("new_associations") or []:
            ends = spec.get("ends") if isinstance(spec, dict) else None
            for end in ends if isinstance(ends, list) else []:
                if (isinstance(end, dict) and end.get("class") in existing
                        and end.get("required_by_user") is not True
                        and (multiplicity := _multiplicity(end.get("multiplicity"))) and multiplicity.min >= 1):
                    end["multiplicity"] = "0.." + multiplicity_label(multiplicity).rpartition("..")[2]
                    weakened.add((end["class"], str(end.get("name"))))
        return weakened

    def _made_optional(self, added: dict[str, list[str]], weakened: set[tuple[str, str]]) -> list[str]:
        """The names (``Class.attribute``, ``Class.end``) of the additions that ``_make_additions_optional`` changed and
        model sync applied (``added``, its names)."""
        associations = {a.name: a for a in self.domain_model.associations}
        ends = [f"{holder}.{end.name}" for name in added["added_associations"]
                for holder, end in association_ends(associations[name])]
        names = {f"{owner}.{name}" for owner, name in weakened}
        return [name for name in [*added["added_attributes"], *ends] if name in names]

    def _required_of_existing_records(self, added: dict[str, list[str]], existing: set[str]) -> list[str]:
        """What model sync (``added``, its names) made every record of the ``existing`` classes need."""
        names = [name.removesuffix(": required") for name in added["changed_optionality"]
                 if name.endswith(": required")]
        for name in added["added_attributes"]:
            owner, _, attribute = name.partition(".")
            found = next(a for a in self.domain_model.get_class_by_name(owner).attributes if a.name == attribute)
            if owner in existing and not found.is_optional and not found.is_derived:
                names.append(name)
        associations = {a.name: a for a in self.domain_model.associations}
        return names + [f"{holder}.{end.name}" for name in added["added_associations"]
                        for holder, end in association_ends(associations[name])
                        if holder in existing and end.multiplicity.min >= 1]

    def _request_model_deltas(self, instructions: str) -> dict | None:
        """Structured LLM call returning the model elements the edit adds or changes.

        Uses the same forced-tool structured-prediction infra as
        ``_select_generator_structured``. Returns each list of ``_MODEL_SYNC_DELTAS`` (possibly empty):
        ``new_enumerations`` ``[{"name", "literals": [str]}]``, ``new_classes`` ``[{"name", "attributes":
        [attribute]}]``, ``new_attributes`` ``[{"class", **attribute, "required_by_user"?}]`` (an attribute:
        ``{"name", "type", "optional"?, "derived"?}``), ``new_literals`` ``[{"enumeration", "literals": [str]}]``,
        ``new_associations`` ``[{"ends": [{"class", "name", "multiplicity", "navigable"?, "required_by_user"?}]
        * 2}]`` and ``optionality_changes`` ``[{"class", "name", "optional"}]``; or None when the answer called no
        tool.
        """
        string, boolean = {"type": "string"}, {"type": "boolean"}
        names = {"type": "array", "items": string}
        attribute = {
            "type": "object",
            "properties": {"name": string, "type": string, "optional": boolean, "derived": boolean},
            "required": ["name", "type"],
        }
        end = {"type": "object",
               "properties": {"class": string, "name": string, "multiplicity": string, "navigable": boolean,
                              "required_by_user": boolean},
               "required": ["class", "name", "multiplicity"]}
        delta_tool = {
            "name": "derive_model_deltas",
            "description": (
                "Report the elements the underlying data MODEL should gain, and the existing attributes "
                "whose optionality changes, because of a modification request."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "new_enumerations": {
                        "type": "array",
                        "description": "NEW enumerations, each with all its literals.",
                        "items": {"type": "object", "properties": {"name": string, "literals": names},
                                  "required": ["name", "literals"]},
                    },
                    "new_classes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": string,
                                "attributes": {"type": "array", "items": attribute},
                            },
                            "required": ["name"],
                        },
                    },
                    "new_attributes": {
                        "type": "array",
                        "description": "New attributes of EXISTING classes.",
                        "items": {**attribute, "properties": {"class": string, **attribute["properties"],
                                                              "required_by_user": boolean},
                                  "required": ["class", "name", "type"]},
                    },
                    "new_literals": {
                        "type": "array",
                        "description": "New values of EXISTING enumerations.",
                        "items": {
                            "type": "object",
                            "properties": {"enumeration": string, "literals": names},
                            "required": ["enumeration", "literals"],
                        },
                    },
                    "new_associations": {
                        "type": "array",
                        "description": "New links between two classes, each with exactly two ends.",
                        "items": {"type": "object", "properties": {"ends": {"type": "array", "items": end}},
                                  "required": ["ends"]},
                    },
                    "optionality_changes": {
                        "type": "array",
                        "description": "EXISTING attributes that become optional (true) or required (false).",
                        "items": {"type": "object",
                                  "properties": {"class": string, "name": string, "optional": boolean},
                                  "required": ["class", "name", "optional"]},
                    },
                },
                "required": list(_MODEL_SYNC_DELTAS),
            },
        }
        prompt = (
            "An existing app is being MODIFIED. The change is the user's newest message:\n\n"
            f"'{latest_user_message(instructions)}'\n\n"
            f"The conversation so far (context only):\n\n{user_request(instructions)}\n\n"
            f"The app's current domain model:\n{self._model_sync_outline()}\n\n"
            "Report ONLY what the MODEL must gain or change because of this change. The model above is what "
            "the app already holds: a concept it holds as a class, an attribute or an enumeration is "
            "NOT new, whatever name the request gives it; extend it below or leave it out.\n"
            "- new_enumerations: NEW fixed sets of named values, each with every literal the conversation "
            "names (a priority that is LOW, MEDIUM or HIGH). An enumeration the model holds gets "
            "new_literals instead.\n"
            "- new_classes: genuinely NEW domain entities the conversation names. Do NOT repeat "
            "classes that already exist, and a fixed set of named values is an enumeration's "
            "literals, never a class. Their attributes are written as in new_attributes.\n"
            "- new_attributes: new attributes of EXISTING classes. type is one of str, int, "
            "float, bool, date, datetime, time, or the name of an enumeration of the model or of "
            "new_enumerations; leave out a field of any other type (a link to a class is an association). "
            "Set optional true when the conversation says a record may lack the value; set derived true "
            "when the server computes it and clients never send it. The records that exist have no value for "
            "a new attribute, so it becomes optional, unless required_by_user is true: set that only when "
            "the user says every record must have it.\n"
            "- new_literals: new values of EXISTING enumerations, only values the conversation "
            "names; never invent one to reach a count.\n"
            "- new_associations: new links between two classes of the model or of new_classes, each with "
            "exactly two ends. An end {class, name, multiplicity} says that each object of class reaches "
            "the class of the other end through name, and how many of them: 1, 0..1, 0..* or 1..*. "
            "\"a deal line belongs to exactly one deal (lineDeal); a deal has many lines\" is the ends "
            "{DealLine, lineDeal, 1} and {Deal, lines, 0..*}. Set navigable false on an end only when "
            "the conversation says that class must not reach the other. An end of 1 or 1..* on an EXISTING "
            "class becomes 0..1 or 0..*, unless its required_by_user is true: set that only when the user "
            "says every record of that class must have the link.\n"
            "- optionality_changes: EXISTING attributes that become optional (optional true) or required "
            "(optional false). Only optionality: a type change, a rename or a removal is not yours, leave "
            "it out.\n"
            "Every name must be one the conversation uses (a class, an attribute, an enumeration, a "
            "literal, an association end); never invent one. Only where it gives none: name a new "
            "enumeration after its class and attribute (DealPriority for Deal.priority), and an end after "
            "the word the conversation uses for it (\"a deal has many lines\": lines). Model sync only adds "
            "and changes "
            "optionality: never remove or rename an element, and never repeat one the model holds.\n"
            "Leave every list EMPTY if the change is purely code-level (styling, "
            "responsiveness, routing, copy, config, performance, a rule or a computation) or asks for "
            "what the model already holds. Empty lists are the common, expected answer."
        )
        planning_model = getattr(self._step_client("model_deltas"), "planning_model", None)
        # The user's key may not reach the planning model: retry on the
        # primary, as the generator selection does.
        for model_override in dict.fromkeys([planning_model, None]):
            try:
                response = self._model_deltas_call(prompt, delta_tool, model_override)
                break
            except Exception as exc:
                if model_override is None:
                    raise
                logger.warning(
                    "modify: model-sync call on planning model %s failed (%s); "
                    "retrying on the primary model", model_override, exc,
                )
        for block in response.get("content", []):
            block_type = getattr(block, "type", None) or (
                block.get("type") if isinstance(block, dict) else None
            )
            if block_type != "tool_use":
                continue
            payload = getattr(block, "input", None) or (
                block.get("input") if isinstance(block, dict) else None
            )
            payload = payload if isinstance(payload, dict) else {}
            if any(isinstance(payload.get(key), list) for key in _MODEL_SYNC_DELTAS):
                return {key: _with_booleans(payload[key]) if isinstance(payload.get(key), list) else []
                        for key in _MODEL_SYNC_DELTAS}
        return None

    def _model_sync_outline(self) -> str:
        """The class model as the model-sync prompt lists it: each class with its typed attributes
        (so an attribute holding an enumeration is visible) and their optional and derived flags, each
        enumeration with its literals, each association with its ends (``Holder.end [multiplicity]``)."""
        def attribute(a) -> str:
            flags = [flag for flag, on in (("optional", a.is_optional), ("derived", a.is_derived)) if on]
            return f"{a.name}: {a.type.name}" + (f" ({', '.join(flags)})" if flags else "")

        classes = sorted(self.domain_model.get_classes(), key=lambda c: c.name)
        enumerations = sorted(self.domain_model.get_enumerations(), key=lambda e: e.name)
        lines = [f"- class {c.name}: "
                 + (', '.join(sorted(attribute(a) for a in c.attributes)) or '(no attributes)')
                 for c in classes]
        lines += [f"- enumeration {e.name}: {', '.join(sorted(lit.name for lit in e.literals))}"
                  for e in enumerations]
        lines += [f"- association {link}" for link in association_lines(self.domain_model)]
        return "\n".join(lines) or "(no classes)"

    def _model_deltas_call(self, prompt: str, tool: dict, model_override: str | None) -> dict:
        """The model-sync call, forcing ``tool``; asked again with ``tool_choice`` auto when the
        endpoint refuses a forced tool."""
        call = dict(
            system=("You extract the domain-model elements a code modification "
                    "adds. Call derive_model_deltas with your answer."),
            messages=[{"role": "user", "content": prompt}],
            tools=[tool],
            model_override=model_override,
        )
        try:
            return self.client.chat(**call, force_tool=tool["name"])
        except Exception as exc:
            if not _rejects_forced_tool(exc):
                raise
            logger.warning("modify: the model-sync call was refused a forced tool; asking again with "
                           "tool_choice auto")
            return self.client.chat(**call)

    def _attribute_flags(self, spec: dict, element: str) -> dict | None:
        """``is_optional`` and ``is_derived`` of an attribute model sync adds, from the answer's
        ``optional`` and ``derived`` (False when absent); None, and ``element`` left out, when either is
        not a boolean."""
        flags = {}
        for key, flag in (("optional", "is_optional"), ("derived", "is_derived")):
            value = spec.get(key, False)
            if not isinstance(value, bool):
                self._leave_out(element, f"its {key} flag is not true or false")
                return None
            flags[flag] = value
        return flags

    def _new_property(self, owner: str, spec: dict):
        """The ``Property`` of an attribute model sync adds to ``owner`` (``{"name", "type", "optional"?,
        "derived"?}``), or None when it leaves it out: a name ``model_names`` refuses, a type
        ``_sync_attribute_type`` cannot hold or a flag that is no boolean."""
        from besser.BUML.metamodel.structural import Property

        name = spec.get("name")
        if self._refuses_model_name(name, owner):
            return None
        prop_type = self._sync_attribute_type(spec.get("type"))
        if prop_type is None:
            self._leave_out(f"{owner}.{name}", _type_not_held(spec.get("type")))
            return None
        flags = self._attribute_flags(spec, f"{owner}.{name}")
        return None if flags is None else Property(name=name, type=prop_type, **flags)

    def _apply_new_enumerations(self, specs: list) -> list[str]:
        """Add each ``{"name", "literals"}`` as a new enumeration, its literals in the answer's order;
        the name of each added. One whose name ``model_names`` refuses or a type of the model already has
        (ignoring case), or with no literals, is left out (``_leave_out``), and so is the whole
        enumeration when one literal is refused or repeats another ignoring case (part of a set of
        values is a wrong set). The literal order is kept as the editor keeps it (``_ordered_literals``),
        so the export lists the literals as the generators do (by creation)."""
        from besser.BUML.metamodel.structural import Enumeration, EnumerationLiteral

        added = []
        for spec in specs:
            if not isinstance(spec, dict):
                continue
            name, literals = spec.get("name"), spec.get("literals")
            if self._refuses_model_name(name):
                continue
            if name.lower() in {t.name.lower() for t in self.domain_model.types}:
                self._leave_out(name, "the model already has a type of that name")
                continue
            if not isinstance(literals, list) or not literals:
                self._leave_out(name, "it has no literals")
                continue
            reasons = [(literal, model_name_refusal(literal)) for literal in literals]
            refused = next(((literal, reason) for literal, reason in reasons if reason), None)
            if refused is not None:
                self._leave_out(name, f"its literal {str(refused[0])[:_LEFT_OUT_TYPE_CHARS]!r} is {refused[1]}")
                continue
            repeated = next((b for i, b in enumerate(literals) if b.lower() in {a.lower() for a in literals[:i]}),
                            None)
            if repeated is not None:
                self._leave_out(name, f"its literal {repeated!r} repeats another")
                continue
            try:
                enumeration = Enumeration(name=name)
                ordered = [EnumerationLiteral(name=literal) for literal in literals]
                for literal in ordered:
                    enumeration.add_literal(literal)
                enumeration._ordered_literals = ordered
                self.domain_model.add_type(enumeration)
            except Exception:
                logger.debug("modify: skipped invalid enumeration %r", name, exc_info=True)
                self._leave_out(name, _METAMODEL_REFUSED)
                continue
            added.append(name)
        return added

    def _apply_new_classes(self, new_classes: list[dict]) -> int:
        """Apply ``new_classes`` to ``self.domain_model`` in place.

        Returns the number of classes actually added. Duplicates (name
        collides with an existing type, ignoring case: the generated app
        names tables, routes and files by the lower-cased name) and names
        ``model_names`` refuses are left out (``_leave_out``), as is an attribute ``_new_property``
        refuses; the model set setter also raises on duplicates, which the per-class try/except absorbs.
        """
        from besser.BUML.metamodel.structural import Class

        # Existing type names (classes + enums + primitives), lower-cased.
        existing_type_names = {t.name.lower() for t in self.domain_model.types}
        added = 0
        for spec in new_classes:
            if not isinstance(spec, dict):
                continue
            name = spec.get("name")
            if self._refuses_model_name(name):
                continue
            if name.lower() in existing_type_names:
                self._leave_out(name, "the model already has a type of that name")
                continue
            try:
                new_cls = Class(name=name)
                for attr in spec.get("attributes") or []:
                    if not isinstance(attr, dict):
                        continue
                    prop = self._new_property(name, attr)
                    if prop is None:
                        continue
                    try:
                        new_cls.add_attribute(prop)
                    except Exception:
                        # Duplicate attribute name, etc. — skip that attr.
                        self._leave_out(f"{name}.{attr.get('name')}", _METAMODEL_REFUSED)
                        continue
                self.domain_model.add_type(new_cls)
            except Exception:
                logger.debug(
                    "modify: skipped invalid model delta %r", name, exc_info=True,
                )
                self._leave_out(name, _METAMODEL_REFUSED)
                continue
            existing_type_names.add(name.lower())
            added += 1
        return added

    def _apply_model_deltas(self, deltas: dict) -> dict[str, list[str]]:
        """Apply a model-sync answer to ``self.domain_model`` in place; the names added or changed, by the
        recipe key of ``model_sync``. Enumerations go first, so an attribute may be typed by one, and
        classes before attributes and associations, which may name them. What it leaves out is in
        ``self._model_sync_left_out``."""
        self._model_sync_left_out: list[dict] = []
        before = {c.name for c in self.domain_model.get_classes()}
        enumerations = self._apply_new_enumerations(deltas.get("new_enumerations") or [])
        self._apply_new_classes(deltas.get("new_classes") or [])
        return {
            "added_enumerations": enumerations,
            "added_classes": sorted({c.name for c in self.domain_model.get_classes()} - before),
            "added_attributes": self._apply_new_attributes(deltas.get("new_attributes") or []),
            "added_literals": self._apply_new_literals(deltas.get("new_literals") or []),
            "added_associations": self._apply_new_associations(deltas.get("new_associations") or []),
            "changed_optionality": self._apply_optionality_changes(deltas.get("optionality_changes") or []),
        }

    @staticmethod
    def _names_taken(cls) -> set[str]:
        """What a new attribute or association end of ``cls`` may not be named, lower-cased: ``id`` (the
        generated primary key) and every attribute and association end the class, a parent or a child
        holds (one table, one column)."""
        related = {cls} | cls.all_parents() | cls.all_specializations()
        return {"id"} | {p.name.lower() for c in related for p in c.attributes | c.association_ends()}

    def _apply_new_attributes(self, specs: list) -> list[str]:
        """Add each ``{"class", "name", "type", "optional"?, "derived"?}`` to its existing class;
        ``Class.attribute`` of each added. One naming no class, or a name ``_names_taken`` holds (an
        attribute the class itself has: model sync never changes its type or name), is skipped, and so is
        one ``_new_property`` refuses (a name ``model_names`` refuses, a type that is no primitive or
        enumeration, never made a ``str``, a flag that is no boolean). Each skipped one is left out
        (``_leave_out``)."""
        added = []
        for spec in specs:
            if not isinstance(spec, dict):
                continue
            cls = self.domain_model.get_class_by_name(spec.get("class"))
            name = spec.get("name")
            if cls is None:
                self._leave_out(f"{spec.get('class')}.{name}", "the model has no such class")
                continue
            if self._refuses_model_name(name, cls.name):
                continue
            if name in {a.name for a in cls.attributes}:
                self._leave_out(f"{cls.name}.{name}", "the class already has that attribute; model sync changes "
                                                       "only its optionality, never its type or name")
                continue
            if name.lower() in self._names_taken(cls):
                self._leave_out(f"{cls.name}.{name}", _NAME_TAKEN)
                continue
            prop = self._new_property(cls.name, spec)
            if prop is None:
                continue
            try:
                cls.add_attribute(prop)
            except Exception:
                logger.debug("modify: skipped invalid model delta %s.%r", cls.name, name, exc_info=True)
                self._leave_out(f"{cls.name}.{name}", _METAMODEL_REFUSED)
                continue
            added.append(f"{cls.name}.{name}")
        return added

    def _apply_new_literals(self, specs: list) -> list[str]:
        """Add each ``{"enumeration", "literals"}`` to its existing enumeration;
        ``Enumeration.LITERAL`` of each added. A literal it already has (ignoring case), one of no
        enumeration of the model or a name ``model_names`` refuses is left out (``_leave_out``)."""
        from besser.BUML.metamodel.structural import Enumeration, EnumerationLiteral

        added = []
        for spec in specs:
            if not isinstance(spec, dict) or not isinstance(spec.get("literals"), list):
                continue
            enumeration = self.domain_model.get_type_by_name(spec.get("enumeration"))
            if not isinstance(enumeration, Enumeration):
                for name in spec["literals"]:
                    self._leave_out(f"{spec.get('enumeration')}.{name}", "the model has no such enumeration")
                continue
            for name in spec["literals"]:
                if self._refuses_model_name(name, enumeration.name):
                    continue
                if name.lower() in {lit.name.lower() for lit in enumeration.literals}:
                    self._leave_out(f"{enumeration.name}.{name}", "the enumeration already has that literal")
                    continue
                try:
                    enumeration.add_literal(EnumerationLiteral(name=name))
                except Exception:
                    logger.debug("modify: skipped invalid literal %s.%r", enumeration.name, name, exc_info=True)
                    self._leave_out(f"{enumeration.name}.{name}", _METAMODEL_REFUSED)
                    continue
                added.append(f"{enumeration.name}.{name}")
        return added

    def _association_ends_or_refusal(self, ends) -> tuple[list[tuple], str | None]:
        """The ends of a ``new_associations`` entry as ``(holder class, name, Multiplicity, navigable)``,
        or why model sync leaves the association out: not two ends, a class the model lacks, a name
        ``model_names`` refuses or ``_names_taken`` holds on the class that reaches it, an end whose key
        column (``<name>_id``, which the ORM generator writes) is an attribute of that class, a
        multiplicity ``_multiplicity`` refuses, a navigable flag that is no boolean, a mandatory end that
        is not navigable (the generator gives it no Create field: a key column no create can fill), two
        ends of one name, no navigable end, two mandatory ends (neither record could be created first),
        or a mandatory end closing a cycle of mandatory links (``_mandatory_cycle``)."""
        if not (isinstance(ends, list) and len(ends) == 2 and all(isinstance(end, dict) for end in ends)):
            return [], "an association has exactly two ends"
        parts = []
        for end in ends:
            holder, name = self.domain_model.get_class_by_name(end.get("class")), end.get("name")
            if holder is None:
                return [], f"the model has no class {str(end.get('class'))[:_LEFT_OUT_TYPE_CHARS]!r}"
            label = f"{holder.name}.{str(name)[:_LEFT_OUT_TYPE_CHARS]}"
            refusal = model_name_refusal(name)
            if refusal:
                return [], f"{label}: {refusal}"
            if name.lower() in self._names_taken(holder):
                return [], f"{label}: {_NAME_TAKEN}"
            if f"{name}_id".lower() in {a.name.lower() for a in holder.all_attributes()}:
                return [], f"{label}: its key column {name}_id is an attribute of the class"
            multiplicity = _multiplicity(end.get("multiplicity"))
            if multiplicity is None:
                return [], (f"{label}: multiplicity {str(end.get('multiplicity'))[:_LEFT_OUT_TYPE_CHARS]!r} is "
                            "not 1, 0..1, 0..*, 1..* or n..m with 0 <= n <= m and m > 0"
                            if isinstance(end.get("multiplicity"), str) else
                            f"{label}: multiplicity {end.get('multiplicity')!r} is no text")
            navigable = end.get("navigable", True)
            if not isinstance(navigable, bool):
                return [], f"{label}: its navigable flag is not true or false"
            if multiplicity.min >= 1 and not navigable:
                return [], f"{label}: a mandatory end must be navigable, or no create could set it"
            parts.append((holder, name, multiplicity, navigable))
        (_, first, low, ahead), (_, second, high, back) = parts
        if first.lower() == second.lower():
            return [], f"both ends are named {first.lower()!r}"
        if not (ahead or back):
            return [], "neither end is navigable"
        if low.min >= 1 and high.min >= 1:
            return [], "both ends are mandatory, so neither record could be created first"
        cycle = self._mandatory_cycle(parts)
        if cycle:
            return [], f"a {cycle} could never be created first: its mandatory links lead back to {cycle}"
        return parts, None

    def _mandatory_cycle(self, parts: list[tuple]) -> str | None:
        """The class whose records the new association's ends ``parts`` would make impossible to create
        first, or None. A mandatory end (minimum 1 or more) of class A reaching B means a new A needs an
        existing B (the generated Create schema requires the link); a cycle of such links through the
        model's binary associations and the new ends, a mandatory self link included, means no record of
        the cycle can be the first (CRM-shaped probe: ``Contact.mentor [1]`` made every Contact create
        fail)."""
        needs: dict[str, set[str]] = {}
        for association in self.domain_model.associations:
            if len(association.ends) == 2:
                for holder, end in association_ends(association):
                    if end.multiplicity.min >= 1:
                        needs.setdefault(holder, set()).add(end.type.name)
        new = [(holder.name, other.name) for (holder, _, multiplicity, _), (other, *_) in zip(parts, parts[::-1])
               if multiplicity.min >= 1]
        for holder, other in new:
            needs.setdefault(holder, set()).add(other)
        for holder, other in new:
            seen, stack = set(), [other]
            while stack:
                current = stack.pop()
                if current == holder:
                    return holder
                if current not in seen:
                    seen.add(current)
                    stack.extend(needs.get(current, ()))
        return None

    def _association_name(self, spec: dict, holders: list) -> str | None:
        """The new association's name: ``spec["name"]`` when given (an association kept from an earlier
        run, see ``earlier_sync_elements``; the LLM's schema has no name), else
        ``<FirstHolder>_<SecondHolder>`` as the editor names an unnamed one, numbered (``_1``, ...) when a
        type or an association already has it, ignoring case. None when a given name is refused or taken."""
        taken = {t.name.lower() for t in self.domain_model.types} | {
            a.name.lower() for a in self.domain_model.associations}
        if "name" in spec:
            name = spec["name"]
            return None if model_name_refusal(name) or name.lower() in taken else name
        base = name = f"{holders[0].name}_{holders[1].name}"
        counter = 0
        while name.lower() in taken:
            counter += 1
            name = f"{base}_{counter}"
        return None if model_name_refusal(name) else name

    def _apply_new_associations(self, specs: list) -> list[str]:
        """Add each ``{"ends": [end, end]}`` as a binary association; its name (``_association_name``) for
        each added. An end ``{"class", "name", "multiplicity", "navigable"?}`` says that each object of
        ``class`` reaches the class of the other end through ``name``, ``multiplicity`` of them; it becomes
        the B-UML end typed by the other end's class. One ``_association_ends_or_refusal`` refuses, or
        whose name is refused, is left out (``_leave_out``) whole."""
        from besser.BUML.metamodel.structural import BinaryAssociation, Property

        added = []
        for spec in specs:
            if not isinstance(spec, dict):
                continue
            ends = spec.get("ends")
            label = " - ".join(f"{end.get('class')}.{end.get('name')}" for end in ends
                               if isinstance(end, dict)) if isinstance(ends, list) else "an association"
            parts, refusal = self._association_ends_or_refusal(ends)
            name = self._association_name(spec, [holder for holder, *_ in parts]) if parts else None
            if refusal or name is None:
                self._leave_out(label, refusal or "its name is refused or taken")
                continue
            association = None
            try:
                properties = [Property(name=end, type=other, multiplicity=multiplicity, is_navigable=navigable)
                              for (_, end, multiplicity, navigable), (other, *_) in zip(parts, parts[::-1])]
                association = BinaryAssociation(name=name, ends=set(properties))
                self.domain_model.add_association(association)
            except Exception:
                logger.debug("modify: skipped invalid association %s", label, exc_info=True)
                if association is not None:  # the ends setter registered it with both classes
                    for holder, *_ in parts:
                        holder.associations.discard(association)
                self._leave_out(label, _METAMODEL_REFUSED)
                continue
            added.append(name)
        return added

    def _apply_optionality_changes(self, specs: list) -> list[str]:
        """Make each ``{"class", "name", "optional"}`` attribute of an existing class optional or required;
        ``Class.attribute: optional`` (or ``required``) of each changed. One naming no class or no
        attribute of the class itself, whose ``optional`` is no boolean, that already is so, or the
        class's identifier made optional, is left out (``_leave_out``). Only optionality: model sync never
        changes an attribute's type or name."""
        changed = []
        for spec in specs:
            if not isinstance(spec, dict):
                continue
            cls, name, optional = (self.domain_model.get_class_by_name(spec.get("class")), spec.get("name"),
                                   spec.get("optional"))
            element = f"{spec.get('class')}.{name}"
            attribute = next((a for a in cls.attributes if a.name == name), None) if cls else None
            reason = ("the model has no such class" if cls is None
                      else "the class has no such attribute" if attribute is None
                      else "its optional flag is not true or false" if not isinstance(optional, bool)
                      else f"it is {'optional' if optional else 'required'} already"
                      if attribute.is_optional == optional
                      else "it is the class's identifier, never optional" if attribute.is_id else None)
            if reason:
                self._leave_out(element, reason)
                continue
            attribute.is_optional = optional
            changed.append(f"{cls.name}.{name}: {'optional' if optional else 'required'}")
        return changed

    def _build_updated_project_export(self, updated_class_json: dict):
        """Slot ``updated_class_json`` into a copy of the run's export.

        Replaces the active ``ClassDiagram`` entry's ``model`` with the
        re-serialised class diagram. Returns ``None`` (push falls back to
        the request's projectExport) when there is no source export or it
        has no ClassDiagram entry to update.
        """
        import copy

        source = self._source_project_export
        if not isinstance(source, dict):
            return None
        diagrams = source.get("diagrams")
        if not isinstance(diagrams, dict):
            return None
        class_entries = diagrams.get("ClassDiagram")
        if not isinstance(class_entries, list) or not class_entries:
            return None

        # Resolve the active index the same way ProjectInput.get_active_diagram
        # does (currentDiagramIndices, clamped into range).
        idx = 0
        indices = source.get("currentDiagramIndices")
        if isinstance(indices, dict):
            maybe_idx = indices.get("ClassDiagram")
            if isinstance(maybe_idx, int):
                idx = maybe_idx
        idx = min(max(idx, 0), len(class_entries) - 1)

        export = copy.deepcopy(source)
        entry = export["diagrams"]["ClassDiagram"][idx]
        if not isinstance(entry, dict):
            return None
        entry["model"] = updated_class_json
        return export

    def _apply_modify_budget(self) -> None:
        """Raise only the output-token ceiling for modify/fix runs.

        Called once at the start of ``modify()`` (before Phase 2). A
        modify/fix run frequently rewrites a whole existing file in a
        single ``write_file`` turn -- a targeted edit that still touches
        most of the file, or a smaller model electing a full rewrite over
        a surgical patch -- which is exactly the large-single-response
        case that overruns the client's default per-call output cap and
        truncates mid-file (see the ``stop_reason in ("max_tokens",
        "length")`` handling in ``_run_customization_loop``).

        Mirrors ``_apply_adaptive_budget`` (raises only the per-call
        output limit; the caller-authorised cost and runtime caps are
        never touched), but is keyed on the modify path rather than
        ``self._generator_used`` -- a modify run adopts the seed's
        generator name, so that "no scaffold ran" signal isn't available
        here. NEVER invoked from ``run()`` / ``resume()``, so
        first-generation output sizing (scaffolded stays at the client
        default; pure from-scratch uses ``_apply_adaptive_budget``) is
        unchanged.
        """
        try:
            current_max_tokens = self.client.max_tokens
        except (AttributeError, NotImplementedError):
            # Defensive: a test double / older client without the
            # max_tokens property. Don't fail the run over telemetry.
            current_max_tokens = None
        if current_max_tokens is not None and current_max_tokens < MODIFY_MAX_TOKENS:
            logger.info(
                "Adaptive response sizing: raising output-token limit %d -> %d for "
                "modify/fix run",
                current_max_tokens, MODIFY_MAX_TOKENS,
            )
            self.client.max_tokens = MODIFY_MAX_TOKENS
            self._adaptive_budget_applied = True

