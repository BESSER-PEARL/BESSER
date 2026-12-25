"""LLM-based gap analysis for the orchestrator.

A single planning LLM call that compares the user's request against the
deterministic generator's output and produces a focused task list for
the customise (Phase 2) loop to execute.

Model selection:
    The call prefers the provider's cheap planning sibling
    (``llm_client.planning_model`` — Haiku for Anthropic keys,
    gpt-6-luna for OpenAI keys, overridable via the
    ``BESSER_LLM_PLANNING_MODEL`` env var, ``primary`` to disable). If
    the cheap model is unavailable on the user's gateway the call is
    retried once on the primary model, so cheap routing can never fail
    a run. Cost is billed at the effective model's own pricing.

Output contract (load-bearing — the orchestrator branches on it):
    * ``None``  — the analysis FAILED (LLM error, unparseable reply,
      mock client). Phase 2 proceeds without a checklist. A from-scratch
      run gets one general task instead, as on an empty reply.
    * ``[]``    — the model judged the scaffold ALREADY COVERS the
      user's request. The orchestrator may skip Phase 2 entirely.
    * ``[...]`` — a focused task list for Phase 2.

Why keep this when Phase 2 has a frontier model?
    * It anchors Phase 2 on every model class, attribute, relationship,
      and explicit user requirement instead of relying on the LLM to
      re-derive the to-do list from free-text every turn.
    * An explicit checklist makes Phase 2 more likely to ship every
      requested feature instead of stopping at "good enough".
    * It can flag dead files left over from the deterministic generator
      so the customise loop deletes them via the ``delete_file`` tool
      (e.g. a leftover ``main_api.py`` after a switch to Flask).

Inventories are soft-clipped to the ``_MAX_*_CHARS`` budgets below (a
runaway 100k-line inventory would otherwise burn the context window
before the customise phase gets a chance). The serialized domain model
is pruned progressively but is ALWAYS valid JSON — the planner never
receives a raw character clip. Accepted user instructions are preserved in
full, including any harness-added requirement ledger. The user-input size
limit is enforced at the API/core entry points, before adding derived context.
"""

import inspect
import json
import logging
import re
from collections import Counter
from copy import deepcopy
from typing import Any, Callable

from besser.spec_driven_agent.agent.compaction import fitted_output
from besser.spec_driven_agent.agent.model_inspection import model_recap
from besser.spec_driven_agent.planning.action_inventory import ActionEndpoint, format_action_inventory
from besser.spec_driven_agent.model_serializer import association_lines, ordered_literals, serialize_domain_model
from besser.spec_driven_agent.planning.model_rules import VALIDATED_WHERE
from besser.spec_driven_agent.planning.target import OTHER, Target
from besser.llm import clean_json_response, extract_json, parse_json_safely

logger = logging.getLogger(__name__)


# Soft budgets — generous, but a runaway 100k-line inventory would burn
# the whole context window before the customise phase gets a chance.
_MAX_INVENTORY_CHARS = 8_000
_MAX_MODEL_JSON_CHARS = 12_000
_MAX_ACTION_INVENTORY_CHARS = 8_000
_MAX_LINKS_CHARS = 6_000
_MAX_TASKS = 16
# A project written from scratch is planned in steps, not per file: the requirements are listed already.
_MAX_SCRATCH_STEPS = 6
# The planner labels each task; only "change" fits a scaffold whose stack is fixed.
_CONFLICT_KINDS = ("removes_scaffold", "switches_framework")
_TASK_KINDS = ("change", *_CONFLICT_KINDS)


# Forced-tool schema for the planning reply. Structured-by-construction
# beats parsing free text: prose with brackets can no longer corrupt
# extraction, and "no work needed" is an explicit empty array instead
# of an accident.
_SUBMIT_TASKS_TOOL = {
    "name": "submit_tasks",
    "description": (
        "Submit the final task list for the customisation pass. "
        "Submit an EMPTY list when the generated scaffold already "
        "fully covers the user's request."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "tasks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "task": {"type": "string"},
                        "kind": {
                            "type": "string",
                            "enum": list(_TASK_KINDS),
                            "description": (
                                "change: work on top of the scaffold. removes_scaffold: "
                                "deletes or replaces generated code wholesale, never "
                                "adding or wiring new work, even a new frontend. "
                                "switches_framework: "
                                "moves the app to another framework than the scaffold's."
                            ),
                        },
                    },
                    "required": ["task", "kind"],
                },
                "maxItems": _MAX_TASKS,
                "description": (
                    "One-line imperative tasks, each anchored to a "
                    "specific model element or user requirement."
                ),
            },
        },
        "required": ["tasks"],
    },
}


def _scratch_tool() -> dict[str, Any]:
    """``submit_tasks`` for a project written from scratch: each step cites the requirements it delivers."""
    tool = deepcopy(_SUBMIT_TASKS_TOOL)
    tool["description"] = "Submit the steps that build the project, in build order."
    tasks = tool["input_schema"]["properties"]["tasks"]
    tasks.update(maxItems=_MAX_SCRATCH_STEPS, description="One-line imperative steps.")
    step = tasks["items"]
    step["properties"]["kind"] = {"type": "string", "enum": ["change", "switches_framework"]}
    step["properties"]["requirements"] = {
        "type": "array", "items": {"type": "integer"},
        "description": "The numbers of the R lines this step delivers, e.g. [2, 3].",
    }
    step["required"] = [*step["required"], "requirements"]
    return tool


def _cited_requirements(item: Any) -> list[int]:
    """The requirement numbers a planned step cites (``3``, ``"3"`` or ``"R3"``)."""
    cited = item.get("requirements") if isinstance(item, dict) else None
    numbers = [str(value).strip().lstrip("Rr") for value in (cited if isinstance(cited, list) else [])]
    return sorted({int(number) for number in numbers if number.isdecimal()})


def analyze_gaps_via_llm(
    instructions: str,
    generator_used: str | None,
    domain_model,
    inventory: str,
    llm_client,
    on_progress: Callable[[int, str, str], None] | None = None,
    on_phase_details: Callable[[str, str], None] | None = None,
    generator_failure: str | None = None,
    modify_mode: bool = False,
    workspace_files: list[str] | None = None,
    action_endpoints: list[ActionEndpoint] | None = None,
    enforced_invariants: dict[str, list[str]] | None = None,
    target: Target | None = None,
    assistant_notes: str = "",
    can_call: Callable[[], bool] | None = None,
    routed_stack: str = "",
    previous_target: Target | None = None,
) -> list | None:
    """Return a focused task list for Phase 2.

    Args:
        instructions: Raw user request.
        generator_used: Name of the deterministic generator that ran in
            Phase 1, or ``None`` if no generator ran (none selected, or
            the selected one failed — see ``generator_failure``).
        domain_model: The assembled BUML ``DomainModel`` (or ``None``
            for non-class primaries like agent/state-machine runs).
        inventory: Output-tree inventory string from
            ``prompt_builder.build_inventory``.
        llm_client: The orchestrator's LLM client. The call is routed
            to ``llm_client.planning_model`` when available.
        on_progress: Optional callback so the orchestrator can fire a
            ``gap`` SSE phase event before the LLM call. Signature
            mirrors the orchestrator's existing ``on_progress``:
            ``(turn, tool, status)``.
        on_phase_details: Optional callback surfacing the task list to
            the SSE consumer.
        generator_failure: When Phase 1 selected a generator but it
            FAILED, the reason string (``"<generator>: <error>"``). It
            is woven into the from-scratch fallback task so Phase 2
            knows why the scaffold is missing and can avoid the cause.
        workspace_files: Every file in the output tree, relative and
            ``/``-separated. Used to repair the paths the planner names
            (see ``_resolve_task_paths``); when omitted the task text is
            passed through unchanged. The full list on purpose — the
            ``inventory`` string is capped at 30 entries, so the paths a
            planner most often invents are the ones missing from it.
        action_endpoints: Source-derived operation routes and their handler
            locations. Presence in the domain model is not an implementation;
            this inventory identifies the actual executable extension points.
        target: What the run builds (``planning/target.py``): named to the
            planner, and, when it is not a web app, in the from-scratch task
            kept when the planner gives none.
        assistant_notes: The modeling agent's notes that came with the request:
            shown apart from it, as context and never as the user's words.
        can_call: The run's stop and spend gate, asked before every paid
            planner call; ``None`` sends them all.
        routed_stack: The stack the user named that no generator builds: a
            from-scratch plan stays in it.
        previous_target: What the app was, when a modify run turns it into
            ``target``: its stack is not fixed then.

    Returns:
        ``None`` on failure, ``[]`` when no work is needed, otherwise
        the task list (see the module docstring for the full contract).
    """
    if on_progress is not None:
        try:
            on_progress(0, "gap_analysis", "analyzing")
        except Exception:
            # Progress callback must never break the analysis.
            logger.debug("on_progress callback raised; continuing", exc_info=True)

    if not generator_used:
        if modify_mode:
            # A seeded/imported app is already in the workspace (only its
            # recipe is missing). "Build from scratch" framing here would
            # invite the LLM to bulldoze the user's app.
            fallback = [
                "An existing application is already present in the "
                "workspace. Do NOT rebuild it from scratch: explore the "
                "code, keep its framework and structure"
                f"{' in every part the request does not replace' if previous_target else ''}, and implement "
                "the requested change with the smallest set of edits. "
                "Where the domain model and the code disagree, update "
                "the code to match the model."
            ]
        elif generator_failure:
            fallback = [
                f"The deterministic generator failed ({generator_failure}). "
                "Build the entire application from scratch using the domain "
                "model as your specification, and avoid the cause of that "
                "failure (e.g. rename reserved identifiers in the code you "
                "write). Every entity, attribute, type, and relationship in "
                "your code must match the model."
            ]
        elif target is not None and not target.is_web_app and target.description:
            fallback = [
                f"No BESSER generator was used. Build the {target.description} "
                "from scratch, in the stack the user asked for, using the domain "
                "model as your specification. "
                "Every entity, attribute, type, and relationship in your code "
                "must match the model."
            ]
        else:
            fallback = [
                "No BESSER generator was used. Build the entire application "
                "from scratch using the domain model as your specification. "
                "Every entity, attribute, type, and relationship in your code "
                "must match the model."
            ]
        if not (modify_mode or generator_failure) and _is_real_provider(llm_client):
            planned = _plan_from_scratch(
                llm_client, instructions, domain_model, inventory, target, routed_stack, assistant_notes, can_call)
            if planned:
                _emit_phase_details(on_phase_details, [
                    step["text"] if isinstance(step, dict) else step for step in planned])
                return planned
        _emit_phase_details(
            on_phase_details, fallback,
            fallback_label=True, generator_failure=generator_failure,
            modify_mode=modify_mode,
        )
        return fallback

    if not _is_real_provider(llm_client):
        # Test client / mock — skip the LLM call. Counts as "no
        # analysis", not as "scaffold is sufficient".
        return None

    model_json = _safe_serialize_model(domain_model)
    user_prompt = _build_user_prompt(
        instructions=instructions,
        generator_used=generator_used,
        model_json=model_json,
        inventory=inventory,
        action_inventory=(format_action_inventory(action_endpoints)
                          if action_endpoints is not None
                          else "Action handlers were not inventoried; inspect their implementations."),
        target_line=_target_line(target, previous_target),
        assistant_notes=assistant_notes,
        links=_links_block(domain_model),
    )

    system, dropped_kinds = _SYSTEM_PROMPT, _CONFLICT_KINDS
    if previous_target is not None:
        beside = target is not None and target.kind == OTHER
        system = system.replace(_FIXED_STACK_RULE, _NEW_BESIDE_RULE if beside else _REPLACED_STACK_RULE)
        dropped_kinds = ("removes_scaffold",) if beside else ()
    tasks = _call_planner(llm_client, user_prompt, can_call, system)
    if tasks is None:
        return None
    cleaned = _dedupe(_drop_scaffold_conflicts(tasks, dropped_kinds))[:_MAX_TASKS]
    cleaned = _drop_present_enumerations(cleaned, domain_model)
    cleaned = _drop_present_attributes(cleaned, domain_model)
    cleaned = _note_present_regex_validations(cleaned, domain_model)
    cleaned = _note_enforced_invariants(cleaned, enforced_invariants or {}, domain_model)
    cleaned = _resolve_task_paths(cleaned, workspace_files or [])
    cleaned = _note_dependent_rule_placement(cleaned, domain_model)
    cleaned = _note_model_only_tasks(cleaned, workspace_files or [])
    cleaned = _note_present_relationships(cleaned, domain_model)
    # Only a handler still to implement: an implemented one is not where the task's work is.
    stubs = [endpoint for endpoint in action_endpoints or [] if endpoint.stub_reason]
    cleaned = _dedupe(_note_action_placement(cleaned, stubs))
    # Harness-owned, prepended: a spec-vs-model gap the planner may miss or
    # (worse) judge "nothing to do" — this must survive even an empty list,
    # since [] can short-circuit Phase 2 entirely (see the module docstring).
    cleaned = _dedupe(_note_derived_enum_initial_state(domain_model, instructions) + cleaned)
    # A rejected OCL constraint is not added here: the orchestrator seeds one
    # recovery item per rejected constraint (_deterministic_gap_tasks), the one
    # the requirements judge can close. A second copy here was a duplicate.
    if tasks and not cleaned:
        # Only the planner may say "the scaffold covers it": a list the
        # sanitizers emptied means no usable checklist, not "skip Phase 2".
        logger.warning("Gap analyzer: the sanitizers dropped all %d planner task(s); no checklist",
                       len(tasks))
        return None
    _emit_phase_details(on_phase_details, cleaned)
    return cleaned


def _plan_from_scratch(llm_client, instructions: str, domain_model, inventory: str, target: Target | None,
                       routed_stack: str, assistant_notes: str,
                       can_call: Callable[[], bool] | None) -> list:
    """The planner's steps for a project no generator started; empty when there are no usable ones.

    A step carries the ``requirements`` it delivers: the judge that finds them all in the source
    confirms it. Steps that share a requirement carry none: it cannot tell which of them is done.
    The scaffold notes of the other path are left out: there is no generated code.
    """
    stack = (f"STACK THE USER NAMED: {routed_stack}. Every task stays in it.\n\n" if routed_stack else "")
    tasks = _call_planner(llm_client, (
        f"USER REQUEST:\n{instructions}\n\n"
        f"{_notes_block(assistant_notes)}"
        f"{_target_line(target)}{stack}"
        f"DOMAIN MODEL (JSON):\n{_safe_serialize_model(domain_model)}\n\n{_links_block(domain_model)}"
        + (f"{_clip(inventory, _MAX_INVENTORY_CHARS, 'inventory')}\n\n" if inventory else "")
        + f"Submit the plan as at most {_MAX_SCRATCH_STEPS} steps."
    ), can_call, _SCRATCH_SYSTEM_PROMPT, _scratch_tool()) or []
    cited = {str(item.get("task") or "").strip(): _cited_requirements(item) for item in tasks if isinstance(item, dict)}
    # Not cut at the asked number: a step past it is work the user asked for.
    steps = _dedupe(_drop_scaffold_conflicts(tasks))[:_MAX_TASKS]
    uses = Counter(number for text in steps for number in cited.get(text, ()))
    return [{"text": text, "requirements": cited[text]}
            if cited.get(text) and all(uses[number] == 1 for number in cited[text]) else text for text in steps]


# "to the domain model" as a TARGET, not "as defined in the domain model",
# and not "in the model web_app/backend/sql_alchemy.py" — that names an
# ORM source file, which is editable, so the task is left as it is.
_MODEL_TARGET_RE = re.compile(
    r"(?<!as defined )(?<!as described )(?<!as specified )(?<!according to )"
    r"\b(?:to|in|into|on)\s+the\s+(?:b-?uml\s+|besser\s+)?(?:domain\s+)?model\b"
    r"(?!\s+\S*[\w/\\.-]+\.(?:py|ts|tsx|js|jsx|json|sql))",
    re.IGNORECASE,
)
_MODEL_MUTATION_RE = re.compile(
    r"\b(?:add|create|define|introduce|declare|change|update|modify|rename|remove|delete)\b",
    re.IGNORECASE,
)


def _note_model_only_tasks(tasks: list, workspace_files: list) -> list:
    """Redirect a task that asks to edit the B-UML model into the code.

    Phase 2's model tools are query-only — there is no tool that mutates the
    domain model. A task phrased "add a constraint ... to the Booking class in
    the domain model" can never produce write evidence, so it burns its
    checklist attempts and ends BLOCKED. The requirement stays; only its
    target is corrected.
    """
    validator = next((path for path in workspace_files
                      if path.replace("\\", "/").endswith("pydantic_classes.py")), None)
    target = f"`{validator}`" if validator else "the generated Pydantic/ORM modules"

    noted: list = []
    for task in tasks:
        if not isinstance(task, str) or not _MODEL_TARGET_RE.search(task) \
                or not _MODEL_MUTATION_RE.search(task):
            noted.append(task)
            continue
        noted.append(f"{task.rstrip()} (The B-UML model is read-only in this phase — "
                     f"no tool edits it. {_placement_advice(task, target)})")
    return noted


# OCL collection navigation: the rule reads a RELATED row, not this payload.
_RELATIONAL_OCL_RE = re.compile(
    r"->\s*(?:collect|forAll|exists|select|reject|includes|isEmpty|notEmpty)\b",
    re.IGNORECASE,
)


def _placement_advice(task: str, target: str) -> str:
    """Where a recovered rule can actually run.

    A Pydantic ``model_validator`` sees only the request payload. A rule that
    navigates a relationship needs the related rows, so it can only run where
    the database session exists; implemented in the validator, it reads link
    objects that lack the navigated fields and every POST raises.
    """
    if _RELATIONAL_OCL_RE.search(task):
        return (
            "This rule reads related rows, so it CANNOT run in a Pydantic "
            "validator - that sees only the request payload, where a "
            "relationship is an id or a link object, not the related row. "
            "Enforce it in the place the inventory names for rules on records, "
            "else in the router handler that performs the operation, after loading "
            "the related rows through the database session, and reject the request there."
        )
    return (f"Implement this in the generated code: {target} for a field or "
            "shape constraint; when the rule needs data beyond the request payload, "
            "the place the inventory names for rules on records, else the router "
            "handler that performs the operation.")


def _note_action_placement(tasks: list[str], endpoints: list[ActionEndpoint]) -> list[str]:
    """Keep planning prose anchored to the handlers which actually serve it.

    Without it a planner may place action tasks in the ORM module and leave
    every action endpoint returning 501. Annotate explicit action references
    without discarding requirements or guessing that an ORM method is
    connected. Harness-owned action tasks enforce omissions independently of
    this hint. A task that only mentions the action (a Cancel button) is
    annotated too, since it needs the route; ``merge_action_tasks`` folds a
    task into the handler's own item only when it names the handler.
    """
    noted = []
    for task in tasks:
        matches = [item for item in endpoints if re.search(
            rf"\b{_class_name_pattern(item.action)}\b", task, re.IGNORECASE,
        ) or re.search(rf"\b{re.escape(item.function)}\b", task)]
        if matches:
            locations = "; ".join(
                f"{item.http_method} {item.route} is served by {item.path} "
                f"function {item.function}"
                for item in matches
            )
            task = (
                f"{task.rstrip().rstrip('.')}. ACTION HANDOFF: {locations}. "
                "Implement or wire the behavior there; adding a same-named ORM "
                "method alone does not connect the action endpoint."
            )
        noted.append(task)
    return noted


def _task_key(text: str) -> str:
    """Identity of a checklist item: case, whitespace and a trailing period aside."""
    return " ".join(text.lower().split()).rstrip(".")


def _dedupe(tasks: list) -> list:
    """Drop repeated tasks, first-seen order kept.

    A planner can list the same item several times, and the model then
    re-does the work for each open copy. Runs before the cap so repeats
    cannot crowd unique work out of the list.
    """
    seen: set = set()
    kept: list = []
    for task in tasks:
        key = _task_key(task)
        if key in seen:
            logger.info("Gap sanitizer dropped duplicate task: %r", task[:100])
            continue
        seen.add(key)
        kept.append(task)
    return kept


def _drop_scaffold_conflicts(tasks: list, dropped_kinds: tuple[str, ...] = _CONFLICT_KINDS) -> list[str]:
    """The task texts, without the ones the planner labelled as fighting the scaffold.

    A planner can propose e.g. 'delete react frontend scaffold' and 'install
    Flask': a checklist that would fight the Phase-2 HARD CONSTRAINTS and the
    framework-switch blocker for the whole run. The prompt forbids it and the
    planner labels every task (``_TASK_KINDS``), so its own label drops it;
    "Add a Delete button to each row" is a change. The text fallbacks ask for
    the same objects; a task with no usable label is kept, with a warning.
    """
    kept: list[str] = []
    unlabelled = 0
    for item in tasks:
        if isinstance(item, dict):
            text = str(item.get("task") or "").strip()
            kind = str(item.get("kind") or "").strip().lower().replace("-", "_").replace(" ", "_")
        else:
            text, kind = (item.strip() if isinstance(item, str) else ""), ""
        if not text:
            continue
        if kind in dropped_kinds:
            logger.warning("Gap analyzer dropped a task the planner labelled %s: %r", kind, text[:100])
            continue
        if kind not in _TASK_KINDS:
            unlabelled += 1
        kept.append(text)
    if unlabelled:
        logger.warning("Gap analyzer: %d task(s) came back without a valid kind; kept unchecked", unlabelled)
    return kept


# An add/create/define verb within three tokens of "enum": proposes the
# enumeration itself, as opposed to using one ("add a cancel endpoint that
# moves BookingCommercialStatus ..."). A UI or API word next to "enum" makes
# the enumeration a means, not the object ("add a status enum dropdown",
# "create a filter by enum value"), so the task is real work.
_ENUM_USE_WORDS = (
    r"(?:drop-?downs?|selects?|selectors?|pickers?|filters?|fields?|values?|columns?|badges?|chips?|"
    r"inputs?|options?|radios?|labels?|params?|parameters?|query|forms?|endpoints?)\b"
)
_ADD_ENUM_RE = re.compile(
    rf"\b(?:add|create|introduce|define|declare)\b(?:\s+(?!{_ENUM_USE_WORDS})\S+){{0,3}}?"
    rf"\s+enum\w*\b(?!\s+{_ENUM_USE_WORDS})",
    re.IGNORECASE,
)
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _drop_present_enumerations(tasks: list, domain_model) -> list:
    """Annotate add-enumeration tasks whose literal set the model already has;
    the task may ask for more, so it is never dropped.

    A planner may propose adding 'commercialStatus' with AWAITING_PAYMENT/
    CONFIRMED/CANCELLED while the model already carries an enumeration with
    exactly those literals. Names are unreliable, so the proposed name is
    ignored on purpose: every literal of an existing enumeration (two or
    more) named in an add-enumeration task is the match.
    """
    if domain_model is None:
        return tasks
    try:
        present = [
            (enum.name, {lit.name.lower() for lit in enum.literals})
            for enum in domain_model.get_enumerations()
        ]
    except Exception:
        return tasks
    kept: list = []
    for task in tasks:
        if _ADD_ENUM_RE.search(task):
            tokens = {t.lower() for t in _IDENT_RE.findall(task)}
            match = next(
                (name for name, lits in present if len(lits) >= 2 and lits <= tokens),
                None,
            )
            if match:
                logger.info("Gap sanitizer annotated enumeration already in the model as %s: %r",
                            match, task[:100])
                kept.append(f"{task.rstrip()} (NOTE: the model already has this enumeration as "
                            f"{match}; use it, do not add another.)")
                continue
        kept.append(task)
    return kept


# "add/create/... an attribute": proposes declaring an attribute the model
# may already carry. The identifier is read from a token WINDOW around the
# "attribute" keyword, not the whole sentence, so an unrelated quoted token
# elsewhere in a longer task (an enum literal, a requirement quote) is never
# mistaken for the attribute's own name.
_ADD_VERB_RE = re.compile(r"\b(?:add|create|introduce|define|declare)\b", re.IGNORECASE)
_ATTR_KEYWORD_RE = re.compile(r"\battributes?\b", re.IGNORECASE)
_QUOTED_IDENT_RE = re.compile(r"['\"`]([A-Za-z_][A-Za-z0-9_]*)['\"`]")
_TYPE_SYNONYMS = {"boolean": "bool", "string": "str", "text": "str", "integer": "int"}
_TYPE_WORD_RE = re.compile(
    r"\b(float|double|int|integer|str|string|text|bool|boolean|date|datetime|time)\b",
    re.IGNORECASE,
)


def _attr_idents_near_keyword(sentence: str) -> list[str]:
    """Quoted identifiers within 6 tokens of the word 'attribute(s)'."""
    tokens = sentence.split()
    idents: list[str] = []
    for i, tok in enumerate(tokens):
        if not _ATTR_KEYWORD_RE.search(tok):
            continue
        window = " ".join(tokens[max(0, i - 6): i + 7])
        idents.extend(_QUOTED_IDENT_RE.findall(window))
    return idents


def _rejected_constraint_names(domain_model) -> set:
    """Names of OCL invariants that were REJECTED during conversion.

    These live in ``domain_model.conversion_issues``, never in
    ``domain_model.constraints`` - but the planner routinely re-describes a
    rejected rule in a LATER, separate task without naming it (e.g.
    "does not exceed the combined capacity of all rooms" instead of
    "guestsWithinCapacity"). Every "already present" family in this module
    checks this set FIRST and backs off entirely on a hit: a false "already
    handled" signal on unimplemented, rejected work is worse than a missed
    drop or annotation on implemented work.
    """
    names: set = set()
    for issue in getattr(domain_model, "conversion_issues", None) or []:
        name = issue.get("name") if isinstance(issue, dict) else None
        if name:
            names.add(str(name))
    return names


def _mentions_rejected_constraint(task: str, rejected_names: set) -> bool:
    return any(re.search(rf"\b{re.escape(n)}\b", task, re.IGNORECASE) for n in rejected_names)


def _mentioned_classes(sentence: str, classes: list) -> list:
    """Model classes named in ``sentence``, tolerating a Create, Update,
    Read or Response schema suffix (``BookingCreate`` still names
    ``Booking``)."""
    found = []
    for cls in classes:
        pattern = _class_name_pattern(cls.name)
        if re.search(rf"\b{pattern}(?:Create|Update|Read|Response)?\b", sentence):
            found.append(cls)
    return found


def _drop_present_attributes(tasks: list, domain_model) -> list:
    """Annotate an add-attribute task whose (class, attribute) pair the model
    already has. The task may also ask for behaviour, a rule or screen work on
    the attribute, so it is never dropped.

    Example: "Add a 'extraCharges' attribute to the ReservedRoom class" when
    ReservedRoom already declares extraCharges and the generated ORM and
    Pydantic classes already carry it end to end.

    Matching requires an exact (case-insensitive) attribute-name match on
    the NAMED class's OWN attributes: not a same-named attribute on an
    unrelated class, not a class the sentence never mentions. A type word
    (float/int/bool/...) that contradicts the model's actual type blocks the
    match entirely - that names a real gap, not a duplicate.
    """
    if domain_model is None:
        return tasks
    try:
        classes = list(domain_model.get_classes())
        rejected = _rejected_constraint_names(domain_model)
    except Exception:
        return tasks

    noted: list = []
    for task in tasks:
        if not isinstance(task, str) or not _ADD_VERB_RE.search(task) \
                or not _ATTR_KEYWORD_RE.search(task) \
                or _mentions_rejected_constraint(task, rejected):
            noted.append(task)
            continue
        present = False
        for sentence in _sentences(task):
            if not (_ADD_VERB_RE.search(sentence) and _ATTR_KEYWORD_RE.search(sentence)):
                continue
            quoted = _attr_idents_near_keyword(sentence)
            if not quoted:
                continue
            for cls in _mentioned_classes(sentence, classes):
                attr_by_lower = {a.name.lower(): a for a in getattr(cls, "attributes", None) or []}
                if not all(q.lower() in attr_by_lower for q in quoted):
                    continue
                type_word = _TYPE_WORD_RE.search(sentence)
                if type_word and len(quoted) == 1:
                    word = _TYPE_SYNONYMS.get(type_word.group(1).lower(), type_word.group(1).lower())
                    type_name = getattr(getattr(attr_by_lower[quoted[0].lower()], "type", None), "name", None)
                    if type_name and word != str(type_name).lower():
                        continue  # names a type the model disagrees with - a real gap
                present = True
                break
            if present:
                break
        if present:
            noted.append(
                f"{task.rstrip()} (NOTE: the model already declares this "
                "attribute and the generator already carries it into the generated "
                "ORM/Pydantic code - do not re-add the field; do the rest of this "
                "task, and drop it as already done if nothing else remains.)"
            )
            logger.info("Gap sanitizer annotated already-present attribute task: %r", task[:100])
            continue
        noted.append(task)
    return noted


# ``self.<attr>.matches('<regex>')`` with nothing else: the one shape
# besser/generators/pydantic_classes/ocl_utils.py turns into a
# ``@field_validator`` without skipping it (a constraint touching
# collections/relationships is emitted as a code comment instead).
_OCL_HEADER_RE = re.compile(r"^\s*context\s+\S+(?:::\S+)?\s+inv\s+\S+\s*:\s*", re.IGNORECASE)
_OCL_PURE_MATCH_RE = re.compile(
    r"^self\s*\.\s*(?P<attr>[A-Za-z_]\w*)\s*\.\s*matches\s*\(\s*(?:'[^']*'|\"[^\"]*\")\s*\)$"
)
_REGEX_VALIDATION_MARKER_RE = re.compile(
    r"\b(?:regex|pattern|format|valid(?:ate|ated|ation)?)\b", re.IGNORECASE,
)


def _present_regex_validations(domain_model) -> list[tuple[str, str, str, set]]:
    """(class_name, attribute_name, constraint_name, subclass_names) for
    every successfully-converted OCL invariant that is exactly a
    ``self.<attr>.matches(regex)`` check.

    ``domain_model.constraints`` holds only invariants that PARSED; a
    REJECTED one lives in ``domain_model.conversion_issues`` and is never
    read here, so a task about a rejected constraint can never match.
    """
    triples: list[tuple[str, str, str, set]] = []
    for c in getattr(domain_model, "constraints", None) or []:
        body = _OCL_HEADER_RE.sub("", c.expression or "", count=1).strip()
        m = _OCL_PURE_MATCH_RE.match(body)
        if not m:
            continue
        ctx = getattr(c, "context", None)
        if ctx is None or not getattr(ctx, "name", None):
            continue
        try:
            subclasses = {s.name for s in ctx.all_specializations()}
        except Exception:
            subclasses = set()
        triples.append((ctx.name, m.group("attr"), c.name, subclasses))
    return triples


def _note_present_regex_validations(tasks: list, domain_model) -> list:
    """Annotate (never drop) a task that asks to validate an attribute the
    model already enforces via a successfully-converted OCL regex invariant.

    Example: a task re-asks for Person email/phone validation while the
    model's validEmail/validPhone invariants already convert and the
    generated PersonCreate already carries their ``@field_validator``
    (inherited by its subclass schemas).

    Kept as an ANNOTATION, not a drop: the same task may bundle a genuine
    requirement the model does NOT carry (e.g. "enforce Person
    identifyingNumber uniqueness"), and dropping the whole task would
    silently discard it.
    """
    if domain_model is None:
        return tasks
    try:
        triples = _present_regex_validations(domain_model)
        rejected = _rejected_constraint_names(domain_model)
    except Exception:
        return tasks
    if not triples:
        return tasks

    noted: list = []
    for task in tasks:
        if not isinstance(task, str) or _mentions_rejected_constraint(task, rejected):
            noted.append(task)
            continue
        hit = None
        for sentence in _sentences(task):
            for cls_name, attr_name, constraint_name, subclasses in triples:
                if re.search(rf"\b{re.escape(constraint_name)}\b", sentence, re.IGNORECASE):
                    hit = (cls_name, attr_name, constraint_name)
                    break
                if not re.search(rf"\b{re.escape(attr_name)}\b", sentence, re.IGNORECASE):
                    continue
                if not _REGEX_VALIDATION_MARKER_RE.search(sentence):
                    continue
                names = {cls_name} | subclasses
                if any(re.search(rf"\b{_class_name_pattern(n)}\b", sentence) for n in names):
                    hit = (cls_name, attr_name, constraint_name)
                    break
            if hit:
                break
        if hit is None:
            noted.append(task)
            continue
        cls_name, attr_name, constraint_name = hit
        noted.append(
            f"{task.rstrip()} (NOTE: {cls_name}.{attr_name} already carries "
            f"the OCL invariant '{constraint_name}'; the generated Pydantic Create "
            "model already enforces it with a @field_validator - verify it in the "
            "generated code before re-adding it.)"
        )
        logger.info(
            "Gap sanitizer annotated already-validated attribute task (%s.%s): %r",
            cls_name, attr_name, task[:100],
        )
    return noted


_ENFORCED_INVARIANT_NOTE = "the generated request schemas already enforce the model invariant"


def _note_enforced_invariants(tasks: list, enforced: dict, domain_model) -> list:
    """Annotate (never drop) a task that names an invariant of the model for which the generated
    request schemas hold a validator (``enforced``: {schema file: names}, read from the generated
    files by ``prompt_builder.enforced_invariants``).

    Real plans of 25 December 2026 (bench case 2): "Enforce model constraint endAfterStart ... in
    pydantic_classes.py BookingCreate and in the update path; add it only if missing" and the same
    for positiveRate, in two of four runs, while ``validate_endAfterStart`` was in the generated
    schema that create, bulk create and update all read. The match is the invariant's own name, a
    word of the model, never the task's wording. A task may hold other work, so it is kept; a name
    the generator rejected is not in ``enforced``, and a task that names one is left alone, as in
    the other families. A task the regular-expression family annotated is not annotated twice.
    """
    names = {name: rel for rel, listed in enforced.items() for name in listed}
    if not names:
        return tasks
    try:
        rejected = _rejected_constraint_names(domain_model) if domain_model is not None else set()
    except Exception:
        rejected = set()
    noted: list = []
    for task in tasks:
        if (not isinstance(task, str) or _mentions_rejected_constraint(task, rejected)
                or "already carries the OCL invariant" in task or _ENFORCED_INVARIANT_NOTE in task):
            noted.append(task)
            continue
        hits = [name for name in sorted(names) if re.search(rf"\b{re.escape(name)}\b", task)]
        if not hits:
            noted.append(task)
            continue
        listed = ", ".join(f"'{name}'" for name in hits)
        files = ", ".join(sorted({names[name] for name in hits}))
        noted.append(
            f"{task.rstrip()} (NOTE: {_ENFORCED_INVARIANT_NOTE}{'s' if len(hits) > 1 else ''} {listed} "
            f"with a validator in {files}, {VALIDATED_WHERE}; add nothing for it there, "
            "and drop this task as already done if nothing else remains.)"
        )
        logger.info("Gap sanitizer annotated a task for an invariant the schemas enforce (%s): %r",
                    listed, task[:100])
    return noted


# Sentences that plausibly name a starting/initial state ("begins",
# "starts out", "initially", "by default", "not set by hand").
_INITIAL_STATE_MARKER_RE = re.compile(
    r"\b(?:starts?|begins?|beginning|initial(?:ly)?|by\s+default|"
    r"default(?:s)?\s+to|not\s+set\s+by\s+hand)\b",
    re.IGNORECASE,
)

# Types the generator (sql_alchemy/templates/helpers.py.j2) already defaults a
# required derived attribute to on INSERT, because the type has an unambiguous
# zero. An enum has none, so its column is emitted nullable instead: the app is
# constructible, but the initial state is still open and only the spec knows it.
_SERVER_DEFAULTABLE_TYPES = {"int", "float", "str", "string", "bool"}


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text or "") if s.strip()]


def _literal_tokens(literal: str) -> list[str]:
    return re.findall(r"[a-z]+", literal.lower())


def _find_initial_state_quote(
    instructions: str, literals: list[str],
) -> tuple[str, str] | None:
    """The spec's own sentence naming one of ``literals`` as the starting value.

    Requires BOTH an initial-state marker word and every token of the
    literal's name (``NOT_ARRIVED`` -> "not", "arrived") in the same
    sentence — loose enough to match "not yet arrived" against NOT_ARRIVED,
    strict enough that an unrelated mention of e.g. "cancelled" elsewhere in
    the spec is not mistaken for the starting state.
    """
    for sentence in _sentences(instructions):
        if not _INITIAL_STATE_MARKER_RE.search(sentence):
            continue
        low_tokens = set(re.findall(r"[a-z]+", sentence.lower()))
        for literal in literals:
            tokens = _literal_tokens(literal)
            if tokens and all(tok in low_tokens for tok in tokens):
                return sentence, literal
    return None


def _derived_enum_task_text(
    cls_name: str, attr_name: str, enum_name: str, literals: list[str],
    found: tuple[str, str] | None,
) -> str:
    lits = ", ".join(literals)
    if found:
        sentence, literal = found
        resolution = (
            f"THE SPEC NAMES IT: \"{sentence}\" — set the initial value to "
            f"{enum_name}.{literal}."
        )
    else:
        resolution = (
            "Re-read the user's specification for the sentence that names "
            f"the starting state of {cls_name}.{attr_name} and use that "
            "value — do not guess."
        )
    return (
        f"{cls_name}.{attr_name} is a derived, required {enum_name} "
        "attribute with no default and no server-side initial value: an "
        f"enum has no unambiguous zero, so {enum_name}'s first-declared "
        f"literal ({literals[0]}) is only declaration order, not a "
        "decision, and the generator left the column nullable rather than "
        f"invent one. Creates therefore succeed, but every new {cls_name} "
        f"starts with no {attr_name} at all — a state the spec does not "
        "describe, and one that no status check will match. THE SPEC DECIDES "
        f"the initial value here, NOT the model. {resolution} Close this "
        f"in the generated code: give {cls_name}.{attr_name} that value "
        f"wherever a {cls_name} row is created (ORM column default or the "
        f"creation service), so every new {cls_name} starts in that state "
        f"without the client sending {attr_name}. Available literals: {lits}."
    )


def _note_derived_enum_initial_state(domain_model, instructions: str) -> list[str]:
    """Harness-owned tasks for a derived enum attribute the generator left unset.

    When the model and the user's spec disagree, the Spec-Driven Agent closes
    the gap in the GENERATED CODE — it does not wait for a planner call to
    notice, and it does not ship the model's silence as if it were a
    decision.

    A required derived attribute with an unambiguous zero (int/float/str/bool)
    gets a server-side default at INSERT time; an enum has no zero, so its
    column is emitted nullable instead — "use the first literal" could ship
    every new booking already CHECKED_IN while the spec says a booking
    "starts out with the guests not yet arrived". Nullable keeps the app
    constructible without inventing that state, but it does not supply it:
    the row starts with no status, so this task remains the only stage that
    holds the spec text and the model side by side and can say what it is.

    Only the genuinely open case is flagged: derived, required (not
    optional, not the id), no explicit default already on the model, and
    typed as an enumeration — the one type the generator could not default
    to a zero. A derived int/float/str/bool attribute needs nothing here.
    """
    if domain_model is None:
        return []
    try:
        classes = list(domain_model.get_classes())
        enums = {e.name: e for e in domain_model.get_enumerations()}
    except Exception:
        return []
    if not enums:
        return []

    tasks: list = []
    for cls in sorted(classes, key=lambda c: c.name):
        for attr in sorted(getattr(cls, "attributes", None) or [], key=lambda a: a.name):
            if not getattr(attr, "is_derived", False):
                continue
            if getattr(attr, "is_id", False) or getattr(attr, "is_optional", False):
                continue
            if getattr(attr, "default_value", None) is not None:
                continue
            type_name = getattr(getattr(attr, "type", None), "name", None)
            if type_name in _SERVER_DEFAULTABLE_TYPES:
                continue
            enum = enums.get(type_name)
            if enum is None:
                continue
            # Declaration order, not alphabetical: the task text below calls
            # literals[0] the "first-declared" literal, and a name sort makes
            # that claim false exactly when it matters (CANCELLED before
            # SCHEDULED).
            literals = [lit.name for lit in ordered_literals(enum)]
            if not literals:
                continue
            found = _find_initial_state_quote(instructions, literals)
            tasks.append(_derived_enum_task_text(cls.name, attr.name, type_name, literals, found))
    return tasks


def derived_attributes(domain_model) -> list[tuple]:
    """``(class, attribute)`` of each derived attribute the scaffold leaves at its default
    (:func:`derived_attribute_tasks`), by class and attribute name."""
    if domain_model is None:
        return []
    enums = {enum.name for enum in domain_model.get_enumerations()}
    return [(cls, attr) for cls in sorted(domain_model.get_classes(), key=lambda c: c.name)
            for attr in sorted(cls.attributes, key=lambda a: a.name)
            if attr.is_derived and not attr.is_id and attr.type.name not in enums]


def derived_attribute_tasks(domain_model) -> list[str]:
    """The one task that names every derived attribute the scaffold does not compute.

    The generators keep a derived attribute at its default (a column with a
    constant default, sql_alchemy/templates/helpers.py.j2, or a field of an
    in-memory record); computing it is left to the agent. A derived enumeration
    is a state the app moves, not a value to compute:
    ``_note_derived_enum_initial_state`` covers it.
    """
    derived = [f"{cls.name}.{attr.name}" for cls, attr in derived_attributes(domain_model)]
    if not derived:
        return []
    many = len(derived) > 1
    return [
        f"Compute the model's derived attribute{'s' if many else ''} {', '.join(derived)}: nothing in "
        f"the scaffold computes {'them, so each' if many else 'it, so it'} keeps its default value. "
        f"Derive {'each' if many else 'it'} from the data it depends on whenever its record is read, or "
        "update it in every write that changes that data, and never accept it from the client."
    ]


# File paths named inside a task: a dotted basename, optionally preceded
# by directory segments. Restricted to extensions the generators actually
# emit so prose like ``domain_model.get_classes`` or a bare ``Booking.`` is
# not mistaken for a file. A name after ``*`` is the tail of a glob
# (``routers/*_methods.py``), not a file.
_TASK_PATH_RE = re.compile(
    r"(?<![\w/\\.*])((?:[\w.\-]+[/\\])*[\w.\-]+"
    r"\.(?:py|tsx|ts|jsx|js|css|scss|html|json|ya?ml|md|sql|txt|toml|cfg|ini|sh))"
    r"(?![\w/\\])",
    re.IGNORECASE,
)
# Minimum shared basename prefix before one file is offered as the "nearest"
# candidate for another. Four characters keeps ``BookingForm`` -> ``Booking``
# while rejecting ``Bill`` -> ``Booking``.
_NEAREST_PREFIX_CHARS = 4
_MAX_NEAREST = 2


def _nearest_existing(path: str, workspace_files: list[str]) -> list[str]:
    """Real files whose name plausibly answers ``path``.

    Same extension and a shared basename-stem prefix, longest first — the
    planner's invented ``BookingForm.tsx`` resolves to the real
    ``pages/Booking.tsx`` this way.
    """
    base = path.rsplit("/", 1)[-1]
    stem, _, ext = base.rpartition(".")
    stem = stem.lower()
    scored: list[tuple[int, str]] = []
    for real in workspace_files:
        real_base = real.rsplit("/", 1)[-1]
        real_stem, _, real_ext = real_base.rpartition(".")
        if real_ext.lower() != ext.lower():
            continue
        real_stem = real_stem.lower()
        shared = 0
        for a, b in zip(stem, real_stem):
            if a != b:
                break
            shared += 1
        if shared >= _NEAREST_PREFIX_CHARS:
            scored.append((shared, real))
    scored.sort(key=lambda s: (-s[0], s[1]))
    return [real for _, real in scored[:_MAX_NEAREST]]


def _normalize_task_path(path: str) -> str:
    """``/``-separated, without a leading ``./`` (a dot-directory keeps its dot)."""
    return re.sub(r"^(?:\./)+", "", path.replace("\\", "/"))


def task_paths(text: str) -> list[str]:
    """The file paths a task's text names, normalised, in order of first mention."""
    return list(dict.fromkeys(_normalize_task_path(token) for token in _TASK_PATH_RE.findall(text)))


def _resolve_task_paths(tasks: list, workspace_files: list) -> list:
    """Repair the file paths a task list names, against the real tree.

    Planners invent plausible paths (``frontend/src/components/BookingForm.tsx``
    when the screen is ``frontend/src/pages/Booking.tsx``), and Phase 2 then
    burns turns on failed reads and repeated searches.

    Two deterministic repairs, no LLM call:

    * a path whose suffix matches exactly ONE real file is rewritten to it
      (the planner routinely drops the ``web_app/`` prefix);
    * a path matching NO real file keeps its task — "create this file" is
      legitimate work — but is annotated with that fact and the nearest real
      candidates, which is what stops the hunt.

    An ambiguous suffix is left alone: guessing between two real files is
    worse than leaving the model to look.
    """
    if not workspace_files:
        return tasks

    real = {_normalize_task_path(f) for f in workspace_files}
    by_suffix: dict[str, set] = {}
    for full in real:
        parts = full.split("/")
        for i in range(len(parts)):
            by_suffix.setdefault("/".join(parts[i:]), set()).add(full)

    repaired: list = []
    for task in tasks:
        text = task
        missing: list[str] = []
        for token in dict.fromkeys(_TASK_PATH_RE.findall(task)):
            norm = _normalize_task_path(token)
            if norm in real:
                continue
            matches = by_suffix.get(norm, set())
            if len(matches) == 1:
                target = next(iter(matches))
                # Whole tokens only: a plain replace would also rewrite the
                # tail of a right path that ends in this token.
                text = re.sub(rf"(?<![\w/\\.]){re.escape(token)}(?![\w/\\])", lambda _: target, text)
                logger.info(
                    "Gap sanitizer repaired task path %r -> %r", token, target
                )
            elif not matches:
                missing.append(norm)
        if missing:
            notes = []
            offered = False
            for path in missing:
                nearest = _nearest_existing(path, sorted(real))
                offered = offered or bool(nearest)
                notes.append(
                    f"{path} does not exist in the workspace"
                    + (f" (nearest existing: {', '.join(nearest)})" if nearest else "")
                )
            # Creating comes first: the task may be the one that adds the file.
            text = f"{text.rstrip().rstrip('.')}. NOTE: " + "; ".join(notes) + (
                ". Create a missing file if this task adds it"
                + ("; otherwise make the change in the nearest existing file named above" if offered else "")
                + ". Do not search for it."
            )
            logger.info(
                "Gap sanitizer flagged unresolved path(s) %s in task: %r",
                missing, task[:100],
            )
        repaired.append(text)
    return repaired


# The creation verb, optional articles, then the class name - whose camel
# humps may be split in prose ("booked room", "booked_room").
_CREATE_VERB = r"\bcreat(?:e|es|ed|ing|ion)(?:[\s_-]+(?:a|an|the|new|each|every|of))*[\s_-]+"


def _class_name_pattern(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", lambda _: r"[\s_-]*", re.escape(name))


def _note_dependent_rule_placement(tasks: list, domain_model) -> list:
    """Tell a create-time task about rows that cannot exist yet.

    A task like "validate in 'create_booking' that the guests do not exceed
    the sum of room capacities across all BookedRooms" fails at insert time:
    a BookedRoom needs a Booking id, so none exist yet, capacity is 0 and
    every create is rejected.

    The dependency is in the model. For a task that creates X and names a
    class whose rows require an X, say where the rule can hold. The rule
    itself stays - only its placement is corrected.
    """
    if domain_model is None:
        return tasks
    try:
        needs = domain_model._mandatory_dependencies()
    except Exception:
        return tasks
    dependents: dict[str, set] = {}
    for cls, required in needs.items():
        for parent in required:
            if parent != cls:
                dependents.setdefault(parent, set()).add(cls)
    if not dependents:
        return tasks

    noted: list = []
    for task in tasks:
        text = task
        squashed = re.sub(r"[\s_-]+", "", task.lower())
        for parent in sorted(dependents):
            name = _class_name_pattern(parent)
            creates_parent = re.search(
                rf"{_CREATE_VERB}{name}\b|\b{name}[\s_-]*creat(?:e|ion)\b|\bpost\s+/{name}/?",
                task, re.IGNORECASE,
            )
            if not creates_parent:
                continue
            named = sorted(c for c in dependents[parent] if c.lower() in squashed)
            if not named:
                continue
            rows = " or ".join(named)
            text = (
                f"{text.rstrip().rstrip('.')}. NOTE: no {rows} row can exist before "
                f"the {parent} it requires, so a {parent} being created has none - a "
                f"rule about them cannot be checked while creating the {parent} "
                f"without rejecting every request. Enforce it where {rows} rows are "
                f"created, updated or deleted (and when the {parent} is updated), "
                f"or create them inline in the same request."
            )
            logger.info(
                "Gap sanitizer noted dependent-row placement (%s) in task: %r",
                parent, task[:100],
            )
            break
        noted.append(text)
    return noted


_RELATIONSHIP_MARKER_RE = re.compile(
    r"\b(?:relationship|reference|cardinalit\w*|association|valid\s+\w+)\b",
    re.IGNORECASE,
)

# A rule that aggregates or compares ACROSS related rows (a capacity sum, an
# overlap check) is not the plain existence/cardinality guard the router
# already emits, even when it is phrased through a real association name.
# The planner often re-describes a REJECTED constraint ("does not exceed the
# combined capacity of all rooms") without naming it, so the name-based
# ``_mentions_rejected_constraint`` guard alone does not catch it - this
# catches it on the shape of the rule instead.
_AGGREGATE_RULE_MARKER_RE = re.compile(
    r"\b(?:capacity|occupancy|overlap\w*|exceed\w*|combined|aggregate|sum)\b",
    re.IGNORECASE,
)


def _relationship_names_by_class(domain_model) -> dict:
    """class name -> relationship identifiers reachable FROM it: each
    sibling end's role name (the field the generator puts on this class's
    own Create schema) plus the association's own name - how these tasks
    usually refer to it, even when that differs from the generated field
    (the 'handledBy' association's own field on Booking is 'employee')."""
    names: dict = {}
    for assoc in getattr(domain_model, "associations", None) or []:
        ends = list(getattr(assoc, "ends", None) or [])
        if len(ends) != 2:
            continue
        for i, end in enumerate(ends):
            other = ends[1 - i]
            cls_name = getattr(getattr(end, "type", None), "name", None)
            if not cls_name:
                continue
            bucket = names.setdefault(cls_name, set())
            if getattr(other, "name", None):
                bucket.add(other.name.lower())
            # An association named after this class is not told apart from the
            # class itself in a sentence; the other class still reaches it by that name.
            if getattr(assoc, "name", None) and assoc.name.lower() != cls_name.lower():
                bucket.add(assoc.name.lower())
    return names


def _note_present_relationships(tasks: list, domain_model) -> list:
    """Annotate (never drop) a task that asks to validate an association
    end / relationship reference the model already declares.

    Example: "Ensure the '<end>' relationship in Booking enforces that ... is
    a valid ... in the create_booking endpoint", when the generated router
    already has the 400/404 existence check and the minimum-cardinality check
    for that end, emitted from the model's multiplicities. Such tasks occupy
    a checklist slot for work that is already done.

    Kept as an ANNOTATION rather than a drop: the evidence that the router
    already enforces it is a property of a SPECIFIC generator's template
    (``router.py.j2``, used by the web-app/FastAPI/REST-API generators), not
    a fact derivable from the domain model alone for every generator (e.g.
    Django, or a from-scratch build), and the wording of these tasks is far
    less uniform than the enumeration or attribute families - some ask for
    more than existence (a business-specific check a plain ID-existence
    guard would not cover).
    """
    if domain_model is None:
        return tasks
    try:
        classes = list(domain_model.get_classes())
        rel_names = _relationship_names_by_class(domain_model)
        rejected = _rejected_constraint_names(domain_model)
    except Exception:
        return tasks
    if not rel_names:
        return tasks

    noted: list = []
    for task in tasks:
        if not isinstance(task, str) or _mentions_rejected_constraint(task, rejected) \
                or _AGGREGATE_RULE_MARKER_RE.search(task):
            noted.append(task)
            continue
        hit = None
        for sentence in _sentences(task):
            if not _RELATIONSHIP_MARKER_RE.search(sentence):
                continue
            for cls in _mentioned_classes(sentence, classes):
                idents = rel_names.get(cls.name)
                if not idents:
                    continue
                low = sentence.lower()
                match = next(
                    (rel for rel in sorted(idents) if re.search(rf"\b{re.escape(rel)}\b", low)), None,
                )
                if match:
                    hit = (cls.name, match)
                    break
            if hit:
                break
        if hit is None:
            noted.append(task)
            continue
        cls_name, rel_name = hit
        noted.append(
            f"{task.rstrip()} (NOTE: '{rel_name}' is a relationship the "
            f"model already declares on {cls_name}. A deterministically generated "
            "router typically already enforces existence and minimum-cardinality "
            "checks for it from the model's multiplicities - verify in the "
            "generated router before re-implementing this.)"
        )
        logger.info(
            "Gap sanitizer annotated already-declared relationship task (%s.%s): %r",
            cls_name, rel_name, task[:100],
        )
    return noted


def _call_planner(llm_client, user_prompt: str, can_call: Callable[[], bool] | None,
                  system: str, tool: dict[str, Any] = _SUBMIT_TASKS_TOOL) -> list | None:
    """Run the planning call: cheap model first, primary on error, one
    repair retry on an unparseable reply. Returns the raw task list or
    ``None`` on failure, or once ``can_call`` refuses a call."""
    structured = _chat_supports_kwargs(llm_client, "force_tool", "model_override")
    planning_model = getattr(llm_client, "planning_model", None) if structured else None

    def _refused(call: str) -> bool:
        if can_call is None or can_call():
            return False
        logger.warning("Gap analyzer: %s not sent (stopped or budget exhausted); no checklist", call)
        return True

    def _chat(prompt: str, model_override: str | None):
        messages = [{"role": "user", "content": prompt}]
        tools = [tool] if structured else []
        # Raises ContextBudgetExceeded, unsent, when a known served window cannot hold it.
        with fitted_output(llm_client, system, tools, messages, model_override):
            if structured:
                return llm_client.chat(
                    system=system,
                    messages=messages,
                    tools=tools,
                    force_tool="submit_tasks",
                    model_override=model_override,
                )
            return llm_client.chat(system=system, messages=messages, tools=tools)

    response = None
    if _refused("the planning call"):
        return None
    try:
        response = _chat(user_prompt, planning_model)
    except Exception as first_error:
        if planning_model:
            # The cheap sibling may not exist on this gateway — retry
            # once on the primary model before giving up.
            logger.info(
                "Gap analyzer: planning model %r failed; retrying on primary",
                planning_model,
            )
            if _refused("the primary fallback"):
                return None
            try:
                response = _chat(user_prompt, None)
            except Exception as error:
                logger.warning("Gap analyzer LLM call failed; no checklist: %s", error)
                return None
        else:
            logger.warning("Gap analyzer LLM call failed; no checklist: %s", first_error)
            return None

    tasks = _extract_tasks(response)
    if tasks is not None:
        return tasks

    # One repair retry: tell the model exactly what was wrong.
    repair_prompt = (
        f"{user_prompt}\n\n"
        "Your previous reply could not be parsed. Reply with ONLY a JSON "
        'array of {"task": ..., "kind": ...} objects (or call the submit_tasks '
        "tool). No prose, no markdown."
    )
    if _refused("the repair retry"):
        return None
    try:
        response = _chat(repair_prompt, planning_model)
        tasks = _extract_tasks(response)
    except Exception:
        logger.warning("Gap analyzer repair retry failed; trying plain-JSON fallback")
        tasks = None
    if tasks is not None:
        return tasks
    if not structured:
        # The repair retry already was a plain call; a third would be identical.
        logger.warning("Gap analyzer unparseable after repair retry; no checklist")
        return None

    # Final fallback, NO tools: some OpenAI-compatible gateways (ollama
    # for certain models, e.g. devstral) reject a FORCED tool_choice with
    # an error even though ordinary tool calling works, which would drop
    # the checklist (and with it the end_turn gate). A plain call asking for
    # a bare JSON array sidesteps the gateway quirk entirely.
    if _refused("the plain fallback"):
        return None
    try:
        response = llm_client.chat(
            system=system,
            messages=[{"role": "user", "content": repair_prompt}],
            tools=[],
        )
        tasks = _extract_tasks(response)
    except Exception:
        tasks = None
    if tasks is None:
        logger.warning("Gap analyzer unparseable after plain fallback; no checklist")
    return tasks


def _extract_tasks(response: dict[str, Any]) -> list | None:
    """Pull the task list from a planner response.

    Prefers the forced ``submit_tasks`` tool_use block; falls back to
    parsing a JSON array out of the text (for providers/gateways that
    ignore ``tool_choice``)."""
    if not isinstance(response, dict):
        return None
    for block in response.get("content", []):
        block_type = getattr(block, "type", None) or (
            block.get("type") if isinstance(block, dict) else None
        )
        if block_type != "tool_use":
            continue
        name = getattr(block, "name", None) or (
            block.get("name") if isinstance(block, dict) else None
        )
        if name != _SUBMIT_TASKS_TOOL["name"]:
            continue
        payload = getattr(block, "input", None) or (
            block.get("input") if isinstance(block, dict) else None
        )
        if isinstance(payload, dict) and isinstance(payload.get("tasks"), list):
            return payload["tasks"]
    return _parse_task_array(_extract_text(response))


def _chat_supports_kwargs(llm_client, *names: str) -> bool:
    """True when ``llm_client.chat`` accepts every kwarg in ``names``.

    Older/mock clients with a positional ``chat(system, messages,
    tools)`` signature get the legacy free-text protocol."""
    try:
        sig = inspect.signature(llm_client.chat)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return all(n in params for n in names)


def _emit_phase_details(
    callback: Callable[[str, str], None] | None,
    tasks: list[str],
    fallback_label: bool = False,
    generator_failure: str | None = None,
    modify_mode: bool = False,
) -> None:
    """Best-effort: surface the gap task list to the SSE consumer.

    Builds a markdown bullet list from the tasks so the run card
    can render it behind a chevron. Silently no-ops if the callback
    raises — the gap analyser must never break the run.
    """
    if callback is None:
        return
    try:
        if not tasks:
            return
        if fallback_label:
            if modify_mode:
                details = (
                    "Editing the existing app in place — the deterministic "
                    "generator is skipped so your current code is preserved."
                )
            elif generator_failure:
                details = (
                    f"The deterministic generator failed ({generator_failure}). "
                    "The LLM will scaffold the entire codebase from the "
                    "domain model."
                )
            else:
                details = (
                    "No deterministic generator ran. The LLM will scaffold the "
                    "entire codebase from the domain model."
                )
        else:
            bullets = "\n".join(f"- {t}" for t in tasks)
            details = (
                f"Identified {len(tasks)} task"
                f"{'s' if len(tasks) != 1 else ''} for the customise loop:\n\n"
                f"{bullets}"
            )
        callback("gap", details)
    except Exception:
        logger.debug("on_phase_details callback raised; ignoring", exc_info=True)


# ----------------------------------------------------------------------
# Prompt construction
# ----------------------------------------------------------------------


_FIXED_STACK_RULE = (
    "  * The scaffold's framework is FIXED — it is the stack named in the "
    "inventory. NEVER propose switching frameworks (e.g. FastAPI→Flask), "
    "deleting the scaffold, or removing the generated frontend. Every task "
    "EXTENDS the existing stack, even when the user named a different "
    "framework or language: implement the requested behavior in the "
    "scaffold's stack. Label each task's kind honestly: a task labelled "
    "removes_scaffold or switches_framework is dropped.\n"
)
# In its place when the request turns the app into something else: a replaced part ...
_REPLACED_STACK_RULE = (
    "  * The request changes what the app is or its stack. Plan the parts it "
    "replaces or adds in the stack the user named, then deleting the old part "
    "once the new one works. Every part the request does not replace keeps its "
    "framework: plan no work there.\n"
)
# ... or new software beside the existing project.
_NEW_BESIDE_RULE = (
    "  * The user wants new software next to the existing project: plan it in the "
    "stack the user named or the standard one for it, reusing the existing logic "
    "and API where they fit. A task labelled removes_scaffold is dropped.\n"
)

_SYSTEM_PROMPT = (
    "You are a senior engineer scoping a customisation pass on top of a "
    "deterministically generated codebase. You have the full domain model "
    "(JSON), the file inventory the generator produced, and the user's "
    "request. Your job is to produce a tight, actionable task list for the "
    "coding agent that runs next and edits, tests and checks off each task.\n\n"
    "Task-list rules:\n"
    "  * Each task is one line, imperative, scoped to a single file or a "
    "small coherent change.\n"
    "  * Anchor every task to a SPECIFIC model element (class, attribute, "
    "relationship, OCL constraint) or a SPECIFIC line in the user's request. "
    "If you can't tie a task to one of those, drop it.\n"
    f"{_FIXED_STACK_RULE}"
    "  * Skip anything the generator already provided correctly.\n"
    "  * Never target the generated API client (src/api/generated/): "
    "regeneration writes it and the write tools refuse it. A route it lacks "
    "is called with its apiRequest from a page or another module.\n"
    "  * Use the ACTION IMPLEMENTATION INVENTORY to locate actual operation "
    "handlers. A modeled method may still be an HTTP 501 placeholder. Put "
    "action work in its real handler (or wire the handler to a service), not "
    "only in the ORM. Preserve bodies already supplied by the model unless "
    "the request requires changing them. Unresolved handlers also receive "
    "harness-owned tasks independently of your list.\n"
    "  * CRITICAL — what the deterministic generator does NOT produce: it "
    "cannot invent behavior from method signatures alone. It emits the data "
    "model's structure, basic CRUD endpoints/screens, and any explicit method "
    "bodies supplied in the model. "
    "If, and only if, the user's own words asked for one of the following, "
    "check whether it is missing from the scaffold and emit a concrete task "
    "for each missing one: authentication, login/registration, "
    "JWT/session/token handling, authorization, roles/permissions, security, "
    "payments, email, file upload, custom business logic, custom UI "
    "styling/theming/colours, third-party integrations. Never propose one "
    "the request did not mention.\n"
    "  * CRITICAL — THE DOMAIN MODEL IS NOT THE SPEC. It was produced by an "
    "earlier modelling step that routinely loses what the user stated in "
    "prose: operations, status vocabularies, validity rules, and facts that "
    "belong to a relationship rather than to either entity. The USER REQUEST "
    "is the authority; the model is only what survived. Anything the request "
    "names that is ABSENT from the model is absent from the generated code "
    "too, and no later stage will notice — you are the only step that sees "
    "both. Emit a task for each one, naming the exact words the user used.\n"
    "  * You may skip tests/Docker/CI unless the user explicitly asked for "
    "them.\n"
    "  * Return an EMPTY array ONLY when the scaffold genuinely and fully "
    "covers the request — i.e. a plain CRUD API/UI over exactly the model "
    "with no extra features requested. An empty array skips the coding "
    "pass, so if you cannot tell whether the scaffold already does "
    "something the request names, add a task for it.\n"
    f"  * Hard cap: {_MAX_TASKS} tasks. Prioritise correctness over completeness.\n\n"
    "Call the submit_tasks tool with your final list. If tool calling is "
    "unavailable, return ONLY a JSON array of {\"task\": ..., \"kind\": ...} "
    "objects (kind: change, removes_scaffold or switches_framework) — no prose, "
    "no markdown."
)


_SCRATCH_SYSTEM_PROMPT = (
    "You are a senior engineer planning a project written from scratch: no "
    "generator ran and there is no code yet. You have the domain model (JSON) "
    "and the user's request, whose requirements are numbered R1, R2, ... Plan the "
    "few steps in which the coding agent that runs next builds it. That agent has "
    "the request, the requirements and the model: do not repeat them.\n\n"
    "Rules:\n"
    f"  * As few steps as the work allows, at most {_MAX_SCRATCH_STEPS}, in build order. A step is one part "
    "of the software people or programs can use, with the files, data and rules it "
    "needs; one line, imperative. Project set-up belongs to the first step, building "
    "and trying the result to the last: neither is a step of its own.\n"
    "  * requirements: the numbers of the R lines a step delivers. Every R line "
    "belongs to one step and every step delivers at least one; leave it empty only "
    "when the request has no R lines.\n"
    "  * Build exactly what the user wants built, in the stack they named. When "
    "they named none, the first step names the most standard one for it and "
    "every step keeps to it. Never add a web frontend, a server or a second "
    "framework the request does not ask for: label such a step "
    "switches_framework, and it is dropped.\n"
    "  * Together the steps cover the whole model and everything the request "
    "names. Where the two disagree, the request wins.\n"
    "  * Propose nothing the request does not mention: no authentication, "
    "payments, tests, Docker or CI unless it does.\n\n"
    "Call the submit_tasks tool with your final list. If tool calling is "
    "unavailable, return ONLY a JSON array of {\"task\": ..., \"kind\": ..., "
    "\"requirements\": [...]} objects (kind: change or switches_framework) — no "
    "prose, no markdown."
)


def _target_line(target: Target | None, previous_target: Target | None = None) -> str:
    """What the user wants built, for the planner; empty when the target is unknown."""
    if target is None or not target.description:
        return ""
    built = target.description + (
        f", not the existing {previous_target.description or previous_target.kind}" if previous_target else "")
    if target.is_web_app:
        # The harness seeds that item itself (orchestrator._deterministic_gap_tasks).
        return (f"WHAT THE USER WANTS BUILT: {built} (a web app used through screens). "
                "If the inventory has no frontend, the coding agent already has a task to build it with "
                "a screen per entity: add UI tasks only for what the request names beyond that.\n\n")
    ui = "used through screens" if target.has_user_interface else "no user interface"
    return f"WHAT THE USER WANTS BUILT: {built} ({ui}).\n\n"


def _notes_block(assistant_notes: str) -> str:
    # Not the user's words: a feature named only here is no task (r9/r11/r12-p61 got auth tasks from them).
    return (f"ASSISTANT'S NOTES (context for how to build what the request names; NOT the user's words "
            f"and never a source of tasks the request does not name):\n{assistant_notes}\n\n"
            if assistant_notes else "")


def _links_block(domain_model) -> str:
    """The associations with their multiplicities, which a cut model JSON can lose, and that they stand."""
    lines = association_lines(domain_model)
    if not lines:
        return ""
    return ("LINKS THE USER DREW (`A.b [0..*]`: each A has any number of b):\n"
            + _clip("\n".join(f"- {line}" for line in lines), _MAX_LINKS_CHARS, "links")
            + "\nThey stand as drawn: no task gives one another number, unless the user's own words ask for that "
              "number. A requirement such as 'topics belong to a course' asks for no change: the link as drawn "
              "meets it.\n\n")


def _build_user_prompt(
    instructions: str,
    generator_used: str,
    model_json: str,
    inventory: str,
    action_inventory: str = "",
    target_line: str = "",
    assistant_notes: str = "",
    links: str = "",
) -> str:
    # Only derived inventories are clipped; user requirements must not disappear.
    inventory_clipped = _clip(inventory, _MAX_INVENTORY_CHARS, "inventory")
    actions_clipped = _clip(action_inventory, _MAX_ACTION_INVENTORY_CHARS, "action inventory")
    return (
        f"USER REQUEST:\n{instructions}\n\n"
        f"{_notes_block(assistant_notes)}"
        f"{target_line}"
        f"DETERMINISTIC GENERATOR THAT RAN: {generator_used}\n\n"
        f"DOMAIN MODEL (JSON):\n{model_json}\n\n{links}"
        f"FILE INVENTORY (paths + sizes):\n{inventory_clipped}\n\n"
        f"ACTION IMPLEMENTATION INVENTORY (source-derived):\n{actions_clipped}\n\n"
        "Work in two passes.\n\n"
        "PASS 1 — USER REQUEST vs DOMAIN MODEL. Re-read the request and "
        "enumerate every concrete thing it names:\n"
        "  - operations an entity must support (\"an order can be "
        "cancelled\", \"produces an invoice\") — one method each, using the "
        "user's own count and names;\n"
        "  - status or state vocabularies, INCLUDING the exact words used. "
        "Two independent dimensions of status are TWO enumerations, not one "
        "merged one, and the members are the user's words — never invented "
        "ones;\n"
        "  - rules, limits and validity conditions (\"must not exceed\", "
        "\"cannot overlap\", \"must be a valid ...\") — one enforced "
        "constraint each;\n"
        "  - facts that belong to a RELATIONSHIP rather than to either "
        "entity (\"the quantity of that product in that order\") — a "
        "link attribute, which needs its own table or column;\n"
        "  - screens, roles, integrations, styling.\n"
        "For each item, check whether it appears in the DOMAIN MODEL JSON "
        "above. Match on MEANING and on member sets, not on exact names: an "
        "enumeration whose literals are the vocabulary the request describes "
        "IS that element even when its name carries a prefix "
        "(OrderPaymentStatus for 'payment status'); the same goes for "
        "attributes and methods named with a prefix or different casing. "
        "Every item that does NOT appear is a gap the modelling step "
        "lost: emit a task stating the exact names and values from the "
        "request, and where in the stack to add them.\n\n"
        "PASS 2 — DOMAIN MODEL vs FILE INVENTORY. What the model does carry "
        "but the scaffold did not implement, plus anything the request asks "
        "for that the deterministic generator never emits.\n\n"
        f"Then submit the combined list as at most {_MAX_TASKS} "
        '{"task", "kind"} objects (kind: change, removes_scaffold or '
        "switches_framework), Pass-1 gaps FIRST — they are invisible "
        "everywhere else. Tie every task to either a specific model element "
        "or a specific line of the user's request. Submit an empty array "
        "only if the scaffold "
        "already covers the request in full."
    )


def _clip(text: str, limit: int, label: str) -> str:
    if not isinstance(text, str):
        return ""
    if len(text) <= limit:
        return text
    head = text[:limit]
    return f"{head}\n…[{label} truncated at {limit} chars]"


def _planner_conversion_issue(issue: Any) -> Any:
    """A rejected-constraint diagnostic without the copies of its own expression.

    The converter sets ``original_text`` to the expression it parsed and quotes
    that expression again inside ``reason``; the planner needs it once.
    """
    if not isinstance(issue, dict) or not issue.get("expression"):
        return issue
    expression = issue["expression"]
    compact = {key: value for key, value in issue.items()
               if not (key == "original_text" and value == expression)}
    if isinstance(compact.get("reason"), str):
        compact["reason"] = compact["reason"].replace(f" in '{expression}'", "", 1)
    return compact


_LEFT_OUT_NOTE = ("Shortened for length. Left out here, but in the model and known to the coding agent: {}. "
                  "Never plan a task because one of these is missing here.")


def _class_line(cls: dict[str, Any]) -> str:
    """One class in one line: ``Order (of places): placed_on date, total float; methods: cancel, pay``."""
    link = f" (of {cls['association']})" if cls.get("association") else ""
    attributes = ", ".join(f"{a['name']} {a.get('type')}" for a in cls.get("attributes") or [])
    methods = "; methods: " + ", ".join(cls["methods"]) if cls.get("methods") else ""
    return f"{cls['name']}{link}: {attributes}{methods}"


def _safe_serialize_model(domain_model) -> str:
    """Best-effort JSON dump of the domain model.

    Returns ``"null"`` when there is no model (agent/state-machine runs)
    and an error sentinel when serialisation fails — never raises, since
    a failed gap analysis is recoverable but a crashed one isn't.

    Whatever happens, the returned string is ALWAYS valid JSON: when the
    full payload exceeds the budget it is pruned progressively
    (inherited members → method detail → attribute detail → a recap naming every
    element → bare class names) with an explicit ``"__truncated__": true`` marker
    and a note of what was left out, never raw-clipped into broken syntax.
    """
    if domain_model is None:
        return "null"
    try:
        data = serialize_domain_model(domain_model)
    except Exception:
        logger.warning("Gap analyzer: serialize_domain_model failed", exc_info=True)
        # Fall back to bare class names — better than nothing.
        fallback = {}
        issues = getattr(domain_model, "conversion_issues", None)
        if issues:
            fallback["conversion_issues"] = [_planner_conversion_issue(i) for i in issues]
        try:
            names = [c.name for c in domain_model.get_classes()]
            fallback["classes"] = [{"name": n} for n in names]
        except Exception:
            pass
        return json.dumps(fallback, default=str)

    if data.get("conversion_issues"):
        data = {**data, "conversion_issues": [_planner_conversion_issue(i) for i in data["conversion_issues"]]}

    def _dump(payload: Any) -> str:
        return json.dumps(payload, default=str, separators=(",", ":"))

    serialized = _dump(data)
    if len(serialized) <= _MAX_MODEL_JSON_CHARS:
        return serialized

    # What goes first is what costs the plan least. A name goes last: the planner asks for a task
    # for whatever the request names and the model does not.
    data = {**data, **{key: [dict(cls) for cls in data[key]]
                       for key in ("classes", "association_classes") if data.get(key)}}
    classes = [*data.get("classes", []), *data.get("association_classes", [])]

    def _shortened(payload: dict[str, Any], left_out: str) -> str:
        return _dump({"__truncated__": True, "__left_out__": _LEFT_OUT_NOTE.format(left_out), **payload})

    for cls in classes:
        cls.pop("inherited_attributes", None)
        cls.pop("inherited_methods", None)
    serialized = _shortened(data, "inherited members")
    if len(serialized) <= _MAX_MODEL_JSON_CHARS:
        return serialized

    for cls in classes:
        if cls.get("methods"):
            cls["methods"] = [method["name"] for method in cls["methods"]]
    serialized = _shortened(data, "inherited members and all of a method but its name")
    if len(serialized) <= _MAX_MODEL_JSON_CHARS:
        return serialized

    for cls in classes:
        if cls.get("attributes"):
            cls["attributes"] = [{"name": a["name"], "type": a.get("type")} for a in cls["attributes"]]
    details = "inherited members and all of a method and an attribute but its name and type"
    serialized = _shortened(data, details)
    if len(serialized) <= _MAX_MODEL_JSON_CHARS:
        return serialized

    recap = model_recap(data, set())
    recap.update({key: data[key] for key in ("constraints", "conversion_issues") if data.get(key)})
    recap.pop("association_classes", None)
    recap["classes"] = [_class_line(cls) for cls in classes]
    rules = {"constraints": [".".join(filter(None, (rule.get("context"), rule["name"])))
                             for rule in data["constraints"]]} if data.get("constraints") else {}
    names = {"classes": [cls["name"] for cls in classes]}
    for payload, left_out in (
            (recap, details),
            ({**recap, **rules}, f"{details}, and all of a rule but its name"),
            ({**recap, **rules, **names}, "attributes, methods, and all of a rule but its name")):
        serialized = _shortened(payload, left_out)
        if len(serialized) <= _MAX_MODEL_JSON_CHARS:
            return serialized

    # Last resort: bare class names — still valid JSON, never a raw clip.
    fallback = {"classes": [{"name": cls["name"]} for cls in classes], "__truncated__": True,
                "__left_out__": _LEFT_OUT_NOTE.format("everything but the names of the classes")}
    # Explicit model-loss diagnostics are obligations, not expendable summary.
    # Preserve them even when that means exceeding the model-summary budget.
    if data.get("conversion_issues"):
        fallback["conversion_issues"] = data["conversion_issues"]
    return _dump(fallback)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _is_real_provider(llm_client) -> bool:
    """Mock clients in tests don't have ``_client``. Skip the LLM call
    in that case so unit tests don't try to hit the network."""
    return hasattr(llm_client, "_client")


def _extract_text(response: dict[str, Any]) -> str:
    parts: list[str] = []
    for block in response.get("content", []):
        if hasattr(block, "text"):
            parts.append(block.text)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts).strip()


def _parse_task_array(text: str) -> list | None:
    """The task list in a model response (fenced, bare or in prose): a JSON
    array, or the ``submit_tasks`` schema's own ``{"tasks": [...]}``, which a
    gateway that ignores tool_choice may send as text."""
    tasks = extract_json(text, list)
    if tasks is not None:
        return tasks
    wrapped = extract_json(text, dict)
    tasks = wrapped.get("tasks") if wrapped else None
    if not isinstance(tasks, list):
        return None
    # Like a bare [], an empty list means "scaffold sufficient" only when it
    # is the whole reply, never an example quoted in prose.
    if not tasks and parse_json_safely(clean_json_response(text)) != wrapped:
        return None
    return tasks
