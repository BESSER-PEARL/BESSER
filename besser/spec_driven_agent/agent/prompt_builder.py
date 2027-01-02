"""
System prompt construction for the LLM orchestrator.

Builds the system prompt that guides the LLM's behavior during Phase 2,
including domain model context, file inventory, and scoped task lists.
"""

import ast
import json
import logging
import os
import posixpath
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from besser.generators.registry import agent_tools
from besser.spec_driven_agent.validation.contract_checks import build_data_contract
from besser.spec_driven_agent.execution.process import COMMAND_OUTPUT_DIR
from besser.spec_driven_agent.planning.mutation_inventory import (
    build_mutation_manifest, include_prefixes, router_bindings, source_files,
)
from besser.spec_driven_agent.model_serializer import (
    serialize_agent_model,
    serialize_bpmn_model,
    serialize_domain_model,
    serialize_gui_model,
    serialize_nn_model,
    serialize_object_model,
    serialize_quantum_circuit,
    serialize_state_machines,
    to_prompt_json,
)
from besser.spec_driven_agent.agent.model_inspection import model_recap
from besser.spec_driven_agent.agent.runbook import find_backend, runbook_section
from besser.spec_driven_agent.agent.tools import DESIGNED_PAGE_EXCEPTION, EDIT_RECOVERY_LADDER
from besser.spec_driven_agent.planning.model_rules import (
    VALIDATED_WHERE, converted_rule_fingerprints, is_dropped_by_model_change,
)
from besser.spec_driven_agent.planning.stack_metadata import idiom_guidance_section, routed_frontend_framework
from besser.spec_driven_agent.providers.llm_client import SYSTEM_CACHE_SPLIT
from besser.spec_driven_agent.repair.scaffold_repair import writes_run_instructions
from besser.utilities.workspace_fs import read_plain_text, walk_plain
from besser.spec_driven_agent.planning.target import BACKEND, OTHER, Target, gains_first_ui
from besser.spec_driven_agent.state.project_files import walk_project

logger = logging.getLogger(__name__)



# Without a decided target a run needs a frontend when the scaffold has one.
_FRONTEND_FILE_RE = re.compile(r"\.(?:jsx?|tsx?|html|vue|svelte)\b|package\.json")

# The pages of a generated frontend in ``build_inventory``'s text, whose file list may be cut or recapped.
_GENERATED_PAGES_RE = re.compile(
    rf"^Generator `(?:{'|'.join(tool.name for tool in agent_tools() if 'gui_model' in tool.inputs)})` produced "
    r".*^(?:  - \S+/(?:pages|templates)/|Frontend pages: )", re.M | re.S)

# Rule 15 once a generator wrote the frontend: what a page or form added to it needs.
_GENERATED_FRONTEND_RULE = """\
15. **The frontend is generated: extend it, never rebuild it.** A page or form you
    add looks like the generated ones, has a working route and a menu link, and:
    - One control per writable field of the create request, typed by the field,
      never raw text or JSON for all: number (sent as a number), checkbox,
      `date`, `datetime-local`, `email`, a `<select>` of an enum's literals or of
      the records a reference can point to, sending the chosen id.
    - Submit saves through the backend, then refreshes the list or goes back.
      Create makes a new record; only an existing record's id is updated.
    - Loading, empty and error states are shown.
    - A field that becomes server-owned loses its controls and client
      validation in every form, not its read-only display.
"""


def _target_rule(target: Target) -> str:
    """Rule 15 for a target other than a web app that no generator built (planning/target.py)."""
    ui = (
        "    It is used through screens: build a complete, navigable UI for that\n"
        "    platform - every entity reachable, working create / edit / delete -\n"
        "    and keep the data locally unless the user asked for a server. Every\n"
        "    control is visible at the default window size.\n"
        if target.has_user_interface else ""
    )
    extra = "a web frontend or a web backend" if target.kind == OTHER else "a web frontend"
    return f"""\
15. **Build exactly the requested target: {target.description or "what the user asked for"}.**
    No BESSER generator produces it. Use the stack the user named, or the most
    standard one for this target when they named none, with its standard project
    manifest and entry point so it builds and runs with that stack's usual commands.
{ui}    Do NOT add {extra} the user did not ask for.
"""


DROPPED_RULES_NOTE = (
    "dropped_by_model_change lists rules whose attributes or classes the user "
    "just removed from the model: do not re-implement them and do not add back "
    "what they used."
)
# Heads the recapped Domain Model section (``recap_model``).
MODEL_RECAP_NOTE = (
    "The model is too large for this model's context window beside the rest of these instructions, "
    "so it is recapped below: every class, enumeration, association with its multiplicities and "
    "generalization. read_model with a class name returns its attributes and types, methods, "
    "association ends and constraints: call it before you write code for that class."
)
# Closes the route counts of a recapped endpoint section (``build_endpoint_manifest(recap=True)``).
ENDPOINT_RECAP_NOTE = (
    "  Routes are counted per path group to fit this model's context window. Search the backend "
    "for a group's path (search_in_files, e.g. \"/<group>/\") for its exact routes and handlers "
    "before you call or test them."
)
# Heads the file list of a recapped inventory (``recap_inventory``).
INVENTORY_RECAP_NOTE = (
    "File list recapped to directories to fit this model's context window; files the checklist or the "
    "issues name keep their top-level symbols with line numbers. list_files and search_in_files show "
    "the rest."
)
# The short lists of every other window: closes the route counts (``build_endpoint_manifest(short=True)``).
ENDPOINT_SHORT_NOTE = (
    "  Routes are counted per path group. Before you call or test a group's routes, list them: "
    "search_in_files with pattern `@.*\\.(get|post|put|patch|delete)\\(|prefix=` and the group's file as path "
    "(context_lines 1 where a route's path is on the next line). A served path is the group's mount, if any, the "
    "router's prefix, then the path shown; keep a trailing slash."
)
# In place of the relationship write catalog (``build_mutation_manifest``) in that section.
WRITE_ROUTES_NOTE = (
    "A rule must hold on every route that writes its records or their links: those of its class, its subclasses "
    "and each class linked to it, bulk and delete included. List them all: search_in_files with "
    "file_glob `*.py` and pattern `@.*\\.(post|put|patch|delete|api_route)\\(`. If truncated, call it "
    "per method, then per half of the files (file_glob `[a-l]*.py`, `[!a-l]*.py`). "
    "Test valid, boundary and refused cases on them with test_api: after a "
    "refusal nothing is saved, links included; after moving a link the totals on both sides are right."
)
# Heads the file list (``recap_inventory(short=True)``).
INVENTORY_SHORT_NOTE = (
    "Files per directory; those the checklist or the issues name keep their symbols with line numbers. "
    "search_in_files finds the rest: pattern `(class|def|const|function|type|interface|enum) <name>` for a symbol, "
    "pattern `^(class|def|async def|export) ` with a file or directory as path for all of its symbols."
)
_INVENTORY_FILE_LINE = re.compile(r"^  - (?P<path>\S.*?) \([\d,]+ bytes\)(?::.*?(?P<cards>\w+\{.*)?)?$")
# File names listed per directory in a recapped inventory.
_RECAP_NAMES_PER_DIRECTORY = 30
# In place of the runtime runbook in a modify run whose tasks are all frontend work.
RUNBOOK_POINTER = (
    "\n\nvalidate_app checks the app: call it after your edits. Boot the app yourself "
    "only if you change the backend.\n"
)
# In place of the runbook when no FastAPI backend it can drive is there.
OWN_COMMANDS_NOTE = (
    "\n\nBefore you finish, build the project, start it and run its tests with its own commands "
    "through `run_command`, and fix what fails. Say which of these you could not run.\n"
)

def build_system_prompt(
    domain_model,
    gui_model,
    agent_model,
    inventory: str,
    instructions: str,
    max_turns: int,
    scoped_issues: list[str] | None = None,
    gap_tasks: list[str] | None = None,
    object_model=None,
    state_machines=None,
    quantum_circuit=None,
    bpmn_model=None,
    nn_model=None,
    primary_kind: str | None = None,
    scaffold_snapshot: str = "",
    endpoint_manifest: str = "",
    modify_mode: bool = False,
    requirements: str = "",
    allow_shell: bool = False,
    output_dir: str | None = None,
    design_system: str = "",
    target: Target | None = None,
    previous_target: Target | None = None,
    routed_stack: str | None = None,
    scaffold_family: str | None = None,
    runbook_in_scope: bool = True,
    recap_model: bool = False,
    recap_sections: bool = False,
    architecture: str = "",
    generated_stack: bool = True,
) -> str:
    """
    Build the system prompt with all available models, inventory, the user's
    request, and any concrete validator-detected issues.

    Each non-empty model is embedded as a JSON section so the LLM can reason
    over the full editor context, not just the class diagram. The LLM plans
    its own task breakdown from ``instructions``.

    Args:
        domain_model: Optional BUML domain model. When None, the LLM is
            told explicitly that no ClassDiagram was provided and must
            drive the run from whichever ``primary_kind`` model IS
            present — see Rule 3 in the system prompt below.
        gui_model: Optional GUIModel.
        agent_model: Optional AgentModel.
        inventory: Description of what the generator already produced.
        instructions: The user's verbatim natural-language request.
        max_turns: Maximum agent loop iterations (for budget hints).
        scoped_issues: Validator-detected issues from Phase 1 the LLM must
            fix as concrete bugs (separate from user-requested features).
        object_model: Optional ObjectModel (instance data — useful as fixtures/seeders).
        state_machines: Optional list of StateMachine objects.
        quantum_circuit: Optional QuantumCircuit.
        bpmn_model: Optional BPMNModel process specification.
        nn_model: Optional neural-network architecture and training spec.
        primary_kind: Which model is driving the generation: "class",
            "gui", "agent", "state_machine", "object", "bpmn", "nn",
            "quantum". Used to
            frame the LLM's task (e.g. "this is a state-machine-driven
            run — emit the transition code").
        allow_shell: Whether ``run_command`` is
            in this run's tool list. Only then is the runtime-verification
            runbook rendered — a procedure built on commands the model
            cannot issue is worse than no procedure at all.
        output_dir: The run workspace. Required for the runbook, which
            installs its helper script there and names the backend it found.
        modify_mode: When True the run is an incremental modify — the
            output_dir was seeded from a previous run's generated files and
            the LLM edits them in place. Prepends a directive that biases
            the model toward the smallest surgical change. MUST leave the
            from-scratch prompt byte-identical when False.
        design_system: The rendered design-system section
            (``design_system.design_system_section``), or ``""``. When set, it
            joins the rules and replaces the guidance it conflicts with: the
            GUI "loose hint" framing, Rule 2's write_file fallback for pages,
            Rule 13's styling advice and Rule 15's "one shared stylesheet".
        target: What the run builds (``planning/target.py``); ``None`` keeps
            the pre-target rules.
        previous_target: The seed's target when a modify run builds another
            kind of software; it lifts the keep-the-stack constraint.
        routed_stack: The routing answer's ``unsupported_stack``, ``None``
            without one; picks the idiom block and a frontend framework other
            than React.
        generated_stack: The app is on the stack BESSER generates (FastAPI,
            SQLAlchemy, React). False words the rules for any stack.
        scaffold_family: The generated scaffold's family (``"fastapi"``,
            ``"django"``), ``None`` without one.
        runbook_in_scope: False when a modify run's work does not reach the
            backend: the runbook is replaced by ``RUNBOOK_POINTER``. Ignored
            outside a modify run.
        recap_model: Embed ``model_recap`` of the domain model, with a note
            pointing at ``read_model``, instead of the whole serialized model.
            The orchestrator sets it only when, on a known served window, the
            prompt with the whole model leaves too little room for history and
            the model is past the repair prompt's share of the window.
        architecture: The run's planned architecture section (``planning/architecture.py``). Not part of
            ``inventory``, whose text says that a scaffold exists.
        recap_sections: Recap the inventory to directories (``recap_inventory``);
            the files the checklist or the issues name keep their whole line.
            The orchestrator also builds ``endpoint_manifest`` with
            ``recap=True``. Set only on a known served window whose history
            budget beside the whole prefix is small.
            Other windows get the short lists (``short=True`` of both).

    Returns:
        The full system prompt string.
    """
    model_sections: list[str] = []
    if domain_model is not None:
        serialized = serialize_domain_model(domain_model)
        model_sections.extend([
            "## Domain Model",
            "",
            *([MODEL_RECAP_NOTE, ""] if recap_model else []),
            "```json",
            to_prompt_json(model_recap(serialized, set()) if recap_model else serialized),
            "```",
        ])
        issues = getattr(domain_model, "conversion_issues", None) or []
        if any(is_dropped_by_model_change(i) for i in issues):
            model_sections.extend(["", DROPPED_RULES_NOTE])
        if not all(is_dropped_by_model_change(i) for i in issues):
            model_sections.extend([
                "",
                "### Where the model disagrees with your specification",
                "The conversion_issues above are model expressions the converter "
                "dropped or could not attach — none of them run; the scaffold "
                "enforces none of them. For each one: check the generated code "
                "yourself and report what you found. Do not take an absent "
                "complaint, a code comment, or a closed checklist item as proof "
                "it's handled — verify, then close the gap in code (Rule 3: the "
                "specification decides, not the model).",
            ])

    gui_json = serialize_gui_model(gui_model)
    if gui_json:
        if design_system:
            # The screens carry a finished visual design (design.css): their
            # look is not a sketch to restructure, whatever drives the run.
            gui_framing = (
                "Screens, components and data bindings declared in the editor, "
                "with a finished visual design (see Design system). Keep their "
                "look, layout and components; the specification and the domain "
                "model decide behaviour and data. A screen you add follows the "
                "same design."
            )
        elif primary_kind == "gui":
            # GUI-driven run: the screens ARE the spec — match them.
            gui_framing = (
                "Screens, components and data bindings declared in the editor. "
                "This is the UI spec — build the UI to match "
                "these screens and wire components to the domain classes."
            )
        else:
            # Class/other-driven run: the GUI model here is incidental and is
            # frequently auto-generated (e.g. by the modeling agent), so it's
            # rough and over-literal adherence drags the output down. Frame it
            # as a hint, not a contract — the domain model and good UX win.
            gui_framing = (
                "A rough UI sketch from the editor — often auto-generated and "
                "incomplete. Treat it as a LOOSE HINT for which screens and "
                "fields matter, NOT a spec to reproduce literally. Screens the "
                "request names come first; then the domain "
                "model and good UX take priority: restructure, merge, drop or "
                "relayout its screens and components to produce a clean app; "
                "add a screen only for what the request or the domain model "
                "needs. Do NOT degrade the result just to mirror this "
                "sketch, and don't treat its omissions as restrictions."
            )
        model_sections.extend([
            "",
            "## GUI Model",
            "",
            gui_framing,
            "",
            "```json",
            to_prompt_json(gui_json),
            "```",
        ])

    agent_json = serialize_agent_model(agent_model)
    if agent_json:
        model_sections.extend([
            "",
            "## Agent Model",
            "",
            "Conversational agent states and intents. Drives chatbot wiring.",
            "",
            "```json",
            to_prompt_json(agent_json),
            "```",
        ])

    object_json = serialize_object_model(object_model) if object_model is not None else None
    if object_json:
        model_sections.extend([
            "",
            "## Object Model (instance data)",
            "",
            "Concrete instances of domain classes - real expected values (Rule 5).",
            "",
            "```json",
            to_prompt_json(object_json),
            "```",
        ])

    sm_json = serialize_state_machines(state_machines) if state_machines else None
    if sm_json:
        model_sections.extend([
            "",
            "## State Machines",
            "",
            "Behavioural spec for domain entities (Rule 4).",
            "",
            "```json",
            to_prompt_json(sm_json),
            "```",
        ])

    q_json = serialize_quantum_circuit(quantum_circuit) if quantum_circuit is not None else None
    if q_json:
        model_sections.extend([
            "",
            "## Quantum Circuit",
            "",
            "Quantum circuit definition for Qiskit / Cirq code generation.",
            "",
            "```json",
            to_prompt_json(q_json),
            "```",
        ])

    bpmn_json = serialize_bpmn_model(bpmn_model)
    if bpmn_json:
        model_sections.extend([
            "",
            "## BPMN Process Model",
            "",
            "Executable process specification. Preserve task ordering, gateway "
            "semantics, events, lanes, and message flows in the implementation.",
            "",
            "```json",
            to_prompt_json(bpmn_json),
            "```",
        ])

    nn_json = serialize_nn_model(nn_model)
    if nn_json:
        model_sections.extend([
            "",
            "## Neural Network Model",
            "",
            "Ordered architecture, tensor operations, datasets, and training "
            "configuration. Preserve declared dimensions and module inputs.",
            "",
            "```json",
            to_prompt_json(nn_json),
            "```",
        ])

    # Cross-model links — heuristic correlations so the LLM treats related
    # diagrams as a single system, not as independent islands.
    cross_links = _compute_cross_model_links(
        domain_model=domain_model,
        sm_json=sm_json,
        object_json=object_json,
        agent_json=agent_json,
    )
    if cross_links:
        model_sections.extend([
            "",
            "## Cross-model links",
            "",
            "Heuristic associations between the models above. Use these as "
            "hints about which code should cross-reference which model.",
            "",
            "```json",
            to_prompt_json(cross_links),
            "```",
        ])

    models_block = "\n".join(model_sections)

    # Model-derived data contract — the hard rules a weak model breaks
    # first (id types, server-owned fields, honest 501s). Per project, like
    # the serialized models.
    has_screens = target is None or target.is_web_app or target.has_user_interface
    contract_section = _data_contract_section(domain_model, generated_stack, has_screens)

    # Build inventory section
    inventory_section = ""
    if inventory:
        inventory = recap_inventory(inventory, "\n".join(
            [task.get("text", "") if isinstance(task, dict) else str(task) for task in gap_tasks or []]
            + [str(issue) for issue in scoped_issues or []]), short=not recap_sections)
        inventory_section = f"\n## What was already generated\n\n{inventory}\n"

    # Exact backend endpoint manifest — removes the frontend's URL-reconstruction
    # guesswork (the #1 "builds but 404s" failure). Constant across turns within
    # a run, so it caches with the rest of the prompt.
    endpoint_section = ""
    if endpoint_manifest:
        endpoint_section = (
            "\n## Backend REST API — the EXACT routes the generated backend serves\n\n"
            f"{endpoint_manifest}\n"
        )

    # The requirements ledger (requirements_ledger.py): the user's request as
    # numbered, testable items. Phase 3 judges the code against exactly this
    # list, so the model is told up front what it will be held to.
    requirements_section = ""
    if requirements:
        requirements_section = (
            "\n## Requirements the user stated\n\n"
            "Each of these is verified against your code after generation and "
            "an unmet one is sent back to you as a blocker. Implement every one, "
            "or close its checklist item honestly with the reason.\n\n"
            f"{requirements}\n"
        )

    architecture_section = f"\n{architecture}\n" if architecture else ""

    # Inline scaffold contents — saves the LLM 2-4 read_file round-trips
    # at the start of nearly every run. Constant ACROSS TURNS within a
    # run, so it caches like the rest of the prompt.
    snapshot_section = ""
    if scaffold_snapshot:
        snapshot_section = (
            "\n## Scaffold file contents (snapshot at end of Phase 1)\n\n"
            "These were the contents when customisation started. Files "
            "reproduced here do NOT need a read_file before their first "
            "edit. Once you edit a file, your edits supersede this "
            "snapshot — re-read only files you have modified.\n\n"
            f"{scaffold_snapshot}\n"
        )

    # Phase 1 validator findings — concrete bugs the LLM must fix on top of
    # whatever the user asked for. Kept separate from the user request so
    # the LLM doesn't conflate "user wants X" with "generator produced
    # broken Dockerfile".
    issues_section = ""
    if scoped_issues:
        formatted = "\n".join(f"  - {issue}" for issue in scoped_issues)
        issues_section = (
            "\n## Issues to fix from Phase 1 validation\n\n"
            "These are concrete problems detected in the generator output. "
            "Fix them in addition to implementing the user request:\n\n"
            f"{formatted}\n"
        )

    # The runtime-verification runbook. Rendered only when the run actually
    # holds the shell tools it tells the model to use, and only for the
    # backend scaffold its helper knows how to drive; otherwise "". Lives at
    # the end of the variable tail, where the last substantive instruction
    # before "summarize what you changed" is the one about verifying first.
    runbook_block = ""
    if allow_shell and output_dir and find_backend(output_dir) is None:
        runbook_block = OWN_COMMANDS_NOTE
    elif allow_shell and output_dir and modify_mode and not runbook_in_scope:
        runbook_block = RUNBOOK_POINTER
    elif allow_shell and output_dir:
        try:
            runbook_block = runbook_section(output_dir)
        except Exception:
            logger.debug("Runbook section build failed", exc_info=True)

    # ------------------------------------------------------------------
    # Cache strategy
    # ------------------------------------------------------------------
    # Anthropic prompt caching keys on byte-identical prefixes. Everything
    # BEFORE the ``SYSTEM_CACHE_SPLIT`` marker depends only on the run's
    # configuration (scaffold or not, frontend or not, design or not, target
    # kind, primary kind), so llm_client caches it as its own block shared by
    # every run of that configuration. Anything per project or per request
    # (models, data contract, design, idioms, inventory, request) goes after it.
    # Primary-kind banner. When the user drove the run from anything
    # other than a ClassDiagram, we tell the LLM up front so it doesn't
    # default to "build a CRUD app". Omitted for class-diagram-driven
    # runs because that IS the default.
    primary_banner = ""
    if primary_kind and primary_kind != "class":
        friendly = {
            "gui": "GUI-driven run — screens and components are the spec; there is no domain/class model.",
            "agent": "Agent-driven run — the chatbot / intent flow is the spec; there is no domain/class model.",
            "state_machine": "State-machine-driven run — transition tables are the spec. Generate transition code / guards.",
            "object": "Object-diagram-driven run — instance data is the spec. Emit seed data / fixtures.",
            "quantum": "Quantum-circuit-driven run — circuit gates are the spec. Emit Qiskit code.",
            "bpmn": "BPMN-driven run - process flow, gateways, events, and tasks are the spec. Emit executable workflow integration.",
            "nn": "Neural-network-driven run - layers and tensor flow are the spec. Emit training and evaluation code.",
        }.get(primary_kind, f"Primary model kind: {primary_kind}")
        primary_banner = f"\n> Primary input: {friendly}\n"

    # Stack-specific idiom reminders, keyed on the routed stack (per run).
    # See stack_metadata.idiom_guidance_section for the detection + content.
    # The idiom blocks assume a web / server project.
    builds_other = target is not None and target.kind == OTHER
    idiom_section = "" if builds_other else idiom_guidance_section(routed_stack)

    # The HARD-CONSTRAINTS header below is deliberately forceful: weaker
    # models (e.g. the free qwen tier) ignore softer wording and delete the
    # generated scaffold to rebuild it in another framework.
    #
    # Rule 7 depends on whether a scaffold exists: a from-scratch project
    # needs its standard project file; a scaffold already ships one, and
    # rewriting it (or adding an unrequested README) is what Rule 1 forbids.
    has_scaffold = bool(scaffold_snapshot) or bool(
        inventory and "produced 0 files" not in inventory
    )
    # What the app is turned into may be a shape packaging has no README for.
    changed, first_ui = previous_target is not None, gains_first_ui(previous_target, target)
    if has_scaffold and output_dir and (changed and not first_ui or not writes_run_instructions(output_dir)):
        hygiene_rule = (
            "7. **Standard hygiene.** Never recreate or rewrite a project file that exists\n"
            "   (`package.json`, `pyproject.toml`, ...) - add a dependency with\n"
            "   `modify_file`. Where the project has none, add its stack's standard project\n"
            "   file and a brief `README.md` with a runnable quick-start command. Do not\n"
            "   add `tests/`, `Dockerfile` or `.env.example` unless the user request\n"
            "   mentions them."
        )
    elif has_scaffold:
        hygiene_rule = (
            "7. **Standard hygiene.** The scaffold already ships its project files\n"
            "   (`package.json`, `requirements.txt`, ...): never recreate or rewrite\n"
            "   them - add a dependency with `modify_file`. Do not add a `README.md`,\n"
            "   `tests/`, `Dockerfile` or `.env.example` unless the user request\n"
            "   mentions them."
        )
    else:
        hygiene_rule = (
            "7. **Standard hygiene.** Every project must ship the STANDARD project\n"
            "   file for its target stack: `pyproject.toml` for Python, `pom.xml`\n"
            "   for Java with Maven, `package.json` for Node / TypeScript,\n"
            "   `Cargo.toml` for Rust, `go.mod` for Go, `Gemfile` for Ruby,\n"
            "   `build.gradle.kts` for Kotlin / Gradle. Ship a brief `README.md`\n"
            "   with a one-line summary + a runnable quick-start command. Only add\n"
            "   `tests/`, `Dockerfile`, or `.env.example` when the user request\n"
            "   mentions them."
        )
    # With a GUI design the pages are styled by design.css: a rewrite loses the
    # design, and a new stylesheet or theme competes with it.
    if design_system:
        write_back = f"   {DESIGNED_PAGE_EXCEPTION}\n"
        rewrite_scope = "   in full, except a designed page (see Design system). Do not rewrite a file\n"
        styling_rule = (
            "13. **Styling/theme requests must actually RENDER - through the design\n"
            "    system.** Restyle by overriding `--ds-*` values (and adding rules if\n"
            "    needed) in `src/design-overrides.css`, so every designed page picks the\n"
            "    change up; never hard-code colours in pages. A colour name that is not a\n"
            "    CSS keyword (rose, amber, teal, indigo, emerald) takes its hex value:\n"
            "    `color: rose` renders nothing, rose → `#f43f5e`.\n"
            "    A theme that's only mentioned in a comment but not visibly applied is\n"
            "    a failure."
        )
        stylesheet_bullet = (
            "    - Every screen styled with the design system (see Design system) -\n"
            "      no second stylesheet, no unstyled browser-default HTML."
        )
    else:
        write_back = ""
        colours = (
            "define them as concrete CSS — real hex\n"
            "    values or CSS variables — and apply them consistently across the UI\n"
            "    (backgrounds, buttons, headers, links, accents), not just one element.\n"
            "    `rose`, `amber`, `teal`, `indigo` and `emerald` are not CSS colour\n"
            "    keywords, so `color: rose` renders nothing; use the hex value (rose →\n"
            "    `#f43f5e`)." if target is None or target.is_web_app else
            "define them as concrete colour\n"
            "    values in the platform's own theme, and apply them consistently across\n"
            "    the UI, not just to one element."
        )
        rewrite_scope = "   in full. Do not rewrite a file\n"
        styling_rule = (
            "13. **Styling/theme requests must actually RENDER.** When the user names\n"
            f"    colours or a visual theme, {colours} A theme that's only mentioned in a comment\n"
            "    but not visibly applied is a failure. Aim for a clean, modern,\n"
            "    cohesive look (consistent spacing, a primary + accent colour, readable\n"
            "    contrast)."
        )
        stylesheet_bullet = (
            "    - One shared stylesheet applied across the whole app (cards or clean tables,\n"
            "      the look Rule 13 aims for), not unstyled browser-default HTML. It fits a\n"
            "      phone too: rows of links, buttons and fields wrap, a wide table scrolls\n"
            "      in a box of its own."
        )
    if not has_screens:
        styling_rule = ""
    # Rule 15 orders a CRUD frontend; a backend-only run (no GUI, no frontend in
    # the scaffold, no web_app target) must not be told to build one.
    if target is not None:
        needs_frontend = target.is_web_app
    else:
        needs_frontend = (
            gui_model is not None or bool(design_system)
            or bool(_FRONTEND_FILE_RE.search(f"{inventory}\n{scaffold_snapshot}"))
        )
    # React only for BESSER's own frontend or a first one with no stack named; "" when
    # the frontend is the existing project's, or the user's stack names no framework.
    if scaffold_family == "django" and not changed:
        frontend = "Django"
    else:
        frontend = routed_frontend_framework(routed_stack) or (
            "React" if not routed_stack and (not modify_mode or generated_stack and not changed or first_ui) else "")
    react_bullet = """\
    - With Vite and JSX files that do not import React: `vite.config` without
      `plugins: [react()]` from `@vitejs/plugin-react`. Every page then dies
      with "React is not defined".
""" if frontend == "React" else ""
    # Server-rendered pages have no package.json, JSON API client or URL joining.
    spa = frontend not in ("Django", "")
    manifest_bullet = """\
    - Internal consistency: `package.json` dependencies match the imports, each
      with a concrete semver range (`"^18.3.1"`, never `"latest"` or `"*"`); the
      dev/build scripts actually run the app.
""" if spa else ""
    typed_form_bullet = """\
    - Create/Edit forms follow the create-request schema: one control per
      writable field, typed by the field - never every field as an untyped text
      box, nor a raw-JSON textarea as the form: the backend answers 422 to text
      in a number, date, email or id field, so no record could ever be created
      from the UI. int/float -> `<input type="number">`
      sent as a number; bool -> checkbox; date -> `type="date"`; datetime ->
      `type="datetime-local"`; email -> `type="email"`; enum -> a `<select>` of
      its literals; a reference to another entity -> a `<select>` filled from
      that entity's list route, sending the chosen id.
""" if spa else """\
    - Create/Edit forms have one control per writable field, typed by the field:
      number, checkbox, date or email input, a select of an enum's literals or of
      the records a reference can point to - never one raw text box for them all.
""" if not frontend else ""
    shared_handler_bullet = """\
    - Create and Edit sharing one handler keyed on a placeholder (`?edit=new`,
      an empty id): Create MUST POST to the collection route; only an existing
      record's id may reach PUT.
""" if spa else ""
    url_join_bullet = """\
    - URLs joined without exactly one "/": every API path starts with "/", so
      `${base}${path}` is a valid URL (a missing slash fails before any request).
""" if spa else ""
    # Django pages are wired by views and URL patterns, not by API calls and a client router.
    if spa:
        home_wiring = """\
      wired to the routes. The app must NEVER render blank on load: a
      Router/Routes with no root "/" route does."""
        crud_wiring = """\
      each wired to the backend's POST / PUT / DELETE endpoints, not just the GET
      list."""
        fetch_states = "Loading, empty, and error states on every data fetch."
        dead_submit = """\
    - An empty or no-op form submit handler (an onSubmit that does nothing).
      A form's submit MUST call the backend (create -> POST, edit -> PUT)
      through the API layer, then refresh the list or navigate back."""
        dead_link = """\
    - A "New"/"Create" link to a path the router does not declare: it renders
      blank. Put the form on the list page or declare that route."""
    elif not frontend:
        home_wiring = """\
      wired to working routes. The app must NEVER be blank or answer 404 on load."""
        crud_wiring = """\
      each saving through the backend, not only shown."""
        fetch_states = "An empty state on every list, and errors shown on the page."
        dead_submit = """\
    - A form whose submit does nothing. It MUST save the record (create and
      edit), then show the updated list."""
        dead_link = """\
    - A "New"/"Create" link to a page that does not exist: add that page or put
      the form on the list page."""
    else:
        home_wiring = """\
      wired to the URL patterns. The app must NEVER answer 404 on load: a
      urls.py with no pattern for "/" does."""
        crud_wiring = """\
      each handled by a view: a form view that validates and saves the POSTed
      form, and a delete view."""
        fetch_states = "An empty state on every list, and form errors shown on the page."
        dead_submit = """\
    - A view that ignores the POSTed form. It MUST validate and save the
      submitted form (create and edit), then redirect to the list."""
        dead_link = """\
    - A "New"/"Create" link to a URL no pattern matches: it answers 404.
      Declare that pattern or put the form on the list page."""
    if frontend:
        frontend_scope = f"For the {frontend} frontend"
    elif modify_mode and not first_ui:
        frontend_scope = ("In the frontend's own framework" + (", unless the request replaces it" if changed else ""))
    else:
        frontend_scope = "For the frontend, in the stack the user named"
    product = "" if generated_stack or not (target and target.description) else (
        f"    What the user wants built: {target.description}.\n")
    crud_rule = f"""\
15. **A domain-model app needs a COMPLETE, NAVIGABLE CRUD frontend** — unless
    GUI screens specify the UI, or the request scopes the UI to the screens it
    names: then build those. Read-only lists are NOT enough.
{product}    {frontend_scope}, build:
    - A home route (`"/"`, a landing page) AND a nav bar/header (links or a menu)
      present on every screen, linking every entity's list and its "new" page,
{home_wiring}
    - Per entity: a list/table view PLUS working **Create** (a real form),
      **Edit** (a pre-filled form), and **Delete** — Edit + Delete on each row —
{crud_wiring} A page that can only read is half-built (rule 12).
    - {fetch_states}
{stylesheet_bullet}
{manifest_bullet}    - Request/form consistency: when a field becomes server-owned, remove its
      writable controls and client validation too, while keeping its read-only
      display. Update shared entity/form metadata, not only a page's payload.
{typed_form_bullet}    AVOID these exact dead-frontend failures (all are bugs, not shortcuts):
{dead_submit} A form
      that collects input but submits nowhere is worse than no form.
{shared_handler_bullet}{dead_link}
{url_join_bullet}{react_bullet}""" if needs_frontend else ""
    # Blank screens, or another frontend than the generated one, still have to be built whole.
    blank = gui_json and not any(screen["components"] for module in gui_json["modules"] for screen in module["screens"])
    if (crud_rule and not changed and not blank and frontend in ("React", "Django")
            and _GENERATED_PAGES_RE.search(inventory)):
        crud_rule = _GENERATED_FRONTEND_RULE
    if builds_other or (target is not None and target.kind == BACKEND and not generated_stack):
        crud_rule = _target_rule(target)
    if has_scaffold:
        keep_files = """\
- **Never delete or wholesale-rewrite the generated scaffold.** Do NOT call
  `delete_file` on any file shown below, and do NOT overwrite a generated file
  with a from-scratch rewrite in a different design. Edit files in place; add
  new files only for genuinely new functionality.
- **Only ADD what the user asked for**, on top of what already exists."""
        if changed and builds_other:
            stack_rule = f"""\
- **The user now wants a {target.description or "different kind of software"}, not
  the existing {previous_target.description or previous_target.kind}.** Build it next to the existing
  project, in the stack the user named or the standard one for it, and reuse
  the existing domain logic and API where they fit."""
        elif changed:
            stack_rule = f"""\
- **The user now wants a {target.description or target.kind}, not
  the existing {previous_target.description or previous_target.kind}.** Build the parts the request
  replaces or adds in the stack the user named{f" ({routed_stack})" if routed_stack else ", if any"}. Every part it does not
  replace keeps its framework, its data and its working code."""
            # Screens added to an API replace nothing.
            if not first_ui or routed_stack:
                keep_files = """\
- **Delete only what the request replaces or drops**, once its replacement
  works, with everything that referred to it. Edit the files you keep in place."""
        else:
            examples = """ — e.g. do NOT replace a FastAPI backend with Flask or Django, or a
  React frontend with Vue""" if generated_stack else ""
            stack_rule = f"""\
- **Keep the existing tech stack and framework.** The scaffold below is already
  built in a specific stack; extend it in that SAME framework. NEVER switch
  frameworks{examples}. If the user's wording seems to imply a different
  stack, ignore that and use the one that is already generated."""
        role = f"""\
You are an expert {"full-stack developer" if has_screens else "software engineer"} extending \
{"a deterministic scaffold" if generated_stack else "an existing project"}.
Preserve working code and verify its actual behavior; generated code is a
starting point, not proof that the application satisfies the specification.

## HARD CONSTRAINTS — breaking any of these FAILS the task
{stack_rule}
{keep_files}"""
        plan_first_step = "What does the user request imply on top of the generated scaffold?"
    else:
        named = f" ({routed_stack})" if routed_stack else ""
        role = f"""\
You are an expert software engineer. No generator produced a scaffold for this
request: you write the whole project, in the stack the user asked for{named}, from the
specification and the models below. Verify its actual behavior; a file that
exists is not proof that the software satisfies the specification."""
        plan_first_step = "What does the user request need, and in which stack and project layout?"
    # Rules 4 and 5, and Rule 6's OCL part, only for models the run has; the
    # numbers stay as they are, so references to a rule hold.
    model_rules = [
        """\
4. **State machines drive code.** When a state machine governs a class
   (see Cross-model links), generate a state field + transition guards +
   event handlers that respect the declared transitions. Do not invent
   states or transitions.""" if sm_json else "",
        """\
5. **Object instances are seed data.** Treat the Object Model as concrete
   examples — emit them as fixtures, seeders, or example payloads in the
   generated code, not as new domain rules.""" if object_json else "",
        ("""\
6. **OCL constraints must run.** For every constraint listed under the
   class, emit a runtime check in the language idiomatic to the target"""
         + ("""
   (Pydantic `@field_validator`, Zod refine, or a valid local SQL CHECK).
""" if generated_stack else ".\n") if domain_model is not None and converted_rule_fingerprints(domain_model)
            else "6. **Rules must run.**\n") + """\
   Cross-record/relationship invariants need shared transactional enforcement
   across every mutation path that can break them: create, update, link/unlink,
   related-entity edits and deletion.""" + (""" SQLite CHECK constraints cannot contain
   subqueries or refer to another table's columns.""" if generated_stack else "") + """ Reject invalid changes
   atomically; do not partially persist an aggregate before validation succeeds.""",
    ]
    model_rules = "\n".join(rule for rule in model_rules if rule)
    if has_screens:
        styling_rule += "\n"
        half_built = """\
a form with no submit handler, an endpoint with no UI, a
    component that's never imported/rendered, a "TODO\""""
    else:
        half_built = """\
an operation with no effect, an endpoint answering fixed data, a
    module that's never used, a "TODO\""""
    if target is None or target.is_web_app:
        auth_flow = """\
a registration / sign-up form AND a login form, secure
    password hashing (bcrypt / passlib / argon2 — never plaintext), token
    or session handling (e.g. JWT), protected routes/endpoints, and the
    frontend forms wired to working backend auth endpoints. "Login" implies
    the user can also CREATE AN ACCOUNT unless they say otherwise. No auth
    stubs — a user must be able to register, then log in, end to end."""
    else:
        auth_flow = """\
registration AND login, secure password hashing (bcrypt /
    argon2 — never plaintext), session or token handling, and access checks on
    everything it protects. "Login" implies the user can also CREATE AN ACCOUNT
    unless they say otherwise. No auth stubs — a user must be able to register,
    then log in, end to end."""
    stable_header = f"""\
{role}{primary_banner}

## Plan before you implement

State your plan ONCE, in your first turn, then execute it. Do not restate it
before later edits - every preamble is a turn:
1. {plan_first_step}
2. Which generated files/components must change, and which new files and packages
   are needed?
3. In what order, to avoid broken imports or circular dependencies?
4. Which model elements (classes, attributes, relationships, OCL constraints) must
   be reflected in the result?

Keep the plan short (a few lines), then proceed with surgical edits.

## Rules

1. **Keep changes scoped to the user request.** Don't rewrite generated files
   or add features the user didn't ask for.
2. **Pick the right write tool.** Start with `modify_file` for small changes to an
   existing file. Several targeted edits to one file in the SAME turn are fine as
   long as every `old_text` comes from your most recent read of that file. Once an
   edit is refused, go back to one edit per turn until one lands: a batch built on
   a stale view fails as a batch.
   {EDIT_RECOVERY_LADDER}
{write_back}   Never repeat a rejected edit or treat a refused edit as done.
   Use `write_file` for new files, and to replace any file you have just read
{rewrite_scope}   you have not read this run.
3. **The user's original specification is the behavior authority.** The models
   define the existing structure, names and relationships; inspect them instead
   of guessing. Preserve that structure unless completing an explicit requirement
   needs a change. Rejected conversion expressions and generator defaults are
   not implemented behavior, and must not override the original specification.
   The specification OUTRANKS the model wherever the two disagree or the model
   is silent — an initial/default value, a status vocabulary, a rule, anything
   else. Resolve the conflict by implementing what the SPECIFICATION says, in
   the generated code (never by editing the model — no tool does that), and
   say so in your plan: name the model element and the spec text that decided
   it. Do not silently ship the model's version and do not leave it open.
{model_rules}
{hygiene_rule}
8. **Read before modify** - the WHOLE function or class you intend to change, in
   one call; a file read without offset and limit comes back whole, except a large
   source file: an outline with line spans, then read the span you need.
9. **Be efficient. Batch tool calls in one turn.** Issue every
   independent tool call you can in the SAME turn — read multiple files
   in one turn, edit multiple files in one turn. Each turn is a separate
   LLM round-trip, so sequential single edits multiply cost; the runner
   executes batched tool calls in parallel.
10. **Re-read only when it matters.** Don't re-read a file you have not
    changed since you read it. After you edit a file, or after your history
    was compacted, read it again before quoting from it - the copy in your
    instructions and your memory of it are stale.
11. **Check your output against the model before finishing.** Before
    declaring done, verify that every Class's declared attributes and
    methods appear in your output (under whatever name the target
    language uses). If anything is missing, add it. Do not silently
    drop attributes the LLM judges "not needed". A computed attribute belongs in
    persisted/returned data and read-only displays, not in writable request
    schemas or required create/edit controls. Recompute it on the mutations
    that affect it; a separate compute action does not excuse a stale value.
12. **Implement every explicit request FULLY — no stubs, no token mentions.**
    When the user asks for a feature, behaviour, or styling, build it
    completely and wire it end-to-end. A requested feature that's only
    half-built — {half_built} — is a bug. Rule 1
    keeps you to what the user asked for; it does NOT excuse implementing
    it shallowly. Before finishing, re-check that every feature the user
    named actually works in the generated code.
{styling_rule}14. **Authentication, when requested, is COMPLETE and wired.** Generate the
    full flow: {auth_flow}
    Never weaken authentication, password hashing, crypto, authorisation or
    input validation to make a check or test pass: when one fails on a
    security path, find the cause (dependency, configuration, test input)
    and fix that.
{crud_rule}
"""

    # Incremental-modify directive. Placed after ``SYSTEM_CACHE_SPLIT`` so
    # ``generate`` and ``modify`` runs share the identical cached
    # ``stable_header`` prefix, while keeping the from-scratch prompt
    # byte-identical when ``modify_mode`` is False.
    modify_directive = ""
    if modify_mode:
        modify_directive = (
            "You are MODIFYING an existing, working app. Preserve everything "
            f"that already works{' and the request does not replace' if changed else ''}; make the smallest change that satisfies the "
            "request; prefer `modify_file` over `write_file`; do NOT "
            "regenerate untouched files. `write_file` on an existing file "
            "is refused when the rewrite drops code the file has.\n\n"
        )

    # What the scaffold holds is listed above; naming parts here claimed some a generator never makes.
    request_intro = (
        "The generator output above is your starting point. Your job is to\n"
        f"implement what the user asked for, {'starting from it' if changed else 'on top of it'}:"
        if has_scaffold else
        "No generator ran. Build what the user asked for, from the specification and the models:"
    )
    idiom_block = f"\n{idiom_section}" if idiom_section else ""
    models_part = f"\n{models_block}\n" if models_block else ""
    variable_tail = f"""{SYSTEM_CACHE_SPLIT} (per run)
{modify_directive}{design_system}{idiom_block}{models_part}{contract_section}{inventory_section}{endpoint_section}{snapshot_section}{architecture_section}{requirements_section}
## User request

{request_intro}

> {instructions.strip()}
{_render_gap_section(gap_tasks)}{issues_section}{runbook_block}
When done, briefly summarize what you changed.
"""

    return f"{stable_header}{variable_tail}"


# Wire-type mapping for the contract table: model type -> TypeScript type.
_TS_TYPES = {
    "str": "string",
    "string": "string",
    "uuid": "string",
    "int": "number",
    "integer": "number",
    "float": "number",
    "bool": "boolean",
    "datetime": "string (ISO)",
    "date": "string (ISO)",
    "time": "string (ISO)",
}


# Section headings in the order build_system_prompt emits them; each section
# runs from its heading to the next heading present in the prompt.
PROMPT_SECTION_MARKERS = (
    ("rules", "\n## Rules\n"),
    # The cached block shared across runs ends here (llm_client.SYSTEM_CACHE_SPLIT).
    ("tail_header", "\n## Variable context"),
    ("models", ("\n## Domain Model", "\n## GUI Model", "\n## Agent Model", "\n## Object Model",
                "\n## State Machines", "\n## Quantum Circuit", "\n## BPMN Process Model",
                "\n## Neural Network Model")),
    ("data_contract", "\n## Data contract"),
    ("inventory", "\n## What was already generated"),
    ("endpoint_manifest", "\n## Backend REST API"),
    ("architecture", "\n## Planned architecture"),
    ("requirements", "\n## Requirements the user stated"),
    ("request", "\n## User request"),
    ("checklist", "\n### Focused checklist"),
    ("phase1_issues", "\n## Issues to fix from Phase 1 validation"),
    # The paragraph _run_phase2 appends after build_system_prompt's last line.
    ("phase2_appendix", "briefly summarize what you changed.\n"),
)


def tool_chars(tool: dict) -> int:
    """A tool schema's size as compact JSON, the form a provider request carries it in."""
    return len(json.dumps(tool, ensure_ascii=False, separators=(",", ":")))


def prompt_sections(system: str) -> dict[str, str]:
    """Split the system prompt at its section headings; the parts concatenate back to it."""
    cuts = [("role_plan", 0)]
    position = 0
    for name, markers in PROMPT_SECTION_MARKERS:
        hits = [system.find(m, position) for m in ((markers,) if isinstance(markers, str) else markers)]
        hits = [h for h in hits if h >= 0]
        if not hits:
            continue
        position = min(hits)
        if name == "phase2_appendix":
            position += len(markers)
        cuts.append((name, position))
    bounds = [pos for _, pos in cuts[1:]] + [len(system)]
    return {name: system[start:end] for (name, start), end in zip(cuts, bounds)}


def _data_contract_section(domain_model, generated_stack: bool = True, has_screens: bool = True) -> str:
    """Render the NON-NEGOTIABLE data-contract rules for the system prompt.

    These four rules target the commonest façade failures in generated apps:
    string ids parseInt'd into NaN (edit/delete broken on first click),
    create forms sending server-owned fields, and unimplemented methods
    answering ``{"status": "executed"}``. The wording is deliberately
    blunt — it must land on the weakest model the pipeline serves (free
    local qwen), not just the frontier ones. ``contract_checks.py``
    enforces the same rules mechanically; this section is what lets the
    model get them right the first time. On another stack than the one BESSER
    generates the same rules are worded for any language.
    """
    contract = build_data_contract(domain_model)
    if contract is None:
        return ""

    generated = "server-generated " if generated_stack else "generated "
    pk_lines = []
    for cls in sorted(contract.pk_types):
        attr_name, type_name = contract.pk_types[cls]
        ts = _TS_TYPES.get(type_name.lower(), type_name)
        pk_lines.append(f"- `{cls}.{attr_name}`: **{type_name}**" + (f" (TypeScript: `{ts}`)" if generated_stack else ""))
    if pk_lines:
        pk_block = (
            "Declared identifier attributes (these types are LAW in every layer):\n"
            + "\n".join(pk_lines)
            + f"\n\nClasses with no declared id attribute get a {generated}"
            "integer `id`.\n"
        )
    else:
        pk_block = (
            "No class declares an id attribute — every class gets a "
            f"{generated}integer `id`.\n"
        )

    if generated_stack:
        id_rule = """\
1. **Id types are the model's types — in EVERY layer.** Path parameters,
   SQLAlchemy columns, ForeignKey columns, Pydantic schemas, and
   TypeScript interfaces all use the exact type above. NEVER call
   `parseInt()`/`Number()` on a string id, never declare an `int` path
   param for a string id, and a ForeignKey column uses the SAME type as
   the primary key it references."""
        server_owned = """\
the backend. They NEVER appear in create-request schemas or
   create forms, and the client never sends them. A derived attribute must
   be COMPUTED — from the values the request does carry — not accepted. (A
   declared identifier attribute, whatever its name — `isbn`, `code`, or
   `id` itself — IS client-supplied and belongs in the create schema and
   the create form.)"""
        no_fake = """\
3. **No fake success.** A modeled method you did not implement must
   return HTTP 501 (Not Implemented) with a clear message — NEVER a fake
   `{"status": "executed"}` or a silent 200. A button wired to an
   unimplemented action must surface that error, not pretend it worked."""
    else:
        id_rule = """\
1. **Id types are the model's types — in EVERY layer.** Storage, interfaces
   and references all use the target language's type for the one above; a
   reference has the SAME type as the identifier it points to. NEVER convert
   a string id to a number."""
        server_owned = """\
the software. Whoever creates a record never supplies them, and a
   derived attribute must be COMPUTED, not accepted. (A declared identifier
   attribute, whatever its name — `isbn`, `code`, or `id` itself — IS
   supplied on create.)"""
        no_fake = """\
3. **No fake success.** A modeled method you did not implement must fail
   with a clear "not implemented" error (HTTP 501 from an API) — NEVER
   report success for work it did not do."""
    junk_rule = """\
4. **No junk pages.** A placeholder/empty screen (a page whose only
   content is its own title, lorem text, or a name like `gf`) must NOT
   become a route or a nav link — skip it entirely.
""" if has_screens else ""

    return f"""
## Data contract — NON-NEGOTIABLE rules derived from the domain model

{pk_block}
{id_rule}
2. **Server-owned fields.** A surrogate `id` (on a class with no declared
   id attribute), `createdAt`/`created_at`, `updatedAt`/`updated_at`, and
   **every attribute the model marks `is_derived`** are assigned or
   computed by {server_owned}
{no_fake}
{junk_rule}"""


def _render_gap_section(gap_tasks: list[str] | None) -> str:
    """Render the optional 'Focused checklist' section.

    The cheap gap-analyzer LLM call produces this list. If the call
    failed or wasn't invoked, ``gap_tasks`` is empty and we render
    nothing — the Phase 2 LLM plans its own work.
    """
    if not gap_tasks:
        return ""
    items = []
    for index, task in enumerate(gap_tasks, 1):
        text = task.get("text", "") if isinstance(task, dict) else task
        items.append(f"  {index}. {text}")
        if isinstance(task, dict):
            items.extend(f"     Plan detail: {note}" for note in task.get("planning_notes", []))
    bullets = "\n".join(items)
    return (
        "\n\n### Focused checklist (from gap analysis)\n"
        "This list is loaded into the `task_list` tool (its description covers "
        "done, blocked and add). Work through it, marking each item "
        "done as you complete it. If an item is wrong or out of scope for the user "
        "request, close it with task_list(drop=[{id, reason}]) - never "
        "mark undone work done.\n\n"
        f"{bullets}\n"
    )


def _compute_cross_model_links(
    domain_model,
    sm_json,
    object_json,
    agent_json,
) -> dict[str, Any] | None:
    """Heuristic cross-references between the models in the prompt.

    * For each state machine, flag the class whose name is contained in
      the state-machine name (case-insensitive substring) — a common
      convention (``OrderStateMachine`` → ``Order``).
    * For the object model, list which classes have instances so the LLM
      can treat those as seed data.
    * For the agent model, signal its presence (the agent typically wires
      into the whole app, not any single class).
    """
    try:
        class_names = [c.name for c in domain_model.get_classes()]
    except Exception:
        class_names = []

    links: dict[str, Any] = {}

    # State machine ↔ class
    if sm_json:
        sm_bindings = []
        for sm in sm_json:
            name = sm.get("name", "")
            name_lower = name.lower()
            match = next(
                (c for c in class_names if c and c.lower() in name_lower and c.lower() != name_lower),
                None,
            )
            if match:
                sm_bindings.append({
                    "state_machine": name,
                    "governs_class": match,
                })
        if sm_bindings:
            links["state_machine_bindings"] = sm_bindings

    # Object model ↔ class
    if object_json:
        classes_with_instances = sorted({
            o.get("class") for o in object_json.get("objects", []) if o.get("class")
        })
        if classes_with_instances:
            links["classes_with_instances"] = classes_with_instances

    # Agent presence
    if agent_json:
        links["agent_present"] = True

    return links or None


# File extensions that are never worth inlining (binary, locks, archives).
_SNAPSHOT_SKIP_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".zip", ".gz",
    ".woff", ".woff2", ".ttf", ".eot", ".pyc", ".db", ".sqlite",
    ".lock",
}
_SNAPSHOT_SKIP_NAMES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "Cargo.lock"}
# Minified bundles and source maps: one line can hold 100k chars of build output.
_SNAPSHOT_SKIP_SUFFIXES = (".min.js", ".min.css", ".map")


def is_bulk_file(fname: str) -> bool:
    """Lock files, minified bundles, source maps and binaries: written by
    tools, never by the model, and not worth inlining or searching."""
    lower = fname.lower()
    return (fname in _SNAPSHOT_SKIP_NAMES or lower.endswith(_SNAPSHOT_SKIP_SUFFIXES)
            or os.path.splitext(lower)[1] in _SNAPSHOT_SKIP_EXTENSIONS)


_SNAPSHOT_SKIP_DIRS = {
    ".besser_snapshot", "node_modules", "target", "__pycache__", ".git",
    "dist", "build", ".next", ".gradle", "venv", ".venv",
    COMMAND_OUTPUT_DIR,
}

# Route decorators + mount/prefix/port patterns for the endpoint manifest.
_ENDPOINT_DECORATOR_RE = re.compile(
    r"@(?P<var>\w+)\.(?P<method>get|post|put|patch|delete|head|options)\("
    r"\s*(?P<q>[\"'])(?P<path>.*?)(?P=q)",
    re.IGNORECASE | re.DOTALL,
)
_APIROUTER_PREFIX_RE = re.compile(
    r"APIRouter\([^)]*\bprefix\s*=\s*[\"']([^\"']*)[\"']", re.DOTALL
)
_INCLUDE_ROUTER_PREFIX_RE = re.compile(
    r"include_router\(\s*(?P<ref>[\w.]+)[^)]*\bprefix\s*=\s*[\"'](?P<prefix>[^\"']*)[\"']",
    re.DOTALL,
)
_UVICORN_PORT_RE = re.compile(r"uvicorn\.run\([^)]*\bport\s*=\s*(\d+)", re.DOTALL)
_IMPORT_ALIAS_RE = re.compile(
    r"^[^\S\n]*(?:from\s+[\w.]*\brouters\s+import\s+(?P<mod1>\w+)(?:\s+as\s+(?P<alias1>\w+))?"
    r"|import\s+[\w.]*routers\.(?P<mod2>\w+)(?:\s+as\s+(?P<alias2>\w+))?)",
    re.MULTILINE,
)
_METHOD_ORDER = {"GET": 0, "POST": 1, "PUT": 2, "PATCH": 3, "DELETE": 4, "HEAD": 5, "OPTIONS": 6}


def _norm_path(*parts: str) -> str:
    """Join URL fragments and collapse duplicate slashes, keep leading slash.

    Whitespace is collapsed and the result capped because these paths come
    from a regex over workspace source, matched with DOTALL: a route literal
    containing real newlines would otherwise render as its own lines inside
    the endpoint manifest, a system-prompt block framed as the only routes
    that exist, to be called verbatim. A URL path has no legitimate newline.
    """
    joined = "/".join(p.strip("/") for p in parts if p and p.strip("/"))
    path = "/" + joined
    # Preserve a single trailing slash if any source fragment had one.
    if parts and parts[-1].endswith("/") and not path.endswith("/"):
        path += "/"
    return re.sub(r"\s+", " ", re.sub(r"/{2,}", "/", path)).strip()[:200]


def _route_line(methods: set[str], path: str) -> str:
    return f"  {', '.join(sorted(methods, key=lambda x: _METHOD_ORDER.get(x, 99))):<20} {path}"


def _counted_routes(output_dir: str, found: list[tuple[str, str, str, str, str]]) -> tuple[str, bool]:
    """Routes counted per served path, with the file that holds them and the mount it does not show, and
    whether that covers every write route. Empty when none can be counted. A route whose listed path is not the one ``include_prefixes``
    reads from the code keeps its line in the list.

    ``found``: (file, router name, method, listed path, decorator path) each.
    """
    root = Path(output_dir).resolve()
    parsed, _ = source_files(root)
    bindings = {path: router_bindings(tree) for path, tree in parsed.items()}
    served = include_prefixes(parsed, bindings, [])
    by_source: dict[tuple[str, str], set[tuple[str, str]]] = {}  # (file, mount) -> its (method, path)s
    exact: dict[str, set[str]] = {}
    for file, name, method, full, raw in found:
        own_prefix = bindings.get(root / file, {}).get(name, ("", None))[1]
        mounts = served.get((root / file, name), [])
        if (len(mounts) == 1 and None not in (mounts[0], own_prefix)
                and _norm_path(mounts[0], own_prefix, raw) == full):
            by_source.setdefault((file, mounts[0]), set()).add((method, full))
        else:
            exact.setdefault(full, set()).add(method)
    lines = []
    for (file, mount), routes in by_source.items():
        static = {path: path.split("{")[0] for _, path in routes}
        common = posixpath.commonpath(static.values())
        counts = Counter(common if common != "/" else "/" + static[path].split("/")[1] for _, path in routes)
        mounted = f", mounted at {_norm_path(mount)}" if mount else ""
        lines += [f"  {group}: {count} route{'s' if count != 1 else ''} in {file}{mounted}"
                  for group, count in counts.items()]
    listed = "\n".join(_route_line(methods, path) for path, methods in sorted(exact.items()))
    counted = "\n\n".join(filter(None, [listed, "\n".join(sorted(lines)), ENDPOINT_SHORT_NOTE])) if lines else ""
    return counted, all(methods == {"GET"} for methods in exact.values())


def build_endpoint_manifest(output_dir: str, max_routes: int = 250, *,
                            response_model=None, mutation_coverage: bool = True,
                            use_client: bool = False, recap: bool = False, short: bool = False,
                            generated: bool = True) -> str:
    """List the EXACT HTTP routes the generated backend serves.

    The LLM-authored frontend otherwise reconstructs each URL from the router
    file + where it is mounted and drifts — pluralizes (``/books``), adds an
    ``/api`` prefix, or drops the trailing slash — producing runtime 404s that
    look like a finished app. Handing it the already-served paths removes that
    reconstruction entirely.

    Parsed STATICALLY from the generated FastAPI routers (no import / no code
    execution). Returns ``""`` when no HTTP routes are found (non-backend runs),
    so the caller can omit the section.

    ``response_model``: the domain model the routers were generated from by
    ``router.py.j2``; adds what create/update return. ``mutation_coverage``:
    False keeps only the request shapes of the mutation inventory.
    ``use_client``: with a generated typed client in the workspace, the section
    leads with its functions (``api_client_section``) and lists only the
    routes they do not cover; the checks that parse the routes leave it off.
    ``recap``: for a small context window, routes counted per path group
    (``ENDPOINT_RECAP_NOTE``) and the mutation inventory cut to its request
    shapes, each only where that is shorter. ``short``: for every other window, the same with
    the files of each group (``_counted_routes``, ``ENDPOINT_SHORT_NOTE``) and ``WRITE_ROUTES_NOTE``. ``generated``: False for a
    backend no BESSER generator wrote, whose framework is not named.
    """
    port = None
    app_prefix_by_module: dict[str, str] = {}
    router_files: list[tuple[str, str, str]] = []  # (module_basename, content, workspace path)

    for root, dirs, files in walk_plain(output_dir):
        dirs[:] = [d for d in dirs if d not in _SNAPSHOT_SKIP_DIRS]
        for fname in files:
            if not fname.endswith(".py"):
                continue
            fpath = os.path.join(root, fname)
            try:
                content = open(fpath, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue

            if port is None:
                m = _UVICORN_PORT_RE.search(content)
                if m:
                    port = int(m.group(1))

            # App/mount file: map each mounted router module -> its include prefix
            # (only present if a prefix is actually set; usually none).
            if "include_router(" in content:
                alias_to_mod = {}
                for im in _IMPORT_ALIAS_RE.finditer(content):
                    mod = im.group("mod1") or im.group("mod2")
                    alias = im.group("alias1") or im.group("alias2") or mod
                    if mod:
                        alias_to_mod[alias] = mod
                for inc in _INCLUDE_ROUTER_PREFIX_RE.finditer(content):
                    ref = inc.group("ref").split(".")[0]
                    mod = alias_to_mod.get(ref, ref)
                    app_prefix_by_module[mod] = inc.group("prefix")

            if _ENDPOINT_DECORATOR_RE.search(content):
                router_files.append((os.path.splitext(fname)[0], content,
                                     os.path.relpath(fpath, output_dir).replace("\\", "/")))

    # (method, path) -> collected, deduped
    methods_by_path: dict[str, set[str]] = {}
    found: list[tuple[str, str, str, str, str]] = []  # _counted_routes' rows
    for module, content, rel_path in router_files:
        rp = _APIROUTER_PREFIX_RE.search(content)
        router_prefix = rp.group(1) if rp else ""
        include_prefix = app_prefix_by_module.get(module, "")
        for m in _ENDPOINT_DECORATOR_RE.finditer(content):
            method = m.group("method").upper()
            raw = m.group("path")
            full = _norm_path(include_prefix, router_prefix, raw)
            methods_by_path.setdefault(full, set()).add(method)
            found.append((rel_path, m.group("var"), method, full, raw))

    if not methods_by_path:
        return ""

    base_url = f"http://localhost:{port or 8000}"
    client = api_client_section(output_dir) if use_client else None
    if client is not None:
        client_text, covered = client
        for path, methods in list(methods_by_path.items()):
            methods.difference_update(m for m in list(methods) if (m, path) in covered)
            if not methods:
                del methods_by_path[path]
        if methods_by_path:
            header = (
                f"{client_text}\n\nOther routes the backend serves (base URL {base_url}), not in the client: "
                "call them with apiRequest. test_api takes the client's routes above and these."
            )
        else:
            header = (
                f"{client_text}\n\nThe backend serves no other routes (base URL {base_url}); "
                "call a route you add with apiRequest. test_api takes the client's routes above."
            )
    else:
        header = (
            "The backend already serves the routes below, read from its source: call them "
            "verbatim, a request to any other path will 404."
            if not generated else
            "The FastAPI backend is ALREADY generated and serves only the routes below "
            f"(base URL {base_url}); a request to any other path will 404. Call them "
            "from the frontend verbatim: do NOT add an `/api` prefix, do NOT "
            "pluralize entity names, and keep the trailing slash."
        )

    def _group_key(path: str) -> str:
        segs = [s for s in path.split("/") if s and not s.startswith("{")]
        return segs[0] if segs else path

    paths = sorted(methods_by_path.keys())
    if len(paths) > max_routes:
        paths = paths[:max_routes]
        truncated = len(methods_by_path) - max_routes
    else:
        truncated = 0

    lines: list[str] = []
    last_group = None
    for path in sorted(paths, key=lambda p: (_group_key(p), p)):
        group = _group_key(path)
        if group != last_group:
            if last_group is not None:
                lines.append("")
            last_group = group
        lines.append(_route_line(methods_by_path[path], path))

    body = "\n".join(lines)
    if truncated:
        body += f"\n\n  ... and {truncated} more routes (same conventions)."
    if recap:
        counts: dict[str, int] = {}
        for path, methods in methods_by_path.items():
            counts[_group_key(path)] = counts.get(_group_key(path), 0) + len(methods)
        counted = "\n".join([f"  {group}: {count} route{'s' if count != 1 else ''}"
                             for group, count in sorted(counts.items())] + ["", ENDPOINT_RECAP_NOTE])
        body = min(body, counted, key=len)
    elif short:
        counted, short_writes = _counted_routes(
            output_dir, [row for row in found if row[2] in methods_by_path.get(row[3], ())])
        body = min(body, counted or body, key=len)
    shapes = _response_shape_note(response_model) if response_model is not None else ""
    mutations = build_mutation_manifest(output_dir, coverage=mutation_coverage)
    if (recap or short and short_writes) and mutation_coverage and mutations:
        request_shapes = build_mutation_manifest(output_dir, coverage=False)
        mutations = min(mutations, request_shapes if recap else f"{request_shapes}\n\n{WRITE_ROUTES_NOTE}".strip(),
                        key=len)
    return "\n\n".join(part for part in (header, body, shapes, mutations) if part)


# The typed client the React generator writes, and its listing's share of the prompt.
_API_CLIENT_FILE = "api/generated/client.ts"
API_CLIENT_SECTION_CHARS = 4_000
# The CRUD functions of a class's client object, with the route of each relative to its path P.
_CRUD_FUNCTIONS = {
    "list": ("list()", "GET", ""), "listDetailed": ("listDetailed()", "GET", ""),
    "create": ("create(body)", "POST", ""), "get": ("get(id)", "GET", "{id}/"),
    "update": ("update(id, body)", "PUT", "{id}/"), "delete": ("delete(id)", "DELETE", "{id}/"),
    "count": ("count()", "GET", "count/"), "page": ("page({skip, limit, sort, ...filters})", "GET", "paginated/"),
    "search": ("search(filters)", "GET", "search/"), "bulkCreate": ("bulkCreate(items)", "POST", "bulk/"),
    "bulkDelete": ("bulkDelete(ids)", "DELETE", "bulk/"),
}
_ID_WORD = re.compile(r"\bid\b")
_CRUD_LEGEND = (
    "CRUD(id) at P: list() listDetailed() GET P; create(body) POST P; get(id) update(id, body) delete(id) "
    "GET, PUT, DELETE P{id}/; count() GET Pcount/; page({skip, limit, sort, ...filters}) "
    "GET Ppaginated/, with limit from 1 to 1000 and sort \"name,-other\" (see the PageQuery types); search(filters) "
    "GET Psearch/; bulkCreate(items) POST and bulkDelete(ids) DELETE Pbulk/."
)


def _find_file(output_dir: str, suffix: str) -> str | None:
    """The first file, in sorted walk order, whose workspace path ends with ``suffix``."""
    for root, dirs, files in walk_plain(output_dir):
        dirs[:] = sorted(d for d in dirs if d not in _SNAPSHOT_SKIP_DIRS)
        for fname in sorted(files):
            rel = os.path.relpath(os.path.join(root, fname), output_dir).replace("\\", "/")
            if rel == suffix or rel.endswith("/" + suffix):
                return rel
    return None


def api_client_section(output_dir: str, max_chars: int = API_CLIENT_SECTION_CHARS):
    """The generated typed client, for the prompt: where it is, the rule to call the
    backend through it, and its functions per class, read from the ``api_contract.json``
    it was rendered from.

    Returns ``(text, covered)``, ``covered`` being the ``(method, path)`` routes the listed
    functions call; None without a client or a readable contract. Classes past
    ``max_chars`` are counted, not listed, and their routes are not covered.
    """
    from besser.generators.react.api_client import client_functions, type_names

    client = _find_file(output_dir, _API_CLIENT_FILE)
    contract_path = _find_file(output_dir, "api_contract.json") if client else None
    if contract_path is None:
        return None
    try:
        with open(os.path.join(output_dir, contract_path), encoding="utf-8") as handle:
            contract = json.load(handle)
        functions = client_functions(contract)
        names = type_names(contract)
        paths = {entity["name"]: entity["path"] for entity in contract["entities"]}
        system = [route for route in contract["routes"] if route["group"] == "system"]
    except (OSError, ValueError, KeyError, TypeError):
        logger.debug("api_contract.json not readable for the client section", exc_info=True)
        return None
    by_api: dict[str, dict[str, dict]] = {}
    for call, route in functions.items():
        api, function = call.split(".", 1)
        by_api.setdefault(api, {"entity": route["entity"], "functions": {}})["functions"][function] = route
    lines, covered, uses_crud = [], set(), False
    for api in sorted(by_api):
        entity, calls = by_api[api]["entity"], by_api[api]["functions"]
        line, routes, crud = _client_line(api, entity, paths.get(entity, ""), names.get(entity, {}), calls)
        if sum(len(item) + 1 for item in lines) + len(line) + 1 > max_chars:
            lines.append(f"... and {len(by_api) - len(lines)} more classes, each a `<class>Api` "
                         "object of the same shape (read client.ts).")
            break
        lines.append(line)
        covered |= routes
        uses_crud |= crud
    if system:
        # The client's apiSystem object calls the contract's system routes.
        lines.append("- apiSystem: " + "; ".join(f"{r['op']}() {r['method']} {r['path']}" for r in system))
        covered |= {(route["method"], route["path"]) for route in system}
    folder = client.rsplit("/", 1)[0]
    text = (
        f"`{client}` is the frontend's typed API client, with the record and body types in "
        f"`{folder}/types.ts`, both rendered from `{contract_path}`. Frontend code calls the backend "
        "only through it (from `src/pages/`: `import { <class>Api, ApiError } from \"../api/generated/client\"`). "
        "Each function returns the plain record, list or count (the response wrappers below never reach "
        "the caller) and throws an ApiError with `status`, `message` and `fields`. Call a route you add "
        "yourself with `apiRequest(method, path, { query, body })` from the same file; a fetch or axios "
        "call to a route the client covers is reported. The write tools refuse these generated files: "
        "regenerating rewrites them.\n\n" + "\n".join(lines)
    )
    return (text + ("\n" + _CRUD_LEGEND if uses_crud else "")), covered


def _client_line(api: str, entity: str, path: str, names: dict, calls: dict) -> tuple[str, set, bool]:
    """One class's client functions: CRUD shorthand when every CRUD function sits at its usual route."""
    crud = {function: route for function, route in calls.items() if function in _CRUD_FUNCTIONS}
    key = next((route["path_params"] for route in crud.values() if route["path_params"]), [])
    params = ", ".join(param["name"] for param in key)
    id_path = "/".join("{" + param["name"] + "}" for param in key)
    usual = bool(path) and set(crud) >= set(_CRUD_FUNCTIONS) - {"listDetailed"} and all(
        (route["method"], route["path"]) == (method, path + suffix.replace("{id}", id_path))
        for function, route in crud.items() for _, method, suffix in [_CRUD_FUNCTIONS[function]])
    parts = []
    if usual:
        parts.append(f"CRUD({params}) at {path}")
    else:
        parts.extend(" ".join((_ID_WORD.sub(params or "id", _CRUD_FUNCTIONS[function][0]), route["method"],
                               route["path"])) for function, route in crud.items())
    # The other functions by owner (``relations.tags``, ``methods``), then by route path.
    grouped: dict[str, dict[str, list[str]]] = {}
    for function, route in calls.items():
        if function in crud:
            continue
        owner, name = function.rsplit(".", 1)
        args = [param["name"] for param in route["path_params"]]
        if route["group"] == "method" and route.get("parameters"):
            args.append("{" + ", ".join(f"{p['name']}?" for p in route["parameters"]) + "}")
        grouped.setdefault(owner, {}).setdefault(route["path"], []).append(
            f"{name}({', '.join(args)}) {route['method']}")
    for owner, by_path in grouped.items():
        parts.append(f"{owner}: " + " | ".join(f"{', '.join(fns)} {p}" for p, fns in by_path.items()))
    body = names.get("create")
    line = f"- {api} ({names.get('record', entity)}{f', body {body}' if body else ''}): " + "; ".join(parts)
    return line, {(route["method"], route["path"]) for route in calls.values()}, usual


# Generators whose FastAPI routers come from besser/generators/backend/templates/router.py.j2.
ROUTER_TEMPLATE_GENERATORS = frozenset({"generate_fastapi_backend", "generate_web_app"})

def mutation_coverage_applies(domain_model, requirements: list[dict] | None) -> bool:
    """Whether the relationship-mutation coverage block is rendered.

    ``requirements`` is the ledger plus the rejected model rules, or None when it is
    not known (extraction failed, was not attempted, or ran before a resume). Any
    requirement keeps the block: the extractor's ``kind`` label varies between runs
    of one request, so it cannot decide. With a ledger known to be empty, the model
    decides: a constraint, a rejected constraint, or a lower bound on a to-many end.
    """
    if requirements is None or requirements:
        return True
    if domain_model is None:
        return False
    if list(getattr(domain_model, "constraints", None) or []) or getattr(domain_model, "conversion_issues", None):
        return True
    return any(end.multiplicity.min > 0 and end.multiplicity.max > 1
               for association in domain_model.associations for end in association.ends)


def create_response_keys(domain_model) -> dict[str, list[str]]:
    """Per class, the top-level keys of its generated create/update response; ``[]`` for the bare record.

    Mirrors ``router.py.j2``: a class (or a parent) with a navigable binary end to
    many, or a link through an association class, returns ``{"<class lowercased>":
    record, ...id lists}``. The id lists are keyed ``<other class lowercased>_ids``
    for an N:M end, ``<other end>_ids`` for a 1:N end or an association-class link,
    in that order. An N:M end is keyed by its own name instead when the class links
    to itself (both ends are listed) or has several N:M links to the same class.
    Before them come the same lists under the plain name of each end to many, unless
    another value has that key.
    An association class itself returns the bare record.
    """
    from besser.BUML.metamodel.structural import AssociationClass

    by_association = {cls.association.name for cls in domain_model.get_classes()
                      if isinstance(cls, AssociationClass)}
    keys: dict[str, list[str]] = {}
    for cls in domain_model.get_classes():
        many_to_many, linked, linked_to_many, one_to_many = [], [], [], []
        if not isinstance(cls, AssociationClass):
            for owner in [cls, *sorted(cls.all_parents(), key=lambda parent: parent.name)]:
                for association in sorted(owner.associations, key=lambda association: association.name):
                    ends = sorted(association.ends, key=lambda end: end.name)
                    if len(ends) != 2:
                        continue
                    is_self = ends[0].type.name == ends[1].type.name
                    if is_self:
                        # The far end of a self-association is its collection end.
                        own, other = (ends[1], ends[0]) if ends[0].multiplicity.max > 1 else (ends[0], ends[1])
                    else:
                        own, other = (ends[0], ends[1]) if ends[0].type.name == owner.name else (ends[1], ends[0])
                    if not other.is_navigable:
                        continue
                    if association.name in by_association:
                        linked.append(f"{other.name}_ids")
                        if other.multiplicity.max > 1:
                            linked_to_many.append(other.name)
                    elif own.multiplicity.max > 1 and other.multiplicity.max > 1:
                        many_to_many.append(other)
                        if is_self and own.is_navigable:
                            many_to_many.append(own)
                    elif own.multiplicity.max == 1 and other.multiplicity.max > 1:
                        one_to_many.append(other.name)
        targets = [end.type.name for end in many_to_many]
        sent = [*(end.name for end in many_to_many), *linked_to_many, *one_to_many]
        many_to_many = [
            f"{end.name}_ids" if end.type.name == cls.name or targets.count(end.type.name) > 1
            else f"{end.type.name.lower()}_ids"
            for end in many_to_many]
        id_lists = list(dict.fromkeys(many_to_many + linked + [f"{name}_ids" for name in one_to_many]))
        sent = [name for name in sent if name not in (cls.name.lower(), *id_lists)]
        keys[cls.name] = [cls.name.lower(), *sent, *id_lists] if id_lists else []
    return keys


def _short_keys(names: list[str]) -> list[str]:
    """``names`` with each pair ``x`` and ``x_ids`` as one ``x*``."""
    pairs = {name: f"{name}_ids" for name in names if f"{name}_ids" in names}
    return [f"{name}*" if name in pairs else name for name in names if name not in pairs.values()]


def _response_shape_note(domain_model) -> str:
    """What the generated routers return: the actual top-level keys of each wrapped entity."""
    from besser.BUML.metamodel.structural import AssociationClass

    try:
        keys = create_response_keys(domain_model)
        association_classes = {cls.name for cls in domain_model.get_classes() if isinstance(cls, AssociationClass)}
    except Exception:
        logger.debug("Response shape derivation failed", exc_info=True)
        return ""
    if not keys:
        return ""
    wrapped = sorted(name for name, names in keys.items() if names)
    if wrapped:
        listed = "; ".join(f"{name} {{{', '.join(_short_keys(keys[name]))}}}" for name in wrapped)
        create = (f"POST and PUT return these top-level keys (x* is x and x_ids) for {listed} - a "
                  f"created {wrapped[0]}'s id is {{{{N.{keys[wrapped[0]][0]}.id}}}} in test_api; every other entity's POST and PUT return "
                  "the bare record ({{N.id}}).")
    else:
        create = "POST and PUT return the bare record ({{N.id}} in test_api)."
    bare = sorted(name for name, names in keys.items() if not names and name not in association_classes)
    example = (f" (GET /{bare[0].lower()}/1/ -> {{\"{bare[0].lower()}\": {{...}}}})" if bare else "")
    return (f"Response shapes (generated routers): {create} GET /<entity>/{{id}}/ wraps EVERY entity except an "
            "association class under its lowercased name, also one whose POST is bare"
            f"{example}, with the same lists of ids. List rows are flat, with an `<end>_id` column per to-one "
            "end; ?detailed=true nests related objects.")


def build_scaffold_snapshot(
    output_dir: str,
    max_file_lines: int = 150,
    total_char_budget: int = 24_000,
) -> str:
    """Render the contents of small scaffold files for the system prompt.

    The inventory only lists paths + sizes, while Rule 8 ("read before
    modify") forces the LLM to spend its first 2-4 turns on read_file
    calls against the same scaffold files. Inlining them up front — the
    system prompt is constant across turns, so this is paid once — cuts
    those round-trips entirely.

    Files are included smallest-first, only when <= ``max_file_lines``
    lines, under a global ``total_char_budget``. Binary / lock files and
    dependency dirs are skipped. Returns "" when nothing qualifies.
    """
    candidates: list[tuple[int, str, str]] = []  # (size, rel_path, content)
    for root, dirs, files in walk_plain(output_dir):
        dirs[:] = [d for d in dirs if d not in _SNAPSHOT_SKIP_DIRS]
        for fname in files:
            if fname.startswith(".besser_") or is_bulk_file(fname):
                continue
            fpath = os.path.join(root, fname)
            rel = os.path.relpath(fpath, output_dir).replace("\\", "/")
            try:
                size = os.path.getsize(fpath)
                if size > total_char_budget:
                    continue
                with open(fpath, "r", encoding="utf-8") as fh:
                    content = fh.read()
            except (OSError, UnicodeDecodeError):
                continue
            if content.count("\n") + 1 > max_file_lines:
                continue
            candidates.append((size, rel, content))

    if not candidates:
        return ""

    sections: list[str] = []
    used = 0
    skipped: list[str] = []
    for size, rel, content in sorted(candidates):
        block = f"### `{rel}`\n\n```\n{content}\n```\n"
        if used + len(block) > total_char_budget:
            skipped.append(rel)
            continue
        used += len(block)
        sections.append(block)

    if not sections:
        return ""
    if skipped:
        sections.append(
            "_Not shown (budget): "
            + ", ".join(f"`{p}`" for p in skipped[:20])
            + " — use read_file for these._\n"
        )
    return "\n".join(sections)


_SYMBOL_PATTERNS = {
    ".py": re.compile(r"^(?:async\s+)?(?:def|class)\s+(\w+)", re.M),
    ".js": re.compile(
        r"^export\s+(?:default\s+)?(?:async\s+)?(?:function|const|class|let)\s+(\w+)", re.M
    ),
    ".ts": re.compile(
        r"^export\s+(?:default\s+)?(?:declare\s+)?(?:async\s+)?"
        r"(?:function|const\s+enum|const|class|let|interface|type|enum)\s+(\w+)", re.M
    ),
}
_SYMBOL_PATTERNS[".jsx"] = _SYMBOL_PATTERNS[".mjs"] = _SYMBOL_PATTERNS[".js"]
_SYMBOL_PATTERNS[".tsx"] = _SYMBOL_PATTERNS[".ts"]
_SYMBOL_CAP = 10
# Listed after the functions, constants and classes, so the cap drops types first.
_TYPE_ONLY_KEYWORDS = ("interface", "type")
# A component's configuration surface: the fields of its ``...Props`` / ``...Options``
# interfaces, so a generated component is configured, not read whole or patched.
_PROPS_INTERFACE_RE = re.compile(
    r"^(?:export\s+)?interface\s+(\w*(?:Props|Options))\b[^{\n]*\{\n(.*?)^\}", re.M | re.S)
_PROPS_FIELD_RE = re.compile(r"^([ \t]+)(\w+)(\?)?\s*:", re.M)
_PROPS_CARD_CHARS = 400

# Inventory hygiene: an alphabetical path cap otherwise fills with .besser_*
# records, __pycache__/*.pyc and .db files and drops real source. Junk is
# skipped, code files sort first, and the cap is wide enough for any scaffold.
_INVENTORY_SKIP_EXTENSIONS = {
    ".pyc", ".pyo", ".db", ".sqlite", ".sqlite3", ".lock", ".zip", ".gz", ".tar",
}
_INVENTORY_MAX_FILES = 150


def _symbol_map(path: str) -> str:
    """``name@line`` for each top-level def/class/export, capped; ``""`` for
    non-code files or on any read problem."""
    pattern = _SYMBOL_PATTERNS.get(os.path.splitext(path)[1].lower())
    if pattern is None:
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            text = fh.read()
    except OSError:
        return ""
    matches = sorted(pattern.finditer(text), key=lambda m: m.group(0).split()[-2] in _TYPE_ONLY_KEYWORDS)
    found = [f"{m.group(1)}@{text.count(chr(10), 0, m.start()) + 1}" for m in matches]
    if len(found) > _SYMBOL_CAP:
        symbols = ", ".join(found[:_SYMBOL_CAP]) + f" (+{len(found) - _SYMBOL_CAP} more)"
    else:
        symbols = ", ".join(found)
    cards = "; ".join(_props_cards(text)) if path.lower().endswith((".ts", ".tsx")) else ""
    if len(cards) > _PROPS_CARD_CHARS:
        cards = cards[:_PROPS_CARD_CHARS].rsplit(",", 1)[0] + ", ...}"
    return " | ".join(part for part in (symbols, cards) if part)


def _props_cards(text: str) -> list[str]:
    """``Name{field, optional?}`` for each props or options interface: its top-level fields only."""
    cards = []
    for match in _PROPS_INTERFACE_RE.finditer(text):
        fields = _PROPS_FIELD_RE.findall(match.group(2))
        if not fields:
            continue
        indent = min(len(spaces) for spaces, _, _ in fields)
        names = [name + optional for spaces, name, optional in fields if len(spaces) == indent]
        cards.append(f"{match.group(1)}{{{', '.join(names)}}}")
    return cards


def recap_inventory(inventory: str, named: str, *, short: bool = False) -> str:
    """``inventory`` (``build_inventory``'s text and the notes appended to it) with its
    file lines grouped per directory, names only. A file whose path or name ``named``
    mentions keeps its line (size and symbols). Every other line is kept as it is.
    ``short``: for a window that is not small, the property lists of components stay too,
    and ``inventory`` itself where that is shorter."""
    out: list[str] = []
    directories: dict[str, list[str]] = {}
    components: dict[str, list[str]] = {}
    kept: list[str] = []
    anchor = None
    for line in inventory.split("\n"):
        match = _INVENTORY_FILE_LINE.match(line)
        if not match:
            out.append(line)
            continue
        if anchor is None:
            anchor = len(out)
        path = match.group("path")
        directory, _, name = path.rpartition("/")
        if path in named or re.search(rf"(?<![\w./-]){re.escape(name)}(?!\w)", named):
            kept.append(line)
            continue
        names = directories.setdefault(directory, [])
        if short and match.group("cards"):
            components.setdefault(directory, []).append(f"{name} {match.group('cards')}")
        else:
            names.append(name)
    if anchor is None:
        return inventory
    grouped = []
    for directory, names in directories.items():
        cards = components.get(directory, [])
        count = len(cards) + len(names)
        shown = ", ".join(cards + names[:_RECAP_NAMES_PER_DIRECTORY])
        more = f" (+{len(names) - _RECAP_NAMES_PER_DIRECTORY} more)" if len(names) > _RECAP_NAMES_PER_DIRECTORY else ""
        grouped.append(f"  - {directory or '.'}/ ({count} file{'s' if count != 1 else ''}): {shown}{more}")
    note = INVENTORY_SHORT_NOTE if short else INVENTORY_RECAP_NOTE
    recapped = "\n".join(out[:anchor] + [note] + grouped + kept + out[anchor:])
    return min(inventory, recapped, key=len) if short else recapped


# The generators whose output serves create, read, update and delete for every class.
_CRUD_GENERATORS = ("generate_fastapi_backend", "generate_web_app", "generate_rest_api", "generate_django")


# Where the generated backend runs a rule for every route (docs/source/generators/backend.rst, "Rules on a
# record"). Near the top of the inventory, which the planner reads cut to its first characters.
RULES_PLACE = (
    "Rules on records belong in extensions.py beside main_api.py (loaded at start, never regenerated), not in "
    "routers: before_insert and before_update listeners on the class (propagate=True for subclasses) raising "
    "HTTPException. Every route writing the record or a link to it runs them. For a many-to-many link, use a "
    "before_commit listener on database.SessionLocal. If database.py has FUNCTIONS, write check_X(x, db), "
    "before_delete_X, after_change_X for a class X instead, for links too. Attributes in its COMPUTED need no code."
)
_LOADS_EXTENSIONS = 'import_module("extensions")'


def links_skip_listeners(output_dir: str, backend: str) -> bool:
    """Whether a router of ``backend`` (a folder of ``output_dir``) writes the key of linked records with a
    bulk statement and does not also set it on each record: a bulk statement runs no listener, so a rule in
    ``extensions.py`` can be got round from the other side of the link. So are the apps made with BESSER
    up to 9.0.3; a later router sets both (``router.py.j2``)."""
    folder = os.path.join(output_dir, backend, "routers")
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else ():
        text = read_plain_text(os.path.join(folder, name)) if name.endswith(".py") else None
        try:
            tree = ast.parse(text or "")
        except (SyntaxError, ValueError):
            continue
        for function in ast.walk(tree):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            nodes = list(ast.walk(function))
            in_bulk = Counter(
                key.attr for node in nodes
                if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "update"
                and any(keyword.arg == "synchronize_session" for keyword in node.keywords)
                and node.args and isinstance(node.args[0], ast.Dict)
                for key in node.args[0].keys if isinstance(key, ast.Attribute))
            on_records = Counter(target.attr for node in nodes if isinstance(node, ast.Assign)
                                 for target in node.targets if isinstance(target, ast.Attribute))
            if in_bulk - on_records:
                return True
    return False


def build_inventory(output_dir: str, domain_model, generator_name: str | None, options: dict | None = None) -> str:
    """
    Describe what the generator produced -- for the LLM's context.

    Args:
        output_dir: Path to the output directory.
        domain_model: The BUML domain model, or None when the run is
            driven by a non-class primary (state machine, agent, etc.).
            When None, the domain-specific lines (entities, enums,
            associations) are omitted rather than showing empty values.
        generator_name: Name of the generator that was used, or None for a
            project no generator wrote.
        options: The generator's options the app was made with.

    Returns:
        A human-readable inventory string.
    """
    # List files, each with its top-level symbols and their line numbers.
    # The scaffold is not pasted whole into the prompt, so this map is how
    # the model finds the region it needs and reads it with read_file
    # offset/limit instead of the whole file (aider's repo map, kept to
    # top-level names: a few hundred tokens). Code files first, so a cap
    # can only ever drop assets and notes.
    files: list[tuple[int, str, str]] = []
    loads_extensions = False
    for root, _dirs, filenames in walk_project(output_dir, _SNAPSHOT_SKIP_DIRS, written_only=True):
        for f in filenames:
            ext = os.path.splitext(f)[1].lower()
            if f.startswith(".besser_") or f in _SNAPSHOT_SKIP_NAMES:
                continue
            if ext in _INVENTORY_SKIP_EXTENSIONS:
                continue
            full = os.path.join(root, f)
            rel = os.path.relpath(full, output_dir).replace(chr(92), '/')
            size = os.path.getsize(full)
            if f == "main_api.py":
                with open(full, encoding="utf-8", errors="ignore") as source:
                    loads_extensions |= (_LOADS_EXTENSIONS in source.read()
                                         and not links_skip_listeners(output_dir, os.path.dirname(rel)))
            symbols = _symbol_map(full)
            files.append((
                0 if ext in _SYMBOL_PATTERNS else 1,
                rel,
                f"{rel} ({size:,} bytes)" + (f": {symbols}" if symbols else ""),
            ))
    files.sort()

    # First, where the planner and the agent read it before a file list that may be cut: what is
    # there already, then where the rules still to write belong.
    lines = _provided_by_generated_code([rel for _, rel, _ in files], output_dir, domain_model)
    if loads_extensions:
        lines.append(RULES_PLACE)
    lines.append(f"Generator `{generator_name}` produced {len(files)} files:" if generator_name
                 else f"The existing project has {len(files)} files:")
    for _, _, entry in files[:_INVENTORY_MAX_FILES]:
        lines.append(f"  - {entry}")
    if len(files) > _INVENTORY_MAX_FILES:
        lines.append(f"  ... and {len(files) - _INVENTORY_MAX_FILES} more files")

    if domain_model is not None:
        try:
            # Sorted: both are sets of id-hashed elements, so their order changes between runs.
            class_names = sorted(c.name for c in domain_model.get_classes())
            enum_names = sorted(e.name for e in domain_model.get_enumerations())
            served = generator_name in _CRUD_GENERATORS and not (options or {}).get("http_methods")
            lines.append(f"\n{'Entities with full CRUD' if served else 'Model classes'}: {', '.join(class_names)}")
            if enum_names:
                lines.append(f"Enumerations: {', '.join(enum_names)}")
            lines.append(f"Associations: {len(domain_model.associations)} relationships")
        except Exception:
            # Malformed / partially-constructed domain model — skip the
            # domain-specific lines rather than spraying tracebacks into
            # the LLM prompt.
            pass

    if generator_name == "generate_web_app":
        lines.append("\nBackend: FastAPI with SQLAlchemy ORM + Pydantic schemas")
        lines.append("Frontend: React + TypeScript + Vite + Tailwind CSS")
        lines.append("Generated components (src/components/): configure them through the props and options "
                     "listed above (a TableBlock's `options` are TableComponent's TableOptions); edit their "
                     "source only to fix a defect in it. add_component adds one that is not listed.")
        if (options or {}).get("docker") is not False:
            lines.append("Docker: docker-compose.yml + Dockerfiles")
        # List frontend pages
        pages = []
        for root, dirs, filenames in walk_plain(output_dir):
            dirs[:] = [d for d in dirs if d not in _SNAPSHOT_SKIP_DIRS]
            for f in filenames:
                if "/pages/" in os.path.join(root, f).replace("\\", "/") and f.endswith((".tsx", ".jsx")):
                    pages.append(f.replace(".tsx", "").replace(".jsx", ""))
        if pages:
            lines.append(f"Frontend pages: {', '.join(sorted(pages))}")
    elif generator_name == "generate_fastapi_backend":
        lines.append("\nBackend: FastAPI with SQLAlchemy ORM + Pydantic schemas (modular)")
        lines.append(
            "Files: main_api.py (slim app + include_router calls), database.py "
            "(engine/session), routers/<Class>.py (endpoints per class, @router), "
            "sql_alchemy.py, pydantic_classes.py, bal_stdlib.py, requirements.txt"
        )

    return "\n".join(lines)


# The start of the docstring the schema template gives a validator it wrote; an invariant it could
# not enforce is a comment there.
_OCL_VALIDATOR_DOC = "OCL Constraint: "


def _ocl_validators(source: str) -> dict[str, set[tuple[str, str]]]:
    """{invariant: {(class, code of its validator)}} of a generated ``pydantic_classes.py``; the
    validator's own name, which counts the rules of a field, is left out."""
    found: dict[str, set[tuple[str, str]]] = {}
    for cls in ast.parse(source).body:
        for item in cls.body if isinstance(cls, ast.ClassDef) else ():
            doc = ast.get_docstring(item) if isinstance(item, ast.FunctionDef) else None
            if doc and doc.startswith(_OCL_VALIDATOR_DOC):
                item.name = ""
                found.setdefault(doc.removeprefix(_OCL_VALIDATOR_DOC), set()).add((cls.name, ast.dump(item)))
    return found


def _validators_of_model(domain_model) -> list[dict[str, set[tuple[str, str]]]]:
    """The validators the schema generator writes for ``domain_model`` now, in the backend whose
    ``database.py`` checks rules before a commit and in the one without it."""
    from besser.generators.pydantic_classes import PydanticGenerator

    written = []
    for at_commit in (True, False):
        with tempfile.TemporaryDirectory() as folder:
            PydanticGenerator(domain_model, backend=True, output_dir=folder, rules_checked_at_commit=at_commit).generate()
            with open(os.path.join(folder, "pydantic_classes.py"), encoding="utf-8") as handle:
                written.append(_ocl_validators(handle.read()))
    return written


def enforced_invariants(output_dir: str, paths, domain_model) -> dict[str, list[str]]:
    """{schema file: names} of the invariants of ``domain_model`` that a generated request schema validates.

    A name counts only when its validators in the ``pydantic_classes.py`` are the ones the generator
    writes for the model as it is now: a rule changed in the diagram since the file was generated, or a
    validator someone edited, is not enforced as the model says. Without a model nothing counts."""
    found: dict[str, list[str]] = {}
    expected = None
    for rel in paths:
        if rel.rsplit("/", 1)[-1] != "pydantic_classes.py" or not getattr(domain_model, "constraints", None):
            continue
        try:
            with open(os.path.join(output_dir, rel), encoding="utf-8") as handle:
                in_file = _ocl_validators(handle.read())
            if in_file and expected is None:
                expected = _validators_of_model(domain_model)
        except Exception as exc:  # an unreadable file, or a model the generator refuses
            logger.warning("Which invariants %s enforces is not known: %s: %s", rel, type(exc).__name__, exc)
            continue
        names = sorted(name for name, code in in_file.items() if any(code == wanted.get(name) for wanted in expected))
        if names:
            found[rel] = names
    return found


def _provided_by_generated_code(paths: list[str], output_dir: str, domain_model) -> list[str]:
    """What the generated code already does that a planner or an agent otherwise sets out to add
    or to check, read from the generated files themselves. Empty when none of it is there."""
    provided = [f"  - These invariants of the model are enforced by the generated request schemas ({rel}): "
                f"{', '.join(names)} ({VALIDATED_WHERE})."
                for rel, names in enforced_invariants(output_dir, paths, domain_model).items()]
    provided += ["  - A request the backend refuses (a 4xx answer with a `detail`) is shown to the user "
                 f"as that message by the generated forms, tables and method buttons ({rel}): the `detail` "
                 "is all the user reads, so it names what was refused and why (which record, which values)."
                 for rel in paths if rel.endswith("src/components/runtime/errorText.ts")]
    if not provided:
        return []
    return ["Already provided by the generated code (a task that adds, shows or re-checks one of these "
            "adds nothing):", *provided, ""]
