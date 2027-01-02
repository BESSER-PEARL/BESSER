"""The Phase 2 request prefix (system prompt + tool schemas) stays within its budget.

Every Phase 2 turn re-sends that prefix; without prompt caching it is paid in
full on each turn, so it must not grow back silently. Provider caching also
needs it byte-identical for the same inputs. ``prompt_budget.py`` builds the
prefix through the orchestrator's own code paths.
"""
import json
import re

import pytest

from besser.BUML.metamodel.gui import GUIModel, Module, Screen, Text
from besser.spec_driven_agent.agent.prompt_builder import WRITE_ROUTES_NOTE, build_inventory, build_system_prompt
from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.agent.tools import get_all_tools_including_generators
from besser.spec_driven_agent.planning.target import BACKEND, WEB_APP, Target
from tests.spec_driven_agent.prompt_budget import FIXTURES, breakdown, phase2_request
from tests.spec_driven_agent.shelf_app import shelf_model

# Room for small wording fixes; anything larger should be a deliberate raise.
HEADROOM = 0.06

# Characters measured when the budget was pinned. Raise one only on purpose,
# saying in the commit what the extra prefix buys. Re-measure with
# `python -m tests.spec_driven_agent.prompt_budget` from the repo root: it
# prints chars per fixture, section and tool.
# +458 tools_chars with a domain model: read_model (December 2026), the repair recap's way to the
# rest of the model on a small window.
# +1,088 tools_chars across all fixtures (December 2026): modify_file batched edits[], scoped
# list_files (path/glob), and search_in_files (path/context_lines/output_mode) to cut multi-turn loops.
# -192 tools_chars with a domain model (December 2026): test_api's description reworded without
# dropping a rule (test_long_tool_descriptions.py); run_command, not in these shell-less fixtures, -316.
# -3,400 to -21,400 system_chars with a scaffold (January 2027): every model gets the short file and route
# lists, and the rule on building a CRUD frontend goes only to apps without a generated one.
BASELINES = {
    "shelf": {"system_chars": 15_530, "tools_chars": 12_613},
    # shelf with the generated typed client: its section replaces the client's routes in the manifest.
    "shelf_client": {"system_chars": 19_881, "tools_chars": 12_613},
    "shelf_no_requirements": {"system_chars": 14_656, "tools_chars": 12_613},
    "conference": {"system_chars": 22_606, "tools_chars": 12_613},
    "state_machine": {"system_chars": 13_374, "tools_chars": 7_827},
}

# Per-section and per-tool sizes at the same point, only to name what grew.
BASELINE_SECTIONS = {
    "shelf": {"role_plan": 1589, "rules": 9635, "tail_header": 31, "models": 803,
              "data_contract": 1618, "inventory": 1614, "endpoint_manifest": 2149, "requirements": 351,
              "request": 302, "checklist": 1098, "phase2_appendix": 613},
    "shelf_client": {"role_plan": 1589, "rules": 9635, "tail_header": 31, "models": 803,
                     "data_contract": 1618, "inventory": 1677, "endpoint_manifest": 3120, "requirements": 351,
                     "request": 302, "checklist": 516, "phase2_appendix": 613},
    "shelf_no_requirements": {"role_plan": 1589, "rules": 9635, "tail_header": 31,
                              "models": 803, "data_contract": 1618, "inventory": 1614,
                              "endpoint_manifest": 1626, "request": 302, "checklist": 1098,
                              "phase2_appendix": 613},
    "conference": {"role_plan": 1589, "rules": 9635, "tail_header": 31, "models": 5205,
                   "data_contract": 1725, "inventory": 1938, "endpoint_manifest": 4392, "requirements": 351,
                   "request": 302, "checklist": 1202, "phase2_appendix": 613},
    "state_machine": {"role_plan": 993, "rules": 9821, "tail_header": 32, "models": 464, "requirements": 351,
                      "request": 275, "checklist": 1009, "phase2_appendix": 429},
}
BASELINE_TOOLS = {
    "generate_python_classes": 195, "generate_java_classes": 170, "generate_rdf": 156, "generate_supabase": 358,
    "list_files": 493, "read_file": 734, "write_file": 895, "modify_file": 1518, "replace_file_lines": 1113,
    "search_in_files": 1282, "delete_file": 462, "read_model": 458, "test_api": 3422, "validate_app": 1016, "task_list": 985,
}
# +681 tools_chars across all fixtures (January 2027): needed_for always declared on the write tools, so a
# repair reads the whole prefix from the provider's cache, and validate_app(done=...), which saves a call.
for _baseline in BASELINES.values():
    _baseline["tools_chars"] += 681


@pytest.fixture(scope="module")
def prefixes(tmp_path_factory):
    """Each fixture's first Phase 2 request, built twice in two workspaces."""
    built = {}
    for name, fixture in FIXTURES.items():
        first, second = tmp_path_factory.mktemp(f"{name}_a"), tmp_path_factory.mktemp(f"{name}_b")
        built[name] = (first, phase2_request(fixture(), first), phase2_request(fixture(), second))
    return built


def _growth(measured: dict, baseline: dict) -> str:
    grown = [f"{key} +{size - baseline.get(key, 0):,}" for key, size in measured.items()
             if size > baseline.get(key, 0)]
    return ", ".join(grown) or "no single part grew; the parts' total did"


def _over_budget(what: str, fixture: str, size: int, key: str, growth: str) -> str:
    baseline = BASELINES[fixture][key]
    return (f"{fixture}: {what} {size:,} chars, {size - baseline:+,} on the pinned {baseline:,} "
            f"(budget {int(baseline * (1 + HEADROOM)):,}). Grew: {growth}. Every Phase 2 turn re-sends "
            f"this. If the growth is wanted, raise BASELINES[{fixture!r}][{key!r}] deliberately and say why.")


@pytest.mark.parametrize("fixture", FIXTURES)
def test_system_prompt_within_budget(prefixes, fixture):
    _, (system, tools), _ = prefixes[fixture]
    measured = breakdown(system, tools)
    assert measured["system_chars"] <= BASELINES[fixture]["system_chars"] * (1 + HEADROOM), _over_budget(
        "system prompt", fixture, measured["system_chars"], "system_chars",
        _growth(measured["sections"], BASELINE_SECTIONS[fixture]))


@pytest.mark.parametrize("fixture", FIXTURES)
def test_tool_schemas_within_budget(prefixes, fixture):
    _, (system, tools), _ = prefixes[fixture]
    measured = breakdown(system, tools)
    assert measured["tools_chars"] <= BASELINES[fixture]["tools_chars"] * (1 + HEADROOM), _over_budget(
        "tool schemas", fixture, measured["tools_chars"], "tools_chars",
        _growth(measured["tools"], BASELINE_TOOLS))


@pytest.mark.parametrize("fixture", FIXTURES)
def test_prefix_is_byte_identical_for_the_same_inputs(prefixes, fixture):
    """A prompt cache hits only on an identical prefix: no set order, time or path may leak in."""
    workspace, (system, tools), (system_again, tools_again) = prefixes[fixture]
    assert system == system_again
    assert json.dumps(tools) == json.dumps(tools_again)
    assert str(workspace) not in system + json.dumps(tools)


@pytest.mark.parametrize("fixture", FIXTURES)
def test_tool_order_is_the_canonical_order(prefixes, fixture):
    _, (_, tools), _ = prefixes[fixture]
    canonical = [tool["name"] for tool in get_all_tools_including_generators()]
    names = [tool["name"] for tool in tools]
    assert names == [name for name in canonical if name in names]


def test_both_mutation_coverage_paths_are_measured(prefixes):
    """The fixtures with requirements are told how to list a rule's write routes; the known-empty ledger is not."""
    def system(name):
        return prefixes[name][1][0]
    block = WRITE_ROUTES_NOTE
    assert block in system("shelf") and block in system("conference")
    assert block not in system("shelf_no_requirements")
    assert "Request shapes (inherited fields included):" in system("shelf_no_requirements")


FULL_RULE = "COMPLETE, NAVIGABLE CRUD frontend"
WEB = Target(WEB_APP, "web app", True)


def _gui(*elements):
    home = Screen("Home", description="", x_dpi="", y_dpi="", screen_size="Small", view_elements=set(elements),
                  is_main_page=True)
    return GUIModel("shelf", package="", versionCode="1", versionName="1", description="", screenCompatibility=False,
                    modules={Module("main", screens={home})})


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    """``generated(generator, gui)``: the inventory of what the generator really writes."""
    def generate(generator, gui):
        workspace, model = str(tmp_path_factory.mktemp("generated")), shelf_model()
        reply = json.loads(ToolExecutor(workspace, domain_model=model, gui_model=gui).execute(generator, {}))
        assert not reply.get("error"), reply
        return build_inventory(workspace, model, generator)
    return generate


def _rule_15(inventory, gui, target=WEB, **kwargs):
    prompt = build_system_prompt(shelf_model(), gui, None, inventory, "Add a page with long books", 10,
                                 target=target, **kwargs)
    found = re.search(r"^15\. .*?(?=^\n## Variable context)", prompt, re.M | re.S)
    return found.group() if found else ""


@pytest.mark.parametrize("generator", ["generate_web_app", "generate_react"])
@pytest.mark.parametrize("run", [{}, {"modify_mode": True}])
def test_a_generated_frontend_gets_only_what_a_new_page_needs(generated, generator, run):
    gui = _gui(Text("title", content="Shelf"))
    rule = _rule_15(generated(generator, gui), gui, **run)
    assert FULL_RULE not in rule
    assert len(_rule_15("", gui)) - len(rule) >= 2_500
    for form_part in ("One control per writable field", "sent as a number", "`<select>`", "Submit saves",
                      "Create makes a new record", "server-owned", "has a working route"):
        assert form_part in rule


def test_an_app_without_a_generated_frontend_is_still_told_to_build_one(generated):
    gui, blank = _gui(Text("title", content="Shelf")), _gui()
    web_app, backend = generated("generate_web_app", gui), generated("generate_fastapi_backend", None)
    full = _rule_15("", None)
    assert FULL_RULE in full
    assert _rule_15(backend, None) == full
    # Pages the agent wrote next to a generated backend are not a generated frontend.
    assert _rule_15(f"{backend}\n  - frontend/src/pages/Books.jsx (90 bytes)", None) == full
    assert _rule_15(generated("generate_web_app", blank), blank) == full
    # The user replaces the generated frontend.
    for replaced in ({"routed_stack": "Vue 3"}, {"previous_target": WEB, "routed_stack": "Vue 3"}):
        assert FULL_RULE in _rule_15(web_app, gui, modify_mode=True, **replaced)
    assert _rule_15(backend, None, target=Target(BACKEND, "REST API", False)) == ""
