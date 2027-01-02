"""A run builds what the user asked for, not always a web app.

Live evidence (prod, 2026-10-29): "quiero una app móvil para controlar mis
gastos" and "una app de windows 11 local" reached the Spec-Driven Agent as
"Generate a mobile application for both Android and iOS ..." / "Generate a
Windows 11 local application ...". Phase 1 picked generate_fastapi_backend
(the selector's rule sent every app with no GUI model there; NONE was
reserved for named web frameworks) and every web gate then ordered a React
frontend: the user got a web app. The Phase 1 selector now decides the target
(``planning/target.py``) in the same call, and the web gates key on it.
"""

import json
import os

import pytest

from besser.BUML.metamodel.structural import (
    Class, DomainModel, PrimitiveDataType, Property,
)
from besser.spec_driven_agent.agent.prompt_builder import build_system_prompt
from besser.spec_driven_agent.agent.tools import (
    GENERATOR_TOOLS, get_available_generator_names,
)
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning.target import Target
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.state.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION, Checkpoint, load_checkpoint, save_checkpoint,
)
from besser.spec_driven_agent.validation.issues import _classify_issue
from besser.spec_driven_agent.validation.toolchain import (
    _collect_kotlinc_issues, _collect_uncompiled_source_issues,
)

MOBILE = ("Generate a mobile application for both Android and iOS that tracks "
          "workouts, with data synchronization across devices through a REST API.")
WINDOWS = "Generate a Windows 11 local application for managing inventory."
TODO_APP = "I want a todo app"
RULE_15_WEB = "COMPLETE, NAVIGABLE CRUD frontend"
STACK_LOCK = "If the user's wording seems to imply a different"

NATIVE = {"target_kind": "other", "target_description": "native Android/iOS app",
          "has_user_interface": True}
WEB = {"target_kind": "web_app", "target_description": "todo web app",
       "has_user_interface": True}
API = {"target_kind": "backend", "target_description": "REST API",
       "has_user_interface": False}
# A modify run's answer: the target changes, or it does not.
SWITCH = {"changes_target": True, "is_failure_report": False, "reported_entity": ""}
KEEP = {**SWITCH, "changes_target": False}


class _Client:
    """A structured selector that answers with ``answer`` and records prompts."""

    model = "mock-model"
    usage = UsageTracker("mock-model")
    _client = object()
    planning_model = None

    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def chat(self, system, messages, tools, force_tool=None, model_override=None):
        self.calls.append({"prompt": messages[0]["content"], "tools": tools})
        return {"content": [{"type": "tool_use", "input": dict(self.answer)}]}


def _model():
    workout = Class(name="Workout")
    workout.attributes = {
        Property(name="id", type=PrimitiveDataType("int"), is_id=True),
        Property(name="title", type=PrimitiveDataType("str")),
    }
    return DomainModel(name="Workouts", types={workout})


def _orch(tmp_path, instructions, answer=None, **kwargs):
    orch = LLMOrchestrator(llm_client=_Client(answer or {**NATIVE, "generator": "NONE"}),
                           domain_model=_model(), output_dir=str(tmp_path), **kwargs)
    orch._instructions = instructions
    return orch


def _frontend_task(orch):
    return [t for t in orch._deterministic_gap_tasks()
            if isinstance(t, dict) and t["text"] == orch._FRONTEND_CHECKLIST_TASK]


def _prompt(instructions, **kwargs):
    return build_system_prompt(_model(), None, None, "", instructions, 10, **kwargs)


# -- Phase 1: the selector decides the target ------------------------------

def test_selector_is_asked_for_the_target(tmp_path):
    orch = _orch(tmp_path, MOBILE)
    orch._select_generator(MOBILE)
    call = orch.client.calls[0]
    schema = call["tools"][0]["input_schema"]
    assert {"target_kind", "target_description", "has_user_interface"} <= set(schema["required"])
    assert "native mobile app" in call["prompt"] and "Answer NONE" in call["prompt"]
    assert orch.target == Target("other", "native Android/iOS app", True)


def test_an_undecided_target_is_recorded_in_the_trace(tmp_path):
    # Both routing calls answer without a target: the run's record must say so.
    orch = _orch(tmp_path, TODO_APP, {"generator": "NONE"})
    orch._select_generator(TODO_APP)
    assert orch.target is None and len(orch.client.calls) == 2
    trace = [json.loads(line) for line in
             (tmp_path / ".besser_trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["payload"] for r in trace if r["event"] == "target"] == [
        {"kind": None, "description": "target undecided"}]


def test_keywords_never_overrule_a_decided_none(tmp_path):
    # "REST API" is a FastAPI keyword; before, it turned the NONE back into FastAPI.
    orch = _orch(tmp_path, MOBILE)
    assert orch._select_generator(MOBILE) is None


@pytest.mark.parametrize("answer, instructions", [
    (WEB, "Create a web app for a library with a REST API backend"),
    (API, "Build a FastAPI backend for a library"),
])
def test_a_web_or_backend_none_keeps_the_keyword_fallback(tmp_path, answer, instructions):
    # Only an ``other`` NONE stands; a web or backend one was a from-scratch build.
    orch = _orch(tmp_path, instructions, {**answer, "generator": "NONE"})
    assert orch._select_generator(instructions) == "generate_fastapi_backend"


def test_an_approved_web_app_generator_settles_the_target_without_a_call(tmp_path):
    orch = _orch(tmp_path, TODO_APP, target_generator="generate_web_app")
    assert orch._select_generator(TODO_APP) == "generate_web_app"
    assert orch.client.calls == []
    assert orch.target.is_web_app


def test_an_approved_fastapi_generator_still_decides_the_target(tmp_path):
    # FastAPI is also the scaffold of a mobile app's API.
    orch = _orch(tmp_path, MOBILE, target_generator="generate_fastapi_backend")
    assert orch._select_generator(MOBILE) == "generate_fastapi_backend"
    assert len(orch.client.calls) == 1
    assert orch.target.kind == "other"


def test_web_app_target_still_gets_the_fastapi_scaffold(tmp_path):
    orch = _orch(tmp_path, TODO_APP, {**WEB, "generator": "generate_fastapi_backend"})
    assert orch._select_generator(TODO_APP) == "generate_fastapi_backend"
    assert orch.target.is_web_app
    assert _frontend_task(orch)


def test_a_named_language_still_decides_the_target(tmp_path):
    # The selector decides a named language too; the target must not fall
    # back to the "bare app = web frontend" regex.
    orch = _orch(tmp_path, "Build a Swift iOS app for workouts")
    assert orch._select_generator(orch._instructions) is None
    assert orch.target.kind == "other"
    assert not _frontend_task(orch)


def test_domainless_run_decides_the_target(tmp_path):
    class _SM:
        name = "Lifecycle"

    orch = LLMOrchestrator(llm_client=_Client({**NATIVE, "generator": "NONE"}),
                           state_machines=[_SM()], output_dir=str(tmp_path))
    orch._instructions = MOBILE
    orch._run_phase1(MOBILE)
    assert orch.target.kind == "other"


def test_the_old_flutter_generator_is_not_offered():
    assert "generate_flutter" not in {t["name"] for t in GENERATOR_TOOLS}
    assert "generate_flutter" not in get_available_generator_names(
        has_domain_model=True, has_gui_model=True)


# -- The web gates honour the target ----------------------------------------

def test_a_native_target_gets_no_web_frontend_demands(tmp_path):
    orch = _orch(tmp_path, MOBILE)
    orch._select_generator(MOBILE)
    assert not _frontend_task(orch)
    assert not orch._collect_missing_frontend_issue()
    assert not orch._collect_frontend_contract_issues()


def test_phase2_prompt_for_a_native_target():
    prompt = _prompt(MOBILE, target=Target("other", "native Android/iOS app", True))
    assert RULE_15_WEB not in prompt
    assert "Build exactly the requested target: native Android/iOS app" in prompt
    assert "Do NOT add a web frontend" in prompt
    # No scaffold: nothing to keep, so no "ignore the user's stack".
    assert STACK_LOCK not in prompt
    assert "The generator output above is your starting point" not in prompt


def test_phase2_prompt_for_a_web_target_is_unchanged():
    web = _prompt(TODO_APP, target=Target("web_app", "todo web app", True))
    assert RULE_15_WEB in web
    assert web == _prompt(TODO_APP, target=Target("web_app", "todo web app", True))
    scaffolded = _prompt(TODO_APP, scaffold_snapshot="backend/main_api.py ...")
    assert STACK_LOCK in scaffolded and "The generator output above is your starting point" in scaffolded


def test_a_native_target_keeps_its_ui_requirements_in_scope(tmp_path):
    orch = _orch(tmp_path, MOBILE)
    orch.target = Target("other", "native Android/iOS app", True)
    assert orch._ui_in_scope()
    orch.target = Target("other", "Python CLI", False)
    assert not orch._ui_in_scope()


# -- Phase 3 reports what it could not compile ------------------------------

def test_uncompiled_languages_are_reported_as_skipped(tmp_path):
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "main.dart").write_text("void main() {}")
    (tmp_path / "App.xaml.cs").write_text("class App {}")
    issues = _collect_uncompiled_source_issues(str(tmp_path), frozenset())
    assert len(issues) == 2
    assert all("did not run" in i and "not compiled" in i for i in issues)
    assert {_classify_issue(i).severity for i in issues} == {"warning"}


def test_web_output_gets_no_uncompiled_note(tmp_path):
    (tmp_path / "backend").mkdir()
    (tmp_path / "backend" / "main_api.py").write_text("x = 1")
    (tmp_path / "frontend").mkdir()
    (tmp_path / "frontend" / "App.tsx").write_text("export {}")
    assert _collect_uncompiled_source_issues(str(tmp_path), frozenset()) == []


def test_android_kotlin_module_is_not_compiled_with_bare_kotlinc(tmp_path, monkeypatch):
    app = tmp_path / "app"
    (app / "src" / "main" / "kotlin").mkdir(parents=True)
    (app / "src" / "main" / "kotlin" / "Main.kt").write_text("fun main() {}")
    (app / "build.gradle.kts").write_text('plugins { id("com.android.application") }')
    import shutil
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/kotlinc")
    from besser.spec_driven_agent.validation import toolchain
    monkeypatch.setattr(toolchain, "run_bounded",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("kotlinc ran")))
    issues = _collect_kotlinc_issues(str(tmp_path))
    assert len(issues) == 1 and "Android" in issues[0]
    assert _classify_issue(issues[0]).severity == "warning"


# -- The target survives resume and modify runs -----------------------------

def test_target_survives_a_checkpoint_round_trip(tmp_path):
    target = Target("other", "native Android/iOS app", True)
    checkpoint = Checkpoint(
        schema_version=CHECKPOINT_SCHEMA_VERSION, run_id="r", instructions=MOBILE,
        primary_kind="class", turn=1, total_turns=1, messages=[], tool_calls_log=[],
        validation_issues=[], inventory="", generator_used=None, estimated_cost_usd=0.0,
        compaction_count=0, project_fingerprint="", saved_at=0.0, target=target.to_dict())
    assert save_checkpoint(str(tmp_path), checkpoint)
    assert Target.from_payload(load_checkpoint(str(tmp_path)).target) == target


def test_target_is_recorded_in_the_recipe_and_read_by_a_modify_run(tmp_path):
    orch = _orch(tmp_path, MOBILE)
    orch.target = Target("other", "native Android/iOS app", True)
    orch._save_recipe(MOBILE, 1.0)
    recipe = json.loads((tmp_path / ".besser_recipe.json").read_text(encoding="utf-8"))
    assert recipe["target"]["kind"] == "other"

    follow_up = _orch(tmp_path, "add a settings screen")
    follow_up._seed_generator_files_from_recipe()
    assert follow_up.target == orch.target
    assert not _frontend_task(follow_up)


def _modify(tmp_path, instructions, seed, answer):
    """A modify run's orchestrator, seeded with a recipe built for ``seed``."""
    (tmp_path / ".besser_recipe.json").write_text(
        json.dumps({"target": seed.to_dict()}), encoding="utf-8")
    orch = _orch(tmp_path, instructions, answer)
    orch._modify_mode = True
    orch._seed_generator_files_from_recipe()
    orch._route_modify_request()
    return orch


def test_modify_on_a_backend_adds_the_frontend_it_asks_for(tmp_path):
    instructions = "Add a React frontend with pages for every entity"
    orch = _modify(tmp_path, instructions, Target("backend", "REST API", False),
                   {**WEB, **SWITCH, "generator": "NONE"})
    assert orch.target.is_web_app
    assert _frontend_task(orch)
    orch._inventory = "backend/main_api.py (generate_fastapi_backend)"
    assert RULE_15_WEB in orch._build_system_prompt(instructions)


@pytest.mark.parametrize("instructions", [
    "No, make it a native desktop app instead.",
    "Target: native app (not a web app).\nBuild the workouts tracker.",
])
def test_modify_turns_a_web_app_into_the_target_the_user_now_names(tmp_path, instructions):
    orch = _modify(tmp_path, instructions, Target("web_app", "workouts web app", True),
                   {**NATIVE, **SWITCH, "generator": "NONE"})
    assert orch.target.kind == "other"
    assert "The existing app was built as: workouts web app" in orch.client.calls[0]["prompt"]
    assert not _frontend_task(orch)
    orch._inventory = "backend/main_api.py, frontend/src/App.tsx (generate_fastapi_backend)"
    prompt = orch._build_system_prompt(instructions)
    assert RULE_15_WEB not in prompt
    assert "Build exactly the requested target: native Android/iOS app" in prompt
    # The keep-the-stack constraint would contradict the new target.
    assert STACK_LOCK not in prompt


@pytest.mark.parametrize("instructions, seed", [
    ("add a settings screen", Target("other", "native Android/iOS app", True)),
    ("Target: native Android/iOS app (not a web app).\nAdd a settings screen.",
     Target("other", "native Android/iOS app", True)),
    ("add a search box to the book list", Target("web_app", "library web app", True)),
    ("add an endpoint that exports loans as CSV", Target("backend", "REST API", False)),
])
def test_modify_keeps_the_seed_target_the_call_keeps(tmp_path, instructions, seed):
    orch = _modify(tmp_path, instructions, seed, {**WEB, **KEEP, "generator": "NONE"})
    assert orch.target == seed
    assert len(orch.client.calls) == 1
    assert orch._previous_target is None


def test_a_modify_that_keeps_the_kind_keeps_the_stack(tmp_path):
    instructions = "Make the dashboard easier to use on desktop screens"
    orch = _modify(tmp_path, instructions, Target("web_app", "library web app", True),
                   {**WEB, **KEEP, "generator": "NONE"})
    assert len(orch.client.calls) == 1
    assert orch.target.is_web_app and orch._previous_target is None
    orch._inventory = "backend/main_api.py, frontend/src/App.tsx (generate_fastapi_backend)"
    assert STACK_LOCK in orch._build_system_prompt(instructions)


def _modify_a_vue_app(tmp_path, instructions, answer):
    """A modify run seeded with the recipe a create run routed to Vue wrote."""
    seed = _orch(tmp_path, "Build a workouts web app with Vue and Express")
    seed.target = Target("web_app", "workouts web app", True)
    seed._routed, seed._unsupported_stack = True, "Vue 3 + Express"
    seed._save_recipe(seed._instructions, 1.0)
    orch = _orch(tmp_path, instructions, answer)
    orch._modify_mode = True
    orch._seed_generator_files_from_recipe()
    orch._route_modify_request()
    return orch


def test_a_modify_run_keeps_the_routed_stack_of_the_app_it_edits(tmp_path):
    instructions = "add a search box to the workout list"
    orch = _modify_a_vue_app(tmp_path, instructions, {**WEB, **KEEP, "generator": "NONE"})
    task, = [t["text"] for t in orch._deterministic_gap_tasks()
             if isinstance(t, dict) and t["text"].startswith("Create the ")]
    assert task.startswith("Create the Vue frontend ")
    prompt = orch._build_system_prompt(instructions)
    assert "For the Vue frontend" in prompt and "Idiomatic conventions for" in prompt


def test_a_modify_run_that_changes_the_target_takes_the_new_stack(tmp_path):
    orch = _modify_a_vue_app(tmp_path, "No, make it a native mobile app instead.",
                             {**NATIVE, **SWITCH, "generator": "NONE", "unsupported_stack": "Flutter"})
    assert orch.target.kind == "other" and orch._unsupported_stack == "Flutter"


def _modify_a_generated_app(tmp_path, generator, instructions, stack, answer=SWITCH):
    """A modify run on the web app ``generator`` wrote; the routing answers ``stack``."""
    (tmp_path / ".besser_recipe.json").write_text(json.dumps({
        "generator_used": generator, "target": Target("web_app", "workouts web app", True).to_dict(),
        "routed_stack": ""}), encoding="utf-8")
    orch = _orch(tmp_path, instructions, {**WEB, **answer, "generator": "NONE", "unsupported_stack": stack})
    orch._modify_mode = True
    orch._seed_generator_files_from_recipe()
    orch._route_modify_request()
    orch._generator_used = orch._seed_generator_used
    orch._inventory = f"main.py ({generator})"
    return orch


@pytest.mark.parametrize("generator, instructions, stack", [
    ("generate_web_app", "Rewrite the app in Django", "Django"),
    ("generate_fastapi_backend", "Rewrite the app in Django", "Django templates"),
    ("generate_django", "Move the app to React and FastAPI", "React + FastAPI"),
    ("generate_web_app", "Rewrite it with Spring Boot and Angular", "Spring Boot + Angular"),
])
def test_a_rewrite_in_another_framework_is_followed(tmp_path, generator, instructions, stack):
    """BESSER generates Django and FastAPI, so the answer named no stack and the request counted as
    "the same app": the prompt then told the agent to keep the framework the user wanted gone."""
    orch = _modify_a_generated_app(tmp_path, generator, instructions, stack)
    assert "name the new one, also when BESSER generates it" in orch.client.calls[0]["prompt"]
    assert orch._unsupported_stack == stack and orch._previous_target is not None
    prompt = orch._build_system_prompt(instructions)
    assert STACK_LOCK not in prompt and stack in prompt
    # The old scaffold's own checks and its regeneration no longer apply to the app.
    assert orch._seed_generator_used is None

    # The next edit keeps the new stack.
    orch._save_recipe(instructions, 1.0)
    after = _orch(tmp_path, "add a search box", {**WEB, **KEEP, "generator": "NONE"})
    after._modify_mode = True
    after._seed_generator_files_from_recipe()
    after._route_modify_request()
    assert after._unsupported_stack == stack and after._previous_target is None
    assert f"Its stack: {stack}." in after.client.calls[0]["prompt"]


def test_a_vue_app_can_go_back_to_the_generated_stack(tmp_path):
    orch = _modify_a_vue_app(tmp_path, "Move the app to React and FastAPI", {
        **WEB, **SWITCH, "generator": "NONE", "unsupported_stack": "React + FastAPI"})
    assert orch._unsupported_stack == "React + FastAPI" and orch._previous_target is not None


def test_a_new_frontend_keeps_the_generated_backend(tmp_path):
    orch = _modify_a_generated_app(tmp_path, "generate_web_app", "Replace the React frontend with Vue", "Vue")
    assert orch._unsupported_stack == "Vue" and orch._seed_generator_used == "generate_web_app"


@pytest.mark.parametrize("generator, stack, answer", [
    ("generate_web_app", "", KEEP),
    ("generate_web_app", "FastAPI + React", SWITCH),  # a feature answered as a change, with the app's own stack
    ("generate_web_app", "React 18 frontend with a Python FastAPI backend", KEEP),
    ("generate_django", "Django", SWITCH),
    ("generate_django", "Django 5 with Django templates", KEEP),
])
def test_naming_the_stack_the_app_has_changes_nothing(tmp_path, generator, stack, answer):
    orch = _modify_a_generated_app(tmp_path, generator, "add a search box", stack, answer)
    assert orch._unsupported_stack == "" and orch._previous_target is None
    assert orch._seed_generator_used == generator
    assert STACK_LOCK in orch._build_system_prompt("add a search box")


def test_a_recipe_without_a_routed_stack_keeps_the_react_default(tmp_path):
    orch = _modify(tmp_path, "add a search box", Target("web_app", "workouts web app", True),
                   {**WEB, **KEEP, "generator": "NONE"})
    assert not orch._routed and _frontend_task(orch)


def test_a_failed_modify_decision_keeps_the_seed_target(tmp_path):
    seed = Target("backend", "REST API", False)
    orch = _modify(tmp_path, "Add a React frontend", seed, {"generator": "NONE"})
    assert len(orch.client.calls) == 1
    assert orch.target == seed


# -- The cross-repo contract ------------------------------------------------

def test_the_target_line_modeling_agent_writes_reaches_the_selector(tmp_path):
    # modeling-agent's generation_handler._instructions_naming_target writes
    # f"Target: {description} (not a web app)." on a line of its own;
    # smart_generation_handler then nests it under the assistant's notes. The
    # selector reads the request whole, so the line decides with the rest.
    line = "Target: Windows 11 desktop app (not a web app)."
    payload = (
        "## Assistant's notes (may be inaccurate)\n\nUse these only for ...\n\n"
        f"{line}\nBuild the inventory application.\n\n"
        "## The user's original request, verbatim\n\nThis is the authority.\n\n"
        "una app de windows 11 local para inventario")
    orch = _orch(tmp_path, payload, {**NATIVE, "target_description": "Windows 11 desktop app",
                                     "generator": "NONE"})
    assert orch._select_generator(payload) is None
    assert line in orch.client.calls[0]["prompt"]
    assert orch.target.kind == "other"


def test_without_a_target_line_the_request_wording_decides(tmp_path):
    # An oversized spec reaches BESSER as the original request alone.
    request = "una app de windows 11 local para inventario"
    orch = _orch(tmp_path, request, {**NATIVE, "target_description": "Windows 11 desktop app",
                                     "generator": "NONE"})
    assert orch._select_generator(request) is None
    assert orch.target.kind == "other"
    assert not _frontend_task(orch)
