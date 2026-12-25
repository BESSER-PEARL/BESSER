"""The Phase 2 and repair prompts fit what is being built, not only BESSER's own web app.

Every run was told about SQLAlchemy columns, Pydantic validators, CSS and React,
a Go command-line tool included. A changed target other than "other" kept the
rule to ignore the stack the user names, so "rewrite the frontend in Vue" was
refused by its own prompt. A README was forbidden for projects packaging writes
none for. The default web app's prompt must not change with any of this.
"""
import json

import pytest

from besser.spec_driven_agent.agent.prompt_builder import OWN_COMMANDS_NOTE, build_inventory
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from tests.spec_driven_agent.shelf_app import generate_backend, shelf_model
from tests.spec_driven_agent.test_llm_routing import STACK_LOCK, _Client

BESSER_TOOLS = ("SQLAlchemy", "Pydantic", "TypeScript interfaces", "@field_validator", "Zod", "React", "FastAPI",
                "CSS", "frontend forms", "schema-router")
CLI = {"target_kind": "other", "target_description": "Go command line tool", "has_user_interface": False}
API = {"target_kind": "backend", "target_description": "Go REST API", "has_user_interface": False}
WEB = {"target_kind": "web_app", "target_description": "shelf web app", "has_user_interface": True}
KEEP = {"changes_target": False, "is_failure_report": False, "reported_entity": ""}
CHANGE = {**KEEP, "changes_target": True}


def _orch(tmp_path, answer, **options):
    return LLMOrchestrator(
        llm_client=_Client({"generator": "NONE", "unsupported_stack": "", "architecture": "", **answer}),
        domain_model=shelf_model(isbn=True), output_dir=str(tmp_path),
        enable_tracing=False, enable_checkpointing=False, **options)


def _create(tmp_path, answer, **options):
    orch = _orch(tmp_path, answer, **options)
    orch._instructions = "Build it"
    orch._run_phase1("Build it")
    return orch


def _modify(tmp_path, files, answer, seed=None, instructions="Change it", **options):
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    if seed:
        (tmp_path / ".besser_recipe.json").write_text(json.dumps(seed), encoding="utf-8")
    orch = _orch(tmp_path, answer, **options)
    orch._instructions, orch._modify_mode = instructions, True
    orch._seed_generator_files_from_recipe()
    orch._route_modify_request()
    orch._generator_used = orch._seed_generator_used
    orch._inventory = build_inventory(str(tmp_path), orch.domain_model, orch._generator_used)
    return orch


def _system(orch, instructions="Change it"):
    return orch._phase2_system_prompt(instructions, [], [], [{"role": "user", "content": instructions}])[0]


BESSER_APP = {
    "backend/main_api.py": "from fastapi import FastAPI\napp = FastAPI()\n",
    "backend/sql_alchemy.py": "", "backend/requirements.txt": "fastapi\n",
    "frontend/package.json": '{"dependencies": {"react": "^18.3.1"}}', "frontend/src/App.jsx": "",
}
BESSER_SEED = {"target": {"kind": "web_app", "description": "shelf web app", "has_user_interface": True},
               "generator_used": "generate_fastapi_backend"}
RAILS = {"Gemfile": "gem 'rails'\n", "app/views/books/index.html.erb": "<h1>Books</h1>"}


# -- 8: no web-only wording where it does not apply -------------------------

@pytest.mark.parametrize("answer", [{**CLI, "unsupported_stack": "Go"}, {**API, "unsupported_stack": "Go"}])
def test_a_stack_besser_does_not_generate_reads_no_besser_tool_names(tmp_path, answer):
    prompt = _system(_create(tmp_path, answer))
    assert [name for name in BESSER_TOOLS if name in prompt] == []
    assert "NEVER convert" in prompt and "COMPUTED, not accepted" in prompt and "No fake success" in prompt
    assert f"Build exactly the requested target: {answer['target_description']}" in prompt
    assert "in the stack the user asked for (Go)" in prompt


def test_a_backend_is_not_forbidden_to_be_a_backend(tmp_path):
    prompt = _system(_create(tmp_path, {**API, "unsupported_stack": "Go"}))
    assert "Do NOT add a web frontend the user did not ask for" in prompt
    assert "or a web backend" not in prompt


def test_an_app_with_screens_that_is_no_web_app_keeps_its_styling_rule(tmp_path):
    prompt = _system(_create(tmp_path, {"target_kind": "other", "target_description": "Android app",
                                        "has_user_interface": True, "unsupported_stack": "Kotlin"}))
    assert "Styling/theme requests must actually RENDER" in prompt and "CSS" not in prompt


def test_besser_own_stack_keeps_its_concrete_rules(tmp_path):
    prompt = _system(_create(tmp_path, {**WEB, "generator": "generate_fastapi_backend"}))
    for kept in ("SQLAlchemy columns", "`parseInt()`", "Pydantic schemas", "concrete CSS", "frontend forms wired", "Fix import/DDL errors first", "For the React frontend, build:"):
        assert kept in prompt


@pytest.mark.parametrize("generator, own", [
    ("generate_react", True), ("generate_rest_api", True), ("generate_sqlalchemy", True), ("generate_pydantic", True),
    ("generate_java_classes", False), ("generate_sql", False),
])
def test_a_generator_of_part_of_the_stack_keeps_its_rules(tmp_path, generator, own):
    orch = _orch(tmp_path, WEB)
    orch._generator_used = generator
    assert orch._on_generated_stack() is own


def test_a_generated_backend_with_no_screens_reads_no_styling_or_form_rules(tmp_path):
    prompt = _system(_create(tmp_path, {**API, "target_description": "REST API",
                                        "generator": "generate_fastapi_backend"}))
    assert "SQLAlchemy columns" in prompt
    assert not any(text in prompt for text in ("Styling/theme", "sign-up form", "an endpoint with no UI", "junk pages"))


def test_an_imported_project_is_not_called_generator_output(tmp_path):
    inventory = _modify(tmp_path, RAILS, {**WEB, **KEEP})._inventory
    assert inventory.startswith("The existing project has") and "full CRUD" not in inventory


def test_a_flask_project_is_not_told_its_backend_is_fastapi(tmp_path):
    flask = {"app.py": "from flask import Flask\napp = Flask(__name__)\n@app.get('/books')\ndef l(): return []\n"}
    prompt = _system(_modify(tmp_path, flask, {**API, **KEEP, "target_description": "Flask API"}))
    assert "/books" in prompt and "FastAPI backend is ALREADY generated" not in prompt


# -- 2: a changed target lifts the keep-the-stack rule ----------------------

def test_a_requested_rewrite_is_not_told_to_ignore_the_new_stack(tmp_path):
    orch = _modify(tmp_path, BESSER_APP, {**WEB, **CHANGE, "target_description": "shelf web app with Vue",
                                          "unsupported_stack": "Vue"}, BESSER_SEED)
    prompt = _system(orch)
    assert STACK_LOCK not in prompt
    assert "Do NOT call\n  `delete_file`" not in prompt and "**Only ADD what" not in prompt
    assert "in the stack the user named (Vue)" in prompt and "For the Vue frontend, build:" in prompt
    assert "keeps its framework, its data and its working code" in prompt


def test_a_rewrite_of_an_imported_project_is_one_too(tmp_path):
    prompt = _system(_modify(tmp_path, RAILS, {**WEB, **CHANGE, "unsupported_stack": "Laravel"}))
    assert STACK_LOCK not in prompt and "in the stack the user named (Laravel)" in prompt


@pytest.mark.parametrize("files, seed", [(BESSER_APP, BESSER_SEED), (RAILS, None)])
def test_a_feature_keeps_the_stack(tmp_path, files, seed):
    prompt = _system(_modify(tmp_path, files, {**WEB, **KEEP}, seed))
    assert STACK_LOCK in prompt and "Never delete or wholesale-rewrite" in prompt


@pytest.mark.parametrize("files, seed, stack", [
    (BESSER_APP, BESSER_SEED, ""),
    (BESSER_APP, {**BESSER_SEED, "generator_used": None, "routed_stack": "Vue + Go"}, "vue + go"),
    (RAILS, None, ""),
])
def test_a_feature_answered_as_a_change_keeps_the_stack(tmp_path, files, seed, stack):
    orch = _modify(tmp_path, files, {**WEB, **CHANGE, "target_description": "web app with due dates",
                                     "unsupported_stack": stack}, seed, instructions="Add a due date to loans")
    prompt = _system(orch)
    assert STACK_LOCK in prompt and "Never delete or wholesale-rewrite" in prompt and "**Only ADD what" in prompt
    assert "The user now wants" not in prompt and orch._previous_target is None
    assert orch._unsupported_stack == (seed or {}).get("routed_stack", "")
    assert seed is None or orch.target.description == "shelf web app"


def test_other_software_can_change_into_other_software(tmp_path):
    """Both are "other": the kind does not tell a phone app from a command line tool."""
    seed = {"target": {"kind": "other", "description": "Flutter app", "has_user_interface": True},
            "routed_stack": "Flutter"}
    prompt = _system(_modify(tmp_path, {"pubspec.yaml": "name: shelf\n"}, {
        **CLI, **CHANGE, "target_description": "command line tool"}, seed))
    assert "The user now wants a command line tool" in prompt and STACK_LOCK not in prompt


# -- 4: React only when nothing else is named or there --------------------------

@pytest.mark.parametrize("stack", ["Laravel (PHP)", "plain HTML, CSS and JavaScript", "Go"])
def test_a_named_stack_with_no_known_frontend_is_named_as_it_is(tmp_path, stack):
    orch = _create(tmp_path, {**WEB, "unsupported_stack": stack})
    item = next(t["text"] for t in orch._deterministic_gap_tasks() if "frontend" in t["text"])
    assert "React" not in item and "vite" not in item and stack in item
    prompt = orch._build_system_prompt("Build it")
    assert "React" not in prompt and "For the frontend, in the stack the user named, build:" in prompt


def test_an_imported_repository_keeps_its_own_frontend(tmp_path):
    laravel = {"composer.json": "{}", "resources/views/books.blade.php": "<h1>Books</h1>"}
    for name, files in (("rails", RAILS), ("laravel", laravel)):
        orch = _modify(tmp_path / name, files, {**WEB, **KEEP})
        prompt = _system(orch)
        assert "React" not in prompt and "In the frontend's own framework, build:" in prompt
        assert not any("React" in task["text"] for task in orch._deterministic_gap_tasks())


def test_an_api_that_gets_its_first_screens_gets_react(tmp_path):
    prompt = _system(_modify(
        tmp_path, {"package.json": '{"dependencies": {"express": "^4.19.0"}}', "server.js": ""}, {**WEB, **CHANGE},
        {"target": {"kind": "backend", "description": "Express API", "has_user_interface": False}}))
    assert "For the React frontend, build:" in prompt
    # Screens added to an API replace nothing: its files stay protected.
    assert "Never delete or wholesale-rewrite" in prompt and STACK_LOCK not in prompt


# -- 9: the project's own commands ---------------------------------------------

@pytest.mark.parametrize("answer, shell, asked", [
    ({**CLI, "unsupported_stack": "Go"}, True, True),
    ({**CLI, "unsupported_stack": "Go"}, False, False),
    ({**WEB, "generator": "generate_fastapi_backend"}, True, False),  # it has the runbook
])
def test_the_agent_is_asked_to_run_the_project_when_it_can(tmp_path, answer, shell, asked):
    prompt = _system(_create(tmp_path, answer, allow_shell_tools=shell))
    assert (OWN_COMMANDS_NOTE in prompt) is asked


# -- the README rule --------------------------------------------------------------

def test_a_readme_is_refused_only_when_packaging_writes_one(tmp_path):
    forbidden = "Do not add a `README.md`"
    packaged, own = tmp_path / "packaged", tmp_path / "own"
    packaged.mkdir(), own.mkdir()
    generate_backend(packaged, shelf_model(isbn=True))
    assert forbidden in _system(_modify(packaged, {}, {**API, **KEEP}, {
        "target": {"kind": "backend", "description": "REST API"}, "generator_used": "generate_fastapi_backend"}))
    prompt = _system(_modify(own, {"go.mod": "module x\n", "main.go": "package main\n"}, {**CLI, **KEEP}))
    assert forbidden not in prompt and "brief `README.md`" in prompt
