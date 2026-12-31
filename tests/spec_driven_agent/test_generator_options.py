"""A run chooses the generator's options from the request, keeps them for every later run and adds a component.

The model is scripted (``run_transport``); the generators, the merge and the checks are the real ones.
"""
import json
import logging
import re

import pytest

from besser.generators.registry import GENERATORS
from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.pipeline import generator_options
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram, process_gui_diagram,
)
from tests.generators.react.conftest import class_diagram, gui_json
from tests.spec_driven_agent.run_transport import CRASH, ScriptedModel, Step, claude_run_client
from tests.spec_driven_agent.shelf_app import shelf_model

READ_ONLY = {"http_methods": ["GET"], "docker": False}
FRONTEND = "web_app/frontend/"
PACKAGE_JSON = FRONTEND + "package.json"
MAP = FRONTEND + "src/components/runtime/MapBlock.tsx"
GUEST = {"Guest": [("full_name", "str")]}
GUEST_WITH_PHONE = {"Guest": [("full_name", "str"), ("phone", "str")]}


class Model(ScriptedModel):
    """Chooses ``generator`` and ``options``; ``phase2`` are its turns, then it is done."""

    def __init__(self, workspace, options=None, phase2=(), generator="generate_fastapi_backend", tasks=()):
        super().__init__(str(workspace), [*phase2, *[Step(text="Done.") for _ in range(20)]], list(tasks))
        self.options, self.generator = options or {}, generator

    def reply(self, kind):
        if kind == "routing":
            return Step(calls=[("choose_generator", {
                "target_kind": "backend" if self.generator == "generate_fastapi_backend" else "web_app",
                "target_description": "app", "generator": self.generator})], usage=self.usage(self.served))
        return super().reply(kind)


def web_models(classes=None, block="table"):
    diagram = class_diagram(classes or GUEST, ())
    domain = process_class_diagram({"title": "Domain", "model": diagram})
    pages = {name: [{"type": block, "attributes": {"id": f"{name.lower()}-block", "chart-title": name,
                                                   "data-source": f"cls-{name}"}}] for name in classes or GUEST}
    return {"domain_model": domain, "gui_model": process_gui_diagram(gui_json(pages), diagram, domain)}


def start(workspace, model, action="run", request="A REST API for my book shelf", **models):
    client, transport = claude_run_client("claude-sonnet-4-6", model, with_thinking=False)
    orchestrator = LLMOrchestrator(llm_client=client, output_dir=str(workspace), use_streaming=False,
                                   enable_requirements_ledger=False, max_runtime_seconds=300,
                                   **(models or {"domain_model": shelf_model()}))
    getattr(orchestrator, action)(request)
    return orchestrator, transport


def web_run(workspace, options=None, phase2=(), action="run", **models):
    model = Model(workspace, options, phase2, "generate_web_app", tasks=["Show the guests on a map"] if phase2 else ())
    return start(workspace, model, action, "A guest list", **(models or web_models()))


def files(workspace):
    return {rel: path.read_bytes() for path in sorted(workspace.rglob("*")) if path.is_file()
            and not (rel := path.relative_to(workspace).as_posix()).startswith(".") and "__pycache__" not in rel}


def operations(workspace):
    return {method for rel, text in files(workspace).items() if "/routers/" in rel
            for method in re.findall(r"@router\.(\w+)\(", text.decode())}


def docker_files(workspace):
    return [rel for rel in files(workspace) if "docker" in rel.lower()]


def recorded(workspace):
    return json.loads((workspace / ".besser_recipe.json").read_text(encoding="utf-8")).get("generator_options")


def tool_results(transport):
    """The reply to each tool call of the run, in order."""
    replies = {}
    for request in transport.of("phase2"):
        for message in request["messages"]:
            for block in message["content"] if isinstance(message["content"], list) else ():
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    content = block["content"]
                    text = content if isinstance(content, str) else content[0]["text"]
                    replies[block["tool_use_id"]] = json.loads(text)
    return list(replies.values())


def add(name):
    return Step(calls=[("add_component", {"name": name})])


# -- The choice ----------------------------------------------------------------------


def test_the_options_of_the_request_make_the_app_and_are_stored(tmp_path):
    _, transport = start(tmp_path, Model(tmp_path, READ_ONLY, tasks=["Name the API"]),
                         request="A read-only API, without Docker")

    assert operations(tmp_path) == {"get"} and docker_files(tmp_path) == []
    assert recorded(tmp_path) == READ_ONLY
    system = json.dumps(transport.of("phase2")[0]["system"], default=str)
    assert "left out on purpose" in system and "Entities with full CRUD" not in system


@pytest.mark.parametrize("spec", [spec for spec in GENERATORS if spec.agent_tool], ids=lambda spec: spec.id)
def test_the_choice_offers_what_the_registry_declares(spec):
    tool = generator_options.options_tool(spec)
    offered = tool["input_schema"]["properties"] if tool else {}
    declared = {option.name for option in spec.declared} - {"accounts", "remove_left_out", "components"}
    assert set(offered) == declared & set(spec.agent_tool.parameters)
    assert not {"accounts", "remove_left_out"} & set(spec.agent_tool.parameters)
    assert all(offered[name] == spec.agent_tool.parameters[name] for name in offered)


@pytest.mark.parametrize("generator", ["generate_fastapi_backend", "generate_web_app"])
def test_a_request_without_a_choice_gives_the_app_of_the_defaults(tmp_path, generator):
    app, plain = tmp_path / "app", tmp_path / "plain"
    app.mkdir(), plain.mkdir()
    models = web_models() if generator == "generate_web_app" else {"domain_model": shelf_model()}
    start(app, Model(app, generator=generator), **models)
    ToolExecutor(str(plain), **models).execute(generator, {})

    written = files(app)
    readme = [rel for rel in written if rel not in files(plain)]
    assert readme in ([], ["README.md"])  # the run's own page on how to start the app, as before
    assert {rel: content for rel, content in written.items() if rel not in readme} == files(plain)
    assert recorded(app) is None


def test_an_option_the_app_cannot_have_is_reported_and_the_others_stay(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        orchestrator, _ = web_run(tmp_path, READ_ONLY, **web_models(block="form"))

    assert recorded(tmp_path) == {"docker": False} and docker_files(tmp_path) == []
    assert "post" in operations(tmp_path)  # the form writes
    assert 'http_methods=["GET"]' in orchestrator._inventory and "cannot do for this app" in orchestrator._inventory
    assert "cannot do for this app" in caplog.text


@pytest.mark.parametrize("generator", ["generate_fastapi_backend", "generate_web_app"])
@pytest.mark.parametrize("order", [("launcher", "docker"), ("docker", "launcher")])
def test_an_option_that_needs_another_one_can_come_first(tmp_path, generator, order):
    models = web_models() if generator == "generate_web_app" else {"domain_model": shelf_model()}
    options = {name: False for name in order}
    orchestrator, _ = start(tmp_path, Model(tmp_path, options, generator=generator), **models)

    assert recorded(tmp_path) == options and orchestrator._options_refused == ""
    assert docker_files(tmp_path) == [] and "start.py" not in files(tmp_path)


def test_an_option_whose_other_one_is_refused_is_reported_once(tmp_path):
    orchestrator, _ = start(tmp_path, Model(tmp_path, {"launcher": False, "docker": True}, generator="generate_web_app"),
                            **web_models())
    assert recorded(tmp_path) == {"docker": True}
    assert orchestrator._options_refused.count("launcher=false") == 1


def test_a_value_no_option_has_is_reported(tmp_path):
    orchestrator, _ = start(tmp_path, Model(tmp_path, {"http_methods": ["READ"], "docker": False}))
    assert recorded(tmp_path) == {"docker": False}
    assert "READ" in orchestrator._inventory and "cannot do for this app" in orchestrator._inventory


def test_a_value_the_registry_does_not_know_is_left_out():
    spec = generator_options.generator_of("generate_fastapi_backend")
    options, problems = generator_options.usable_options(
        spec, {"docker": "false", "http_methods": ["READ"], "accounts": True, "tests": None, "extra_routes": []})
    assert options == {"docker": False}
    assert len(problems) == 2 and "accounts" in problems[0] and "READ" in problems[1]


@pytest.mark.parametrize("answer", [None, [], "GET", 3])
def test_an_answer_that_is_no_object_chooses_nothing(answer):
    assert generator_options.usable_options(generator_options.generator_of("generate_fastapi_backend"), answer) == ({}, [])


# -- Later runs ----------------------------------------------------------------------


def test_a_later_change_brings_nothing_back(tmp_path):
    start(tmp_path, Model(tmp_path, READ_ONLY))
    before = set(files(tmp_path))

    start(tmp_path, Model(tmp_path), "modify", "Books have an ISBN", domain_model=shelf_model(isbn=True),
          previous_domain_model=shelf_model())

    assert b"isbn" in files(tmp_path)["backend/sql_alchemy.py"]
    assert set(files(tmp_path)) == before and operations(tmp_path) == {"get"}
    assert recorded(tmp_path) == READ_ONLY


@pytest.mark.parametrize(("options", "docker"), [(READ_ONLY, False), ({}, True)])
def test_a_repair_brings_nothing_back(tmp_path, options, docker):
    """BESSER completes a hand-written frontend beside the API; the Docker files only when they were not ruled out."""
    start(tmp_path, Model(tmp_path, options))
    source = tmp_path / "frontend" / "src"
    source.mkdir(parents=True)
    (source.parent / "package.json").write_text(json.dumps({
        "name": "shelf", "scripts": {"dev": "vite", "build": "vite build"},
        "dependencies": {"react": "^19.0.0", "react-dom": "^19.0.0"}, "devDependencies": {"vite": "^7.0.0"}}))
    (source / "main.tsx").write_text("export const ready = true;\n")
    before = operations(tmp_path)

    start(tmp_path, Model(tmp_path), "modify", "Fix the start page")

    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "`frontend/`" in readme  # the repair ran
    assert ("docker-compose.yml" in files(tmp_path), "docker compose" in readme) == (docker, docker)
    assert bool(docker_files(tmp_path)) == docker
    assert operations(tmp_path) == before and recorded(tmp_path) == (options or None)


def test_a_resumed_run_keeps_the_options(tmp_path):
    write = Step(calls=[("write_file", {"path": "backend/notes.py", "content": "NOTE = 1\n"})])
    start(tmp_path, Model(tmp_path, READ_ONLY, [write, write, CRASH], tasks=["Add a note"]))
    assert json.loads((tmp_path / ".besser_checkpoint.json").read_text())["generator_options"] == READ_ONLY

    orchestrator, transport = start(tmp_path, Model(tmp_path), "resume")

    assert transport.of("options") == [] and orchestrator._generator_options == READ_ONLY
    assert recorded(tmp_path) == READ_ONLY


def test_an_app_of_an_older_version_is_changed_as_before(tmp_path):
    """Its recipe names no options: every route and Docker file of the defaults stays."""
    start(tmp_path, Model(tmp_path))
    before, had = operations(tmp_path), docker_files(tmp_path)

    start(tmp_path, Model(tmp_path), "modify", "Books have an ISBN", domain_model=shelf_model(isbn=True),
          previous_domain_model=shelf_model())

    assert operations(tmp_path) == before >= {"get", "post", "put", "delete"}
    assert docker_files(tmp_path) == had


# -- add_component -------------------------------------------------------------------


@pytest.fixture
def web_app(tmp_path):
    orchestrator, transport = web_run(tmp_path, {"docker": False}, [add("MapBlock")])
    return tmp_path, orchestrator, transport


def test_a_left_out_component_is_added_with_its_packages(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    web_run(plain)
    assert MAP not in files(plain) and "leaflet" not in files(plain)[PACKAGE_JSON].decode()
    app = tmp_path / "app"
    app.mkdir()

    _, transport = web_run(app, phase2=[add("MapBlock"), add("MapBlock"), add("Nope")])

    added, again, unknown = tool_results(transport)
    assert added["files_added"] == [MAP] and "leaflet" in added["packages"]
    assert "leaflet" in json.loads(files(app)[PACKAGE_JSON])["dependencies"]
    assert b"leaflet" in files(app)[FRONTEND + "package-lock.json"]
    assert again["files_added"] == again["files_changed"] == [] and "already" in again["note"]
    assert "MapBlock" in unknown["error"]
    assert recorded(app) == {"components": ["MapBlock"]}


def test_a_later_change_keeps_the_added_component(web_app):
    workspace, _, _ = web_app
    before = files(workspace)

    web_run(workspace, action="modify", **web_models(GUEST_WITH_PHONE),
            previous_domain_model=web_models()["domain_model"])

    after = files(workspace)
    assert set(after) == set(before) and docker_files(workspace) == []
    assert after[MAP] == before[MAP] and after[PACKAGE_JSON] == before[PACKAGE_JSON]
    assert b"phone" in after["web_app/backend/sql_alchemy.py"]
    assert recorded(workspace) == {"docker": False, "components": ["MapBlock"]}


def test_a_component_goes_into_a_package_json_with_own_edits(tmp_path):
    web_run(tmp_path)
    manifest = json.loads((tmp_path / PACKAGE_JSON).read_text())
    manifest["dependencies"] = {"zustand": "^5.0.0", **manifest["dependencies"], "lodash": "^4.17.21"}
    (tmp_path / PACKAGE_JSON).write_text(json.dumps(manifest))  # on one line

    orchestrator, _ = web_run(tmp_path, action="modify")
    result = orchestrator._add_component("MapBlock")

    dependencies = json.loads((tmp_path / PACKAGE_JSON).read_text())["dependencies"]
    assert {"zustand", "lodash", "leaflet"} <= set(dependencies)
    assert result["status"] == "ok" and PACKAGE_JSON in result["files_changed"]


def test_a_rollback_takes_the_component_out_of_the_record(web_app):
    workspace, orchestrator, _ = web_app
    orchestrator._create_snapshot()
    orchestrator._add_component("LineChartComponent")
    assert orchestrator._generator_options["components"] == ["MapBlock", "LineChartComponent"]

    assert orchestrator._restore_snapshot()

    assert orchestrator._generator_options["components"] == ["MapBlock"]
    assert not (workspace / FRONTEND / "src/components/charts/LineChartComponent.tsx").exists()


def test_an_app_without_a_generated_frontend_gets_no_component(tmp_path):
    orchestrator, _ = start(tmp_path, Model(tmp_path))
    before = files(tmp_path)
    assert "no React frontend" in orchestrator._add_component("MapBlock")["error"]
    assert files(tmp_path) == before
