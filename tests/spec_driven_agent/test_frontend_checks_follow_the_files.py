"""Pages in a form the frontend checks do not read are "not measured", never a missing frontend.

Vue, Svelte, ERB, Blade, Razor and JSP pages, and Solid's JSX, ended finished apps on a blocker.
A React app with no create form, and an app with no frontend at all, must still be found.
"""
import json

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, PrimitiveDataType, Property
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning.target import BACKEND, WEB_APP, Target
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.validation.acceptance import build_acceptance_matrix, matrix_issues
from besser.spec_driven_agent.validation.frontend_resolution import collect_frontend_resolution_issues
from besser.spec_driven_agent.validation.issues import _classify_issue
from besser.spec_driven_agent.validation.toolchain import _collect_tsc_issues


class _Client:
    model = "mock-model"
    usage = UsageTracker("mock-model")

    def chat(self, *args, **kwargs):  # pragma: no cover - never called
        raise AssertionError("never called")


def _model():
    return DomainModel(name="Shop", types={Class(name="Item", attributes={
        Property(name="title", type=PrimitiveDataType("str"))})})


def _write(root, files):
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _orch(tmp_path, stack="", files=None, kind=WEB_APP):
    orch = LLMOrchestrator(llm_client=_Client(), domain_model=_model(), output_dir=str(tmp_path),
                           enable_tracing=False, enable_checkpointing=False)
    orch._instructions = "Build a shop"
    orch.target = Target(kind, "shop", kind == WEB_APP)
    orch._routed, orch._unsupported_stack = True, stack
    _write(tmp_path, files or {})
    return orch


def _blockers(orch):
    """The missing-frontend and checklist blockers of the finished run."""
    orch.executor.autoclose_verified_tasks()
    found = map(_classify_issue, [*orch._collect_missing_frontend_issue(), *orch._collect_task_issues()])
    return [issue.message for issue in found if issue.severity == "blocker"]


API = {"backend/main_api.py": "from fastapi import FastAPI\napp = FastAPI()\n\n\n@app.get('/item/')\n"
                              "def items(): ...\n\n\n@app.post('/item/')\ndef create(): ...\n"}
POST = "await fetch('/item/', { method: 'POST', body: title })"
VUE = {"frontend/package.json": json.dumps({"dependencies": {"vue": "^3.4.0"}}),
       "frontend/index.html": '<div id="app"></div>',
       "frontend/src/main.js": "import { createApp } from 'vue';\nimport App from './App.vue';\n"
                               "createApp(App).mount('#app');\n",
       "frontend/src/App.vue": "<script setup>\nimport ItemList from './ItemList.vue';\n</script>\n"
                               "<template>\n  <ItemList />\n</template>\n",
       "frontend/src/ItemList.vue": f"<script setup>\nasync function save(title) {{ {POST}; }}\n</script>\n"
                                    "<template>\n  <form @submit.prevent=\"save\"><button>Add</button></form>\n"
                                    "</template>\n"}
SVELTE = {"frontend/package.json": json.dumps({"dependencies": {"svelte": "^4.0.0"}}),
          "frontend/src/main.js": "import App from './App.svelte';\nexport default new App({ target: document.body });\n",
          "frontend/src/App.svelte": f"<script>\nasync function save(title) {{ {POST}; }}\n</script>\n"
                                     "<form on:submit={save}><button>Add</button></form>\n"}
REACT = {"frontend/package.json": json.dumps({"dependencies": {"react": "^18.0.0", "react-scripts": "5.0.0"}}),
         "frontend/src/App.jsx": "import { Routes, Route } from 'react-router-dom';\nimport ItemList from './ItemList';\n"
                                 "export default () => <Routes><Route path=\"/\" element={<ItemList />} /></Routes>;\n",
         "frontend/src/ItemList.jsx": "export default function ItemList() { return <h1>Items</h1>; }\n"}


@pytest.mark.parametrize("stack, frontend", [("Vue + FastAPI", VUE), ("Svelte + FastAPI", SVELTE), ("", VUE)])
def test_a_component_frontend_added_to_a_fastapi_backend_closes_its_item(tmp_path, stack, frontend):
    orch = _orch(tmp_path, stack, API)
    orch.executor.set_tasks([orch._frontend_checklist_task()])
    assert _blockers(orch), "nothing is built yet"
    _write(tmp_path, frontend)
    assert _blockers(orch) == []
    note, = matrix_issues(build_acceptance_matrix(str(tmp_path), _model()))
    assert "the acceptance matrix did not run" in note


ITEM_FORM = '<h1>Items</h1>\n<form method="post" action="/items"><button>Add</button></form>\n'
SIGN_IN = '<html>\n<form method="post" action="/login"><input name="user"></form>\n</html>\n'
FOCUS = "document.querySelector('button').focus();\n"


@pytest.mark.parametrize("static", [{}, {"backend/static/app.js": FOCUS}])
def test_templates_a_fastapi_backend_renders_close_the_item(tmp_path, static):
    orch = _orch(tmp_path, "", API)
    orch.executor.set_tasks([orch._frontend_checklist_task()])
    _write(tmp_path, {"backend/templates/items.html": ITEM_FORM, **static})
    assert _blockers(orch) == []


@pytest.mark.parametrize("stack, files", [
    ("", {"backend/templates/login.html": SIGN_IN, "backend/static/app.js": FOCUS}),
    ("Vue + FastAPI", {"backend/templates/items.html": ITEM_FORM}),
])
def test_a_sign_in_page_or_templates_instead_of_the_named_framework_do_not(tmp_path, stack, files):
    orch = _orch(tmp_path, stack, API)
    orch.executor.set_tasks([orch._frontend_checklist_task()])
    _write(tmp_path, files)
    assert any("task incomplete" in blocker for blocker in _blockers(orch))


def test_a_react_app_beside_a_template_form_is_still_measured(tmp_path):
    _write(tmp_path, {**API, **REACT, "backend/templates/items.html": ITEM_FORM})
    assert any("no frontend create path found" in issue for issue in matrix_issues(
        build_acceptance_matrix(str(tmp_path), _model())))


def test_component_manifest_and_metadata_alone_do_not_close_it(tmp_path):
    orch = _orch(tmp_path, "Vue + FastAPI", API)
    orch.executor.set_tasks([orch._frontend_checklist_task()])
    _write(tmp_path, {"frontend/package.json": VUE["frontend/package.json"],
                      "frontend/src/entities.js": "export const ENTITIES = [{ key: 'item', path: '/item/' }];\n"})
    assert any("task incomplete" in blocker for blocker in _blockers(orch))


def test_a_react_app_without_a_create_form_is_still_found(tmp_path):
    _write(tmp_path, {**API, **REACT})
    issue, = matrix_issues(build_acceptance_matrix(str(tmp_path), _model()))
    assert "entity Item" in issue and "no frontend create path found" in issue


PAGES = {
    "Ruby on Rails": {"app/controllers/items_controller.rb": "class ItemsController\nend\n",
                      "app/views/items/index.html.erb": '<h1>Items</h1>\n<%= link_to "New", new_item_path %>\n'},
    "Laravel": {"routes/web.php": "<?php\n", "resources/views/items.blade.php": "@extends('app')\n<h1>Items</h1>\n"},
    "Blazor": {"Program.cs": "var app = 1;\n", "Pages/Items.razor": '@page "/items"\n<h1>Items</h1>\n'},
    "Java JSP": {"src/main/java/x/Main.java": "class Main {}\n", "src/main/webapp/items.jsp": "<h1>Items</h1>\n"},
}


@pytest.mark.parametrize("stack", PAGES)
def test_server_templates_are_a_frontend(tmp_path, stack):
    orch = _orch(tmp_path, stack)
    orch.executor.set_tasks([orch._frontend_checklist_task()])
    _write(tmp_path, PAGES[stack])
    assert _blockers(orch) == []
    assert orch.executor.task_snapshot()[0]["done"]
    assert not any("no frontend" in issue for issue in matrix_issues(
        build_acceptance_matrix(str(tmp_path), _model())))


@pytest.mark.parametrize("stack, modify", [("Streamlit", False), ("", True)])
def test_a_stack_whose_pages_no_check_reads_is_not_measured(tmp_path, stack, modify):
    orch = _orch(tmp_path, stack)
    orch._modify_mode = modify
    orch.executor.set_tasks([orch._frontend_checklist_task()])
    _write(tmp_path, {"app.py": "import streamlit as st\nst.title('Items')\n"})
    note, = orch._collect_missing_frontend_issue()
    assert "the missing-frontend check did not run" in note
    assert _blockers(orch) == []


@pytest.mark.parametrize("stack, files", [
    ("", API),
    ("", {}),
    ("", {**API, "backend/mail.py": 'BODY = """\n<html>\n<h1>Welcome</h1>\n"""\n', "README.md": "<h1>Shop</h1>\n"}),
    ("", {"backend/main.py": "x = 1\n"}),  # a default run, over a backend no check reads
    ("", {**API, "openapi.yaml": "info:\n  description: |\n    <div>Shop</div>\n",
          "mail/welcome.mjml": "<mjml>\n  <button>Hi</button>\n</mjml>\n",
          "fix.patch": "--- a\n+++ b\n <div>old</div>\n"}),
    ("FastAPI + MongoDB", API),
    ("Go + React", {"main.go": "package main\n"}),
    ("Go + React", {"main.go": "package main\nconst mail = `\n<html>\n</html>`\n"}),
    ("Rails + React", {"mail.rb": "BODY = <<~HTML\n  <h1>Hi</h1>\nHTML\n"}),
    ("Vue + Go", {"main.go": "package main\n"}),
])
def test_no_frontend_at_all_is_still_a_blocker(tmp_path, stack, files):
    orch = _orch(tmp_path, stack)
    orch.executor.set_tasks([orch._frontend_checklist_task()])
    _write(tmp_path, files)
    assert [blocker.split(":")[0] for blocker in _blockers(orch)] == ["frontend contract", "task incomplete"]


APP_JSX = "export default () => <b>x</b>;\n"


def _jsx_blockers(tmp_path, manifest, files):
    _write(tmp_path, {"package.json": json.dumps(manifest), **files})
    return [issue for issue in collect_frontend_resolution_issues(str(tmp_path)) if "contain JSX" in issue]


def test_solid_jsx_needs_no_react(tmp_path):
    assert _jsx_blockers(tmp_path, {"dependencies": {"solid-js": "^1.8.0"}, "devDependencies": {
        "vite": "^5.0.0", "vite-plugin-solid": "^2.8.0"}}, {
        "vite.config.js": 'import solid from "vite-plugin-solid";\nexport default { plugins: [solid()] };\n',
        "src/App.jsx": 'import { createSignal } from "solid-js";\n' + APP_JSX}) == []


@pytest.mark.parametrize("framework", ["expo", "@astrojs/react", "@astrojs/preact", "@astrojs/solid-js",
                                       "@solidjs/start"])
def test_a_framework_that_brings_the_automatic_runtime_is_no_blocker(tmp_path, framework):
    # Preact and Solid projects name react too: "react": "npm:@preact/compat" for libraries written for it.
    assert _jsx_blockers(tmp_path, {"dependencies": {framework: "^3.0.0", "react": "npm:@preact/compat@^17.0.0"}},
                         {"src/App.jsx": APP_JSX}) == []


@pytest.mark.parametrize("dependencies, plugin, config", [
    ({"solid-js": "^1.8.0"}, "vite-plugin-solid", "export default {};\n"),
    ({"solid-js": "^1.8.0"}, "vite-plugin-solid",  # imported, never registered
     'import solid from "vite-plugin-solid";\nexport default { plugins: [] };\n'),
    ({"preact": "^10.0.0"}, "@preact/preset-vite", "export default {};\n"),
])
def test_jsx_of_another_framework_with_no_compiler_configured_blocks(tmp_path, dependencies, plugin, config):
    assert _jsx_blockers(tmp_path, {"dependencies": dependencies, "devDependencies": {
        "vite": "^5.0.0", plugin: "^2.0.0"}}, {"vite.config.js": config, "src/App.jsx": APP_JSX})


@pytest.mark.parametrize("dependencies, files", [
    ({"nuxt": "^3.0.0"}, {"nuxt.config.ts": "export default defineNuxtConfig({});\n"}),
    ({"@stencil/core": "^4.0.0"}, {"stencil.config.ts": "export const config = {};\n"}),
    ({"preact": "^10.0.0"}, {"vite.config.js": "export default { esbuild: { jsxFactory: 'h' } };\n"}),
    ({"preact": "^10.0.0"}, {"vite.config.js": "export default {};\n",
                             "tsconfig.json": '{"compilerOptions": {"jsx": "react", "jsxFactory": "h"}}'}),
])
def test_a_project_that_compiles_its_own_jsx_is_no_blocker(tmp_path, dependencies, files):
    assert _jsx_blockers(tmp_path, {"dependencies": dependencies}, {**files, "src/App.jsx": APP_JSX}) == []


def test_a_plugin_imported_by_name_compiles_jsx(tmp_path):
    assert _jsx_blockers(tmp_path, {"dependencies": {"@builder.io/qwik": "^1.0.0"}}, {
        "vite.config.ts": 'import { qwikVite } from "@builder.io/qwik/optimizer";\n'
                          "export default { plugins: [qwikVite()] };\n", "src/root.tsx": APP_JSX}) == []


@pytest.mark.parametrize("dependencies, main", [
    ({"react": "^18.0.0"}, ""),
    ({}, 'import { createRoot } from "react-dom/client";\n'),  # React used, not declared
])
def test_react_jsx_without_a_runtime_still_blocks(tmp_path, dependencies, main):
    assert _jsx_blockers(tmp_path, {"dependencies": dependencies, "devDependencies": {
        "vite": "^5.0.0", "@vitejs/plugin-react": "^4.0.0"}}, {
        "vite.config.js": "export default {};\n", "src/main.js": main, "src/App.jsx": APP_JSX})


EXPRESS = {"package.json": json.dumps({"dependencies": {"express": "^4.0.0"}}), "src/server.js": "const x = 1;\n"}


def _build_gaps(orch):
    orch.enable_toolchain_validation = orch.allow_shell_tools = True
    orch._validation_issues = []
    return [gap for gap in orch.verification_gaps() if gap[0] == "build"]


@pytest.mark.parametrize("server", ["const x = 1;\n", "// serves <b>x</b>\nres.send('<h1>Up</h1>');\n"])
def test_a_node_program_has_no_frontend_that_was_never_built(tmp_path, server):
    assert _build_gaps(_orch(tmp_path, "Express", {**EXPRESS, "src/server.js": server}, BACKEND)) == []


TS_SERVER = {"package.json": EXPRESS["package.json"], "tsconfig.json": "{}", "src/server.ts": "const x: number = 1;\n"}


@pytest.mark.parametrize("toolchain, installed", [(False, False), (True, False), (True, True)])
def test_a_typescript_program_nothing_compiled_is_said_without_a_frontend(tmp_path, monkeypatch, toolchain, installed):
    orch = _orch(tmp_path, "Express", TS_SERVER, BACKEND)
    orch.enable_toolchain_validation, orch.allow_shell_tools = toolchain, True
    monkeypatch.setattr("shutil.which", lambda name, *a, **k: "/tools/npm" if name == "npm" else None)
    found = [] if installed else _collect_tsc_issues(str(tmp_path), True, toolchain, set())
    orch._validation_issues = list(map(_classify_issue, found))
    assert [gap for gap in orch.verification_gaps() if gap[0] == "build"] == (
        [] if installed else [("build", "nothing on this server compiled its TypeScript code", True)])


@pytest.mark.parametrize("files", [
    {**EXPRESS, "frontend/package.json": "{}", "frontend/index.html": '<div id="root"></div>'},
    {"package.json": json.dumps({"dependencies": {"next": "^14.0.0"}}), "app/page.jsx": APP_JSX},
    {"package.json": json.dumps({"dependencies": {"expo": "^51.0.0"}}), "App.js": APP_JSX},  # no index.html
    {"frontend/package.json": "{}", "frontend/src/App.vue": "<template>\n  <b>x</b>\n</template>\n"},
])
def test_a_web_app_that_was_never_built_keeps_the_gap(tmp_path, files):
    assert _build_gaps(_orch(tmp_path, "Express", files)) == [("build", "the build did not run", False)]
