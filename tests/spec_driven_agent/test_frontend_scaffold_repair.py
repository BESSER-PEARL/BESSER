"""Deterministic scaffold repair for an LLM-authored React frontend.

The class-diagram path has no GUI model, so ``generate_web_app`` is never
offered (``tools.py`` requires ``{domain, gui}``) and the frontend is written
file-by-file by the LLM. The orchestrator's checklist names package.json /
index.html / main.jsx / App.jsx / api.js / pages and nothing else, so the
build configuration around them is left to chance.

Live evidence: a recorded gpt-5.6-terra run was replayed in Chrome twice from
the same source files. Untouched, it rendered nothing and the console showed

    ReferenceError: React is not defined  at App (src/App.jsx:15:3)

because App.jsx uses JSX without importing React and the project has no vite
config, so Vite falls back to esbuild's classic transform. With
``ensure_frontend_scaffold`` applied and nothing else changed, the same app
rendered its home page and its /book page with the create form, and the
console was clean. Across all 192 recorded runs: 192 had no vite config, 96
had a JSX file with no React import, 185 hardcoded the API base, 20 had
``"build": "vite"``, and none had a Dockerfile or a compose file.

Each test below fails against the pre-fix tree, where the function does not
exist and none of these files are ever written.
"""
import fnmatch
import json
import os
import re
from pathlib import Path

import pytest

from besser.generators import react
from besser.spec_driven_agent.repair.scaffold_repair import ensure_frontend_scaffold


# The exact shape the frontend checklist produces, reduced to what matters.
_PACKAGE_JSON = {
    "scripts": {"dev": "vite", "build": "vite build"},
    "dependencies": {"react": "^18.3.1", "react-dom": "^18.3.1",
                     "react-router-dom": "^6.26.2"},
    "devDependencies": {"vite": "^5.4.8"},
    "type": "module",
}

# App.jsx renders JSX and never imports React - the blank-page defect.
_APP_JSX = (
    "import {BrowserRouter, Route, Routes} from 'react-router-dom';\n"
    "export default function App(){return <BrowserRouter>"
    "<Routes><Route path='/' element={<p>hi</p>}/></Routes></BrowserRouter>}\n"
)

_API_JS = (
    "const BASE_URL = 'http://localhost:8000';\n"
    "export const list = (e) => fetch(`${BASE_URL}/${e}/`).then(r => r.json());\n"
)

# On a phone, ``localhost`` is the phone: the app calls the host it was opened on.
_PAGE_HOST = "`http://${window.location.hostname}:8000`"

_MAIN_API_PY = (
    "from fastapi import FastAPI\n"
    "app = FastAPI()\n"
    'if __name__ == "__main__":\n'
    "    import uvicorn\n"
    '    uvicorn.run(app, host="0.0.0.0", port=8000)\n'
)


def _flat_app(root, *, api_js=_API_JS, package_json=None, with_backend=True):
    """The flat backend/ + frontend/ layout a class-diagram run produces."""
    frontend = root / "frontend"
    (frontend / "src").mkdir(parents=True)
    (frontend / "package.json").write_text(
        json.dumps(package_json or _PACKAGE_JSON), encoding="utf-8")
    (frontend / "index.html").write_text(
        '<div id="root"></div><script type="module" src="/src/main.jsx"></script>',
        encoding="utf-8")
    (frontend / "src" / "main.jsx").write_text(
        "import React from 'react';\nimport App from './App.jsx';\n", encoding="utf-8")
    (frontend / "src" / "App.jsx").write_text(_APP_JSX, encoding="utf-8")
    (frontend / "src" / "api.js").write_text(api_js, encoding="utf-8")
    if with_backend:
        backend = root / "backend"
        backend.mkdir()
        (backend / "requirements.txt").write_text("fastapi\nuvicorn\n", encoding="utf-8")
        (backend / "main_api.py").write_text(_MAIN_API_PY, encoding="utf-8")
    return frontend


def test_writes_vite_config_with_plugin_react(tmp_path):
    """The whole blank-page failure: no config means the classic transform."""
    frontend = _flat_app(tmp_path)
    assert ensure_frontend_scaffold(str(tmp_path))

    config = (frontend / "vite.config.mjs").read_text(encoding="utf-8")
    assert "@vitejs/plugin-react" in config
    assert "react()" in config

    manifest = json.loads((frontend / "package.json").read_text(encoding="utf-8"))
    # Declared as well as imported: nothing installs it otherwise, and it is
    # also what validation/frontend_resolution.py keys the automatic-runtime
    # check on.
    assert "@vitejs/plugin-react" in manifest["devDependencies"]


def test_repaired_project_passes_the_frontend_resolution_check(tmp_path):
    """The two checks must agree, or the fix loop burns turns on a fixed app."""
    from besser.spec_driven_agent.validation.frontend_resolution import (
        collect_frontend_resolution_issues,
    )
    _flat_app(tmp_path)
    before = collect_frontend_resolution_issues(str(tmp_path))
    assert any("React" in issue for issue in before), before

    ensure_frontend_scaffold(str(tmp_path))
    assert not [issue for issue in collect_frontend_resolution_issues(str(tmp_path))
                if "React" in issue]


def test_api_base_reads_vite_api_url(tmp_path):
    """A hardcoded base can only be changed by editing delivered source."""
    frontend = _flat_app(tmp_path)
    ensure_frontend_scaffold(str(tmp_path))
    api = (frontend / "src" / "api.js").read_text(encoding="utf-8")
    assert api.startswith(
        f"const BASE_URL = (import.meta.env.VITE_API_URL || {_PAGE_HOST});")


def test_api_base_rewrite_handles_axios_and_skips_interpolations(tmp_path):
    frontend = _flat_app(tmp_path, api_js=(
        "import axios from 'axios';\n"
        "export const api = axios.create({baseURL: 'http://localhost:8000'});\n"
        "export const one = (id) => fetch(`http://localhost:8000/order/${id}/`);\n"
    ))
    ensure_frontend_scaffold(str(tmp_path))
    api = (frontend / "src" / "api.js").read_text(encoding="utf-8")
    assert f"baseURL: (import.meta.env.VITE_API_URL || {_PAGE_HOST})" in api
    # Rewriting a template literal would drop the ${id}, so it is left alone.
    assert "fetch(`http://localhost:8000/order/${id}/`)" in api


def test_an_app_that_falls_back_to_localhost_falls_back_to_the_pages_host(tmp_path):
    """Models write this themselves. Opened from a phone, such an app called the phone."""
    frontend = _flat_app(tmp_path, api_js=(
        "const A = import.meta.env.VITE_API_URL || 'http://localhost:8000';\n"
        'const B = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000/api").replace(/x/, "");\n'
        "const C = import.meta.env.VITE_API_URL ?? 'http://localhost:8000';\n"
        "const D = import.meta.env.VITE_API_URL || 'https://api.example.com';\n"
    ))
    ensure_frontend_scaffold(str(tmp_path))

    assert (frontend / "src" / "api.js").read_text(encoding="utf-8").splitlines() == [
        f"const A = import.meta.env.VITE_API_URL || {_PAGE_HOST};",
        f'const B = (import.meta.env.VITE_API_URL || {_PAGE_HOST[:-1]}/api`).replace(/x/, "");',
        # An image built without the variable leaves it empty, which ?? takes for an address.
        f"const C = (import.meta.env.VITE_API_URL || {_PAGE_HOST});",
        "const D = import.meta.env.VITE_API_URL || 'https://api.example.com';",
    ]
    assert ensure_frontend_scaffold(str(tmp_path)) == []


def _image_api_address(root):
    yaml = pytest.importorskip("yaml")
    compose = yaml.safe_load((root / "docker-compose.yml").read_text(encoding="utf-8"))
    return compose["services"]["frontend"]["build"]["args"]["VITE_API_URL"]


def test_the_image_of_an_app_that_finds_its_api_gets_no_address(tmp_path):
    """The compose file fixed http://localhost:8000 in every image, so the app failed on a phone."""
    frontend = _flat_app(tmp_path, api_js="// The API: VITE_API_URL or this computer\n" + _API_JS)
    (frontend / "src" / "vite-env.d.ts").write_text(
        "interface ImportMetaEnv { readonly VITE_API_URL?: string }\n", encoding="utf-8")
    ensure_frontend_scaffold(str(tmp_path))

    assert _image_api_address(tmp_path) is None  # Docker Compose passes on what the shell sets
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "from `VITE_API_URL`. Without one it\ncalls port 8000 of the host it was opened on. If port 8000" in readme


@pytest.mark.parametrize("api_js", [
    "export const API = import.meta.env.VITE_API_URL;\n",
    "export const API = import.meta.env.VITE_API_URL || '';\n",
    _API_JS + "export const raw = import.meta.env.VITE_API_URL;\n",
])
def test_the_image_of_an_app_that_needs_an_address_keeps_it(tmp_path, api_js):
    _flat_app(tmp_path, api_js=api_js)
    ensure_frontend_scaffold(str(tmp_path))

    assert _image_api_address(tmp_path) == "http://localhost:8000"


def test_the_compose_file_of_an_earlier_run_follows_the_code(tmp_path):
    frontend = _flat_app(tmp_path, api_js="export const API = import.meta.env.VITE_API_URL || '';\n")
    ensure_frontend_scaffold(str(tmp_path))
    before = (tmp_path / "docker-compose.yml").read_text(encoding="utf-8")
    (frontend / "src" / "api.js").write_text(_API_JS, encoding="utf-8")

    assert "docker-compose.yml (the web app's API address)" in ensure_frontend_scaffold(str(tmp_path))
    assert _image_api_address(tmp_path) is None
    assert ensure_frontend_scaffold(str(tmp_path)) == []

    # One that was edited is its author's.
    edited = before.replace("3000:3000", "3001:3000")
    (tmp_path / "docker-compose.yml").write_text(edited, encoding="utf-8")
    ensure_frontend_scaffold(str(tmp_path))
    assert (tmp_path / "docker-compose.yml").read_text(encoding="utf-8") == edited


def test_a_path_in_the_api_address_survives_the_rewrite(tmp_path):
    """The whole URL became the fallback, so with VITE_API_URL set (the compose file sets it)
    every resource constant was the bare API root and an ``/api/v1`` prefix was lost."""
    frontend = _flat_app(tmp_path, api_js=(
        "import axios from 'axios';\n"
        "const DOCTORS = 'http://localhost:8000/doctor/';\n"
        "export const API = \"http://localhost:8000/api/v1\";\n"
        "let root = 'http://localhost:8000/';\n"
        "export const api = axios.create({baseURL: 'http://127.0.0.1:8000/api'});\n"
    ))
    ensure_frontend_scaffold(str(tmp_path))
    api = (frontend / "src" / "api.js").read_text(encoding="utf-8")
    assert api.splitlines()[1:] == [
        f"const DOCTORS = ((import.meta.env.VITE_API_URL || {_PAGE_HOST}) + '/doctor/');",
        f'export const API = ((import.meta.env.VITE_API_URL || {_PAGE_HOST}) + "/api/v1");',
        f"let root = ((import.meta.env.VITE_API_URL || {_PAGE_HOST}) + '/');",
        "export const api = axios.create({baseURL: "
        f"((import.meta.env.VITE_API_URL || {_PAGE_HOST}) + '/api')}});",
    ]
    assert ensure_frontend_scaffold(str(tmp_path)) == []


@pytest.mark.parametrize("folder", ["src/config", "config"])
def test_browser_source_named_like_a_config_gets_the_configurable_address(tmp_path, folder):
    """Each ``*.config.js`` was taken for a file Node runs, so ``src/config/api.config.js`` kept
    calling localhost:8000 in a build made with VITE_API_URL."""
    frontend = _flat_app(tmp_path)
    if folder == "config":
        for name in ("main.jsx", "App.jsx", "api.js"):
            (frontend / "src" / name).rename(frontend / name)
        (frontend / "src").rmdir()
    source = frontend / folder / "api.config.js"
    source.parent.mkdir()
    source.write_text("export const API_URL = 'http://localhost:8000';\n", encoding="utf-8")

    ensure_frontend_scaffold(str(tmp_path))

    assert source.read_text(encoding="utf-8") == (
        f"export const API_URL = (import.meta.env.VITE_API_URL || {_PAGE_HOST});\n")


@pytest.mark.parametrize("has_src", [True, False])
def test_files_that_run_in_node_keep_their_api_address(tmp_path, has_src):
    """``import.meta.env`` went into vite.config.js, where it is undefined: neither
    ``npm run dev`` nor ``npm run build`` could load the config any more."""
    frontend = _flat_app(tmp_path)
    if not has_src:
        for name in ("main.jsx", "App.jsx", "api.js"):
            (frontend / "src" / name).rename(frontend / name)
        (frontend / "src").rmdir()
    declaration = "const backend = 'http://localhost:8000';\n"
    vite = declaration + ("import react from '@vitejs/plugin-react';\n"
                          "export default {plugins: [react()], server: {proxy: {'/api': backend}}};\n")
    (frontend / "vite.config.js").write_text(vite, encoding="utf-8")
    (frontend / "playwright.config.ts").write_text(declaration, encoding="utf-8")
    if has_src:
        (frontend / "e2e").mkdir()
        (frontend / "e2e" / "app.spec.ts").write_text(declaration, encoding="utf-8")

    ensure_frontend_scaffold(str(tmp_path))

    assert (frontend / "vite.config.js").read_text(encoding="utf-8") == vite
    assert (frontend / "playwright.config.ts").read_text(encoding="utf-8") == declaration
    if has_src:
        assert (frontend / "e2e" / "app.spec.ts").read_text(encoding="utf-8") == declaration
    api = frontend / "src" / "api.js" if has_src else frontend / "api.js"
    assert "import.meta.env.VITE_API_URL" in api.read_text(encoding="utf-8")


def test_declares_an_imported_but_missing_package(tmp_path):
    """Live: run mz30st3s was blank because axios was imported, not declared."""
    frontend = _flat_app(tmp_path, api_js="import axios from 'axios';\nexport default axios;\n")
    ensure_frontend_scaffold(str(tmp_path))
    manifest = json.loads((frontend / "package.json").read_text(encoding="utf-8"))
    assert "axios" in manifest["dependencies"]


def test_fixes_build_script_that_starts_a_dev_server(tmp_path):
    package_json = dict(_PACKAGE_JSON, scripts={"dev": "vite", "build": "vite"})
    frontend = _flat_app(tmp_path, package_json=package_json)
    ensure_frontend_scaffold(str(tmp_path))
    manifest = json.loads((frontend / "package.json").read_text(encoding="utf-8"))
    assert manifest["scripts"]["build"] == "vite build"


def test_writes_compose_dockerfiles_and_readme(tmp_path):
    frontend = _flat_app(tmp_path)
    ensure_frontend_scaffold(str(tmp_path))

    compose = (tmp_path / "docker-compose.yml").read_text(encoding="utf-8")
    assert "context: ./backend" in compose and "context: ./frontend" in compose
    # Vite inlines VITE_* at build time, so the image needs it as a build arg.
    assert "      args:\n" in compose and "        VITE_API_URL:\n" in compose

    assert 'CMD ["python", "main_api.py"]' in (
        tmp_path / "backend" / "Dockerfile").read_text(encoding="utf-8")
    # nginx serves the build, index.html for unknown paths (client-side routes need it), and forwards
    # the dev proxy's API paths (test_frontend_delivery_serving.py).
    assert "COPY --from=build /app/dist /usr/share/nginx/html" in (
        frontend / "Dockerfile").read_text(encoding="utf-8")
    assert "try_files $uri /index.html;" in (frontend / "nginx.conf").read_text(encoding="utf-8")
    assert "docker compose up --build" in (
        tmp_path / "README.md").read_text(encoding="utf-8")


def test_keeps_an_existing_deployment_and_config(tmp_path):
    """A project that brought its own setup keeps it; we are the fallback."""
    frontend = _flat_app(tmp_path)
    (frontend / "vite.config.ts").write_text(
        "import react from '@vitejs/plugin-react';\n"
        "export default {plugins: [react()], build: {outDir: 'build'}};\n",
        encoding="utf-8")
    (tmp_path / "docker-compose.yml").write_text("services: {}\n", encoding="utf-8")

    ensure_frontend_scaffold(str(tmp_path))
    assert not os.path.exists(frontend / "vite.config.mjs")
    assert (tmp_path / "docker-compose.yml").read_text(encoding="utf-8") == "services: {}\n"
    assert not os.path.exists(frontend / "Dockerfile")


def test_is_idempotent(tmp_path):
    _flat_app(tmp_path)
    assert ensure_frontend_scaffold(str(tmp_path))
    assert ensure_frontend_scaffold(str(tmp_path)) == []


def test_leaves_a_non_react_project_alone(tmp_path):
    (tmp_path / "package.json").write_text(
        json.dumps({"dependencies": {"express": "^4"}}), encoding="utf-8")
    assert ensure_frontend_scaffold(str(tmp_path)) == []
    assert not os.path.exists(tmp_path / "vite.config.mjs")


def test_readme_is_titled_after_the_model_not_the_run_folder(tmp_path):
    """Run workspaces are temp folders (besser_llm_<run id>_...); the title
    comes from the backend's FastAPI(title="<Name> API")."""
    run_dir = tmp_path / "besser_llm_example_run_folder"
    run_dir.mkdir()
    _flat_app(run_dir)
    (run_dir / "backend" / "main_api.py").write_text(
        _MAIN_API_PY.replace("FastAPI()", 'FastAPI(\n    title="Todo API",\n)'), encoding="utf-8")
    ensure_frontend_scaffold(str(run_dir))
    first = (run_dir / "README.md").read_text(encoding="utf-8").splitlines()[0]
    assert first == "# Todo"


def _run_dir_app(tmp_path, title_literal):
    """A run workspace whose backend declares ``FastAPI(title=<title_literal>)``."""
    run_dir = tmp_path / "besser_llm_example_run_folder"
    run_dir.mkdir()
    _flat_app(run_dir)
    (run_dir / "backend" / "main_api.py").write_text(
        _MAIN_API_PY.replace("FastAPI()", f"FastAPI(\n    title={title_literal},\n)"), encoding="utf-8")
    return run_dir


def _readme_title(run_dir, **kwargs):
    ensure_frontend_scaffold(str(run_dir), **kwargs)
    return (run_dir / "README.md").read_text(encoding="utf-8").splitlines()[0]


@pytest.mark.parametrize("model_name", ["Library", "Author's_Shelf", 'The "Big" Library'])
def test_readme_title_reads_the_title_the_backend_generator_writes(tmp_path, model_name):
    """The generator emits the title with repr(), so the quote character
    follows the text: single quotes unless the name holds one."""
    assert _readme_title(_run_dir_app(tmp_path, repr(f"{model_name} API"))) == (
        "# " + model_name.replace("_", " "))


def test_readme_title_matches_the_generated_backend(tmp_path, library_book_author_model):
    from besser.generators.backend import BackendGenerator

    run_dir = tmp_path / "besser_llm_example_run_folder"
    _flat_app(run_dir, with_backend=False)
    BackendGenerator(library_book_author_model, output_dir=str(run_dir / "backend")).generate()
    assert _readme_title(run_dir) == "# " + library_book_author_model.name.replace("_", " ")


def test_readme_title_prefers_the_project_name(tmp_path):
    run_dir = _run_dir_app(tmp_path, "'Library_Model API'")
    assert _readme_title(run_dir, app_name="City_Library") == "# City Library"


@pytest.mark.parametrize("default_name", ["Class_Diagram", "Class_Diagram_2", "Class Diagram"])
def test_readme_title_is_never_a_default_diagram_tab_name(tmp_path, default_name):
    run_dir = _run_dir_app(tmp_path, repr(f"{default_name} API"))
    assert _readme_title(run_dir) == "# Generated app"


def test_readme_title_skips_a_default_tab_name_for_the_project_name(tmp_path):
    run_dir = _run_dir_app(tmp_path, "'Class_Diagram API'")
    assert _readme_title(run_dir, app_name="City_Library") == "# City Library"


@pytest.mark.parametrize("project_name", ["New_Project", "New Project", "new_project"])
def test_readme_title_skips_the_editors_default_project_name(tmp_path, project_name):
    """Every project starts as "New_Project" (the editor's ProjectHubDialog and
    useProject); the model it holds has the real name."""
    run_dir = _run_dir_app(tmp_path, "'Library API'")
    assert _readme_title(run_dir, app_name=project_name) == "# Library"


def test_readme_title_is_cut_to_a_heading(tmp_path):
    run_dir = _run_dir_app(tmp_path, "'Library API'")
    title = _readme_title(run_dir, app_name="Warehouse " * 40)
    assert title == "# " + ("Warehouse " * 8).strip()


def test_readme_never_uses_a_run_folder_name(tmp_path):
    run_dir = tmp_path / "besser_llm_example_run_folder"
    run_dir.mkdir()
    _flat_app(run_dir)
    ensure_frontend_scaffold(str(run_dir))
    first = (run_dir / "README.md").read_text(encoding="utf-8").splitlines()[0]
    assert first == "# Generated app"


def test_readme_keeps_a_user_chosen_folder_name(tmp_path):
    app_dir = tmp_path / "library_site"
    app_dir.mkdir()
    _flat_app(app_dir)
    ensure_frontend_scaffold(str(app_dir))
    first = (app_dir / "README.md").read_text(encoding="utf-8").splitlines()[0]
    assert first == "# library site"


def _readme(root):
    ensure_frontend_scaffold(str(root))
    return (root / "README.md").read_text(encoding="utf-8")


def _shell_blocks(readme):
    return [block.strip().splitlines() for block in re.findall(r"```bash\n(.*?)```", readme, re.DOTALL)]


def test_readme_commands_each_start_from_the_app_folder(tmp_path):
    """A block that starts a server never returns, so the frontend's steps
    cannot follow the backend's in one block, relative to its folder."""
    _flat_app(tmp_path)
    readme = _readme(tmp_path)

    blocks = [block for block in _shell_blocks(readme) if block[0].startswith("cd ")]
    assert [block[0] for block in blocks] == ["cd backend", "cd frontend"]
    for block in blocks:
        assert (tmp_path / block[0].split()[1]).is_dir()
        assert sum(line.startswith("cd ") or "&& cd " in line for line in block) == 1
    assert blocks[0][-1] == "python main_api.py"
    assert blocks[1][-1] == "npm run dev"
    assert "two terminals" in readme


_PRINTED = "the address `npm run dev` prints"


@pytest.mark.parametrize("vite_config, dev_script, address", [
    (None, "vite", "http://localhost:3000"),                   # the config this repair writes
    ("export default {plugins: [], server: { port: 5173 }};\n", "vite", "http://localhost:5173"),
    ("export default {plugins: []};\n", "vite", "http://localhost:5173"),          # Vite's default
    ("export default {server: {port: 5173}};\n", "vite --host 0.0.0.0 --port 4000", "http://localhost:4000"),
    # The server's own port, not the one of its hot-reload socket or of a proxy target.
    ("export default {server: {hmr: {port: 24678}, port: 5190}};\n", "vite", "http://localhost:5190"),
    ("export default {server: {proxy: {'/api': {target: 'http://x', port: 9}}, port: 5180}};\n", "vite",
     "http://localhost:5180"),
    ("export default {server: {hmr: {port: 24678}}};\n", "vite", "http://localhost:5173"),
    ("export default {server: {\n  // port: 3000 was taken\n  port: 5200,\n}};\n", "vite", "http://localhost:5200"),
    # Not readable without running the config: say where the address appears.
    ("const p = 4321;\nexport default {server: {port: p}};\n", "vite", _PRINTED),
    ("export default {server: {port: Number(process.env.PORT) || 5173}};\n", "vite", _PRINTED),
    ("export default {preview: {port: 4173}};\n", "vite", _PRINTED),
    ("export default {plugins: []};\n", "vite --host --port=$PORT", _PRINTED),
])
def test_readme_names_the_dev_server_address(tmp_path, vite_config, dev_script, address):
    package_json = dict(_PACKAGE_JSON, scripts={"dev": dev_script, "build": "vite build"})
    frontend = _flat_app(tmp_path, package_json=package_json)
    if vite_config:
        (frontend / "vite.config.js").write_text(vite_config, encoding="utf-8")
    assert f"The web app, on {address}:" in _readme(tmp_path)


def test_readme_starts_a_backend_that_does_not_run_itself_with_uvicorn(tmp_path):
    _flat_app(tmp_path)
    (tmp_path / "backend" / "main_api.py").unlink()
    (tmp_path / "backend" / "server.py").write_text(
        "from fastapi import FastAPI\napp = FastAPI()\n", encoding="utf-8")
    readme = _readme(tmp_path)

    # On the network, as the container and a backend that runs itself: a phone calls it at the computer's address.
    assert "python -m uvicorn server:app --host 0.0.0.0 --port 8000" in readme
    assert "python server.py" not in readme and "main_api" not in readme


def test_readme_moves_the_api_port_without_editing_source(tmp_path):
    """The generated entry point hard-codes port 8000; uvicorn takes another."""
    _flat_app(tmp_path)
    readme = _readme(tmp_path)

    assert "python -m uvicorn main_api:app --port 8080" in readme
    assert "frontend/.env.local" in readme
    assert "VITE_API_URL=http://localhost:8080" in readme


def _docker_ignores(patterns, rel):
    """Docker's rule for the pattern shapes used: ``**/x`` matches a path
    component at any depth, any other pattern a path from the context root; a
    matched folder takes everything under it; the last pattern that matches
    decides, and a ``!`` pattern keeps the path."""
    parts = rel.split("/")
    prefixes = ["/".join(parts[:end]) for end in range(1, len(parts) + 1)]
    ignored = False
    for pattern in patterns:
        keep = pattern.startswith("!")
        pattern = pattern.removeprefix("!")
        if (any(fnmatch.fnmatchcase(part, pattern[3:]) for part in parts) if pattern.startswith("**/")
                else any(fnmatch.fnmatchcase(prefix, pattern) for prefix in prefixes)):
            ignored = not keep
    return ignored


_LEFT_BY_A_LOCAL_RUN = {
    "backend": ("data/app.db", "data/app.db-wal", ".venv/lib/site.py", "venv/pyvenv.cfg",
                "routers/__pycache__/order.cpython-311.pyc", ".env", ".env.local", ".env.production",
                ".env.prod", "server.log"),
    "frontend": ("node_modules/react/index.js", "dist/index.html", "build/index.html",
                 ".env.local", ".env.production.local", "npm-debug.log"),
}
# A Vite .env and .env.production are read by the build inside the image.
_NEEDED_BY_THE_IMAGE = {
    "backend": ("main_api.py", "database.py", "routers/order.py", "requirements.txt", ".env.example"),
    "frontend": ("package.json", "package-lock.json", "index.html", "src/App.jsx", "src/environment.js",
                 "vite.config.mjs", ".env", ".env.production"),
}


def _assert_ignores_only_leftovers(folder, service):
    assert "COPY . ." in (folder / "Dockerfile").read_text(encoding="utf-8")
    patterns = (folder / ".dockerignore").read_text(encoding="utf-8").split()
    for leftover in _LEFT_BY_A_LOCAL_RUN[service]:
        assert _docker_ignores(patterns, leftover), leftover
    for needed in _NEEDED_BY_THE_IMAGE[service]:
        assert not _docker_ignores(patterns, needed), needed


@pytest.mark.parametrize("service", ["backend", "frontend"])
def test_each_dockerfile_has_a_dockerignore_for_what_a_local_run_leaves(tmp_path, service):
    """Both Dockerfiles ``COPY . .``: without it a host node_modules, virtualenv
    or database file is copied into the image built after a local run."""
    _flat_app(tmp_path)
    ensure_frontend_scaffold(str(tmp_path))
    _assert_ignores_only_leftovers(tmp_path / service, service)


@pytest.mark.parametrize("service", ["backend", "frontend"])
def test_the_web_app_generators_dockerfiles_get_a_dockerignore_too(tmp_path, service):
    """generate_web_app writes its own Dockerfiles, also with ``COPY . .``, and no .dockerignore."""
    import besser.generators.web_app as web_app

    templates = os.path.join(os.path.dirname(web_app.__file__), "templates")
    for name in ("backend", "frontend"):
        (tmp_path / "web_app" / name).mkdir(parents=True)
        with open(os.path.join(templates, f"{name}.Dockerfile.j2"), encoding="utf-8") as template:
            (tmp_path / "web_app" / name / "Dockerfile").write_text(template.read(), encoding="utf-8")

    repairs = ensure_frontend_scaffold(str(tmp_path))

    assert f"web_app/{service}/.dockerignore" in repairs
    _assert_ignores_only_leftovers(tmp_path / "web_app" / service, service)
    assert ensure_frontend_scaffold(str(tmp_path)) == []


@pytest.mark.parametrize("dockerfile", [
    "FROM python:3.11-slim\nCOPY main_api.py /app\nCOPY routers/ /app/routers/\n",   # named paths only
    "FROM nginx:alpine\nCOPY --from=build /app/dist /usr/share/nginx/html\n",          # from a build stage
])
def test_a_dockerfile_that_copies_named_paths_gets_no_dockerignore(tmp_path, dockerfile):
    (tmp_path / "service").mkdir()
    (tmp_path / "service" / "Dockerfile").write_text(dockerfile, encoding="utf-8")
    assert ensure_frontend_scaffold(str(tmp_path)) == []


def test_a_dockerfile_that_serves_what_the_host_built_keeps_it_in_the_context(tmp_path):
    """No install and no build step inside: the image needs the host's node_modules and dist."""
    (tmp_path / "site").mkdir()
    (tmp_path / "site" / "Dockerfile").write_text(
        'FROM node:22-alpine\nWORKDIR /app\nCOPY --chown=node:node . .\nCMD ["node", "dist/server.js"]\n',
        encoding="utf-8")

    assert ensure_frontend_scaffold(str(tmp_path)) == ["site/.dockerignore"]
    patterns = (tmp_path / "site" / ".dockerignore").read_text(encoding="utf-8").split()
    assert not _docker_ignores(patterns, "node_modules/express/index.js")
    assert not _docker_ignores(patterns, "dist/server.js")
    assert _docker_ignores(patterns, "data/app.db")


_PYTHON_SECRETS = (".env", ".env.production", ".env.prod", "config/.env", "data/app.db")
_PYTHON_SOURCES = (".env.example", "main.py", "pyproject.toml")


@pytest.mark.parametrize("dockerfile", [
    "FROM python:3.12-slim\nWORKDIR /app\nCOPY . .\nRUN pip install -r requirements.txt\n",
    "FROM python:3.12-slim\nCOPY --from=ghcr.io/astral-sh/uv:0.5 /uv /bin/uv\nWORKDIR /app\nCOPY . .\n"
    "RUN uv sync --frozen\n",
    "FROM python:3.12-slim\nWORKDIR /app\nCOPY . .\nRUN poetry install --no-root\n",
    "FROM python:3.12-slim\nWORKDIR /app\nCOPY pyproject.toml pdm.lock ./\nRUN pdm install --prod\nCOPY . .\n",
    "FROM python:3.12-slim\nCOPY ./ /app/\nRUN pip install -r /app/requirements.txt\n",
], ids=["pip", "uv", "poetry", "pyproject", "copy-dot-slash"])
def test_a_python_service_leaves_out_its_env_files_but_not_the_example(tmp_path, dockerfile):
    """Whatever installs it, a Python service's env files hold its secrets."""
    (tmp_path / "service").mkdir()
    (tmp_path / "service" / "Dockerfile").write_text(dockerfile, encoding="utf-8")

    assert ensure_frontend_scaffold(str(tmp_path)) == ["service/.dockerignore"]
    patterns = (tmp_path / "service" / ".dockerignore").read_text(encoding="utf-8").split()
    for secret in _PYTHON_SECRETS:
        assert _docker_ignores(patterns, secret), secret
    for source in _PYTHON_SOURCES:
        assert not _docker_ignores(patterns, source), source


def test_a_combined_image_keeps_the_vite_build_input_and_leaves_out_the_service_secrets(tmp_path):
    """One root Dockerfile that builds the frontend and installs the API: the
    Vite build reads frontend/.env, the API's .env holds its secrets."""
    _flat_app(tmp_path)
    (tmp_path / "Dockerfile").write_text(
        "FROM node:22-alpine AS ui\nWORKDIR /ui\nCOPY frontend/ .\nRUN npm ci && npm run build\n"
        "FROM python:3.12-slim\nWORKDIR /app\nCOPY . .\nRUN pip install -r backend/requirements.txt\n"
        "COPY --from=ui /ui/dist ./frontend/dist\n", encoding="utf-8")

    assert ".dockerignore" in ensure_frontend_scaffold(str(tmp_path))
    patterns = (tmp_path / ".dockerignore").read_text(encoding="utf-8").split()
    for leftover in ("backend/.env", "backend/.env.production", ".env", "frontend/.env.local",
                     "frontend/.env.production.local", "frontend/node_modules/react/index.js"):
        assert _docker_ignores(patterns, leftover), leftover
    for needed in ("frontend/.env", "frontend/.env.production", "frontend/package.json",
                   "backend/.env.example", "backend/main_api.py"):
        assert not _docker_ignores(patterns, needed), needed


def test_keeps_an_existing_dockerignore(tmp_path):
    _flat_app(tmp_path)
    (tmp_path / "backend" / ".dockerignore").write_text("tests\n", encoding="utf-8")
    ensure_frontend_scaffold(str(tmp_path))
    assert (tmp_path / "backend" / ".dockerignore").read_text(encoding="utf-8") == "tests\n"


def test_frontend_dockerfile_builds_on_node_22(tmp_path):
    """npm 10.8.2 (Node 20's) crashes installing a vite 8 tree with "Cannot
    read properties of null (reading 'edgesOut')"; Node 22's npm installs it."""
    frontend = _flat_app(tmp_path)
    ensure_frontend_scaffold(str(tmp_path))

    first = (frontend / "Dockerfile").read_text(encoding="utf-8").splitlines()[0]
    assert first == "FROM node:22-alpine AS build"


def test_undeclared_vite_and_router_get_the_versions_of_the_react_generator(tmp_path):
    """The repair wrote its own, older majors, which npm audit reports."""
    _flat_app(tmp_path, package_json={"scripts": {"build": "vite build"}, "dependencies": {"react": "^18.3.1"}})

    ensure_frontend_scaffold(str(tmp_path))

    manifest = json.loads((tmp_path / "frontend" / "package.json").read_text(encoding="utf-8"))
    template = (Path(react.__file__).parent / "templates" / "package.json.j2").read_text(encoding="utf-8")
    assert f'"vite": "{manifest["devDependencies"]["vite"]}"' in template
    assert f'"react-router-dom": "{manifest["dependencies"]["react-router-dom"]}"' in template
