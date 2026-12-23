"""The delivered web app reaches its API the way the screen check verifies it (F6, 2026-12-09).

Live evidence: in the night campaign of 2026-12-09 on experimental, three runs whose frontend the
agent wrote over ``generate_fastapi_backend`` (b02-a2skip, b03-a7, b04-a3 =
eb052dcf545f4f62ad460e75dd9ed03b) call the API on the web app's own address: ``const BASE = ''`` and
``fetch('/note/')``, or ``API_BASE = "/api"``, with ``server.proxy`` in ``vite.config.js`` sending
those paths (b04: minus ``/api``) to ``localhost:8000``. That works under ``npm run dev`` only. The
scaffold shipped a frontend image ending ``CMD ["serve", "-s", "dist", "-l", "3000"]``: b03's build
served that way answered ``GET /note/`` with ``200 text/html`` (index.html), so after ``docker
compose up`` no screen got data. The screen check passed b02 and b03 with no finding because its
driver answered every non-navigation request from the backend, the dev proxy no delivery has; b04
got 404 warnings only.

Now the frontend image serves the build with nginx and forwards the ``server.proxy`` paths to the
backend service (``nginx.conf``), and the screen check serves the build as the delivery does
(``scaffold_repair.delivered_api_routes``): a data request the delivered server answers with
index.html is reported, and when no data request of any screen reached the backend it is a
``screen api route:`` blocker. The nginx.conf this module writes was run in ``nginx:1.27-alpine``
in front of b03's and b04's real builds and backends (fix-f6 report): forwarded paths answered
JSON, ``/notes`` and ``/researchers`` (screens) index.html, a POST to a screen 405, FastAPI's
trailing-slash redirect stayed on the web app's address.

The scaffold tests fail against the pre-fix tree (``serve -s``, no nginx.conf); the browser tests
for a broken delivery and for the ``/api`` prefix fail there too (no finding; 404 warnings).
"""

from __future__ import annotations

import json
import os
import shutil
import socket

import pytest

from besser.spec_driven_agent.repair import scaffold_repair
from besser.spec_driven_agent.repair.scaffold_repair import (
    NGINX_MARKER,
    delivered_api_routes,
    ensure_frontend_scaffold,
)
from besser.spec_driven_agent.validation import ui_probe
from besser.spec_driven_agent.validation.docker_context import compose_build_contexts, dockerfile_copy_issues
from besser.spec_driven_agent.validation.issues import (
    ValidationIssue, _classify_issue, could_not_run, hidden_families,
)
from besser.spec_driven_agent.validation.user_wording import user_sentence
from tests.spec_driven_agent.test_phase3_toolchain import _build_orchestrator

HAVE_BROWSER = ui_probe.find_browser() is not None and shutil.which("node") is not None
needs_browser = pytest.mark.skipif(not HAVE_BROWSER, reason="needs Node.js and a Chromium-family browser")

_PACKAGE_JSON = {
    "scripts": {"dev": "vite", "build": "vite build"},
    "dependencies": {"react": "^18.3.1", "react-dom": "^18.3.1", "react-router-dom": "^6.26.2"},
    "devDependencies": {"vite": "^5.4.8", "@vitejs/plugin-react": "^4.3.1"},
    "type": "module",
}

# b03-a7's vite.config.js, cut to two keys: string shorthand, a key per entity route.
RELATIVE_PROXY = """import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/note': 'http://localhost:8000',
      '/statistics': 'http://localhost:8000',
    }
  }
})
"""

# b04-a3's vite.config.js: one /api prefix that the dev server removes.
API_PREFIX_PROXY = """import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev server proxies /api/* to the FastAPI backend on :8000.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://localhost:8000",
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\\/api/, ""),
      },
    },
  },
});
"""

# A FastAPI app the backend discovery and the scaffold both recognise.
_MAIN_API = '''from fastapi import FastAPI

app = FastAPI(title="Notes API")


@app.get("/")
def root():
    return {"name": "Notes API"}


@app.get("/note/")
def notes():
    return [{"id": 1, "text": "first note on file"}]


@app.get("/statistics")
def statistics():
    return {"notes": 1}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
'''

# A built single-page app: "/" loads the statistics, the "/notes" screen lists the notes from
# "/note/" (the screen's route and the API path share a prefix, as on b03).
_BUNDLE = """const BASE = %s;
const root = document.getElementById("root");
const route = location.pathname.replace(/\\/+$/, "") || "/";
const show = (text) => { const p = document.createElement("p"); p.textContent = text; root.append(p); };
const load = (path, then) => fetch(BASE + path).then((r) => r.json()).then(then)
  .catch((error) => show("could not load " + path + ": " + error.message));
if (route === "/") { show("Home"); load("/statistics", (s) => show("notes: " + s.notes)); }
else if (route === "/notes") { show("Notes"); load("/note/", (rows) => rows.forEach((row) => show(row.text))); }
"""


def _app(root, *, vite_config: str | None = RELATIVE_PROXY, base: str = "''", dockerfile: str | None = None):
    """The flat backend/ + frontend/ app of a class-diagram run, its frontend already built."""
    backend = root / "backend"
    backend.mkdir(parents=True)
    (backend / "main_api.py").write_text(_MAIN_API, encoding="utf-8")
    (backend / "sql_alchemy.py").write_text('"""Marker the backend discovery looks for."""\n', encoding="utf-8")
    (backend / "requirements.txt").write_text("fastapi\nuvicorn\n", encoding="utf-8")
    frontend = root / "frontend"
    (frontend / "src").mkdir(parents=True)
    (frontend / "dist" / "assets").mkdir(parents=True)
    (frontend / "package.json").write_text(json.dumps(_PACKAGE_JSON), encoding="utf-8")
    if vite_config is not None:
        (frontend / "vite.config.js").write_text(vite_config, encoding="utf-8")
    (frontend / "src" / "App.jsx").write_text(
        "import { BrowserRouter, Routes, Route } from 'react-router-dom';\n"
        "import Home from './pages/Home';\nimport NoteList from './pages/NoteList';\n"
        "export default () => (<BrowserRouter><Routes>"
        "<Route path=\"/\" element={<Home />} /><Route path=\"/notes\" element={<NoteList />} />"
        "</Routes></BrowserRouter>);\n", encoding="utf-8")
    (frontend / "src" / "pages").mkdir()
    for page in ("Home", "NoteList"):
        (frontend / "src" / "pages" / f"{page}.jsx").write_text(f"export default function {page}() {{}}\n",
                                                                encoding="utf-8")
    (frontend / "dist" / "index.html").write_text(
        '<!doctype html><html><head><script type="module" src="/assets/app.js"></script></head>'
        '<body><div id="root"></div></body></html>', encoding="utf-8")
    (frontend / "dist" / "assets" / "app.js").write_text(_BUNDLE % base, encoding="utf-8")
    if dockerfile is not None:
        (frontend / "Dockerfile").write_text(dockerfile, encoding="utf-8")
    return frontend


def _legacy_dockerfile() -> str:
    return scaffold_repair._LEGACY_FRONTEND_DOCKERFILE_TEMPLATE.format(out_dir="dist")


# ------------------------------------------------------------------ the scaffold


def test_a_relative_base_app_is_served_by_nginx_that_forwards_its_dev_proxy_paths(tmp_path):
    frontend = _app(tmp_path)
    ensure_frontend_scaffold(str(tmp_path))

    dockerfile = (frontend / "Dockerfile").read_text(encoding="utf-8")
    assert "serve" not in dockerfile.split("FROM nginx")[-1]
    assert "COPY nginx.conf /etc/nginx/conf.d/default.conf" in dockerfile
    assert "COPY --from=build /app/dist /usr/share/nginx/html" in dockerfile
    conf = (frontend / "nginx.conf").read_text(encoding="utf-8")
    assert conf.startswith(NGINX_MARKER + "\n")
    # The path itself and everything below it, never a string prefix: /note is not /notes.
    for location in ("location = /note {", "location /note/ {", "location = /statistics {",
                     "location /statistics/ {"):
        assert location in conf
    assert "location /note {" not in conf
    assert conf.count("proxy_pass http://backend:8000;") == 4
    assert "proxy_set_header Host $http_host;" in conf
    assert "try_files $uri /index.html;" in conf
    # Unchanged: the compose file's backend service is what nginx forwards to.
    compose = (tmp_path / "docker-compose.yml").read_text(encoding="utf-8")
    assert "backend:\n" in compose and "depends_on:\n      - backend" in compose
    # The Dockerfile coherence check (a blocker for a missing COPY source) accepts the two-stage image.
    contexts = compose_build_contexts(str(tmp_path))
    assert dockerfile_copy_issues(str(tmp_path), str(frontend / "Dockerfile"), dockerfile, contexts) == []


def test_an_api_prefix_the_dev_proxy_removes_is_removed_by_nginx_too(tmp_path):
    frontend = _app(tmp_path, vite_config=API_PREFIX_PROXY, base='"/api"')
    ensure_frontend_scaffold(str(tmp_path))
    conf = (frontend / "nginx.conf").read_text(encoding="utf-8")
    # proxy_pass with a URI replaces the matched part: /api/note/ -> /note/.
    assert "location = /api {\n        proxy_pass http://backend:8000/;" in conf
    assert "location /api/ {\n        proxy_pass http://backend:8000/;" in conf


def test_an_absolute_base_app_gets_no_forwarding_and_keeps_vite_api_url(tmp_path):
    frontend = _app(tmp_path, vite_config=None, base="'http://localhost:8000'")
    (frontend / "src" / "api.js").write_text("const BASE_URL = 'http://localhost:8000';\n", encoding="utf-8")
    ensure_frontend_scaffold(str(tmp_path))
    assert "proxy_pass" not in (frontend / "nginx.conf").read_text(encoding="utf-8")
    assert "import.meta.env.VITE_API_URL" in (frontend / "src" / "api.js").read_text(encoding="utf-8")
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "The web app reads the API address from `VITE_API_URL`" in readme
    # The image is built without an address, so the check's own build calls what the delivered app calls.
    assert "        VITE_API_URL:\n" in (tmp_path / "docker-compose.yml").read_text(encoding="utf-8")
    assert delivered_api_routes(str(tmp_path), str(frontend)).known


def test_the_readme_of_a_proxied_app_does_not_claim_it_reads_vite_api_url(tmp_path):
    _app(tmp_path)
    ensure_frontend_scaffold(str(tmp_path))
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "reads the API address from `VITE_API_URL`" not in readme
    assert "The web app calls the API on its own address (`/note`, `/statistics`)" in readme
    assert "`frontend/nginx.conf`" in readme and "`frontend/vite.config.js`" in readme


def test_an_unchanged_serve_dockerfile_of_an_earlier_run_is_replaced(tmp_path):
    """A modify run on b02/b03/b04 brings the old image along; ``_ensure_deployment_files`` keeps
    any existing Docker file, so without this the delivered app stays broken."""
    frontend = _app(tmp_path, dockerfile=_legacy_dockerfile())
    (tmp_path / "docker-compose.yml").write_text(
        scaffold_repair._COMPOSE_TEMPLATE.format(backend="backend", frontend="frontend"), encoding="utf-8")
    repairs = ensure_frontend_scaffold(str(tmp_path))
    assert "frontend/Dockerfile (serves the build with nginx)" in repairs
    assert "frontend/nginx.conf (forwards /note, /statistics to the backend)" in repairs
    assert "FROM nginx" in (frontend / "Dockerfile").read_text(encoding="utf-8")
    assert ensure_frontend_scaffold(str(tmp_path)) == []


def test_an_old_serve_dockerfile_is_kept_when_the_compose_file_was_changed(tmp_path):
    """nginx does not start when the ``backend`` it forwards to does not resolve: with a compose
    file of the user's, the old image stays, and the check reads it as the static server it is."""
    frontend = _app(tmp_path, dockerfile=_legacy_dockerfile())
    compose = scaffold_repair._COMPOSE_TEMPLATE.format(backend="backend", frontend="frontend")
    (tmp_path / "docker-compose.yml").write_text(compose.replace("  backend:\n", "  api:\n", 1), encoding="utf-8")
    delivered = delivered_api_routes(str(tmp_path), str(frontend))
    assert delivered.known and delivered.locations == [] and delivered.source == "frontend/Dockerfile"
    ensure_frontend_scaffold(str(tmp_path))
    assert (frontend / "Dockerfile").read_text(encoding="utf-8") == _legacy_dockerfile()
    assert not (frontend / "nginx.conf").exists()


def test_a_changed_dockerfile_and_a_user_nginx_conf_are_kept(tmp_path):
    custom = _legacy_dockerfile().replace("EXPOSE 3000", "EXPOSE 3001")
    frontend = _app(tmp_path, dockerfile=custom)
    ensure_frontend_scaffold(str(tmp_path))
    assert (frontend / "Dockerfile").read_text(encoding="utf-8") == custom
    assert not (frontend / "nginx.conf").exists()

    other = tmp_path / "other"
    frontend = _app(other)
    ensure_frontend_scaffold(str(other))
    mine = (frontend / "nginx.conf").read_text(encoding="utf-8").replace(NGINX_MARKER + "\n", "")
    (frontend / "nginx.conf").write_text(mine, encoding="utf-8")
    (frontend / "vite.config.js").write_text(RELATIVE_PROXY.replace("'/note'", "'/memo'"), encoding="utf-8")
    ensure_frontend_scaffold(str(other))
    assert (frontend / "nginx.conf").read_text(encoding="utf-8") == mine


def test_besser_nginx_conf_follows_the_vite_config(tmp_path):
    frontend = _app(tmp_path)
    ensure_frontend_scaffold(str(tmp_path))
    (frontend / "vite.config.js").write_text(RELATIVE_PROXY.replace("'/note'", "'/memo'"), encoding="utf-8")
    # The README names the forwarded paths too.
    assert ensure_frontend_scaffold(str(tmp_path)) == [
        "frontend/nginx.conf (forwards /memo, /statistics to the backend)", "README.md"]
    assert "location /memo/ {" in (frontend / "nginx.conf").read_text(encoding="utf-8")


def test_proxy_entries_nginx_cannot_forward_the_same_way_are_skipped_not_guessed(tmp_path):
    frontend = _app(tmp_path, vite_config="""export default {
  server: {
    proxy: {
      '^/fallback/.*': { target: 'http://localhost:8000', rewrite: (p) => p.replace(/^\\/fallback/, '') },
      '/v1': { target: 'http://localhost:8000', rewrite: (p) => p.replace(/^\\/v1/, '/v2') },
      '/weather': 'https://api.example.com',
      // a comment between entries
      '/note': { target: 'http://127.0.0.1:8000', // FastAPI's port
                 changeOrigin: true }, // the API's notes
    },
  },
};
""")
    delivered = delivered_api_routes(str(tmp_path), str(frontend))
    assert delivered.known and delivered.besser
    assert [location["path"] for location in delivered.locations] == ["/note", "/note/"]
    assert delivered.skipped == [
        "'^/fallback/.*' (a RegExp key)", "'/v1' (its rewrite is not one that removes the key)",
        "'/weather' (its target https://api.example.com is not the local backend)"]


def test_the_check_forecasts_the_delivery_before_the_sweep_writes_it(tmp_path):
    """Phase 2's validate_app runs before the sweep writes the Dockerfile: it must see the same server."""
    frontend = _app(tmp_path)
    before = delivered_api_routes(str(tmp_path), str(frontend))
    ensure_frontend_scaffold(str(tmp_path))
    after = delivered_api_routes(str(tmp_path), str(frontend))
    assert before.locations == after.locations and before.known and after.known
    # The written nginx.conf, read back as nginx reads it, says the same.
    assert scaffold_repair._nginx_locations((frontend / "nginx.conf").read_text(encoding="utf-8")) == after.locations


def test_an_authors_own_server_is_read_from_its_dockerfile(tmp_path):
    frontend = _app(tmp_path, dockerfile='FROM node:22-alpine\nRUN npm i -g serve\nCMD ["serve", "-s", "dist"]\n')
    delivered = delivered_api_routes(str(tmp_path), str(frontend))
    assert delivered.known and delivered.locations == [] and delivered.source == "frontend/Dockerfile"
    (frontend / "Dockerfile").write_text(
        "FROM nginx:alpine\nCOPY deploy/site.conf /etc/nginx/conf.d/default.conf\nCOPY dist /usr/share/nginx/html\n",
        encoding="utf-8")
    (frontend / "deploy").mkdir()
    (frontend / "deploy" / "site.conf").write_text(
        "server {\n  listen 80;\n  location /v1/ { proxy_pass http://api:9000/; }\n"
        "  location / { try_files $uri /index.html; }\n}\n",
        encoding="utf-8")
    delivered = delivered_api_routes(str(tmp_path), str(frontend))
    assert delivered.known and not delivered.besser and delivered.source == "frontend/deploy/site.conf"
    assert delivered.locations == [{"path": "/v1/", "exact": False, "uri": "/"}]
    # A regex location that forwards is not read, so the whole config is unknown (review S4).
    site = frontend / "deploy" / "site.conf"
    site.write_text(site.read_text(encoding="utf-8").replace(
        "  location / ", "  location ~ ^/regex { proxy_pass http://api:9000; }\n  location / "), encoding="utf-8")
    assert not delivered_api_routes(str(tmp_path), str(frontend)).known
    # A server it cannot read: the check keeps answering from the backend, as before.
    (frontend / "Dockerfile").write_text('FROM node:22\nCMD ["node", "server.js"]\n', encoding="utf-8")
    assert not delivered_api_routes(str(tmp_path), str(frontend)).known


def test_the_web_app_generators_image_is_a_static_server_left_alone(tmp_path):
    """generate_web_app's frontend reads VITE_API_URL and is served with ``serve -s build``: unaffected."""
    templates = os.path.join(os.path.dirname(scaffold_repair.__file__), "..", "..", "generators", "web_app", "templates")
    with open(os.path.join(templates, "frontend.Dockerfile.j2"), encoding="utf-8") as template:
        dockerfile = template.read()
    frontend = _app(tmp_path, vite_config=None, dockerfile=dockerfile)
    delivered = delivered_api_routes(str(tmp_path), str(frontend))
    assert delivered.known and delivered.locations == [] and not delivered.besser
    ensure_frontend_scaffold(str(tmp_path))
    assert (frontend / "Dockerfile").read_text(encoding="utf-8") == dockerfile
    assert not (frontend / "nginx.conf").exists()


# ------------------------------------------------------------------ the screen check


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _check(root, monkeypatch, port: int | None = None) -> list[str]:
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    port = port or _free_port()
    monkeypatch.setattr(ui_probe, "_bundle_backend_ports", lambda site: [port])
    report = ui_probe.collect_screen_report(str(root), ["frontend"], timeout=120)
    assert [screen["route"] for screen in report["screens"]] == ["/", "/notes"], report
    return report["issues"]


def _delivery_issues(issues: list[str]) -> list[str]:
    return [issue for issue in issues if "index.html" in issue or "server.proxy" in issue or " answered " in issue]


@needs_browser
def test_a_relative_api_app_its_delivered_server_breaks_is_a_blocker(tmp_path, monkeypatch):
    """b03's case: relative calls, served as plain files. Before the fix the check passed it."""
    _app(tmp_path, dockerfile='FROM node:22-alpine\nCOPY dist dist\nRUN npm i -g serve\nCMD ["serve", "-s", "dist"]\n')
    issues = _delivery_issues(_check(tmp_path, monkeypatch))
    assert issues == [
        "screen warning: [frontend] route / (frontend/src/pages/Home.jsx): GET /statistics got the web app's "
        "index.html, not the API: frontend/Dockerfile forwards no route there to the backend",
        "screen warning: [frontend] route /notes (frontend/src/pages/NoteList.jsx): GET /note/ got the web app's "
        "index.html, not the API: frontend/Dockerfile forwards no route there to the backend",
        "screen api route: [frontend] no data request of the 2 opened screen(s) reached the backend: "
        "GET /statistics, GET /note/ got the web app's index.html, because frontend/Dockerfile forwards none of "
        "these paths to the backend, so once deployed no screen gets data. Make frontend/Dockerfile forward them "
        "to the backend, or read the API address from import.meta.env.VITE_API_URL.",
    ]
    assert _classify_issue(issues[-1]).severity == "blocker"
    assert _classify_issue(issues[0]).severity == "warning"
    assert user_sentence(issues[-1]) == "The app's screens get no data: their requests do not reach its backend."


@needs_browser
def test_a_relative_api_app_served_as_besser_delivers_it_passes(tmp_path, monkeypatch):
    """The same app with BESSER's image (forecast before the sweep writes it): /note is forwarded, the
    /notes screen is not, and the note reaches the page."""
    _app(tmp_path)
    assert _delivery_issues(_check(tmp_path, monkeypatch)) == []


@needs_browser
def test_an_api_prefix_app_passes_once_served_as_delivered(tmp_path, monkeypatch):
    """b04's case: ``/api`` that the dev proxy removes. Before the fix every call answered 404."""
    _app(tmp_path, vite_config=API_PREFIX_PROXY, base='"/api"')
    ensure_frontend_scaffold(str(tmp_path))
    assert _delivery_issues(_check(tmp_path, monkeypatch)) == []


@needs_browser
def test_a_path_missing_from_the_dev_proxy_is_a_warning_while_others_reach_the_backend(tmp_path, monkeypatch):
    _app(tmp_path, vite_config=RELATIVE_PROXY.replace("      '/statistics': 'http://localhost:8000',\n", ""))
    issues = _delivery_issues(_check(tmp_path, monkeypatch))
    assert len(issues) == 1 and issues[0].startswith(
        "screen warning: [frontend] route / (frontend/src/pages/Home.jsx): GET /statistics got the web app's "
        "index.html, not the API: frontend/nginx.conf (written from server.proxy in frontend/vite.config.js)")


@needs_browser
def test_an_absolute_api_app_like_generate_web_app_gets_no_new_finding(tmp_path, monkeypatch):
    port = _free_port()
    _app(tmp_path, vite_config=None, base=f"'http://localhost:{port}'",
         dockerfile='FROM node:20-alpine\nRUN npm install -g serve\nCMD ["serve", "-s", "build", "-l", "3000"]\n')
    assert _delivery_issues(_check(tmp_path, monkeypatch, port)) == []


# ------------------------------------------- review of 2026-12-10: no false blocker (S4, S5)
#
# The independent review of 8fe2c8f78 (reports/night-2026-12-09/review-night.md S4, repro-f6/b and
# c) found ``delivered_api_routes`` answering ``known=True, locations=[]`` for author nginx configs
# that do forward the API: a regex location, ``proxy_pass $var``, an ``if`` in the location, an
# envsubst template, a copied conf folder, and ``COPY frontend/nginx.conf`` from a compose build at
# the repository root (read as ``frontend/frontend/nginx.conf``). The screen check then served every
# data call index.html and raised the ``screen api route:`` blocker on apps whose image works. A
# config the check cannot fully read is now an unknown delivery (one ``not checked:`` warning).

_AUTHOR_NGINX_IMAGE = ("FROM node:22-alpine AS build\nWORKDIR /app\nCOPY {ctx}package*.json ./\nRUN npm ci\n"
                       "COPY {ctx}. .\nRUN npm run build\nFROM nginx:alpine\n"
                       "COPY --from=build /app/dist /usr/share/nginx/html\n{copy}\n")
_PLAIN_CONF = ("server {\n  listen 80;\n  location /api/ {\n    proxy_pass http://backend:8000/;\n  }\n"
               "  location / { try_files $uri /index.html; }\n}\n")
_ROOT_CONTEXT_COMPOSE = ("services:\n  frontend:\n    build:\n      context: .\n"
                         "      dockerfile: frontend/Dockerfile\n")

_UNREADABLE_AUTHOR_CONFIGS = {
    "regex location": ("COPY nginx.conf /etc/nginx/conf.d/default.conf", {"nginx.conf": (
        "server { listen 80;\n location ~ ^/api/ { rewrite ^/api/(.*)$ /$1 break; proxy_pass http://backend:8000; }\n"
        " location / { try_files $uri /index.html; } }\n")}),
    "if inside the location": ("COPY nginx.conf /etc/nginx/conf.d/default.conf", {"nginx.conf": (
        "server { listen 80;\n location /api/ {\n  if ($request_method = OPTIONS) { return 204; }\n"
        "  proxy_pass http://backend:8000/;\n }\n}\n")}),
    "proxy_pass to a variable": ("COPY nginx.conf /etc/nginx/conf.d/default.conf", {"nginx.conf": (
        "server { listen 80;\n set $api http://backend:8000;\n location /api/ { proxy_pass $api; }\n}\n")}),
    "named location": ("COPY nginx.conf /etc/nginx/conf.d/default.conf", {"nginx.conf": (
        "server { listen 80;\n location / { try_files $uri $uri/ @api; }\n"
        " location @api { proxy_pass http://backend:8000; }\n}\n")}),
    "envsubst template": ("COPY default.conf.template /etc/nginx/templates/default.conf.template", {
        "default.conf.template": "server { listen 80;\n location /api/ { proxy_pass ${API_URL}/; }\n}\n"}),
    "conf folder": ("COPY nginx/ /etc/nginx/conf.d/", {"nginx/default.conf": _PLAIN_CONF}),
    "source outside the context": ("COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf",
                                   {"nginx.conf": _PLAIN_CONF}),
    "conf from a build stage": ("COPY nginx.conf /etc/nginx/conf.d/default.conf\n"
                                "COPY --from=build /app/api.conf /etc/nginx/conf.d/api.conf",
                                {"nginx.conf": _PLAIN_CONF.replace("/api/", "/v1/")}),
    "rewrite before the proxy": ("COPY nginx.conf /etc/nginx/conf.d/default.conf", {"nginx.conf": (
        "server { listen 80;\n location /api/ { rewrite ^/api/(.*)$ /$1 break; proxy_pass http://backend:8000; }\n}\n")}),
}


def _author_nginx_app(root, copy: str, files: dict, ctx: str = ""):
    frontend = _app(root, vite_config=None, base='"/api"', dockerfile=_AUTHOR_NGINX_IMAGE.format(ctx=ctx, copy=copy))
    for rel, text in files.items():
        (frontend / rel).parent.mkdir(parents=True, exist_ok=True)
        (frontend / rel).write_text(text, encoding="utf-8")
    return frontend


@pytest.mark.parametrize("shape", sorted(_UNREADABLE_AUTHOR_CONFIGS))
def test_an_author_nginx_config_the_check_cannot_fully_read_is_an_unknown_delivery(tmp_path, shape):
    copy, files = _UNREADABLE_AUTHOR_CONFIGS[shape]
    frontend = _author_nginx_app(tmp_path, copy, files)
    delivered = delivered_api_routes(str(tmp_path), str(frontend))
    assert not delivered.known, delivered
    assert delivered.why  # the not-checked warning says why


def test_a_marker_free_nginx_conf_in_besser_image_is_read_the_same_way(tmp_path):
    """The user took over BESSER's nginx.conf and wrote a regex location: unknown, not 'nothing forwarded'."""
    frontend = _app(tmp_path, vite_config=None, base='"/api"')
    ensure_frontend_scaffold(str(tmp_path))
    (frontend / "nginx.conf").write_text(_UNREADABLE_AUTHOR_CONFIGS["regex location"][1]["nginx.conf"],
                                         encoding="utf-8")
    assert not delivered_api_routes(str(tmp_path), str(frontend)).known


def test_copy_sources_are_read_from_the_compose_build_context(tmp_path):
    """compose builds frontend/Dockerfile from the repository root: COPY frontend/nginx.conf is that file."""
    frontend = _author_nginx_app(tmp_path, "COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf",
                                 {"nginx.conf": _PLAIN_CONF}, ctx="frontend/")
    (tmp_path / "docker-compose.yml").write_text(_ROOT_CONTEXT_COMPOSE, encoding="utf-8")
    delivered = delivered_api_routes(str(tmp_path), str(frontend))
    assert delivered.known and delivered.source == "frontend/nginx.conf"
    assert delivered.locations == [{"path": "/api/", "exact": False, "uri": "/"}]


def test_a_fully_read_author_nginx_config_stays_known(tmp_path):
    """Calibration: the plain config the check does read, with comments and a harmless include."""
    conf = "# the API\n" + _PLAIN_CONF.replace("listen 80;", "listen 80;\n  include /etc/nginx/mime.types;")
    frontend = _author_nginx_app(tmp_path, "COPY nginx.conf /etc/nginx/conf.d/default.conf", {"nginx.conf": conf})
    delivered = delivered_api_routes(str(tmp_path), str(frontend))
    assert delivered.known and delivered.why == ""
    assert delivered.locations == [{"path": "/api/", "exact": False, "uri": "/"}]


# repro-f6/d: the app reads VITE_API_URL with an empty fallback and has no server.proxy. The check's
# build had no VITE_API_URL, so it calls its own address; BESSER's compose passes
# VITE_API_URL=http://localhost:8000 to the image build, so the delivered app calls the API directly.
_API_URL_EMPTY_FALLBACK = "export const API = import.meta.env.VITE_API_URL || '';\n"


def test_an_app_whose_image_build_gets_vite_api_url_is_not_judged_on_a_build_without_it(tmp_path):
    frontend = _app(tmp_path, vite_config=None)
    (frontend / "src" / "api.js").write_text(_API_URL_EMPTY_FALLBACK, encoding="utf-8")
    delivered = delivered_api_routes(str(tmp_path), str(frontend))  # BESSER's deployment, still to be written
    assert not delivered.known and "VITE_API_URL" in delivered.why
    ensure_frontend_scaffold(str(tmp_path))
    delivered = delivered_api_routes(str(tmp_path), str(frontend))
    assert not delivered.known and "the compose file passes" in delivered.why


def test_vite_api_url_counts_only_when_the_image_build_gets_it(tmp_path):
    """b03-legacy (an author-owned serve -s image whose source never reads VITE_API_URL) stays a known
    static server; so does an app that reads it when only the container's runtime environment sets it."""
    legacy = _legacy_dockerfile().replace("FROM node", "# my own\nFROM node", 1)
    frontend = _app(tmp_path, dockerfile=legacy)
    (tmp_path / "docker-compose.yml").write_text(
        scaffold_repair._COMPOSE_TEMPLATE.format(backend="backend", frontend="frontend"), encoding="utf-8")
    assert delivered_api_routes(str(tmp_path), str(frontend)).known

    other = tmp_path / "other"
    frontend = _app(other, dockerfile='FROM node:22-alpine\nRUN npm i -g serve\nCMD ["serve", "-s", "dist"]\n')
    (frontend / "src" / "api.js").write_text(_API_URL_EMPTY_FALLBACK, encoding="utf-8")
    (other / "docker-compose.yml").write_text(
        "services:\n  frontend:\n    build: ./frontend\n    environment:\n      VITE_API_URL: http://localhost:8000\n",
        encoding="utf-8")
    assert delivered_api_routes(str(other), str(frontend)).known


def test_the_readme_states_the_fallback_the_code_has(tmp_path):
    frontend = _app(tmp_path, vite_config=None)
    (frontend / "src" / "api.js").write_text(_API_URL_EMPTY_FALLBACK, encoding="utf-8")
    ensure_frontend_scaffold(str(tmp_path))
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "falls back to\n`http://localhost:8000`" not in readme
    assert "The web app reads the API address from `VITE_API_URL`" in readme


@needs_browser
@pytest.mark.parametrize("shape", ["regex location", "root build context"])
def test_an_author_nginx_that_forwards_the_api_gets_no_blocker(tmp_path, monkeypatch, shape):
    """repro-f6/c: before the fix both raised ``screen api route:`` on a working image."""
    if shape == "regex location":
        _author_nginx_app(tmp_path, *_UNREADABLE_AUTHOR_CONFIGS["regex location"])
    else:
        _author_nginx_app(tmp_path, "COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf",
                          {"nginx.conf": _PLAIN_CONF}, ctx="frontend/")
        (tmp_path / "docker-compose.yml").write_text(_ROOT_CONTEXT_COMPOSE, encoding="utf-8")
    issues = _check(tmp_path, monkeypatch)
    assert not [issue for issue in issues if issue.startswith(ui_probe.API_ROUTE_PREFIX)], issues
    assert not [issue for issue in issues if "index.html" in issue], issues


@needs_browser
def test_an_app_reading_vite_api_url_with_an_empty_fallback_gets_no_blocker(tmp_path, monkeypatch):
    """repro-f6/d: the delivered image calls http://localhost:8000; the check's build called its own address."""
    frontend = _app(tmp_path, vite_config=None)
    (frontend / "src" / "api.js").write_text(_API_URL_EMPTY_FALLBACK, encoding="utf-8")
    issues = _check(tmp_path, monkeypatch)
    assert not [issue for issue in issues if issue.startswith(ui_probe.API_ROUTE_PREFIX)], issues
    assert any("not checked:" in issue and "VITE_API_URL" in issue for issue in issues), issues


# S5 (repro-f6/a): server.proxy keys went into nginx ``location`` lines verbatim. A key with a space
# gives an invalid config, one with ``;}`` injects directives, ``$host`` is read as a variable.
def test_proxy_keys_that_are_not_plain_paths_are_skipped_not_written_into_nginx(tmp_path):
    frontend = _app(tmp_path, vite_config="""export default {
  server: {
    proxy: {
      '/my api': 'http://localhost:8000',
      '/x;} location / { return 200 "pwn"; } location /y': 'http://localhost:8000',
      '/a$host': 'http://localhost:8000',
      '/note': 'http://localhost:8000',
      '/v1.2/items_x~y-z': 'http://localhost:8000',
    },
  },
};
""")
    rules, skipped = scaffold_repair._vite_proxy_rules(str(frontend))
    assert [rule[0] for rule in rules] == ["/note", "/v1.2/items_x~y-z"]
    assert [entry.split("' (")[0] for entry in skipped] == [
        "'/my api", "'/x;} location / { return 200 \"pwn\"; } location /y", "'/a$host"]
    ensure_frontend_scaffold(str(tmp_path))
    conf = (frontend / "nginx.conf").read_text(encoding="utf-8")
    assert "pwn" not in conf and "$host" not in conf and "my api" not in conf
    assert "location /note/ {" in conf


# Follow-up from the same review (repro-f6/a): the proxy reader took the first ``proxy: {`` of the
# file, a commented-out one or ``preview.proxy`` included; WebSocket entries got no Upgrade headers;
# nginx's default 1 MB body limit answered larger uploads 413, which ``npm run dev`` never does.
def test_only_server_proxy_is_read_and_comments_are_not(tmp_path):
    frontend = _app(tmp_path, vite_config="""export default defineConfig({
  // proxy: { '/old': 'http://localhost:8000' },
  /* server: { proxy: { '/older': 'http://localhost:8000' } }, */
  preview: { proxy: { '/preview': 'http://localhost:8000' } },
  server: { port: 5173, proxy: { '/api': 'http://localhost:8000' } },
})
""")
    rules, skipped = scaffold_repair._vite_proxy_rules(str(frontend))
    assert [rule[0] for rule in rules] == ["/api"] and skipped == []


def test_a_server_proxy_the_check_cannot_read_is_named_not_ignored(tmp_path):
    frontend = _app(tmp_path, vite_config="""const proxy = { '/api': 'http://localhost:8000' };
export default defineConfig({ server: { proxy } })
""")
    rules, skipped = scaffold_repair._vite_proxy_rules(str(frontend))
    assert rules == [] and skipped == ["server.proxy (not an object literal)"]


def test_websocket_entries_get_upgrade_headers_and_uploads_are_not_capped_at_1mb(tmp_path):
    frontend = _app(tmp_path, vite_config="""export default defineConfig({ server: { proxy: {
  '/note': 'http://localhost:8000',
  '/events': { target: 'http://localhost:8000', ws: true },
} } })
""")
    ensure_frontend_scaffold(str(tmp_path))
    conf = (frontend / "nginx.conf").read_text(encoding="utf-8")
    events = conf[conf.index("location /events/ {"):]
    events = events[:events.index("}")]
    assert "proxy_http_version 1.1;" in events and "proxy_set_header Upgrade $http_upgrade;" in events
    assert 'proxy_set_header Connection "upgrade";' in events
    note = conf[conf.index("location /note/ {"):]
    assert "Upgrade" not in note[:note.index("}")]
    assert "client_max_body_size 25m;" in conf
    # The check reads the written file back the same way.
    assert scaffold_repair._nginx_unread(conf) == ""
    assert scaffold_repair._nginx_locations(conf) == delivered_api_routes(str(tmp_path), str(frontend)).locations


# ------------------------------------------- the screens ask a private address for the app's own routes
#
# An edit made every request go to a fixed private address in the code: no screen got data in a browser,
# and the run ended `completed` with two warnings about records. A public address never blocks: a hosted
# API by design, a third party whose path the backend has too and a wrong host look the same from here.

PRIVATE = "http://192.168.7.20:8000"
_DECLARED = ("GET /", "GET /statistics", "GET /note/", "POST /note/", "GET /note/{note_id}")


def _failed(url: str, method: str = "GET", kind: str = "XHR") -> dict:
    return {"method": method, "url": url, "type": kind, "error": "net::ERR_NAME_NOT_RESOLVED", "own": False,
            "unreachable": False}


def _opened(route: str, *requests: dict, **fields) -> dict:
    return {"route": route, "rendered": True, "idle": True, "ms": 400, "routed": 0, "requests": list(requests), **fields}


def _asking(host: str) -> list[dict]:
    return [_opened("/", _failed(f"{host}/statistics")), _opened("/notes", _failed(f"{host}/note/?page=1"))]


def _observed(root, monkeypatch, screens, *, client: str = "", env: str = "", status: str = "up", routes=_DECLARED,
              **fields) -> list[str]:
    """The blockers of the check for what its driver reports."""
    frontend = _app(root, vite_config=None, base="'http://localhost:8000'")
    (frontend / "src" / "api.ts").write_text(client, encoding="utf-8")
    if env:
        (frontend / ".env.production").write_text(env, encoding="utf-8")
    report = {"backend": {"status": status, "seeded": {}, "routes": list(routes)}, "screens": screens, **fields}
    monkeypatch.setattr(ui_probe, "find_browser", lambda: "/usr/bin/chromium")
    monkeypatch.setattr(ui_probe, "_seed", lambda *args: ({}, {}))
    monkeypatch.setattr(ui_probe, "_run_driver", lambda config, **kwargs: report)
    return _blockers(ui_probe.collect_screen_report(str(root), ["frontend"])["issues"])


def _blockers(issues: list[str]) -> list[str]:
    return [issue for issue in issues if _classify_issue(issue).severity == "blocker"]


def test_screens_that_all_ask_a_private_address_are_a_blocker(tmp_path, monkeypatch):
    """Whatever the code falls back to: what the screens did decides, not how the source reads."""
    third_party = _failed("https://stats.example.org/collect", "POST")
    [finding] = _observed(tmp_path, monkeypatch, [*_asking(PRIVATE), _opened("/about", third_party)])
    assert finding == (
        "screen api route: [frontend] no data request of the 3 opened screen(s) reached the backend: they asked "
        f"{PRIVATE} for GET /statistics, GET /note/, routes of the app's own backend. That address exists only on "
        "some networks, so in any other browser no screen gets data. Make every request use "
        "import.meta.env.VITE_API_URL || `http://${window.location.hostname}:8000` (the host the page was opened on: "
        "on a phone, localhost is the phone) unless the user has set another address in the app. "
        f"If the request asks for {PRIVATE} by default, keep it, but as VITE_API_URL of the build (.env.production), "
        "not in the code.")
    assert user_sentence(finding) == "The app's screens get no data: their requests do not reach its backend."


@pytest.mark.parametrize("host, blocked", [
    ("http://10.1.2.3", True), ("http://169.254.10.2:8000", True), ("http://[fd00::5]:8000", True),
    ("http://backend:8000", True), ("http://server.local:8000", True),
    ("https://api.example.org", False), ("http://8.8.8.8", False), ("http://localhost:9321", False),
    ("http://api.localhost:8000", False), ("http://[::1]:8000", False), ("http://0.0.0.0:8000", False)])
def test_only_an_address_no_public_service_can_have_blocks(tmp_path, monkeypatch, host, blocked):
    # A client for its own backend that the app may or may not use says nothing of where the screens' data comes from.
    client = "" if blocked else 'export const API = import.meta.env.VITE_API_URL || "http://localhost:8000";\n'
    assert len(_observed(tmp_path, monkeypatch, _asking(host), client=client)) == blocked


_WORKS_OR_UNKNOWN = {
    "a screen reaches the backend": dict(screens=[*_asking(PRIVATE), _opened("/about", routed=1)]),
    "no data request": dict(screens=[_opened("/"), _opened("/notes")]),
    "another service on that network": dict(screens=[_opened(
        "/", _failed(f"{PRIVATE}/statistics"), _failed(f"{PRIVATE}/printer/jobs"))]),
    "a method the backend does not serve there": dict(screens=[_opened("/", _failed(f"{PRIVATE}/statistics", "DELETE"))]),
    "the address is the build's own setting": dict(env=f"VITE_API_URL={PRIVATE}\n"),
    "the backend did not start": dict(status="timeout"),
    "not every screen was opened": dict(unvisited=["/about"]),
    "the check was stopped": dict(stopped="the run was cancelled"),
}


@pytest.mark.parametrize("case", sorted(_WORKS_OR_UNKNOWN))
def test_an_app_that_works_or_was_not_seen_whole_gets_no_blocker(tmp_path, monkeypatch, case):
    given = dict(_WORKS_OR_UNKNOWN[case])
    assert _observed(tmp_path, monkeypatch, given.pop("screens", _asking(PRIVATE)), **given) == []


_BY_HOSTNAME = "location.hostname === 'localhost' ? '{own}' : 'https://api.example.org'"


@needs_browser
@pytest.mark.parametrize("base, blocked, reached", [
    ("'{private}'", 1, False), (_BY_HOSTNAME, 0, True), ("'http://api.localhost:{port}'", 0, True)],
    ids=["private", "by host name", "a name under localhost"])
def test_the_driver_sees_where_the_screens_requests_go(tmp_path, monkeypatch, base, blocked, reached):
    """Pages are opened at localhost, and every name under it is the app's own machine."""
    port = _free_port()
    # How this image serves the build is unknown, so the check sends its missing image to the backend.
    frontend = _app(tmp_path, vite_config=None, dockerfile='FROM node:22\nCMD ["node", "server.js"]\n',
                    base=base.format(private=PRIVATE, own=f"http://localhost:{port}", port=port))
    bundle = frontend / "dist" / "assets" / "app.js"
    bundle.write_text(bundle.read_text(encoding="utf-8") + "new Image().src = '/logo.png';\n", encoding="utf-8")
    reports = []
    run = ui_probe._run_driver
    monkeypatch.setattr(ui_probe, "_run_driver", lambda *args, **kwargs: reports.append(run(*args, **kwargs)) or reports[0])
    assert len(_blockers(_check(tmp_path, monkeypatch, port))) == blocked
    assert all(bool(screen["routed"]) == reached for screen in reports[0]["screens"])


@pytest.mark.parametrize("after", [
    "screens: not run (no time left in the run)",
    "frontend build [frontend]: src/App.jsx: Unexpected token",
    "screen warning: [frontend] not checked: the time limit stopped the check after 1 screen(s)",
    "screen warning: [frontend] not checked: the backend did not start for the screen check (timeout): "])
def test_an_attempt_that_leaves_the_screens_unchecked_did_not_repair_them(tmp_path, after):
    """Neither is an attempt that makes them checkable again reverted for what the check then sees."""
    finding = "screen api route: [frontend] no data request of the 2 opened screen(s) reached the backend"
    orchestrator = _build_orchestrator(tmp_path)
    before = [ValidationIssue("blocker", finding)]
    assert orchestrator._retired(before, [], after_issues=[_classify_issue(after)]) == []
    assert orchestrator._retired(before, [], after_issues=[]) == [finding]
    assert could_not_run(finding, hidden_families([after]))


def test_a_crash_shows_without_a_backend_so_its_repair_counts(tmp_path):
    crash = "screen crash: [frontend] every one of the 2 opened screen(s) threw an uncaught error"
    no_backend = "screen warning: [frontend] not checked: the backend did not start for the screen check (timeout): "
    assert not could_not_run(crash, hidden_families([no_backend]))
    assert _build_orchestrator(tmp_path)._retired(
        [ValidationIssue("blocker", crash)], [], after_issues=[_classify_issue(no_backend)]) == [crash]
