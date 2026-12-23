"""Repairs to the deterministic scaffold that need no model and no LLM.

Phase 1 always writes a correct ``requirements.txt`` and a Dockerfile that
matches what it generated. A weak Phase-2 model sometimes deletes the
requirements file while "cleaning up", or leaves a ``COPY package-lock.json``
behind after removing the lockfile - either of which fails the image build
for a reason that has nothing to do with the application. These functions put
that back deterministically.

They take a path and return a value, touch no run state, and are repair
rather than validation - which is why they sit beside ``import_repair.py``
rather than under ``validation/``.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re as _re
import shlex
from typing import NamedTuple

import yaml

from besser.spec_driven_agent.state.checkpoint import _SNAPSHOT_DIR
from besser.utilities.app_name import NEUTRAL_APP_NAME, is_default_name, readable_name
from besser.utilities.workspace_fs import open_plain, open_plain_write, walk_plain
from besser.spec_driven_agent.repair.dependency_pins import pin_known_incompatible
from besser.spec_driven_agent.validation.docker_context import compose_build_args, compose_build_contexts
from besser.spec_driven_agent.validation.frontend_resolution import import_specifiers


# The deterministic Phase-1 backend generator always writes a correct
# requirements.txt, but a weak Phase-2 model sometimes deletes it while
# customizing — leaving a Dockerfile that ``COPY requirements.txt``s a file that
# no longer exists (a hard build blocker the weak model then can't self-repair).
# Restore it deterministically instead of relying on the LLM fix loop.
_DEFAULT_BACKEND_REQUIREMENTS = (
    "fastapi>=0.103.0\n"
    "uvicorn>=0.15.0\n"
    "pydantic>=2.0.0\n"
    "typing-extensions>=4.6.0\n"
    "sqlalchemy>=2.0.0\n"
    "python-multipart>=0.0.6\n"
)

# import token -> pip requirement, for the few extras Phase 2 commonly adds
# (auth, http). Kept small and high-confidence; a baseline is better than a
# missing file that breaks the whole image build.
_IMPORT_TO_REQUIREMENT = {
    "jose": "python-jose[cryptography]>=3.3.0",
    "passlib": "passlib[bcrypt]>=1.7.4",
    "bcrypt": "bcrypt>=4.0.0",
    "jwt": "pyjwt>=2.8.0",
    "httpx": "httpx>=0.27.0",
    "requests": "requests>=2.31.0",
    "dotenv": "python-dotenv>=1.0.0",
    "aiofiles": "aiofiles>=23.0.0",
    "alembic": "alembic>=1.13.0",
}

def _is_dockerfile(fname: str) -> bool:
    """True for any Dockerfile naming convention, not just the bare name.

    Covers ``Dockerfile``, ``Dockerfile.frontend`` / ``.backend`` / ``.dev``
    (the common multi-service layout) and the ``frontend.Dockerfile`` spelling.
    """
    low = fname.lower()
    return (
        low == "dockerfile"
        or low.startswith("dockerfile.")
        or low.endswith(".dockerfile")
    )


def _strip_missing_lockfile_copy(content: str) -> str:
    """Remove package-lock.json from Dockerfile COPY lines.

    Handles the two shapes an LLM writes:

        COPY frontend/package.json frontend/package-lock.json ./
        COPY package-lock.json ./

    The first loses just the lockfile argument; the second has nothing left to
    copy, so the whole line goes.
    """
    out: list[str] = []
    for line in content.splitlines():
        if "package-lock.json" not in line or not line.lstrip().upper().startswith("COPY"):
            out.append(line)
            continue
        parts = line.split()
        kept = [p for p in parts if "package-lock.json" not in p]
        # COPY + at least one source + one destination is the minimum that still
        # copies something; below that the line only existed for the lockfile.
        if len(kept) >= 3:
            indent = line[: len(line) - len(line.lstrip())]
            out.append(indent + " ".join(kept))
        # else: drop the line entirely
    return "\n".join(out) + ("\n" if content.endswith("\n") else "")


def _project_has_npm_lockfile(output_dir: str) -> bool:
    """True when the project contains an npm lockfile anywhere.

    ``npm ci`` refuses to run without one, whatever directory the Dockerfile
    builds from.
    """
    for root, dirs, files in walk_plain(output_dir):
        dirs[:] = [d for d in dirs if d not in ("node_modules", ".git", _SNAPSHOT_DIR)]
        if "package-lock.json" in files or "npm-shrinkwrap.json" in files:
            return True
    return False


def _npm_lockfile_is_stale(folder: str) -> bool:
    """True when the npm lockfile in ``folder`` declares other dependencies than its package.json.

    ``npm ci`` refuses such a pair, which is what a package added to package.json by hand
    leaves behind; ``npm install`` brings the lockfile up to date. False when there is no
    lockfile, or an npm 6 one, which does not list what package.json declared.
    """
    lockfiles = [path for path in (os.path.join(folder, name) for name in ("npm-shrinkwrap.json", "package-lock.json"))
                 if os.path.isfile(path)]
    if not lockfiles:
        return False
    try:
        locked = json.loads(_read_text(lockfiles[0]))["packages"][""]
        manifest = json.loads(_read_text(os.path.join(folder, "package.json")))
        return any((locked.get(section) or {}) != (manifest.get(section) or {})
                   for section in ("dependencies", "devDependencies", "optionalDependencies"))
    except (ValueError, KeyError, TypeError, AttributeError):
        return False


def _project_can_run_npm_ci(output_dir: str) -> bool:
    """True when the project has an npm lockfile and none is behind its package.json."""
    for root, dirs, files in walk_plain(output_dir):
        dirs[:] = [d for d in dirs if d not in ("node_modules", ".git", _SNAPSHOT_DIR)]
        if "package.json" in files and _npm_lockfile_is_stale(root):
            return False
    return _project_has_npm_lockfile(output_dir)


def _ensure_requirements_txt(docker_dir: str) -> bool:
    """Write a sensible requirements.txt next to a Dockerfile when it's missing.

    Base FastAPI stack plus a few extras inferred from the Python imports that
    actually appear beside the Dockerfile. Returns True when a file was written.
    """
    req_path = os.path.join(docker_dir, "requirements.txt")
    if os.path.isfile(req_path):
        return False
    extras: set = set()
    for root, _, files in walk_plain(docker_dir):
        for fn in files:
            if not fn.endswith(".py"):
                continue
            try:
                with open(os.path.join(root, fn), "r", encoding="utf-8") as f:
                    src = f.read()
            except Exception:
                continue
            for token, pkg in _IMPORT_TO_REQUIREMENT.items():
                if _re.search(rf"^\s*(?:import|from)\s+{token}\b", src, _re.MULTILINE):
                    extras.add(pkg)
    content = _DEFAULT_BACKEND_REQUIREMENTS + "".join(sorted(e + "\n" for e in extras))
    content, _ = pin_known_incompatible(content)
    try:
        with open_plain_write(req_path, "w", root=docker_dir, encoding="utf-8") as f:
            f.write(content)
        return True
    except Exception:
        return False


# ======================================================================
# Frontend scaffold repair (the flat backend/ + frontend/ app shape)
# ======================================================================
#
# The class-diagram path has no GUI model, so ``generate_web_app`` is never
# offered (tools.py requires {domain, gui}) and the frontend is written
# file-by-file by the LLM against the orchestrator's frontend checklist. That
# checklist names package.json / index.html / main.jsx / App.jsx / api.js /
# pages and nothing else, so the build configuration around them is left to
# chance. Typical gaps: no vite config, no @vitejs/plugin-react (so a JSX file
# without `import React` dies on mount with "React is not defined"), a
# hardcoded http://localhost:8000, undeclared axios, "build": "vite" (starts a
# dev server instead of building), and no Dockerfile or compose file.
#
# All of it is decidable and fixable from the files on disk. These functions
# do that, deterministically and idempotently, instead of asking the model.

_VITE_CONFIG_PREFIX = "vite.config"

# Frameworks/plugins that already give JSX the automatic runtime. Mirrors
# validation/frontend_resolution.py::_automatic_jsx_runtime so a repaired
# project also passes that check.
_AUTOMATIC_JSX_PACKAGES = frozenset({
    "@vitejs/plugin-react", "@vitejs/plugin-react-swc", "react-scripts",
    "next", "@preact/preset-vite", "@babel/preset-react",
    "@rsbuild/plugin-react",
})

# Where ``vite`` serves when neither its config nor the dev script names a port.
_VITE_DEFAULT_DEV_PORT = 5173

_PLUGIN_REACT_VERSION = "^4.3.4"
# The majors of vite and react-router-dom are those of the React generator's package.json.j2.
_VITE_VERSION = "^6.4.6"

# Bare imports a generated frontend commonly makes without declaring. Only
# packages actually observed, with a pinned major: a guessed package is a
# failing install, which is worse than the missing declaration.
_FRONTEND_IMPORT_TO_DEPENDENCY = {
    "axios": "^1.7.7",
    "react": "^18.3.1",
    "react-dom": "^18.3.1",
    "react-router-dom": "^7.18.8",
}

_FRONTEND_SOURCE_EXT = (".js", ".jsx", ".ts", ".tsx", ".mjs")

_FRONTEND_SKIP_DIRS = {"node_modules", ".git", ".venv", "venv", "__pycache__",
                       "dist", "build", ".next", "out", "coverage", _SNAPSHOT_DIR}

# A complete string literal holding a localhost API base. `$` and `{` are
# excluded from the path so a template literal with an interpolation
# (`http://localhost:8000/order/${id}`) never matches - rewriting one would
# drop the interpolation.
_LOCALHOST_BASE = (
    r"""(?P<q>['"`])"""
    r"""(?P<origin>https?://(?:localhost|127\.0\.0\.1):8000)(?P<path>/[^'"`${}\s]*)?"""
    r"""(?P=q)"""
)

# Two shapes, both of which accept a parenthesised expression in place of the
# literal. A JSX attribute (href="...") deliberately does NOT match: there
# `(expr)` without braces is a syntax error.
_API_BASE_DECL_RE = _re.compile(
    r"^(?P<lead>[ \t]*(?:export[ \t]+)?(?:const|let|var)[ \t]+[A-Za-z_$][\w$]*[ \t]*=[ \t]*)"
    + _LOCALHOST_BASE,
    _re.MULTILINE,
)
_API_BASE_OPTION_RE = _re.compile(
    r"(?P<lead>\bbaseURL[ \t]*:[ \t]*)" + _LOCALHOST_BASE
)

# The same address as the fallback of the variable: ``import.meta.env.VITE_API_URL || 'http://localhost:8000'``.
_API_BASE_FALLBACK_RE = _re.compile(
    r"(?P<read>\bimport\.meta\.env\.VITE_API_URL)(?P<or>\s*(?:\|\||\?\?)\s*)" + _LOCALHOST_BASE
)
# What a rewritten address falls back to: on a phone, ``localhost`` is the phone.
_PAGE_HOST_BASE = "`{scheme}://${{window.location.hostname}}:8000{path}`"
_PAGE_HOST_FALLBACK_RE = _re.compile(r"\bVITE_API_URL\s*\|\|\s*`https?://\$\{[^`]*\bhostname\b[^`]*\}")

# A build or test config beside package.json runs in Node, where ``import.meta.env`` is undefined.
_NODE_CONFIG_RE = _re.compile(r"\.config\.[cm]?[jt]s$")

_COMPOSE_NAMES = ("docker-compose.yml", "docker-compose.yaml",
                  "compose.yml", "compose.yaml")

_VITE_CONFIG_TEMPLATE = """\
import {{ defineConfig }} from 'vite';
import react from '@vitejs/plugin-react';

// @vitejs/plugin-react enables the automatic JSX runtime, so a component that
// renders JSX without importing React still mounts. Without it Vite falls
// back to esbuild's classic transform and the page is blank with
// "ReferenceError: React is not defined".
export default defineConfig({{
  plugins: [react()],
  server: {{ host: true, port: {port} }},
  preview: {{ host: true, port: {port} }},
  build: {{ outDir: '{out_dir}' }},
}});
"""

# Until 2026-12-10. It answers every path the build does not hold with index.html, so an app
# that calls its API on its own address (``fetch('/note/')``) got index.html for every data
# call once deployed; an unchanged copy is replaced by the template below.
_LEGACY_FRONTEND_DOCKERFILE_TEMPLATE = """\
FROM node:22-alpine

WORKDIR /app

COPY package*.json ./
RUN npm install

COPY . .

# Baked in at build time: Vite inlines import.meta.env.VITE_* into the bundle.
ARG VITE_API_URL
ENV VITE_API_URL=$VITE_API_URL
RUN npm run build

RUN npm install -g serve

EXPOSE 3000

# -s rewrites unknown paths to index.html so client-side routes work.
CMD ["serve", "-s", "{out_dir}", "-l", "3000"]
"""

_FRONTEND_DOCKERFILE_TEMPLATE = """\
FROM node:22-alpine AS build

WORKDIR /app

COPY package*.json ./
RUN npm install

COPY . .

# Baked in at build time: Vite inlines import.meta.env.VITE_* into the bundle.
ARG VITE_API_URL
ENV VITE_API_URL=$VITE_API_URL
RUN npm run build

FROM nginx:1.27-alpine

# Serves the build, and forwards the API paths the app calls on its own
# address to the backend service (see nginx.conf).
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/{out_dir} /usr/share/nginx/html

EXPOSE 3000
"""

_NGINX_CONF = "nginx.conf"
# The first line of an nginx.conf BESSER wrote: with it, a later generation rewrites the
# file from the Vite config; without it, the file is the user's.
NGINX_MARKER = ("# Written by BESSER from server.proxy in the Vite config and rewritten on each "
                "generation. Delete this line to keep your own edits.")
# The compose file's backend service (``_COMPOSE_TEMPLATE``).
_BACKEND_UPSTREAM = "http://backend:8000"

_NGINX_TEMPLATE = """\
{marker}
server {{
    listen 3000;
    root /usr/share/nginx/html;
    # nginx's default (1 MB) would answer larger uploads 413, which `npm run dev` never does.
    client_max_body_size 25m;
{locations}
    # Every other path is a file of the build or a screen of the app.
    location / {{
        try_files $uri /index.html;
    }}
}}
"""

# $http_host keeps a redirect of the backend (FastAPI adds a missing trailing slash) on
# the web app's own address.
_NGINX_LOCATION_TEMPLATE = """\
    location {match}{path} {{
        proxy_pass {upstream};
        proxy_set_header Host $http_host;
{websocket}    }}
"""
# A ``ws: true`` entry of server.proxy: the WebSocket upgrade passes through.
_NGINX_WEBSOCKET_LINES = """\
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
"""

_BACKEND_DOCKERFILE_TEMPLATE = """\
FROM python:3.11-slim

WORKDIR /app

RUN mkdir -p /app/data

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD {cmd}
"""

# Written beside a Dockerfile that copies its whole folder: ``COPY . .``
# otherwise takes what a local run left there (a virtualenv, the database,
# local env overrides) into the image. Patterns are relative to the build context.
_DOCKERIGNORE_ALWAYS = (
    "**/__pycache__", "**/*.py[cod]", "**/.venv", "**/venv",
    "**/*.db", "**/*.db-journal", "**/*.db-wal", "**/*.db-shm", "**/*.sqlite", "**/*.sqlite3",
    "**/*.log", "**/.env.local", "**/.env.*.local", ".git",
)
# Left out only when the Dockerfile makes its own: one that installs packages
# does not need the host's, one that builds does not need the host's output.
_DOCKERIGNORE_WHEN = (
    (_re.compile(r"\b(?:npm\s+(?:ci|install)|yarn\s+install|pnpm\s+install)\b"), ("**/node_modules",)),
    (_re.compile(r"(?m)^\s*RUN\b.*\b(?:run\s+build|yarn\s+build|vite\s+build)\b"), ("dist", "build")),
)
# A Python service's env files hold its secrets; the example file documents them.
_PYTHON_SERVICE_RE = _re.compile(r"\bpip3?\s+install\b|\bpoetry\s+install\b|\buv\s+(?:sync|pip)\b|\bpyproject\.toml\b")
_PYTHON_ENV_FILES = ("**/.env", "**/.env.*", "!**/.env.example")
_COPIES_WHOLE_FOLDER_RE = _re.compile(r"(?im)^\s*(?:COPY|ADD)\s+(?:--(?!from)\S+\s+)*\./?\s+\S")


def _dockerignore_for(dockerfile: str, vite_folders: tuple = ()) -> str:
    """The ``.dockerignore`` for a Dockerfile, or "" when it copies named paths only.

    ``vite_folders`` are the Vite projects in the build context, by relative
    path: their ``.env`` and ``.env.<mode>`` are build input, never left out.
    """
    if not _COPIES_WHOLE_FOLDER_RE.search(dockerfile):
        return ""
    extra = [pattern for when, patterns in _DOCKERIGNORE_WHEN if when.search(dockerfile) for pattern in patterns]
    if _PYTHON_SERVICE_RE.search(dockerfile):
        extra.extend(_PYTHON_ENV_FILES)
        for folder in vite_folders:
            prefix = "" if folder == "." else folder + "/"
            extra.extend((f"!{prefix}.env", f"!{prefix}.env.*"))
    return "\n".join((*extra, *_DOCKERIGNORE_ALWAYS)) + "\n"

# The build argument of ``_COMPOSE_TEMPLATE``, and the one of an app that finds the API by itself
# (``_calls_page_host``): an address here would send a phone that opens the app to itself.
_COMPOSE_LOCALHOST = "        VITE_API_URL: http://localhost:8000\n"
_COMPOSE_PAGE_HOST = """\
        # Without a value: the one of the shell that runs docker compose. When it is not set there,
        # the app calls port 8000 of the host it was opened on.
        VITE_API_URL:
"""

_COMPOSE_TEMPLATE = """\
services:
  backend:
    build:
      context: ./{backend}
      dockerfile: Dockerfile
    ports:
      - "8000:8000"
    volumes:
      - backend_data:/app/data

  frontend:
    build:
      context: ./{frontend}
      dockerfile: Dockerfile
      args:
""" + _COMPOSE_LOCALHOST + """\
    ports:
      - "3000:3000"
    depends_on:
      - backend

volumes:
  backend_data:
"""

_README_TEMPLATE = """\
# {title}

A FastAPI backend (`{backend}/`) and a React + Vite frontend (`{frontend}/`).

## Run it

```bash
docker compose up --build
```

| | |
| --- | --- |
| Web app | http://localhost:3000 |
| API | http://localhost:8000 |
| API docs | http://localhost:8000/docs |

## Run it without Docker

Use two terminals, each starting in this folder.

The API, on http://localhost:8000:

```bash
cd {backend}
pip install -r requirements.txt
{start}
```

The web app, on {dev_address}:

```bash
cd {frontend}
npm install
npm run dev
```
{api_section}"""

# For a web app that reads VITE_API_URL.
_README_API_URL_SECTION = """
## Using another API port

The web app reads the API address from `VITE_API_URL`{fallback}. If port 8000 is taken, start the API with
`python -m uvicorn {module}:app --port 8080` instead, and create
`{frontend}/.env.local` holding:

```
VITE_API_URL=http://localhost:8080
```

Then restart `npm run dev`. Vite inlines `VITE_*` at build time, so a
production image needs it as a build argument - `docker-compose.yml` already
passes it that way.
"""

# For a web app that calls the API on its own address.
_README_PROXY_SECTION = """
## How the web app reaches the API

The web app calls the API on its own address ({paths}). `npm run dev`
forwards those paths to http://localhost:8000 (`server.proxy` in
`{frontend}/{vite_config}`), and in Docker the web app's nginx server forwards
them to the API service (`{frontend}/nginx.conf`, written from the same list).

## Using another API port

If port 8000 is taken, start the API with
`python -m uvicorn {module}:app --port 8080` instead, and change the proxy
targets in `{frontend}/{vite_config}` to `http://localhost:8080`.
"""


# The last line of a README BESSER wrote: with it, a later generation rewrites the
# README to match the output; without it, the README is the user's or the agent's.
README_MARKER = ("<!-- Run instructions written by BESSER and rewritten on each generation. "
                 "Delete this line to keep your own edits. -->")
_README_HEADING_RE = _re.compile(r"# ([^\n]+)")
# A compose variable's default ("${WEB_PORT:-3000}"), the port it publishes when unset.
_COMPOSE_DEFAULT_RE = _re.compile(r"\$\{\w+:?-([^}]*)\}")

_BACKEND_README_TEMPLATE = """\
# {title}

A FastAPI backend{where}: a REST API over the model's classes, with interactive
API documentation.

## Run it

From this folder:

```bash
{cd}python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
{start}
```

The API is then on http://localhost:{port}, and its documentation on
http://localhost:{port}/docs.

## Using another port

If port {port} is taken, start it with `python -m uvicorn {module}:app --port 8080`
instead; the documentation is then on http://localhost:8080/docs.
"""

_COMPOSE_README_TEMPLATE = """\
# {title}

The services of this app and how they are built are described in
`{compose}`; Docker Compose builds and starts them together.

## Run it

From this folder, with Docker running:

```bash
{cd}docker compose up --build
```
{addresses}
## Using other ports

Each service's `ports` entry in `{compose}` reads `"<port on this machine>:<port in
the container>"`. Change the first number to publish a service on another port.{vite_note}
"""

_COMPOSE_VITE_NOTE = """ The web
app's API address is fixed when its image is built (`VITE_API_URL` in the same
file), so change it too when you move the API."""


def _read_text(path: str) -> str:
    try:
        with open_plain(path, "r", encoding="utf-8", errors="ignore") as handle:
            return handle.read()
    except OSError:
        return ""


# Run workspaces are temp folders named after the run, never the app.
_RUN_DIR_PREFIX = "besser_llm_"

# ``FastAPI(title=<string literal>``: the backend generator writes the title
# with ``repr()``, so the quote character depends on the text.
_API_TITLE_RE = _re.compile(
    r"""FastAPI\(\s*title\s*=\s*('(?:[^'\\\n]|\\.)*'|"(?:[^"\\\n]|\\.)*")""")

# A longer name is cut: it is a heading.
_MAX_TITLE_CHARS = 80


def _api_title(backend_entry: str) -> str:
    """The model name the backend generator put in ``FastAPI(title='<Name> API')``."""
    found = _API_TITLE_RE.search(_read_text(backend_entry))
    if not found:
        return ""
    try:
        title = ast.literal_eval(found.group(1))
    except (ValueError, SyntaxError):
        return ""
    return title.removesuffix(" API") if isinstance(title, str) else ""


def _app_title(output_dir: str, backend_entry: str, app_name: str = "") -> str:
    """The app's name for the README: the project's name, else the model's,
    else a user-chosen folder name; never one of the editor's default names."""
    folder = os.path.basename(os.path.abspath(output_dir))
    candidates = (app_name, _api_title(backend_entry),
                  "" if folder.startswith(_RUN_DIR_PREFIX) else folder)
    for candidate in candidates:
        title = readable_name(candidate)
        if title and not is_default_name(title):
            return title[:_MAX_TITLE_CHARS].rstrip()
    return NEUTRAL_APP_NAME


def _write_text(path: str, content: str) -> bool:
    try:
        with open_plain_write(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        return True
    except OSError:
        return False


def _iter_project_dirs(root: str):
    """Yield (dir, filenames) for the tree, skipping build/vendor folders."""
    for folder, dirs, files in walk_plain(root):
        dirs[:] = [d for d in dirs
                   if d not in _FRONTEND_SKIP_DIRS and not d.startswith(".besser_")]
        yield folder, files


def _declared(manifest: dict) -> set:
    names: set = set()
    for key in ("dependencies", "devDependencies", "peerDependencies",
                "optionalDependencies"):
        section = manifest.get(key)
        if isinstance(section, dict):
            names.update(section)
    return names


def _vite_react_manifest(folder: str):
    """The package.json of a Vite+React frontend in ``folder``, or None."""
    try:
        manifest = json.loads(_read_text(os.path.join(folder, "package.json")) or "{}")
    except ValueError:
        return None
    if not isinstance(manifest, dict):
        return None
    declared = _declared(manifest)
    scripts = manifest.get("scripts") or {}
    if not isinstance(scripts, dict):  # npm rejects it; the build check reports it
        return None
    uses_vite = "vite" in declared or any(
        "vite" in value for value in scripts.values() if isinstance(value, str))
    return manifest if "react" in declared and uses_vite else None


def _find_vite_react_frontends(output_dir: str) -> list:
    """Directories holding a Vite+React frontend, as (dir, manifest) pairs."""
    found = []
    for folder, files in _iter_project_dirs(output_dir):
        if "package.json" not in files:
            continue
        manifest = _vite_react_manifest(folder)
        if manifest is not None:
            found.append((folder, manifest))
    return found


def _uses_vite(folder: str, files: list) -> bool:
    """A Vite project: a Vite config, or Vite declared in its package.json."""
    if any(name.startswith(_VITE_CONFIG_PREFIX) for name in files):
        return True
    if "package.json" not in files:
        return False
    try:
        manifest = json.loads(_read_text(os.path.join(folder, "package.json")) or "{}")
    except ValueError:
        return False
    return isinstance(manifest, dict) and "vite" in _declared(manifest)


def _existing_vite_config(frontend_dir: str):
    try:
        names = sorted(os.listdir(frontend_dir))
    except OSError:
        return None
    for name in names:
        if name.startswith(_VITE_CONFIG_PREFIX):
            return os.path.join(frontend_dir, name)
    return None


def _vite_out_dir(frontend_dir: str) -> str:
    config = _existing_vite_config(frontend_dir)
    if config:
        match = _re.search(r"outDir\s*:\s*['\"]([^'\"]+)['\"]", _read_text(config))
        if match:
            return match.group(1).strip("./") or "dist"
    return "dist"


def _rewrite_api_base(frontend_dir: str) -> list:
    """Read the API base from VITE_API_URL, falling back to port 8000 of the host the page was opened on.

    A hardcoded ``http://localhost:8000`` means a busy port 8000 can only be
    worked around by editing delivered source, a container build has no
    way to point the bundle anywhere else at all, and a phone that opens the app calls
    itself, as it does with ``VITE_API_URL || 'http://localhost:8000'``. Browser source only: ``src``
    when the project has one, and never a tool's config beside package.json. The variable holds the
    server's address, so a path in a hardcoded address stays outside the fallback.
    """
    changed = []

    def _page_host(match, path=""):
        return _PAGE_HOST_BASE.format(scheme=match.group("origin").partition(":")[0], path=path)

    def _sub(match):
        quote = match.group("q")
        base = f"(import.meta.env.VITE_API_URL || {_page_host(match)})"
        if match.group("path"):
            base = f"({base} + {quote}{match.group('path')}{quote})"
        return match.group("lead") + base

    def _sub_fallback(match):
        fallback = _page_host(match, match.group("path") or "")
        if "??" in match.group("or"):  # an image built without the variable leaves it empty, not undefined
            return f"({match.group('read')} || {fallback})"
        return match.group("read") + match.group("or") + fallback

    source_dir = os.path.join(frontend_dir, "src")
    for folder, files in _iter_project_dirs(source_dir if os.path.isdir(source_dir) else frontend_dir):
        for fname in files:
            if not fname.endswith(_FRONTEND_SOURCE_EXT):
                continue
            if folder == frontend_dir and _NODE_CONFIG_RE.search(fname):
                continue
            path = os.path.join(folder, fname)
            original = _read_text(path)
            if "localhost:8000" not in original and "127.0.0.1:8000" not in original:
                continue
            updated = original
            # Idempotent: what is written holds no localhost address.
            for pattern in (_API_BASE_DECL_RE, _API_BASE_OPTION_RE):
                updated = pattern.sub(_sub, updated)
            updated = _API_BASE_FALLBACK_RE.sub(_sub_fallback, updated)
            if updated != original and _write_text(path, updated):
                changed.append(os.path.relpath(path, frontend_dir).replace("\\", "/"))
    return changed


# ----------------------------------------------------------------------
# How the delivered web app reaches its API
# ----------------------------------------------------------------------
#
# An AI-written frontend often calls the API on its own address (``fetch('/note/')``,
# or ``/api`` that a rewrite removes) and relies on ``server.proxy`` in the Vite
# config, which only ``npm run dev`` applies. The frontend image serves the build
# with nginx and forwards the same paths to the backend service, and the screen
# check serves the build the way the delivery does (``delivered_api_routes``).

# A proxy target that is the app's own backend: the compose file's backend service.
_LOCAL_PROXY_TARGET_RE = _re.compile(r"https?://(?:localhost|127\.0\.0\.1|0\.0\.0\.0)(?::\d+)?/?")
# ``rewrite: (path) => path.replace(/^\/api/, '')``: removes the key from the path.
_STRIP_REWRITE_RE = _re.compile(r"""\.replace\(\s*/\^((?:[^/\\\n]|\\.)+)/[a-z]*\s*,\s*(['"`])\2\s*\)""")
_KEY_RE = _re.compile(r"[\w$]+")
_NGINX_LOCATION_RE = _re.compile(r"\blocation\s+(=\s*|\^~\s*)?(/[^\s{]*)\s*\{([^{}]*)\}")
_NGINX_PROXY_PASS_RE = _re.compile(r"\bproxy_pass\s+https?://[^/\s;]+(/[^\s;]*)?\s*;")
# A directive that hands a request to another server: each must sit in a location the check reads.
_NGINX_PASS_RE = _re.compile(r"\b(?:proxy|fastcgi|uwsgi|scgi|grpc)_pass\b")
# A server.proxy key nginx can take as a prefix location verbatim: no space, ';', '{', '$' or quote.
_PLAIN_PROXY_KEY_RE = _re.compile(r"/[A-Za-z0-9._~/-]*")
# ``import.meta.env.VITE_API_URL || 'http://localhost:8000'``: the address used when it is unset.
_API_URL_FALLBACK_RE = _re.compile(r"""VITE_API_URL\s*(?:\|\||\?\?)\s*(['"`])(https?://[^'"`\s]+)\1""")
# A Dockerfile that serves the build as plain files (``serve -s``, ``http-server``).
_STATIC_SERVER_RE = _re.compile(r"""(?im)^\s*(?:CMD|ENTRYPOINT)\b.*["'\s](?:serve|http-server)["'\s]""")


def _skip_blank(text: str, index: int, commas: bool = False) -> int:
    """The index of the next token: whitespace and comments (and commas) skipped."""
    while index < len(text):
        if text[index].isspace() or (commas and text[index] == ","):
            index += 1
        elif text.startswith(("//", "/*"), index):
            end = text.find("\n" if text[index + 1] == "/" else "*/", index + 2)
            index = len(text) if end < 0 else end + (1 if text[index + 1] == "/" else 2)
        else:
            break
    return index


def _string_end(text: str, index: int) -> int:
    """The index after the string literal opening at ``index``, or -1."""
    quote, index = text[index], index + 1
    while index < len(text):
        if text[index] == "\\":
            index += 2
            continue
        if text[index] == quote:
            return index + 1
        index += 1
    return -1


def _value_end(text: str, index: int) -> int:
    """The index of the ',' or '}' that ends the object value starting at ``index``."""
    depth = 0
    while index < len(text):
        char = text[index]
        if char in "'\"`":
            end = _string_end(text, index)
            if end < 0:
                return len(text)
            index = end
            continue
        if text.startswith(("//", "/*"), index):
            index = _skip_blank(text, index)
            continue
        if char in "{[(":
            depth += 1
        elif char in "}])":
            if depth == 0:
                return index
            depth -= 1
        elif char == "," and depth == 0:
            return index
        index += 1
    return index


def _object_entries(text: str, brace: int):
    """``(key, value text)`` of the object literal whose ``{`` is at ``brace``.

    Stops at a key it cannot read (a spread or a computed key), yielding ``(None, "")``.
    """
    index = brace + 1
    while True:
        index = _skip_blank(text, index, commas=True)
        if index >= len(text) or text[index] == "}":
            return
        if text[index] in "'\"`":
            end = _string_end(text, index)
            key = text[index + 1:end - 1] if end > 0 else None
        else:
            found = _KEY_RE.match(text, index)
            key, end = (found.group(), found.end()) if found else (None, -1)
        index = _skip_blank(text, end) if end > 0 else len(text)
        if key is None or index >= len(text) or text[index] != ":":
            yield None, ""
            return
        start = _skip_blank(text, index + 1)
        index = _value_end(text, start)
        yield key, text[start:index].strip()


def _without_comments(text: str) -> str:
    """``text`` with its JavaScript comments blanked (same length, newlines kept), strings untouched."""
    out, index = [], 0
    while index < len(text):
        char = text[index]
        if char in "'\"`":
            end = _string_end(text, index)
            end = len(text) if end < 0 else end
        elif text.startswith(("//", "/*"), index):
            end = _skip_blank(text, index)
            out.append(_re.sub(r"[^\n]", " ", text[index:end]))
            index = end
            continue
        else:
            end = index + (2 if char == "\\" else 1)
        out.append(text[index:end])
        index = end
    return "".join(out)


def _server_proxy(text: str):
    """The object literal of ``server.proxy`` in a Vite config: its text, "" when it is
    something else (a variable, a condition), None when there is none."""
    text = _without_comments(text)
    for found in _re.finditer(r"\bserver\s*:\s*\{", text):
        brace = found.end() - 1
        for key, value in _object_entries(text, brace):
            if key == "proxy":
                return value if value.startswith("{") else ""
            if key is None:
                break
        if _re.search(r"\bproxy\b", text[brace:_value_end(text, brace)]):
            return ""
    return None


def _vite_proxy_rules(frontend_dir: str) -> tuple[list, list]:
    """``([(path, strip, ws), ...], [skipped entry, ...])`` from ``server.proxy`` in the Vite config.

    ``path`` is a key without its trailing slash; ``strip`` says a rewrite removes it from
    the forwarded path; ``ws`` that it forwards WebSockets too. An entry nginx cannot
    forward the same way is skipped, with why.
    """
    config = _existing_vite_config(frontend_dir)
    proxy = _server_proxy(_read_text(config) if config else "")
    if proxy is None:
        return [], []
    if not proxy:
        return [], ["server.proxy (not an object literal)"]
    rules, skipped = [], []
    for key, value in _object_entries(proxy, 0):
        if key is None:
            skipped.append("an entry that is not a plain key (a spread or computed key)")
            break
        target, why = "", ""
        if value[:1] in "'\"`":
            target = value[1:-1]
        elif value.startswith("{"):
            given = _re.search(r"""\btarget\s*:\s*(['"`])([^'"`]*)\1""", value)
            target = given.group(2) if given else ""
        else:
            why = "its options are computed"
        path = key.rstrip("/")
        strip = False
        if key.startswith("^"):
            why = "a RegExp key"
        elif not key.startswith("/") or not path:
            why = "not a path below the site's root"
        elif not _PLAIN_PROXY_KEY_RE.fullmatch(key):
            why = "not a plain path nginx can match"
        elif not why and not _LOCAL_PROXY_TARGET_RE.fullmatch(target):
            why = f"its target {target or '(none)'} is not the local backend"
        elif not why and _re.search(r"\brewrite\s*:", value):
            rewrite = _STRIP_REWRITE_RE.search(value)
            if rewrite and rewrite.group(1).replace("\\/", "/") in (path, key):
                strip = True
            else:
                why = "its rewrite is not one that removes the key"
        if why:
            skipped.append(f"'{key}' ({why})")
        elif path not in (rule[0] for rule in rules):
            rules.append((path, strip, bool(value.startswith("{") and _re.search(r"\bws\s*:\s*true\b", value))))
    return rules, skipped


def _proxy_locations(rules: list) -> list:
    """nginx locations for ``(path, strip)`` rules: the path itself and everything below it.

    A path segment, not a string prefix as in Vite: ``/note`` does not take the
    ``/notes`` screen. ``uri`` is what replaces the matched part (nginx's proxy_pass
    with a URI), None to forward the path unchanged.
    """
    locations = []
    for path, strip, *_ in rules:
        uri = "/" if strip else None
        locations.append({"path": path, "exact": True, "uri": uri})
        locations.append({"path": path + "/", "exact": False, "uri": uri})
    return locations


def _nginx_conf(rules: list) -> str:
    blocks = "".join(_NGINX_LOCATION_TEMPLATE.format(
        match="= " if location["exact"] else "", path=location["path"],
        upstream=_BACKEND_UPSTREAM + (location["uri"] or ""), websocket=_NGINX_WEBSOCKET_LINES if rule[2] else "")
        for rule in rules for location in _proxy_locations([rule]))
    if blocks:
        blocks = ("\n    # The API paths the app calls on its own address, forwarded to the backend\n"
                  "    # service as `npm run dev` forwards them (server.proxy in the Vite config).\n" + blocks)
    return _NGINX_TEMPLATE.format(marker=NGINX_MARKER, locations=blocks)


def _nginx_locations(text: str) -> list:
    """The ``proxy_pass`` locations of an nginx config, as :func:`_proxy_locations` gives them.

    Prefix and exact locations only; a regex location (``~``) is not read.
    """
    text = _re.sub(r"#[^\n]*", "", text)
    locations = []
    for found in _NGINX_LOCATION_RE.finditer(text):
        proxy = _NGINX_PROXY_PASS_RE.search(found.group(3))
        if proxy:
            locations.append({"path": found.group(2), "exact": (found.group(1) or "").strip() == "=",
                              "uri": proxy.group(1)})
    return locations


def _nginx_unread(text: str) -> str:
    """Why the check cannot fully read how an nginx config forwards requests, or "" when it can."""
    text = _re.sub(r"#[^\n]*", "", text)
    if "${" in text:
        return "it is filled in from environment variables when the container starts"
    if _re.search(r"\brewrite\b", text):
        return "it rewrites request paths"
    if len(_NGINX_PASS_RE.findall(text)) > len(_nginx_locations(text)):
        return ("it forwards requests in a way the check does not read (a regex or named location, "
                "a variable, or a block inside the location)")
    return ""


def _nginx_conf_copies(dockerfile: str) -> list:
    """``(from a build stage, sources, destination)`` of each COPY/ADD into ``/etc/nginx``."""
    copies = []
    for line in dockerfile.replace("\\\n", " ").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or parts[0].upper() not in ("COPY", "ADD"):
            continue
        flags, rest = [], parts[1].strip()
        while rest.startswith("--"):
            flag, _, rest = rest.partition(" ")
            flags.append(flag)
            rest = rest.strip()
        try:
            args = [str(arg) for arg in json.loads(rest)] if rest.startswith("[") else shlex.split(rest)
        except ValueError:
            continue
        if len(args) >= 2 and args[-1].startswith("/etc/nginx"):
            copies.append((any(flag.startswith("--from") for flag in flags), args[:-1], args[-1]))
    return copies


def _norm_path(path: str) -> str:
    """A path as ``compose_build_contexts`` keys it."""
    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


class ApiRoutes(NamedTuple):
    """How the delivered frontend's server reaches the API for a path the build does not hold."""

    known: bool        # False: nothing in the output says how the build is served
    locations: list    # forwarded to the backend, as ``_proxy_locations`` gives them
    skipped: list      # server.proxy entries the delivered server cannot forward, with why
    source: str        # what serves the build, for a finding
    besser: bool = False  # BESSER's nginx.conf, written from the Vite config
    why: str = ""         # when not known although something serves the build: why the check cannot say


def _compose_texts(backend_dir: str, frontend_dir: str) -> tuple[str, str]:
    """BESSER's compose file as the app's code needs it now, and its other form."""
    fixed = _COMPOSE_TEMPLATE.format(backend=os.path.basename(backend_dir), frontend=os.path.basename(frontend_dir))
    page_host = fixed.replace(_COMPOSE_LOCALHOST, _COMPOSE_PAGE_HOST)
    return (page_host, fixed) if _calls_page_host(frontend_dir) else (fixed, page_host)


def _besser_compose(output_dir: str, frontend_dir: str) -> bool:
    """The compose file is BESSER's, unchanged: its ``backend`` service is the one nginx forwards to."""
    backend_dir = _find_backend_dir(output_dir)
    return backend_dir is not None and \
        _read_text(os.path.join(output_dir, "docker-compose.yml")) in _compose_texts(backend_dir, frontend_dir)


def _besser_frontend_dockerfile(output_dir: str, frontend_dir: str, dockerfile: str) -> bool:
    """BESSER's frontend image, or an unchanged legacy one that :func:`_ensure_frontend_server` replaces."""
    out_dir = _vite_out_dir(frontend_dir)
    if dockerfile == _FRONTEND_DOCKERFILE_TEMPLATE.format(out_dir=out_dir):
        return True
    return (dockerfile == _LEGACY_FRONTEND_DOCKERFILE_TEMPLATE.format(out_dir=out_dir)
            and _besser_compose(output_dir, frontend_dir))


def delivered_api_routes(output_dir: str, frontend_dir: str) -> ApiRoutes:
    """How the delivered app serves ``frontend_dir``'s build, before or after this module runs.

    BESSER's own frontend image (written by :func:`ensure_frontend_scaffold`, or to be
    written by its next run) forwards the ``server.proxy`` paths of the Vite config,
    unless the user took over its ``nginx.conf``. An image of the author's own forwards
    what the nginx config it copies says, or nothing when it serves plain files.
    Unknown when the check cannot fully read that config, and when the image build gets
    a ``VITE_API_URL`` the app reads: the check's own build had none, so its calls are not
    the delivered app's.
    """
    delivered = _served_by(output_dir, frontend_dir)
    if delivered.known and _reads_api_url(frontend_dir):
        given = _image_api_url(output_dir, frontend_dir)
        if given:
            return delivered._replace(known=False, locations=[], why=(
                f"the app reads the API address from VITE_API_URL, which {given} passes to the image build "
                "and the check's build did not have"))
    return delivered


def _image_api_url(output_dir: str, frontend_dir: str) -> str:
    """What gives the frontend image build a non-empty ``VITE_API_URL``, or ""."""
    path = os.path.join(frontend_dir, "Dockerfile")
    dockerfile = _read_text(path)
    if not dockerfile:
        given = _deployment_plan(output_dir, frontend_dir) is not None and not _calls_page_host(frontend_dir)
        return "docker-compose.yml" if given else ""
    if _re.search(r"""(?m)^\s*(?:ARG|ENV)\s+VITE_API_URL\s*=\s*["']?[^\s"'$]""", dockerfile):
        return "its Dockerfile"
    if _re.search(r"(?m)^\s*ARG\s+VITE_API_URL\b", dockerfile) and \
            compose_build_args(output_dir).get(_norm_path(path), {}).get("VITE_API_URL"):
        return "the compose file"
    return ""


def _served_by(output_dir: str, frontend_dir: str) -> ApiRoutes:
    """:func:`delivered_api_routes` from the server alone."""
    rel = os.path.relpath(frontend_dir, output_dir).replace("\\", "/")
    prefix = "" if rel == "." else rel + "/"
    dockerfile = _read_text(os.path.join(frontend_dir, "Dockerfile"))
    if _besser_frontend_dockerfile(output_dir, frontend_dir, dockerfile) or (
            not dockerfile and _vite_react_manifest(frontend_dir) is not None
            and _deployment_plan(output_dir, frontend_dir) is not None):
        conf = _read_text(os.path.join(frontend_dir, _NGINX_CONF))
        if conf and NGINX_MARKER not in conf:
            return _read_nginx_conf(conf, f"{prefix}{_NGINX_CONF}")
        rules, skipped = _vite_proxy_rules(frontend_dir)
        config = os.path.basename(_existing_vite_config(frontend_dir) or "vite.config.js")
        return ApiRoutes(True, _proxy_locations(rules), skipped,
                         f"{prefix}{_NGINX_CONF} (written from server.proxy in {prefix}{config})", besser=True)
    if not dockerfile:
        return ApiRoutes(False, [], [], "")
    copies = _nginx_conf_copies(dockerfile)
    if copies:
        return _author_nginx(output_dir, frontend_dir, copies, f"{prefix}Dockerfile")
    if _STATIC_SERVER_RE.search(dockerfile):
        return ApiRoutes(True, [], [], f"{prefix}Dockerfile")
    return ApiRoutes(False, [], [], "")


def _read_nginx_conf(text: str, source: str) -> ApiRoutes:
    why = _nginx_unread(text)
    if why:
        return ApiRoutes(False, [], [], source, why=f"the check cannot fully read {source}: {why}")
    return ApiRoutes(True, _nginx_locations(text), [], source)


def _author_nginx(output_dir: str, frontend_dir: str, copies: list, dockerfile: str) -> ApiRoutes:
    """The locations of the nginx configs an author's Dockerfile copies, read from its build context
    (the compose ``build.context`` when a compose file builds it, else its own folder)."""
    path = os.path.join(frontend_dir, "Dockerfile")
    context = compose_build_contexts(output_dir).get(_norm_path(path), frontend_dir)
    locations, sources = [], []
    for from_stage, names, _ in copies:
        if from_stage:
            return ApiRoutes(False, [], [], dockerfile, why=(
                f"{dockerfile} copies an nginx config from a build stage, which the check does not read"))
        for name in names:
            source = os.path.normpath(os.path.join(context, name))
            shown = os.path.relpath(source, output_dir).replace("\\", "/")
            if not os.path.isfile(source):
                what = ("a folder, which the check does not read" if os.path.isdir(source)
                        else "not a file of its build context")
                return ApiRoutes(False, [], [], dockerfile, why=(
                    f"{dockerfile} copies {name} into nginx's configuration, and that is {what}"))
            read = _read_nginx_conf(_read_text(source), shown)
            if not read.known:
                return read
            locations.extend(read.locations)
            sources.append(shown)
    return ApiRoutes(True, locations, [], ", ".join(sources))


def _ensure_frontend_server(output_dir: str, frontend_dir: str, label: str) -> list:
    """BESSER's frontend image: the nginx one in place of an unchanged legacy copy (with
    BESSER's compose file, whose ``backend`` service nginx needs to start), and its
    ``nginx.conf`` (re)written from the Vite config unless the user took it over."""
    repairs = []
    dockerfile_path = os.path.join(frontend_dir, "Dockerfile")
    dockerfile = _read_text(dockerfile_path)
    out_dir = _vite_out_dir(frontend_dir)
    if dockerfile == _LEGACY_FRONTEND_DOCKERFILE_TEMPLATE.format(out_dir=out_dir):
        if not _besser_compose(output_dir, frontend_dir):
            return repairs
        if not _write_text(dockerfile_path, _FRONTEND_DOCKERFILE_TEMPLATE.format(out_dir=out_dir)):
            return repairs
        repairs.append(f"{label}Dockerfile (serves the build with nginx)")
    elif dockerfile != _FRONTEND_DOCKERFILE_TEMPLATE.format(out_dir=out_dir):
        return repairs
    conf_path = os.path.join(frontend_dir, _NGINX_CONF)
    existing = _read_text(conf_path)
    if existing and NGINX_MARKER not in existing:
        return repairs
    rules, _ = _vite_proxy_rules(frontend_dir)
    text = _nginx_conf(rules)
    if existing != text and _write_text(conf_path, text):
        paths = ", ".join(rule[0] for rule in rules)
        repairs.append(f"{label}{_NGINX_CONF}" + (f" (forwards {paths} to the backend)" if paths else ""))
    return repairs


def _bare_imports(frontend_dir: str) -> set:
    names: set = set()
    for folder, files in _iter_project_dirs(frontend_dir):
        for fname in files:
            if not fname.endswith(_FRONTEND_SOURCE_EXT):
                continue
            for spec in import_specifiers(os.path.join(folder, fname)):
                if spec.startswith((".", "/")):
                    continue
                parts = spec.split("/")
                names.add("/".join(parts[:2]) if spec.startswith("@") else parts[0])
    return names


def _repair_frontend_manifest(frontend_dir: str, manifest: dict) -> list:
    """Fix the package.json defects that stop the app building or loading."""
    repairs = []
    scripts = manifest.setdefault("scripts", {})
    dev_deps = manifest.setdefault("devDependencies", {})
    deps = manifest.setdefault("dependencies", {})
    declared = _declared(manifest)

    # "build": "vite" starts a dev server and never emits a bundle, so an
    # image build hangs and the served directory stays empty.
    if str(scripts.get("build", "")).strip() in ("", "vite"):
        scripts["build"] = "vite build"
        repairs.append('scripts.build -> "vite build"')
    if not str(scripts.get("dev", "")).strip():
        scripts["dev"] = "vite"
        repairs.append('scripts.dev -> "vite"')

    if not declared & _AUTOMATIC_JSX_PACKAGES:
        dev_deps["@vitejs/plugin-react"] = _PLUGIN_REACT_VERSION
        repairs.append("devDependencies += @vitejs/plugin-react")
    if "vite" not in declared:
        dev_deps["vite"] = _VITE_VERSION
        repairs.append("devDependencies += vite")

    declared = _declared(manifest)
    for name in sorted(_bare_imports(frontend_dir) - declared):
        version = _FRONTEND_IMPORT_TO_DEPENDENCY.get(name)
        if version:
            deps[name] = version
            repairs.append(f"dependencies += {name}")

    if not dev_deps:
        manifest.pop("devDependencies", None)
    if not deps:
        manifest.pop("dependencies", None)
    return repairs


def _backend_entry(backend_dir: str):
    """A generated FastAPI backend's entry file and whether running the file
    starts the server, or None when the folder holds no FastAPI app."""
    candidates = []
    try:
        names = sorted(os.listdir(backend_dir))
    except OSError:
        return None
    for fname in names:
        if not fname.endswith(".py"):
            continue
        source = _read_text(os.path.join(backend_dir, fname))
        if _re.search(r"^\s*app\s*=\s*FastAPI\(", source, _re.MULTILINE):
            candidates.append((fname, source))
    if not candidates:
        return None
    # The deterministic BackendGenerator writes main_api.py; prefer it when a
    # run has left several FastAPI modules around.
    candidates.sort(key=lambda item: (item[0] != "main_api.py", item[0]))
    fname, source = candidates[0]
    return fname, "__main__" in source and "uvicorn.run" in source


def _backend_entry_command(backend_dir: str):
    """Docker CMD (JSON-array text) for a generated FastAPI backend."""
    entry = _backend_entry(backend_dir)
    if entry is None:
        return None
    fname, starts_server = entry
    if starts_server:
        return f'["python", "{fname}"]'
    return f'["uvicorn", "{fname[:-3]}:app", "--host", "0.0.0.0", "--port", "8000"]'


def _own_text(text: str, start: int) -> str:
    """The text of the ``{...}`` block opening at ``start``, without its
    nested blocks, string literals and comments."""
    depth, quote, own = 0, "", []
    index = start
    while index < len(text):
        char = text[index]
        if quote:
            if char == "\\":
                index += 1
            elif char == quote:
                quote = ""
        elif text.startswith(("//", "/*"), index):
            closing = "\n" if text[index + 1] == "/" else "*/"
            end = text.find(closing, index + 2)
            if end < 0:
                break
            index = end + len(closing) - 1
        elif char in "'\"`":
            quote = char
        elif char in "{[(":
            depth += 1
        elif char in "}])":
            depth -= 1
            if depth == 0:
                break
        elif depth == 1:
            own.append(char)
        index += 1
    return "".join(own)


def _dev_server_port(frontend_dir: str, manifest: dict):
    """The port ``npm run dev`` serves on, or None when it cannot be read
    without doubt: the script's ``--port``, else the Vite config's own
    ``server.port`` (not ``hmr.port`` or a proxy's), else Vite's default."""
    script = str((manifest.get("scripts") or {}).get("dev", ""))
    if "--port" in script:
        found = _re.search(r"--port[= ](\d+)(?!\S)", script)
        return int(found.group(1)) if found else None
    config = _existing_vite_config(frontend_dir)
    text = _read_text(config) if config else ""
    if not _re.search(r"\bport\b", text):
        return _VITE_DEFAULT_DEV_PORT
    blocks = list(_re.finditer(r"\bserver\s*:\s*\{", text))
    if len(blocks) != 1:
        return None
    ports = _re.findall(r"(?<![\w.])port\s*:\s*([^\s,]*)", _own_text(text, blocks[0].end() - 1))
    if not ports:
        return _VITE_DEFAULT_DEV_PORT
    return int(ports[0]) if len(ports) == 1 and ports[0].isdigit() else None


def _dev_server_address(frontend_dir: str, manifest: dict) -> str:
    port = _dev_server_port(frontend_dir, manifest)
    return f"http://localhost:{port}" if port else "the address `npm run dev` prints"


def _find_backend_dir(output_dir: str):
    """The single direct subdirectory holding a runnable Python backend."""
    matches = []
    try:
        names = sorted(os.listdir(output_dir))
    except OSError:
        return None
    for name in names:
        path = os.path.join(output_dir, name)
        if not os.path.isdir(path) or name in _FRONTEND_SKIP_DIRS or name.startswith("."):
            continue
        if os.path.isfile(os.path.join(path, "requirements.txt")) and \
                _backend_entry_command(path) is not None:
            matches.append(path)
    return matches[0] if len(matches) == 1 else None


def _deployment_plan(output_dir: str, frontend_dir: str):
    """``(backend dir, backend CMD)`` when :func:`_ensure_deployment_files` writes the
    deployment of ``frontend_dir``, else None."""
    for _folder, files in _iter_project_dirs(output_dir):
        if any(_is_dockerfile(f) or f.lower() in _COMPOSE_NAMES for f in files):
            return None
    backend_dir = _find_backend_dir(output_dir)
    if backend_dir is None:
        return None
    if os.path.dirname(os.path.abspath(frontend_dir)) != os.path.abspath(output_dir):
        return None
    cmd = _backend_entry_command(backend_dir)
    return None if cmd is None else (backend_dir, cmd)


def _ensure_deployment_files(output_dir: str, frontend_dir: str, manifest: dict, app_name: str = "") -> list:
    """Dockerfiles + compose + README, only for the plain two-service shape.

    Skipped entirely when the app already ships any Docker file: a
    hand-written deployment belongs to its author, and a second one would be
    a second source of truth.
    """
    repairs: list = []
    plan = _deployment_plan(output_dir, frontend_dir)
    if plan is None:
        return repairs
    backend_dir, cmd = plan

    out_dir = _vite_out_dir(frontend_dir)
    frontend_name = os.path.basename(frontend_dir)
    backend_name = os.path.basename(backend_dir)

    if _write_text(os.path.join(frontend_dir, "Dockerfile"),
                   _FRONTEND_DOCKERFILE_TEMPLATE.format(out_dir=out_dir)):
        repairs.append(f"{frontend_name}/Dockerfile")
    if _write_text(os.path.join(backend_dir, "Dockerfile"),
                   _BACKEND_DOCKERFILE_TEMPLATE.format(cmd=cmd)):
        repairs.append(f"{backend_name}/Dockerfile")
    if _write_text(os.path.join(output_dir, "docker-compose.yml"),
                   _compose_texts(backend_dir, frontend_dir)[0]):
        repairs.append("docker-compose.yml")
    return repairs


def _update_compose(output_dir: str, frontend_dir: str) -> list:
    """Bring BESSER's own compose file, unchanged since, to the form the app's code needs now."""
    if not _besser_compose(output_dir, frontend_dir):
        return []
    path = os.path.join(output_dir, "docker-compose.yml")
    needed = _compose_texts(_find_backend_dir(output_dir), frontend_dir)[0]
    if _read_text(path) == needed or not _write_text(path, needed):
        return []
    return ["docker-compose.yml (the web app's API address)"]


def _reads_api_url(frontend_dir: str) -> bool:
    for folder, files in _iter_project_dirs(frontend_dir):
        for fname in files:
            if fname.endswith(_FRONTEND_SOURCE_EXT) and "VITE_API_URL" in _read_text(os.path.join(folder, fname)):
                return True
    return False


def _calls_page_host(frontend_dir: str) -> bool:
    """Whether the app finds the API by itself: it reads ``VITE_API_URL``, and each time falls back to
    the host the page was opened on. Its image needs no address."""
    reads = fallbacks = 0
    for folder, files in _iter_project_dirs(frontend_dir):
        for fname in files:
            if fname.endswith(_FRONTEND_SOURCE_EXT) and not fname.endswith(".d.ts"):
                text = _without_comments(_read_text(os.path.join(folder, fname)))
                reads += len(_re.findall(r"\bVITE_API_URL\b", text))
                fallbacks += len(_PAGE_HOST_FALLBACK_RE.findall(text))
    return 0 < reads == fallbacks


def _api_url_fallback(frontend_dir: str) -> str:
    """The absolute address the code falls back to when ``VITE_API_URL`` is unset, or ""."""
    for folder, files in _iter_project_dirs(frontend_dir):
        for fname in files:
            if fname.endswith(_FRONTEND_SOURCE_EXT):
                found = _API_URL_FALLBACK_RE.search(_read_text(os.path.join(folder, fname)))
                if found:
                    return found.group(2)
    return ""


def _readme_api_section(frontend_dir: str, frontend_name: str, module: str) -> str:
    """How the web app finds the API: ``VITE_API_URL``, the dev proxy and nginx, or "" when neither."""
    if _reads_api_url(frontend_dir):
        address = _api_url_fallback(frontend_dir)
        fallback = f" and falls back to\n`{address}`" if address else ""
        if _calls_page_host(frontend_dir):
            fallback = ". Without one it\ncalls port 8000 of the host it was opened on"
        return _README_API_URL_SECTION.format(module=module, frontend=frontend_name, fallback=fallback)
    rules, _ = _vite_proxy_rules(frontend_dir)
    if not rules:
        return ""
    return _README_PROXY_SECTION.format(
        module=module, frontend=frontend_name, paths=", ".join(f"`{rule[0]}`" for rule in rules),
        vite_config=os.path.basename(_existing_vite_config(frontend_dir) or "vite.config.js"))


def _two_service_readme(output_dir: str, app_name: str):
    """README text for the backend + Vite frontend this module deploys with its own compose file, or None."""
    backend_dir = _find_backend_dir(output_dir)
    entry = _backend_entry(backend_dir) if backend_dir else None
    if entry is None:
        return None
    backend_name = os.path.basename(backend_dir)
    for frontend_dir, manifest in _find_vite_react_frontends(output_dir):
        frontend_name = os.path.basename(frontend_dir)
        if (os.path.dirname(os.path.abspath(frontend_dir)) == os.path.abspath(output_dir)
                and _besser_compose(output_dir, frontend_dir)):
            entry_file, starts_server = entry
            module = entry_file[:-3]
            return _README_TEMPLATE.format(
                title=_app_title(output_dir, os.path.join(backend_dir, entry_file), app_name),
                backend=backend_name, frontend=frontend_name, module=module,
                start=(f"python {entry_file}" if starts_server
                       else f"python -m uvicorn {module}:app --host 0.0.0.0 --port 8000"),
                dev_address=_dev_server_address(frontend_dir, manifest),
                api_section=_readme_api_section(frontend_dir, frontend_name, module))
    return None


def _root_readme(output_dir: str):
    """The output's README at its root, whatever its case and extension, or None."""
    try:
        names = sorted(os.listdir(output_dir))
    except OSError:
        return None
    return next((os.path.join(output_dir, name) for name in names if name.lower().startswith("readme")), None)


def _served_port(source: str):
    """The port an entry file that runs itself passes to ``uvicorn.run``, or None."""
    found = _re.search(r"uvicorn\.run\([^)]*\bport\s*=\s*(\d+)", source)
    return int(found.group(1)) if found else None


def _backend_readme(output_dir: str, app_name: str):
    """README text for an output that is one FastAPI backend, or None."""
    if os.path.isfile(os.path.join(output_dir, "requirements.txt")) and _backend_entry(output_dir):
        backend_dir = output_dir
    else:
        backend_dir = _find_backend_dir(output_dir)
    if backend_dir is None:
        return None
    for folder, files in _iter_project_dirs(output_dir):
        # Another app (a Next.js or Angular frontend) would make a backend-only README half true.
        inside = os.path.commonpath([os.path.abspath(folder), os.path.abspath(backend_dir)])
        if "package.json" in files and inside != os.path.abspath(backend_dir):
            return None
    entry_file, starts_server = _backend_entry(backend_dir)
    module = entry_file[:-3]
    if not module.isidentifier():
        return None
    port =_served_port(_read_text(os.path.join(backend_dir, entry_file))) if starts_server else None
    start = f"python {entry_file}" if port else f"python -m uvicorn {module}:app --port 8000"
    folder = "" if backend_dir == output_dir else os.path.basename(backend_dir)
    return _BACKEND_README_TEMPLATE.format(
        title=_app_title(output_dir, os.path.join(backend_dir, entry_file), app_name),
        where=f" (`{folder}/`)" if folder else "",
        cd=f"cd {folder}\n" if folder else "", start=start, port=port or 8000, module=module)


def _published_ports(compose_path: str):
    """(service, port on this machine) for each port the app's own services (those with a ``build``)
    publish, a database or cache image being no address to open; None for a file Compose cannot run."""
    try:
        services = (yaml.safe_load(_read_text(compose_path)) or {}).get("services")
    except (yaml.YAMLError, AttributeError):
        return None
    if not isinstance(services, dict):
        return None
    found = []
    for name, service in services.items():
        if not isinstance(service, dict) or not service.get("build"):
            continue
        for entry in service.get("ports") or []:
            if isinstance(entry, dict):
                published = entry.get("published")
            else:  # "8000:8000", "127.0.0.1:8000:8000", "${PORT:-3000}:80"; a bare container port publishes none
                parts = _COMPOSE_DEFAULT_RE.sub(r"\1", str(entry)).split(":")
                published = parts[-2] if len(parts) > 1 else None
            if str(published or "").isdigit():
                found.append((str(name), int(published)))
    return found


def _compose_readme(output_dir: str, app_name: str):
    """README text for an output that one Compose file starts, or None."""
    candidates = [os.path.join(output_dir, name) for name in _COMPOSE_NAMES]
    for folder, files in _iter_project_dirs(output_dir):
        if os.path.dirname(os.path.abspath(folder)) == os.path.abspath(output_dir):
            candidates += [os.path.join(folder, name) for name in files if name in _COMPOSE_NAMES]
    found = [path for path in candidates if os.path.isfile(path)]
    if len(found) != 1:
        return None
    compose_dir = os.path.dirname(found[0])
    folder = "" if os.path.abspath(compose_dir) == os.path.abspath(output_dir) else os.path.basename(compose_dir)
    backend_dir = _find_backend_dir(compose_dir)
    entry = _backend_entry(backend_dir) if backend_dir else None
    ports = _published_ports(found[0])
    if ports is None:
        return None
    rows = "".join(f"| {name} | http://localhost:{port} |\n" for name, port in ports)
    compose = (f"{folder}/" if folder else "") + os.path.basename(found[0])
    return _COMPOSE_README_TEMPLATE.format(
        title=_app_title(output_dir, os.path.join(backend_dir, entry[0]) if entry else "", app_name),
        compose=compose, cd=f"cd {folder}\n" if folder else "",
        addresses=f"\n| Service | Address |\n| --- | --- |\n{rows}" if rows else "",
        vite_note=_COMPOSE_VITE_NOTE if "VITE_API_URL" in _read_text(found[0]) else "")


def _readme_body(text: str) -> str:
    """Digest of a README's words without its heading, which follows the project's name."""
    heading = _README_HEADING_RE.match(text)
    words = text[heading.end() if heading else 0:].split()
    return hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()


def besser_readmes(output_dir: str) -> set[str]:
    """The README BESSER wrote in ``output_dir``, as ``ensure_run_instructions``' ``own_readmes``; empty without one."""
    path = _root_readme(output_dir)
    text = _read_text(path) if path is not None else ""
    return {_readme_body(text)} if README_MARKER in text else set()


def ensure_run_instructions(output_dir: str, app_name: str = "", previous_app_name: str = "",
                            own_readmes: set[str] | None = None) -> list:
    """A README at the output root saying how to run what was generated.

    Shapes, from the files delivered: the backend + Vite frontend deployed by
    ``_ensure_deployment_files``, an app started by one compose file, and a
    FastAPI backend on its own; other outputs get none. A README that carries
    ``README_MARKER`` is BESSER's and is rewritten when the output changes (a
    later run adds a frontend), or removed when no shape fits any more; any
    other README is the user's and is never touched. Returns what it changed.
    ``previous_app_name`` is the name the previous run gave the app, when known.
    ``own_readmes`` (``besser_readmes`` at the start of a run) makes a README the run's
    agent rewrote the agent's, marker or not: one that carries the marker and whose body
    is not in the set loses the marker and stays. What is written here joins the set.
    """
    path = _root_readme(output_dir)
    existing = _read_text(path) if path is not None else ""
    if path is not None and README_MARKER not in existing:
        return []
    if path is not None and own_readmes is not None and _readme_body(existing) not in own_readmes:
        kept = existing.replace(README_MARKER, "").rstrip() + "\n"
        return [f"{os.path.basename(path)} (kept as the agent wrote it)"] if _write_text(path, kept) else []
    # A heading other than the one BESSER wrote last (neutral or the previous name) was edited and stays;
    # BESSER's own follows the project's current name.
    heading = _README_HEADING_RE.match(existing)
    written_by_besser = (NEUTRAL_APP_NAME, readable_name(previous_app_name)[:_MAX_TITLE_CHARS].rstrip())
    if heading and heading.group(1).strip() not in written_by_besser:
        app_name = heading.group(1).strip()
    text = (_two_service_readme(output_dir, app_name) or _compose_readme(output_dir, app_name)
            or _backend_readme(output_dir, app_name))
    if text is None:
        if path is not None:
            try:
                os.remove(path)
            except OSError:
                return []
            return [f"{os.path.basename(path)} (removed: no run instructions fit the output)"]
        return []
    text += f"\n{README_MARKER}\n"
    path = path or os.path.join(output_dir, "README.md")
    if own_readmes is not None:
        own_readmes.add(_readme_body(text))
    if _read_text(path) != text and _write_text(path, text):
        return [os.path.basename(path)]
    return []


def _ensure_dockerignores(output_dir: str) -> list:
    """A ``.dockerignore`` beside every ``Dockerfile`` that copies its whole
    folder and has none: the ones written here and a generator's alike."""
    written: list = []
    for folder, files in _iter_project_dirs(output_dir):
        if "Dockerfile" not in files or ".dockerignore" in files:
            continue
        vite_folders = tuple(os.path.relpath(project, folder).replace("\\", "/")
                             for project, names in _iter_project_dirs(folder) if _uses_vite(project, names))
        content = _dockerignore_for(_read_text(os.path.join(folder, "Dockerfile")), vite_folders)
        if content and _write_text(os.path.join(folder, ".dockerignore"), content):
            written.append(os.path.relpath(os.path.join(folder, ".dockerignore"), output_dir).replace("\\", "/"))
    return written


def rewritten_build_scripts(output_dir: str) -> dict:
    """The ``scripts.build`` :func:`ensure_frontend_scaffold` would write, by frontend
    folder relative to ``output_dir``, where it changes it. Writes nothing."""
    rewritten = {}
    for frontend_dir, manifest in _find_vite_react_frontends(output_dir):
        before = (manifest.get("scripts") or {}).get("build")
        _repair_frontend_manifest(frontend_dir, manifest)  # a fresh parse, never written
        if manifest["scripts"]["build"] != before:
            rel = os.path.relpath(frontend_dir, output_dir).replace("\\", "/")
            rewritten[rel] = manifest["scripts"]["build"]
    return rewritten


def ensure_frontend_scaffold(output_dir: str, app_name: str = "", previous_app_name: str = "",
                             own_readmes: set[str] | None = None) -> list:
    """Make an LLM-authored React frontend actually render, deterministically.

    Writes the build configuration the frontend checklist never asks for: a
    Vite config with ``@vitejs/plugin-react`` (which is also what makes a
    missing ``import React`` harmless), an env-driven API base, a working
    ``build`` script, the two Dockerfiles and a compose file, and a README.
    The frontend image serves the build with nginx, which forwards the paths of
    the Vite config's ``server.proxy`` to the backend (``nginx.conf``, rewritten
    while it carries ``NGINX_MARKER``); an unchanged copy of the earlier
    ``serve -s`` Dockerfile is replaced.
    Any Dockerfile in the output that copies its whole folder gets a
    ``.dockerignore``, whoever wrote it.

    Idempotent, and never overwrites an existing Vite config, Dockerfile,
    ``.dockerignore``, compose file or README - a project that already has one keeps it.
    ``app_name`` is the project's name, for the README title; ``previous_app_name`` the previous run's;
    ``own_readmes`` as in ``ensure_run_instructions``.
    Returns one description per repair, for the run log.
    """
    repairs: list = []
    for frontend_dir, manifest in _find_vite_react_frontends(output_dir):
        label = os.path.relpath(frontend_dir, output_dir).replace("\\", "/")
        label = "" if label == "." else label + "/"

        if _existing_vite_config(frontend_dir) is None:
            # .mjs, not .js: always parsed as ESM whether or not package.json
            # declares "type": "module".
            if _write_text(os.path.join(frontend_dir, "vite.config.mjs"),
                           _VITE_CONFIG_TEMPLATE.format(port=3000, out_dir="dist")):
                repairs.append(f"{label}vite.config.mjs (React automatic JSX runtime)")

        manifest_repairs = _repair_frontend_manifest(frontend_dir, manifest)
        if manifest_repairs and _write_text(
                os.path.join(frontend_dir, "package.json"),
                json.dumps(manifest, indent=2) + "\n"):
            repairs.extend(f"{label}package.json: {item}" for item in manifest_repairs)

        for rel in _rewrite_api_base(frontend_dir):
            repairs.append(f"{label}{rel}: API base reads VITE_API_URL")

        repairs.extend(_ensure_deployment_files(output_dir, frontend_dir, manifest, app_name))
        repairs.extend(_update_compose(output_dir, frontend_dir))
        repairs.extend(_ensure_frontend_server(output_dir, frontend_dir, label))
    repairs.extend(_ensure_dockerignores(output_dir))
    repairs.extend(ensure_run_instructions(output_dir, app_name, previous_app_name, own_readmes))
    return repairs
