"""``besser run``: start the application an output folder holds, or check that it starts.

An application runs in a process group of its own and is stopped with every process it started, however the
command ends: Ctrl-C, a termination signal, a failure or a ``--check`` that is over.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import json
import os
import re
import secrets
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from besser.cli import agent_chat
from besser.cli.config import CONFIG_FILENAME, ConfigError, OutputConfig, load_config
from besser.cli.output import EXIT_FAILED, EXIT_USAGE, TERSE, Result, default_verbosity, failure, plural
from besser.cli.processes import (
    ANSI,
    GRACE_SECONDS,
    OWN_GROUP,
    STOPPED_OUTPUT_SECONDS,
    guarded,
    shell_quoted,
    stop_process_tree,
)

VENV = ".venv"
# In it, written at each installation. It keeps the folder out of version control and of searches.
_INSTALL_MARK = ".gitignore"
# Seconds --check waits for an answer. An agent imports its libraries and trains its classifier before it
# listens (88 s measured on a busy computer); Docker and Maven download and build within that time.
_CHECK_TIMEOUT = 120
_CHECK_TIMEOUT_OF_AGENT = 300
_CHECK_TIMEOUT_WITH_BUILD = 900
# 'docker compose down' waits up to 10 s for each container, then removes the containers and the network.
_COMPOSE_DOWN_SECONDS = 180
_POLL_SECONDS = 0.1
# The end of an application's output that is reported when it fails.
_TAIL_LINES = 20
# "localhost" is either address: Node listens on one of them, Python servers on the first.
_LOCALHOSTS = ("127.0.0.1", "::1")
_COMPOSE_FILES = ("compose.yaml", "compose.yml", "docker-compose.yml", "docker-compose.yaml")
_COMPOSE_PROJECT = "COMPOSE_PROJECT_NAME"
# The error of an import, or of 'python -m'; not a line of the application that only mentions a module.
_NO_MODULE = re.compile(r"^(?:ModuleNotFoundError|.*[/\\]python[^/\\]*): No module named '?([\w.]+)'?")
# What a generated backend logs when it starts on the SQLite file of an earlier model (its database.py).
_OLD_DATABASE = re.compile(r"database (.+) was created from an earlier version of the model")
# What it says when only a person can tell what to do with the records, before it stops.
_NEEDS_MIGRATION = re.compile(r"run 'besser migrate \.'")
# An error in the log of BAF, which answers nothing, or its fallback, and goes on.
_BAF_ERROR = re.compile(r" - BESSER Agentic Framework - ERROR - (.+)")
# What manage.py makemigrations says when the tables may have rows and a new column has no value for them.
_NO_VALUE_FOR_ROWS = re.compile(r"Field '\w+' on model '\w+' not migrated")


class _CannotRun(Exception):
    """The application cannot be started; the message says why and what to do."""


class _NoDocker(_CannotRun):
    """Docker is missing or not running; the message says which."""


@dataclass(frozen=True)
class _Request:
    """What the command line asks for."""

    folder: Path
    port: int | None
    check: bool
    # An empty folder for what a check stores, removed after it; None without --check.
    scratch: Path | None = None
    # Whether the check of a frontend builds it too, as its Dockerfile does: the dev server answers whatever its
    # pages hold.
    builds: bool = False


@dataclass(frozen=True)
class App:
    """How to start one application and how to tell that it has started."""

    what: str  # "the FastAPI backend"
    argv: list[str]
    cwd: Path
    # Run one after the other before ``argv``; each has to succeed.
    before: list[list[str]] = field(default_factory=list)
    env: Mapping[str, str] = field(default_factory=dict)
    # Where it answers HTTP; None for a script, which runs to its end.
    port: int | None = None
    page: str = "/"  # what to open
    probe: str = "/"  # what is requested to see that it answers
    scheme: str = "http"
    # Other ports it listens on: --check waits until something listens on each.
    other_ports: tuple[int, ...] = ()
    # Other addresses to open, in words; --check does not wait for them.
    also: tuple[str, ...] = ()
    # Whether --check also requests the list of each class, which reads its table.
    lists_classes: bool = False
    # What pip installs for it; empty when --install has nothing to do.
    packages: tuple[str, ...] = ()
    # Removes what outlives the process (containers), once it has stopped.
    cleanup: list[str] | None = None
    check_timeout: float = _CHECK_TIMEOUT
    warnings: tuple[str, ...] = ()
    # How to run 'besser migrate' for a backend in a container, which has no 'besser'.
    migration: str = ""

    @property
    def address(self) -> str | None:
        return f"{self.scheme}://localhost:{self.port}{self.page}" if self.port else None

    @property
    def checked_addresses(self) -> list[str]:
        """Where it answers once it has started."""
        others = [f"localhost:{port}" for port in self.other_ports]
        return [self.address, *others] if self.address else others


# ── what an output folder holds ─────────────────────────────────────────────

def _venv_python(folder: Path) -> Path:
    return folder / VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _python(folder: Path) -> str:
    """The Python of the output's own environment (``--install``), else the one running besser."""
    own = _venv_python(folder)
    return str(own.absolute()) if own.is_file() else sys.executable


def _python_env(python: str) -> dict[str, str]:
    """What activating the environment of ``python`` sets: BAF starts ``streamlit`` by name."""
    return {"PATH": os.pathsep.join([os.path.dirname(python), os.environ.get("PATH", "")]),
            # Printed as it happens, and in the encoding it is read in.
            "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}


def _requirements(folder: Path) -> tuple[str, ...]:
    path = folder / "requirements.txt"
    return ("-r", str(path.absolute())) if path.is_file() else ()


def _has_new_requirements(folder: Path, app: App) -> bool:
    """Whether the ``requirements.txt`` of ``app`` changed since ``--install`` installed it in the output's ``.venv``."""
    made = folder / VENV / _INSTALL_MARK
    return app.packages[:1] == ("-r",) and made.is_file() and made.stat().st_mtime < Path(app.packages[1]).stat().st_mtime


def _tool(name: str, needs: str) -> str:
    """The path of the program ``name``: on Windows ``npm`` is a ``.cmd`` file, which only its full name starts."""
    path = shutil.which(name)
    if path is None:
        raise _CannotRun(f"{needs}, and '{name}' is not on the PATH")
    return path


def _fastapi(module: str, what: str) -> Callable[[_Request], App | None]:
    def plan(request: _Request) -> App | None:
        if not (request.folder / f"{module}.py").is_file():
            return None
        port = request.port or 8000
        python = _python(request.folder)
        env = _python_env(python)
        if request.scratch:
            env["DATABASE_URL"] = f"sqlite:///{(request.scratch / 'check.db').as_posix()}"
        # Through uvicorn: the file's own main block takes no port (rest_api.py) or listens on every
        # network interface (main_api.py).
        return App(what, [python, "-m", "uvicorn", f"{module}:app", "--host", _LOCALHOSTS[0], "--port", str(port)],
                   request.folder, env=env, port=port, page="/docs", probe="/openapi.json", lists_classes=True,
                   packages=_requirements(request.folder))
    return plan


# The settings of a check: those of the project, with a database of its own whose tables are made from the
# models. The project's migrations are for its database, and are neither read nor written.
_DJANGO_CHECK_SETTINGS = '''\
from {settings} import *

DATABASES = {{"default": {{"ENGINE": "django.db.backends.sqlite3", "NAME": {database!r}}}}}


class _NoMigrations:
    def __contains__(self, app):
        return True

    def __getitem__(self, app):
        return None


MIGRATION_MODULES = _NoMigrations()
'''
# Opens the admin's list of each model, which reads its table.
_DJANGO_CHECK_LISTS = '''\
import sys
import traceback

from django.contrib import admin
from django.contrib.auth import get_user_model
from django.test import Client
from django.urls import reverse

user = get_user_model()(is_active=True, is_staff=True, is_superuser=True)
user.save()
client = Client(SERVER_NAME="localhost")
client.force_login(user)
for model in admin.site._registry:
    page = reverse(f"admin:{model._meta.app_label}_{model._meta.model_name}_changelist")
    try:
        client.get(page)
    except Exception:
        traceback.print_exc()
        sys.exit(f"GET {page} fails")
'''


def _django(request: _Request) -> App | None:
    # The project is a folder of the output, named by the generator's project_name.
    project = next((path.parent for path in [request.folder / "manage.py",
                                             *sorted(request.folder.glob("*/manage.py"))] if path.is_file()), None)
    if project is None:
        return None
    if _compose_file(project):  # generated with containerization: its settings name the database container
        env = {}
        if request.scratch:
            project = _copy_without_data(project, request.scratch)
            # The Compose file asks for these; the database of the check is new, so any value will do.
            env = {name: secrets.token_urlsafe(50) for name in ("POSTGRES_PASSWORD", "DJANGO_SECRET_KEY")}
        return _compose(_Request(project, request.port, request.check), "the Django project", page="/admin/",
                        main_service="web", env=env)
    port = request.port or 8000
    python = _python(request.folder)
    manage = [python, "manage.py"]
    env = _python_env(python)
    before = [[*manage, "makemigrations", "--noinput"], [*manage, "migrate", "--noinput"]]
    if request.scratch:
        settings = re.search(r"""DJANGO_SETTINGS_MODULE['"], *['"]([\w.]+)""",
                             (project / "manage.py").read_text(encoding="utf-8"))
        if settings is None:
            raise _CannotRun(f"{(project / 'manage.py').as_posix()} does not name its settings "
                             "(DJANGO_SETTINGS_MODULE), so --check cannot give it a database of its own")
        (request.scratch / "besser_check_settings.py").write_text(_DJANGO_CHECK_SETTINGS.format(
            settings=settings[1], database=str(request.scratch / "check.db")), encoding="utf-8")
        (request.scratch / "besser_check_lists.py").write_text(_DJANGO_CHECK_LISTS, encoding="utf-8")
        env.update(DJANGO_SETTINGS_MODULE="besser_check_settings",
                   PYTHONPATH=os.pathsep.join(filter(None, [str(request.scratch), os.environ.get("PYTHONPATH")])))
        before = [[*manage, "migrate", "--run-syncdb", "--noinput"],
                  [*manage, "shell", "-c", "import besser_check_lists"]]
    return App("the Django project", [*manage, "runserver", "--noreload", f"{_LOCALHOSTS[0]}:{port}"], project,
               before=before, env=env, port=port, page="/admin/", probe="/admin/login/",
               packages=_requirements(project))


def _copy_without_data(project: Path, scratch: Path) -> Path:
    """A copy in ``scratch`` of a containerized Django project, whose containers write in its folder: without
    its database and migrations. Its database container keeps its data in a volume, removed with it."""
    def left_out(folder: str, names: list[str]) -> list[str]:
        where = Path(folder).relative_to(project)
        if where.name == "migrations" and len(where.parts) == 2:
            return [name for name in names if name[0].isdigit()]
        return {".": [VENV], "data": ["db"]}.get(where.as_posix(), [])

    copy = scratch / project.name
    shutil.copytree(project, copy, ignore=left_out)
    file = _compose_file(copy)
    # Without the name of the folder it is a volume of Docker's. The folder would belong to the container's user,
    # and could not be removed.
    file.write_text(file.read_text(encoding="utf-8").replace("./data/db:", ""), encoding="utf-8")
    return copy


def _agent(request: _Request) -> App | None:
    config_file = request.folder / "config.yaml"
    sources = {path: path.read_text(encoding="utf-8", errors="replace") for path in sorted(request.folder.glob("*.py"))}
    sources = {path: source for path, source in sources.items() if re.search(r"^\s+agent\.run\(", source, re.MULTILINE)}
    if not sources or not config_file.is_file():
        return None
    if len(sources) > 1:
        raise _CannotRun(f"{request.folder.as_posix()} holds several agents: "
                         f"{', '.join(path.name for path in sources)}; keep one per folder")
    if request.port:
        raise _CannotRun(f"an agent takes no --port: set platforms.websocket.port in {config_file.as_posix()}")
    (path, source), = sources.items()
    from besser.generators.agents.agent_dependencies import baf_requirements

    try:
        packages = baf_requirements(source)
    except SyntaxError as exc:
        raise _CannotRun(f"{path.as_posix()}: line {exc.lineno}: {exc.msg}") from exc
    python = _python(request.folder)
    port, also, warnings = None, (), ()
    if "use_websocket_platform(" in source:
        port, chat_port = _agent_ports(config_file)
        if "use_ui=True" in source and not _listens(chat_port):
            also = (f"chat page http://localhost:{chat_port}",)
        elif "use_ui=True" in source:
            warnings = (f"port {chat_port} is in use, so the agent's chat page cannot open: set "
                        f"platforms.websocket.streamlit.port in {config_file.as_posix()}"
                        + (" (on macOS, AirPlay Receiver listens on port 5000)"
                           if sys.platform == "darwin" and chat_port == 5000 else ""),)
    elif request.check:
        raise _CannotRun(f"{path.as_posix()} has no websocket, so --check cannot tell whether it has started")
    # Streamlit asks for an email address the first time it runs, unless it is headless.
    env = {**_python_env(python), "STREAMLIT_SERVER_HEADLESS": "true"}
    return App("the agent", [python, path.name], request.folder, env=env, port=port, page="", scheme="ws",
               packages=packages, also=also, warnings=warnings, check_timeout=_CHECK_TIMEOUT_OF_AGENT)


def _agent_ports(config_file: Path) -> tuple[int, int]:
    """The websocket's and the chat page's port. The file holds keys: no message quotes it."""
    import yaml

    try:
        config = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
        websocket = (config.get("platforms") or {}).get("websocket") or {}
        return int(websocket.get("port", 8765)), int((websocket.get("streamlit") or {}).get("port", 5000))
    except yaml.MarkedYAMLError as exc:
        line = f" (line {exc.problem_mark.line + 1})" if exc.problem_mark else ""
        raise _CannotRun(f"{config_file.as_posix()} is not a YAML file{line}") from None
    except (AttributeError, TypeError, ValueError, yaml.YAMLError):
        raise _CannotRun(f"{config_file.as_posix()}: platforms.websocket.port and platforms.websocket.streamlit.port "
                         "must be numbers") from None


NPM_INSTALL = ("install", "--no-fund", "--no-audit")
_NPM_INSTALLED = Path("node_modules", ".package-lock.json")  # npm writes it when it installs


def has_new_packages(frontend: Path) -> bool:
    """Whether the ``package.json`` of ``frontend``, where npm has installed packages, changed since then."""
    installed = frontend / _NPM_INSTALLED
    return installed.is_file() and installed.stat().st_mtime < (frontend / "package.json").stat().st_mtime


def _react(request: _Request) -> App | None:
    try:
        package = json.loads((request.folder / "package.json").read_text(encoding="utf-8"))
        if "vite" not in package["scripts"]["dev"]:
            return None
    except (FileNotFoundError, KeyError, TypeError):  # no package.json, or one without a 'dev' script
        return None
    except (OSError, ValueError) as exc:
        raise _CannotRun(f"{(request.folder / 'package.json').as_posix()} cannot be read "
                         f"({type(exc).__name__}: {exc})") from exc
    npm = _tool("npm", "the React app needs Node.js (https://nodejs.org)")
    port = request.port or 3000
    current = (request.folder / _NPM_INSTALLED).is_file() and not has_new_packages(request.folder)
    before = [] if current else [[npm, *NPM_INSTALL]]
    if request.builds:
        before.append([npm, "run", "build", "--", "--emptyOutDir", "--outDir", str(request.scratch / "frontend")])
    return App("the React app", [npm, "run", "dev", "--", "--port", str(port), "--strictPort"], request.folder,
               before=before, port=port)


def _spring(request: _Request) -> App | None:
    pom = request.folder / "pom.xml"
    if not pom.is_file():
        return None
    home = os.environ.get("JAVA_HOME")
    java = shutil.which("java", path=os.path.join(home, "bin") if home else None)
    # macOS has a 'java' that only says that there is none.
    if java is None or subprocess.run([java, "-version"], capture_output=True, check=False).returncode != 0:
        version = re.search(r"<java\.version>([\w.]+)<", pom.read_text(encoding="utf-8", errors="replace"))
        raise _CannotRun(f"the Spring Boot backend needs a JDK{f' ({version[1]} or later)' if version else ''}: "
                         "there is no 'java' in JAVA_HOME or on the PATH")
    wrapper = (request.folder / ("mvnw.cmd" if os.name == "nt" else "mvnw")).absolute()
    if not wrapper.is_file():
        maven = [_tool("mvn", "the Spring Boot backend needs Maven")]
    else:
        maven = [str(wrapper)] if os.name == "nt" else ["sh", str(wrapper)]
    port = request.port or 8080
    return App("the Spring Boot backend",
               [*maven, "spring-boot:run", f"-Dspring-boot.run.arguments=--server.port={port}"], request.folder,
               port=port, check_timeout=_CHECK_TIMEOUT_WITH_BUILD)


# The packages of the imports a generated circuit can have, besides qiskit.
_QISKIT_PACKAGES = {"qiskit_aer": "qiskit-aer", "qiskit_ibm_runtime": "qiskit-ibm-runtime",
                    "quobly_alloy": "quobly-alloy"}


def _qiskit(request: _Request) -> App | None:
    circuit = request.folder / "qiskit_circuit.py"
    if not circuit.is_file():
        return None
    if request.port:
        raise _CannotRun("a circuit takes no --port: it is a script, which prints its counts and ends")
    source = circuit.read_text(encoding="utf-8", errors="replace")
    python = _python(request.folder)
    return App("the circuit", [python, circuit.name], request.folder, env=_python_env(python),
               packages=("qiskit", *(package for module, package in _QISKIT_PACKAGES.items() if module in source)))


def _compose_file(folder: Path) -> Path | None:
    return next((folder / name for name in _COMPOSE_FILES if (folder / name).is_file()), None)


def _is_web_app(folder: Path) -> bool:
    """Whether ``folder`` has the files of a web app: a Compose file beside its two parts."""
    return (folder / "frontend").is_dir() and _compose_file(folder) is not None


def migration_in_docker(folder: Path) -> str:
    """How the records of the web app in ``folder`` are kept when Docker has its database in a volume."""
    where = "this folder" if folder == Path() else folder.as_posix()
    # 'create': 'besser run' removes the containers when it ends, and 'cp' needs one. It starts nothing.
    return (f"To keep the records, which Docker has in a volume, stop the app and run in {where}:\n"
            "  docker compose create backend\n"
            "  docker compose cp backend:/app/data/. backend/data\n"
            "  besser migrate backend\n"
            "  docker compose cp backend/data/. backend:/app/data\n"
            "The second line replaces files of the same name in backend/data. 'besser migrate' can ask for answers: "
            "run the last line once it has migrated, then start the app again.")


# The folders of a web app's parts -> the generator whose output each is.
_WEB_APP_PARTS = {"backend": "backend", "frontend": "react"}


def _web_app(request: _Request) -> App | None:
    return _compose(request, "the web app", main_service="frontend",
                    without_docker=[request.folder / name for name in _WEB_APP_PARTS],
                    migration=migration_in_docker(request.folder))


def _compose(request: _Request, what: str = "the Docker Compose application", page: str = "/",
             main_service: str | None = None, without_docker: Sequence[Path] = (),
             env: Mapping[str, str] | None = None, migration: str = "") -> App | None:
    file = _compose_file(request.folder)
    if file is None:
        return None
    parts = ("run each part in a terminal of its own: "
             + " and ".join(f"'besser run {shell_quoted(path.as_posix())}'" for path in without_docker))
    if request.port:
        raise _CannotRun(f"{what} takes no --port: its ports are in {file.as_posix()}"
                         + (f"; to give one, {parts}" if without_docker else ""))
    instead = f"; without Docker, {parts}" if without_docker else ""
    start = request.folder / "start.py"  # an app of BESSER 9.0 has none; it runs until Ctrl-C, so it is no check
    if without_docker and start.is_file() and not request.check:
        command = _command_line(["python" if os.name == "nt" else "python3", start.as_posix()])
        instead = f"; without Docker, '{command}' installs what the app needs and starts it"
    try:
        docker = shutil.which("docker")
        if docker is None:
            raise _NoDocker(f"{what} needs Docker, and 'docker' is not on the PATH")
        config = subprocess.run([docker, "compose", "config", "--format", "json"], cwd=request.folder, check=False,
                                capture_output=True, text=True, encoding="utf-8", errors="replace",
                                env={**os.environ, **(env or {})})
        if config.returncode != 0:
            raise _CannotRun(f"{file.as_posix()}: docker compose refuses it: {_last_line(config.stderr)}")
        server = subprocess.run([docker, "version", "--format", "{{.Server.Version}}"], check=False,
                                capture_output=True, text=True, encoding="utf-8", errors="replace")
        if server.returncode != 0:
            raise _NoDocker(f"{what} needs Docker, which is not running: {_last_line(server.stderr)}")
    except _CannotRun as exc:
        if isinstance(exc, _NoDocker) and without_docker and request.check:
            raise  # run() checks the parts
        raise _CannotRun(f"{exc}{instead}") from None
    model = json.loads(config.stdout)
    published = {name: [int(entry["published"]) for entry in service.get("ports") or ()
                        if str(entry.get("published", "")).isdigit() and entry.get("protocol", "tcp") == "tcp"]
                 for name, service in (model.get("services") or {}).items()}
    ports = [port for of_service in published.values() for port in of_service]
    if request.check and not ports:
        raise _CannotRun(f"{file.as_posix()} publishes no port, so --check cannot tell whether it has started")
    main = next(iter(published.get(main_service or "") or ()), None)
    mounts = ((model.get("services") or {}).get("backend") or {}).get("volumes") or ()
    if not any(mount.get("type") == "volume" for mount in mounts):  # a folder of yours is there without Docker too
        migration = ""
    env, down = dict(env or {}), [docker, "compose", "down"]
    if request.check:  # a project of its own: the containers, images and data of yours are left alone
        # Not --project-name: with it 'down' does not read the file, and leaves the images of a failed build.
        env[_COMPOSE_PROJECT] = f"besser-check-{os.getpid()}"
        down += ["--volumes", "--rmi", "local"]
        # A volume with a name of its own is the same one in every project, and 'down --volumes' removes it
        # whoever made it (Docker Compose 2 and 5.0; 5.7 looks). An external one is never removed.
        for key, volume in (model.get("volumes") or {}).items():
            if (not volume.get("external") and volume["name"] != f"{model['name']}_{key}"
                    and subprocess.run([docker, "volume", "inspect", volume["name"]], check=False,
                                       capture_output=True).returncode == 0):
                raise _CannotRun(f"{file.as_posix()} names the volume {volume['name']} itself, and it exists: --check "
                                 "would run on your data and remove it; run it without --check, or take the name out")
    return App(what, [docker, "compose", "up", "--build"], request.folder, env=env, port=main, page=page, probe=page,
               other_ports=tuple(port for port in ports if port != main), cleanup=down,
               check_timeout=_CHECK_TIMEOUT_WITH_BUILD, migration=migration)


def _last_line(text: str) -> str:
    lines = ANSI.sub("", text).strip().splitlines()
    return lines[-1].strip() if lines else "no message"


# Generator id -> the application in its output (None: its files are not there). Also the order in which the
# files of a folder without a record are recognised: a web app before the backend it contains.
_PLANS: dict[str, Callable[[_Request], App | None]] = {
    "web_app": _web_app,
    "backend": _fastapi("main_api", "the FastAPI backend"),
    "rest_api": _fastapi("rest_api", "the REST API"),
    "django": _django,
    "agent": _agent,
    "react": _react,
    "spring": _spring,
    "qiskit": _qiskit,
    "docker_compose": _compose,
}
# How the folder of each is recognised. A web app is a Compose file beside its two parts.
_BY_FILES = [generator_id for generator_id in _PLANS if generator_id != "web_app"]


def _generator_of(folder: Path) -> str | None:
    """The id of the generator that wrote ``folder``, from its record; None without one, or without a registry
    entry for it."""
    from besser.generators.regeneration import RECORD_FILENAME
    from besser.generators.registry import all_generators

    try:
        recorded = json.loads((folder / RECORD_FILENAME).read_text(encoding="utf-8"))["generator"]
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise _CannotRun(f"{(folder / RECORD_FILENAME).as_posix()} cannot be read "
                         f"({type(exc).__name__}: {exc})") from exc
    return next((spec.id for spec in all_generators() if spec.class_path.partition(":")[2] == recorded), None)


def _plan(request: _Request, generator_id: str | None) -> App:
    from besser.generators.registry import GENERATORS

    folder = request.folder.as_posix()
    if generator_id in _PLANS:
        app = _PLANS[generator_id](request)
        if app is None:
            raise _CannotRun(f"{folder} is the output of '{generator_id}', and the files that start it are missing: "
                             "generate it again")
        return app
    spec = next((spec for spec in GENERATORS if spec.id == generator_id), None)
    if spec is not None:
        raise _CannotRun(f"{folder} is the output of '{spec.id}' ({spec.summary}), which 'besser run' does not start: "
                         f"it starts the output of {', '.join(_PLANS)}")
    if _is_web_app(request.folder):
        return _web_app(request)
    for known in _BY_FILES:
        app = _PLANS[known](request)
        if app is not None:
            return app
    raise _CannotRun(f"{folder} holds nothing 'besser run' starts: it starts the output of {', '.join(_PLANS)}")


def _functions_not_run(folder: Path) -> tuple[str, ...]:
    """The warning that functions of extensions.py do not run yet. The app cannot give it: it was generated before them."""
    from besser.generators.backend.api_generator import functions_not_run

    return tuple(f"{(part / 'extensions.py').as_posix()} has functions that run by their name, and the app was generated "
                 "before them: they do not run until you generate it again ('besser apply')"
                 for part in (folder, folder / "backend") if functions_not_run(str(part)))


def _find_output(output: str | None, config_path: str, command: str,
                 is_for: Callable[[OutputConfig], bool]) -> tuple[Path, str | None]:
    """The folder ``command`` works on and the generator besser.toml says wrote it: ``output`` is the name of an
    output of besser.toml or a folder; without it, the only output that ``is_for`` the command."""
    outputs: list[OutputConfig] = []
    try:
        outputs = load_config(config_path)
    except ConfigError as exc:
        if output is None and not Path(config_path).exists():
            raise _CannotRun(f"no {config_path} here: name the output folder to {command}") from None
        given = config_path != CONFIG_FILENAME or Path(config_path).exists()
        if output is None or (given and not Path(output).is_dir()):
            raise _CannotRun(str(exc)) from exc
    if output is None:
        suitable = [entry for entry in outputs if is_for(entry)]
        if len(suitable) != 1:
            names = ", ".join(f"{entry.name} ({entry.generator})" for entry in suitable or outputs)
            raise _CannotRun(f"{config_path} has several outputs to {command}, name one: {names}" if suitable else
                             f"{config_path} has no output to {command}: {names}")
        named = suitable[0]
    else:
        named = next((entry for entry in outputs if entry.name == output), None)
    if named is None:
        folder = Path(output)
        if not folder.is_dir():
            known = f", and {config_path} has no output of that name (it has: " \
                    f"{', '.join(entry.name for entry in outputs)})" if outputs else ""
            raise _CannotRun(f"{output}: no such folder{known}")
        return folder, None
    folder = Path(named.output_dir)
    if not folder.is_dir():
        raise _CannotRun(f"{named.output_dir} is not generated yet: run "
                         f"'{_besser('build', named.name, config_path)}' first")
    return folder, named.generator


def _is_runnable(output: OutputConfig) -> bool:
    if output.generator in _PLANS:
        return True
    from besser.generators.registry import GENERATORS

    # A generator of the project's own: by the files it wrote.
    folder = Path(output.output_dir)
    if any(spec.id == output.generator for spec in GENERATORS) or not folder.is_dir():
        return False
    try:
        _plan(_Request(folder, None, False), None)
    except _CannotRun:
        return False
    return True


# ── starting, watching and stopping it ──────────────────────────────────────

class _Interrupt:
    """Whether the run was asked to stop. A handler that only sets this, instead of raising, cannot cut the
    stopping of the processes short."""

    requested = False


@contextlib.contextmanager
def _interruptible() -> Iterator[_Interrupt]:
    """Ctrl-C, a termination and a closed terminal set the ``_Interrupt``. An ignored signal stays ignored:
    ``nohup besser run`` survives its terminal."""
    interrupt = _Interrupt()

    def request(_signum: int, _frame: Any) -> None:
        interrupt.requested = True

    numbers = [getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGBREAK") if hasattr(signal, name)]
    previous = {number: signal.signal(number, request) for number in numbers
                if signal.getsignal(number) is not signal.SIG_IGN}
    try:
        yield interrupt
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


class _Process:
    """A command in a process group of its own, whose output is passed on as it comes and its end kept."""

    def __init__(self, argv: Sequence[str], cwd: Path, env: Mapping[str, str], echo: bool):
        self.tail: collections.deque[str] = collections.deque(maxlen=_TAIL_LINES)
        self.old_database: str | None = None  # the file it says an earlier model made
        self.needs_migration = False
        self.problems: list[str] = []  # the exceptions and errors an agent logs, and goes on
        self.exceptions: list[str] = []  # those of them it logs with a traceback
        self._popen = subprocess.Popen(list(argv), cwd=cwd, env={**os.environ, **env}, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                       encoding="utf-8", errors="replace", **OWN_GROUP)
        self.echo = echo
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        # Not through sys.stderr where that is a file: a write its reader does not take would keep it locked, and
        # besser could neither say anything nor end.
        try:
            stderr = open(sys.stderr.fileno(), "w", encoding=sys.stderr.encoding, errors="replace", closefd=False)
        except (AttributeError, OSError, ValueError):
            stderr = sys.stderr
        in_traceback = False
        for line in self._popen.stdout:
            text = ANSI.sub("", line).rstrip()
            self.tail.append(text)
            if text.startswith("Traceback (most recent call last)"):
                in_traceback = True
            elif in_traceback and text and not text[0].isspace():
                in_traceback = False
                self.problems.append(text)
                self.exceptions.append(text)
            elif (match := _BAF_ERROR.search(text)) and not text.endswith("exception:"):
                self.problems.append(match[1])
            if match := _OLD_DATABASE.search(line):
                self.old_database = match[1]
            self.needs_migration = self.needs_migration or bool(_NEEDS_MIGRATION.search(line))
            if self.echo:
                with contextlib.suppress(OSError, ValueError):  # the reader of besser's own output is gone
                    stderr.write(line)
                    stderr.flush()

    @property
    def pid(self) -> int:
        return self._popen.pid

    @property
    def exit_code(self) -> int | None:
        return self._popen.poll()

    def wait(self, interrupt: _Interrupt | None = None, timeout: float | None = None) -> int | None:
        """Its exit status; None when it still runs after ``timeout`` seconds or once ``interrupt`` asks to stop."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.exit_code is None:
            if (interrupt and interrupt.requested) or (deadline and time.monotonic() > deadline):
                return None
            time.sleep(_POLL_SECONDS)
        return self.exit_code

    def stop(self) -> None:
        """End it and every process it started: asked to first (POSIX), then killed."""
        if os.name != "nt":
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self._popen.pid, signal.SIGTERM)
            self.wait(timeout=GRACE_SECONDS)
        stop_process_tree(self._popen)
        self._popen.wait()
        self._reader.join(STOPPED_OUTPUT_SECONDS)


def _is_full(stream: Any) -> bool:
    """Whether a write to ``stream`` would wait for its reader (POSIX)."""
    try:
        return os.name != "nt" and not select.select([], [stream], [], 0)[1]
    except (OSError, ValueError):  # not a file, or closed
        return False


def _listens(port: int) -> bool:
    """Whether anything accepts connections on ``port`` of this computer."""
    for host in _LOCALHOSTS:
        with contextlib.suppress(OSError), socket.create_connection((host, port), timeout=1):
            return True
    return False


def _serves(port: int) -> bool:
    """Whether a server is behind ``port``. Docker accepts a connection to a published port before the
    container listens, and then closes it: a connection that stays open has reached the server."""
    for host in _LOCALHOSTS:
        with contextlib.suppress(OSError), socket.create_connection((host, port), timeout=1) as connection:
            try:
                return bool(connection.recv(1))
            except TimeoutError:  # the server waits for the client to speak
                return True
    return False


def _http_get(port: int, path: str) -> tuple[int | None, bytes]:
    """The status and the body a GET of ``path`` gets; no status without an HTTP answer."""
    import http.client  # only a run needs it: every command imports this module

    for host in _LOCALHOSTS:
        connection = http.client.HTTPConnection(host, port, timeout=5)
        try:
            connection.request("GET", path)
            response = connection.getresponse()
            return response.status, response.read()
        except (OSError, http.client.HTTPException):
            continue
        finally:
            connection.close()
    return None, b""


def _not_started(app: App) -> str | None:
    """What ``app`` does not answer yet; None once it has started. An agent answers a plain GET with 426
    (Upgrade Required), which opens no conversation."""
    if app.port:
        status, _ = _http_get(app.port, app.probe)
        if status is None:
            return f"no answer on port {app.port}"
        if status >= 500:
            return f"GET http://localhost:{app.port}{app.probe} answers {status}"
    silent = [str(port) for port in app.other_ports if not _serves(port)]
    return f"nothing listens on port {', '.join(silent)}" if silent else None


def _read_lists(port: int) -> tuple[str | None, list[str]]:
    """The first class whose list a generated API does not answer, in words, and the lists it refuses without a
    sign-in. The route of a list is /<class>/, tagged with the class."""
    refused = []
    status, schema = _http_get(port, "/openapi.json")
    paths = json.loads(schema)["paths"] if status == 200 else {}  # your code can turn it off
    for path, operations in paths.items():
        if path in [f"/{tag.lower()}/" for tag in operations.get("get", {}).get("tags", ())]:
            status, body = _http_get(port, path)
            if status is None or status >= 500:
                said = f": {_last_line(body.decode(errors='replace'))}" if body else ""
                return (f"GET http://localhost:{port}{path} "
                        + (f"answers {status}{said}" if status else "has no answer")), refused
            if status in (401, 403):
                refused.append(f"GET {path} answers {status}")
    return None, refused


def _command_line(argv: Sequence[str]) -> str:
    return " ".join(shell_quoted(argument) for argument in argv)


def _besser(command: str, output: str | None, config_path: str) -> str:
    """The besser command line that runs ``command`` on ``output`` with the configuration in use."""
    config = ["-c", config_path] if config_path != CONFIG_FILENAME else []
    return _command_line(["besser", command, *([output] if output else []), *config])


class _Run:
    """One run of an application, from its installation to its ``Result``."""

    def __init__(self, args: argparse.Namespace, folder: Path, app: App, interrupt: _Interrupt):
        self.args, self.folder, self.app, self.interrupt = args, folder, app, interrupt
        quiet = getattr(args, "quiet", False)
        self.said = not quiet
        # A check's caller reads its verdict; the output is reported when it fails.
        self.echo = not quiet and (not args.check or getattr(args, "verbose", False) or default_verbosity() != TERSE)
        # Without --json they are said before the start: a run may last for hours.
        self.result = Result(command="run", warnings=list(app.warnings) if getattr(args, "json", False) else [], data={
            "output_dir": folder.as_posix(), "app": app.what, "run": _command_line(app.argv),
            "cwd": app.cwd.as_posix(), "address": app.address,
            "other_addresses": [*app.checked_addresses[1 if app.address else 0:], *app.also], "check": args.check,
            "answered": False, "output_tail": []})

    def say(self, line: str) -> None:
        if self.said and not (self.interrupt.requested and _is_full(sys.stderr)):
            with contextlib.suppress(OSError, ValueError):  # a closed terminal must not prevent the cleaning up
                print(line, file=sys.stderr, flush=True)

    def _start(self, argv: Sequence[str]) -> _Process:
        self.say(f"$ {_command_line(argv)}   (in {self.app.cwd.as_posix()})")
        try:
            return _Process(argv, self.app.cwd, self.app.env, self.echo)
        except OSError as exc:
            raise _CannotRun(f"cannot start {argv[0]}: {exc}") from exc

    def _failed(self, message: str, tail: Sequence[str], exit_code: int = EXIT_FAILED) -> Result:
        result = self.result
        result.exit_code = exit_code
        result.errors.append(message)
        result.data["output_tail"] = list(tail)
        result.text = "" if self.echo else "\n".join(tail)
        return result

    def _ended(self, process: _Process, message: str, installing: bool = False) -> Result:
        """The failure of a process that ended by itself: a missing package is named with what installs it."""
        process.stop()  # what it started, and the rest of its output
        tail = list(process.tail)
        missing = next((match[1] for line in reversed(tail) if (match := _NO_MODULE.search(line))), None)
        if missing and self.app.packages and not installing:
            python = self.app.argv[0]
            message = f"{self.app.what} needs the Python module '{missing}', which {python} does not have"
            pip = [python, "-m", "pip", "install"]
            if self.args.install:
                return self._failed(f"{message}, and the packages just installed do not contain it: correct the "
                                    f"import, or add its package with '{_command_line(pip)} PACKAGE'", tail)
            message += (f": '{_besser('run', self.args.output, self.args.config)} --install' installs its packages in "
                        f"{(self.folder / VENV).as_posix()}")
            if python == sys.executable:
                message += f", '{_command_line([*pip, *self.app.packages])}' in the environment in use"
            return self._failed(message, tail, EXIT_USAGE)
        message += f" (exit status {process.exit_code})"
        if any(_NO_VALUE_FOR_ROWS.search(line) for line in tail):
            made = [path.as_posix() for path in (self.app.cwd / "db.sqlite3",
                                                 *sorted(self.app.cwd.glob("*/migrations/[0-9]*.py"))) if path.is_file()]
            message += (": the tables were made from an earlier version of the model, and Django needs a value for "
                        "the new column in the rows they may have. To start with an empty database (its data is "
                        f"lost), delete {', '.join(made)}; to keep the data, run "
                        f"'{_command_line([*self.app.argv[:2], 'makemigrations'])}' in {self.app.cwd.as_posix()}, "
                        "which asks for the value")
        return self._failed(message, tail)

    def step(self, argv: Sequence[str], installing: bool = False) -> Result | None:
        """Run a command to its end; the result to return when it fails or the run is stopped."""
        process = self._start(argv)
        with guarded(process.pid, self.app.cwd, self.app.env):
            try:
                code = process.wait(self.interrupt)
            finally:
                process.stop()
        if code is None:
            return self._stopped()
        return self._ended(process, f"'{_command_line(argv)}' failed", installing) if code else None

    def _stopped(self) -> Result:
        if self.args.check:
            return self._failed("stopped before the check was over", [])
        self.result.text = f"Stopped {self.app.what}."
        return self.result

    def start(self) -> Result:
        """Start the application and stay with it until it ends, is stopped or, with ``--check``, answers."""
        app = self.app
        started = time.monotonic()
        data = app.cwd / "data"
        # The generated database.py makes this folder for any SQLite database, also for the check's own.
        made_data = self.args.check and app.lists_classes and not data.exists()
        log = app.cwd / "application.log"  # BAF's
        made_log = self.args.check and app.scheme == "ws" and not log.exists()
        process = self._start(app.argv)
        with guarded(process.pid, app.cwd, app.env, app.cleanup):
            try:
                result = self._watch(process, started)
            finally:
                process.stop()
                if made_data:
                    with contextlib.suppress(OSError):  # it was not made, or holds something
                        data.rmdir()
                if made_log:
                    log.unlink(missing_ok=True)
                if app.cleanup:
                    self._clean_up(app.cleanup)
        return result

    def _watch(self, process: _Process, started: float) -> Result:
        app, check = self.app, self.args.check
        deadline = started + (self.args.timeout or app.check_timeout) if check else None
        serves = bool(app.port or app.other_ports)
        waiting_for = "it has not ended"
        while (code := process.exit_code) is None:
            if self.interrupt.requested:
                return self._stopped()
            if app.migration and process.needs_migration:  # the other containers go on without the backend
                process.stop()
                return self._failed(f"the backend of {app.what} did not start: its records do not fit the changed "
                                    f"model. {app.migration}", process.tail)
            if serves and not self.result.data["answered"]:
                waiting_for = _not_started(app)
                # Still running: what answers is this application.
                if waiting_for is None and process.exit_code is None:
                    self.result.data["answered"] = True
                    if check:
                        broken, refused = _read_lists(app.port) if app.lists_classes else (None, [])
                        if broken:
                            process.stop()
                            return self._failed(f"{app.what} started, and {broken}", process.tail)
                        if refused:
                            one = len(refused) == 1
                            self.result.warnings.append(
                                f"{plural(len(refused), 'class list')} {'was' if one else 'were'} not read, because "
                                f"{'it needs' if one else 'they need'} a sign-in ({refused[0]})")
                        return self._converse(process, started) if self.args.say else self._succeeded(started)
                    stops = f"{agent_chat.QUIT}, Ctrl-D or Ctrl-C stop" if self.args.chat else "Ctrl-C stops"
                    self.say(f"Started: {', '.join([*app.checked_addresses, *app.also])} ({stops} it)")
                    self._warn_of_old_database(process)
                    if self.args.chat:
                        return self._converse(process, started)
            if deadline and time.monotonic() > deadline:
                process.stop()
                return self._failed(f"{app.what} did not {'start' if serves else 'end'} within "
                                    f"{self.args.timeout or app.check_timeout:g} s: {waiting_for}", process.tail)
            time.sleep(_POLL_SECONDS)
        if code or (serves and check):
            return self._ended(process, f"{app.what} stopped by itself")
        if not serves and check:
            return self._succeeded(started)
        self.result.text = f"{app.what[0].upper()}{app.what[1:]} ended."
        return self.result

    def _converse(self, process: _Process, started: float) -> Result:
        """Hold the conversation of ``--say`` or ``--chat`` with the agent."""
        try:
            with agent_chat.Conversation(self.app.argv[0], self.app.port, self.app.env,
                                         lambda: self.interrupt.requested) as conversation:
                if self.args.say:
                    return self._say(process, conversation, started)
                if not getattr(self.args, "verbose", False):
                    self.echo = process.echo = False  # its log would run through the conversation
                agent_chat.chat(conversation, lambda: self.interrupt.requested)
                return self._stopped()
        except agent_chat.BrokenOff as exc:
            process.wait(timeout=2)  # an agent that crashes closes the conversation first
            if process.exit_code is not None:
                return self._ended(process, f"{self.app.what} stopped by itself")
            process.stop()
            return self._failed(f"the conversation with the agent broke off: {exc}", process.tail)

    def _say(self, process: _Process, conversation: agent_chat.Conversation, started: float) -> Result:
        """Say the messages of ``--say``, and report what the agent replies to each."""
        def replies(first: float) -> list[str]:
            return [agent_chat.text_of(*reply) for reply in conversation.replies(first)]

        before, raised_before = len(process.problems), len(process.exceptions)
        talk = [{"say": None, "replies": replies(1)}]
        for message in self.args.say:
            conversation.say(message)
            talk.append({"say": message, "replies": replies(20)})
            if self.interrupt.requested:
                return self._stopped()
        # What it says before the first message is worth a line only when there is something.
        talk = [turn for turn in talk if turn["say"] is not None or turn["replies"]]
        self.result.data["conversation"] = talk
        result = self._succeeded(started)
        for turn in talk:
            said = [f"> {turn['say']}"] if turn["say"] is not None else []
            result.text += "".join(f"\n{line}" for line in said + (turn["replies"] or ["(no reply)"]))
        # Otherwise "(no reply)", or a fallback in place of the answer, is all there is to see.
        raised = list(dict.fromkeys(process.exceptions[raised_before:]))
        result.warnings += [f"the agent logged, as it answered: {problem[:300]}"
                            for problem in dict.fromkeys(process.problems[before:]) if problem not in raised]
        if raised:  # its code failed, though the agent goes on
            result.exit_code = EXIT_FAILED
            result.errors += [f"the agent raised, as it answered: {problem[:300]}" for problem in raised]
            result.text = result.text.replace("OK: ", "FAILED: ", 1)
        return result

    def _warn_of_old_database(self, process: _Process) -> None:
        file = self.app.cwd / process.old_database if process.old_database else None
        if file and file.is_file():  # not the path in a container, nor the name of a server's database
            warning = (f"{file.as_posix()} was made from an earlier version of the model, so requests can fail (500): "
                       "stop the application, then 'besser migrate' keeps the rows, or delete that file to start with an "
                       "empty database (its data is lost)")
            self.say(f"warning: {warning}")
            if getattr(self.args, "json", False):
                self.result.warnings.append(warning)

    def _succeeded(self, started: float) -> Result:
        did = f"answers at {', '.join(self.app.checked_addresses)}" if self.result.data["answered"] else "ran to its end"
        self.result.text = f"OK: {self.app.what} {did} ({time.monotonic() - started:.0f} s)"
        return self.result

    def _clean_up(self, argv: Sequence[str]) -> None:
        process = self._start(argv)
        try:
            code = process.wait(timeout=_COMPOSE_DOWN_SECONDS)
        finally:
            process.stop()
        if code != 0:
            project = self.app.env.get(_COMPOSE_PROJECT)
            if project:  # of a check, whose folder can be gone: Docker finds its containers by the name
                left = f"{_command_line([*argv[:2], '--project-name', project, *argv[2:]])}'"
            else:
                left = f"{_command_line(argv)}' in {self.app.cwd.as_posix()}"
            self.result.warnings.append(f"containers may be left: run '{left}")

    def install(self) -> Result | None:
        """Install the application's packages in the output's own environment; the result when that fails."""
        python = str(_venv_python(self.folder).absolute())
        has_pip = Path(python).is_file() and subprocess.run([python, "-m", "pip", "--version"], check=False,
                                                            capture_output=True).returncode == 0
        # Cleared when its Python is gone (it was upgraded or removed): the links to it are not replaced.
        make = [sys.executable, "-m", "venv", *([] if Path(python).is_file() else ["--clear"]),
                str((self.folder / VENV).absolute())]
        failed = None if has_pip else self.step(make, installing=True)
        if failed is None:
            (self.folder / VENV / _INSTALL_MARK).write_text("*\n", encoding="utf-8")
            failed = self.step([python, "-m", "pip", "install", "--disable-pip-version-check", *self.app.packages],
                               installing=True)
        return failed


@contextlib.contextmanager
def _scratch(check: bool) -> Iterator[Path | None]:
    """The folder for what a check stores, removed after it; None without a check."""
    if not check:
        yield None
        return
    with tempfile.TemporaryDirectory(prefix="besser_check_", ignore_cleanup_errors=True) as folder:
        yield Path(folder)


def run(args: argparse.Namespace) -> Result:
    """Start the output ``args`` names and stop it with everything it started; see the module."""
    if args.timeout and not args.check:
        return failure("run", "--timeout is how long --check waits: give it with --check")
    if args.say and not args.check:
        return failure("run", "--say is what --check says to an agent: give it with --check")
    if args.chat and (args.check or getattr(args, "json", False)):
        return failure("run", "--chat is a conversation you type, without --check and --json: "
                              "'--check --say MESSAGE' says messages you prepared, also with --json")
    if args.chat and sys.stdin is None:
        return failure("run", "--chat reads your messages from standard input, which is closed")
    try:
        folder, generator_id = _find_output(args.output, args.config, "run", _is_runnable)
        generator_id = _generator_of(folder) or generator_id
        with _interruptible() as interrupt, _scratch(args.check) as scratch:
            request = _Request(folder, args.port, args.check, scratch)
            try:
                return _run_app(args, request, generator_id, interrupt)
            except _NoDocker as exc:
                return _check_parts(args, request, interrupt, str(exc))
    except _CannotRun as exc:
        return failure("run", str(exc), cause=exc)


def _run_app(args: argparse.Namespace, request: _Request, generator_id: str | None, interrupt: _Interrupt) -> Result:
    """Install what the application of ``request`` needs, start it and stay with it to its end."""
    folder = request.folder
    app = _plan(request, generator_id)
    if (args.say or args.chat) and app.scheme != "ws":
        raise _CannotRun(f"{'--say' if args.say else '--chat'} is for an agent, and {folder.as_posix()} holds "
                         f"{app.what}")
    if args.chat and not app.port:
        raise _CannotRun(f"{folder.as_posix()} holds an agent without a websocket, which --chat needs")
    if app.packages and (args.install or _has_new_requirements(folder, app)):
        failed = _Run(args, folder, app, interrupt).install()
        if failed:
            return failed
        app = _plan(request, generator_id)  # with the Python just installed
    if args.check and not args.port and _takes_port(app) and _listens(app.port):
        app = _plan(dataclasses.replace(request, port=_free_port()), generator_id)  # any port will do
    taken = [str(port) for port in filter(None, (app.port, *app.other_ports)) if _listens(port)]
    if taken:
        raise _CannotRun(f"port {', '.join(taken)} is already in use: stop what listens there"
                         + (", or choose another with --port" if _takes_port(app) else ""))
    app = dataclasses.replace(app, warnings=(*app.warnings, *_functions_not_run(folder)))
    current = _Run(args, folder, app, interrupt)
    if args.install and not app.packages:
        current.result.notes.append(f"--install did nothing: {app.what} has no Python packages to install")
    for warning in app.warnings:
        current.say(f"warning: {warning}")
    for argv in app.before:
        failed = current.step(argv)
        if failed:
            return failed
    return current.start()


def _check_parts(args: argparse.Namespace, request: _Request, interrupt: _Interrupt, no_docker: str) -> Result:
    """The check of a web app where Docker does not run: of its backend, then of its frontend, as ``besser run PART
    --check`` does, in one ``Result``. ``no_docker`` says why."""
    if args.say:
        raise _CannotRun(f"--say is for an agent, and {request.folder.as_posix()} holds the web app")
    parts = []
    for name, generator_id in _WEB_APP_PARTS.items():
        part = dataclasses.replace(request, folder=request.folder / name, builds=True)
        of_part = argparse.Namespace(**{**vars(args), "output": part.folder.as_posix()})
        try:
            parts.append(_run_app(of_part, part, generator_id, interrupt))
        except _CannotRun as exc:
            parts.append(failure("run", str(exc), cause=exc))
        if interrupt.requested:
            break
    # The data is that of the part that failed, else that of the page to open, as with Docker.
    shown = next((part for part in parts if part.exit_code), parts[-1])
    answers = [part.data["address"] for part in parts if part is not shown and part.data.get("answered")]
    return Result(
        command="run", exit_code=max(part.exit_code for part in parts), traceback=shown.traceback,
        errors=[error for part in parts for error in part.errors],
        warnings=[f"{no_docker}; so the backend and the frontend were checked without it, each on its own",
                  *(warning for part in parts for warning in part.warnings)],
        notes=[note for part in parts for note in part.notes],
        data={**shown.data, "output_dir": request.folder.as_posix(), "app": "the web app",
              "other_addresses": [*shown.data.get("other_addresses", ()), *answers]},
        text="\n".join(part.text.replace("OK: ", "OK without Docker: ", 1) for part in parts if part.text))


def _free_port() -> int:
    """A port of this computer nothing listens on."""
    with socket.socket() as probe:
        probe.bind((_LOCALHOSTS[0], 0))
        return probe.getsockname()[1]


def _takes_port(app: App) -> bool:
    return app.cleanup is None and app.scheme == "http"


def _port(text: str) -> int:
    port = int(text)
    if not 0 < port < 65536:
        raise ValueError(text)
    return port


def _seconds(text: str) -> float:
    seconds = float(text)
    if not 0 < seconds < float("inf"):
        raise ValueError(text)
    return seconds


# argparse names the type in its message: "invalid port number value: 'x'".
_port.__name__, _seconds.__name__ = "port number", "number of seconds"


def add_parser(add_command: Callable[[str, str, str], argparse.ArgumentParser]) -> None:
    """Declare the arguments of ``besser run``."""
    parser = add_command(
        "run", "start a generated application, or check that it starts",
        "Start the application in an output folder, print the command it runs and the address to open, and stop\n"
        "it, with every process it started, on Ctrl-C. Its output goes to standard error.\n\n"
        "  backend, rest_api   uvicorn, on port 8000\n"
        "  django              manage.py makemigrations, migrate and runserver, on port 8000\n"
        "  agent               its script, on the ports of its config.yaml\n"
        "  react               npm install when needed, then the Vite dev server, on port 3000\n"
        "  spring              Maven's spring-boot:run, on port 8080 (needs a JDK)\n"
        "  web_app, docker_compose\n"
        "                      docker compose up --build; the containers are removed at the end, their data is not\n"
        "                      (--check of a web_app where Docker does not run: its backend, then its frontend)\n"
        "  qiskit              its script, which prints the counts and ends\n\n"
        "A Python application runs with the .venv of its output folder when there is one (--install makes it),\n"
        "else with the Python running besser.\n\n"
        "Exit status: 0 it was stopped, or the check passed; 1 it failed, or did not start in time; 2 it could\n"
        "not be started: a missing package or tool, a port in use, an output that is not an application.\n\n"
        "The generated code, and the code you added to it, is EXECUTED, with your permissions.",
    )
    parser.add_argument("output", nargs="?", metavar="OUTPUT",
                        help=f"an output folder, or the NAME of an [output.NAME] table of {CONFIG_FILENAME} "
                             "(default: its only output that can be run)")
    parser.add_argument("--port", type=_port, metavar="N",
                        help="the port to listen on (backend, rest_api, django, react, spring)")
    parser.add_argument("--install", action="store_true",
                        help="first install the Python packages the application needs, in a .venv inside its output "
                             "folder; later runs use it")
    parser.add_argument("--check", action="store_true",
                        help="start it, wait until it answers, stop it: exit 0 when it did. A backend and a Django "
                             "project get an empty database of their own, and the list of each class has to answer, "
                             "unless it needs a sign-in; Docker runs in a project of its own, removed with its images "
                             "and data")
    parser.add_argument("--say", action="append", metavar="MESSAGE",
                        help="with --check, to an agent: say this once it has started, and print its replies; repeat it "
                             "for the next messages of the same conversation")
    parser.add_argument("--chat", action="store_true",
                        help=f"talk to an agent here: type a message, read its replies, until {agent_chat.QUIT}, Ctrl-D "
                             "or Ctrl-C, which stop it")
    parser.add_argument("--timeout", type=_seconds, metavar="SECONDS",
                        help=f"how long --check waits for the answer (default: {_CHECK_TIMEOUT}, "
                             f"{_CHECK_TIMEOUT_OF_AGENT} for an agent, {_CHECK_TIMEOUT_WITH_BUILD} with Docker or "
                             "Maven, which build first)")
    parser.add_argument("-c", "--config", default=CONFIG_FILENAME, metavar="FILE",
                        help=f"the configuration file (default: {CONFIG_FILENAME} in the current directory)")
