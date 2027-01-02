"""``besser run``: finding what an output holds, starting it, checking it and leaving nothing behind."""

import contextlib
import http.server
import json
import os
import select
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
import types
import zipfile
from pathlib import Path

import pytest
import yaml

from besser.cli import agent_chat, processes, run_command
from besser.cli.main import main
from besser.generators.regeneration import RECORD_FILENAME

posix_only = pytest.mark.skipif(os.name == "nt", reason="signals and shell scripts of POSIX")

# A FastAPI-free stand-in for 'python -m uvicorn MODULE:app --host H --port P': it starts a child of its own, as
# servers with workers do, writes both process ids to pids.txt and answers every GET.
FAKE_UVICORN = '''
import http.server, json, os, pathlib, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
pathlib.Path("pids.txt").write_text(f"{os.getpid()} {child.pid}")
print("starting", sys.argv[1], flush=True)
if pathlib.Path("old.txt").exists():
    print("The database ./data/Shop.db was created from an earlier version of the model: ...", flush=True)
if pathlib.Path("crash.txt").exists():
    print("the reason it crashed", flush=True)
    sys.exit(3)
if pathlib.Path("silent.txt").exists():
    time.sleep(600)

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        broken = pathlib.Path("broken.txt")
        signed_out = pathlib.Path("accounts.txt").exists() and self.path != "/openapi.json"
        self.send_response(500 if broken.exists() and self.path == broken.read_text() else 401 if signed_out else 200)
        self.end_headers()
        self.wfile.write(b"no such column" if self.path != "/openapi.json" else json.dumps({"paths": {
            "/book/": {"get": {"tags": ["Book"]}, "post": {"tags": ["Book"]}},
            "/book/{book_id}/": {"get": {"tags": ["Book"]}},
            "/report/": {"get": {}}}}).encode())

http.server.HTTPServer((sys.argv[3], int(sys.argv[5])), Handler).serve_forever()
'''


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def project(tmp_path, monkeypatch):
    """The current folder: 'api', a backend output whose uvicorn is the stand-in."""
    monkeypatch.chdir(tmp_path)
    write(tmp_path / "api" / "main_api.py", "app = None\n")
    write(tmp_path / "api" / "uvicorn.py", FAKE_UVICORN)  # found first: python -m looks in the current folder
    record(tmp_path / "api", "BackendGenerator")
    return tmp_path


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")


def record(folder: Path, generator: str) -> None:
    write(folder / RECORD_FILENAME, json.dumps({"format": 1, "generator": generator, "files": {}, "binaries": [],
                                                "conflicted": []}))


def run_json(capsys, *args: str) -> dict:
    capsys.readouterr()
    code = main(["run", *args, "--json"])
    result = json.loads(capsys.readouterr().out)
    assert result["exit_code"] == code
    return result


def error_of(capsys, *args: str) -> str:
    result = run_json(capsys, *args)
    assert result["exit_code"] == 2, result
    return result["errors"][0]


def is_running(pid: int) -> bool:
    if os.name == "nt":
        listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True, check=False)
        return str(pid) in listed.stdout
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False).stdout
    return bool(state.strip()) and not state.startswith("Z")


def assert_nothing_left(folder: Path) -> None:
    pids = [int(pid) for pid in (folder / "pids.txt").read_text().split()]
    deadline = time.monotonic() + 10
    while any(is_running(pid) for pid in pids) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert [pid for pid in pids if is_running(pid)] == []


def start(folder: Path, *args: str, env: dict | None = None, **streams) -> subprocess.Popen:
    """'besser run ARGS' in ``folder``, in a process group of its own."""
    # A test runner started in the background ignores SIGINT, and its children with it.
    return subprocess.Popen(
        [sys.executable, "-m", "besser", "run", *args], cwd=folder, text=True, start_new_session=True,
        env={**os.environ, "PYTHONPATH": str(Path(run_command.__file__).parents[2]), **(env or {})},
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler),
        **{"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, **streams})


@contextlib.contextmanager
def running(folder: Path, *args: str, env: dict | None = None, **streams):
    """'besser run ARGS' once it has started. It ends with this test, and with a test run that is killed, and stops
    its application."""
    process = start(folder, *args, env=env, **streams)
    with processes.guarded(process.pid, folder, {}):
        try:
            process.started = next((line for line in process.stderr if line.startswith("Started")), None)
            assert process.started
            yield process
        finally:
            process.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(30)
            process.kill()
            process.wait()
            for stream in (process.stdout, process.stderr):
                if stream:
                    stream.close()


# ── --check ─────────────────────────────────────────────────────────────────

def test_check_passes_once_the_app_answers_and_leaves_no_process(project, capsys):
    port = free_port()
    result = run_json(capsys, "api", "--check", "--port", str(port))
    assert result["exit_code"] == 0, result
    assert result["answered"] and result["address"] == f"http://localhost:{port}/docs"
    assert result["run"].endswith(f"-m uvicorn main_api:app --host 127.0.0.1 --port {port}")
    assert_nothing_left(project / "api")


def test_an_app_that_crashes_fails_with_the_end_of_its_output(project, capsys):
    write(project / "api" / "crash.txt", "")
    result = run_json(capsys, "api", "--check", "--port", str(free_port()))
    assert result["exit_code"] == 1
    assert result["errors"] == ["the FastAPI backend stopped by itself (exit status 3)"]
    assert result["output_tail"][-1] == "the reason it crashed"
    if os.name != "nt":  # there, what a process that has ended had started is not found
        assert_nothing_left(project / "api")  # the child it had started, too


def test_the_end_of_the_output_is_printed_when_the_check_fails(project, capsys):
    write(project / "api" / "crash.txt", "")
    assert main(["run", "api", "--check", "--port", str(free_port())]) == 1
    assert "the reason it crashed" in capsys.readouterr().out


def test_an_app_that_never_answers_is_stopped_at_the_timeout(project, capsys):
    write(project / "api" / "silent.txt", "")
    port = free_port()
    result = run_json(capsys, "api", "--check", "--port", str(port), "--timeout", "2")
    assert result["exit_code"] == 1
    assert result["errors"] == [f"the FastAPI backend did not start within 2 s: no answer on port {port}"]
    assert_nothing_left(project / "api")


@pytest.mark.parametrize("status, started", [(200, True), (302, True), (426, True), (500, False)])
def test_an_app_that_answers_with_a_server_error_has_not_started(status, started):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(status)
            self.end_headers()

    with http.server.HTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        app = run_command.App("it", [], Path(), port=server.server_port, probe="/openapi.json")
        waiting_for = run_command._not_started(app)
        server.shutdown()
    assert waiting_for == (None if started else f"GET http://localhost:{app.port}/openapi.json answers 500")


def files_of(folder: Path) -> dict[str, bytes | None]:
    return {path.relative_to(folder).as_posix(): path.read_bytes() if path.is_file() else None
            for path in folder.rglob("*") if "__pycache__" not in path.parts}


def test_a_check_fails_when_a_class_cannot_be_listed(project, capsys):
    port = free_port()
    write(project / "api" / "broken.txt", "/book/")
    result = run_json(capsys, "api", "--check", "--port", str(port))
    assert result["exit_code"] == 1
    assert result["errors"] == [f"the FastAPI backend started, and GET http://localhost:{port}/book/ answers 500: "
                                "no such column"]
    assert_nothing_left(project / "api")


def test_a_check_says_which_lists_it_could_not_read_without_a_sign_in(project, capsys):
    assert run_json(capsys, "api", "--check", "--port", str(free_port()))["warnings"] == []
    write(project / "api" / "accounts.txt", "")
    result = run_json(capsys, "api", "--check", "--port", str(free_port()))
    assert result["exit_code"] == 0 and result["answered"]
    assert result["warnings"] == ["1 class list was not read, because it needs a sign-in (GET /book/ answers 401)"]


def test_a_check_requests_no_route_of_yours(project, capsys):
    write(project / "api" / "broken.txt", "/report/")
    assert run_json(capsys, "api", "--check", "--port", str(free_port()))["exit_code"] == 0


@posix_only
@pytest.mark.parametrize("exists", [True, False])
def test_a_run_names_the_database_file_to_delete(project, exists):
    """False: the path in a container, whose output passes through 'docker compose'."""
    write(project / "api" / "old.txt", "")
    if exists:
        write(project / "api" / "data" / "Shop.db", "")
    with running(project, "api", "--port", str(free_port()), "--json") as process:
        process.send_signal(signal.SIGTERM)
        # Not communicate(): it passes over what reading a line left in the buffer of stderr.
        out, printed = process.stdout.read(), process.stderr.read()
    warnings = json.loads(out)["warnings"]
    assert [warning.partition(",")[0] for warning in warnings] == (
        ["api/data/Shop.db was made from an earlier version of the model"] if exists else [])
    assert ("'besser migrate' keeps the rows, or delete that file" in printed) == exists


def test_a_check_takes_another_port_when_the_usual_one_is_in_use(project, capsys, monkeypatch):
    """A check stops at once: which port it used does not matter, unless --port names it."""
    listens = run_command._listens
    monkeypatch.setattr(run_command, "_listens", lambda port: port == 8000 or listens(port))
    assert main(["run", "api", "--check", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["address"].startswith("http://localhost:")


def test_a_port_in_use_is_named_and_nothing_is_started(project, capsys):
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        port = other.getsockname()[1]
        message = error_of(capsys, "api", "--check", "--port", str(port))
    assert message == f"port {port} is already in use: stop what listens there, or choose another with --port"
    assert not (project / "api" / "pids.txt").exists()


def test_a_missing_package_is_answered_with_the_install_command(project, capsys):
    write(project / "api" / "uvicorn.py", "import package_that_is_not_there\n")
    write(project / "api" / "requirements.txt", "uvicorn\n")
    message = error_of(capsys, "api", "--check", "--port", str(free_port()))
    assert "needs the Python module 'package_that_is_not_there'" in message
    assert "'besser run api --install' installs its packages in api/.venv" in message
    assert f"-m pip install -r {project / 'api' / 'requirements.txt'}" in message or os.name == "nt"


def test_only_the_error_of_an_import_is_a_missing_package(project, capsys):
    write(project / "api" / "requirements.txt", "uvicorn\n")
    write(project / "api" / "uvicorn.py", """\
        import sys
        print("INFO No module named 'orjson', using json")
        sys.exit("database is locked")
        """)
    result = run_json(capsys, "api", "--check", "--port", str(free_port()))
    assert result["exit_code"] == 1
    assert result["errors"] == ["the FastAPI backend stopped by itself (exit status 1)"]


# ── stopping ────────────────────────────────────────────────────────────────

@posix_only
@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM", "SIGHUP"])
def test_a_signal_stops_the_app_and_everything_it_started(project, name):
    port = free_port()
    with running(project, "api", "--port", str(port)) as process:
        assert process.started == f"Started: http://localhost:{port}/docs (Ctrl-C stops it)\n"
        process.send_signal(getattr(signal, name))
        out, _ = process.communicate(timeout=60)
    assert (process.returncode, out) == (0, "Stopped the FastAPI backend.\n")
    assert_nothing_left(project / "api")


@posix_only
def test_an_app_does_not_outlive_a_run_that_is_killed(project):
    """A test run or a coding agent that is timed out kills its commands, which then can stop nothing themselves."""
    with running(project, "api", "--port", str(free_port())) as process:
        process.kill()
        process.wait()
    assert_nothing_left(project / "api")


@posix_only
def test_an_ignored_signal_stays_ignored():
    before = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with run_command._interruptible() as interrupt:
            os.kill(os.getpid(), signal.SIGHUP)
            assert not interrupt.requested
            os.kill(os.getpid(), signal.SIGTERM)
            assert interrupt.requested
    finally:
        signal.signal(signal.SIGHUP, before)


# ── which output ────────────────────────────────────────────────────────────

BESSER_TOML = """\
model = "model.py"
[output.db]
generator = "sqlalchemy"
dir = "db"
[output.service]
generator = "backend"
dir = "api"
"""


def test_without_a_name_the_only_runnable_output_is_run(project, capsys):
    write(project / "besser.toml", BESSER_TOML)
    result = run_json(capsys, "--check", "--port", str(free_port()))
    assert result["exit_code"] == 0 and result["output_dir"] == "api"


def test_several_runnable_outputs_have_to_be_named(project, capsys):
    write(project / "besser.toml", BESSER_TOML + '[output.site]\ngenerator = "react"\ndir = "site"\n')
    assert error_of(capsys) == "besser.toml has several outputs to run, name one: service (backend), site (react)"
    assert error_of(capsys, "site") == "site is not generated yet: run 'besser build site' first"
    assert "no such folder, and besser.toml has no output of that name (it has: db, service, site)" in \
        error_of(capsys, "other")
    (project / "besser.toml").rename(project / "other.toml")
    assert error_of(capsys, "site", "-c", "other.toml") == \
        "site is not generated yet: run 'besser build site -c other.toml' first"
    assert "missing.toml" in error_of(capsys, "site", "-c", "missing.toml")


def test_no_output_and_no_configuration(project, capsys):
    assert error_of(capsys) == "no besser.toml here: name the output folder to run"


@pytest.mark.parametrize("generator, words", [
    ("SQLAlchemyGenerator", "is the output of 'sqlalchemy' (SQLAlchemy ORM models), which 'besser run' does not start"),
    ("BackendGenerator", "is the output of 'backend', and the files that start it are missing: generate it again"),
    ("SomebodyElses", "holds nothing 'besser run' starts"),
])
def test_an_output_that_is_not_an_application(project, capsys, generator, words):
    record(project / "out", generator)
    assert f"out {words}" in error_of(capsys, "out")


def test_a_folder_without_a_record_is_recognised_by_its_files(project, capsys):
    (project / "api" / RECORD_FILENAME).unlink()
    assert run_json(capsys, "api", "--check", "--port", str(free_port()))["app"] == "the FastAPI backend"


def test_the_record_decides_before_the_files(project, capsys):
    write(project / "api" / "compose.yaml", "services: {}\n")  # the user's own, beside a generated backend
    assert run_json(capsys, "api", "--check", "--port", str(free_port()))["app"] == "the FastAPI backend"


def test_timeout_without_check_is_refused(project, capsys):
    assert "give it with --check" in error_of(capsys, "api", "--timeout", "3")


# ── each kind of application ────────────────────────────────────────────────

def plan(folder: Path, port: int | None = None, check: bool = False) -> run_command.App:
    return run_command._plan(run_command._Request(folder, port, check), run_command._generator_of(folder))


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    """The real output of a generator, from the starter model of its kind."""
    top = tmp_path_factory.mktemp("generated")

    def generate(generator: str, kind: str, *options: str) -> Path:
        folder = top / "-".join([generator, *options]).replace("=", "-")
        if not folder.exists():
            model = top / f"{kind}.py"
            assert model.exists() or main(["new", str(model), "--kind", kind, "-q"]) == 0
            arguments = [argument for option in options for argument in ("--option", option)]
            assert main(["generate", generator, str(model), "-o", str(folder), "-q", *arguments]) == 0
        return folder
    return generate


@pytest.mark.parametrize("generator, module", [("backend", "main_api"), ("rest_api", "rest_api")])
def test_generated_apis_answer(generated, capsys, generator, module):
    pytest.importorskip("uvicorn")
    folder = generated(generator, "domain")
    before = files_of(folder)
    result = run_json(capsys, str(folder), "--check", "--port", str(free_port()))
    assert result["exit_code"] == 0, result
    assert f"uvicorn {module}:app" in result["run"]
    assert files_of(folder) == before  # no database, which would be out of date after the next model change


def test_a_check_of_a_backend_leaves_your_database_alone(generated, capsys, tmp_path):
    pytest.importorskip("uvicorn")
    shutil.copytree(generated("backend", "domain"), tmp_path / "api")
    (tmp_path / "api" / "data").mkdir()
    with contextlib.closing(sqlite3.connect(tmp_path / "api" / "data" / "Library.db")) as database:
        database.execute("CREATE TABLE book (id INTEGER PRIMARY KEY)")  # of an earlier model
        database.commit()
    before = files_of(tmp_path / "api")
    assert run_json(capsys, str(tmp_path / "api"), "--check", "--port", str(free_port()))["exit_code"] == 0
    assert files_of(tmp_path / "api") == before

    write(tmp_path / "api" / "extensions.py", "def check_Book(book, db):\n    pass\n")  # the first function of its kind
    warnings = run_json(capsys, str(tmp_path / "api"), "--check", "--port", str(free_port()))["warnings"]
    assert any("do not run until you generate it again" in warning for warning in warnings)

    write(tmp_path / "api" / "extensions.py", """\
        def before_routers(app):
            @app.get("/book/", tags=["Book"])
            def books():
                raise RuntimeError("the reason it fails")
        """)
    result = run_json(capsys, str(tmp_path / "api"), "--check", "--port", str(free_port()))
    assert result["exit_code"] == 1
    assert "/book/ answers 500" in result["errors"][0]
    assert "RuntimeError: the reason it fails" in result["output_tail"]


@pytest.fixture
def shop(generated, tmp_path):
    """A Django project of its own per test, in the output folder 'out'."""
    pytest.importorskip("django")
    pytest.importorskip("jazzmin")
    shutil.copytree(generated("django", "domain", "project_name=shop"), tmp_path / "out")
    return tmp_path / "out" / "shop"


def test_a_check_of_a_django_project_leaves_it_as_it_was(shop, capsys):
    before = files_of(shop)
    result = run_json(capsys, str(shop.parent), "--check", "--port", str(free_port()))
    assert result["exit_code"] == 0, result
    assert files_of(shop) == before

    admin = shop / "myapp" / "admin.py"
    admin.write_text(admin.read_text(encoding="utf-8") + textwrap.dedent("""
        class Broken(admin.ModelAdmin):
            def get_queryset(self, request):
                raise RuntimeError("the reason it fails")
        admin.site.unregister(Book)
        admin.site.register(Book, Broken)
        """), encoding="utf-8")
    result = run_json(capsys, str(shop.parent), "--check", "--port", str(free_port()))
    assert result["exit_code"] == 1
    assert result["output_tail"][-2:] == ["RuntimeError: the reason it fails", "GET /admin/myapp/book/ fails"]


def test_a_django_project_with_an_old_database_says_what_to_delete(shop, capsys):
    folder = str(shop.parent)
    for command in ("makemigrations", "migrate"):  # what a plain run does first
        subprocess.run([sys.executable, "manage.py", command], cwd=shop, check=True, capture_output=True)
    models = shop / "myapp" / "models.py"
    source = models.read_text(encoding="utf-8")
    assert "    title = " in source
    models.write_text(source.replace("    title = ", "    isbn = models.CharField(max_length=9)\n    title = "),
                      encoding="utf-8")
    result = run_json(capsys, folder, "--port", str(free_port()))
    assert result["exit_code"] == 1
    database, migration = shop / "db.sqlite3", shop / "myapp" / "migrations" / "0001_initial.py"
    assert f"delete {database.as_posix()}, {migration.as_posix()}; to keep the data, run " in result["errors"][0]
    # The generated code is right, which is what a check tells.
    assert run_json(capsys, folder, "--check", "--port", str(free_port()))["exit_code"] == 0


def test_a_check_of_a_containerized_django_project_uses_a_copy(generated, monkeypatch, tmp_path):
    pytest.importorskip("django")
    out, scratch = tmp_path / "out", tmp_path / "scratch"
    shutil.copytree(generated("django", "domain", "project_name=shop", "containerization=true"), out)
    write(out / "shop" / "data" / "db" / "PG_VERSION", "18")
    write(out / "shop" / "myapp" / "migrations" / "0001_initial.py", "")
    before = files_of(out)
    monkeypatch.setattr(run_command.shutil, "which", lambda name, **_: f"/tools/{name}")
    model = {"name": "shop", "services": {"web": {"ports": [{"published": "8000"}]}}}
    monkeypatch.setattr(run_command.subprocess, "run",
                        lambda argv, **_: subprocess.CompletedProcess(argv, 0, json.dumps(model), ""))
    app = run_command._plan(run_command._Request(out, None, True, scratch), "django")
    assert app.cwd == scratch / "shop"
    # The compose file has no secrets of its own: Docker Compose stops without them.
    assert all(app.env[name] for name in ("POSTGRES_PASSWORD", "DJANGO_SECRET_KEY"))
    assert set(files_of(out / "shop")) - set(files_of(app.cwd)) == {"data/db", "data/db/PG_VERSION",
                                                                    "myapp/migrations/0001_initial.py"}
    services = yaml.safe_load((app.cwd / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    assert services["db"]["volumes"] == ["/var/lib/postgresql"]  # Docker's own, removed by 'down --volumes'
    assert files_of(out) == before


def test_generated_agent(generated, capsys):
    folder = generated("agent", "agent")
    app = plan(folder)
    assert app.argv[1] == "LibraryAgent.py" and app.address == "ws://localhost:8765"
    assert app.packages[0].startswith("besser-agentic-framework[extras,llms,torch]==")
    # BAF starts 'streamlit' by name: it has to come from the Python that runs the agent.
    assert app.env["PATH"].split(os.pathsep)[0] == os.path.dirname(app.argv[0])
    assert "set platforms.websocket.port in" in error_of(capsys, str(folder), "--port", "9000")


# An agent of BAF as a client sees it: it greets, sends a step of its reasoning before a reply, options as BAF
# encodes them, and nothing to a message it has no answer for.
FAKE_AGENT = """
import json, os, subprocess, sys, time
from websockets.sync.server import serve

def talk(chat):
    def reply(message, kind="str"):
        chat.send(json.dumps({"action": f"agent_reply_{kind}", "message": message}))
    reply("Welcome!")
    for payload in chat:
        said = json.loads(payload)["message"]
        if said == "loop":
            while True:
                reply("again")
        if said == "hang up":
            return
        if said == "break":
            print("2026 - BESSER Agentic Framework - ERROR - Could not connect to database 'db1': no such host", flush=True)
            print("2026 - BESSER Agentic Framework - ERROR - An error occurred. See the attached exception:", flush=True)
            print("Traceback (most recent call last):\\n  File 'x', line 1, in y\\nKeyError: 'en'", flush=True)
            reply({"answer": "Ten cents", "docs": []}, "rag")
            reply({"audio_data_base64": "AAAA"}, "audio")
            continue
        if said == "crash":
            print("the reason it crashed", flush=True)
            os._exit(3)
        if said == "hm":
            continue
        if said == "slow":
            time.sleep(3)
        if said == "speech":
            reply({"audio_data_base64": "AAAA" * 1000, "metadata": {}}, "audio")
            continue
        reply({"step": 1}, "reasoning_step")
        reply(f"You said: {said}")
        reply(json.dumps({"0": "Yes", "1": "No"}), "options")

class Agent:
    def run(self):
        # platform.use_websocket_platform(use_ui=False)
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        open("pids.txt", "w").write(f"{os.getpid()} {child.pid}")
        serve(talk, "localhost", PORT).serve_forever()

def main(agent):
    open("application.log", "w").close()
    print("a line of its log", flush=True)
    agent.run()

main(Agent())
"""


@pytest.fixture
def chatbot(project):
    """The port of 'bot', an agent output whose script is the stand-in."""
    pytest.importorskip("websockets.sync.server")
    port = free_port()
    write(project / "bot" / "Bot.py", FAKE_AGENT.replace("PORT", str(port)))
    write(project / "bot" / "config.yaml", f"platforms: {{websocket: {{port: {port}}}}}\n")
    return port


def test_a_check_says_messages_to_an_agent_and_prints_its_replies(chatbot, project, capsys):
    """Before: a session that wanted to try the chatbot it built wrote a server and a client for it, in 8 calls."""
    assert main(["run", "bot", "--check", "--say", "Hello", "--say", "for 4"]) == 0
    printed = capsys.readouterr().out
    assert printed.split("\n", 1)[1].splitlines() == [
        "Welcome!", "> Hello", "You said: Hello", '{"0": "Yes", "1": "No"}', "> for 4", "You said: for 4", '{"0": "Yes", "1": "No"}']
    assert not (project / "bot" / "application.log").exists()
    talk = run_json(capsys, "bot", "--check", "--say", "Hello")["conversation"]
    assert talk == [{"say": None, "replies": ["Welcome!"]},
                    {"say": "Hello", "replies": ["You said: Hello", '{"0": "Yes", "1": "No"}']}]


def test_errors_an_agent_logs_as_it_answers_are_shown_and_an_exception_fails_the_check(chatbot, capsys):
    """BAF logs them and goes on: "(no reply)" was all there was to see."""
    result = run_json(capsys, "bot", "--check", "--say", "break")
    assert result["exit_code"] == 1 and result["errors"] == ["the agent raised, as it answered: KeyError: 'en'"]
    assert result["warnings"] == [
        "the agent logged, as it answered: Could not connect to database 'db1': no such host"]
    assert result["conversation"][1]["replies"] == ["Ten cents", "(speech)"]


def test_an_agent_that_never_stops_replying_does_not_hold_the_check(chatbot, capsys):
    talk = run_json(capsys, "bot", "--check", "--say", "loop")["conversation"]
    assert talk[1]["replies"] == ["again"] * 20


def test_an_agent_that_hangs_up_fails_the_check(chatbot, capsys):
    result = run_json(capsys, "bot", "--check", "--say", "hang up")
    assert result["exit_code"] == 1 and "the conversation with the agent broke off: " in result["errors"][0]


def test_say_is_for_the_check_of_an_agent(project, capsys):
    assert error_of(capsys, "api", "--say", "Hello") == "--say is what --check says to an agent: give it with --check"
    assert error_of(capsys, "api", "--check", "--say", "Hello") == "--say is for an agent, and api holds the FastAPI backend"


def test_the_audio_of_a_spoken_reply_is_not_printed(chatbot, capsys):
    assert run_json(capsys, "bot", "--check", "--say", "speech")["conversation"][1]["replies"] == ["(speech)"]


@posix_only
def test_a_signal_ends_a_conversation_that_waits_for_a_reply(chatbot, project):
    process = start(project, "bot", "--check", "--say", "hm", "--say", "hm", "--say", "hm", "-v")
    with processes.guarded(process.pid, project, {}):
        assert any("a line of its log" in line for line in process.stderr)
        time.sleep(3)
        process.send_signal(signal.SIGTERM)
        _, errors = process.communicate(timeout=15)  # not the 60 s of three messages without a reply
    assert process.returncode == 1 and "stopped before the check was over" in errors
    assert_nothing_left(project / "bot")


# ── --chat ──────────────────────────────────────────────────────────────────

def chat(project: Path, typed: str | None, *args: str) -> subprocess.CompletedProcess:
    """'besser run bot --chat' with ``typed`` on standard input, which is not a terminal; None: /dev/null."""
    process = start(project, "bot", "--chat", *args, stdin=subprocess.DEVNULL if typed is None else subprocess.PIPE)
    with processes.guarded(process.pid, project, {}):
        out, errors = process.communicate(typed, timeout=90)
    return subprocess.CompletedProcess(process.args, process.returncode, out, errors)


@posix_only
def test_a_conversation_from_a_pipe(chatbot, project):
    done = chat(project, "Hello\n\nslow\n/quit\nnever said\n")
    offered = "Choose one, and type it:\n  - Yes\n  - No\n"
    assert done.stdout == (f"Welcome!\n> Hello\nYou said: Hello\n{offered}> slow\nYou said: slow\n{offered}"
                           "Stopped the agent.\n")
    assert done.returncode == 0
    assert_nothing_left(project / "bot")


@posix_only
def test_a_conversation_without_input_ends_after_the_greeting(chatbot, project):
    done = chat(project, None)
    assert (done.returncode, done.stdout) == (0, "Welcome!\nStopped the agent.\n")
    assert_nothing_left(project / "bot")


@posix_only
@pytest.mark.parametrize("message, error, last", [
    ("crash", "the agent stopped by itself (exit status 3)", "the reason it crashed"),
    ("hang up", "the conversation with the agent broke off: the agent closed it", "a line of its log")])
def test_a_conversation_the_agent_ends(chatbot, project, message, error, last):
    done = chat(project, f"{message}\nmore\n")
    assert done.returncode == 1
    assert f"error: {error}\n" in done.stderr and done.stdout.splitlines()[-1] == last
    assert "more" not in done.stdout
    assert_nothing_left(project / "bot")


class Terminal:
    """A terminal in which a shell runs 'besser run bot --chat', then says whether it is usable."""

    def __init__(self, project: Path):
        import fcntl
        import pty
        import termios

        self._master, slave = pty.openpty()

        def control() -> None:
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)
            signal.signal(signal.SIGINT, signal.default_int_handler)  # as in start()

        script = "trap : INT HUP; python=$1; shift; \"$python\" -m besser run bot --chat; echo \"status $?\"; stty -a; echo end"
        self.process = subprocess.Popen(
            ["sh", "-c", script, "sh", sys.executable], cwd=project, stdin=slave, stdout=slave, stderr=slave,
            env={**os.environ, "PYTHONPATH": str(Path(run_command.__file__).parents[2]), "TERM": "xterm"},
            start_new_session=True, preexec_fn=control)
        os.close(slave)
        self.seen = self._unread = ""

    def wait_for(self, text: str) -> None:
        """Until ``text`` appears after what was waited for before."""
        deadline = time.monotonic() + 60
        while text not in self._unread:
            assert time.monotonic() < deadline, f"no {text!r} in {self._unread!r}"
            if select.select([self._master], [], [], 0.1)[0]:
                self._unread += os.read(self._master, 1000).decode(errors="replace")
        before, _, self._unread = self._unread.partition(text)
        self.seen += before + text

    def type(self, keys: str) -> None:
        os.write(self._master, keys.encode())

    def close(self) -> None:
        with contextlib.suppress(OSError):
            os.close(self._master)


@pytest.fixture
def terminal(chatbot, project):
    terminal = Terminal(project)
    with processes.guarded(terminal.process.pid, project, {}):
        try:
            terminal.wait_for("Welcome!\r\n> ")
            yield terminal
        finally:
            terminal.close()  # which ends besser, and the shell
            terminal.process.wait(60)
    assert_nothing_left(project / "bot")


@posix_only
@pytest.mark.parametrize("keys", ["\x04", "\x03", "/quit\n", "half a line\x03"])
def test_a_conversation_in_a_terminal(terminal, keys):
    terminal.type("Hello\n")
    terminal.wait_for("You said: Hello\r\nChoose one, and type it:\r\n  - Yes\r\n  - No\r\n> ")
    terminal.type(keys)
    terminal.wait_for("\r\nStopped the agent.\r\nstatus 0\r\n")
    terminal.wait_for("\r\nend\r\n")
    settings = terminal.seen.rpartition("status 0")[2].split()
    assert "echo" in settings and "icanon" in settings
    assert "a line of its log" in terminal.seen.partition("Started")[0]


@posix_only
def test_a_late_reply_keeps_what_is_being_typed(terminal):
    pytest.importorskip("readline")
    terminal.type("slow\n")
    terminal.wait_for("slow\r\n> ")  # the prompt is back before the reply
    terminal.type("half")
    terminal.wait_for("You said: slow\r\n> half")
    time.sleep(0.5)
    terminal.type(" a line\n")
    terminal.wait_for("You said: half a line")


@posix_only
def test_a_terminal_that_closes_ends_the_conversation(terminal):
    terminal.close()  # nothing is left: see the fixture


@pytest.mark.parametrize("kind, content, shown", [
    ("str", "a\r\nb\x1b[2J", "a\nb\\x1b[2J"),
    ("markdown", "**Open** daily", "**Open** daily"),
    ("html", "<style>p {}</style><h2>Hours</h2>\n<p>Mon &amp; <b>Tue</b>,\n see <a href='/map'>the map</a></p>"
             "<ul><li>10:00</li><li>18:00</li></ul>", "Hours\nMon & Tue, see the map (/map)\n- 10:00\n- 18:00"),
    ("options", '{"0": "Yes", "1": "No", "label": "Sure?"}', "Sure?\n  - Yes\n  - No"),
    ("options", '["Yes"]', "Choose one, and type it:\n  - Yes"),
    ("rag", {"answer": "At ten.", "docs": [{"content": "..."}]}, "At ten."),
    ("file", {"name": "map.pdf", "base64": "AAAA"}, "(the file map.pdf)"),
    ("image", "AAAA", "(an image)"),
    ("location", {"latitude": 1.5}, '{"latitude": 1.5}'),
])
def test_what_a_person_reads_of_a_reply(kind, content, shown):
    assert agent_chat.readable(kind, content) == shown


def test_chat_is_for_a_person_and_an_agent(project, capsys, monkeypatch):
    for option in ("--check", "--json"):
        assert main(["run", "api", "--chat", option]) == 2
        assert "'--check --say MESSAGE' says messages you prepared" in "".join(capsys.readouterr())
    # Refused before --install downloads the packages of the backend.
    write(project / "api" / "requirements.txt", "uvicorn\n")
    assert main(["run", "api", "--chat", "--install"]) == 2
    assert "error: --chat is for an agent, and api holds the FastAPI backend\n" in capsys.readouterr().err
    assert not (project / "api" / ".venv").exists()
    write(project / "bot" / "Bot.py", "def main(agent):\n    agent.run()\n")
    write(project / "bot" / "config.yaml", "")
    assert main(["run", "bot", "--chat"]) == 2
    assert "bot holds an agent without a websocket, which --chat needs" in capsys.readouterr().err
    monkeypatch.setattr(sys, "stdin", None)
    assert main(["run", "bot", "--chat"]) == 2
    assert "standard input, which is closed" in capsys.readouterr().err


@pytest.mark.parametrize("taken", [False, True])
def test_the_chat_page_of_an_agent_is_shown_or_said_to_be_blocked(generated, monkeypatch, taken):
    monkeypatch.setattr(run_command, "_listens", lambda port: taken and port == 5000)
    app = plan(generated("agent", "agent"))
    assert app.also == (() if taken else ("chat page http://localhost:5000",))
    assert [warning.partition(",")[0] for warning in app.warnings] == (["port 5000 is in use"] if taken else [])


def test_a_broken_agent_configuration_is_not_quoted(generated, capsys, tmp_path):
    source = (generated("agent", "agent") / "LibraryAgent.py").read_text(encoding="utf-8")
    write(tmp_path / "bot" / "LibraryAgent.py", source)
    write(tmp_path / "bot" / "config.yaml", "nlp:\n  openai:\n    api_key: 'sk-secret\n")
    assert main(["run", str(tmp_path / "bot"), "-v"]) == 2
    printed = capsys.readouterr()
    assert "config.yaml is not a YAML file (line" in printed.err
    assert "sk-secret" not in printed.out + printed.err


def test_agent_requirements_are_those_of_the_agent_images():
    from besser.generators.agents.agent_dependencies import baf_requirements
    from besser.generators.docker_compose import docker_compose_generator

    dockerfile = Path(docker_compose_generator.__file__).with_name("templates") / "Dockerfile.j2"
    _, pinned = baf_requirements("")
    assert pinned == docker_compose_generator.PYARROW_REQUIREMENT
    assert '"{{ pyarrow_requirement }}"' in dockerfile.read_text(encoding="utf-8")


def test_react_installs_its_packages_when_they_are_missing_or_changed(tmp_path, monkeypatch):
    monkeypatch.setattr(run_command.shutil, "which", lambda name, **_: f"/tools/{name}")
    package = tmp_path / "package.json"
    write(package, '{"scripts": {"dev": "vite"}}')
    app = plan(tmp_path, port=4000)
    assert app.before == [["/tools/npm", "install", "--no-fund", "--no-audit"]]
    assert app.packages == ()  # so --install has nothing of its own to do, and says so
    # Without --strictPort Vite moves to another port when this one is taken, and the check would miss it.
    assert app.argv == ["/tools/npm", "run", "dev", "--", "--port", "4000", "--strictPort"]
    installed = tmp_path / "node_modules" / ".package-lock.json"
    write(installed, "{}")
    os.utime(package, (1000, 1000))
    assert plan(tmp_path).before == []
    os.utime(package, (time.time() + 60, time.time() + 60))
    assert plan(tmp_path).before != []


def test_a_package_json_without_a_dev_script_is_not_a_react_app(tmp_path):
    write(tmp_path / "package.json", '{"name": "tools"}')
    with pytest.raises(run_command._CannotRun, match="holds nothing 'besser run' starts"):
        plan(tmp_path)


def test_missing_tools_are_named(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
    monkeypatch.delenv("JAVA_HOME", raising=False)
    write(tmp_path / "ui" / "package.json", '{"scripts": {"dev": "vite"}}')
    write(tmp_path / "shop" / "pom.xml", "<project><java.version>21</java.version></project>")
    write(tmp_path / "web" / "docker-compose.yml", "services: {}\n")
    write(tmp_path / "web" / "frontend" / "package.json", "{}")
    assert "needs Node.js" in error_of(capsys, str(tmp_path / "ui"))
    assert "needs a JDK (21 or later)" in error_of(capsys, str(tmp_path / "shop"))
    message = error_of(capsys, str(tmp_path / "web"))
    assert message.startswith("the web app needs Docker, and 'docker' is not on the PATH; without Docker, ")
    assert "web/backend'" in message and "web/frontend'" in message
    write(tmp_path / "web" / "start.py", "")  # an app of BESSER 9.0 has none
    message, started = error_of(capsys, str(tmp_path / "web")), (tmp_path / "web" / "start.py").as_posix()
    assert f"without Docker, 'python{'' if os.name == 'nt' else '3'} {started}' installs" in message
    assert "web/backend" not in message
    message = error_of(capsys, str(tmp_path / "web"), "--port", "9000")
    assert "takes no --port" in message and "web/backend'" in message


# 'npm' as far as the check of a frontend uses it: it logs its arguments, and 'run dev' serves the port.
FAKE_NPM = '''\
#!{python}
import http.server, pathlib, sys
with open({log!r}, "a") as log:
    print(*sys.argv[1:3], file=log)
if "build" in sys.argv and pathlib.Path("broken.txt").exists():
    sys.exit("the page that does not build")
if "dev" in sys.argv:
    http.server.HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])),
                           http.server.SimpleHTTPRequestHandler).serve_forever()
'''


@pytest.fixture
def web(project, monkeypatch):
    """A web app whose uvicorn and npm are stand-ins, on a computer without Docker; 'npm.log' has what npm ran."""
    (project / "web").mkdir()
    (project / "api").rename(project / "web" / "backend")
    write(project / "web" / "docker-compose.yml", "services: {}\n")
    write(project / "web" / "frontend" / "package.json", '{"scripts": {"dev": "vite", "build": "vite build"}}')
    write(project / "bin" / "npm", FAKE_NPM.format(python=sys.executable, log=str(project / "npm.log")))
    (project / "bin" / "npm").chmod(0o755)
    monkeypatch.setenv("PATH", str(project / "bin"))
    # The usual ports count as taken: tests that run side by side would both start on them.
    monkeypatch.setattr(run_command, "_listens", lambda port: port in (3000, 8000))
    return project / "web"


@posix_only
@pytest.mark.parametrize("docker", ["missing", "not running"])
def test_a_check_of_a_web_app_without_docker_checks_both_parts(web, capsys, monkeypatch, docker):
    # Before: exit status 2, "without Docker, run each part in a terminal of its own", and agents stopped checking.
    if docker == "not running":
        write(web.parent / "bin" / "docker", f'''\
            #!{sys.executable}
            import sys
            print("{{}}") if "config" in sys.argv else sys.exit("no daemon")
            ''')
        (web.parent / "bin" / "docker").chmod(0o755)
    result = run_json(capsys, "web", "--check")
    assert result["exit_code"] == 0 and result["answered"], result
    assert result["output_dir"] == "web" and result["app"] == "the web app"
    assert result["other_addresses"][0].endswith("/docs")  # the backend's, beside the page to open
    why = "which is not running: no daemon" if docker == "not running" else "and 'docker' is not on the PATH"
    assert result["warnings"] == [f"the web app needs Docker, {why}; so the backend and the frontend were checked "
                                  "without it, each on its own"]
    assert (web.parent / "npm.log").read_text().splitlines() == ["install --no-fund", "run build", "run dev"]

    assert main(["run", "web", "--check"]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert [line.split(" answers ")[0] for line in printed] == [
        "OK without Docker: the FastAPI backend", "OK without Docker: the React app"]
    monkeypatch.setenv("PATH", os.defpath)  # for 'ps'
    assert_nothing_left(web / "backend")


@posix_only
@pytest.mark.parametrize("part, said", [("backend", "stopped by itself (exit status 3)"), ("frontend", "run build")])
def test_a_check_without_docker_fails_with_the_part_that_fails(web, capsys, part, said):
    write(web / part / {"backend": "crash.txt", "frontend": "broken.txt"}[part], "")
    result = run_json(capsys, "web", "--check")
    assert result["exit_code"] == 1
    error, = result["errors"]
    assert said in error
    assert {"backend": "the reason it crashed", "frontend": "the page that does not build"}[part] in result["output_tail"]
    assert main(["run", "web", "--check"]) == 1
    assert ("OK without Docker: the " + {"backend": "React app", "frontend": "FastAPI backend"}[part]
            in capsys.readouterr().out)  # the other part is checked too


@posix_only
def test_a_check_without_docker_names_a_tool_that_a_part_lacks(web, capsys):
    (web.parent / "bin" / "npm").unlink()
    result = run_json(capsys, "web", "--check")
    assert result["exit_code"] == 2 and "the React app needs Node.js" in result["errors"][0]
    assert error_of(capsys, "web", "--check", "--say", "Hello") == "--say is for an agent, and web holds the web app"
    assert "takes no --port" in error_of(capsys, "web", "--check", "--port", "9000")
    assert "without Docker, run each part" in error_of(capsys, "web")  # no check: as before


# 'docker compose' as far as run uses it: it logs its arguments, and 'up' serves the published port.
FAKE_DOCKER = '''\
#!{python}
import json, os, sys, http.server
arguments = sys.argv[1:]
with open({log!r}, "a") as log:
    print(os.environ.get("COMPOSE_PROJECT_NAME"), *arguments, file=log)
if "config" in arguments:
    print(json.dumps({{"services": {{"frontend": {{"ports": [{{"published": "{port}", "target": 3000}}]}}}}}}))
elif "up" in arguments:
    http.server.HTTPServer(("127.0.0.1", {port}), http.server.SimpleHTTPRequestHandler).serve_forever()
'''


@posix_only
@pytest.mark.parametrize("fails", [False, True])
def test_the_containers_of_a_check_are_removed_whatever_happens(tmp_path, monkeypatch, capsys, fails):
    port, log = free_port(), tmp_path / "docker.log"
    script = FAKE_DOCKER.format(python=sys.executable, log=str(log), port=port)
    write(tmp_path / "bin" / "docker", script.replace('elif "up" in arguments:', 'elif "up" in arguments:\n    sys.exit(1)')
          if fails else script)
    (tmp_path / "bin" / "docker").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    write(tmp_path / "web" / "docker-compose.yml", "services: {}\n")
    (tmp_path / "web" / "frontend").mkdir()
    result = run_json(capsys, str(tmp_path / "web"), "--check")
    assert result["exit_code"] == (1 if fails else 0), result
    up, down = log.read_text().splitlines()[-2:]
    project = f"besser-check-{os.getpid()} compose"  # not the user's own containers and data
    assert (up, down) == (f"{project} up --build", f"{project} down --volumes --rmi local")


@posix_only
def test_containers_a_check_could_not_remove_are_named_without_its_folder(tmp_path, monkeypatch, capsys):
    port = free_port()
    script = FAKE_DOCKER.format(python=sys.executable, log=str(tmp_path / "docker.log"), port=port)
    write(tmp_path / "bin" / "docker", script + 'elif "down" in arguments:\n    sys.exit(1)\n')
    (tmp_path / "bin" / "docker").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    write(tmp_path / "web" / "docker-compose.yml", "services: {}\n")
    warning, = run_json(capsys, str(tmp_path / "web"), "--check")["warnings"]
    assert warning.endswith(f"compose --project-name besser-check-{os.getpid()} down --volumes --rmi local'")


@posix_only
@pytest.mark.parametrize("mount", ["volume", "bind"])
def test_a_backend_in_docker_whose_records_do_not_fit_leads_to_a_migration_outside(generated, tmp_path, monkeypatch,
                                                                                   capsys, mount):
    """The backend names a command its container does not have, and the frontend goes on without it."""
    monkeypatch.syspath_prepend(str(generated("backend", "domain")))
    monkeypatch.delitem(sys.modules, "database_update", raising=False)
    import database_update
    import sqlalchemy

    comparison = types.SimpleNamespace(problems=["Book.title is gone"], migrate_helps=True)
    with pytest.raises(SystemExit) as refusal:
        database_update._refuse(comparison, "database ./data/Shop.db", sqlalchemy.create_engine("sqlite:///data/Shop.db"))
    monkeypatch.delitem(sys.modules, "database_update")

    port, log = free_port(), tmp_path / "docker.log"
    said = "".join(f"backend-1  | {line}\n" for line in str(refusal.value).splitlines())
    script = FAKE_DOCKER.format(python=sys.executable, log=str(log), port=port)
    script = script.replace('"services": {', f'"services": {{"backend": {{"volumes": [{{"type": "{mount}"}}]}}, ', 1)
    # The frontend goes on for a while; without the fix 'besser run' stays with it.
    up = f'elif "up" in arguments:\n    import time\n    print({said!r}, flush=True)\n    time.sleep({0 if mount == "bind" else 5})'
    write(tmp_path / "bin" / "docker", script.replace('elif "up" in arguments:', f"{up}\n    sys.exit(1)"))
    (tmp_path / "bin" / "docker").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.chdir(tmp_path)
    write(tmp_path / "web" / "docker-compose.yml", "services: {}\n")
    (tmp_path / "web" / "frontend").mkdir()
    result = run_json(capsys, "web")
    assert result["exit_code"] == 1 and log.read_text().splitlines()[-1] == "None compose down"
    assert "Correct the model" in "".join(result["output_tail"])
    steps = ["docker compose create backend", "docker compose cp backend:/app/data/. backend/data",
             "besser migrate backend", "docker compose cp backend/data/. backend:/app/data"]
    assert [line.strip() for line in result["errors"][0].splitlines()[1:5]] == (steps if mount == "volume" else [])
    assert ("run in web:" in result["errors"][0]) == (mount == "volume")


def compose_plan(folder: Path, monkeypatch, model: dict, existing_volume: str = "") -> run_command.App:
    """The --check of a Compose file that 'docker compose config' resolves to ``model``."""
    def docker(argv, **_):
        if "volume" in argv:
            return subprocess.CompletedProcess(argv, 0 if argv[-1] == existing_volume else 1)
        return subprocess.CompletedProcess(argv, 0, json.dumps(model) if "config" in argv else "29.0", "")

    write(folder / "compose.yaml", "")
    monkeypatch.setattr(run_command.shutil, "which", lambda name, **_: f"/tools/{name}")
    monkeypatch.setattr(run_command.subprocess, "run", docker)
    return plan(folder, check=True)


@pytest.mark.parametrize("volume, existing, refused", [
    ({"name": "customers"}, "customers", True),
    ({"name": "customers"}, "", False),  # the check makes it, and removes it
    ({"name": "customers", "external": True}, "customers", False),  # 'down' never removes it
    ({"name": "shop_data"}, "shop_data", False),  # of the project 'shop': the check has its own
])
def test_a_check_is_refused_where_it_would_remove_your_volume(tmp_path, monkeypatch, volume, existing, refused):
    model = {"name": "shop", "services": {"db": {"ports": [{"published": "5432", "protocol": "tcp"}]}},
             "volumes": {"data": volume}}
    if refused:
        with pytest.raises(run_command._CannotRun, match="names the volume customers itself, and it exists"):
            compose_plan(tmp_path, monkeypatch, model, existing)
    else:
        assert "--volumes" in compose_plan(tmp_path, monkeypatch, model, existing).cleanup


def test_a_check_waits_for_no_udp_port(tmp_path, monkeypatch):
    app = compose_plan(tmp_path, monkeypatch, {"name": "dns", "services": {"dns": {"ports": [
        {"published": "8053", "protocol": "tcp"}, {"published": "5353", "protocol": "udp"}]}}})
    assert app.other_ports == (8053,)


@posix_only
@pytest.mark.parametrize("end", ["SIGHUP", "SIGKILL"])
def test_the_containers_are_removed_when_the_terminal_is_gone_or_the_run_is_killed(tmp_path, end):
    port, log = free_port(), tmp_path / "docker.log"
    write(tmp_path / "bin" / "docker", FAKE_DOCKER.format(python=sys.executable, log=str(log), port=port))
    (tmp_path / "bin" / "docker").chmod(0o755)
    write(tmp_path / "web" / "docker-compose.yml", "services: {}\n")
    env = {"PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}"}
    with running(tmp_path, "web", env=env, stdout=subprocess.DEVNULL) as process:
        process.stderr.close()
        process.send_signal(getattr(signal, end))
        process.wait(60)
    deadline = time.monotonic() + 30
    while not log.read_text().endswith("compose down\n") and time.monotonic() < deadline:
        time.sleep(0.1)
    assert log.read_text().splitlines()[-1] == "None compose down"


@posix_only
def test_the_containers_are_removed_when_nobody_reads_the_output(tmp_path):
    """A caller that stopped reading: its pipe is full, and a line written to it is never taken."""
    port, log = free_port(), tmp_path / "docker.log"
    script = FAKE_DOCKER.format(python=sys.executable, log=str(log), port=port)
    write(tmp_path / "bin" / "docker", script.replace(
        'elif "up" in arguments:', 'elif "up" in arguments:\n    print("a line of the application\\n" * 100000)'))
    (tmp_path / "bin" / "docker").chmod(0o755)
    write(tmp_path / "web" / "docker-compose.yml", "services: {}\n")
    process = start(tmp_path, "web", env={"PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}"})
    with processes.guarded(process.pid, tmp_path, {}):
        while not log.exists() or "up" not in log.read_text():
            time.sleep(0.1)
        time.sleep(2)
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(20)
        finally:
            process.kill()
            process.communicate()
    assert process.returncode == 0
    assert log.read_text().splitlines()[-1] == "None compose down"


def test_a_port_docker_accepts_and_closes_does_not_serve():
    with socket.socket() as proxy:
        proxy.bind(("127.0.0.1", 0))
        proxy.listen()
        port = proxy.getsockname()[1]
        assert run_command._serves(port)  # accepted by the system, and kept open

        closer = threading.Thread(target=lambda: [proxy.accept()[0].close() for _ in range(2)])
        closer.start()
        assert not run_command._serves(port)
        closer.join(5)
    assert not run_command._serves(port)


# ── --install ───────────────────────────────────────────────────────────────

def test_install_makes_an_environment_that_regenerate_leaves_alone(tmp_path, monkeypatch, capsys):
    """The packages are a local project, so nothing is downloaded: a uvicorn that is the stand-in."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    wheel = tmp_path / "uvicorn-1.0-py3-none-any.whl"
    _write_wheel(wheel, "uvicorn", FAKE_UVICORN)
    assert main(["new", "model.py", "-q"]) == 0
    assert main(["generate", "rest_api", "model.py", "-o", "api", "-q"]) == 0
    recorded = (tmp_path / "api" / RECORD_FILENAME).read_bytes()
    write(tmp_path / "api" / "requirements.txt", f"{wheel.as_uri()}\n")

    result = run_json(capsys, "api", "--install", "--check", "--port", str(free_port()))
    assert result["exit_code"] == 0, result
    assert str(run_command._venv_python(tmp_path / "api")) in result["run"]
    # Later runs use it without --install.
    assert run_json(capsys, "api", "--check", "--port", str(free_port()))["run"].startswith(str(tmp_path / "api"))

    copied = []
    copytree = shutil.copytree

    def copy(source, target, **options):
        copytree(source, target, **options)
        copied.append(sorted(os.listdir(target)))

    monkeypatch.setattr(shutil, "copytree", copy)
    assert main(["regenerate", "rest_api", "model.py", "-o", "api", "--dry-run", "-q"]) == 0
    assert main(["regenerate", "rest_api", "model.py", "-o", "api", "-q"]) == 0
    # The dry run works on a copy of the folder, which must not take the environment (up to gigabytes) along.
    assert len(copied) == 1 and "rest_api.py" in copied[0] and run_command.VENV not in copied[0]
    assert run_command._venv_python(tmp_path / "api").is_file()
    assert (tmp_path / "api" / RECORD_FILENAME).read_bytes() == recorded


def test_install_replaces_an_environment_whose_python_is_gone(project, capsys, monkeypatch):
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    write(project / "api" / "requirements.txt", "")
    python = run_command._venv_python(project / "api")
    python.parent.mkdir(parents=True)
    if os.name != "nt":
        python.symlink_to(project / "removed" / "python")
    result = run_json(capsys, "api", "--install", "--check", "--port", str(free_port()))
    assert result["exit_code"] == 0, result
    assert result["run"].startswith(processes.shell_quoted(str(python)))
    # What the installed packages do not contain is not answered with --install again.
    write(project / "api" / "uvicorn.py", "import package_that_is_not_there\n")
    result = run_json(capsys, "api", "--install", "--check", "--port", str(free_port()))
    assert result["exit_code"] == 1
    assert "the packages just installed do not contain it" in result["errors"][0]
    assert "besser run" not in result["errors"][0]


def test_an_environment_gets_the_packages_that_a_later_build_added(project, capsys, monkeypatch):
    """Before: an app with its own .venv did not start any more once it had sign-in."""
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    requirements = project / "api" / "requirements.txt"
    write(requirements, "")
    assert run_json(capsys, "api", "--install", "--check", "--port", str(free_port()))["exit_code"] == 0
    installs = []
    monkeypatch.setattr(run_command._Run, "install", lambda self: installs.append(1))
    run_json(capsys, "api", "--check", "--port", str(free_port()))
    assert installs == []
    os.utime(requirements, (time.time() + 60, time.time() + 60))
    run_json(capsys, "api", "--check", "--port", str(free_port()))
    assert installs == [1]


def _write_wheel(path: Path, name: str, source: str) -> None:
    info = f"{name}-1.0.dist-info"
    files = {f"{name}.py": source, f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n",
             f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
    files[f"{info}/RECORD"] = "".join(f"{member},,\n" for member in [*files, f"{info}/RECORD"])
    with zipfile.ZipFile(path, "w") as wheel:
        for member, text in files.items():
            wheel.writestr(member, text)
