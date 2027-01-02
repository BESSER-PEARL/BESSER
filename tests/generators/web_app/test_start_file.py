"""``start.py`` of a generated web app: one command that installs, starts and opens it.

The app took two terminals and six commands, the first of which failed on a Mac with Homebrew's Python.

The tests run the generated file. Its ``pip`` installs nothing, ``npm`` and ``node`` are small Python programs, and the
"browser" writes down the address it is given, so nothing here needs the internet or Node.js.
"""
import ast
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import quote

import pytest

try:
    import fcntl
except ImportError:  # Windows, where the tests that need it are skipped
    fcntl = None

from besser.BUML.metamodel.gui import GUIModel, Module, Screen
from besser.BUML.metamodel.state_machine.agent import Agent
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.generators.web_app import WebAppGenerator

posix_only = pytest.mark.skipif(os.name == "nt", reason="the stand-ins for npm and node are POSIX scripts")

# Every stand-in begins with this. start.py gives the backend and npm process groups of their own, which nobody stops
# when start.py or pytest is killed. So they end themselves once the test's lock is free: the system frees it however
# pytest ends.
ENDS_WITH_THE_TEST = """
import fcntl, os, signal, threading
def end_with_the_test():
    try:
        fcntl.flock(os.open({lock!r}, os.O_RDONLY), fcntl.LOCK_SH)  # waits as long as the test has it
    finally:
        os.kill(0, signal.SIGKILL)  # the whole process group
threading.Thread(target=end_with_the_test, daemon=True).start()
"""

# Answers on a port, and starts a process of its own that would go on when only its parent is stopped.
SERVER = """
import http.server, os, subprocess, sys
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
open(os.path.join({here!r}, {name!r} + ".pids"), "w").write(f"{{os.getpid()}} {{child.pid}}")
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(404)
        self.end_headers()
http.server.ThreadingHTTPServer(("127.0.0.1", {port}), Handler).serve_forever()
"""


def _free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _default_signals():
    """As in a terminal: what a script starts in the background ignores Ctrl+C, and so would start.py, as intended."""
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, signal.SIG_DFL)


def _generate(folder, *agent_names, accounts=False):
    domain = DomainModel(name="Catalogue", types={Class(name="Book", attributes={
        Property(name="title", type=StringType)})})
    screen = Screen(name="Home", description="Home", is_main_page=True, view_elements=set())
    gui = GUIModel(name="CatalogueGUI", package="", versionCode="1", versionName="1.0",
                   modules={Module(name="M", screens={screen})}, description="")
    agents = [Agent(name) for name in agent_names]
    for agent in agents:
        agent.new_state("initial", initial=True)
    WebAppGenerator(domain, gui, output_dir=str(folder), agent_models=agents, accounts=accounts).generate()
    return folder


class App:
    """A generated app whose start file runs on free ports, with stand-ins for Node.js, npm and the browser."""

    def __init__(self, folder, *agent_names, accounts=False):
        self.folder = _generate(folder / "my app", *agent_names, accounts=accounts)  # a space, as in "web_app (1)"
        self.tools = folder / "tools"
        self.tools.mkdir()
        self.lock = (self.tools / "test.lock").open("w")
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        self.ends_with_the_test = ENDS_WITH_THE_TEST.format(lock=self.lock.name)
        self.backend_port, self.frontend_port = _free_port(), _free_port()
        start = self.folder / "start.py"
        text = start.read_text(encoding="utf-8")
        for name, port, own in (("BACKEND_PORT", 8000, self.backend_port), ("FRONTEND_PORT", 3000, self.frontend_port)):
            assert f"\n{name} = {port}" in text
            text = text.replace(f"\n{name} = {port}", f"\n{name} = {own}")
        start.write_text(text, encoding="utf-8")
        (self.folder / "backend" / "requirements.txt").write_text("", encoding="utf-8")
        self.backend(SERVER.format(here=str(self.tools), name="backend", port='int(os.environ["PORT"])'))
        self.tool("node", 'print("v22.1.0")')
        self.tool("npm", f"""
import json, os, sys
open({str(self.tools / "npm.calls")!r}, "a").write(json.dumps(sys.argv[1:]) + "\\n")
if sys.argv[1] == "install":
    os.makedirs("node_modules", exist_ok=True)
else:
    port = int(sys.argv[sys.argv.index("--port") + 1])
    exec({SERVER.format(here=str(self.tools), name="frontend", port="port")!r})
""")
        self.tool("browser", f'import sys; open({str(self.tools / "opened")!r}, "a").write(sys.argv[1] + "\\n")')
        self.process = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        """Stop the app, also when the test failed."""
        try:
            if self.process and self.process.poll() is None:
                self.interrupt(signal.SIGTERM)
        finally:
            self.lock.close()

    def backend(self, source):
        (self.folder / "backend" / "main_api.py").write_text(self.ends_with_the_test + source, encoding="utf-8")

    def tool(self, name, source):
        path = self.tools / name
        path.write_text(f"#!{sys.executable}\n{self.ends_with_the_test}\n{source}\n", encoding="utf-8")
        path.chmod(0o755)

    def start(self, **env):
        env = {**os.environ, "PATH": str(self.tools), "BROWSER": f"{self.tools / 'browser'} %s", **env}
        self.process = subprocess.Popen([sys.executable, str(self.folder / "start.py")], env=env, text=True,
                                        cwd=self.tools, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, start_new_session=True,
                                        preexec_fn=_default_signals)
        return self

    def output(self):
        """All it prints, once it has ended."""
        try:
            return self.process.communicate(timeout=60)[0]
        except subprocess.TimeoutExpired:
            self.process.terminate()  # it stops what it started
            try:
                printed = self.process.communicate(timeout=15)[0]
            except subprocess.TimeoutExpired:
                self.process.kill()
                printed = self.process.communicate()[0]
            pytest.fail(f"start.py still runs: {printed}")

    def opened(self):
        """The addresses the browser was given; waits for the first of this start."""
        path, deadline = self.tools / "opened", time.monotonic() + 60
        while not path.is_file() and time.monotonic() < deadline and self.process.poll() is None:
            time.sleep(0.05)
        if not path.is_file():
            pytest.fail(f"no browser was opened: {self.output()}")
        addresses = path.read_text(encoding="utf-8").split()
        path.unlink()
        return addresses

    def interrupt(self, signum=signal.SIGINT):
        self.process.send_signal(signum)
        return self.output()

    def npm_calls(self):
        path = self.tools / "npm.calls"
        calls = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []
        path.unlink(missing_ok=True)
        return calls

    def left_running(self):
        """The processes of the backend and the frontend, and those they started, that still run."""
        pids = [int(pid) for path in self.tools.glob("*.pids") for pid in path.read_text(encoding="utf-8").split()]
        assert pids, "nothing was started"
        return [pid for pid in pids if _runs(pid)]


def _runs(pid):
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False).stdout
    return bool(state.strip()) and not state.strip().startswith("Z")


def _status(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as answer:
            return answer.status
    except urllib.error.HTTPError as error:
        return error.code


@pytest.fixture
def app(tmp_path):
    with App(tmp_path) as made:
        yield made


# ── The file ────────────────────────────────────────────────────────────────

def test_every_app_has_the_same_start_file(tmp_path):
    plain, with_agent = _generate(tmp_path / "plain"), _generate(tmp_path / "agent", "Helper")
    content = (plain / "start.py").read_bytes()

    assert content == (with_agent / "start.py").read_bytes()
    assert content.startswith(b'"""Install this app') and b"\r" not in content


def test_an_old_python_can_read_it_and_it_needs_no_package(tmp_path):
    """It has to run to say which Python the app needs. A Mac's own python3 is 3.9."""
    source = (_generate(tmp_path) / "start.py").read_text(encoding="utf-8")
    tree = ast.parse(source, feature_version=(3, 6))
    imported = {(node.module if isinstance(node, ast.ImportFrom) else name.name).split(".")[0]
                for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom)) for name in node.names}

    assert imported <= sys.stdlib_module_names


def test_its_ports_are_those_of_the_generated_app(tmp_path):
    app = _generate(tmp_path)
    source = (app / "start.py").read_text(encoding="utf-8")
    ports = dict(re.findall(r"^(BACKEND|FRONTEND)_PORT = (\d+)", source, re.MULTILINE))

    assert f"port: {ports['FRONTEND']}," in (app / "frontend" / "vite.config.ts").read_text(encoding="utf-8")
    assert f'os.environ.get("PORT", {ports["BACKEND"]})' in (app / "backend" / "main_api.py").read_text(encoding="utf-8")


def test_the_readme_names_it_first(tmp_path):
    readme = (_generate(tmp_path) / "README.md").read_text(encoding="utf-8")

    assert re.findall(r"^## (.+)$", readme, re.MULTILINE)[:3] == [
        "Start it", "Run it with Docker", "Run it without Docker"]
    section = readme.split("## Start it\n")[1].split("\n## ")[0]
    assert "on Debian and Ubuntu with the package\n`python3-venv`" in section
    assert re.findall(r"```bash\n(.*?)```", section, re.DOTALL) == ["python3 start.py\n"]
    assert "`python start.py`" in section and "agent" not in section


@pytest.mark.parametrize("names, sentence", [
    (["Helper"], "It does not start the agent: start it as described in"),
    (["Helper", "Sales"], "It does not start the agents: start each one as described in"),
])
def test_the_readme_says_that_it_starts_no_agent(tmp_path, names, sentence):
    readme = (_generate(tmp_path, *names) / "README.md").read_text(encoding="utf-8")

    assert sentence in readme.split("## Start it\n")[1].split("\n## ")[0]


# ── Starting and stopping ───────────────────────────────────────────────────

@posix_only
def test_one_command_installs_starts_and_opens_the_app(app):
    addresses = app.start().opened()

    assert addresses == [f"http://localhost:{app.frontend_port}"]
    assert _status(app.backend_port) == _status(app.frontend_port) == 404  # both answer
    assert len(app.left_running()) == 4

    printed = app.interrupt()
    assert app.process.returncode == 0
    assert f"Your app is running: http://localhost:{app.frontend_port}\n" in printed
    assert "agent" not in printed
    assert app.left_running() == []


@posix_only
@pytest.mark.parametrize("no_account_yet, own_code", [(True, None), (False, None), (True, "my-own-code"), (True, "ab-cd-ef"),
                                                      (True, "grüne Boote & 100 % 'Äpfel'?#=+/!")])
def test_it_opens_the_page_for_the_first_account_with_the_code_the_backend_was_given(
        tmp_path, monkeypatch, no_account_yet, own_code):
    """Once somebody has an account, it opens the app like any other. A code the backend would not use is not in the link."""
    monkeypatch.delenv("SETUP_CODE", raising=False)
    if own_code:
        monkeypatch.setenv("SETUP_CODE", own_code)
    with App(tmp_path, accounts=True) as app:
        app.backend(f"""
import http.server, os
class Status(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{{"sign_up_open": {json.dumps(no_account_yet)}}}')
open({str(app.tools / "code")!r}, "w").write(os.environ["SETUP_CODE"])
http.server.ThreadingHTTPServer(("127.0.0.1", int(os.environ["PORT"])), Status).serve_forever()
""")
        addresses = app.start().opened()
        code = (app.tools / "code").read_text(encoding="utf-8")
        printed = app.interrupt()

    url = f"http://localhost:{app.frontend_port}"
    with_code = f"{url}/#setup={quote(code, safe='')}"
    assert len(code.replace("-", "")) >= 8
    assert (code == own_code) is (own_code not in (None, "ab-cd-ef"))
    assert ("SETUP_CODE has fewer than 8" in printed) is (own_code == "ab-cd-ef")
    assert addresses == [with_code if no_account_yet else url]
    assert (with_code in printed) is no_account_yet


@posix_only
@pytest.mark.parametrize("signum", [signal.SIGTERM, getattr(signal, "SIGHUP", None)])
def test_nothing_goes_on_when_the_terminal_is_closed(app, signum):
    app.start().opened()

    app.interrupt(signum)
    assert app.left_running() == []


@posix_only
def test_nothing_goes_on_when_the_test_is_cut_short(tmp_path):
    """About 95 servers of these tests still ran after three days: nobody was left to stop them."""
    with App(tmp_path) as app:
        app.start().opened()
        assert len(app.left_running()) == 4
        app.process.kill()
        app.process.wait()

    deadline = time.monotonic() + 10
    while app.left_running() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert app.left_running() == []


@posix_only
def test_a_later_start_installs_only_what_changed(app):
    app.start().opened()
    assert "Installing" in app.interrupt()
    install, run = app.npm_calls()
    assert install[0] == "install" and run[0] == "run"
    assert "--include=dev" in install  # Vite is one of them, and NODE_ENV=production leaves them out
    assert "--loglevel=http" in install  # without it, npm 10 only says "Exit handler never called!" when it is offline

    app.start().opened()
    assert "Installing" not in app.interrupt()
    assert [call[0] for call in app.npm_calls()] == ["run"]

    package = app.folder / "frontend" / "package.json"
    package.write_text(package.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    app.start().opened()
    printed = app.interrupt()
    assert "The frontend is installed." in printed and "The backend is installed." not in printed

    (app.folder / "backend" / "requirements.txt").write_text("# none\n", encoding="utf-8")
    app.start().opened()
    printed = app.interrupt()
    assert "The backend is installed." in printed and "The frontend is installed." not in printed


@posix_only
def test_an_environment_that_no_longer_works_is_made_again(app):
    """Its Python was removed, or its creation was interrupted before pip was in it."""
    app.start().opened()
    app.interrupt()
    python = app.folder / "backend" / ".venv" / "bin" / "python"
    python.unlink()
    python.symlink_to(app.tools / "gone")

    app.start().opened()
    assert "The backend is installed." in app.interrupt()

    subprocess.run([python, "-m", "pip", "uninstall", "-y", "pip"], check=True, capture_output=True)
    app.start().opened()
    assert "The backend is installed." in app.interrupt()


@posix_only
def test_an_interrupted_update_is_finished_by_the_next_start(app):
    """Also when requirements.txt is back to what was installed before: some packages were replaced already."""
    app.start().opened()
    app.interrupt()
    requirements = app.folder / "backend" / "requirements.txt"
    requirements.write_text("--no-such-option\n", encoding="utf-8")
    app.start().output()
    requirements.write_text("", encoding="utf-8")

    app.start().opened()
    assert "The backend is installed." in app.interrupt()


@posix_only
def test_a_second_start_during_the_installation_touches_nothing(app):
    """An impatient second double-click: two installations in one folder left packages out, and later starts took
    them for installed."""
    waiting = app.tools / "waiting"
    app.tool("npm", f"""
import os, pathlib, sys, time
if sys.argv[1] == "install":
    pathlib.Path({str(waiting)!r}).touch()
    while os.path.exists({str(waiting)!r}):
        time.sleep(0.05)
""" + (app.tools / "npm").read_text(encoding="utf-8").split("\n", 1)[1])
    first = app.start().process
    deadline = time.monotonic() + 30
    while not waiting.exists() and time.monotonic() < deadline:
        time.sleep(0.05)

    second = app.start().process
    app.process = first  # the one the fixture stops
    try:
        printed = second.communicate(timeout=10)[0]
    except subprocess.TimeoutExpired:
        second.terminate()
        pytest.fail(f"the second start goes on: {second.communicate()[0]}")
    finally:
        waiting.unlink()
    app.opened()
    assert "The frontend is installed." in app.interrupt()
    assert second.returncode == 1
    assert printed == "\nThis app is being started in another window: use that one, or close it and start the app again.\n"
    assert [call[0] for call in app.npm_calls()] == ["install", "run"]


@posix_only
def test_it_says_that_it_starts_no_agent(tmp_path):
    with App(tmp_path, "Helper") as app:
        app.start().opened()
        printed = app.interrupt()

    assert "Its agents are not started: the readme.txt of each agent, in the folder agents, says how to" in printed
    assert "README.md" not in printed  # that of a repository the editor pushed to has no such command
    assert "To start the agent for the web app" in (app.folder / "agents" / "helper" / "readme.txt").read_text("utf-8")


# ── What can go wrong: a sentence that says what to do, and nothing left running ────────────────

def _refused(app, sentence):
    """What it printed. It ends with ``sentence``, without a traceback, and leaves nothing running."""
    printed = app.output()
    assert app.process.returncode == 1, printed
    assert printed.rstrip().endswith(sentence), printed
    assert "start.py\", line" not in printed
    for port in (app.backend_port, app.frontend_port):
        with pytest.raises(OSError):
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
    return printed


@posix_only
@pytest.mark.parametrize("node, found", [
    ('print("v20.11.1")', "has v20.11.1"),
    ("raise SystemExit(126)", "has none"),  # a version manager's command, with no version chosen
    (None, "has none"),
])
def test_node_is_missing_or_too_old(app, node, found):
    if node:
        app.tool("node", node)
    else:
        (app.tools / "node").unlink()

    _refused(app.start(), f"This app needs Node.js 22 or later and this computer {found}: install it from "
                          "https://nodejs.org/en/download, then start the app again in a new terminal window.")
    assert not (app.folder / "backend" / ".venv").exists()


@posix_only
def test_python_is_too_old(app):
    start = app.folder / "start.py"
    start.write_text(start.read_text(encoding="utf-8").replace("\nPYTHON = (3, 11)", "\nPYTHON = (3, 29)"),
                     encoding="utf-8")
    version = f"{sys.version_info[0]}.{sys.version_info[1]}"

    _refused(app.start(), f"This app needs Python 3.29 or later and this is Python {version}: install a newer one from "
                          "https://www.python.org/downloads/, then start the app again in a new terminal window.")


@posix_only
def test_a_newer_python_on_the_path_is_used(app):
    """``python3`` is Apple's 3.9 on a Mac whose Homebrew Python is ``python3.13``."""
    start = app.folder / "start.py"
    start.write_text(start.read_text(encoding="utf-8").replace("\nPYTHON = (3, 11)", "\nPYTHON = (3, 28)"),
                     encoding="utf-8")
    app.tool("python3.28", "raise SystemExit(1)")  # a version manager's command for a Python that is not installed
    app.tool("python3.29", 'import sys; print("started with", *sys.argv[1:])')

    assert app.start().output() == f"started with {start}\n"


@posix_only
@pytest.mark.parametrize("part", ["backend", "frontend"])
def test_a_port_is_in_use(app, part):
    port = getattr(app, f"{part}_port")
    with socket.create_server(("127.0.0.1", port)):
        printed = app.start().output()

    assert app.process.returncode == 1
    assert printed == (f"\nAnother program uses port {port}, which this app needs: stop that program (it may be this app, "
                       "started in another window), then start the app again.\n")
    assert app.npm_calls() == []


NPM_10_HIDES_IT = "npm error Exit handler never called!\nnpm error This is an error with npm itself."


@posix_only
@pytest.mark.parametrize("said, advice", [
    ("npm error code ENOTFOUND", "check the internet connection"),
    (f"npm http fetch GET https://registry.npmjs.org/vite attempt 3 failed with EAI_AGAIN\n{NPM_10_HIDES_IT}",
     "check the internet connection"),
    (f"npm http fetch GET https://registry.npmjs.org/vite attempt 3 failed with SELF_SIGNED_CERT_IN_CHAIN\n{NPM_10_HIDES_IT}",
     "correct that"),
    ("npm error code EACCES", "correct that"),
    ("npm error code ENOSPC", "correct that"),
])
def test_an_installation_fails(app, said, advice):
    """The other part's installation is stopped, and what npm said is shown."""
    app.tool("npm", f"print({said!r}); raise SystemExit(1)")

    printed = _refused(app.start(), f"The frontend could not be installed, for the reason above: {advice}, then start "
                                    "the app again.")
    assert f"\nThe end of logs/frontend.log:\n{said}\n" in printed and "Starting the app" not in printed


@posix_only
@pytest.mark.parametrize("requirements, advice", [
    ("--index-url http://127.0.0.1:9/simple\nfastapi\n", "check the internet connection"),  # nothing answers there
    ("--no-such-option\n", "correct that"),
])
def test_the_packages_of_the_backend_cannot_be_installed(app, requirements, advice):
    (app.folder / "backend" / "requirements.txt").write_text(requirements, encoding="utf-8")

    _refused(app.start(PIP_RETRIES="1"), f"The backend could not be installed, for the reason above: {advice}, then "
                                         "start the app again.")


@posix_only
@pytest.mark.parametrize("half_made", [False, True])
def test_python_comes_without_ensurepip(app, half_made):
    """Debian and Ubuntu have it in a package of its own. "Check the internet connection" sent people the wrong way."""
    without = app.tools / "without"
    without.mkdir()
    (without / "ensurepip.py").write_text("raise ModuleNotFoundError", encoding="utf-8")
    environment = app.folder / "backend" / ".venv"
    if half_made:  # by "python3 -m venv .venv", which leaves it so
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", environment], check=True)
    version = f"{sys.version_info[0]}.{sys.version_info[1]}"

    printed = _refused(app.start(PYTHONPATH=str(without)), (
        f"The Python {version} of this computer lacks a part that this app needs, ensurepip: on Debian and Ubuntu, "
        f"install it with 'sudo apt install python{version}-venv', then start the app again."))
    assert len(printed.strip().splitlines()) == 1
    assert app.npm_calls() == [] and environment.exists() == half_made

    app.start().opened()  # once the package is installed
    assert "The backend is installed." in app.interrupt()


@posix_only
@pytest.mark.parametrize("make", [lambda logs: logs.write_text("mine", encoding="utf-8"),
                                  lambda logs: logs.symlink_to("nowhere")], ids=["a file", "a link to nowhere"])
def test_what_is_where_the_logs_go_is_no_folder(app, make):
    logs = app.folder / "logs"
    make(logs)

    _refused(app.start(), f"This app writes in a folder named logs, and {logs} is not a folder: rename it, then start "
                          "the app again.")
    assert os.readlink(logs) == "nowhere" if logs.is_symlink() else logs.read_text(encoding="utf-8") == "mine"


@posix_only
@pytest.mark.skipif(os.name != "nt" and os.geteuid() == 0, reason="root can write anywhere")
@pytest.mark.parametrize("folder, file", [(".", "logs"), ("logs", "logs/start.log")])  # logs: a first start with sudo
def test_a_folder_cannot_be_written_to(app, folder, file):
    closed = app.folder / folder
    closed.mkdir(exist_ok=True)
    closed.chmod(0o555)
    try:
        _refused(app.start(), f"This app cannot use {app.folder / file} (Permission denied): correct that, or copy the "
                              "app to a folder of your own, then start it again.")
    finally:
        closed.chmod(0o755)
    assert app.npm_calls() == []


@posix_only
def test_a_folder_has_a_colon_in_its_name(app):
    """The Finder of a Mac shows it as a slash. PATH cannot name such a folder, so neither venv nor npm works in it."""
    app.folder = app.folder.rename(app.folder.with_name("24:12"))

    printed = _refused(app.start(), f"This app cannot run in {app.folder}, because of the ':' in that path: rename the "
                                    "folder that has it in its name, then start the app again.")
    assert len(printed.strip().splitlines()) == 1 and not (app.folder / "logs").exists()


@posix_only
def test_the_backend_does_not_start(app):
    app.backend('raise SystemExit("no such table: book")')

    printed = _refused(app.start(), "The backend stopped, for the reason above: correct that, then start the app again.")
    assert "\nThe end of logs/backend.log:\nno such table: book\n" in printed


@posix_only
def test_a_part_that_stops_later_stops_the_app(app):
    app.start().opened()
    os.kill(int((app.tools / "backend.pids").read_text(encoding="utf-8").split()[0]), signal.SIGKILL)

    _refused(app, "The backend stopped, for the reason above: correct that, then start the app again.")
    assert app.left_running() == []


@posix_only
def test_only_the_start_file_was_unpacked(app):
    """Windows shows the inside of a zip file, and a double-click there unpacks only the file."""
    alone = app.tools / "start.py"
    alone.write_bytes((app.folder / "start.py").read_bytes())
    app.folder = app.tools

    _refused(app.start(), "The folders backend and frontend are not beside start.py: unpack the whole zip file, then "
                          "start the start.py in the unpacked folder.")
    assert not (app.tools / "logs").exists()
