"""Install this app, start it and open it in the browser.

    python3 start.py        on Windows: python start.py, or double-click this file

It needs Python 3.11 or later and Node.js 22 or later, and nothing else. Ctrl+C stops everything it started.
The first start installs the backend's packages in backend/.venv and the frontend's in frontend/node_modules;
later ones skip what is still up to date. What both report while they run is in the folder logs.
"""
# An older Python has to read this file too, to say which one the app needs: no syntax newer than Python 3.6.
# No "#!/usr/bin/env python3" line: Python's launcher on Windows reads it, and can find the Microsoft Store's python3.
import hashlib
import http.client
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

PYTHON = (3, 11)
NODE = 22
BACKEND_PORT = 8000  # where the frontend looks for the backend
FRONTEND_PORT = 3000

APP = Path(__file__).resolve().parent
LOGS = APP / "logs"
WINDOWS = os.name == "nt"
VENV_PYTHON = APP / "backend" / ".venv" / ("Scripts/python.exe" if WINDOWS else "bin/python")
# Each command leads a process group of its own, so what it starts can be stopped with it.
OWN_GROUP = {"creationflags": 0x200} if WINDOWS else {"start_new_session": True}  # CREATE_NEW_PROCESS_GROUP
ANSWER_SECONDS = 120  # the first import of new packages is slow where a virus scanner reads them
STOP_SECONDS = 5


class CannotRun(Exception):
    """Why the app does not run, with what to do about it."""


class Stopped(Exception):
    """Ctrl+C was pressed, or the terminal closed."""


class Part:
    """The backend or the frontend. Its commands run one after the other and write to its log."""

    def __init__(self, name, installed, *manifests):
        self.name = name
        self.folder = APP / name
        self.log = LOGS / (name + ".log")
        self.log.write_bytes(b"")
        self.installed = self.folder / installed  # holds the fingerprint of what was installed last
        self.manifests = [self.folder / manifest for manifest in manifests]
        self.process = None

    def fingerprint(self):
        """What the files that name the packages hold."""
        digest = hashlib.sha256()
        for manifest in self.manifests:
            digest.update(manifest.read_bytes() if manifest.is_file() else b"")
        return digest.hexdigest()

    def is_installed(self):
        return self.installed.is_file() and self.installed.read_text() == self.fingerprint()

    def run(self, command, **env):
        with self.log.open("ab") as log:
            self.process = subprocess.Popen([str(word) for word in command], cwd=str(self.folder),
                                            env=dict(os.environ, **env), stdin=subprocess.DEVNULL,
                                            stdout=log, stderr=subprocess.STDOUT, **OWN_GROUP)

    def failed(self, reason):
        """The error for a command of this part that ended, after the end of what it wrote."""
        lines = self.log.read_bytes().decode("utf-8", "replace").strip().splitlines()
        say("", "The end of logs/%s:" % self.log.name, *lines[-10:])
        return CannotRun(reason)


def say(*lines):
    print(*lines, sep="\n", flush=True)


def runs(*command):
    """Whether a short command works."""
    try:
        return subprocess.call([str(word) for word in command], stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0
    except OSError:
        return False


def use_a_supported_python():
    """Go on with another Python of this computer when this one is too old: on a Mac, python3 can be Apple's 3.9
    with a newer one beside it. On Windows, a double-click takes the newest."""
    if sys.version_info >= PYTHON:
        return
    for minor in range(PYTHON[1], 30) if not WINDOWS else ():
        newer = shutil.which("python3.%d" % minor)
        if newer and runs(newer, "-c", ""):
            os.execv(newer, [newer, str(APP / "start.py")])
    raise CannotRun("This app needs Python %d.%d or later and this is Python %d.%d: install a newer one from "
                    "https://www.python.org/downloads/, then start the app again in a new terminal window."
                    % (PYTHON + sys.version_info[:2]))


def find_npm():
    """The path of npm: on Windows it is npm.cmd, which only its full name starts."""
    node, npm = shutil.which("node"), shutil.which("npm")
    version = subprocess.check_output([node, "--version"]).decode().strip() if node else ""
    major = re.match(r"v(\d+)", version)
    if npm and major and int(major.group(1)) >= NODE:
        return npm
    found = "has %s%s" % (version, "" if npm else " without npm") if version else "has none"
    raise CannotRun("This app needs Node.js %d or later and this computer %s: install it from "
                    "https://nodejs.org/en/download, then start the app again in a new terminal window."
                    % (NODE, found))


def check_ports():
    for port in (FRONTEND_PORT, BACKEND_PORT):
        try:
            socket.create_connection(("localhost", port), timeout=0.5).close()
        except OSError:
            continue
        raise CannotRun("Another program uses port %d, which this app needs: stop that program (it may be this app, "
                        "started in another window), then start the app again." % port)


def install_commands(backend, frontend, npm):
    """The commands that install what is missing or out of date, for each part that needs any."""
    commands = {}
    has_python, has_pip = runs(VENV_PYTHON, "-c", ""), runs(VENV_PYTHON, "-m", "pip", "--version")
    if not has_pip or not backend.is_installed():
        commands[backend] = [[VENV_PYTHON, "-m", "pip", "install", "--disable-pip-version-check",
                              "-r", "requirements.txt"]]
        if not has_python:
            commands[backend].insert(0, [sys.executable, "-m", "venv", "--clear", ".venv"])
        elif not has_pip:  # its creation was interrupted, or a tool made it that has no use for pip
            commands[backend].insert(0, [VENV_PYTHON, "-m", "ensurepip"])
    if not frontend.is_installed():
        commands[frontend] = [[npm, "install", "--no-audit", "--no-fund"]]
    return commands


def install(commands, pause):
    """Run the commands of each part, the parts side by side."""
    if commands:
        say("Installing what the app needs. The first time, this can take a minute or two ...")
    for part, left in commands.items():
        part.run(left.pop(0))
    while commands:
        for part, left in list(commands.items()):
            if part.process.poll() is None:
                continue
            if part.process.returncode != 0:
                raise part.failed("The %s could not be installed, for the reason above: check the internet connection, "
                                  "then start the app again." % part.name)
            if left:
                part.run(left.pop(0))
                continue
            part.installed.write_text(part.fingerprint())
            say("  The %s is installed." % part.name)
            del commands[part]
        pause()


def answers(port):
    connection = http.client.HTTPConnection("localhost", port, timeout=2)
    try:
        connection.request("GET", "/")
        connection.getresponse()
        return True
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def check_running(part):
    if part.process.poll() is not None:
        raise part.failed("The %s stopped, for the reason above: correct that, then start the app again." % part.name)


def wait_until_it_answers(part, port, pause):
    deadline = time.monotonic() + ANSWER_SECONDS
    while not answers(port):
        check_running(part)
        if time.monotonic() > deadline:
            raise part.failed("The %s did not answer on port %d within %d seconds: start the app again."
                              % (part.name, port, ANSWER_SECONDS))
        pause()


def network_address():
    """The address of this computer in its network, or None. It sends nothing: it asks which one would be used."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))
            address = probe.getsockname()[0]
        except OSError:
            return None
    return None if address.startswith(("127.", "0.")) else address


def open_browser(url):
    # Without a screen, Python could open a text browser over this terminal.
    if sys.platform.startswith("linux") and not any(
            os.environ.get(name) for name in ("DISPLAY", "WAYLAND_DISPLAY", "BROWSER")):
        return
    webbrowser.open(url)


def stop(parts):
    """Stop what the parts run, with everything that it started."""
    started = [part.process for part in parts if part.process]
    if WINDOWS:
        for process in started:
            subprocess.call(["taskkill", "/F", "/T", "/PID", str(process.pid)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return
    for signum in (signal.SIGTERM, signal.SIGKILL):
        for process in started:
            try:
                os.killpg(process.pid, signum)
            except (ProcessLookupError, PermissionError):
                pass  # it has ended
        deadline = time.monotonic() + STOP_SECONDS
        while any(process.poll() is None for process in started) and time.monotonic() < deadline:
            time.sleep(0.05)


def run(parts, pause):
    """Install, start and watch the app. ``parts`` gets what the caller has to stop."""
    if not all((APP / name).is_dir() for name in ("backend", "frontend")):
        raise CannotRun("The folders backend and frontend are not beside start.py: unpack the whole zip file, then "
                        "start the start.py in the unpacked folder.")
    npm = find_npm()
    check_ports()
    LOGS.mkdir(exist_ok=True)
    backend = Part("backend", ".venv/.installed", "requirements.txt")
    frontend = Part("frontend", "node_modules/.installed", "package.json", "package-lock.json")
    parts += [backend, frontend]
    install(install_commands(backend, frontend, npm), pause)

    say("Starting the app ...")
    backend.run([VENV_PYTHON, "main_api.py"], PORT=str(BACKEND_PORT), PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    frontend.run([npm, "run", "dev", "--", "--port", FRONTEND_PORT, "--strictPort"])
    wait_until_it_answers(backend, BACKEND_PORT, pause)
    wait_until_it_answers(frontend, FRONTEND_PORT, pause)

    url, address = "http://localhost:%d" % FRONTEND_PORT, network_address()
    say("", "Your app is running: " + url)
    if address:
        say("On a phone in the same network: http://%s:%d" % (address, FRONTEND_PORT))
    if (APP / "agents").is_dir():
        say("Its agents are not started: README.md and the readme.txt of each agent say how to start them.")
    say("", "Press Ctrl+C to stop it.")
    open_browser(url)
    while True:
        check_running(backend)
        check_running(frontend)
        pause()


def main():
    stop_requested = []

    def request_stop(*_):
        stop_requested.append(True)

    def pause():
        time.sleep(0.1)
        if stop_requested:
            raise Stopped

    parts = []
    try:
        use_a_supported_python()
        sys.stdout.reconfigure(errors="replace")  # a log can hold letters that a Windows terminal lacks
        # A handler that only takes a note cannot interrupt the start or the end of a process halfway.
        for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGBREAK"):
            signum = getattr(signal, name, None)
            if signum and signal.getsignal(signum) is not signal.SIG_IGN:
                signal.signal(signum, request_stop)
        try:
            run(parts, pause)
        finally:
            stop(parts)
    except Stopped:
        say("", "The app is stopped.")
        return 0
    except CannotRun as reason:
        say("", str(reason))
        if WINDOWS and sys.stdin.isatty():  # a window that a double-click opened closes with the program
            input("Press Enter to close this window.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
