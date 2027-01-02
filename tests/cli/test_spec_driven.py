"""``besser spec-driven run`` as a user runs it: the real SDK, orchestrator and checks, a scripted model.

The model is an HTTP server on 127.0.0.1 (``fake_model_server``), or the SDK's client replaced by the engine
tests' fake: no test here can reach a provider (``_network_guard``).
"""

import argparse
import ast
import json
import logging
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import besser.cli
from besser.cli.main import _COMMAND_MODULES, build_parser, main
from tests.cli.conftest import INVALID_MODEL, LIBRARY_MODEL, TWO_DOMAIN_MODELS
from tests.spec_driven_agent.conftest import (  # noqa: F401 (autouse: no network, no catalog, no vocabulary)
    _network_guard,
    _no_model_catalog,
    _no_tokenizer_download,
)

pytest.importorskip("openai")
pytest.importorskip("anthropic")

from besser.spec_driven_agent.agent.tools import _SHELL_TOOLS  # noqa: E402
from tests.cli.fake_model_server import FakeModelServer, Script  # noqa: E402
from tests.spec_driven_agent.run_transport import FakeAnthropic, Step, Usage  # noqa: E402

KEY = "sk-test-0123456789abcdefghij"
_VARIABLES = ("BESSER_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY", "MISTRAL_API_KEY",
              "NEBIUS_API_KEY", "ANTHROPIC_BASE_URL", "OPENAI_BASE_URL", "MISTRAL_BASE_URL", "NEBIUS_BASE_URL",
              "BESSER_MODEL_CATALOG", "BESSER_OUTPUT")


@pytest.fixture(autouse=True)
def project(tmp_path, monkeypatch):
    """A folder with model.py, and no key or endpoint of the developer's in the environment."""
    from besser.llm.catalog import load_model_catalog

    for name in _VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model.py").write_text(LIBRARY_MODEL, encoding="utf-8")
    load_model_catalog.cache_clear()
    yield tmp_path
    load_model_catalog.cache_clear()


def run(capsys, *args, output="app", spec="A REST API"):
    """The exit status, the JSON object and standard error of one run; the key is in none of them."""
    status = main(["spec-driven", "run", "--model", "model.py", "--spec", spec, "-o", output, *args, "--json"])
    out, err = capsys.readouterr()
    assert KEY not in out + err
    return status, json.loads(out), err


def write_file(path, content):
    return Step(calls=[("write_file", {"path": path, "content": content})])


# ── whole runs ──────────────────────────────────────────────────────────────


def test_a_run_delivers_an_app_and_modify_changes_it(project, capsys, monkeypatch):
    monkeypatch.setenv("BESSER_API_KEY", KEY)
    with FakeModelServer(Script([write_file("NOTES.md", "# Notes\n")])) as server:
        status, result, err = run(capsys, "--provider", "local", "--base-url", server.url)

        assert (status, result["outcome"], result["errors"]) == (0, "delivered", [])
        assert {"app/backend/main_api.py", "app/NOTES.md"} <= set(result["files"])
        assert not any(".besser_" in path for path in result["files"])
        assert result["generator"] == "generate_fastapi_backend" and result["findings"]["blocker"] == []
        assert result["tokens"] > 0 and result["seconds"] > 0 and result["cost_usd"] == 0
        # Said before it starts: provider, model, endpoint, where the key is from, both caps.
        assert err.startswith(f"spec-driven: local qwen2.5-coder:7b at {server.url}, key from BESSER_API_KEY; "
                              "at most $2.00 and 30 minutes (this model is counted as free")

        assert {authorization for authorization, _body in server.requests} == {f"Bearer {KEY}"}
        offered = {tool["function"]["name"] for _auth, body in server.requests for tool in body.get("tools") or []}
        assert "write_file" in offered and not offered & _SHELL_TOOLS
        assert {body["model"] for _auth, body in server.requests} == {"qwen2.5-coder:7b"}
        for path in Path("app").rglob("*"):
            assert not path.is_file() or KEY.encode() not in path.read_bytes(), path

        Path("app/mine.txt").write_text("my own file", encoding="utf-8")
        Path("app/.env").write_text("SECRET_KEY=mine", encoding="utf-8")
        sent = len(server.requests)
        status, result, _err = run(capsys, "--provider", "local", "--base-url", server.url)
        assert status == 2 and "app is not empty" in result["errors"][0] and "--modify" in result["errors"][0]
        assert len(server.requests) == sent

        server.script.phase2 = [write_file("CHANGES.md", "# Changes\n")]
        status, result, _err = run(capsys, "--provider", "local", "--base-url", server.url, "--modify",
                                   spec="Add a list of changes")

    assert (status, result["outcome"], result["modify"]) == (0, "delivered", True)
    assert "app/CHANGES.md" in result["files"] and "app/backend/main_api.py" not in result["files"]
    assert Path("app/mine.txt").read_text(encoding="utf-8") == "my own file"
    assert Path("app/.env").read_text(encoding="utf-8") == "SECRET_KEY=mine"


def test_a_blocker_left_in_the_app_fails_the_run(capsys):
    with FakeModelServer(Script([write_file("backend/broken.py", "def broken(:\n")])) as server:
        status, result, _err = run(capsys, "--provider", "local", "--base-url", server.url)

    assert (status, result["outcome"]) == (1, "incomplete")
    assert result["findings"]["blocker"] and any("broken.py" in error for error in result["errors"])
    assert "app/backend/broken.py" in result["files"]


def test_the_cost_cap_stops_the_run(capsys, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    script = Script([write_file(f"notes/{number}.md", "x\n") for number in range(50)])
    script.usage = lambda _served: Usage(20_000, 5_000)  # $0.09 a call of gpt-6-sol
    with FakeModelServer(script) as server:
        status, result, _err = run(capsys, "--provider", "openai", "--llm", "gpt-6-sol", "--base-url", server.url,
                                   "--max-cost", "0.5")

    assert (status, result["outcome"]) == (1, "incomplete")
    assert result["errors"][0].startswith("the work is not finished: ") and "(--max-cost)" in result["errors"][0]
    assert 0 < result["cost_usd"] <= 0.5 and result["max_cost_usd"] == 0.5
    assert "app/notes/0.md" in result["files"] and "app/notes/49.md" not in result["files"]


def test_ctrl_c_stops_the_run_and_says_what_was_kept(capsys):
    before = signal.getsignal(signal.SIGINT)
    script = Script([write_file("NOTES.md", "# Notes\n")] + [write_file("MORE.md", "x")] * 20)
    turns = []

    def interrupt():
        turns.append(1)
        if len(turns) == 2:
            signal.raise_signal(signal.SIGINT)

    script.on_agent_turn = interrupt
    with FakeModelServer(script) as server:
        status, result, err = run(capsys, "--provider", "local", "--base-url", server.url)

    assert (status, result["outcome"]) == (1, "stopped")
    assert result["errors"][0] == "stopped with Ctrl-C" and "files so far are in app" in result["errors"][-1]
    assert "app/NOTES.md" in result["files"] and len(turns) < 6
    assert "Ctrl-C again" in err and signal.getsignal(signal.SIGINT) is before

    # --force starts over: nothing of the stopped run is asked for again.
    with FakeModelServer(Script([write_file("OTHER.md", "# Other\n")])) as server:
        status, result, _err = run(capsys, "--provider", "local", "--base-url", server.url, "--force",
                                   spec="An API with a statistics page")
        first = json.dumps([body["messages"] for _auth, body in server.requests])
    assert (status, result["outcome"]) == (0, "delivered") and "app/OTHER.md" in result["files"]
    assert "statistics page" in first and "NOTES.md\\\"" not in first


def test_a_second_ctrl_c_stops_at_once(capsys, monkeypatch):
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator

    def interrupted_twice(_orchestrator, _spec):  # in the main thread, where Python handles a signal at once
        signal.raise_signal(signal.SIGINT)
        signal.raise_signal(signal.SIGINT)
        pytest.fail("the second Ctrl-C did not stop the run")

    monkeypatch.setattr(LLMOrchestrator, "run", interrupted_twice)
    with FakeModelServer() as server:
        status, result, err = run(capsys, "--provider", "local", "--base-url", server.url)

    assert (status, result["outcome"], result["errors"]) == (1, "stopped", ["stopped with Ctrl-C", "nothing was written"])
    assert "Traceback" not in err and not Path("app").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot send these signals to one process")
@pytest.mark.parametrize("signals, said", [(["SIGTERM"], "stopped by SIGTERM"), (["SIGINT"], "stopped with Ctrl-C"),
                                           (["SIGINT", "SIGINT"], "stopped with Ctrl-C")])
def test_a_stopped_run_leaves_no_process_of_the_app(project, signals, said):
    """The checks start the app's backend: a caller's time limit (SIGTERM) left it running on its own."""
    # A file it keeps writing, not its process id: in the sandbox of Linux that is a number of its own.
    hangs = ("import pathlib, time\n"
             "for beat in range(600):\n"
             "    pathlib.Path(__file__).with_name('beat').write_text(str(beat))\n"
             "    time.sleep(0.1)\n")
    beat = project / "app" / "backend" / "beat"
    with FakeModelServer(Script([write_file("backend/sqlalchemy.py", hangs)])) as server:
        process = subprocess.Popen(
            [sys.executable, "-m", "besser", "spec-driven", "run", "--model", "model.py", "--spec", "A REST API",
             "-o", "app", "--provider", "local", "--base-url", server.url, "--json"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic() + 150
            while not beat.is_file() and time.monotonic() < deadline:
                time.sleep(0.1)
            assert beat.is_file(), "the checks did not start the backend"
            for name in signals:
                process.send_signal(getattr(signal, name))
                time.sleep(0.01)
            out, err = process.communicate(timeout=55)
        finally:
            process.kill()

    result = json.loads(out)
    assert (process.returncode, result["outcome"]) == (1, "stopped") and "Traceback" not in err
    assert result["errors"][0] == said
    written = beat.stat().st_mtime_ns
    time.sleep(1)
    assert beat.stat().st_mtime_ns == written, "the app's backend still runs"
    assert not (project / "app.sandbox-home").exists()


def test_ctrl_c_before_the_run_says_nothing_was_sent(no_run, project, capsys):
    (project / "model.py").write_text("raise KeyboardInterrupt\n", encoding="utf-8")
    status, result, _err = run(capsys, "--provider", "local")

    assert (status, result["errors"]) == (1, ["stopped with Ctrl-C: nothing was sent to a language model"])


def test_a_run_the_provider_refused_leaves_the_folder_as_it_was(project, capsys, monkeypatch):
    """The base code of a run that never got an answer made the next try need --force."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    arguments = ("--provider", "openai", "--llm", "gpt-6-sol")
    (project / "mine" / "node_modules").mkdir(parents=True)
    (project / "mine" / "node_modules" / "kept.js").write_text("kept", encoding="utf-8")
    beside = project / "apps" / "other.txt"

    class Server(FakeModelServer):
        def _answer(self, handler, body):  # another run writes beside this one's folder
            beside.parent.mkdir(exist_ok=True)
            beside.write_text("another run's", encoding="utf-8")
            super()._answer(handler, body)

    with Server(error=(401, "no such key")) as server:
        status, result, _err = run(capsys, *arguments, "--base-url", server.url, output="apps/new")
        assert (status, result["outcome"], result["files"]) == (1, "failed", [])
        assert "rejected the key" in result["errors"][0] and result["errors"][-1] == "nothing was written"
        assert [path.name for path in (project / "apps").iterdir()] == ["other.txt"]

        status, result, _err = run(capsys, *arguments, "--base-url", server.url, "--force", output="mine")
        assert (status, result["outcome"]) == (1, "failed")
        assert [path.relative_to(project).as_posix() for path in (project / "mine").rglob("*")] == [
            "mine/node_modules", "mine/node_modules/kept.js"]


def test_a_refused_change_says_the_app_is_as_it_was(project, capsys):
    (project / "app").mkdir()
    (project / "app" / "main.py").write_text("print('mine')\n", encoding="utf-8")
    (project / "app" / ".gitignore").write_text("*.db\n", encoding="utf-8")
    (project / "app" / ".besser_recipe.json").write_text("{}", encoding="utf-8")
    with FakeModelServer(error=(401, "no")) as server:
        status, result, _err = run(capsys, "--provider", "local", "--base-url", server.url, "--modify")

    assert (status, result["files"], result["errors"][-1]) == (1, [], "no file of app was changed")
    assert (project / "app" / "main.py").read_text(encoding="utf-8") == "print('mine')\n"


def test_control_characters_of_the_model_do_not_reach_the_terminal(capsys):
    """A file name with an escape sequence could rewrite what the terminal shows."""
    with FakeModelServer(Script([write_file("backend/bad\x1b[31m.py", "def broken(:\n")])) as server:
        status = main(["spec-driven", "run", "--model", "model.py", "--spec", "An API", "-o", "app",
                       "--provider", "local", "--base-url", server.url])
    out, err = capsys.readouterr()

    assert status == 1 and "\x1b" not in out + err and r"bad\x1b[31m.py" in err


def test_a_vendor_s_key_is_not_sent_to_a_local_server(capsys, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    with FakeModelServer(error=(400, "no such model")) as server:
        status, _result, err = run(capsys, "--provider", "local", "--base-url", server.url, "--llm", "my-own-model")
    assert status == 1

    assert server.requests and not any(KEY in authorization for authorization, _body in server.requests)
    assert "(counted at a list price: raise --max-cost if nobody bills you for this model)" in err


@pytest.mark.skipif(sys.platform == "win32", reason="SIGINT cannot be sent to one process on Windows")
def test_ctrl_c_does_not_wait_for_the_model_s_answer(project):
    waiting = []

    def slow():
        waiting.append(1)
        time.sleep(60)

    with FakeModelServer(Script(on_agent_turn=slow)) as server:
        process = subprocess.Popen(
            [sys.executable, "-m", "besser", "spec-driven", "run", "--model", "model.py", "--spec", "A REST API",
             "-o", "app", "--provider", "local", "--base-url", server.url, "--json"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic() + 100
            while not waiting and time.monotonic() < deadline:
                time.sleep(0.1)
            assert waiting, "the agent's first turn was never asked for"
            interrupted = time.monotonic()
            process.send_signal(signal.SIGINT)
            out, err = process.communicate(timeout=55)
        finally:
            process.kill()

    assert process.returncode == 1 and json.loads(out)["outcome"] == "stopped"
    assert time.monotonic() - interrupted < 50 and "Traceback" not in err


def test_a_refused_key_is_a_failure_that_does_not_show_it(capsys, monkeypatch):
    """Refused in the middle of the run: what it wrote stays, and the provider's message holds the key."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)

    def revoke():
        server.error = (401, f"Incorrect API key provided: {KEY}")

    with FakeModelServer(Script([write_file("NOTES.md", "# Notes\n")], on_agent_turn=revoke)) as server:
        status, result, _err = run(capsys, "--provider", "openai", "--llm", "gpt-6-sol", "--base-url", server.url,
                                   "--verbose")

    assert (status, result["outcome"]) == (1, "incomplete")
    assert "rejected the key" in result["errors"][0] and "[REDACTED]" in result["errors"][0]
    assert "app/NOTES.md" in result["files"]
    for path in Path("app").rglob("*"):
        assert not path.is_file() or KEY.encode() not in path.read_bytes(), path


def test_the_default_provider_is_asked_with_its_own_client(capsys, monkeypatch):
    """``ANTHROPIC_API_KEY`` alone is enough; the engine builds its real client, on a fake SDK transport."""
    from besser.spec_driven_agent.providers import llm_client

    asked = {}

    def transport(**kwargs):
        asked.update(kwargs)
        return FakeAnthropic(Script([write_file("NOTES.md", "# Notes\n")]), with_thinking=False)

    monkeypatch.setattr(llm_client, "anthropic_client", transport)
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    status, result, err = run(capsys, "--max-cost", "1.5", "--max-minutes", "5")

    assert (status, result["outcome"], asked["api_key"]) == (0, "delivered", KEY)
    assert result["cost_usd"] > 0 and result["base_url"] is None
    assert err.startswith(f"spec-driven: anthropic {result['llm']}, key from ANTHROPIC_API_KEY; "
                          "at most $1.50 and 5 minutes\n")
    assert logging.getLogger("besser").level != logging.CRITICAL


def test_an_effort_the_model_cannot_take_is_one_warning(capsys, monkeypatch):
    from besser.spec_driven_agent.providers import llm_client

    monkeypatch.setattr(llm_client, "anthropic_client", lambda **_kwargs: FakeAnthropic(
        Script([write_file("NOTES.md", "# Notes\n")]), with_thinking=False))
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setenv("BESSER_LLM_EFFORT", "low")
    _status, result, _err = run(capsys, "--llm", "claude-haiku-4-5")
    assert len([warning for warning in result["warnings"] if "BESSER_LLM_EFFORT=low is not used" in warning]) == 1


@pytest.mark.parametrize("variables, used", [
    (("ANTHROPIC_API_KEY", "BESSER_API_KEY"), "ANTHROPIC_API_KEY"), (("BESSER_API_KEY", "OPENAI_API_KEY"), "BESSER_API_KEY"),
])
def test_the_provider_s_own_variable_is_read_first(monkeypatch, variables, used):
    from besser.cli.language_model import find_key

    for name in variables:
        monkeypatch.setenv(name, f"key-of-{name}")
    assert find_key(("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")) == (f"key-of-{used}", used)


# ── refusals: before anything is sent ───────────────────────────────────────


@pytest.fixture
def no_run(monkeypatch):
    """Fails the test when a run starts."""
    import besser.cli.spec_driven_command as command

    monkeypatch.setattr(command, "_run_agent", lambda *_args: pytest.fail("the run started"))


@pytest.mark.parametrize("arguments, message", [
    ([], "no API key for anthropic: set ANTHROPIC_API_KEY or BESSER_API_KEY in the environment"),
    (["--provider", "openai"], "set OPENAI_API_KEY or BESSER_API_KEY"),
    (["--provider", "mistral"], "set MISTRAL_API_KEY or BESSER_API_KEY"),
    (["--provider", "nebius"], "set NEBIUS_API_KEY or BESSER_API_KEY"),
    (["--provider", "acme"], "unknown provider 'acme'; available providers: anthropic, openai, mistral, nebius, local"),
    (["--provider", "free"], "unknown provider 'free'"),
    (["--provider", "nebius", "--base-url", "http://localhost:1/v1"], "--base-url does not apply to nebius"),
    (["--provider", "local", "--base-url", "localhost:11434"], "not an http(s) address"),
    (["--provider", "local", "--base-url", "file:///etc/passwd"], "not an http(s) address"),
    (["--provider", "local", "--base-url", "http://host:port/"], "not an http(s) address"),
    (["--max-cost", "0"], "'0' is not a number above 0"),
    (["--max-cost", "nan"], "'nan' is not a number above 0"),
    (["--max-cost", "inf"], "'inf' is not a number above 0"),
    (["--max-minutes", "-1"], "is not a number above 0"),
    (["--modify"], "app holds none"),
    (["--modify", "--force"], "cannot be combined"),
    (["-o", "model.py"], "model.py is a file"),
    (["-o", ""], "-o is empty"),
    (["--spec", "  "], "--spec is empty"),
    (["--spec", "@gone.md"], "--spec: cannot read gone.md"),
    (["--spec", "x" * 64_001], "--spec: instructions must contain at most"),
    (["--provider", "local", "--model", "gone.py"], "gone.py: no such file"),
    (["--enable-shell"], "unrecognized arguments"),
])
def test_a_run_that_cannot_start_says_why(no_run, project, capsys, arguments, message):
    status, result, _err = run(capsys, *arguments)

    assert status == 2 and message in result["errors"][0], result["errors"]
    assert [path.name for path in project.iterdir()] == ["model.py"]


def test_a_local_server_that_does_not_answer_is_named(no_run, project, capsys):
    """It took two minutes of retries, and left a folder that is not empty."""
    with FakeModelServer() as server:
        url = server.url
    status, result, _err = run(capsys, "--provider", "local", "--base-url", url)

    assert status == 2 and f"no server answers at {url}" in result["errors"][0]
    assert not (project / "app").exists()


@pytest.mark.parametrize("key", [f"{KEY}\n{KEY}", f"{KEY} {KEY}", f"é{KEY}"])
def test_a_key_no_request_can_carry_is_refused(no_run, capsys, monkeypatch, key):
    monkeypatch.setenv("OPENAI_API_KEY", key)
    status, result, _err = run(capsys, "--provider", "openai")

    assert status == 2 and result["errors"][0].startswith("OPENAI_API_KEY is not an API key")


def test_a_folder_it_cannot_use_is_refused(project, capsys, monkeypatch):
    (project / "app").mkdir()
    (project / "app" / "locked.txt").write_text("x", encoding="utf-8")

    def locked(path):
        raise PermissionError(13, "Permission denied", str(path))

    with FakeModelServer() as server:
        with monkeypatch.context() as patch:  # a folder no file can be created in: the engine only logs it
            patch.setattr("tempfile.TemporaryFile", lambda dir: locked(dir))  # noqa: A002 (tempfile's own name)
            status, result, _err = run(capsys, "--provider", "local", "--base-url", server.url, "--force")
            assert status == 2 and "cannot use app: Permission denied" in result["errors"][0]

        monkeypatch.setattr(Path, "read_bytes", locked)
        status, result, err = run(capsys, "--provider", "local", "--base-url", server.url, "--force")
        assert status == 2 and "cannot use app: Permission denied" in result["errors"][0] and "Traceback" not in err

        monkeypatch.setattr(Path, "mkdir", lambda path, **_options: locked(path))
        status, result, err = run(capsys, "--provider", "local", "--base-url", server.url, output="new")
        assert status == 2 and "cannot use new: Permission denied" in result["errors"][0] and "Traceback" not in err
        assert server.requests == []


def test_a_key_given_as_an_option_is_refused_and_not_repeated(no_run, capsys):
    status, result, _err = run(capsys, "--api-key", KEY)

    assert status == 2 and "--api-key is not an option" in result["errors"][0]


def test_the_spec_is_read_from_a_file(project, capsys, monkeypatch):
    import besser.cli.spec_driven_command as command

    seen = []
    monkeypatch.setattr(command, "_run_agent", lambda _args, spec, *_rest: seen.append(spec) or command.Result("x"))
    (project / "spec.md").write_text("Une bibliothèque\n", encoding="utf-8")

    with FakeModelServer() as server:
        assert run(capsys, "--provider", "local", "--base-url", server.url, spec="@spec.md")[0] == 0
    assert seen == ["Une bibliothèque\n"]


@pytest.mark.parametrize("source, status, message", [
    (INVALID_MODEL, 1, "nothing was sent to a language model"),
    (TWO_DOMAIN_MODELS, 2, "holds 2 domain models"),
])
def test_a_model_it_cannot_use_is_refused(no_run, project, capsys, source, status, message):
    (project / "model.py").write_text(source, encoding="utf-8")
    got, result, _err = run(capsys, "--provider", "local")

    assert got == status and message in result["errors"][-1]


def test_a_missing_package_names_the_install(no_run, capsys, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setitem(sys.modules, "anthropic", None)
    status, result, _err = run(capsys)

    assert status == 2 and 'pip install "besser[agents]"' in result["errors"][0]


def test_a_plain_install_is_told_what_to_install(project):
    """``pip install besser`` brings none of these: in a new process, as an import may be cached here."""
    program = ("import sys\n"
               "for name in ('openai', 'anthropic', 'tiktoken', 'pygments', 'pygit2'): sys.modules[name] = None\n"
               "from besser.cli.main import main\n"
               "sys.exit(main(['spec-driven', 'run', '--model', 'model.py', '--spec', 'x', '-o', 'app',"
               " '--provider', sys.argv[1]]))")
    for provider in ("local", "anthropic"):
        done = subprocess.run([sys.executable, "-c", program, provider], capture_output=True, text=True, check=False)
        assert done.returncode == 2 and 'pip install "besser[agents]"' in done.stderr, done.stderr
        assert "Traceback" not in done.stderr and not (project / "app").exists()


def test_planning_on_a_local_server_asks_the_model_it_has(no_run):
    """An untagged name got OpenAI's cheaper model for planning, which the server does not have."""
    import besser.cli.spec_driven_command as command

    client, _about = command._client(build_parser().parse_args(
        ["spec-driven", "run", "--model", "m.py", "--spec", "s", "-o", "o", "--provider", "local", "--llm", "my-model"]))
    assert client.planning_model is None


def test_a_paid_endpoint_is_priced_and_a_local_one_is_free(no_run, monkeypatch):
    """A name such as ``qwen3`` is free on this computer; on a gateway it is billed, or the cost cap never trips."""
    import besser.cli.spec_driven_command as command

    def priced(url):
        args = build_parser().parse_args(["spec-driven", "run", "--model", "m.py", "--spec", "s", "-o", "o",
                                          "--provider", "local", "--llm", "qwen3-coder", "--base-url", url])
        client, about = command._client(args)
        return any(client.usage.pricing.values()), about["base_url"]

    assert priced("https://user:secret@gateway.example.com/v1?key=secret") == (True, "https://gateway.example.com/v1")
    assert priced("http://127.0.0.1:11434/v1") == (False, "http://127.0.0.1:11434/v1")
    assert priced("http://192.168.1.20:8000/v1")[0] is False
    assert priced("http://[::1]:8000/v1") == (False, "http://[::1]:8000/v1")


# ── nothing else reaches a language model ───────────────────────────────────

# The only modules of the command that may import what calls a model.
_MAY_ASK_A_MODEL = {"spec_driven_command.py", "image_import.py"}
# What the others import of these for another purpose: a request to the editor's render server or to GitHub, and
# the list of the files that are not part of an app.
_MAY_REQUEST = {
    "view_command.py": {"requests"}, "open_command.py": {"requests"},
    "push_command.py": {"httpx", "besser.spec_driven_agent.pipeline.constants",
                        "besser.spec_driven_agent.pipeline.constants.is_excluded_output_file"},
}
_ASKS_A_MODEL = ("besser.llm", "besser.spec_driven_agent", "besser.utilities.image_to_buml", "openai", "anthropic",
                 "requests", "httpx", "urllib.request", "besser.BUML.notations.kg_to_buml.llm_cleanup",
                 "besser.BUML.notations.mockup_to_structural", "besser.BUML.notations.mockup_to_buml")


def test_only_two_modules_of_the_command_import_what_asks_a_model():
    for path in Path(besser.cli.__file__).parent.glob("*.py"):
        imported = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.update({node.module, *(f"{node.module}.{alias.name}" for alias in node.names)})
        asking = {name for name in imported if name.startswith(_ASKS_A_MODEL)} - _MAY_REQUEST.get(path.name, set())
        assert not asking or path.name in _MAY_ASK_A_MODEL, f"{path.name} imports {asking}"


def test_no_generator_option_turns_on_what_asks_a_model():
    """The personalised agent texts and the read-aloud audio ask OpenAI; no option of the command enables them."""
    from besser.generators.registry import GENERATORS

    options = {option for spec in GENERATORS for option in spec.extra_options or {}}
    assert not options & {"config", "openai_api_key", "read_aloud_audio"}


def test_the_other_commands_ask_no_model_though_keys_are_set(project, capsys, monkeypatch):
    for name in _VARIABLES[:6]:
        monkeypatch.setenv(name, KEY)

    def asked(*_args, **_kwargs):
        raise AssertionError("a command asked a language model")

    monkeypatch.setattr("requests.sessions.Session.request", asked)
    monkeypatch.setattr("openai.OpenAI.__init__", asked)
    monkeypatch.setattr("anthropic.Anthropic.__init__", asked)
    (project / "board.png").write_bytes(b"x")
    every = set(next(action for action in build_parser()._actions if action.dest == "command").choices)
    commands = [
        ["--version"], ["new", "agent.py", "--kind", "agent"], ["new", "gui.py", "--kind", "gui"], ["guide"],
        ["schema", "domain"], ["validate", "model.py"], ["info", "model.py"], ["generators"],
        ["generate", "agent", "agent.py", "-o", "bot"], ["generate", "backend", "model.py", "-o", "api"],
        ["generate", "web_app", "gui.py", "-o", "web"], ["regenerate", "python", "model.py", "-o", "py"], ["convert", "model.py", "-o", "model.json"],
        ["model", "add-class", "Shelf", "--file", "model.py"], ["completion", "bash"],
        ["view", "model.py", "-o", "model.mmd"], ["open", "model.py"], ["push", "ana/library", ".", "--dry-run"],
        ["plan"],
    ]
    # A new command is added here, or to those that may ask one ("spec-driven"); mcp has its own test, and
    # init, build, apply and component run what the others run; run starts the generated app, in a process of its own;
    # migrate needs Alembic, and has its own tests.
    assert every - {command[0] for command in commands} == {
        "spec-driven", "mcp", "init", "build", "apply", "component", "run", "migrate"}
    (project / "besser.toml").write_text(
        'model = "model.py"\n[output.api]\ngenerator = "backend"\ndir = "planned"\n', encoding="utf-8")
    for command in commands:
        assert main(command) == 0, (command, capsys.readouterr().err)
    assert main(["convert", "board.png", "-o", "b.py"]) == 2
    assert "with --from image" in capsys.readouterr().err


def test_the_mcp_server_offers_neither():
    jsonschema = pytest.importorskip("jsonschema")
    from besser.cli.mcp_server import tool_specs

    tools = tool_specs()
    assert not {name for name in tools if "spec" in name} and "spec-driven" in _COMMAND_MODULES
    schema = tools["convert"].input_schema
    jsonschema.validate({"input": "a.csv", "output": "b.json", "from": "csv"}, schema)
    with pytest.raises(jsonschema.ValidationError, match="image"):
        jsonschema.validate({"input": "a.png", "output": "b.json", "from": "image"}, schema)


def test_a_picture_over_mcp_is_refused(project):
    from besser.cli import commands

    (project / "board.png").write_bytes(b"x")
    result = commands.convert(["board.png"], "b.json")

    assert result.exit_code == 2 and "is a picture" in result.errors[0]


def test_the_options_have_no_shell_and_no_key():
    parser = next(action for action in build_parser()._actions if action.dest == "command").choices["spec-driven"]
    options = {option for action in parser._actions if action.help != argparse.SUPPRESS
               for option in action.option_strings}
    assert options == {"-h", "--help", "--json", "-q", "--quiet", "-v", "--verbose", "--model", "-f", "--file",
                       "--spec", "-o", "--output", "--provider", "--llm", "--base-url", "--max-cost", "--max-minutes", "--modify",
                       "--force", "--simple-llm", "--simple-provider", "--simple-base-url"}


def test_the_start_line_advises_on_the_model_that_has_a_price(capsys, monkeypatch):
    """A free local model beside a paid one was said to be counted at a list price."""
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    with FakeModelServer(error=(400, "no such model")) as server:
        _status, _result, err = run(capsys, "--provider", "local", "--base-url", server.url, "--simple-provider", "openai",
                                    "--simple-llm", "gpt-5-mini", "--simple-base-url", server.url)
    [line] = [line for line in err.splitlines() if line.startswith("spec-driven: ")]
    assert "simple steps: openai gpt-5-mini" in line and line.endswith("and 30 minutes")
