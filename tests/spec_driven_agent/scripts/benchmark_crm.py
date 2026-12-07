r"""A chain of runs on the CRM scenario of an internal benchmark: one create run, then modify runs, live only.

Per repetition (a chain): a create run of intent i00, then a modify run of each of i01 to i04 in order. Each run
goes through the backend runner (``SmartGenerationRunner``) the way the editor starts it: the same project (the
CRM class diagram, which the editor does not change between runs), the intent as the request, and for a modify
run ``mode="modify"`` with ``base_run_id`` the run before it. The runner seeds the new workspace from that run
(its recipe with the previous verdicts, its saved API workflows, its generator store) and calls the
orchestrator's ``modify``; ``LLMOrchestrator.run`` alone, which the Shelf benchmark calls, has no modify path.

Costs are capped three ways. The harness's own per-run cap (the request's ``max_cost_usd``) is a soft one: some
of its calls are sized from a token estimate and the calls at the start of a run are not sized at all. A run
starts only while the money committed plus ``--max-usd-per-run`` stays within ``--max-usd-total``. And
``--max-usd-total`` is a hard cap at the provider client (``SpendGuard``): before any request is sent, its worst
case cost is reserved, and a request whose worst case would take the session past the cap is refused, not sent.
One JSON row per run is appended to ``--out`` as soon as the run ends.

After each run, the internal benchmark's acceptance tests of the intents done so far run black box against the
produced backend, served from a fresh copy of the run's workspace on a local port (``benchmark_clinic._served``),
from a pytest child that reads nothing but the benchmark folder (no cache, no bytecode). A test that needs the
``ui`` fixture (a served frontend and a browser) is recorded as not run, unless ``--score-ui KIT_DIR`` is given:
then the run's ``frontend/`` is copied to a scratch folder, its dependencies installed there from npm (install
scripts off), served by its own Vite on a local port with ``VITE_API_URL`` the scored backend, and the ui tests
run with the browser library (``playwright``, installed into KIT_DIR from npm when missing) and the Chromium of
the user's Playwright cache. Any failure to set that up leaves each ui test not run with the reason, never failed
or passed; each setup step is bounded in time. The generated backend and frontend (its ``vite.config``) run
unconfined on this machine, as for the backend alone. With ``--keep-workspaces DIR`` every run's workspace is
copied to ``DIR/<chain>/<step>-<intent>/`` (with its record seal beside it), for the S35 scan. ``--rescore DIR``
scores such kept workspaces again, one row per step, with no model call.

Run with python -m from the repository root:
    python -m tests.spec_driven_agent.scripts.benchmark_crm --live --benchmark <internal benchmark>/bench \
        --model claude-sonnet-5-5 --max-usd-per-run 1.00 --max-usd-total 5.50 --out crm.jsonl --keep-workspaces kept/
    python -m tests.spec_driven_agent.scripts.benchmark_crm --rescore kept/ --benchmark <internal benchmark>/bench \
        --score-ui <scratch>/ui-kit --out rescore.jsonl
"""

import argparse
import asyncio
import contextlib
import json
import logging
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import xml.etree.ElementTree as ElementTree
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError
from urllib.request import urlopen

from besser.BUML.metamodel.structural import (
    BinaryAssociation, BooleanType, Class, DateType, DomainModel, Enumeration, EnumerationLiteral, FloatType,
    Multiplicity, Property, StringType,
)
from besser.llm.pricing import get_pricing
from besser.utilities.subprocess_env import safe_subprocess_env
from tests.spec_driven_agent.scripts.benchmark_clinic import _served
from tests.spec_driven_agent.scripts.benchmark_shelf import (
    KEY_ENV,
    cost_of,
    edit_metrics,
    harness_revision,
    phase2_cache_read_ratio,
    scrub_key,
    trace_counts,
)

INTENTS = ("i00", "i01", "i02", "i03", "i04")
DEFAULT_MODEL = "claude-sonnet-5-5"
ACCEPTANCE_PLUGIN = "tests.spec_driven_agent.scripts.crm_acceptance_plugin"
# Where the acceptance tests point when the backend does not serve: nothing listens there, so every API test fails.
NOT_SERVED_URL = "http://127.0.0.1:9"
ACCEPTANCE_TIMEOUT_SECONDS = 600
# --score-ui. The browser library the benchmark's ui_snapshot.js requires (its package.json asks for ^1.65.0):
# 1.65.1 drives Chromium build 1255, the one a Playwright cache holds after `playwright install` of that version.
NPM, NODE = "npm", "node"
PLAYWRIGHT_VERSION = "1.65.1"
NPM_INSTALL_TIMEOUT_SECONDS = 300   # a Vite + React app installs in about 10 s from the npm cache
UI_BOOT_TIMEOUT_SECONDS = 60        # Vite serves in under a second once installed
BROWSER_CHECK_TIMEOUT_SECONDS = 90  # a browser launch plus one page load (30 s)
FRONTEND_COPY_IGNORED = ("node_modules", "dist", ".vite")
STEP_DIR = re.compile(r"(\d{2})-(i\d{2})")
# Launches the browser once and opens the served app (which also lets Vite pre-bundle its dependencies before
# the tests look); only a failed launch is reported, a page that does not load is the tests' to judge.
BROWSER_CHECK_JS = """const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto(process.argv[2] + '/', { waitUntil: 'networkidle', timeout: 30000 }).catch(() => {});
  await browser.close();
})().catch(error => { console.error(String(error)); process.exit(1); });
"""
REGRESSION_PREFIX = "regression:"
REPO_ROOT = Path(__file__).resolve().parents[3]
# The provider's count_tokens answer is documented as an estimate that can differ a little from the billed count.
COUNT_MARGIN = 1.10
# Tokens a request is billed for beyond its counted or measured content (the tool-use system prompt, formatting).
REQUEST_OVERHEAD_TOKENS = 1_000
logger = logging.getLogger(__name__)


def crm_model() -> DomainModel:
    """The CRM class diagram as a user draws it from the scenario's specification (its Domain section)."""
    stage = Enumeration(name="DealStage", literals={EnumerationLiteral(name=name) for name in (
        "LEAD", "QUALIFIED", "PROPOSAL", "NEGOTIATION", "WON", "LOST")})
    kind = Enumeration(name="ActivityType", literals={EnumerationLiteral(name=name) for name in (
        "CALL", "EMAIL", "MEETING", "NOTE", "TASK")})

    def entity(class_name, attributes):
        return Class(name=class_name, attributes={Property(name=name, type=type_) for name, type_ in attributes})
    company = entity("Company", [(name, StringType) for name in ("name", "industry", "website", "phone")])
    contact = entity("Contact", [(name, StringType) for name in (
        "firstName", "lastName", "email", "phone", "jobTitle")])
    deal = entity("Deal", [("title", StringType), ("amount", FloatType), ("stage", stage), ("closeDate", DateType)])
    activity = entity("Activity", [("subject", StringType), ("kind", kind), ("dueDate", DateType),
                                   ("done", BooleanType), ("notes", StringType)])

    def optional_one(name, many, many_end, one, one_end):
        return BinaryAssociation(name=name, ends={
            Property(name=many_end, type=many, multiplicity=Multiplicity(0, "*")),
            Property(name=one_end, type=one, multiplicity=Multiplicity(0, 1))})

    return DomainModel(name="CRM", types={company, contact, deal, activity, stage, kind}, associations={
        optional_one("WorksAt", contact, "contacts", company, "employer"),
        optional_one("DealWith", deal, "deals", company, "account"),
        optional_one("PrimaryContact", deal, "primaryDeals", contact, "primaryContact"),
        optional_one("AboutDeal", activity, "activities", deal, "deal"),
        optional_one("AboutContact", activity, "contactActivities", contact, "contact")})


def crm_project():
    """The editor's project holding the CRM class diagram. Its element ids are new on each call; a chain builds it
    once and sends it with every run, as the editor does when the user does not take the model a run's model sync
    offers (the editor never loads it unasked)."""
    from besser.utilities.web_modeling_editor.backend.models.project import ProjectInput
    from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.class_diagram_converter import (
        class_buml_to_json,
    )

    return ProjectInput(id="crm", type="BesserProject", name="CRM", createdAt="2026-12-07T00:00:00Z",
                        diagrams={"ClassDiagram": [{"id": "cd1", "title": "CRM", "model": class_buml_to_json(
                            crm_model())}]}, currentDiagramIndices={"ClassDiagram": 0})


def intent_request(benchmark: Path, intent: str) -> str:
    """The intent's text as the request. The create intent names SPEC.md, which the run's workspace does not
    hold, so the specification is appended to it."""
    text = (benchmark / "intents" / f"{intent}.md").read_text(encoding="utf-8").strip()
    if intent == INTENTS[0]:
        text += "\n\n## SPEC.md\n\n" + (benchmark / "spec" / "SPEC.md").read_text(encoding="utf-8").strip()
    return text


# ----------------------------------------------------------------------------------------------
# Scoring: the internal benchmark's acceptance tests, black box
# ----------------------------------------------------------------------------------------------

def acceptance(benchmark: Path, workspace: Path, intent_number: int, ui_kit: Path | None = None) -> dict:
    """``{"tests": {test id: {"status": passed|failed|not-run, "reason"?}}, "error"?, "ui_error"?}`` for intents 0
    to ``intent_number``. A backend that does not serve fails every API test; ``error`` then says why. With
    ``ui_kit`` the frontend is served for the ui tests too; ``ui_error`` says why it was not (they are not run)."""
    with _served(workspace) as (client, _spec, not_served):
        url = NOT_SERVED_URL if not_served else str(client.base_url)
        with _ui_served(workspace, url, ui_kit, backend_served=not not_served) as ui:
            result = _run_acceptance(benchmark, url, intent_number, ui)
    if not_served:
        result["error"] = f"the backend did not serve ({not_served['boot']}): {not_served['error']}"[-500:]
    if ui_kit is not None and ui.get("not_run"):
        result["ui_error"] = ui["not_run"]
    return result


def _run_acceptance(benchmark: Path, api_url: str, intent_number: int, ui: dict | None = None) -> dict:
    from tests.spec_driven_agent.scripts.crm_acceptance_plugin import SCORE_UI_ENV, UI_NOT_RUN_ENV

    tests = benchmark / "acceptance" / "test_acceptance.py"
    with tempfile.TemporaryDirectory(prefix="besser_crm_acceptance_") as scratch:
        report, ini = Path(scratch) / "report.xml", Path(scratch) / "pytest.ini"
        ini.write_text("[pytest]\n", encoding="utf-8")
        env = _ui_env()
        env.update(API_URL=api_url, INTENT=str(intent_number), PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=str(REPO_ROOT))
        if ui and ui.get("url"):
            env.update({SCORE_UI_ENV: "1", "UI_URL": ui["url"], "NODE_PATH": ui["node_path"]})
        elif ui and ui.get("not_run"):
            env[UI_NOT_RUN_ENV] = ui["not_run"]
        # The scratch folder is the root and the ini: the repository's pytest settings do not apply, and the
        # benchmark folder gets no cache (-p no:cacheprovider) and no bytecode.
        command = [sys.executable, "-m", "pytest", str(tests), "-c", str(ini), "--rootdir", scratch,
                   "--confcutdir", str(tests.parent), "-p", "no:cacheprovider", "-p", ACCEPTANCE_PLUGIN,
                   "-q", f"--junitxml={report}"]
        try:
            finished = subprocess.run(command, cwd=scratch, env=env, capture_output=True, text=True,
                                      timeout=ACCEPTANCE_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            return {"tests": {}, "error": f"the acceptance tests ran over {ACCEPTANCE_TIMEOUT_SECONDS} s"}
        if not report.is_file():
            return {"tests": {}, "error": f"pytest wrote no report: {(finished.stdout + finished.stderr)[-500:]}"}
        return {"tests": junit_results(report.read_text(encoding="utf-8"))}


def junit_results(report: str) -> dict:
    """Per test of a JUnit report: passed, failed (a failure or an error) or not-run (skipped by the plugin).
    A test skipped for another reason (its intent is not played yet) does not apply and is left out."""
    from tests.spec_driven_agent.scripts.crm_acceptance_plugin import NOT_RUN

    results = {}
    for case in ElementTree.fromstring(report).iter("testcase"):
        failed = case.find("failure") if case.find("failure") is not None else case.find("error")
        skipped = case.find("skipped")
        if failed is not None:
            results[case.get("name")] = {"status": "failed", "reason": (failed.get("message") or "")[:300]}
        elif skipped is None:
            results[case.get("name")] = {"status": "passed"}
        elif (skipped.get("message") or "").startswith(NOT_RUN):
            results[case.get("name")] = {"status": "not-run", "reason": skipped.get("message")[len(NOT_RUN):]}
    return results


def acceptance_counts(tests: dict) -> dict:
    return {status: sum(t["status"] == status for t in tests.values()) for status in ("passed", "failed", "not-run")}


# ----------------------------------------------------------------------------------------------
# --score-ui: the frontend served from a scratch copy, and a browser
# ----------------------------------------------------------------------------------------------

@contextlib.contextmanager
def _ui_served(workspace: Path, api_url: str, kit: Path | None, backend_served: bool = True):
    """Yields ``{"url", "node_path"}`` while the run's frontend serves on a local port against ``api_url``, or
    ``{"not_run": reason}`` (reason None without ``kit``: the plugin's default) when it was not set up."""
    if kit is None:
        yield {"not_run": None}
        return
    with contextlib.ExitStack() as stack:
        try:
            ui = _ui_setup(stack, workspace, api_url, kit, backend_served)
        except Exception as error:  # e.g. a kept file the copy cannot read, a KIT_DIR that is a file
            ui = {"not_run": f"the ui could not be set up: {type(error).__name__}: {error}"[:500]}
        yield ui


def _ui_setup(stack: contextlib.ExitStack, workspace: Path, api_url: str, kit: Path, backend_served: bool) -> dict:
    """``_ui_served``'s setup; what it starts (scratch folder, Vite) is ended by ``stack``."""
    package = Path(workspace) / "frontend" / "package.json"
    reason = ("the backend did not serve, so the screens have no backend to read" if not backend_served
              else None if package.is_file() else "the workspace has no frontend/package.json")
    if reason is None and (error := _kit_error(kit)):
        reason = f"the browser library could not be installed in {kit}: {error}"
    if reason:
        return {"not_run": reason}
    scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="besser_crm_ui_")))
    frontend = scratch / "frontend"
    shutil.copytree(package.parent, frontend, ignore=shutil.ignore_patterns(*FRONTEND_COPY_IGNORED))
    if error := _npm(["install", "--no-audit", "--no-fund", "--ignore-scripts"], frontend, "npm install"):
        return {"not_run": error}
    url, error = stack.enter_context(_frontend_server(frontend, api_url, scratch / "vite.log"))
    if error:
        return {"not_run": f"the frontend did not serve: {error}"}
    if error := _browser_error(kit, url):
        return {"not_run": f"no browser: {error}"}
    return {"url": url, "node_path": str(kit / "node_modules")}


def _ui_env() -> dict:
    """The scoring children's environment: no secrets, and the user's Playwright cache when it is not the default."""
    env = safe_subprocess_env()
    if os.environ.get("PLAYWRIGHT_BROWSERS_PATH"):
        env["PLAYWRIGHT_BROWSERS_PATH"] = os.environ["PLAYWRIGHT_BROWSERS_PATH"]
    return env


def _bounded(command: list[str], cwd: Path, env: dict, timeout: int) -> tuple[int | None, str]:
    """(exit code, output) of ``command``, or (None, output) when it ran over ``timeout``; on time its whole
    process group is killed, so no child is left behind."""
    with tempfile.TemporaryFile("w+", errors="replace") as log:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            code = process.wait(timeout)
        except subprocess.TimeoutExpired:
            _stop(process)
            code = None
        log.seek(0)
        return code, log.read()


def _npm(args: list[str], cwd: Path, what: str) -> str | None:
    """None when ``npm args`` succeeded in ``cwd``, else why not."""
    npm = shutil.which(NPM)
    if npm is None:
        return f"{NPM} not found"
    code, output = _bounded([npm, *args], cwd, _ui_env(), NPM_INSTALL_TIMEOUT_SECONDS)
    if code is None:
        return f"{what} ran over {NPM_INSTALL_TIMEOUT_SECONDS} s"
    return f"{what} failed (exit {code}): {output.strip()[-500:]}" if code else None


def _kit_error(kit: Path) -> str | None:
    """None when ``kit`` holds the browser library, after installing it there from npm when it does not."""
    if (kit / "node_modules" / "playwright" / "package.json").is_file():
        return None
    kit.mkdir(parents=True, exist_ok=True)
    return _npm(["install", "--no-audit", "--no-fund", "--ignore-scripts", f"playwright@{PLAYWRIGHT_VERSION}"],
                kit, "npm install of the browser library")


@contextlib.contextmanager
def _frontend_server(frontend: Path, api_url: str, log_path: Path):
    """Yields (url, None) while the frontend's own Vite serves it on a free local port, or (None, why not)."""
    vite = frontend / "node_modules" / ".bin" / "vite"
    if not vite.is_file():
        yield None, "npm install left no node_modules/.bin/vite"
        return
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = _ui_env()
    env["VITE_API_URL"] = api_url
    with log_path.open("w+", errors="replace") as log:
        server = subprocess.Popen([str(vite), "--host", "127.0.0.1", "--port", str(port), "--strictPort"],
                                  cwd=frontend, env=env, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        try:
            deadline, serving = time.monotonic() + UI_BOOT_TIMEOUT_SECONDS, False
            while not serving and server.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(url + "/", timeout=5) as response:
                        serving = response.status == 200
                except (URLError, OSError):
                    time.sleep(0.3)
            if serving:
                yield url, None
            else:
                log.seek(0)
                why = "it exited" if server.poll() is not None else f"nothing on {url} after {UI_BOOT_TIMEOUT_SECONDS} s"
                yield None, f"{why}: {log.read().strip()[-500:]}"
        finally:
            _stop(server)


def _stop(process: subprocess.Popen) -> None:
    """Ends ``process`` and its group (started with ``start_new_session``)."""
    for sent in (signal.SIGTERM, signal.SIGKILL):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, sent)
        try:
            process.wait(5)
            return
        except subprocess.TimeoutExpired:
            continue


def _browser_error(kit: Path, url: str) -> str | None:
    """None when the kit's browser library launches a browser (and opens ``url``), else why not."""
    node = shutil.which(NODE)
    if node is None:
        return f"{NODE} not found"
    with tempfile.TemporaryDirectory(prefix="besser_crm_browser_") as scratch:
        script = Path(scratch) / "check.js"
        script.write_text(BROWSER_CHECK_JS, encoding="utf-8")
        env = _ui_env()
        env["NODE_PATH"] = str(kit / "node_modules")
        code, output = _bounded([node, str(script), url], Path(scratch), env, BROWSER_CHECK_TIMEOUT_SECONDS)
    if code is None:
        return f"the browser check ran over {BROWSER_CHECK_TIMEOUT_SECONDS} s"
    # The head: node and Playwright print the error first and a stack after it.
    return (output.strip()[:500] or f"exit {code}") if code else None


# ----------------------------------------------------------------------------------------------
# The hard total cap, at the provider client
# ----------------------------------------------------------------------------------------------

class SessionCapReached(RuntimeError):
    """A provider request refused because its worst case would take the session past ``--max-usd-total``."""


class SpendGuard:
    """``--max-usd-total`` as a hard cap: every provider request of the session is checked here before it is sent.

    A request reserves its worst case: its input tokens (the provider's count, or its size in bytes when the count
    fails) at the higher of the input and cache-write rates, plus its whole ``max_tokens`` at the output rate. A
    request whose reservation would take ``committed`` past the cap raises ``SessionCapReached`` instead of being
    sent. A reply whose usage comes back settles its reservation to its cost; a request that failed, or whose reply
    carried no usage, keeps its reservation (a failed attempt may still be billed). So the session spends at most
    ``committed``, and ``committed`` never exceeds the cap."""

    def __init__(self, cap_usd: float):
        self.cap_usd, self.committed, self.refused = cap_usd, 0.0, 0
        self._lock = threading.Lock()

    def wrapping(self, factory):
        """``factory`` (``create_llm_client``) with every client it builds sending through this guard."""
        def build(*args, **kwargs):
            client = factory(*args, **kwargs)
            if not hasattr(getattr(client, "_client", None), "messages"):
                raise TypeError(f"{type(client).__name__} has no Anthropic SDK client to guard")
            client._client = _GuardedSdk(client._client, self)
            return client
        return build

    def reserve(self, messages, request: dict) -> float:
        rates = get_pricing(request["model"], billed=True)
        worst = (input_bound(messages, request) * max(rates["input"], rates["cache_write"])
                 + request["max_tokens"] * rates["output"]) / 1_000_000
        with self._lock:
            if self.committed + worst > self.cap_usd:
                self.refused += 1
                raise SessionCapReached(
                    f"session cost cap: request not sent, its worst case ${worst:.4f} beside the ${self.committed:.4f} "
                    f"committed would pass the ${self.cap_usd:.2f} total")
            self.committed += worst
        return worst

    def settle(self, reserved: float, model: str, usage) -> None:
        """Replace ``reserved`` by the reply's cost. Zero input or output is the stand-in usage the client puts on a
        reply that sent none (``_tolerate_missing_usage``): the reservation is kept."""
        fields = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        tokens, output, write, read = (getattr(usage, name, 0) or 0 for name in fields)
        if not output or not tokens + write + read:
            return
        rates = get_pricing(model, billed=True)
        cost = (tokens * rates["input"] + output * rates["output"] + write * rates["cache_write"]
                + read * rates["cache_read"]) / 1_000_000
        with self._lock:
            self.committed += cost - reserved


def input_bound(messages, request: dict) -> int:
    """At least the input tokens ``request`` is billed for: the provider's free count with a margin, or, when the
    count fails, the request's size in UTF-8 bytes (a token is at least one byte)."""
    content = {name: request[name] for name in ("model", "system", "messages", "tools", "tool_choice", "thinking")
               if name in request}
    try:
        counted = messages.count_tokens(**content).input_tokens
    except Exception as error:  # the byte size bounds the request without the count
        logger.warning("count_tokens failed (%s): the request is bounded by its size in bytes", type(error).__name__)
        counted = len(json.dumps(content, default=str, ensure_ascii=False).encode())
    else:
        counted = math.ceil(counted * COUNT_MARGIN)
    return counted + REQUEST_OVERHEAD_TOKENS


class _GuardedSdk:
    """An Anthropic SDK client whose ``messages.create`` and ``messages.stream`` go through a ``SpendGuard``."""

    def __init__(self, sdk, guard: SpendGuard):
        self._sdk, self.messages = sdk, _GuardedMessages(sdk.messages, guard)

    def __getattr__(self, name):
        return getattr(self._sdk, name)


class _GuardedMessages:
    def __init__(self, messages, guard: SpendGuard):
        self._messages, self._guard = messages, guard

    def create(self, **request):
        reserved = self._guard.reserve(self._messages, request)
        response = self._messages.create(**request)
        self._guard.settle(reserved, request["model"], getattr(response, "usage", None))
        return response

    def stream(self, **request):
        reserved = self._guard.reserve(self._messages, request)
        return _GuardedStream(self._messages.stream(**request), self._guard, reserved, request["model"])

    def __getattr__(self, name):
        return getattr(self._messages, name)


class _GuardedStream:
    """The SDK's stream manager; the stream it opens settles the reservation when the client reads the reply."""

    def __init__(self, manager, guard: SpendGuard, reserved: float, model: str):
        self._manager, self._settle = manager, lambda usage: guard.settle(reserved, model, usage)

    def __enter__(self):
        return _SettlingStream(self._manager.__enter__(), self._settle)

    def __exit__(self, *exc):
        return self._manager.__exit__(*exc)


class _SettlingStream:
    def __init__(self, stream, settle):
        self._stream, self._settle = stream, settle

    def get_final_message(self):
        message = self._stream.get_final_message()
        settle, self._settle = self._settle, lambda usage: None
        settle(getattr(message, "usage", None))
        return message

    def __getattr__(self, name):
        return getattr(self._stream, name)


# ----------------------------------------------------------------------------------------------
# One run through the backend runner
# ----------------------------------------------------------------------------------------------

def _consume(runner) -> list[dict]:
    """Every frame the run streams, parsed."""
    frames = []

    async def consume():
        async with contextlib.aclosing(runner.generate_and_stream()) as stream:
            async for frame in stream:
                data = next(line for line in frame.decode().splitlines() if line.startswith("data: "))
                frames.append(json.loads(data[len("data: "):]))
    asyncio.run(consume())
    return frames


def keep_workspace(workspace: Path, keep_dir: Path, chain_id: str, step: int, intent: str, key: str,
                   findings: dict) -> Path:
    """A copy of the run's workspace and its record seal (without installed dependencies) with ``findings`` as
    RUN_FINDINGS.json, the key scrubbed from all of it."""
    from besser.spec_driven_agent.state.record_seal import SEAL_DIR_SUFFIX
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import _EXCLUDED_OUTPUT_DIRS

    kept = keep_dir / chain_id / f"{step:02d}-{intent}"
    shutil.copytree(workspace, kept, ignore=shutil.ignore_patterns(*_EXCLUDED_OUTPUT_DIRS), symlinks=True)
    (kept / "RUN_FINDINGS.json").write_text(json.dumps(findings, indent=2, default=str), encoding="utf-8")
    seal = Path(str(workspace) + SEAL_DIR_SUFFIX)
    if seal.is_dir():
        shutil.copytree(seal, Path(str(kept) + SEAL_DIR_SUFFIX))
        scrub_key(Path(str(kept) + SEAL_DIR_SUFFIX), key)
    scrub_key(kept, key)
    return kept


def run_step(runtime, args, key, project, request_text, base_run_id) -> tuple[dict, object, object]:
    """One run; returns (its record, the runner, the registry entry the next modify run seeds from or None)."""
    from besser.utilities.web_modeling_editor.backend.models.spec_driven import SmartGenerateRequest
    from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.run_record import public_run_id

    options = {"max_runtime_seconds": args.timeout_seconds} if args.timeout_seconds else {}
    if args.max_turns:
        options["max_turns"] = args.max_turns
    request = SmartGenerateRequest(
        project=project, instructions=request_text, api_key=key, provider=args.provider,
        llm_model=args.model, max_cost_usd=args.max_usd_per_run, base_run_id=base_run_id,
        mode="modify" if base_run_id else "generate", **options)
    runner = runner_module.SmartGenerationRunner(request, runtime=runtime, base_run_id=base_run_id,
                                                 mode=request.mode)
    started = time.monotonic()
    record = {"requested_mode": request.mode, "max_usd": request.max_cost_usd, "run_id": public_run_id(runner.run_id),
              "base_run_id": public_run_id(base_run_id) if base_run_id else None}
    try:
        frames = _consume(runner)
    except Exception as error:  # a harness failure is a result of this run, not of the session
        message = f"{type(error).__name__}: {error}".replace(key, "[REDACTED]")
        frames = [{"event": "error", "code": "DRIVER", "message": message}]
    # The mode the run ran in: a modify run whose base could not be seeded runs as a create run.
    record["mode"] = runner._facts.mode
    record["wall_seconds"] = time.monotonic() - started
    done = next((f for f in frames if f.get("event") == "done"), None)
    errors = [f"{f.get('code')}: {f.get('message')}" for f in frames if f.get("event") == "error"]
    entry = asyncio.run(runtime.registry.get(runner.run_id)) if done else None
    tracker = getattr(runner._t_client, "usage", None)
    usage = tracker.summary() if tracker is not None else {}
    outcome = runner._t_outcome
    findings = outcome.findings if outcome else ()
    blockers = [i.message for i in findings if i.severity == "blocker"]
    warnings = [i.message for i in findings if i.severity == "warning"]
    record["cost_usd"], record["cost_basis"] = cost_of(usage)
    record.update(
        seeded=runner._seeded, outcome=done["outcome"] if done else "error", error_events=[e[:500] for e in errors],
        stop_reason=str(outcome.stop) if outcome and outcome.stop else None,
        incomplete_reason=done.get("incompleteReason") if done else None,
        phase3_exit=outcome.phase3_exit if outcome else None,
        blockers=blockers, warnings=warnings, blocker_count=len(blockers), warning_count=len(warnings),
        regression_findings=sum(m.startswith(REGRESSION_PREFIX) for m in blockers + warnings),
        provider_requests=usage.get("api_calls", 0), tool_calls=outcome.tool_calls if outcome else 0,
        compactions=outcome.compactions if outcome else 0,
        input_tokens=usage.get("input_tokens", 0), output_tokens=usage.get("output_tokens", 0),
        cache_read_tokens=usage.get("cache_read_tokens", 0),
        cache_creation_tokens=usage.get("cache_creation_tokens", 0),
        served_models=tracker.served_models if tracker is not None else [],
        price_table_sha256=(usage.get("pricing") or {}).get("table_sha256"), model_hops=usage.get("model_hops", []),
        phase3_seconds=outcome.phase3_seconds if outcome else None,
        gap_analysis=outcome.gap_analysis if outcome else None, checklist_size=outcome.checklist_size if outcome else 0)
    # The same columns when the run left no workspace to read them from.
    record.update(mode_reason=None, model_sync=None, model_change=None, model_drift=None, cache_read_ratio=None,
                  context_window_recoveries=0, repair_attempts=0)
    workspace = Path(entry.temp_dir) if entry is not None and entry.temp_dir else None
    if workspace is not None:
        recipe = _json(workspace / ".besser_recipe.json")
        record.update(mode_reason=(recipe.get("run") or {}).get("mode_reason"), model_sync=recipe.get("model_sync"),
                      model_change=(recipe.get("model_change") or {}).get("verdict"),
                      model_drift=(recipe.get("model_drift") or {}).get("status"),
                      cache_read_ratio=phase2_cache_read_ratio(workspace), **trace_counts(workspace),
                      **edit_metrics(workspace))
    return record, runner, entry


def _json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


# ----------------------------------------------------------------------------------------------
# The session: chains under the caps
# ----------------------------------------------------------------------------------------------

def run_chain(args, key, runtime, repetition, guard: SpendGuard, out) -> tuple[list[dict], str | None]:
    """One chain; returns its records and why it stopped early (or None)."""
    chain_id = f"chain-{repetition}-{uuid.uuid4().hex[:6]}"
    records, base_run_id, project = [], None, crm_project()
    for step, intent in enumerate(INTENTS):
        if guard.committed + args.max_usd_per_run > args.max_usd_total:
            return records, (f"budget: ${guard.committed:.4f} committed, another run could reach "
                             f"${guard.committed + args.max_usd_per_run:.2f}, over the ${args.max_usd_total:.2f} "
                             "total cap")
        print(f"{chain_id} step {step}: {intent} ({'modify' if base_run_id else 'create'})", file=sys.stderr)
        refused_before = guard.refused
        record, runner, entry = run_step(runtime, args, key, project, intent_request(args.benchmark, intent),
                                         base_run_id)
        record = {"task": "crm", "provider": args.provider, "model": args.model, "repetition": repetition,
                  "chain_id": chain_id, "step": step, "intent": intent, **harness_revision(), **record,
                  "session_committed_usd": guard.committed, "session_cap_refusals": guard.refused - refused_before}
        workspace = Path(entry.temp_dir) if entry is not None and entry.temp_dir else None
        try:
            if workspace is None:
                record["acceptance_error"] = "the run left no workspace"
            else:
                score_and_keep(args, key, record, workspace)
        finally:
            # The run's money is spent: its row is written even when scoring fails or is interrupted.
            records.append(record)
            if out:
                out.write(json.dumps(record, default=str).replace(key, "[REDACTED]") + "\n")
                out.flush()
        asyncio.run(runner.release_disk())
        if record["session_cap_refusals"]:
            return records, (f"budget: step {step} ({intent}) had {record['session_cap_refusals']} request(s) "
                             f"refused at the ${args.max_usd_total:.2f} total cap (${guard.committed:.4f} committed)")
        if workspace is None:
            return records, f"step {step} ({intent}) left no run to seed the next modify run from"
        if step and not record["seeded"]:
            return records, f"step {step} ({intent}) was not seeded from the run before it"
        base_run_id = runner.run_id
    return records, None


def score_and_keep(args, key, record: dict, workspace: Path) -> None:
    """Adds the step's acceptance results to ``record`` and, with ``--keep-workspaces``, keeps its workspace. A
    failure of either is recorded in the row (``acceptance_error``, ``keep_error``), not raised."""
    score(args, record, workspace)
    if not args.keep_workspaces:
        return
    findings = {name: record.get(name) for name in (
        "chain_id", "step", "intent", "mode", "seeded", "outcome", "blockers", "warnings", "acceptance")}
    findings["request"] = intent_request(args.benchmark, record["intent"])
    try:
        kept = keep_workspace(workspace, args.keep_workspaces, record["chain_id"], record["step"], record["intent"],
                              key, findings)
    except Exception as error:
        record["keep_error"] = f"{type(error).__name__}: {error}"[:500]
    else:
        record["workspace"] = str(kept)


def score(args, record: dict, workspace: Path) -> None:
    """Adds the acceptance results of ``workspace`` (intents 0 to the record's step) to ``record``; a scoring
    failure is recorded (``acceptance_error``), not raised. With ``--score-ui`` the ui tests are scored too, and
    ``ui_error`` says why they were not run when the frontend or the browser could not be set up."""
    started = time.monotonic()
    try:
        scored = acceptance(args.benchmark, workspace, record["step"], ui_kit=args.score_ui)
    except Exception as error:
        scored = {"tests": {}, "error": f"scoring failed: {type(error).__name__}: {error}"[:500]}
    record["acceptance"] = scored["tests"]
    record["acceptance_counts"] = acceptance_counts(scored["tests"])
    record["score_seconds"] = round(time.monotonic() - started, 1)
    if "error" in scored:
        record["acceptance_error"] = scored["error"]
    if "ui_error" in scored:
        record["ui_error"] = scored["ui_error"]


def rescore(args, out) -> list[dict]:
    """Scores every kept step ``DIR/<chain>/<step>-<intent>/`` again (reading it only; the backend and the
    frontend are served from scratch copies) and writes one row per step to ``out``. No model is called."""
    records = []
    for chain in sorted(p for p in args.rescore.iterdir() if p.is_dir()):
        for step_dir in sorted(chain.iterdir()):
            match = STEP_DIR.fullmatch(step_dir.name)
            if not match or not step_dir.is_dir():
                continue
            record = {"task": "crm", "mode": "rescore", "chain_id": chain.name, "step": int(match[1]),
                      "intent": match[2], "workspace": str(step_dir), **harness_revision()}
            print(f"{chain.name} {step_dir.name}: scoring", file=sys.stderr)
            try:
                score(args, record, step_dir)
            finally:
                records.append(record)
                out.write(json.dumps(record, default=str) + "\n")
                out.flush()
            print(f"{chain.name} {step_dir.name} acceptance {record['acceptance_counts']}"
                  + (f" ui not run: {record['ui_error']}" if record.get("ui_error") else ""))
    return records


def run_live_session(args, key, guard: SpendGuard, out) -> list[dict]:
    """Every chain, each in a fresh run root, stopping a chain before a run the total cap might not cover."""
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.run_manager import SqliteRunEventStore
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runtime import SpecDrivenRuntime
    from besser.utilities.web_modeling_editor.backend.settings import get_settings

    records = []
    for repetition in range(1, args.repeat + 1):
        with tempfile.TemporaryDirectory(prefix="besser_crm_runs_") as root, \
                patch.object(get_settings(), "llm_run_workspace_root", root):
            runtime = SpecDrivenRuntime.create(store=SqliteRunEventStore(":memory:"))
            try:
                chain, stopped = run_chain(args, key, runtime, repetition, guard, out)
            finally:
                runtime.close()
                runtime.durable_runs.store.close()
        records += chain
        if stopped:
            print(f"stop: {stopped}", file=sys.stderr)
            if stopped.startswith("budget"):
                break
    return records


def main(argv=None, client_factory=None, after_build=None) -> int:
    """``client_factory`` and ``after_build`` stand in for the provider client and see the orchestrator (tests)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live", action="store_true", help="Run against a real provider (spends money)")
    mode.add_argument("--rescore", type=Path, metavar="DIR",
                      help="Score the kept workspaces DIR/<chain>/<step>-<intent>/ again, no model call; needs --out")
    parser.add_argument("--score-ui", type=Path, metavar="KIT_DIR",
                        help="Serve each step's frontend and run the ui tests too, with the playwright package in "
                             "KIT_DIR (installed there from npm when missing; outside the repository and the "
                             "benchmark) and the browser of the user's Playwright cache")
    parser.add_argument("--benchmark", type=Path, required=True,
                        help="The internal benchmark's folder holding intents/, spec/SPEC.md and acceptance/")
    parser.add_argument("--provider", choices=["anthropic"], default="anthropic",
                        help="The total cap guards the Anthropic SDK client, so only Anthropic runs")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--repeat", type=int, default=1, help="Chains to run")
    parser.add_argument("--max-usd-per-run", type=float, default=1.00)
    parser.add_argument("--max-usd-total", type=float, default=5.50)
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--timeout-seconds", type=int, default=None)
    parser.add_argument("--out", type=Path, help="Append one JSON line per run to this file")
    parser.add_argument("--keep-workspaces", type=Path, metavar="DIR",
                        help="Copy each run's workspace to DIR/<chain>/<step>-<intent>/ with a RUN_FINDINGS.json")
    args = parser.parse_args(argv)
    if args.repeat < 1 or args.max_usd_per_run <= 0 or args.max_usd_per_run > args.max_usd_total:
        parser.error("need --repeat >= 1 and 0 < --max-usd-per-run <= --max-usd-total")
    missing = [p for p in [*(f"intents/{i}.md" for i in INTENTS), "spec/SPEC.md", "acceptance/test_acceptance.py"]
               if not (args.benchmark / p).is_file()]
    if missing:
        parser.error(f"--benchmark {args.benchmark} lacks {', '.join(missing)}")
    args.benchmark = args.benchmark.resolve()
    args.keep_workspaces = args.keep_workspaces.resolve() if args.keep_workspaces else None
    if args.score_ui:
        args.score_ui = args.score_ui.resolve()
        # npm writes node_modules and package.json into KIT_DIR: never into the repository, the benchmark or kept runs.
        kept = [d.resolve() for d in (args.rescore, args.keep_workspaces) if d is not None]
        if any(args.score_ui.is_relative_to(d) for d in (REPO_ROOT, args.benchmark, *kept)):
            parser.error("--score-ui KIT_DIR must be outside the repository, the benchmark folder and the kept "
                         "workspaces")
    if args.rescore is not None:
        if not args.rescore.is_dir() or not args.out:
            parser.error("--rescore DIR needs an existing DIR and --out")
        args.rescore = args.rescore.resolve()
        with args.out.open("a", encoding="utf-8") as out:
            records = rescore(args, out)
        if not records:
            print(f"no kept step <chain>/<step>-<intent>/ under {args.rescore}", file=sys.stderr)
            return 1
        print(f"{len(records)} step(s) rescored", file=sys.stderr)
        return 0
    key = os.environ.get(KEY_ENV[args.provider], "").strip()
    if not key:
        print(f"{KEY_ENV[args.provider]} is not set; --live reads the key only from the environment", file=sys.stderr)
        return 2
    from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module

    built = _built_with(runner_module.LLMOrchestrator, after_build) if after_build else None
    guard = SpendGuard(args.max_usd_total)
    guarded = guard.wrapping(client_factory or runner_module.create_llm_client)
    with (args.out.open("a", encoding="utf-8") if args.out else nullcontext()) as out, \
            patch.object(runner_module, "create_llm_client", guarded), \
            (patch.object(runner_module, "LLMOrchestrator", built) if built else nullcontext()):
        records = run_live_session(args, key, guard, out)
    for record in records:
        counts = record.get("acceptance_counts") or {}
        print(f"{record['chain_id']} {record['intent']} {record['outcome']} ${record['cost_usd']:.4f} "
              f"regressions {record['regression_findings']} acceptance {counts}")
    print(f"{len(records)} run(s), ${sum(r['cost_usd'] for r in records):.4f} spent, ${guard.committed:.4f} "
          f"committed at most under the ${args.max_usd_total:.2f} cap", file=sys.stderr)
    return 0


def _built_with(orchestrator_class, after_build):
    class Orchestrator(orchestrator_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            after_build(self)
    return Orchestrator


if __name__ == "__main__":
    raise SystemExit(main())
