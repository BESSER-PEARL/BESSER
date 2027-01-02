"""``besser spec-driven run``: build or change an app from a model and a specification, with a language model.

One of the two commands that call a language model (``convert --from image`` is the other). It calls the one
the environment holds a key for, within a cost cap and a time cap that are always set. The agent gets no
shell: it writes files in the output folder, and the engine starts the app it wrote to check it.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import ipaddress
import logging
import math
import os
import shutil
import signal
import socket
import sys
import tempfile
import textwrap
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit

from besser.cli import commands
from besser.cli.language_model import SHARED_VARIABLE, find_key, refuse_key_option
from besser.cli.loading import LoadedModels, ModelLoadError, load_models
from besser.cli.output import (
    EXIT_FAILED,
    EXIT_OK,
    Result,
    failure,
    plural,
    prints_progress,
    prints_start,
    stdout_to_stderr,
)

COMMAND = "spec-driven"
DEFAULT_PROVIDER = "anthropic"
DEFAULT_MAX_COST_USD = 2.0
DEFAULT_MAX_MINUTES = 30.0
# An OpenAI-compatible server of the user's own: no vendor, so no vendor's key is sent to it.
LOCAL_PROVIDER = "local"
LOCAL_BASE_URL = "http://localhost:11434/v1"
# The SDK wants a key; Ollama and most local servers ignore it.
_NO_KEY = "besser-local-server-has-no-key"

# Provider -> the variables the engine reads its key from.
_KEY_VARIABLES = {
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"),
    "openai": ("OPENAI_API_KEY",),
    "mistral": ("MISTRAL_API_KEY",),
    "nebius": ("NEBIUS_API_KEY",),
}
# Provider -> the variable the engine reads another endpoint from; the providers --base-url applies to.
_BASE_URL_VARIABLES = {
    "anthropic": "ANTHROPIC_BASE_URL",
    "openai": "OPENAI_BASE_URL",
    "mistral": "MISTRAL_BASE_URL",
}
# Model kind -> the orchestrator's argument for it. A file may hold several state machines; of another kind, one.
_MODEL_ARGUMENTS = {
    "domain": "domain_model",
    "gui": "gui_model",
    "agent": "agent_model",
    "object": "object_model",
    "state_machine": "state_machines",
    "quantum": "quantum_circuit",
    "bpmn": "bpmn_model",
    "nn": "nn_model",
}
# Findings and files the report prints; --json has them all.
_MAX_SHOWN = 10
# Characters of a blocker's detail the report prints.
_DETAIL_WIDTH = 300

# Why the agent's work stopped before it was done.
_STOP_REASONS = {
    "cancelled": "it was stopped before the work was finished",
    "context_window": "a request no longer fit the model's context window",
    "api_error": "the provider failed",
    "output_limit": "the model's answers were cut off at its output limit",
    "max_turns": "the agent reached its limit of turns",
    "timeout": "the time cap was reached (--max-minutes)",
    "cost_cap": "the cost cap was reached (--max-cost)",
    "stuck_edit_loop": "the agent kept repeating an edit that did not apply",
    "harness_unavailable": "the agent's tools could not run on this computer",
}
# The engine keeps a part of each cap for the checks: work that used up the rest was handed over unfinished,
# and the outcome's detail begins "<meter> share used". Meter -> the same in the command's words.
_SHARES = {
    "cost": "the part of the cost cap for writing code is spent (--max-cost)",
    "time": "the part of the time cap for writing code is used (--max-minutes)",
    "tool-call": "the agent reached its limit of tool calls",
}


def _positive(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):  # nan and inf would switch the cap off
        raise argparse.ArgumentTypeError(f"'{text}' is not a number above 0")
    return value


def add_parser(add_command: Callable[[str, str, str], argparse.ArgumentParser]) -> None:
    """Declare ``besser spec-driven``."""
    parser = add_command(
        COMMAND, "build an app from a model and a specification, with a language model (costs money)",
        "Run the Spec-Driven Agent on the models of a file: BESSER's generators write what the model says, a\n"
        "language model writes the rest of the specification, and the result is checked and repaired.\n"
        "This calls a paid API with your key and sends it the model, the specification and what the agent reads\n"
        "of the output folder.\n\n"
        "  besser spec-driven run --model model.py --spec \"A REST API with a statistics page\" -o app\n"
        "  besser spec-driven run --model model.py --spec @spec.md -o app --max-cost 1\n"
        "  besser spec-driven run --model model.py --spec \"Add a search page\" -o app --modify\n\n"
        f"The API key is read from the provider's own variable, else from {SHARED_VARIABLE}:\n"
        + "".join(f"  {provider:<10} {' or '.join(names)}\n" for provider, names in _KEY_VARIABLES.items())
        + f"  {LOCAL_PROVIDER:<10} none needed: an OpenAI-compatible server of yours (default: Ollama at\n"
        f"             {LOCAL_BASE_URL}); --base-url names another\n\n"
        "The agent has no shell. To check the app, BESSER starts the generated backend on this computer, with\n"
        "your permissions and without your API keys: run it where you would run code you did not write.\n"
        "Ctrl-C stops the run and keeps the files written so far.\n\n"
        "Exit status: 0 when the app was delivered and no blocker is left, 1 when it was not or the model has\n"
        "validation errors, 2 when the run could not start (nothing was sent).\n\n"
        "A B-UML .py model is Python code and is EXECUTED to load it: only pass files you trust.",
    )
    parser.add_argument("action", choices=["run"], metavar="run", help="run the agent")
    parser.add_argument("--model", "-f", "--file", required=True, metavar="FILE",
                        help="a B-UML .py file or an editor .json export")
    parser.add_argument("--spec", required=True, metavar="TEXT|@FILE",
                        help="what to build, or with --modify what to change; @FILE reads it from a file")
    parser.add_argument("-o", "--output", required=True, metavar="DIR", help="the folder of the app")
    parser.add_argument("--provider", default=DEFAULT_PROVIDER, metavar="NAME",
                        help=f"{', '.join(_KEY_VARIABLES)} or {LOCAL_PROVIDER} (default: {DEFAULT_PROVIDER})")
    parser.add_argument("--llm", metavar="NAME", help="the language model (default: the provider's)")
    parser.add_argument("--base-url", metavar="URL",
                        help="another endpoint for the provider; with local, the server's address")
    parser.add_argument("--simple-llm", metavar="NAME",
                        help="a second, cheaper language model for the simple steps of the run (default: none). With a "
                             "Claude, OpenAI or Mistral --llm the run usually costs more, not less: their own cheap "
                             "model already does these steps. It saves money only when --llm has none and costs more "
                             "than this one, as a large nebius model does")
    parser.add_argument("--simple-provider", metavar="NAME", help="its provider (default: that of --provider)")
    parser.add_argument("--simple-base-url", metavar="URL",
                        help="its endpoint (default: that of --base-url for the same provider)")
    parser.add_argument("--max-cost", type=_positive, default=DEFAULT_MAX_COST_USD, metavar="USD",
                        help=f"stop before the run costs more (default: {DEFAULT_MAX_COST_USD:g})")
    parser.add_argument("--max-minutes", type=_positive, default=DEFAULT_MAX_MINUTES, metavar="N",
                        help=f"stop after this time (default: {DEFAULT_MAX_MINUTES:g})")
    parser.add_argument("--modify", action="store_true",
                        help="change, in place, the app an earlier run wrote to the output folder")
    parser.add_argument("--force", action="store_true", help="write into a folder that is not empty")
    refuse_key_option(parser)


def run(args: argparse.Namespace) -> Result:
    """Check everything that can be checked without the language model, then run the agent."""
    data: dict[str, Any] = {"model": args.model, "output_dir": args.output, "provider": args.provider}
    try:
        # The whole engine, so that a package it lacks is known before anything is sent or written.
        import besser.spec_driven_agent.pipeline.orchestrator  # noqa: F401

        spec = _specification(args.spec)
        _check_output_dir(args)
        client, about = _client(args)
        second, about_second = _second_model(args, about)
        data.update(llm=client.model, base_url=about["base_url"], max_cost_usd=args.max_cost,
                    max_minutes=args.max_minutes)
        with stdout_to_stderr():  # what a .py model prints
            models, name, warnings = _models(args.model)
        _require_server(args.provider, about["base_url"])
        if second is not None:
            _require_server(second.provider, about_second["base_url"])
    except KeyboardInterrupt:
        return failure(COMMAND, "stopped with Ctrl-C: nothing was sent to a language model", EXIT_FAILED, data)
    except ImportError as exc:  # of the engine or of the provider's SDK
        return failure(COMMAND, f'{COMMAND} needs the language model packages: pip install "besser[agents]" ({exc})',
                       data=data, cause=exc)
    except _Refused as refused:
        return failure(COMMAND, str(refused), data=data, cause=refused.__cause__)
    except commands._Stopped as stopped:
        return stopped.result
    if prints_start():
        print(_start_line(client, about, args, second, about_second), file=sys.stderr, flush=True)
    with _engine_log(shown=getattr(args, "verbose", False)):
        return _run_agent(args, spec, client, second, models, name, warnings, data)


class _Refused(Exception):
    """The run cannot start; the message says why. Nothing was sent to a language model."""


def _specification(value: str) -> str:
    if value.startswith("@"):
        try:
            value = Path(value[1:]).read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise _Refused(f"--spec: cannot read {value[1:] or 'the file (@ is followed by its name)'}: "
                           f"{getattr(exc, 'strerror', None) or exc}") from exc
    if not value.strip():
        raise _Refused("--spec is empty: say what to build")
    from besser.spec_driven_agent.planning.specification import validate_specification

    try:
        return validate_specification(value)
    except ValueError as exc:
        raise _Refused(f"--spec: {exc}") from exc


def _check_output_dir(args: argparse.Namespace) -> None:
    from besser.spec_driven_agent.run_recap import RECIPE_FILENAME, load_recipe

    if not args.output:  # an unset variable of a script, which would mean the current folder
        raise _Refused("-o is empty: name the folder of the app")
    folder = Path(args.output)
    problem = commands._output_dir_problem(args.output)
    if problem:
        raise _Refused(problem)
    if args.modify and args.force:
        raise _Refused("--modify and --force cannot be combined: --modify changes the app that is there")
    if args.modify and not isinstance(load_recipe(str(folder)), dict):
        raise _Refused(f"--modify changes an app an earlier 'besser spec-driven run' wrote, and {args.output} holds "
                       f"none (no readable {RECIPE_FILENAME})")
    if not (args.modify or args.force) and folder.is_dir() and any(folder.iterdir()):
        hint = " (--modify changes the app that is there)" if (folder / RECIPE_FILENAME).is_file() else ""
        raise _Refused(f"{args.output} is not empty and the run overwrites what is there: "
                       f"pass --force to overwrite{hint}")


# ── the language model ──────────────────────────────────────────────────────


def _client(args: argparse.Namespace, *, shared_key: bool = True, **options: Any) -> tuple[Any, dict[str, Any]]:
    """The client of the language model, and what is said of it: ``base_url`` (``None`` for the vendor's own)
    and ``key_from``, the variable that holds the key (``None`` when none is needed). ``options`` go to the client."""
    from besser.llm.catalog import ModelCatalogError, load_model_catalog

    try:
        catalog = load_model_catalog()
    except ModelCatalogError as exc:
        raise _Refused(str(exc)) from exc
    gateways = [name for name in catalog.providers if catalog.base_url(name)]
    provider = args.provider
    known = [*_KEY_VARIABLES, LOCAL_PROVIDER, *gateways]
    if provider not in known:
        raise _Refused(f"unknown provider '{provider}'; available providers: {', '.join(known)}")
    base_url = _base_url(args, catalog)

    try:
        found = find_key(_KEY_VARIABLES.get(provider, ()), shared=shared_key)
    except ValueError as exc:
        raise _Refused(str(exc)) from exc
    if found is None and provider != LOCAL_PROVIDER and not shared_key:
        own = f"set {_KEY_VARIABLES[provider][0]}, " if provider in _KEY_VARIABLES else ""
        raise _Refused(f"no API key for {provider}: {own}{SHARED_VARIABLE} holds the key of the first model")
    if found is None and provider != LOCAL_PROVIDER:
        names = [*_KEY_VARIABLES.get(provider, ())[:1], SHARED_VARIABLE]
        raise _Refused(f"no API key for {provider}: set {' or '.join(names)} in the environment")
    key, key_from = found or (_NO_KEY, None)

    if provider in ("openai", LOCAL_PROVIDER) and base_url and not _is_own_network(base_url):
        # Without this the engine takes any other endpoint for a free local one, and the cost cap never trips.
        options["server_paid_routes"] = (base_url,)
    elif provider == LOCAL_PROVIDER:
        # Planning asks the same model: the server has none of OpenAI's cheaper ones.
        options["free_route"] = True
    try:
        from besser.spec_driven_agent.providers.llm_client import create_llm_client

        client = create_llm_client(
            provider="openai" if provider == LOCAL_PROVIDER else provider, api_key=key,
            model=args.llm or (catalog.default_model(provider) if provider == LOCAL_PROVIDER else None),
            base_url=None if provider in gateways else base_url, **options)
    except ValueError as exc:
        raise _Refused(str(exc)) from exc
    return client, {"base_url": _shown_url(base_url), "key_from": key_from}


def _second_model(args: argparse.Namespace, about: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """The run's second model from the ``--simple-*`` options, and what is said of it as in :func:`_client`;
    ``(None, {})`` without them. ``about`` is what is said of the first."""
    if not (args.simple_llm or args.simple_provider or args.simple_base_url):
        return None, {}
    from besser.spec_driven_agent.pipeline.model_router import SecondModel

    provider = args.simple_provider or args.provider
    same = provider == args.provider
    choice = argparse.Namespace(provider=provider, llm=args.simple_llm,
                                base_url=args.simple_base_url or (args.base_url if same else None))
    try:
        # Another vendor never gets the first one's key. No retries: the first model is the retry.
        client, said = _client(choice, shared_key=same or about["key_from"] != SHARED_VARIABLE, max_retries=0)
    except _Refused as refused:
        raise _Refused(f"the second model: {refused}") from refused.__cause__
    return SecondModel(client, provider), said


def _base_url(args: argparse.Namespace, catalog: Any) -> str | None:
    """The endpoint the client calls, ``None`` for the vendor's own.

    The hosted editor refuses a caller's endpoint unless ``BESSER_LLM_ALLOW_CUSTOM_BASE_URL`` allows it: there, a
    request would choose an address inside the server's network. Here the user names it for their own computer.
    """
    provider = args.provider
    if provider == LOCAL_PROVIDER:
        url = args.base_url or LOCAL_BASE_URL
    elif provider in _BASE_URL_VARIABLES:
        url = args.base_url or os.environ.get(_BASE_URL_VARIABLES[provider], "").strip()
    elif args.base_url:
        raise _Refused(f"--base-url does not apply to {provider}: its endpoint is fixed "
                       f"(--provider {LOCAL_PROVIDER} takes any OpenAI-compatible server)")
    else:
        url = catalog.base_url(provider)
    if not url:
        return None
    parts = _split_url(url)
    if parts is None or parts.scheme not in ("http", "https"):
        raise _Refused("the endpoint is not an http(s) address (--base-url or the provider's _BASE_URL variable): "
                       "for example http://localhost:11434/v1")
    return url


def _split_url(url: str) -> Any:
    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 (raises on a port that is no number)
    except ValueError:
        return None
    return parts if parts.hostname else None


def _shown_url(url: str | None) -> str | None:
    """``url`` without what may be a secret in it: user, password and query."""
    if not url:
        return None
    parts = _split_url(url)
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    return f"{parts.scheme}://{host}{f':{parts.port}' if parts.port else ''}{parts.path}"


def _is_own_network(url: str) -> bool:
    """Whether ``url`` is this computer or its private network, where a model the engine knows as open is free."""
    host = urlsplit(url).hostname or ""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return "." not in host or host.endswith((".localhost", ".local"))
    return address.is_loopback or address.is_private


def _require_server(provider: str, url: str | None) -> None:
    """Raises: _Refused: nothing listens at the address of the user's own server. The engine would write the base
    code first, then retry for minutes."""
    if provider != LOCAL_PROVIDER or not _is_own_network(url):
        return
    parts = urlsplit(url)
    try:
        socket.create_connection((parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)), 5).close()
    except OSError as exc:
        raise _Refused(f"no server answers at {url}: start it (Ollama: 'ollama serve') or name another with "
                       "--base-url") from exc


def _start_line(client: Any, about: dict[str, Any], args: argparse.Namespace, second: Any = None,
                about_second: dict[str, Any] | None = None) -> str:
    from besser.spec_driven_agent.pipeline.model_router import cost_note

    def said(provider: str, model: str, of: dict[str, Any]) -> str:
        return (f"{provider} {model}" + (f" at {of['base_url']}" if of["base_url"] else "")
                + (f", key from {of['key_from']}" if of["key_from"] else ""))

    simple = f"; simple steps: {said(second.provider, second.client.model, about_second)}" if second else ""
    line = (f"spec-driven: {said(args.provider, client.model, about)}{simple}; "
            f"at most ${args.max_cost:.2f} and {args.max_minutes:g} minutes")
    if not any(client.usage.pricing.values()) and not (second and any(second.client.usage.pricing.values())):
        line += " (this model is counted as free: only the time cap limits the run)"
    elif args.provider == LOCAL_PROVIDER and any(client.usage.pricing.values()):
        line += " (counted at a list price: raise --max-cost if nobody bills you for this model)"
    note = cost_note(client) if second else None
    return f"{line}\n{note}" if note else line


# ── the models ──────────────────────────────────────────────────────────────


def _models(path: str) -> tuple[dict[str, Any], str, list[str]]:
    """The orchestrator's model arguments, the name of the app, and warnings.

    Raises:
        _Refused: The file does not load, holds no model the agent reads, or several of a kind it reads one of.
        _Stopped: A model has validation errors.
    """
    try:
        loaded = load_models(path)
    except ModelLoadError as exc:
        raise _Refused(str(exc)) from exc
    chosen = {kind: _of_kind(loaded, kind) for kind in _MODEL_ARGUMENTS if loaded.of_kind(kind)}
    unread = sorted({model.kind for model in loaded.models} - set(_MODEL_ARGUMENTS))
    if not chosen:
        raise _Refused(f"{path} holds no model the agent reads (it holds: {', '.join(unread)}; "
                       f"it reads: {', '.join(_MODEL_ARGUMENTS)})")

    reports = [commands._validate_model(model) for models in chosen.values() for model in models]
    warnings = [*loaded.warnings,
                *(f"{report['name']}: {warning}" for report in reports for warning in report["warnings"])]
    errors = [*loaded.errors, *(f"{report['name']}: {error}" for report in reports for error in report["errors"])]
    if errors:
        raise commands._Stopped(Result(
            command=COMMAND, exit_code=EXIT_FAILED, warnings=warnings,
            errors=[*errors, "nothing was sent to a language model: fix the model first"]))
    if unread:
        warnings.append(f"the agent does not read the {', '.join(unread)} models of {path}")
    first = next(iter(chosen.values()))[0]
    name = loaded.project.name if loaded.project is not None else first.name
    arguments = {_MODEL_ARGUMENTS[kind]: [model.model for model in models] if kind == "state_machine"
                 else models[0].model for kind, models in chosen.items()}
    return arguments, name, warnings


def _of_kind(loaded: LoadedModels, kind: str) -> list[Any]:
    """The models of ``kind`` to give the agent: every state machine, else the only one or the current one."""
    models = loaded.of_kind(kind)
    if len(models) == 1 or kind == "state_machine":
        return models
    if kind in loaded.current:
        return [loaded.current[kind].model]
    raise _Refused(f"{loaded.path} holds {len(models)} {kind} models ({', '.join(model.name for model in models)}) "
                   "and the agent reads one: pass a file that holds only that one")


# ── the run ─────────────────────────────────────────────────────────────────


@contextlib.contextmanager
def _engine_log(shown: bool) -> Iterator[None]:
    """Keep the engine's own log off standard error, unless ``--verbose``."""
    logger = logging.getLogger("besser")
    level = logger.level
    if not shown:
        logger.setLevel(logging.CRITICAL)
    try:
        yield
    finally:
        logger.setLevel(level)


class _Interrupt:
    """Ctrl-C while the agent runs, or the signal of a caller's time limit or of a closed terminal: the first one
    asks it to stop, which keeps its files in order and ends the app it is checking, a process of its own that
    would outlive this one; the second one is Python's own ``KeyboardInterrupt``."""

    def __init__(self) -> None:
        # What stopped the run: "with Ctrl-C", "by SIGTERM"; empty while nothing did.
        self.asked = ""
        self.cancel: Callable[[], None] = lambda: None

    def _handle(self, signum, frame) -> None:
        if self.asked:
            raise KeyboardInterrupt
        self.asked = "with Ctrl-C" if signum == signal.SIGINT else f"by {signal.Signals(signum).name}"
        with contextlib.suppress(OSError):  # the terminal is gone
            print("stopping (Ctrl-C again to stop at once)", file=sys.stderr, flush=True)
        # On a thread: cancelling takes a lock the interrupted code may hold.
        threading.Thread(target=self.cancel, daemon=True).start()

    def __enter__(self) -> _Interrupt:
        signals = [signal.SIGINT, signal.SIGTERM]
        # Not on Windows; ignored under nohup, which is asked for so that the run goes on.
        if hasattr(signal, "SIGHUP") and signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:
            signals.append(signal.SIGHUP)
        self._previous = {signum: signal.signal(signum, self._handle) for signum in signals}
        return self

    def __exit__(self, *_exc) -> None:
        for signum, handler in self._previous.items():
            signal.signal(signum, handler)


class _Progress:
    """One line per phase on standard error, with the time and the cost so far."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self._started = time.monotonic()
        self._phase = ""

    def __call__(self, turn: int, tool: str, status: str, detail: str | None = None) -> None:
        """The orchestrator's ``on_progress``: a tool call of a turn, or a marker of the pipeline."""
        if tool == "__validating__":
            self._enter("checking the app")
        elif tool == "gap_analysis":
            self._enter("planning the work")
        elif tool == "__customize_skipped__":
            self._enter("nothing to add to the generated code")
        elif tool == "__skipped__":
            self._enter("no generator for this app: the agent writes it")
        elif turn == 0 and not tool.startswith("__") and status == "generating":
            self._enter(f"generating the base ({tool.removeprefix('generate_')})")
        elif turn >= 1 and self._phase != "checking the app":
            self._enter("writing the code")

    def _enter(self, phase: str) -> None:
        if phase == self._phase:
            return
        self._phase = phase
        minutes, seconds = divmod(int(time.monotonic() - self._started), 60)
        print(f"[{minutes}:{seconds:02d} ${self._client.usage.estimated_cost:.2f}] {phase}",
              file=sys.stderr, flush=True)


def _run_agent(args: argparse.Namespace, spec: str, client: Any, second: Any, models: dict[str, Any], name: str,
               warnings: list[str], data: dict[str, Any]) -> Result:
    from besser.spec_driven_agent.execution.sandbox import sandbox_home
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator

    folder = Path(args.output)
    created = commands._created_by_run(args.output)
    try:
        before = _app_files(folder)
        folder.mkdir(parents=True, exist_ok=True)
        tempfile.TemporaryFile(dir=folder).close()  # the engine would pay for answers it cannot write
    except OSError as exc:
        return failure(COMMAND, f"cannot use {args.output}: {exc.strerror or exc} ({exc.filename})", data=data,
                       cause=exc)
    if args.modify:
        _drop_run_state(folder)
    started = time.monotonic()
    failed: BaseException | None = None
    with _Interrupt() as interrupt, stdout_to_stderr():
        orchestrator = LLMOrchestrator(
            llm_client=client, simple_llm=second, output_dir=str(folder), max_cost_usd=args.max_cost,
            max_runtime_seconds=math.ceil(args.max_minutes * 60),
            on_progress=_Progress(client) if prints_progress() else None,
            should_continue=lambda: not interrupt.asked,
            # Repair what the checks find, as the editor's runs do.
            auto_fix_issues=True,
            # Never on: a model's command would run on the user's computer, with their permissions.
            allow_shell_tools=False, enable_toolchain_validation=False,
            # The name the app shows; the rest of an editor export is the editor's.
            source_project_export={"name": name}, **models)
        interrupt.cancel = orchestrator.deadline.cancel
        try:
            (orchestrator.modify if args.modify else orchestrator.run)(spec)
        except (Exception, KeyboardInterrupt) as exc:
            failed = exc
            orchestrator.remove_app_runtime_files()
            if orchestrator.phase3_started_at is not None:
                orchestrator.settle_open_setup()
        outcome = orchestrator.run_outcome()
        # On Linux the checks run the app in a sandbox, whose home is a folder beside the app.
        shutil.rmtree(sandbox_home(orchestrator.output_dir), ignore_errors=True)
    seconds = time.monotonic() - started

    after = _app_files(folder)
    files = sorted(rel for rel, digest in after.items() if before.get(rel) != digest)
    findings = _findings(outcome)
    usage = client.usage
    problems = _problems(args, outcome, usage, seconds, interrupt.asked, failed, bool(files))
    # No app, or only the generator's code because the language model never answered (a wrong key, an unknown model).
    answered = usage.total_tokens and usage.api_calls > usage.second_model_calls
    if not (before or args.modify) and (not after or problems and not answered and not interrupt.asked):
        _undo(folder, files, created)
        files, after = [], {}
    if interrupt.asked:
        status = "stopped"
    elif not after:
        status = "failed"
    else:
        status = "incomplete" if problems else "delivered"
    data.update(
        outcome=status, modify=args.modify, generator=outcome.generator, findings=findings,
        not_checked=[f"{check}: {reason}" for check, reason, _off in outcome.gaps],
        cost_usd=round(usage.estimated_cost, 6), tokens=usage.total_tokens, turns=orchestrator.total_turns,
        seconds=round(seconds, 1))
    if second is not None:
        warnings.extend(second.notices)
    if client.effort_notice:
        warnings.append(client.effort_notice)
    warnings.extend(_model_warnings(args, getattr(orchestrator, "saved_recipe", None)))

    summary = (f"{plural(len(files), 'file')} {'changed' if args.modify else 'written'} in {args.output}, "
               f"{seconds / 60:.1f} minutes, ${usage.estimated_cost:.2f}, {usage.total_tokens:,} tokens")
    headline = f"{_HEADLINES[status]}: {summary}"
    return Result(
        command=COMMAND, exit_code=EXIT_FAILED if problems else EXIT_OK,
        errors=[*problems, _kept(args, status, folder, bool(files))] if problems else [], warnings=warnings,
        files=[(folder / rel).as_posix() for rel in files], data=data,
        text="\n".join([headline, *_report(findings, data["not_checked"])]), brief=headline,
        traceback=commands.format_traceback(failed) if isinstance(failed, Exception) else "")


_HEADLINES = {"delivered": "Delivered", "incomplete": "Incomplete", "stopped": "Stopped", "failed": "Failed"}


def _app_files(folder: Path) -> dict[str, str]:
    """The app's files under ``folder`` by relative path, with a digest: no run record, dependency or build."""
    from besser.spec_driven_agent.pipeline.constants import EXCLUDED_OUTPUT_NAMES, is_excluded_output_file
    from besser.utilities.workspace_fs import walk_plain

    files = {}
    for root, dirs, names in walk_plain(str(folder)):
        dirs[:] = [name for name in dirs if name not in EXCLUDED_OUTPUT_NAMES]
        for name in names:
            if not name.startswith(".besser_") and not is_excluded_output_file(name):
                path = Path(root, name)
                files[path.relative_to(folder).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def _drop_run_state(folder: Path) -> None:
    """Remove what an interrupted earlier run left to resume from: it is not this run's."""
    from besser.spec_driven_agent.state.checkpoint import _SNAPSHOT_DIR, CHECKPOINT_FILENAME

    (folder / CHECKPOINT_FILENAME).unlink(missing_ok=True)
    shutil.rmtree(folder / _SNAPSHOT_DIR, ignore_errors=True)


def _undo(folder: Path, files: list[str], created: Path | None) -> None:
    """Remove ``files`` and the run's records, so that the next run finds the folder as this one did.

    What else the folder holds stays, and so does what another run wrote beside a folder this one created."""
    if created is not None:
        shutil.rmtree(folder, ignore_errors=True)
        emptied = {parent for parent in folder.parents if parent == created or created in parent.parents}
    else:
        for record in folder.glob(".besser_*"):
            if record.is_dir() and not record.is_symlink():
                shutil.rmtree(record, ignore_errors=True)
            else:
                record.unlink(missing_ok=True)
        for rel in files:
            (folder / rel).unlink(missing_ok=True)
        emptied = {folder / parent for rel in files for parent in Path(rel).parents if parent.name}
    for parent in sorted(emptied, key=lambda path: len(path.parts), reverse=True):
        with contextlib.suppress(OSError):  # not empty
            parent.rmdir()


# ── the report ──────────────────────────────────────────────────────────────


def _findings(outcome: Any) -> dict[str, list[dict[str, str]]]:
    """The findings the run ends with, by severity; ``not_confirmed`` are checks that reached no conclusion.

    ``message`` is the engine's sentence for a user, ``detail`` the check's own text (the file and the line)."""
    from besser.spec_driven_agent.validation.issues import is_not_confirmed
    from besser.spec_driven_agent.validation.user_wording import user_sentence

    findings: dict[str, list[dict[str, str]]] = {"blocker": [], "warning": [], "style": [], "not_confirmed": []}
    for issue in outcome.findings:
        findings["not_confirmed" if is_not_confirmed(issue) else issue.severity].append(
            {"message": user_sentence(issue.message), "detail": issue.message})
    return findings


def _problems(args: argparse.Namespace, outcome: Any, usage: Any, seconds: float, interrupted: str,
              failed: BaseException | None, wrote: bool) -> list[str]:
    """Why the run did not deliver an app without a blocker; empty when it did."""
    problems = []
    if interrupted:
        problems.append(f"stopped {interrupted}")
    elif failed is not None:
        problems.append(f"the run failed: {failed}" if _is_expected(failed)
                        else f"the run failed: {type(failed).__name__}: {failed}")
    elif not (outcome.phase2_clean or outcome.stop == "validation_required"):
        reason = _STOP_REASONS.get(outcome.stop, "the agent did not finish")
        cause = outcome.api_error or (outcome.detail if outcome.stop == "context_window" else "")
        problems.append(f"the work is not finished: {reason}{f': {cause}' if cause else ''}")
    elif outcome.stop == "validation_required" and " share used" in outcome.detail:
        problems.append(f"the work is not finished: {_SHARES[outcome.detail.partition(' share used')[0]]}")
    elif outcome.interrupted_cause is not None:
        cause = f": {outcome.interrupted_cause}" if outcome.interrupted_cause else ""
        problems.append(f"the checks of the app were cut short{cause}")
    elif usage.estimated_cost > args.max_cost:
        problems.append(f"the run passed its cost cap of ${args.max_cost:.2f}")
    elif seconds > args.max_minutes * 60:
        problems.append(f"the run passed its time cap of {args.max_minutes:g} minutes")
    if not wrote and not problems:
        problems.append("the run changed no file" if args.modify else "the run wrote no file")
    blockers = _findings(outcome)["blocker"]
    if blockers:
        more = f" (and {len(blockers) - _MAX_SHOWN} more)" if len(blockers) > _MAX_SHOWN else ""
        problems.append(f"{plural(len(blockers), 'blocker')} left in the app{more}:")
        problems.extend(f"  {blocker['message']} ({textwrap.shorten(blocker['detail'], _DETAIL_WIDTH)})"
                        for blocker in blockers[:_MAX_SHOWN])
    return problems


def _is_expected(failed: BaseException) -> bool:
    """Whether the engine words this failure for the user (the provider's refusal of a key, its outage)."""
    from besser.spec_driven_agent.errors import DeadlineReached, InvalidApiKeyError, UpstreamLLMError

    return isinstance(failed, (DeadlineReached, InvalidApiKeyError, UpstreamLLMError))


def _kept(args: argparse.Namespace, status: str, folder: Path, wrote: bool) -> str:
    """What is left on disk after a run that delivered no complete app, and how to go on."""
    from besser.spec_driven_agent.run_recap import RECIPE_FILENAME

    if not wrote:
        return f"no file of {args.output} was changed" if args.modify else "nothing was written"
    if (folder / RECIPE_FILENAME).is_file():
        return f"the files so far are in {args.output}: go on with --modify and what is left to do as --spec"
    return f"the files so far are in {args.output}; --force starts over"


def _report(findings: dict[str, list[dict[str, str]]], not_checked: list[str]) -> list[str]:
    """The lines under the headline: what a person should look at besides the blockers, which are errors."""
    lines = []
    for title, entries in (("warning", [finding["message"] for finding in findings["warning"]]),
                           ("not confirmed", [finding["message"] for finding in findings["not_confirmed"]]),
                           ("not checked", not_checked)):
        lines.extend(f"  {title}: {entry}" for entry in entries[:_MAX_SHOWN])
        if len(entries) > _MAX_SHOWN:
            lines.append(f"  {title}: {len(entries) - _MAX_SHOWN} more (--json has them all)")
    return lines


def _model_warnings(args: argparse.Namespace, recipe: Any) -> list[str]:
    """The classes and attributes a ``--modify`` run added to the class diagram, which the model file lacks."""
    sync = recipe.get("model_sync") if isinstance(recipe, dict) else None
    if not isinstance(sync, dict) or sync.get("status") != "synced":
        return []
    added = [str(name) for key, names in sync.items() if key.startswith(("added_", "changed_")) for name in names]
    return [f"the app has elements {args.model} does not: add them to the model ({', '.join(added)})"] if added else []
