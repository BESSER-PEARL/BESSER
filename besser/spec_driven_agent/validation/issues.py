"""Validation findings and severity policy shared by the agent and probes."""

import logging
import os
import re as _re
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Compiler:
    """A compiler Phase 3 runs once per project. Its errors are ``<tool> [<project>]: ...``."""

    tool: str
    language: str  # named by ``uncompiled_sources`` when it did not run
    rerun: str  # the command that repeats the check in the project's folder
    found: str = "The code does not compile."  # its errors, said for the user
    # What marks an error it reports before it checks types; while it reports only such errors,
    # the others of the project are not shown (``partly_reported``).
    syntax: str = ""

    @property
    def prefix(self) -> str:
        return f"{self.tool} ["

    @property
    def family(self) -> str:
        """Its check family (``FINDING_FAMILIES``); tsc's is shared with the frontend build it hides."""
        return "toolchain" if self.tool == "tsc" else self.tool


# Every place that knows a compiler reads this table.
COMPILERS = (
    Compiler("tsc", "TypeScript", "npx tsc --noEmit", "The user interface does not compile.",
             syntax=r"\berror TS1\d{3}:"),
    Compiler("cargo", "Rust", "cargo check"),
    Compiler("kotlinc", "Kotlin", 'kotlinc -nowarn -d /tmp/out $(find . -name "*.kt")'),
    Compiler("javac", "Java", 'javac -proc:none -nowarn -d /tmp/out $(find . -name "*.java")'),
    Compiler("go", "Go", "go vet ./..."),
)
COMPILER_PREFIXES = tuple(compiler.prefix for compiler in COMPILERS)


@dataclass(frozen=True)
class ValidationIssue:
    """A single Phase 3 validator finding, tagged by severity.

    severity:
      - ``blocker``: an execution, implementation or acceptance defect
        requiring repair (including behaviour the judge found missing),
        or explicitly authorized dependency setup needed for verification.
      - ``warning``: advisory findings, and findings that are not confirmed
        (``NOT_CONFIRMED_PREFIXES``): a check that reached no conclusion. These
        prevent "verified" but never block, never count in ``blockerCount`` and
        are never repaired.
      - ``style``: a count, not a defect: the ``(+N more ... truncated)`` notes of
        ruff and the compilers. Never blocks a release. The lint selects no cosmetic rule.

    The auto-fix loop (when enabled) only consumes ``blocker`` issues.
    Other findings are reported in the recipe and logs without automatic repair.
    """

    severity: Literal["blocker", "warning", "style"]
    message: str

    def __str__(self) -> str:  # for legacy log formatting
        return self.message


def _hard_blockers(issues: list) -> list:
    """Blockers from deterministic checks that OBSERVED a failure.

    Excluded: the requirements ledger's ``requirement:`` verdicts, which an
    LLM judge produces, and the ``unverified`` family, whose own text says a
    guessed request being refused "does not prove this endpoint is broken".
    Those that are blockers may not rank one tree above another or force a
    rollback, because we do not know that they describe a defect (e.g. an app
    correctly refusing to create an ABSTRACT entity).
    """
    return [i for i in issues if not i.message.startswith((
        "requirement:", "requirement unverified:", REQUIREMENT_UNSUPPORTED,
        "requirement partial:", "task unverified:", "task incomplete:",
        "runtime unverified:", "create unverified:",
    ))]


# Not confirmed: a check that reached no conclusion, never an observed failure.
# Listed for the user; never a blocker, never repaired, except on a fix run when
# it matches the failure the user reported. One prefix per line.
NOT_CONFIRMED_PREFIXES = (
    # The judge said implemented and its citation was not located, or the judge or
    # the extraction did not run.
    "requirement unverified:",
    # The probe's own guessed request was refused (``runtime unverified:`` once no
    # scenario settled it).
    "runtime unverified:",
    "create unverified:",
    "action unverified:",
    # A model invariant no request tested: the generator leaves it to the app's code, or the
    # probe could not build or send a create that breaks it (``invariant_rules.py``).
    "rule unverified:",
    # A required check did not run.
    "validation unverified:",
    # A checklist item no check and no ``task_list`` close settled.
    "task unverified:",
    # A modify run's defect the previous version already had (``modify_run.py``): not this run's to repair.
    "open since the previous version:",
    # Before S22, a workflow that passed on the previous version and failed now. No check emits it
    # any more; a run saved before then still holds it, and a modify run reads it from that recipe.
    "regression to confirm:",
)
OPEN_SINCE_PREVIOUS = "open since the previous version: "
# A modify run's replay of a workflow that passed on the previous version and fails now, where
# this run's request did not remove what it tests (``modify_run.py``): a blocker, repaired in Phase 3.
SEED_REGRESSION = "regression: "
RECORDS_DO_NOT_FIT = "the app does not work with the records that its previous version saved"
# What only the user can solve: a decision the edited app asks before it starts on them (a rename, another type),
# or an app of an earlier BESSER, which does not change its database. A warning.
RECORDS_NEED_THE_USER = "saved records: "

# A built file the app's code opens that the delivery does not hold
# (``state/built_results.py``). A warning the report lists as open, never a blocker.
NOT_DELIVERED = "not delivered: "

# The judge said implemented, but the code it cited is not an implementation (a
# stub, a no-op validator, a comment or import, a declaration where behaviour is
# needed) or the cited file does not exist: a blocker, repaired like a missing one.
REQUIREMENT_UNSUPPORTED = "requirement unsupported:"


def is_not_confirmed(issue) -> bool:
    """A finding (or its message) that says a check reached no conclusion.

    Fail closed: a message of no known shape (``is_known_finding``) is one too, unless it was
    stored as a blocker (then ``blockerCount`` counts it, and it is not counted twice).
    """
    message = str(getattr(issue, "message", issue)).strip().lower()
    if message.startswith(NOT_CONFIRMED_PREFIXES):
        return True
    return getattr(issue, "severity", None) != "blocker" and not is_known_finding(message)


# Findings that do not show the app fails to work. The not-confirmed ones are no
# completion issue at all; the others here still count in ``blockerCount``.
_UNKNOWN_PREFIXES = NOT_CONFIRMED_PREFIXES + (
    "requirement partial:", "verification setup:", "api scenario:", "requirement:",
    REQUIREMENT_UNSUPPORTED,
)


def unresolved_defects(issues: list) -> list:
    """Completion issues that describe a DEFECT, not an unknown.

    "Incomplete" is reserved for output that does not work: a tree that will
    not parse, an app that cannot boot or create a record. A requirement
    blocker or a failed agent-written workflow keeps its place in the ledger
    and in ``blockerCount``; it does not set the headline.
    """
    return [
        i for i in issues
        if not str(getattr(i, "message", i)).startswith(_UNKNOWN_PREFIXES)
    ]


# Requirement blockers by status rank: a requirement whose rank rises is progress,
# one whose rank falls is a new blocker (``requirement_status``). Equal ranks are
# neither: a stub that turns "missing" into "unsupported" settles nothing.
REQUIREMENT_STATUSES = {
    "requirement:": 0,
    "requirement unsupported:": 0,
    "requirement partial:": 1,
}
_REQUIREMENT_ID_RE = _re.compile(r"\s*R(\d+)\b")


def requirement_status(message: str) -> tuple[int, int] | None:
    """``(requirement id, status rank)`` of a requirement blocker, else None."""
    for prefix, rank in REQUIREMENT_STATUSES.items():
        if message.startswith(prefix):
            match = _REQUIREMENT_ID_RE.match(message, len(prefix))
            return (int(match.group(1)), rank) if match else None
    return None


# Phase 3's note when the requirement judge was not run on a tree.
JUDGMENT_DEFERRED = "validation: business-requirement judgment deferred"
# Phase 3 was skipped; the requirements could not be extracted (retried on the next round).
PHASE3_SKIPPED = "requirement unverified: Phase 3 validation did not run"
REQUIREMENTS_NOT_EXTRACTED = "requirement unverified: requirement extraction failed"
# Findings that say the requirement judge did not run on a tree: deferred, failed
# (it returned no verdicts), stopped (deadline or budget), or given no requirements.
JUDGE_DID_NOT_RUN = (
    JUDGMENT_DEFERRED,
    "validation unverified: the requirements judge",
    "requirement unverified: not checked",
    REQUIREMENTS_NOT_EXTRACTED,
    PHASE3_SKIPPED,
)

# The check family of a finding, and what stops that family running ("dependent"
# findings are excused per entity from the probe's records: see Phase 3's
# ``_newly_reachable``). A finding
# whose family could not run on the tree before an edit is newly visible, not
# newly broken (``could_not_run``). A compiler's family and ``build`` are
# per project (``[P]`` in the message), ``file`` is per file; a finding of no
# family is always counted. One row per message prefix (lower case).
FINDING_FAMILIES = (
    ("application startup:", ("runtime",)),
    ("mapper config:", ("runtime",)),
    ("create contract:", ("runtime", "dependent")),
    ("action call:", ("runtime", "dependent")),
    ("read contract:", ("runtime", "dependent")),
    ("rule:", ("runtime", "dependent")),
    ("api scenario:", ("runtime",)),
    ("regression:", ("runtime",)),
    ("requirement", ("judge",)),
    ("task ", ("judge",)),
    *((compiler.prefix, (compiler.family,)) for compiler in COMPILERS),
    ("frontend build [", ("toolchain", "build")),
    ("ruff:", ("file",)),
    ("python contract:", ("file",)),
    # authorization_probe.py runs on the backend the probe booted, after it registered two accounts.
    ("authorization:", ("runtime", "authorization")),
    ("screen crash:", ("screens",)),
    ("screen api route:", ("screens", "screens data")),
)
HIDDEN_BY = (
    ("missing module:", "runtime"),
    ("application startup:", "runtime"),
    ("mapper config:", "runtime"),
    *((note.lower(), "judge") for note in JUDGE_DID_NOT_RUN),
    ("verification setup: tsc [", "toolchain"),
    ("verification setup: frontend build [", "toolchain"),
    ("validation unverified: tsc [", "toolchain"),
    *((f"validation unverified: the {compiler.language.lower()} compiler", compiler.family)
      for compiler in COMPILERS),
    ("validation unverified: frontend build [", "toolchain"),
    ("tsc [", "build"),
    ("syntax error in ", "file"),
    ("screens: not run", "screens"),
    ("frontend build [", "screens"),
    ("verification setup: frontend build [", "screens"),
    ("validation unverified: frontend build [", "screens"),
)
# An authorization check that did not run, opened no two accounts, or stopped at its limits.
_AUTHORIZATION_NOT_RUN = _re.compile(r"^authorization coverage: [^:]*: .*(?:what one account can do to another's "
                                     r"records was not checked|the check stopped early)")
# A screen check stopped before it opened every screen it meant to.
_SCREENS_STOPPED = _re.compile(r"^screen warning: \[[^\]]*\] not checked: .* stopped the check after ")
# A screen check with no backend behind the screens: a crash still shows, where their data comes from does not.
_SCREENS_WITHOUT_BACKEND = _re.compile(r"^screen warning: \[[^\]]*\] not checked: the backend did not start ")
_PROJECT_RE = _re.compile(r"\[([^\]]+)\]")
_PROJECT_FAMILIES = frozenset(compiler.family for compiler in COMPILERS) | {"build"}
# The first path a finding names with a line: ``x.py:3``, ``x.py line 3``, ``x.tsx(3,5)``.
_FILE_RE = _re.compile(r"([\w./\-]+\.\w+)(?::\d| line \d|\(\d)")


def _family_key(family: str, message: str) -> tuple[str, str] | None:
    """``(family, parameter)``; None when a per-project or per-file family names none."""
    if family in _PROJECT_FAMILIES:
        match = _PROJECT_RE.search(message)
        return (family, match.group(1)) if match else None
    if family == "file":
        match = _FILE_RE.search(message)
        return (family, match.group(1).replace("\\", "/").removeprefix("./")) if match else None
    return family, ""


def finding_families(message: str) -> set[tuple[str, str]]:
    """The check families ``message`` belongs to (``FINDING_FAMILIES``)."""
    lower = message.lower()
    return {key for prefix, families in FINDING_FAMILIES if lower.startswith(prefix)
            for key in (_family_key(family, message) for family in families) if key}


def hidden_families(issues: list) -> set[tuple[str, str]]:
    """The check families that could not run on the tree ``issues`` (warnings included) describe.
    A finding labelled as open since the previous version hides what it hid unlabelled."""
    hidden = set()
    for issue in issues:
        message = str(getattr(issue, "message", issue)).removeprefix(OPEN_SINCE_PREVIOUS)
        lower = message.lower()
        for prefix, family in HIDDEN_BY:
            if not lower.startswith(prefix):
                continue
            uncompiled = _UNCOMPILED_RE.match(message)
            if uncompiled and DEPENDENCIES_UNSEEN in message:
                continue
            key = _family_key(family, message)
            if uncompiled:  # it names the projects it covers, or none: every project
                hidden.update((family, project) for project in (uncompiled["projects"] or "").split(", "))
            elif key:
                hidden.add(key)
        if _AUTHORIZATION_NOT_RUN.match(message):
            hidden.add(("authorization", ""))
        if _SCREENS_STOPPED.match(message):
            hidden.add(("screens", ""))
        if _SCREENS_WITHOUT_BACKEND.match(message):
            hidden.add(("screens data", ""))
    return hidden


def partly_reported(issues: list) -> set[tuple[str, str]]:
    """The compiler families whose report of a project is not all it would say about the tree
    ``issues`` (every severity) describe: cut at the collector's cap, or only errors the compiler
    reports before it checks anything else. An error of that project that shows on a later tree
    was there already.

    For the tree before an edit only. On the tree after it, an earlier error that is no longer
    reported is repaired: compilers report in a stable order."""
    partial = set()
    for compiler in COMPILERS:
        errors: dict[str, list[str]] = {}
        for issue in issues:
            message = str(getattr(issue, "message", issue)).removeprefix(OPEN_SINCE_PREVIOUS)
            project = _PROJECT_RE.match(message, len(compiler.tool) + 1) if message.startswith(compiler.prefix) else None
            if project and _TRUNCATION_NOTE_RE.match(message):
                partial.add((compiler.family, project.group(1)))
            elif project:
                errors.setdefault(project.group(1), []).append(message)
        if compiler.syntax:
            partial.update((compiler.family, project) for project, messages in errors.items()
                           if all(_re.search(compiler.syntax, message) for message in messages))
    return partial


def judge_ran(issues: list) -> bool:
    """Whether the requirement judge ran on the tree ``issues`` (warnings included) describe."""
    return not any(str(getattr(i, "message", i)).startswith(JUDGE_DID_NOT_RUN) for i in issues)


def could_not_run(message: str, hidden: set[tuple[str, str]]) -> bool:
    """Whether a check family of ``message`` is in ``hidden``; files match by path suffix."""
    for family, param in finding_families(message):
        if (family, param) in hidden or (family in _PROJECT_FAMILIES and (family, "") in hidden):
            return True
        if family == "file" and any(kind == "file" and (other.endswith("/" + param) or param.endswith("/" + other))
                                    for kind, other in hidden):
            return True
    return False


def _check_did_not_run(tool: str, reason: str) -> str:
    """A validation note saying a check was SKIPPED, not that it passed.

    A collector returning ``[]`` on a timeout is indistinguishable from a clean
    result, so the run reports "0 blockers" having verified nothing. The wording
    carries no rule code on purpose, so ``_classify_issue`` keeps it a warning:
    we can't prove the code is broken, only that we did not look.
    """
    return (
        f"validation: {tool} did not run ({reason}) - its checks were SKIPPED, "
        f"so this result does not cover them"
    )


# pip's signature of an index it could not reach. It then reports "No matching
# distribution found" / ResolutionImpossible, which reads as a conflict.
_PIP_NETWORK_MARKERS = (
    "CERTIFICATE_VERIFY_FAILED", "SSLError", "ProxyError", "NewConnectionError",
    "Failed to establish a new connection", "ConnectTimeoutError",
    "ReadTimeoutError", "Temporary failure in name resolution", "getaddrinfo failed",
)


def dependency_check_issue(rel: str, stderr: str) -> str | None:
    """The finding for a failed ``pip install --dry-run``, or ``None``.

    A network/TLS failure is an unknown, not a conflict: behind a
    TLS-inspecting proxy every run got a false "Dependency conflict" blocker.
    The quoted lines skip pip's ``[notice]`` upgrade nag, which used to fill
    the three-line excerpt and hide the actual error.
    """
    lines = [line.strip() for line in (stderr or "").splitlines()
             if line.strip() and not line.lstrip().startswith("[notice]")]
    network = next((line for line in lines
                    if any(marker in line for marker in _PIP_NETWORK_MARKERS)), None)
    if network:
        return (f"validation: could not verify dependencies in {rel}: network/TLS error - "
                f"pip could not reach the package index ({network[:300]}). This is not a "
                "dependency conflict; the check was skipped.")
    errors = [line for line in lines if "WARNING" not in line]
    if not errors:
        return None
    return f"Dependency conflict in {rel}:\n" + "\n".join(errors[-3:])


def required_check_unverified(check: str, reason: str) -> str:
    """A required check is unknown, not a source defect for the repair agent."""
    return (
        f"validation unverified: {check} did not run completely ({reason}) - "
        "required verification was SKIPPED; generated output is not verified complete"
    )


# Compiled sources no check compiled (``toolchain.py``: a language the server has no compiler
# for, or a compiler that could not finish or see the dependencies): not confirmed, one ``build``
# gap the server sets (``verification_gaps``), and no reason to keep the checkpoint
# (``keeps_checkpoint``): a resume cannot install a compiler or a project's dependencies.
_UNCOMPILED_RE = _re.compile(r"^validation unverified: the (?P<language>.+?) compiler"
                             r"(?: \[(?P<projects>[^\]]+)\])? did not run completely \(")


# Such a note's reason when the sources were parsed and only packages this host lacks stopped the
# compile: a syntax error found later is new, one found before is fixed, so it hides nothing.
DEPENDENCIES_UNSEEN = "cannot see its dependencies"


def uncompiled_sources(language: str, reason: str, *projects: str) -> str:
    """The note for ``language`` sources no check compiled; ``reason`` says why and how many.
    ``projects`` are the ones it covers, named as in the compiler's findings; none means all."""
    where = f" [{', '.join(projects)}]" if projects else ""
    return required_check_unverified(f"the {language} compiler{where}", reason)


def uncompiled_language(issue) -> str | None:
    """The language an ``uncompiled_sources`` note (or its issue) names, else None."""
    match = _UNCOMPILED_RE.match(str(getattr(issue, "message", issue)))
    return match["language"] if match else None


# A runtime check (import smoke check, boot-and-create probe, test_api replay)
# that did not run: no sandbox, a timeout, a harness dependency missing. Its
# ``validation unverified:`` prefix keeps it out of the blocker-only fix loop;
# the runtime gate keys on this prefix to keep its verdict "unverified".
RUNTIME_CHECK_UNVERIFIED = "validation unverified: runtime check"
_DID_NOT_RUN_NOTE_RE = _re.compile(
    r"^validation: (?P<check>.+?) did not run \((?P<reason>.*)\) - its checks were SKIPPED", _re.S)


# A scaffold's model finding (``model contract:``) whose generated code was changed and that no
# start of the app settled: the change may have fixed it.
MODEL_CONTRACT_UNCONFIRMED = "validation unverified: model contract not re-checked:"

# The reason of a ``runtime`` class no check can cover: the run built a server none starts.
RUNTIME_NOT_CHECKABLE = "no check can start this kind of backend"
# The same for a program that is no server (a command-line tool, a desktop app).
RUNTIME_NOT_RUNNABLE = "no check can run this kind of program"
# The reason of a ``records`` class no check can cover: a check started the server (Django's
# ``manage.py check`` and ``migrate``, ``django_check.py``) and none creates a record in it.
RECORDS_NOT_CHECKABLE = "no check creates records in this kind of backend"
# The reason of a ``runtime`` class an edit run could not set up: the backend's declared packages
# were not installed, so a missing module says nothing about the app.
RUNTIME_DEPENDENCIES_NOT_INSTALLED = "its dependencies could not be installed"
# The same when no sandbox could confine the install, which then never runs.
RUNTIME_DEPENDENCIES_NO_SANDBOX = f"{RUNTIME_DEPENDENCIES_NOT_INSTALLED} (no sandbox)"


def runtime_check_unverified(check: str, reason: str) -> str:
    """A runtime check that did not run: an unknown no source edit can settle."""
    return (
        f"{RUNTIME_CHECK_UNVERIFIED} ({check}) did not run ({reason}) - no source edit "
        "can settle this, so it is not sent to repair; the application is not runtime verified"
    )


def runtime_note_unverified(note: str) -> str:
    """``runtime_check_unverified`` for a ``_check_did_not_run`` note."""
    match = _DID_NOT_RUN_NOTE_RE.match(note)
    if match is None:
        return runtime_check_unverified("runtime probe", note.removeprefix("validation: "))
    return runtime_check_unverified(match["check"], match["reason"])


def required_dependency_setup(check: str, project: str) -> str:
    """An authorized, recoverable verification prerequisite, not a code defect."""
    return (
        f"verification setup: {check} requires installed project dependencies. "
        f"Toolchain and shell tools are enabled and npm is available. Use "
        f"run_command with working_dir={project!r} and timeout=300 to install the declared "
        "dependencies, then call validate_app to run the required checks. "
        "Do not edit application code solely to satisfy this verification prerequisite."
    )


# What a not-confirmed finding says when the server has the check switched off (the
# toolchain, shell tools, the requirements ledger, the startup check): the same on every
# run there, so the done event's ``notConfirmedCount`` leaves it out (``checksOff`` says it).
CONFIGURED_OFF_REASONS = (
    "toolchain validation is disabled",
    "require explicitly enabled shell tools",
    "requirements ledger is disabled",
    "these checks are disabled for this run",
)


def is_configured_off(issue) -> bool:
    """A not-confirmed finding about a check the server has switched off."""
    message = str(getattr(issue, "message", issue)).lower()
    return is_not_confirmed(message) and any(reason in message for reason in CONFIGURED_OFF_REASONS)


# The reason a check carries once the dependency install it needed was left undone.
DEPENDENCIES_NOT_INSTALLED = "its project dependencies were not installed"
_SETUP_CHECK_RE = _re.compile(r"^verification setup: (?P<check>.+?) requires installed project dependencies"
                               r"(?:.*?working_dir=(?P<project>'[^']*'|\"[^\"]*\"))?")


def dependencies_not_installed(setup: str) -> str:
    """A ``verification setup:`` still open when the run ends: the checks behind it did not run."""
    match = _SETUP_CHECK_RE.match(setup)
    return required_check_unverified(match["check"] if match else "a check", DEPENDENCIES_NOT_INSTALLED)


def dependency_setup_not_run(setup: str) -> str:
    """A ``verification setup:`` before the final check: a check waiting for the install it names."""
    match = _SETUP_CHECK_RE.match(setup)
    project = match["project"] if match and match["project"] else "the project folder"
    return required_check_unverified(
        match["check"] if match else "a check",
        f"its project dependencies are not installed; run npm install with run_command, "
        f"working_dir={project}, timeout=300, to run it")


def is_completion_issue(issue: ValidationIssue) -> bool:
    """A blocker the run ends with: counted in ``blockerCount``.

    The prefix wins over the stored severity: a not-confirmed finding built as a
    blocker, or read back from an older recipe or checkpoint, is not one.
    """
    return getattr(issue, "severity", None) == "blocker" and not is_not_confirmed(issue)


def keeps_checkpoint(issue) -> bool:
    """A finding a resume could settle, so the run keeps its checkpoint: a blocker or a finding not
    confirmed, except uncompiled sources (``uncompiled_language``)."""
    return (is_completion_issue(issue) or is_not_confirmed(issue)) and uncompiled_language(issue) is None


# F811 joins the undefined-name codes: a redefinition means the later name
# silently wins — the ORM `User` shadowed by the Pydantic `User` and then
# queried through the wrong one. In practice these hits are real defects.
_RUFF_BLOCKER_CODES = frozenset({"F811", "F821", "F822", "F823"})
_RUFF_LINE_RE = _re.compile(r"\b([EWFCNI]\d{2,4})\b")
# ``ruff: (+N more issues truncated)``, ``tsc [<project>]: (+N more errors truncated)``,
# and the same for every other compiler.
_TRUNCATION_NOTE_RE = _re.compile(
    rf"^(?:ruff|(?:{'|'.join(compiler.tool for compiler in COMPILERS)}) \[[^\]]*\]): \(\+\d+ more ")

# Plain warnings: advisory checks and notes. The last rows of ``_classify_issue``.
# The app's code holds another number of records at a link than the class diagram draws.
DIAGRAM_LINK = "diagram link:"
_WARNING_PREFIXES = (
    "acceptance:", "authorization coverage:", "authorization:", "data contract (advisory):", DIAGRAM_LINK,
    "endpoint coherence:", "entity coverage:", "frontend dependency:", NOT_DELIVERED.strip(), "open account writes:",
    RECORDS_NEED_THE_USER.strip(),
    "possibly missing module:", "reported-failure:", "requirement not provable:",
    "requirement out of scope:", "screen warning:", "screens:", "tsc-advisory [", "validation:",
    # planning/requirements_ledger.py: a verdict a message retired, or the previous run left open.
    "requirement changed by an earlier message:", "requirement changed by your newest message:",
    "requirement still open from the previous run:",
    "requirement the previous run did not judge, not tied to a file this edit changed:",
    # validate_app's label on a finding it shows the model but does not refuse (orchestrator.py).
    "advisory, not a blocker:",
)
# Every finding shape ``_classify_issue`` has a row for (lower case). A message none opens and
# no marker is in is unknown: counted not confirmed in production, an error under pytest, so a
# new prefix cannot ship unclassified. Checked against the validator modules' prefixes by
# tests/spec_driven_agent/test_finding_default.py.
KNOWN_FINDING_PREFIXES = NOT_CONFIRMED_PREFIXES + (
    "verification setup:", "syntax error in", "dependency conflict in", "frontend contract:",
    "api url:", "form create target:", "form route:", "form json textarea:", "form field type:",
    "screen:", "screen api route:", "screen crash:", "agent left out:", "api call:", "data contract:", "model conformance:",
    "sign-in:", "sign-in notice:",
    "missing module:", "mapper config:", "application startup:", "python contract:",
    "api scenario:", "regression:", "runtime gate:", "requirement:", "requirement partial:",
    REQUIREMENT_UNSUPPORTED, "action contract:", "task incomplete:", "model contract:", "create contract:", "action call:",
    "read contract:", "rule:", "ruff:", "frontend build [", "tsc ",
) + COMPILER_PREFIXES + _WARNING_PREFIXES
_KNOWN_FINDING_MARKERS = ("but it doesn't exist",)


class UnclassifiedFinding(ValueError):
    """A finding of no known shape, raised under pytest (``PYTEST_CURRENT_TEST``)."""


def is_known_finding(message: str) -> bool:
    """Whether ``_classify_issue`` has a row for ``message`` (``KNOWN_FINDING_PREFIXES``)."""
    lower = message.strip().lower()
    return lower.startswith(KNOWN_FINDING_PREFIXES) or any(marker in lower for marker in _KNOWN_FINDING_MARKERS)


def _unclassified_finding(text: str) -> ValidationIssue:
    """Fail closed on an unknown shape: a warning ``is_not_confirmed`` counts; raises under pytest."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        raise UnclassifiedFinding(
            f"unclassified finding {text[:200]!r}: add its prefix to KNOWN_FINDING_PREFIXES and a row "
            "to _classify_issue in besser/spec_driven_agent/validation/issues.py")
    logger.warning(
        "unclassified finding, counted not confirmed (content suppressed; length=%d)",
        len(text),
    )
    return ValidationIssue("warning", text)


def _classify_issue(message: str) -> ValidationIssue:
    """Map a raw issue string to a ``ValidationIssue`` with severity.

    Heuristics keyed on the prefix our validators produce so the
    classification is stable as new validators are added. A prefix no row
    knows is not a quiet warning: see ``_unclassified_finding``.
    """
    text = message.strip()
    lower = text.lower()

    if not is_known_finding(text):
        return _unclassified_finding(text)
    if lower.startswith(NOT_CONFIRMED_PREFIXES):
        return ValidationIssue("warning", text)
    # Could not check either, but an authorized dependency install settles it and
    # unblocks the compile and build checks behind it: kept for the repair loop.
    if lower.startswith("verification setup:"):
        return ValidationIssue("blocker", text)

    # Hard blockers — these prevent the generated app from running.
    if lower.startswith("syntax error in"):
        return ValidationIssue("blocker", text)
    if lower.startswith("dependency conflict in"):
        return ValidationIssue("blocker", text)
    if "but it doesn't exist" in lower:
        # e.g. "Dockerfile references requirements.txt but it doesn't exist"
        return ValidationIssue("blocker", text)
    # Frontend contract: correctness defects that leave the LLM-authored
    # UI visibly broken (blank on load, a form that can't submit). Scoped
    # to correctness, NOT scope — we never demand a feature the model
    # didn't build; we only require that what it DID build actually works.
    if lower.startswith("frontend contract:"):
        return ValidationIssue("blocker", text)
    # Create-form checks (frontend_forms.py). Blockers: shapes that send every
    # create to the wrong URL or method, or leave the form unreachable.
    # ``form field type:`` stays a warning: a text box for a number still saves
    # when the user types digits, and calibration flagged it on working apps.
    if lower.startswith(("api url:", "form create target:", "form route:",
                         "form json textarea:")):
        return ValidationIssue("blocker", text)
    if lower.startswith("form field type:"):
        return ValidationIssue("warning", text)
    # ui_probe.py: no data request of any opened screen reached the backend (the delivered server answered
    # them with index.html, or they asked a private address for its routes): no screen gets data.
    if lower.startswith("screen api route:"):
        return ValidationIssue("blocker", text)
    # ui_probe.py: every screen it opened threw on load and showed nothing: the app is a blank page.
    if lower.startswith("screen crash:"):
        return ValidationIssue("blocker", text)
    # Reserved for ui_probe.py screen findings; a warning until their precision is measured.
    if lower.startswith("screen:"):
        return ValidationIssue("warning", text)
    # A project agent the web app leaves out because no screen uses it: a notice, never repaired.
    if lower.startswith("agent left out:"):
        return ValidationIssue("warning", text)
    # A frontend call whose JSON body or response use contradicts its route's
    # handler (api_call_shapes.py): the data never reaches the handler, every
    # call is a 422, or the screen reads keys the response does not have.
    if lower.startswith("api call:"):
        return ValidationIssue("blocker", text)
    # Data contract: the generated code disagrees with the domain model's
    # declared id types / server-owned fields, or fakes success for an
    # unimplemented method. High-precision patterns only (see
    # contract_checks.py); the fuzzy ones carry an "(advisory)" prefix
    # and fall through to the plain warnings below.
    if lower.startswith("data contract:"):
        return ValidationIssue("blocker", text)
    # The backend's ORM / schemas disagree with a model change made since the
    # previous run (model_conformance.py): a removed attribute still defined,
    # an added one missing, a stale type or optionality.
    if lower.startswith("model conformance:"):
        return ValidationIssue("blocker", text)
    # Only one of the app's halves asks for a sign-in (sign_in.py): its data is open, or nobody gets in.
    if lower.startswith("sign-in:"):
        return ValidationIssue("blocker", text)
    # The app works; the user should know: its sign-in went with the login component, or a provider lacks its setup.
    if lower.startswith("sign-in notice:"):
        return ValidationIssue("warning", text)

    # An import naming a module the app does not ship is fatal at startup, and
    # ruff is structurally blind to it (a star import excuses every name rather
    # than flagging it). See _unresolvable_local_imports.
    if lower.startswith("missing module:"):
        return ValidationIssue("blocker", text)

    # The ORM module failed to import or to configure its mappers in the import
    # smoke check: every request that touches the database is a 500. A workflow
    # that ran against the app and failed is an observed failure too (this run's,
    # or one that passed on the previous version), and so is
    # the runtime gate's refusal (its "no runtime evidence" finding is
    # ``validation unverified:``, not confirmed, above).
    if lower.startswith((
        "mapper config:", "application startup:", "python contract:",
        "api scenario:", "regression:", "runtime gate:",
    )):
        return ValidationIssue("blocker", text)

    # The judge's own verdict that behaviour is missing or partial, a cited
    # implementation the verifier found does not do it, a checklist item whose
    # deterministic check fails, and a modeled operation left as an HTTP 501 placeholder.
    if lower.startswith((
        "requirement:", "requirement partial:", REQUIREMENT_UNSUPPORTED,
        "action contract:", "task incomplete:",
    )):
        return ValidationIssue("blocker", text)

    # The domain model describes an aggregate no client can create. Legal UML
    # (DomainModel.validate only warns), fatal here: generating a CRUD API is
    # exactly the intent this breaks (e.g. Booking requires a ReservedRoom id
    # and ReservedRoom requires a Booking id, so neither can be created).
    if lower.startswith("model contract:"):
        return ValidationIssue("blocker", text)

    # The runtime probe observed a server/persistence failure. Guessed input
    # rejected with 4xx is inconclusive, not proof that all valid inputs fail;
    # those reports use the separate create-unverified path.
    #
    # ``action call:`` is the action-endpoint twin of ``create contract:`` -
    # constructibility.py observed a 500 from a handler it invoked. It must be
    # a blocker, or the blocker-only fix loop never consumes it. ``read contract:`` is
    # a 5xx reading back a record the probe created.
    if lower.startswith(("create contract:", "action call:", "read contract:")):
        return ValidationIssue("blocker", text)
    # A model invariant the generator enforces, observed not to hold: a create that breaks it
    # was accepted, stored, or crashed the handler (invariant_rules.py).
    if lower.startswith("rule:"):
        return ValidationIssue("blocker", text)

    # A collector's "+N more ... truncated" note is a count, not a defect; it
    # must never inflate the blocker/warning totals the fix loop gates on.
    if _TRUNCATION_NOTE_RE.match(text):
        return ValidationIssue("style", text)

    # Ruff: classify by rule code. F821 (undefined name) is a BLOCKER:
    # it means the backend imports crash on `uvicorn` even though
    # ast.parse was clean — the classic "ships green, boots dead" bug.
    if text.startswith("ruff:"):
        match = _RUFF_LINE_RE.search(text)
        if match and match.group(1) in _RUFF_BLOCKER_CODES:
            return ValidationIssue("blocker", text)
        return ValidationIssue("warning", text)

    # Per-project toolchain failures (``COMPILERS``) are blockers: they
    # mean the artifact does not compile on its own toolchain, which is
    # the per-project compile-pass criterion the bench checks. The Phase 3 fix loop must drive these to zero.
    # ``tsc info`` / ``cargo info`` etc. (informational lines our
    # collectors emit when the binary is missing or the project has
    # no errors) are NOT prefixed this way — only real error lines
    # land here.
    if text.startswith(COMPILER_PREFIXES + ("frontend build [",)):
        return ValidationIssue("blocker", text)

    # Legacy ``tsc `` (no bracket) prefix — kept as a soft warning so
    # any caller that constructs strings outside the collector path
    # doesn't trip the fix loop unexpectedly.
    if text.startswith("tsc "):
        return ValidationIssue("warning", text)

    # The plain warnings (``_WARNING_PREFIXES``); an unknown shape was handled at the top.
    return ValidationIssue("warning", text)
