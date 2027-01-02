"""Phase 3: does the delivered app actually do the job, when driven?

The harness verifies the application rather than asking the model to: weaker
models rarely call ``test_api`` or close their checklist on their own, however
the prompt is worded. So this module drives the workflow itself: create each
aggregate, call each modelled action on it with the body the
generated button posts, and read the record back.

A status code is not a result. A handler can answer
``200 {"success": false, "message": "a dueDate is required"}``, and a
status-only oracle scores that as a pass. The probe snapshots the entity and
the size of every collection either side of the call; an action that
declares a refusal and changes nothing did not run. Refusing is often
correct, though - cancelling a checked-out booking SHOULD fail - so the hard
finding is entity-scoped and needs the aggregate to have been created one
request earlier, no modelled action to have moved it in any lifecycle state
its own create schema can select, and the model to state that the action
takes no parameters. Anything short of that is ``action unverified:``.

The first question it asks: can every entity actually be created through
the generated API? A create-time rule can make that impossible while every
static gate passes - e.g. "guests must not exceed the capacity of the booked
rooms" checked at insert time, when a Booking cannot have BookedRooms yet
(they need its id): every POST /booking/ is a 400, and every entity that
needs a Booking is unreachable.

No static check sees this: the rule is ordinary code, the schema is valid,
and reachability of a ``raise`` depends on data flow. So this check runs the
app. In a subprocess, on a temp copy with a temp SQLite database, it boots
``main_api`` in-process (no server, no network), derives one create payload
per entity from the app's own OpenAPI schema plus the ORM's relationships,
creates entities in dependency order, and reports what those requests actually
establish. Samples are NOT exhaustive: a 400/409/422 can be a correct refusal
of our guessed input. Such routes remain explicitly unverified, with a path
to verification through a valid API scenario; they are not declared broken.
Observed server failures remain concrete findings. Samples use distinct
identity/contact values across entities and retries, including subclasses
sharing one parent table, so the probe does not manufacture uniqueness errors.

Deliberately silent where another check owns the defect: a mapper that
fails to configure is ``mapper config:``. Unresolved creation dependencies
are reported as unverified; they are not proof that no valid workflow exists.

A finding names its fix site - the function serving the create route, the
file and the line inside it that constructs the entity - because a model
given only the symptom tends to spend its fix attempts elsewhere. The line
feeds the fix prompt's excerpt. When the refusal is a NOT NULL violation, the
column is named too, and the create-time-rule advice is left out.

A login-protected app is logged into on the first 401/403, as an
account the probe registers through the app's own register/login routes; never
by overriding its auth dependency, which would also lift the role and
ownership rules a real user meets. A route that refuses that account too does
not end the login: later refusals try it again. When that route is the generic
create of the account's own entity, the account itself is the record
(``registered``): such an app opens accounts by signing up.

Runs in two halves. The parent (``collect_constructibility_report``) is
ordinary orchestrator code; it also hands the child the modelled action list
in a JSON file, since the model is what states an action's parameters. The
child is this same file executed by PATH as a script inside the app copy, so
it imports only the standard library and what the app itself needs - never
``besser``, which is not installed where the harness interpreter runs the
generated code. The child's structured record is returned alongside the
rendered findings, so a caller that wants runtime facts reads them rather
than matching prefixes back out of prose.
"""

from __future__ import annotations

import datetime as _dt
import ipaddress
import itertools
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

if __name__ == "__main__":  # the child, run by path beside api_probe.py and without ``besser``
    from api_probe import item_url, name_words as _name_tokens, record_keys
else:
    from besser.spec_driven_agent.validation.api_probe import item_url, name_words as _name_tokens, record_keys

logger = logging.getLogger(__name__)

PREFIX = "create contract:"
UNVERIFIED_PREFIX = "create unverified:"
ACTION_PREFIX = "action call:"
ACTION_UNVERIFIED_PREFIX = "action unverified:"
# A record the probe created whose item or collection route then answered 5xx, or whose update or delete did.
READ_PREFIX = "read contract:"
# A warning (issues.py default): account records anyone can change in an app with its own login.
OPEN_ACCOUNT_PREFIX = "open account writes:"

_PROBE_TIMEOUT_SECONDS = 90
_MARKER = "BESSER_CONSTRUCTIBILITY_REPORT:"
_ACTIONS_ENV = "BESSER_PROBE_MODEL_ACTIONS"
# The model's invariants as negative tests (``invariant_rules.rule_cases``), and the wall time
# the child may spend sending them: about 4 requests a rule, so a model with many rules cannot
# use up the probe's own timeout. Rules past it are ``rule unverified:``.
_RULES_ENV = "BESSER_PROBE_MODEL_RULES"
_RULE_CHECK_SECONDS = 20
# Values that satisfy the model's invariants where a sample does not (``invariant_rules.valid_values``), and the
# key the child keeps them under in the create schema of their class, where ``_build_payload`` reads them. An app
# may ask more than its model: when it refuses them the samples of its own schema are tried (``off``).
_VALUES_ENV = "BESSER_PROBE_VALID_VALUES"
_VALID_KEY = "x-besser-valid-values"
# Set for the screen check, which looks for the records on the app's screens. Nothing is updated or deleted
# then, and a record whose required fields hold no text gets its optional ones, where the app accepts that,
# so that there is a text to look for. The constructibility check sends the smallest request a client may.
_SCREEN_DATA_ENV = "BESSER_PROBE_SCREEN_DATA"
_OPTIONAL_TEXT = ("optional text",)
# Entities the MODEL marks abstract. A generated router is right to refuse to
# instantiate one ("Person is abstract; create a Patron or Librarian
# instead"), so POSTing to it manufactures a blocker no repair can clear.
_ABSTRACT_ENV = "BESSER_PROBE_ABSTRACT_ENTITIES"
_SKIP_DIRS = frozenset({
    "node_modules", "__pycache__", ".besser_snapshot", "dist", "build", "data",
})
_BODY_CHARS = 160
_PAYLOAD_CHARS = 300
_MAX_VARIANTS = 20
_NOT_NULL_PATTERNS = (
    re.compile(r"NOT NULL constraint failed: \w+\.(\w+)"),   # SQLite
    re.compile(r'null value in column "(\w+)"'),              # PostgreSQL
)


# ---------------------------------------------------------------------------
# Parent: locate backends, run the child, turn its report into findings
# ---------------------------------------------------------------------------

def collect_constructibility_report(output_dir: str, domain_model=None) -> dict:
    """``{"issues": [...], "backends": [{"backend": rel, ...}]}``.

    ``backends`` carries the child's own per-entity and per-action report,
    so ``_phase3_tree_score`` can rank a tree on what the running app
    actually did instead of matching prefixes back out of the issue strings.
    """
    from besser.spec_driven_agent.execution.process import _safe_subprocess_env
    from besser.spec_driven_agent.validation.app_environment import PLACEHOLDER
    from besser.spec_driven_agent.validation.invariant_rules import rule_cases, valid_values

    model_actions = _model_actions(domain_model)
    abstract = abstract_entities(domain_model)
    rules = rule_cases(domain_model)
    values = valid_values(domain_model)
    issues: list[str] = []
    backends: list[dict] = []
    for folder in _fastapi_backends(output_dir):
        rel = os.path.relpath(folder, output_dir).replace("\\", "/")
        report = _run_probe(folder, _safe_subprocess_env(), model_actions, abstract,
                            workspace=output_dir, rules=rules, values=values)
        for issue in _issues_from_report(report, rel):
            if PLACEHOLDER in issue:  # the app refused the check's value, not a real one
                issue = _not_checked(f"{rel}: the app needs real values for the environment variables it reads")
            issues.append(issue)
        backends.append({"backend": rel, **report})
    return {"issues": issues, "backends": backends}


def collect_constructibility_issues(output_dir: str, domain_model=None) -> list[str]:
    """Observed server defects and explicit gaps in create-route verification."""
    return collect_constructibility_report(output_dir, domain_model)["issues"]


# An entity's verdict when the probe has a record of it: through its create route, or as its own account.
CONSTRUCTED = ("created", "registered")


def abstract_entities(domain_model) -> list[str]:
    """Class names the model marks ``is_abstract``.

    Read defensively: an older serializer, or a model with no such notion,
    yields an empty list and no entity is skipped.
    """
    if domain_model is None:
        return []
    try:
        return sorted(
            cls.name for cls in domain_model.get_classes()
            if getattr(cls, "is_abstract", False)
        )
    except Exception:
        logger.debug("constructibility probe: abstract classes unreadable", exc_info=True)
        return []


_PARAMETER_SCHEMAS = {
    "str": {"type": "string"}, "int": {"type": "integer"}, "float": {"type": "number"}, "bool": {"type": "boolean"},
    "date": {"type": "string", "format": "date"}, "datetime": {"type": "string", "format": "date-time"},
    "time": {"type": "string", "format": "time"}, "timedelta": {"type": "integer"},  # sent as seconds
}


def _argument(parameter) -> dict:
    """What the child needs to send a value for a method's parameter: a JSON ``schema`` to sample,
    or the ``entity`` whose id it takes. Neither for a type no value can be chosen for (``any``)."""
    from besser.BUML.metamodel.structural import Class, Enumeration

    entry = {"name": parameter.name}
    if isinstance(parameter.type, Class):
        entry["entity"] = parameter.type.name
    elif isinstance(parameter.type, Enumeration):
        entry["schema"] = {"enum": sorted(literal.name for literal in parameter.type.literals)}
    elif parameter.type.name in _PARAMETER_SCHEMAS:
        entry["schema"] = _PARAMETER_SCHEMAS[parameter.type.name]
    return entry


def _model_actions(domain_model) -> dict:
    """``entity -> [{"name", "parameters", "arguments", "return_type"}]`` from the MODEL;
    ``arguments`` are the parameters a caller must send, those without a default.

    Both keys are read defensively - an absent ``parameters`` means "this
    serializer does not say", which disables every finding that leans on the
    zero-argument contract rather than asserting it.
    """
    if domain_model is None:
        return {}
    try:
        from besser.spec_driven_agent.model_serializer import (
            _collect_inherited_methods, _method_entry,
        )
        classes = list(domain_model.get_classes())
    except Exception:
        logger.debug("constructibility probe: no modelled actions", exc_info=True)
        return {}
    out: dict = {}
    for cls in classes:
        pairs = [(m, None) for m in getattr(cls, "methods", None) or ()]
        try:
            pairs += _collect_inherited_methods(cls)
        except Exception:
            pass
        entries = []
        for method, _owner in pairs:
            try:
                entry = _method_entry(method)
            except Exception:
                continue
            name = str(entry.get("name") or "").split("(")[0].strip()
            if not name:
                continue
            entries.append({
                "name": name,
                # None (key absent) is "unstated", which is not "takes none".
                "parameters": entry.get("parameters"),
                "arguments": [_argument(p) for p in method.parameters if p.default_value is None],
                "return_type": entry.get("return_type"),
            })
        if entries:
            out[cls.name] = sorted(entries, key=lambda e: e["name"])
    return out


def _fastapi_backends(output_dir: str) -> list[str]:
    """Folders holding the generated FastAPI service (``main_api.py`` next to
    ``sql_alchemy.py``) - the scaffold family the probe knows how to drive."""
    found: list[str] = []
    try:
        # Imported here: this module also runs as a stdlib-only child script.
        from besser.utilities.workspace_fs import walk_plain

        for root, dirs, files in walk_plain(output_dir):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".besser_"))
            if "main_api.py" in files and "sql_alchemy.py" in files:
                found.append(root)
    except OSError:
        pass
    return found


def _run_probe(folder: str, env: dict, model_actions: dict | None = None,
               abstract_entities: list[str] | None = None, *,
               workspace: str | None = None, database: str | None = None,
               timeout: float = _PROBE_TIMEOUT_SECONDS, rules: list | None = None,
               values: dict | None = None, screen_data: bool = False) -> dict:
    """Execute the child, sandboxed with no network, on a scratch copy of
    ``folder`` (inside the run ``workspace``); never raises. ``database``, a
    SQLite file path, keeps what the probe created for the caller. ``rules``
    are the model's invariants to test (``invariant_rules.rule_cases``), ``values``
    what satisfies them (``invariant_rules.valid_values``); ``screen_data``: see
    ``_SCREEN_DATA_ENV``.

    An app that fails and reads environment variables nothing sets is run again with
    placeholders for them (``placeholder_environment`` in the report). What crashes with
    some of them only is no fault of the app (see ``_best_run``)."""
    from besser.spec_driven_agent.validation.app_environment import needs_values, run_supplied

    def run(env: dict, seconds: float) -> dict:
        return _run_probe_once(folder, env, model_actions, abstract_entities, workspace=workspace,
                               database=database, timeout=seconds, rules=rules, values=values,
                               screen_data=screen_data)

    started = time.monotonic()
    report = run(env, timeout)
    failed_start = report.get("boot") == "import_error"
    if not failed_start and '"crashed"' not in json.dumps(report, default=str):
        return report
    booted = [] if failed_start else [report]

    def run_with(extra: dict) -> dict:
        report = run({**env, **extra}, max(timeout - (time.monotonic() - started), 1))
        if report.get("boot") == "ok":
            booted.append({**report, "placeholder_environment": extra})
        return report

    def failure(report: dict) -> str:
        if report.get("boot") == "import_error":
            return str(report.get("error") or "")
        return "; ".join(error for _, error in _crashes(report))

    error = failure(report)
    last, extra = run_supplied(run_with, folder, {**env, "DATABASE_URL": ""}, error, failure, started=not failed_start,
                               ran=lambda report: report.get("boot") != "probe_error")
    if booted:
        return _best_run(booted) if len(booted) > 1 else booted[0]
    if not extra:
        return report
    if last.get("boot") == "import_error":
        reason = needs_values(str(last.get("error") or ""), error, extra)
        last = last if reason is None else {"boot": "probe_error", "error": reason}
    return {**last, "placeholder_environment": extra}


def _crashes(report: dict) -> list[tuple[str, str]]:
    """``(entity, error)`` of each create, read, write, action and rule that crashed in a run of the probe."""
    found = []
    for name, entry in (report.get("entities") or {}).items():
        found += [(name, str(attempt.get("body"))) for attempt in entry.get("attempts") or []
                  if attempt.get("outcome") == "crashed"]
        found += [(name, str(read.get("body"))) for read in entry.get("reads") or []
                  if not read.get("silent") and _outcome(read.get("status")) == "crashed"]
    found += [(entry["entity"], str(entry["attempt"].get("body"))) for entry in report.get("actions") or []
              if entry["verdict"] == "crashed"]
    return found + [(entry["entity"], str(entry.get("body"))) for entry in report.get("rules") or []
                    if entry["verdict"] == "crashed"]


def _best_run(runs: list[dict]) -> dict:
    """What the ``runs`` of the probe say together, which differ in the placeholders the app got.

    A value the app did not need can break what works without it. So this is the run with the fewest crashes, and
    of equal ones the first whose errors are not about the variables themselves; an entity that did better in
    another run has its results of that one. What crashes in every run stays.
    """
    from besser.spec_driven_agent.validation.app_environment import PLACEHOLDER, is_named

    supplied = {name for report in runs for name in report.get("placeholder_environment") or ()}

    def rank(report: dict) -> tuple:
        crashes = _crashes(report)
        return len(crashes), any(PLACEHOLDER in error or is_named(supplied, error) for _, error in crashes)

    def rank_of(name: str, report: dict) -> tuple:
        verdict = (report["entities"].get(name) or {"verdict": "unresolved"})["verdict"]
        return verdict == "unresolved", verdict not in CONSTRUCTED, sum(entity == name for entity, _ in _crashes(report))

    best = min(runs, key=rank)
    merged = {**best, "entities": dict(best["entities"])}
    for name in best["entities"]:
        source = min([best, *runs], key=lambda report: rank_of(name, report))
        if source is best:
            continue
        merged["entities"][name] = source["entities"][name]
        for part in ("actions", "action_calls", "rules"):
            if part in merged or part in source:
                merged[part] = [entry for report, own in ((merged, False), (source, True))
                                for entry in report.get(part) or [] if (entry["entity"] == name) is own]
    return merged


def _run_probe_once(folder: str, env: dict, model_actions: dict | None, abstract_entities: list[str] | None, *,
                    workspace: str | None, database: str | None, timeout: float, rules: list | None,
                    values: dict | None, screen_data: bool) -> dict:
    from besser.spec_driven_agent.execution.process import timeout_cause
    from besser.spec_driven_agent.execution.sandbox import SandboxUnavailable, run_confined
    from besser.spec_driven_agent.validation.app_environment import set_databases
    from besser.utilities.workspace_fs import copytree_plain

    work = tempfile.mkdtemp(prefix="besser_probe_")
    try:
        app_dir = os.path.join(work, "app")
        copytree_plain(folder, app_dir, (*_SKIP_DIRS, ".besser_*", "*.db"))
        env = dict(env)
        db_file = database or os.path.join(work, "probe.db")
        set_databases(env, "sqlite:///" + db_file.replace("\\", "/"))
        env["SETUP_CODE"] = _SETUP_CODE
        for data, file_name, variable in ((model_actions, "model_actions.json", _ACTIONS_ENV),
                                          (rules, "model_rules.json", _RULES_ENV),
                                          (values, "valid_values.json", _VALUES_ENV)):
            if not data:
                continue
            data_path = os.path.join(work, file_name)
            try:
                with open(data_path, "w", encoding="utf-8") as fh:
                    json.dump(data, fh)
                env[variable] = data_path
            except (OSError, TypeError, ValueError):
                logger.debug("constructibility probe: %s not passed", file_name, exc_info=True)
        if screen_data:
            env[_SCREEN_DATA_ENV] = "1"
        if abstract_entities:
            env[_ABSTRACT_ENV] = ",".join(abstract_entities)
        try:
            result = run_confined(
                [sys.executable, os.path.abspath(__file__)],
                workspace=workspace or folder,
                writable=[work, os.path.dirname(db_file)] if database else [work], cwd=app_dir,
                env=env, timeout=timeout,
            )
        except SandboxUnavailable as exc:
            return {"boot": "probe_error", "error": str(exc)}
        except subprocess.TimeoutExpired as exc:
            return {"boot": "probe_error",
                    "error": timeout_cause(exc, f"timed out after {int(timeout)}s")}
        except OSError as exc:
            return {"boot": "probe_error", "error": f"could not be launched: {exc}"}
        for line in reversed((result.stdout or "").splitlines()):
            if line.startswith(_MARKER):
                try:
                    return json.loads(line[len(_MARKER):])
                except ValueError:
                    break
        tail = [ln for ln in (result.stderr or "").splitlines() if ln.strip()]
        return {"boot": "probe_error",
                "error": (tail[-1] if tail else "no report")[:300]}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _not_checked(reason: str) -> str:
    from besser.spec_driven_agent.validation.issues import _check_did_not_run
    return _check_did_not_run("the constructibility probe", reason)


def _issues_from_report(report: dict, rel: str) -> list[str]:
    boot = report.get("boot")
    if boot in {"import_error", "no_app"}:
        site = report.get("site") or {}
        location = f"{rel}/{site['file']} line {site['line']}" if site.get("file") else rel
        return [f"application startup: {location}: {report.get('error', boot)}"]
    if boot == "mapper_error":
        return []  # the import smoke check reports this one
    if boot != "ok":
        return [_not_checked(f"{rel}: {report.get('error', boot)}")]

    entities: dict = report.get("entities") or {}
    issues: list[str] = []
    for name, entry in sorted(entities.items()):
        attempts = entry.get("attempts") or []
        # A later success does not erase an observed unhandled exception. Nor
        # may a 400 hide a 500 merely because it came first in a verdict list.
        failure = next((a for a in attempts if a.get("outcome") == "crashed"), None)
        if failure is None and entry.get("verdict") not in CONSTRUCTED:
            failure = next((a for a in attempts if a.get("missing_column")), None)
        if entry.get("verdict") in CONSTRUCTED and failure is None:
            continue
        attempt = failure or next((a for a in attempts if a.get("outcome") == "rejected"),
                                  attempts[0] if attempts else {})
        dependents = sorted(
            other for other, e in entities.items()
            if e.get("verdict") == "unresolved"
            and any(target == name for _, target in e.get("unresolved", []))
        )
        body = (attempt.get("body") or "")[:_BODY_CHARS]
        payload = json.dumps(attempt.get("payload", {}), sort_keys=True)[:_PAYLOAD_CHARS]
        if failure:
            text = (
                f"{PREFIX} {rel}: POST {entry['path']} - observed a server/persistence "
                f"failure creating {name} ({attempt.get('status')}: {body}); "
                f"attempted input: {payload}. This is one observed failure, not proof "
                "that every valid request fails. Preserve business constraints; "
                "handle invalid input without an unhandled server failure"
            )
        else:
            if attempt:
                reason = (f"autogenerated input was refused ({attempt.get('status')}: {body}); "
                          f"attempted input: {payload}")
                if attempt.get("outcome") == "unauthorized":
                    reason += "; this endpoint requires authentication"
                    login = report.get("auth") or {}
                    if login.get("source"):
                        reason += f" and still refused the probe after it logged in through {login['source']}"
                    elif login.get("error"):
                        reason += f", and the probe could not log in ({login['error']})"
            else:
                unresolved = entry.get("unresolved") or []
                reason = ("no request could be constructed; unresolved related IDs: "
                          + json.dumps(unresolved, sort_keys=True))
            text = (
                f"{UNVERIFIED_PREFIX} {rel}: POST {entry['path']} - {reason}. "
                "These guessed inputs do not prove this endpoint is broken. To settle it, "
                f"one test_api scenario must POST {entry['path']} with valid specification-based "
                "fixtures (logging in first where the API requires it) and then GET that "
                f"record by its id under {entry['path']}; a create that is not read back "
                "stays unverified; do not remove business validation to satisfy guessed samples"
            )
        site = entry.get("site")
        column = attempt.get("missing_column")
        if site:
            # " in <file> line <n>" is what the fix prompt's excerpt keys on.
            text += f". Fix site: {site['function']} in {rel}/{site['file']} line {site['line']}"
            if site.get("also"):
                text += " (also line " + ", ".join(str(n) for n in site["also"]) + ")"
        if column:
            text += (
                f" - the row is inserted without `{column}`, which the table declares "
                f"NOT NULL: populate/derive `{column}` before inserting, or reject "
                "invalid input explicitly; do not remove a required constraint to "
                "accept a probe fixture"
            )
        if dependents:
            text += (f". Dependent create probes for {', '.join(dependents)} could not "
                     f"run without a {name} id")
        if not failure and _is_duplicate_refusal(
                attempt.get("status") or 0, attempt.get("body") or ""):
            # Without this the advice is unactionable: the model is told to
            # "use a valid fixture", but its fixture WAS valid -- the pair was
            # already linked by the parent create this probe performed. It then
            # hunts for a bug in correct code. Name the cause and the way out.
            text += (
                ". This refusal looks correct: the probe had already linked "
                "this pair when it created the parent, so the row exists. Do "
                "not weaken the duplicate check. Demonstrate the route with "
                "test_api using a FRESH pair (create another related record "
                "first), or leave it as designed"
            )
        if not failure and entry.get("deferred_relationships") and attempt.get("status") in (400, 422):
            text += (
                ". Creation-order check: " + ", ".join(entry["deferred_relationships"])
                + f" accept existing child IDs, but those children require a {name} first. "
                "If the refusing rule needs those children, provide an atomic valid "
                "aggregate-creation workflow (such as nested creation), retaining the rule"
            )
        issues.append(text)
    for name, entry in sorted(entities.items()):
        issues.extend(_read_issue_text(name, entry, read, rel) for read in entry.get("reads") or []
                      if not read.get("silent"))
    for entry in report.get("unprobed_creates") or []:
        issues.append(
            f"{UNVERIFIED_PREFIX} {rel}: POST {entry['path']} - its body {entry['schema']} is no table's own and "
            f"its handler uses {', '.join(entry['tables'])}, so the probe could not tell which record it creates. "
            f"This does not prove the endpoint is broken. To settle it, one test_api scenario must POST "
            f"{entry['path']} with valid specification-based fixtures (logging in first where the API requires "
            "it) and then GET that record by its id; a create that is not read back stays unverified")
    issues.extend(_action_issue_text(entry, rel) for entry in report.get("actions") or [])
    from besser.spec_driven_agent.validation.invariant_rules import rule_issue_text
    issues.extend(text for text in (rule_issue_text(entry, rel) for entry in report.get("rules") or []) if text)
    for entry in report.get("open_account_writes") or []:
        if entry.get("routes"):
            issues.append(
                f"{OPEN_ACCOUNT_PREFIX} {rel}: {', '.join(entry['routes'])} changed a {entry['table']} record "
                f"for a request with no credentials, in an app with its own login (POST {entry['login']})")
        for taken in entry.get("fields") or []:
            issues.append(
                f"{OPEN_ACCOUNT_PREFIX} {rel}: {taken['route']} let one logged-in account change "
                f"{', '.join(taken['fields'])} of another {entry['table']} record")
    return issues


def tested_route(read: dict) -> str:
    """The route of a read, as findings are compared by it: an update or delete with its method."""
    return f"{read['method']} {read['route']}" if read.get("method") else str(read.get("route"))


def _read_issue_text(name: str, entry: dict, read: dict, rel: str) -> str:
    """Render one read of a created record that did not answer 2xx (see ``_read_back``), or one
    update or delete of it that crashed (see ``_write_back``).

    Only a 5xx is an observed failure: an item route may refuse another caller and a
    list may need a query parameter, so any other answer leaves the create unverified.
    """
    status, route = read.get("status"), read["route"]
    body = (read.get("body") or "")[:_BODY_CHARS]
    if not isinstance(status, int) or status >= 500:
        method = read.get("method", "GET")
        doing, screens, call = {
            "PUT": ("updating", "edits", "update"), "DELETE": ("deleting", "deletes", "delete"),
        }.get(method, ("reading", "lists or opens", "read"))
        text = (
            f"{READ_PREFIX} {rel}: {method} {route} - observed a server failure {doing} {name} after the "
            f"probe created one ({status}: {body}). Every screen or client that {screens} a "
            f"{name} gets this error. Handle the {call} without an unhandled server failure"
        )
        site = read.get("site")
        if site:
            text += f". Fix site: {site['function']} in {rel}/{site['file']} line {site['line']}"
        return text
    return (
        f"{UNVERIFIED_PREFIX} {rel}: POST {entry['path']} - the {name} it created could not be read "
        f"back: GET {route} answered {status} ({body}). This does not prove the endpoint is broken. "
        f"To settle it, one test_api scenario must POST {entry['path']} with valid specification-based "
        "fixtures (logging in first where the API requires it) and then GET that record by its id; "
        "a create that is not read back stays unverified"
    )


def _action_issue_text(entry: dict, rel: str) -> str:
    """Render one action-endpoint finding (see ``_probe_actions``)."""
    site = entry.get("site")
    if entry["verdict"] in ("inert", "inert unverified"):
        text = _inert_action_text(entry, rel)
    elif entry["verdict"] == "crashed":
        attempt = entry["attempt"]
        body = (attempt.get("body") or "")[:_BODY_CHARS]
        params = (attempt.get("payload") or {}).get("params")
        if params:
            body += f"; sent {json.dumps(params, sort_keys=True)[:_PAYLOAD_CHARS]}"
        text = (
            f"{ACTION_PREFIX} {rel}: POST {entry['route']} - observed a server/persistence "
            f"failure calling {entry['action']} on a {entry['entity']} in state "
            f"{entry['state']} ({attempt.get('status')}: {body}). This is one observed "
            "failure, not proof that every call fails. Handle invalid/unexpected state "
            "without an unhandled server failure"
        )
    else:
        states = ", ".join(entry.get("states", []))
        statuses = ", ".join(str(s) for s in entry.get("statuses", []))
        text = (
            f"{ACTION_UNVERIFIED_PREFIX} {rel}: POST {entry['route']} - {entry['action']} on "
            f"{entry['entity']} refused every state this probe could construct via the "
            f"entity's own create fields ({states}; statuses {statuses}). A correctly "
            "implemented state-guarded action may legitimately refuse some states; this "
            "probe found none, among the states it can select, where the call succeeded. "
            "This can mean a defect in the guard/state comparison (e.g. comparing an enum "
            "member to its raw string value), or a precondition this probe cannot reach "
            "through this entity's own create fields. Not proof the action is broken; "
            "inspect the handler directly or exercise it with test_api once the reachable "
            "state is known"
        )
    if site:
        text += f". Fix site: {site['function']} in {rel}/{site['file']} line {site['line']}"
    return text


def _inert_action_text(entry: dict, rel: str) -> str:
    """Render a 2xx that declared failure and left the world unchanged.

    The status code is not the result: a handler can answer
    ``200 {"success": false, "message": "a dueDate is required"}`` and change
    nothing. So the probe reads the record back: a call that reports a
    refusal and changes no row did not happen, whatever it returned.

    Refusing is often right, which is why this is entity-scoped: it fires only
    when NO modelled action moved a freshly created instance, i.e. the
    aggregate has no first transition at all. "Cancel a checked-out booking"
    legitimately fails, but a booking created one request ago is not
    checked out.
    """
    call = entry["call"]
    body = (call.get("body") or "")[:_BODY_CHARS]
    prefix = ACTION_PREFIX if entry["verdict"] == "inert" else ACTION_UNVERIFIED_PREFIX
    text = (
        f"{prefix} {rel}: POST {entry['route']} - {entry['action']} answered HTTP "
        f"{call.get('status')} but declared failure ({call.get('marker')}) and changed "
        f"nothing: the {entry['entity']} created one request earlier, still in its initial "
        f"state, reads back identical after the call and no other record appeared "
        f"({body}). None of the modelled actions on {entry['entity']} "
        f"({', '.join(entry.get('siblings') or [entry['action']])}) moved a freshly created "
        "instance, so this aggregate has no first transition and the workflow cannot start"
    )
    if entry.get("zero_param"):
        text += (
            f". The model declares {entry['action']}() with no parameters and the generated "
            "button posts an empty body, so the call cannot be refused for want of an input: "
            "default whatever the specification leaves open"
        )
    text += (
        ". A 2xx is not a result - return the refusal as 4xx, or make the action perform the "
        "transition it models. Do not satisfy this by deleting a business rule"
    )
    if entry["verdict"] != "inert":
        text += (
            "; this probe reaches only the state the create route accepts, so the refusal "
            "may have a precondition it cannot construct"
        )
    return text


def _missing_not_null_column(body: str) -> str | None:
    for pattern in _NOT_NULL_PATTERNS:
        match = pattern.search(body)
        if match:
            return match.group(1)
    return None


# ---------------------------------------------------------------------------
# Child: runs inside the app copy (cwd), prints one report line
# ---------------------------------------------------------------------------

class _NetworkBlocked(OSError):
    """Raised in place of a real connect() the probe subprocess attempted."""


def _is_local_host(host) -> bool:
    if host in (None, ""):
        return True
    if isinstance(host, bytes):
        try:
            host = host.decode("idna")
        except Exception:
            return False
    if isinstance(host, str) and host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _install_network_guard() -> None:
    """Block outbound sockets for the rest of this (one-shot) subprocess.

    The generated app is LLM-authored and this probe executes it - nothing
    should stop it from making a real outbound call otherwise. Loopback stays
    allowed: on Windows, ``asyncio.run()`` itself opens a loopback socket pair
    for its wakeup self-pipe (no native ``socketpair()`` here), so blocking
    loopback would break the probe's own event loop, not just the app.

    Only ``connect``/``connect_ex`` are patched: ``socket.create_connection``
    and every higher-level client (httpx, requests, urllib, a raw DB driver)
    end up calling one of those two on a ``socket.socket`` instance, and the
    probe's own traffic never goes through a real socket at all - it talks to
    the app over ``httpx.ASGITransport`` (in-memory) and to SQLite (a file).
    Fails open: a probe that cannot install its guard should still run.
    """
    try:
        import socket

        real_connect = socket.socket.connect
        real_connect_ex = socket.socket.connect_ex

        def _check(address) -> None:
            host = address[0] if isinstance(address, tuple) and address else None
            if host is not None and not _is_local_host(host):
                raise _NetworkBlocked(
                    f"constructibility probe: outbound network access blocked ({host!r})")

        def guarded_connect(self, address):
            _check(address)
            return real_connect(self, address)

        def guarded_connect_ex(self, address):
            _check(address)
            return real_connect_ex(self, address)

        socket.socket.connect = guarded_connect
        socket.socket.connect_ex = guarded_connect_ex
    except Exception:
        logger.warning("constructibility probe: could not install the network guard", exc_info=True)


def _resolve(schema: dict, schemas: dict, _depth: int = 0) -> dict:
    if _depth >= 8:
        return {}
    if "$ref" in schema:
        return _resolve(schemas.get(schema["$ref"].rsplit("/", 1)[-1], {}), schemas, _depth + 1)
    for keyword in ("anyOf", "oneOf"):
        for alt in schema.get(keyword, []):
            if alt.get("type") != "null":
                return _resolve(alt, schemas, _depth + 1)
    if "allOf" in schema:
        merged = {k: v for k, v in schema.items() if k != "allOf"}
        for part in schema["allOf"]:
            part = _resolve(part, schemas, _depth + 1)
            props = {**merged.get("properties", {}), **part.get("properties", {})}
            required = list(dict.fromkeys([*merged.get("required", []), *part.get("required", [])]))
            merged.update(part)
            merged.update(properties=props, required=required)
        return merged
    return schema


_DB_DUPLICATE_MARKERS = (
    "unique constraint failed",
    "duplicate key value violates unique constraint",
)
# An app that catches the integrity error and answers cleanly. Deliberately
# narrow: a refusal has to name duplication, not merely be a 400.
_APP_DUPLICATE_MARKERS = (
    "already exists",
    "already linked",
    "already assigned",
    "already booked",
    "duplicate",
)


def _is_duplicate_refusal(status: int, text: str) -> bool:
    """True when the app refused this create because the row already exists.

    Recognising it lets the caller retry against a FRESH reference instead of
    reporting an unverified create. Clean app-level refusals
    (``400 {"error": "Relationship already exists"}``) count as well as raw
    database constraint errors; matching only the latter would penalise
    exactly the apps that handle the error properly.

    Typical case: creating a Booking materialises its own Room<->Booking
    link, so POSTing that same pair to /reservedroom/ is correctly refused.
    """
    if status not in (400, 409, 422):
        return False
    lowered = text.lower()
    return any(m in lowered for m in _DB_DUPLICATE_MARKERS + _APP_DUPLICATE_MARKERS)


def _association_link_schema(schema: dict, schemas: dict, _depth: int = 0) -> dict | None:
    """Find the scaffold's native association object, even in int|object unions."""
    if _depth >= 8:
        return None
    if "$ref" in schema:
        return _association_link_schema(
            schemas.get(schema["$ref"].rsplit("/", 1)[-1], {}), schemas, _depth + 1)
    for keyword in ("anyOf", "oneOf"):
        for alt in schema.get(keyword, []):
            found = _association_link_schema(alt, schemas, _depth + 1)
            if found is not None:
                return found
    resolved = _resolve(schema, schemas)
    if "target" in resolved.get("properties", {}):
        return resolved
    return None


# Required fields of these formats take increasing days in declared order.
_DATE_FORMATS = ("date", "date-time")


def _sample(field: str, schema: dict, day_offset: int, *,
            entity: str = "entity", ordinal: int = 1, unique: bool = False):
    """Best-effort fixture, never a claim of business-valid input.

    The ordinal is global to this probe, not local to an entity: subclasses
    often share their parent's unique columns. Retries need fresh values too,
    since an unsuccessful endpoint may already have persisted a partial row.
    """
    low = field.lower()
    if "enum" in schema:
        return schema["enum"][0]
    kind, fmt = schema.get("type"), schema.get("format")
    if kind == "string":
        if fmt == "date":
            return (_dt.date.today() + _dt.timedelta(days=day_offset)).isoformat()
        if fmt == "date-time":
            # Not now: the input is quoted in findings that repair attempts compare.
            # The day keeps declared order (start before end), the minute keeps instances distinct.
            noon = _dt.datetime.combine(_dt.date.today() + _dt.timedelta(days=day_offset), _dt.time(12))
            return (noon + _dt.timedelta(minutes=ordinal)).isoformat()
        if fmt == "time":
            return "12:00:00"
        if fmt == "duration":
            return "PT1H"
        if "email" in low or fmt == "email":
            return f"probe-{ordinal}-{entity.lower()}@example.com"
        if "phone" in low:
            return f"+1{ordinal:010d}"
        if fmt == "uuid":
            import uuid
            return str(uuid.UUID(int=ordinal))
        if "url" in low or "link" in low:
            return f"https://example.com/probe/{ordinal}"
        value = f"p{ordinal}-{entity.lower()}-{field}"
        if isinstance(schema.get("minLength"), int):
            value = value.ljust(schema["minLength"], "x")
        if isinstance(schema.get("maxLength"), int):
            value = value[:schema["maxLength"]]
        return value
    if kind in {"integer", "number"}:
        step = schema.get("multipleOf", 1)
        if not isinstance(step, (int, float)) or step <= 0:
            step = 1
        lower = schema.get("minimum", 1)
        if isinstance(schema.get("exclusiveMinimum"), (int, float)):
            lower = max(lower, schema["exclusiveMinimum"] + step)
        value = math.ceil(lower / step) * step
        if unique or low.endswith(("number", "code")) or low in {"id", "identifier"}:
            value += (ordinal - 1) * step
        upper = schema.get("maximum")
        if isinstance(schema.get("exclusiveMaximum"), (int, float)):
            exclusive = schema["exclusiveMaximum"] - step
            upper = min(upper, exclusive) if upper is not None else exclusive
        if upper is not None and value > upper:
            value = math.floor(upper / step) * step
        return int(value) if kind == "integer" else float(value)
    if kind == "boolean":
        return True
    if kind == "array":
        return []
    if kind == "object":
        return {}
    if kind is None:  # an ``any`` attribute: it may be required, and null is no value for it
        return f"p{ordinal}-{entity.lower()}-{field}"
    return None


def _relationship_for(field: str, relationships: dict):
    """The ORM relationship a create-schema field stands for, if any."""
    if field in relationships:
        return relationships[field]
    for suffix in ("_id", "Id", "_ids", "Ids"):
        if field.endswith(suffix) and field[: -len(suffix)] in relationships:
            return relationships[field[: -len(suffix)]]
    return None


def _deferred_relationships(entity: str, schema: dict, schemas: dict, orm: dict) -> list[str]:
    """Describe reciprocal ID dependencies, without calling them impossible.

    A rejected aggregate may need its child rows before those rows can obtain
    the aggregate's ID. This is a useful investigation hint, not a reason to
    remove a capacity/multiplicity/business rule.
    """
    found = []
    for field in schema.get("properties", {}):
        rel = _relationship_for(field, orm.get(entity, {}))
        if rel is None:
            continue
        target, _ = rel
        child = schemas.get(target + "Create", {})
        for required in child.get("required", []):
            back = _relationship_for(required, orm.get(target, {}))
            if back is not None and back[0] == entity:
                found.append(f"{field} -> {target}.{required}")
                break
    return found[:10]


def _leaf_reference(entity: str, schema: dict, schemas: dict, orm: dict,
                    creates: dict, ids: dict) -> str | None:
    """One already-constructible leaf whose fresh ID can avoid a reused link.

    No recursive fixture search: nested/aggregate prerequisites stay unverified
    when we do not know a valid replacement workflow.
    """
    for field in schema.get("required", []):
        rel = _relationship_for(field, orm.get(entity, {}))
        if rel is None or rel[1] or rel[0] not in creates or ids.get(rel[0]) is None:
            continue
        target = rel[0]
        leaf_schema = schemas[creates[target][1]]
        if not any(_relationship_for(f, orm.get(target, {})) is not None
                   for f in leaf_schema.get("required", [])):
            return target
    return None


def _valid_values(schema: dict, ordinal: int) -> dict:
    """The next set of rule-abiding values of ``schema``'s class; the same ``ordinal`` gets the same set."""
    given = schema.get(_VALID_KEY)
    if not given or given["off"]:
        return {}
    taken = given["taken"].setdefault(ordinal, len(given["taken"]))
    return given["sets"][taken % len(given["sets"])]


def _build_payload(schema: dict, schemas: dict, relationships: dict, ids: dict,
                   subclasses: dict, variant: tuple, *, entity: str = "entity",
                   ordinal: int = 1, unique_fields: frozenset = frozenset()) -> tuple[dict, list]:
    """Minimal payload: required fields only, relationships from created ids, and for a field whose
    sample the model's rules refuse a value that satisfies them."""
    props = schema.get("properties", {})
    required = [f for f in props if f in set(schema.get("required", []))]
    date_fields = [f for f in required if _resolve(props[f], schemas).get("format") in _DATE_FORMATS]
    valid = _valid_values(schema, ordinal)
    payload: dict = {}
    unresolved: list = []
    for field in required:
        rel = _relationship_for(field, relationships)
        if rel is not None:
            target, uselist = rel
            chosen = ids.get(target)
            if chosen is None:
                # A subclass row is a row of its parent (joined inheritance).
                chosen = next((ids[s] for s in subclasses.get(target, ()) if s in ids), None)
            if chosen is None:
                unresolved.append([field, target])
                continue
            # Native association classes carry attributes on each link. A raw
            # ID may be schema-accepted for legacy compatibility but omit the
            # required price/quantity/etc. Prefer the advertised object form.
            relation_schema = _resolve(props[field], schemas)
            item_schema = relation_schema.get("items", {}) if uselist else props[field]
            link_schema = _association_link_schema(item_schema, schemas)
            linked = chosen
            if link_schema is not None:
                linked = {"target": chosen}
                for attribute in link_schema.get("required", []):
                    if attribute != "target":
                        linked[attribute] = _sample(
                            attribute, _resolve(link_schema.get("properties", {}).get(attribute, {}), schemas),
                            1, entity=entity, ordinal=ordinal)
            payload[field] = [linked] if uselist else linked
            continue
        resolved = _resolve(props[field], schemas)
        if variant[0] in ("enum", "bool") and variant[1] == field:
            payload[field] = variant[2]
            continue
        # "Freshly created, in its initial state" has to mean it: a lifecycle
        # flag starts false. Sampling True would create, e.g., an
        # already-approved timesheet and read approve()'s correct refusal
        # as a defect.
        if variant[0] == "initial" and resolved.get("type") == "boolean":
            payload[field] = False
            continue
        if field in valid:
            payload[field] = valid[field]
            continue
        offset = 1
        if field in date_fields:
            index = date_fields.index(field)
            offset = 1 + (len(date_fields) - 1 - index if variant[0] == "dates" else index)
        payload[field] = _sample(field, resolved, offset, entity=entity,
                                 ordinal=ordinal, unique=field in unique_fields)
    own_text = (f"p{ordinal}-", f"probe-{ordinal}-")
    if variant == _OPTIONAL_TEXT and not any(str(value).startswith(own_text) for value in payload.values()):
        for field in props:
            resolved = _resolve(props[field], schemas)
            if (field not in payload and resolved.get("type") == "string" and not {"enum", "format"} & set(resolved)
                    and _relationship_for(field, relationships) is None):
                payload[field] = valid.get(field) or _sample(field, resolved, 1, entity=entity, ordinal=ordinal,
                                                             unique=field in unique_fields)
    return payload, unresolved


def _variants(schema: dict, schemas: dict):
    if os.environ.get(_SCREEN_DATA_ENV):
        yield _OPTIONAL_TEXT
    yield ("base",)
    props = schema.get("properties", {})
    if sum(_resolve(props.get(f, {}), schemas).get("format") in _DATE_FORMATS
           for f in schema.get("required", [])) > 1:
        yield ("dates",)
    for field in schema.get("required", []):
        resolved = _resolve(props.get(field, {}), schemas)
        for literal in resolved.get("enum", [])[1:]:
            yield ("enum", field, literal)
        if resolved.get("type") == "boolean":
            yield ("bool", field, False)


def _record(body, entity: str | None = None) -> tuple:
    """``(the entity record in a response, bare or one level down; its id)``, or ``(None, None)``."""
    for key in record_keys().get(entity, ("id",)) if entity else ("id",):
        for record in (body, *body.values()) if isinstance(body, dict) else ():
            if isinstance(record, dict) and isinstance(record.get(key), (int, str)):
                return record, record[key]
    return None, None


def _extract_id(body, entity: str | None = None):
    return _record(body, entity)[1]


# How the generated create routes (router.py.j2) refuse a required link that is missing.
_MISSING_LINK = re.compile(r'"detail":\s*"(?:At least \d+ [^"]+\(s\)|[^"]+ ID is) required"')


def _outcome(status, text: str = "") -> str:
    if not isinstance(status, int):
        return "crashed"
    if 200 <= status < 300:
        return "created"
    if status in (401, 403):
        return "unauthorized"
    if status == 422 and not _MISSING_LINK.search(text):
        return "invalid"      # our payload, not the app's rule
    if status >= 500:
        return "crashed"
    return "rejected"


_VERDICT_ORDER = ("created", "crashed", "rejected", "unauthorized", "invalid")


def _routes(app):
    """Every route of ``app`` with its full path. Newer FastAPI keeps an
    included router as one nested entry in ``app.routes``; older versions
    copied its routes in, so ``app.routes`` is already flat there."""
    routes = getattr(app, "routes", [])
    try:
        from fastapi.routing import iter_route_contexts
    except ImportError:
        return routes
    return iter_route_contexts(routes)


def _handler_site(app, path: str, entity: str, method: str = "POST") -> dict | None:
    """The function serving ``method path``, and inside it the line that
    constructs ``entity`` - the place the fix goes. ``also`` lists the other
    lines of that file constructing the entity (a bulk route, typically),
    which need the same change."""
    import inspect
    for route in _routes(app):
        if getattr(route, "path", None) != path or method not in (getattr(route, "methods", None) or ()):
            continue
        fn = inspect.unwrap(route.endpoint)
        try:
            file = inspect.getsourcefile(fn)
            lines, start = inspect.getsourcelines(fn)
        except (OSError, TypeError):
            return None
        if not file:
            return None
        construct = re.compile(r"\b" + re.escape(entity) + r"\(")
        offset = next((i for i, line in enumerate(lines) if construct.search(line)), 0)
        also: list[int] = []
        try:
            with open(file, encoding="utf-8") as fh:
                for number, line in enumerate(fh, 1):
                    if construct.search(line) and not start <= number < start + len(lines):
                        also.append(number)
        except OSError:
            pass
        return {
            "file": os.path.relpath(file, os.getcwd()).replace("\\", "/"),
            "function": fn.__name__,
            "line": start + offset,
            "also": also,
        }
    return None


class _Unknowable(Exception):
    """The tables behind a handler cannot be read."""


def _foreign(read):
    """``read()``, an attribute lookup on app code; whatever that code raises is ``_Unknowable``."""
    try:
        return read()
    except Exception as exc:  # a module ``__getattr__`` or a ``__wrapped__`` cycle may raise anything
        raise _Unknowable(f"{type(exc).__name__}: {exc}") from exc


def _tables_behind(app, path: str, orm: dict) -> list[str]:
    """The ORM classes the ``POST path`` handler instantiates, in its own code or in app
    functions it calls; a class it only reads (``db.query(User)``) creates nothing.
    Raises ``_Unknowable`` when the handler's code cannot be read."""
    import ast
    import inspect
    import textwrap
    import types

    root = os.getcwd()
    found: set = set()
    seen: set = set()

    def visit(fn) -> None:
        fn = _foreign(lambda: inspect.unwrap(fn))
        if not isinstance(fn, types.FunctionType) or fn.__code__ in seen:
            return
        seen.add(fn.__code__)
        if fn.__code__.co_filename.startswith("<"):
            return  # ``<frozen os>``, ``<string>``: no source file to read, so no app code to follow
        try:
            if os.path.commonpath([os.path.abspath(fn.__code__.co_filename), root]) != root:
                return  # a library function: the classes it builds are not the app's tables
        except ValueError:
            return  # another drive
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        except (OSError, TypeError, SyntaxError) as exc:
            raise _Unknowable(f"{type(exc).__name__}: {exc}") from exc
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name):  # ``NoteRow(...)``, ``helper(...)``
                name, value = node.func.id, fn.__globals__.get(node.func.id)
            elif isinstance(node.func, ast.Attribute):  # ``models.NoteRow(...)``, ``service.add(...)``
                name, base = node.func.attr, None
                if isinstance(node.func.value, ast.Name):
                    base = fn.__globals__.get(node.func.value.id)
                value = (_foreign(lambda: getattr(base, name, None))
                         if isinstance(base, types.ModuleType) else None)
            else:
                continue
            if name in orm:
                found.add(name)
            elif isinstance(value, types.FunctionType):
                visit(value)

    for route in _routes(app):
        if getattr(route, "path", None) == path and "POST" in (getattr(route, "methods", None) or ()):
            visit(route.endpoint)
    return sorted(found)


# ---------------------------------------------------------------------------
# Action/method endpoints: ``POST /<entity>/{id}/methods/<action>/``
#
# A create probe proves nothing about these - they carry the app's actual
# behaviour and a static stub-scan (action_inventory.py) only catches an
# empty/placeholder body, not a handler with real code that is wrong - e.g.
# one comparing a loaded enum column to `SomeEnum.LITERAL.value` (a raw
# string), which is never true in ANY state, so it refuses every call.
#
# A 4xx from one call is NOT evidence of a defect: refusing in the wrong
# state is the entire point of a guarded action. The only way to tell
# "refuses in every state" from "correctly refuses in THIS state" without a
# spec is to construct more than one state and see whether the same action
# ever succeeds anywhere. That is only possible for entities whose own
# create schema exposes the state-carrying field, and only names fields that
# read as the entity's own lifecycle ("status"/"state"/"stage"/"phase"): a
# required boolean like Bill.settled need not be what registerPayment's
# guard reads (it may read the *linked Booking's* status), so varying it
# would produce misleading evidence.
# Each action is probed against its OWN fresh batch of instances, never
# shared with another action, so one action's side effects can never taint
# another's evidence.
# ---------------------------------------------------------------------------

_ACTION_ROUTE_RE = re.compile(r"^/(?P<entity_seg>[^/{}]+)/\{[^/{}]+\}/methods/(?P<action>[^/{}]+)/?$")
_STATUS_FIELD_TOKENS = ("status", "state", "stage", "phase")
_MAX_STATE_LITERALS = 6      # literals sampled per status-like field
_MAX_ACTION_PROBE_REQUESTS = 300  # extra creates + action calls, combined
_MAX_COUNTED_ENTITIES = 16   # collections re-counted around one action call
_MAX_INERT_PER_ENTITY = 3
_MAX_STATE_VARIANTS = 5      # initial state + lifecycle literals, per aggregate
# A body that says the call did not do its job. ``success``/``ok``/``error``
# are the shapes LLM-authored handlers use; ``result: false`` is the
# deterministic scaffold's own, and is exactly what MethodButton.tsx reads as
# "the method declined to act" (``wasDeclined``). ``result: false`` alone is
# the weak one - a bool-returning query says the same thing honestly - so it
# never carries a blocker on its own.
_FAILURE_STATUS_WORDS = frozenset({
    "failed", "failure", "error", "errored", "rejected", "declined", "refused",
})


def _declared_failure(text: str) -> tuple[str, bool] | None:
    """``(marker, decisive)`` when the response admits it did not act."""
    try:
        body = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(body, dict):
        return None
    for key in ("success", "ok", "succeeded"):
        value = body.get(key)
        if value is False or (isinstance(value, str) and value.strip().lower() == "false"):
            return f"{key}=false", True
    status = body.get("status")
    if isinstance(status, str) and status.strip().lower() in _FAILURE_STATUS_WORDS:
        return f"status={status.strip()}", True
    if body.get("error"):
        return "error", True
    result = body.get("result")
    if result is False or (isinstance(result, str) and result.strip().lower() == "false"):
        return "result=false", False
    return None


def _read_routes(spec: dict, creates: dict) -> dict:
    """entity -> the ``GET /<entity>/{id}/`` route that reads one back."""
    found: dict = {}
    for entity, (path, _schema) in creates.items():
        pattern = re.compile(r"^" + re.escape(path.rstrip("/")) + r"/\{[^/{}]+\}/?$")
        for candidate, ops in spec.get("paths", {}).items():
            if "get" in ops and pattern.match(candidate):
                found[entity] = candidate
                break
    return found


async def _read_back(app, client, spec: dict, schemas: dict, auth: dict, session: dict, entity: str,
                     create_path: str, item_route: str | None, record_id) -> list[dict]:
    """GET the record the probe just created through the collection route OpenAPI declares
    on its create path and through its item route. Returned: a read that answered 5xx, with
    its fix site, and the item read when it did not answer 2xx and the collection did not
    list the record either. A read refused 401/403 is retried signed in, as a refused create is;
    one still refused that is no finding is returned as ``silent``: what it hides is not known."""
    routes = []
    if "{" not in create_path and "get" in (spec.get("paths", {}).get(create_path) or {}):
        routes.append((create_path, False))
    if item_route and item_route.count("{") == 1:
        routes.append((item_route, True))
    unexpected, listed = [], False
    for route, item in routes:
        url = item_url(route, record_id)

        async def get(url=url):
            try:
                response = await client.get(url)
                return response, response.status_code, response.text or ""
            except Exception as exc:  # the app raised: a server would answer 500
                return None, "EXC", f"{type(exc).__name__}: {exc}"

        response, status, text = await get()
        response, status, text = await _sign_in(
            client, spec, schemas, auth, session, f"GET {route}", status, get) or (response, status, text)
        crashed = not isinstance(status, int) or status >= 500
        answered = not crashed and 200 <= status < 300
        if not item and answered:
            listed = _lists_record(response, record_id, entity)
        if crashed or (item and not answered and not listed):
            read = {"route": route, "status": status, "body": text[:_BODY_CHARS]}
            if crashed:
                read["site"] = _handler_site(app, route, entity, method="GET")
            unexpected.append(read)
        elif status in (401, 403):
            unexpected.append({"route": route, "status": status, "silent": True})
    return unexpected


async def _write_back(app, client, spec: dict, entity: str, item_route: str | None, create_fresh) -> list[dict]:
    """Update a new ``entity`` record with the body that created it, then delete it. Returned: a write that
    answered 5xx, with its fix site. A refusal may be the app's rule and is no finding; one for want of
    a login is returned as ``silent``, like a read's."""
    if not item_route or item_route.count("{") != 1:
        return []
    methods = [method for method in ("PUT", "DELETE") if method.lower() in spec["paths"][item_route]]
    fresh = await create_fresh(entity) if methods else None
    if fresh is None:
        return []
    failed = []
    for method in methods:
        try:
            response = await client.request(method, item_url(item_route, fresh[0]),
                                            json=fresh[1] if method == "PUT" else None)
            status, text = response.status_code, response.text or ""
        except Exception as exc:  # the app raised: a server would answer 500
            status, text = "EXC", f"{type(exc).__name__}: {exc}"
        write = {"method": method, "route": item_route, "status": status}
        if not isinstance(status, int) or status >= 500:
            failed.append({**write, "body": text[:_BODY_CHARS],
                           "site": _handler_site(app, item_route, entity, method=method)})
        elif status in (401, 403):
            failed.append({**write, "silent": True})
    return failed


def _lists_record(response, record_id, entity: str | None = None) -> bool:
    """Whether a collection answer (a list, or an object holding one) has the record ``record_id``."""
    try:
        body = response.json()
    except ValueError:
        return False
    rows = (body if isinstance(body, list) else
            [row for value in body.values() if isinstance(value, list) for row in value] if isinstance(body, dict)
            else [])
    return any(str(_extract_id(row, entity)) == str(record_id) for row in rows)


def _count_routes(spec: dict, creates: dict) -> dict:
    """entity -> its ``/count/`` route. An action that creates a row elsewhere
    (``produceBill``) leaves its own entity untouched; without this the probe
    would read that correct action as having done nothing."""
    found: dict = {}
    for entity, (path, _schema) in sorted(creates.items()):
        candidate = path.rstrip("/") + "/count/"
        if "get" in (spec.get("paths", {}).get(candidate) or {}):
            found[entity] = candidate
    return dict(itertools.islice(found.items(), _MAX_COUNTED_ENTITIES))


def _effect(before, after) -> bool | None:
    """Did the call change anything the probe can see? None = cannot tell."""
    if not before or not after:
        return None
    known = False
    if before.get("entity") is not None and after.get("entity") is not None:
        known = True
        if before["entity"] != after["entity"]:
            return True
    if before.get("counts") and after.get("counts"):
        known = True
        if before["counts"] != after["counts"]:
            return True
    return False if known else None


def _status_like_fields(schema: dict, schemas: dict) -> list[tuple[str, list]]:
    """Required enum fields named like the entity's own lifecycle state."""
    found = []
    props = schema.get("properties", {})
    for field in schema.get("required", []):
        if not any(token in field.lower() for token in _STATUS_FIELD_TOKENS):
            continue
        literals = _resolve(props.get(field, {}), schemas).get("enum") or []
        if len(literals) >= 2:
            found.append((field, literals[:_MAX_STATE_LITERALS]))
    return found


def _action_routes(spec: dict, creates: dict) -> dict:
    """entity -> [(action, route)], matching each route's leading path
    segment to the ``creates`` entity that owns it. Only plain
    ``/<entity>/{id}/methods/<action>/`` POST routes are handled; anything
    else is left to the static action inventory."""
    segment_to_entity = {}
    for entity, (path, _schema) in creates.items():
        segment_to_entity.setdefault(path.strip("/").split("/", 1)[0].lower(), entity)
    found: dict = {}
    for path, ops in spec.get("paths", {}).items():
        if "post" not in ops:
            continue
        match = _ACTION_ROUTE_RE.match(path)
        if not match:
            continue
        entity = segment_to_entity.get(match.group("entity_seg").lower())
        if entity is not None:
            found.setdefault(entity, []).append((match.group("action"), path))
    return found


def _action_handler_site(app, path: str) -> dict | None:
    """File/function/line of the POST handler serving ``path``."""
    import inspect
    for route in _routes(app):
        if getattr(route, "path", None) != path or "POST" not in (getattr(route, "methods", None) or ()):
            continue
        fn = inspect.unwrap(route.endpoint)
        try:
            file = inspect.getsourcefile(fn)
            _, start = inspect.getsourcelines(fn)
        except (OSError, TypeError):
            return None
        if not file:
            return None
        return {"file": os.path.relpath(file, os.getcwd()).replace("\\", "/"),
                "function": fn.__name__, "line": start}
    return None


async def _create_instance(request, schema, schemas, orm, subclasses, unique_fields,
                           entity, path, ids, variant, ordinal, label):
    """One fresh instance of ``entity``; ``(id or None, ordinal)``."""
    ordinal += 1
    payload, unresolved = _build_payload(
        schema, schemas, orm.get(entity, {}), ids, subclasses, variant,
        entity=entity, ordinal=ordinal,
        unique_fields=unique_fields.get(entity, frozenset()))
    if unresolved:
        return None, ordinal
    response, attempt = await request(path, payload, label)
    if attempt["outcome"] != "created":
        return None, ordinal
    try:
        return _extract_id(response.json(), entity), ordinal
    except Exception:
        return None, ordinal


async def _probe_rules(request, read_state, spec, schemas, orm, subclasses, unique_fields, creates,
                       created_variants, ids, ordinal, rules) -> tuple[list, int]:
    """Send each invariant's violating create (``invariant_rules.rule_cases``); ``(entries, ordinal)``.

    The request is built like the create the app accepted for that class, with only the rule's
    attributes changed; a rule of a class with no create route of its own (an abstract parent)
    is sent to each subclass that has one, whose Create schema inherits the validator. Verdicts: ``refused`` (non-2xx, the count unchanged, and the same create
    without the violation succeeds), ``accepted``,
    ``stored`` (refused, yet the count grew), ``crashed`` (a 5xx where the same create without the
    violation succeeds) or ``untested`` with a ``reason``. Stops sending after
    ``_RULE_CHECK_SECONDS``.
    """
    import time

    started = time.monotonic()
    entries: list = []
    sends = []
    for case in rules:
        entity = case.get("entity")
        inherited = [] if entity in creates else [name for name in subclasses.get(entity, []) if name in creates]
        sends.extend((case, target) for target in inherited or [entity])
    for case, target in sends:
        entity = case.get("entity")
        path, schema_name = creates.get(target, (None, None))
        entry = {key: case.get(key) for key in ("entity", "constraint", "expression", "values")}
        entry["path"] = path
        values = case.get("values")
        if case.get("reason"):
            reason = case["reason"]
        elif path is None:
            reason = f"the probe found no create route for {entity}"
        elif target not in created_variants:
            reason = f"the probe could not create a {target}, so it had no accepted request to break the rule in"
        elif not set(values) <= set(schemas[schema_name].get("properties", {})):
            reason = f"the create body {schema_name} has no field {', '.join(sorted(set(values)))}"
        elif time.monotonic() - started > _RULE_CHECK_SECONDS:
            reason = f"the rule check stops sending requests after {_RULE_CHECK_SECONDS} s"
        else:
            reason = None
        if reason:
            entries.append({**entry, "verdict": "untested", "reason": reason})
            continue
        ordinal += 1
        payload, _ = _build_payload(
            schemas[schema_name], schemas, orm.get(target, {}), ids, subclasses, created_variants[target],
            entity=target, ordinal=ordinal, unique_fields=unique_fields.get(target, frozenset()))
        payload.update(values)
        count_route = path.rstrip("/") + "/count/"
        counted = {entity: count_route} if "get" in (spec.get("paths", {}).get(count_route) or {}) else {}
        before = (await read_state(None, None, counted))["counts"].get(entity)
        _, attempt = await request(path, payload, ("rule", case.get("constraint")))
        after = (await read_state(None, None, counted))["counts"].get(entity)
        entry.update(status=attempt["status"], body=attempt["body"], payload=payload)
        if attempt["outcome"] == "created":
            entry["verdict"] = "accepted"
        elif before is not None and after is not None and before != after:
            entry["verdict"] = "stored"
        elif attempt["outcome"] == "unauthorized":
            entry.update(verdict="untested", reason=f"the app refused the probe's credentials ({attempt['status']})")
        else:
            # A refusal or a crash shows something only if the same create without the violation
            # succeeds: an overlap or duplicate check refuses both.
            ordinal += 1
            control, _ = _build_payload(
                schemas[schema_name], schemas, orm.get(target, {}), ids, subclasses, created_variants[target],
                entity=target, ordinal=ordinal, unique_fields=unique_fields.get(target, frozenset()))
            _, control_attempt = await request(path, control, ("rule control", case.get("constraint")))
            if control_attempt["outcome"] != "created":
                entry.update(verdict="untested", reason=(
                    f"the request that breaks it was refused ({attempt['status']}), and so was the same "
                    f"request without the violation ({control_attempt['status']})"))
            else:
                entry["verdict"] = "crashed" if attempt["outcome"] == "crashed" else "refused"
        entries.append(entry)
    return entries, ordinal


def _action_body(arguments: list, ids: dict, subclasses: dict, entity: str, ordinal: int) -> tuple[dict, bool]:
    """``(body, whether every argument got a value)`` for a call of a modelled action."""
    params: dict = {}
    for argument in arguments:
        target = argument.get("entity")
        if target:
            value = next((ids[name] for name in (target, *subclasses.get(target, ())) if ids.get(name) is not None), None)
        else:
            schema = argument.get("schema")
            value = schema and _sample(argument["name"], schema, 1, entity=entity, ordinal=ordinal)
        if value is not None:
            params[argument["name"]] = value
    return ({"params": params} if params else {}), len(params) == len(arguments)


async def _probe_actions(app, spec, request, read_state, schemas, orm, subclasses,
                         unique_fields, creates, entities, ids, ordinal,
                         model_actions) -> tuple[list, list, int]:
    """Drive the workflow, not just the creates.

    Two passes, both on instances created for this action alone so one
    action's side effects can never taint another's evidence:

    A. the aggregate's own first move - create it, read it, call the action
       with a value for each parameter the model requires (``{}`` for none),
       read it again.
       An action that reports a refusal and changes nothing did not run.
    B. the state sweep - vary a status-like create field
       and see whether the action ever succeeds in ANY state it can build.
    """
    reports: list = []
    calls: list = []
    budget = [_MAX_ACTION_PROBE_REQUESTS]

    def spend() -> bool:
        budget[0] -= 1
        return budget[0] >= 0

    read_routes = _read_routes(spec, creates)
    count_routes = _count_routes(spec, creates)

    for entity, actions in _action_routes(spec, creates).items():
        if entities.get(entity, {}).get("verdict") != "created":
            continue  # the create probe already reports this entity, if broken
        path, schema_name = creates[entity]
        schema = schemas[schema_name]
        declared = {a.get("name"): a for a in model_actions.get(entity) or []}
        read_route = read_routes.get(entity)

        # ---------------------------------------------------- pass A: first move
        #
        # "Initial state" is a guess, and a wrong guess invents a defect. The
        # enum literal the create schema lists first is not necessarily the
        # lifecycle's start (a SessionStatus may sort CANCELLED before
        # SCHEDULED, and cancel() then refuses correctly). So where the
        # entity's own create schema can
        # select a lifecycle state, every literal is tried before concluding
        # that nothing moves - and only for an aggregate that would otherwise
        # be reported, so a healthy app pays for one pass.
        state_variants: list[tuple] = [("initial",)]
        for field, literals in _status_like_fields(schema, schemas):
            state_variants += [("enum", field, literal) for literal in literals]
        state_variants = state_variants[:_MAX_STATE_VARIANTS]

        fresh: list[dict] = []
        crashed_actions: set = set()
        moved = False
        for index, state in enumerate(state_variants):
            observed: list[dict] = []
            for action, route in actions:
                if not spend():
                    break
                new_id, ordinal = await _create_instance(
                    request, schema, schemas, orm, subclasses, unique_fields,
                    entity, path, ids, state, ordinal, ("action-fresh", entity, action))
                if new_id is None:
                    continue
                before = await read_state(read_route, new_id, count_routes)
                if not spend():
                    break
                call_path = item_url(route, new_id)
                body, complete = _action_body(
                    (declared.get(action) or {}).get("arguments") or [], ids, subclasses, entity, ordinal)
                _, attempt = await request(call_path, body, ("action-fresh-call", action))
                if attempt.get("status") == 501:
                    if index == 0:
                        calls.append({"entity": entity, "action": action, "route": route,
                                      "verdict": "stub", "status": attempt.get("status")})
                    continue
                after = await read_state(read_route, new_id, count_routes)
                changed = _effect(before, after)
                marker = _declared_failure(attempt.get("body") or "")
                parameters = (declared.get(action) or {}).get("parameters")
                call = {
                    "entity": entity, "action": action, "route": route,
                    "status": attempt.get("status"), "outcome": attempt["outcome"],
                    "body": attempt.get("body"), "changed": changed,
                    "marker": marker[0] if marker else None,
                    "decisive": bool(marker and marker[1]),
                    # None where the serializer did not state the list at all.
                    "zero_param": None if parameters is None else not parameters,
                    # Without a value for every argument a crash says nothing about the action.
                    "verdict": ("crashed" if complete else "unknown") if attempt["outcome"] == "crashed"
                               else "effective" if changed is True and attempt["outcome"] == "created"
                               else "refused" if attempt["outcome"] not in ("created",)
                               else "inert" if changed is False else "unknown",
                }
                observed.append(call)
                if index == 0:
                    fresh.append(call)
                    calls.append(call)
                if call["verdict"] == "crashed" and action not in crashed_actions:
                    crashed_actions.add(action)
                    reports.append({
                        "route": route, "action": action, "entity": entity, "verdict": "crashed",
                        "state": "freshly created", "attempt": attempt,
                        "site": _action_handler_site(app, route),
                    })
            # One action that moves the aggregate is its first transition; the
            # rest may then be refusing correctly.
            if any(c["changed"] is True and c["outcome"] == "created" for c in observed):
                moved = True
                break
            if index == 0 and not any(c["outcome"] == "created" and c["changed"] is False
                                      and c["marker"] for c in fresh):
                break  # nothing to report anyway; do not pay for the sweep

        if not moved:
            inert = [c for c in fresh if c["outcome"] == "created"
                     and c["changed"] is False and c["marker"]]
            decisive = [c for c in inert if c["decisive"] and c["zero_param"]]
            decisive_ids = {id(c) for c in decisive}
            siblings = sorted({c["action"] for c in fresh})
            for call in (decisive or inert)[:_MAX_INERT_PER_ENTITY]:
                reports.append({
                    "route": call["route"], "action": call["action"], "entity": entity,
                    "verdict": "inert" if id(call) in decisive_ids else "inert unverified",
                    "call": call, "siblings": siblings, "zero_param": call["zero_param"],
                    "site": _action_handler_site(app, call["route"]),
                })

        # ---------------------------------------------------- pass B: state sweep
        status_fields = _status_like_fields(schema, schemas)
        if not status_fields:
            continue  # no own-field lever to vary state; stay silent
        for action, route in actions:
            if not spend():
                break
            if action in crashed_actions:
                continue  # pass A already watched this handler raise
            body, complete = _action_body(
                (declared.get(action) or {}).get("arguments") or [], ids, subclasses, entity, ordinal)
            if not complete:
                continue
            samples: list[tuple[str, object]] = []
            for field, literals in status_fields:
                for literal in literals:
                    if not spend():
                        break
                    new_id, ordinal = await _create_instance(
                        request, schema, schemas, orm, subclasses, unique_fields,
                        entity, path, ids, ("enum", field, literal), ordinal,
                        ("action-state", field, literal))
                    if new_id is not None:
                        samples.append((f"{field}={literal}", new_id))
            if not samples:
                continue
            call_path_template = route
            attempts: list = []
            crashed = None
            stub = False
            for label, sample_id in samples:
                if not spend():
                    break
                call_path = item_url(call_path_template, sample_id)
                _, attempt = await request(call_path, body or {"params": {}}, ("action-call", action, label))
                if attempt.get("status") == 501:
                    # The deterministic scaffold's own "no body in the model" marker
                    # (router_methods.py.j2) - action_inventory.py's static scan
                    # already reports this precisely. Reporting it again here as a
                    # "server failure" would be redundant and mislabel an honest stub.
                    stub = True
                    break
                attempts.append((label, attempt))
                if crashed is None and attempt["outcome"] == "crashed":
                    crashed = (label, attempt)
            if stub:
                continue
            if crashed is not None:
                reports.append({
                    "route": route, "action": action, "entity": entity, "verdict": "crashed",
                    "state": crashed[0], "attempt": crashed[1],
                    "site": _action_handler_site(app, route),
                })
            elif len(attempts) >= 2 and not any(a["outcome"] == "created" for _, a in attempts):
                reports.append({
                    "route": route, "action": action, "entity": entity, "verdict": "unverified",
                    "states": [label for label, _ in attempts],
                    "statuses": [a.get("status") for _, a in attempts],
                    "site": _action_handler_site(app, route),
                })
    return reports, calls, ordinal


# ---------------------------------------------------------------------------
# Logging in: only through the app's own routes, as any visitor could
# ---------------------------------------------------------------------------

_REGISTER_PATH = re.compile(r"/(register|signup|sign-up|sign_up)/?$", re.I)
_LOGIN_PATH = re.compile(r"/(login|signin|sign-in|sign_in|token)/?$", re.I)
_TOKEN_KEYS = ("access_token", "accessToken", "token", "jwt", "id_token")
# Whole words of a field name (adjacent pairs joined: ``isSuperUser``, ``account_type``).
_PRIVILEGE_WORDS = frozenset({"role", "admin", "administrator", "superuser", "staff", "permission", "scope",
                              "privilege", "manager", "owner", "moderator", "accounttype", "usertype"})
# A required box every visitor must tick to register (terms, consent, age) grants nothing, so the
# probe ticks one whose every word is listed below and whose name reads as a consent: it names a
# consent document ("terms", "userAgreement"), an acceptance of a subject ("privacy_policy_accepted",
# "marketing_opt_in"), a document and its qualifier ("privacy_policy"), "newsletter", "remember me"
# or an age ("is_adult", "over 18", "18 or older"). Any other boolean is a choice.
_CONSENT_DOCUMENTS = frozenset({"terms", "tos", "eula", "consent", "agreement", "privacy", "gdpr", "cookie",
                                "cookies", "legal"})
_CONSENT_ITSELF = frozenset({"terms", "tos", "eula", "consent", "agreement"})
_CONSENT_SUBJECTS = _CONSENT_DOCUMENTS | {"newsletter", "marketing", "age", "adult"}
_CONSENT_QUALIFIERS = frozenset({"policy", "conditions", "service", "use"})
_ACCEPT_WORDS = frozenset({"accept", "accepted", "accepts", "agree", "agreed", "agrees", "acknowledge",
                           "acknowledged", "confirm", "confirmed", "confirmation", "given", "opt", "read"})
_CONSENT_FILLERS = frozenset({"is", "has", "i", "have", "to", "the", "of", "and", "in", "me", "user", "signup",
                              "data", "processing", "over", "or", "older", "remember"})
_BARE_CONSENT = (["newsletter"], ["remember", "me"], ["adult"])
_AGE_RE = re.compile(r"\bover \d+\b|\b\d+ or older\b")
# A required number naming a rank picks the account's standing, like a reference to another record;
# so does one whose last word is a group or an access grant ("user_group", "access_rights").
_RANK_WORDS = frozenset({"level", "tier", "rank", "grade", "clearance", "plan"})
_GRANT_WORDS = frozenset({"group", "access", "authority", "rights"})
_PROBE_USERNAME = "probe_auth_user"
_PROBE_EMAIL = "probe.auth.user@example.com"
_PROBE_PASSWORD = "Probe-Passw0rd-2817"
# What BESSER's accounts ask for with the first account; the backend that is probed is started with this one.
_SETUP_CODE = "probe-setup-code"
# The account-write step's second account: registered after the probe's own, so never the first.
_MEMBER_IDENTITY = ("probe_member_user", "probe.member.user@example.com")


def _auth_routes(spec: dict) -> dict:
    """Unsecured, untemplated POST register/login routes; an OAuth2 ``tokenUrl`` wins for login."""
    found: dict = {}
    for path, ops in spec.get("paths", {}).items():
        op = ops.get("post")
        if not op or op.get("security") or "{" in path:
            continue
        if _REGISTER_PATH.search(path):
            found.setdefault("register", (path, op))
        elif _LOGIN_PATH.search(path):
            found.setdefault("login", (path, op))
    for scheme in (spec.get("components", {}).get("securitySchemes") or {}).values():
        token_url = ((scheme.get("flows") or {}).get("password") or {}).get("tokenUrl")
        op = (spec.get("paths", {}).get("/" + str(token_url or "").lstrip("/")) or {}).get("post")
        if token_url and op:
            found["login"] = ("/" + token_url.lstrip("/"), op)
    return found


def _account_entities(app, spec: dict, schemas: dict, orm: dict, models) -> list[str]:
    """The entities the app's register route creates that have a column the login route asks for:
    the account's own, not a wish list registering starts beside it."""
    from sqlalchemy import inspect as sa_inspect

    routes = _auth_routes(spec)
    if not {"register", "login"} <= routes.keys():
        return []
    asked = {field for field in _body_schema(routes["login"][1], schemas)[1].get("properties", {})
             if "password" not in field.lower()}
    try:
        return [name for name in _tables_behind(app, routes["register"][0], orm)
                if asked & set(sa_inspect(getattr(models, name)).column_attrs.keys())]
    except _Unknowable:
        return []


def _body_schema(op: dict, schemas: dict) -> tuple[str | None, dict]:
    """``(httpx body keyword, resolved body schema)``, or ``(None, {})`` without a JSON or form body."""
    content = (op.get("requestBody") or {}).get("content") or {}
    if "application/json" in content:
        kind, media = "json", content["application/json"]
    elif "application/x-www-form-urlencoded" in content or "multipart/form-data" in content:
        kind = "data"
        media = content.get("application/x-www-form-urlencoded") or content["multipart/form-data"]
    else:
        return None, {}
    return kind, _resolve(media.get("schema") or {}, schemas)


def _is_consent(tokens: list[str]) -> bool:
    """Whether a boolean's name words state consent, an age or "remember me" and nothing else."""
    known = _CONSENT_SUBJECTS | _CONSENT_QUALIFIERS | _ACCEPT_WORDS | _CONSENT_FILLERS
    if not all(t in known or t.isdigit() for t in tokens):
        return False
    documents = [k for k, t in enumerate(tokens) if t in _CONSENT_DOCUMENTS]
    if not documents and any(t in _CONSENT_QUALIFIERS for t in tokens):
        return False  # "has_policy", "service_policy": a qualifier of no document
    return (any(t in _CONSENT_ITSELF for t in tokens)
            or (any(t in _ACCEPT_WORDS for t in tokens) and any(t in _CONSENT_SUBJECTS for t in tokens))
            or any(tokens[k + 1:k + 2] in (["policy"], ["conditions"]) for k in documents)
            or [t for t in tokens if t not in ("is", "has")] in _BARE_CONSENT
            or bool(_AGE_RE.search(" ".join(tokens))))


def _choice(field: str, schema: dict) -> str | None:
    """Why a value for ``field`` would choose what kind of account the probe gets, or None.

    Only plain text or numbers under a name that is no privilege, reference or
    rank, and consent boxes, are free input; another boolean, an enum/Literal,
    an object/array or a privilege-named field is a choice.
    """
    tokens = _name_tokens(field)
    words = {*tokens, *(a + b for a, b in zip(tokens, tokens[1:]))}
    words |= {word[:-1] for word in words if word.endswith("s")}
    if words & _PRIVILEGE_WORDS:
        return "a privilege-named field"
    if "enum" in schema or "const" in schema:
        return "one of fixed values"
    if schema.get("type") == "boolean" and _is_consent(tokens):
        return None
    if schema.get("type") in ("integer", "number") and (
            (len(tokens) > 1 and tokens[-1] == "id") or words & _RANK_WORDS or _GRANT_WORDS.intersection(tokens[-1:])):
        return "a reference to another record or a rank"
    if schema.get("type") not in ("string", "integer", "number"):
        return f"a {schema.get('type') or 'untyped'} value"
    return None


def _credential_body(op: dict, schemas: dict,
                     identity: tuple[str, str] = (_PROBE_USERNAME, _PROBE_EMAIL)) -> tuple[str | None, object]:
    """``(httpx body keyword, body)`` for a register/login route, or ``(None, why)``.

    ``identity`` is the ``(username, email)`` the account is registered under.
    """
    username, email = identity
    kind, schema = _body_schema(op, schemas)
    if kind is None:
        return None, "no JSON or form request body"
    body: dict = {}
    for field, raw in schema.get("properties", {}).items():
        resolved, low = _resolve(raw, schemas), field.lower()
        choice = _choice(field, resolved)
        if choice:
            if field in schema.get("required", []):
                return None, f"it requires `{field}` ({choice}), a choice the probe does not make for its account"
        elif "password" in low:
            body[field] = _PROBE_PASSWORD
        elif low == "setup_code":
            body[field] = _SETUP_CODE
        elif "email" in low or resolved.get("format") == "email":
            body[field] = email
        elif low in ("username", "user_name", "login", "name"):
            body[field] = username
        elif field in schema.get("required", []):
            # A birth date lies about 33 years back; any other date tomorrow.
            past = "birth" in low or "dob" in _name_tokens(field)
            body[field] = _sample(field, resolved, -12_000 if past else 1, entity="probeauth")
    return kind, body


def _find_token(body) -> str | None:
    for value in (body, *(body.values() if isinstance(body, dict) else ())):
        if isinstance(value, dict):
            token = next((value[k] for k in _TOKEN_KEYS if isinstance(value.get(k), str) and value[k]), None)
            if token:
                return token
    return None


async def _discovered_login(client, spec: dict, schemas: dict,
                            identity: tuple[str, str] = (_PROBE_USERNAME, _PROBE_EMAIL)
                            ) -> tuple[dict | None, str, str]:
    """Register (when offered) and log in a probe account; ``(headers, error, identity)``.

    Empty headers mean a session cookie, which the client's jar carries. A
    failed registration still tries the login route.
    """
    routes = _auth_routes(spec)
    if not routes:
        return None, "the OpenAPI document lists no unsecured register or login route", ""
    token, errors, done = None, [], set()
    for step in ("register", "login"):
        if step not in routes:
            continue
        path, op = routes[step]
        kind, body = _credential_body(op, schemas, identity)
        if kind is None:
            errors.append(f"POST {path}: {body}")
            continue
        response = await client.post(path, **{kind: body})
        if not 200 <= response.status_code < 300:
            errors.append(f"POST {path} answered {response.status_code}: {response.text[:120]}")
            continue
        done.add(step)
        try:
            token = _find_token(response.json()) or token
        except ValueError:
            pass
    if ("login" if "login" in routes else "register") not in done:
        return None, "; ".join(errors), ""
    identity = ("a new account the probe registered" if "register" in done
                else "the probe's own credentials, without registering")
    return ({"Authorization": f"Bearer {token}"} if token else {}), "", identity


async def _log_in(client, spec: dict, schemas: dict, retry, session: dict) -> tuple[dict, tuple | None]:
    """Log ``client`` in after ``retry``'s request was refused 401/403.

    A login counts only if that request then gets past the wall; the retried
    result is returned with the record. A login the route still refused is kept in
    ``session`` for the later requests (``_sign_in``). Never raises.
    """
    try:
        headers, error, identity = await _discovered_login(client, spec, schemas)
        if headers is not None:
            record = {"source": "its register/login routes", "identity": identity,
                      "credential": sorted(headers) or "session cookie"}
            session.update(headers=headers, cookies=dict(client.cookies), record=record)
            client.headers.update(headers)
            retried = await retry()
            if retried[1] not in (401, 403):
                return record, retried
            session["known"] = await _answers_the_account(client, session, retry, retried)
            # 403 to a request that carried the account's credential: the route needs a
            # privilege or a step (such as a CSRF token) the probe does not take.
            refused = retried[1] == 403 and bool(headers or len(client.cookies))
            for name in headers:
                client.headers.pop(name, None)
            error = (f"{identity} was refused 403 ({retried[2][:120]}), so the route needs a privilege "
                     "or a step, such as a CSRF token, the probe does not take" if refused else
                     f"the refused request still answered {retried[1]} after logging in ({retried[2][:120]})")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:160]
    client.cookies.clear()
    return {"error": f"its register/login routes: {error}"[:400]}, None


async def _sign_in(client, spec: dict, schemas: dict, auth: dict, session: dict, request: str, status,
                   retry) -> tuple | None:
    """``retry``'s result as a signed-in caller after ``request`` answered ``status``, or None
    when that is no 401/403, the caller was signed in already, or is refused as well.

    The first refusal registers and logs in. A route that refuses that account too says
    nothing of the other routes, so each later refusal tries the same login again.
    """
    if status not in (401, 403) or auth.get("source"):
        return None
    if not auth:
        # Kept apart from the create's result: evidence that auth is enforced.
        auth.update(refused=request, anonymous_status=status)
        record, retried = await _log_in(client, spec, schemas, retry, session)
        auth.update(record)
        return retried
    if not session:
        return None
    client.headers.update(session["headers"])
    client.cookies.update(session["cookies"])
    retried = await retry()
    if retried[1] not in (401, 403):
        auth.pop("error", None)
        auth.update(session["record"])
        return retried
    session["known"] = session["known"] or await _answers_the_account(client, session, retry, retried)
    for name in session["headers"]:
        client.headers.pop(name, None)
    client.cookies.clear()
    return None


async def _answers_the_account(client, session: dict, retry, refused: tuple) -> bool:
    """Whether the refusal ``refused`` of the logged-in account differs from the one its altered
    credential gets: else the app does not know the account, whatever its login answered."""
    def worded(answer: tuple) -> tuple:
        return answer[1], re.sub(r"[0-9a-fA-F-]{8,}|\d+", "#", answer[2])

    def altered(credential: str) -> str:  # still of the form the app issues: only its end differs
        return credential[:-6] + "".join("A" if sign != "A" else "B" for sign in credential[-6:])

    client.headers.update({name: altered(value) for name, value in session["headers"].items()})
    client.cookies.clear()
    client.cookies.update({name: altered(value) for name, value in session["cookies"].items()})
    return worded(await retry()) != worded(refused)


def _own_record_id(entity):
    """The key of the ``entity`` row that holds the value the probe's account logs in by, or None.

    Read from the probe's own database: the app may list its accounts to nobody."""
    from sqlalchemy import Enum, String, or_, select
    from sqlalchemy import inspect as sa_inspect
    from sqlalchemy.engine import Engine
    from sqlalchemy.orm import Session

    mapper = sa_inspect(entity)
    texts = [getattr(entity, attr.key) for attr in mapper.column_attrs
             if isinstance(attr.columns[0].type, String) and not isinstance(attr.columns[0].type, Enum)]
    # ``type``, not ``isinstance``: a lazy proxy in some module would run on being asked.
    engines = {id(value): value for module in list(sys.modules.values())
               for value in list(getattr(module, "__dict__", {}).values()) if issubclass(type(value), Engine)}
    for engine in engines.values() if texts else ():
        try:
            with Session(engine) as database:
                row = database.scalars(select(entity).where(
                    or_(*(text.in_((_PROBE_USERNAME, _PROBE_EMAIL)) for text in texts)))).first()
                if row is not None:
                    return mapper.primary_key_from_instance(row)[0]
        except Exception:
            continue  # another database of the app, without this table
    return None


_ACCOUNT_WRITE_METHODS = ("put", "patch", "delete")
_CREDENTIAL_WORDS = frozenset({"password", "passwd", "passphrase", "hash", "secret"})
_CHANGED_PASSWORD = "Probe-Changed-Passw0rd-2817"


def _sensitive_value(field: str, schema: dict, current) -> object | None:
    """A new value for a credential or privilege field, or None when the probe would only guess."""
    if _CREDENTIAL_WORDS.intersection(_name_tokens(field)):
        return _CHANGED_PASSWORD if schema.get("type", "string") == "string" else None
    if _choice(field, schema) != "a privilege-named field":
        return None
    literals = [v for v in schema.get("enum") or [] if v != current]
    if literals:
        return next((v for v in literals if "admin" in str(v).lower()), literals[-1])
    if schema.get("type") == "boolean":
        return current is not True
    if schema.get("type") == "string":
        return "admin" if current != "admin" else "administrator"
    return None


def _field_in(body, field: str):
    """``field`` in a response record, at the top or in its one wrapper; ``_MISSING_FIELD`` if absent."""
    for record in (body, *(body.values() if isinstance(body, dict) else ())):
        if isinstance(record, dict) and field in record:
            return record[field]
    return _MISSING_FIELD


_MISSING_FIELD = object()


async def _logs_in_as(client, op: dict, schemas: dict, payload: dict, password: str) -> bool:
    """Whether the login route accepts ``payload``'s identity with ``password``."""
    kind, schema = _body_schema(op, schemas)
    if kind is None:
        return False
    body: dict = {}
    for field in schema.get("properties", {}):
        if "password" in field.lower():
            body[field] = password
        elif field in payload:
            body[field] = payload[field]
        elif field in schema.get("required", []):
            return False
    client.cookies.clear()
    response = await client.post(op["_path"], **{kind: body})
    client.cookies.clear()  # the session must not make later requests of ``client`` logged in
    return 200 <= response.status_code < 300


async def _open_account_writes(app, spec: dict, schemas: dict, orm: dict, creates: dict, create_fresh,
                               read_back, anonymous, member, probe_registered: bool) -> tuple[list[dict], str]:
    """Writes to account records that the app's own login does not stop; ``(found, not_checked)``.

    Asked only of an app with its own register and login routes; the account table is what
    register instantiates, and its routes are those under its generic create path. Each write
    gets a fresh record, created as the probe:

    - ``routes``: PUT/PATCH/DELETE that answer 2xx to a request with no credentials;
    - ``fields``: a credential or privilege field (password, role, is_admin) that ``member``, a
      second account registered after the probe's own, changed on that other record: shown by a
      read of the record for a privilege, by logging in as the record with the new password for a
      credential.

    A guard's own 422 (a missing header) is not a write that got through. A POST is never listed:
    an open create is how a visitor signs up. ``not_checked`` says why the logged-in writes were
    not asked, when the second account could not log in.
    """
    routes = _auth_routes(spec)
    if not {"register", "login"} <= routes.keys():
        return [], ""
    try:
        accounts = _tables_behind(app, routes["register"][0], orm)
    except _Unknowable:
        return [], ""
    member_state: list[str] = []  # "" once logged in, else why not; tried once, on the first refusal

    async def member_logged_in() -> bool:
        if not member_state:
            try:
                if not probe_registered:  # so the second account is never the app's first
                    await _discovered_login(anonymous, spec, schemas)
                    anonymous.cookies.clear()
                headers, error, _identity = await _discovered_login(member, spec, schemas, _MEMBER_IDENTITY)
            except Exception as exc:  # the app's own exception, re-raised by the transport
                headers, error = None, f"{type(exc).__name__}: {exc}"
            if headers is not None:
                member.headers.update(headers)
            member_state.append("" if headers is not None else f"the second account could not log in: {error}"[:300])
        return not member_state[0]

    login_op = {**routes["login"][1], "_path": routes["login"][0]}
    found: list[dict] = []
    for table in accounts:
        if table not in creates or _REGISTER_PATH.search(creates[table][0]):
            continue
        collection = creates[table][0].rstrip("/") + "/"
        opened: list[str] = []
        taken: list[dict] = []
        for path, ops in sorted(spec.get("paths", {}).items()):
            if not path.startswith(collection) or path == collection or path.count("{") > 1:
                continue
            for method in _ACCOUNT_WRITE_METHODS:
                op = ops.get(method)
                if not op:
                    continue
                fresh = await create_fresh(table)
                if fresh is None:
                    continue
                record_id, payload = fresh
                kind, body_schema = _body_schema(op, schemas)
                body = {} if kind is None else {kind: [record_id] if body_schema.get("type") == "array" else payload}
                url = item_url(path, record_id)
                try:
                    response = await anonymous.request(method.upper(), url, **body)
                except Exception:
                    continue
                if 200 <= response.status_code < 300:
                    opened.append(f"{method.upper()} {path}")
                    continue
                if method == "delete" or kind is None or "{" not in path:
                    continue
                changes = {}
                for field, raw in body_schema.get("properties", {}).items():
                    value = _sensitive_value(field, _resolve(raw, schemas), payload.get(field))
                    if value is not None:
                        changes[field] = value
                if not changes or not await member_logged_in():
                    continue
                try:
                    response = await member.request(method.upper(), url, **{kind: {**payload, **changes}})
                    if not 200 <= response.status_code < 300:
                        continue
                    stored = await read_back(table, record_id)
                    proven = [field for field, value in changes.items()
                              if value != _CHANGED_PASSWORD and stored is not None
                              and _field_in(stored, field) == value]
                    if _CHANGED_PASSWORD in changes.values() and await _logs_in_as(
                            anonymous, login_op, schemas, payload, _CHANGED_PASSWORD):
                        proven += [field for field, value in changes.items() if value == _CHANGED_PASSWORD]
                except Exception:
                    continue
                if proven:
                    taken.append({"route": f"{method.upper()} {path}", "fields": sorted(proven)})
        if opened or taken:
            found.append({"table": table, "login": routes["login"][0], "routes": opened, "fields": taken})
    return found, (member_state[0] if member_state else "")


def _load_from_parent(variable: str) -> dict:
    """The object the parent wrote out for ``variable``, if it had a model."""
    path = os.environ.get(variable)
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _load_model_rules() -> list:
    """The invariant cases the parent wrote out (``invariant_rules.rule_cases``), if any."""
    path = os.environ.get(_RULES_ENV)
    if not path:
        return []
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return []
    return [case for case in data if isinstance(case, dict)] if isinstance(data, list) else []


def _probe_cwd() -> dict:
    _install_network_guard()
    sys.path.insert(0, os.getcwd())
    try:
        import main_api
    except ModuleNotFoundError as exc:
        return {"boot": "missing_dependency", "error": f"{type(exc).__name__}: {exc}"}
    except BaseException as exc:
        import traceback
        frames = []
        for frame in traceback.extract_tb(exc.__traceback__):
            try:
                if os.path.commonpath([os.path.abspath(frame.filename), os.getcwd()]) == os.getcwd():
                    frames.append(frame)
            except ValueError:
                continue  # dependency/interpreter frames may live on another drive
        site = ({"file": os.path.relpath(frames[-1].filename, os.getcwd()).replace("\\", "/"),
                 "line": frames[-1].lineno} if frames else {})
        return {"boot": "import_error", "error": f"{type(exc).__name__}: {exc}"[:1200], "site": site}
    try:
        import sql_alchemy
        from sqlalchemy import inspect as sa_inspect
        from sqlalchemy.orm import configure_mappers
        configure_mappers()
    except ModuleNotFoundError as exc:
        return {"boot": "missing_dependency", "error": f"{type(exc).__name__}: {exc}"}
    except Exception as exc:
        return {"boot": "mapper_error", "error": f"{type(exc).__name__}: {exc}"[:300]}
    try:
        import httpx
    except ModuleNotFoundError as exc:
        return {"boot": "missing_dependency", "error": f"{type(exc).__name__}: {exc}"}

    app = getattr(main_api, "app", None)
    if not hasattr(app, "openapi"):
        app = next((v for v in vars(main_api).values()
                    if hasattr(v, "openapi") and hasattr(v, "routes")), None)
    if app is None:
        return {"boot": "no_app", "error": "main_api defines no FastAPI app"}
    try:
        spec = app.openapi()
    except Exception as exc:
        return {"boot": "probe_error", "error": f"openapi(): {type(exc).__name__}: {exc}"[:300]}
    schemas = spec.get("components", {}).get("schemas", {})

    orm: dict = {}
    unique_fields: dict = {}
    composite_links: set = set()
    for value in vars(sql_alchemy).values():
        if isinstance(value, type) and hasattr(value, "__mapper__"):
            try:
                mapper = sa_inspect(value)
                orm[value.__name__] = {
                    r.key: (r.mapper.class_.__name__, bool(r.uselist))
                    for r in mapper.relationships
                }
                unique_columns = {
                    col for table in mapper.tables
                    for constraint in (*table.constraints, *table.indexes)
                    if constraint.__class__.__name__ in {"UniqueConstraint", "PrimaryKeyConstraint"}
                    or getattr(constraint, "unique", False)
                    for col in constraint.columns
                }
                unique_fields[value.__name__] = frozenset(
                    prop.key for prop in mapper.column_attrs
                    if any(col.unique or col.primary_key or col in unique_columns
                           for col in prop.columns)
                )
                if any(
                    sum(bool(getattr(col, "foreign_keys", ())) for col in constraint.columns) >= 2
                    for table in mapper.tables for constraint in (*table.constraints, *table.indexes)
                    if constraint.__class__.__name__ in {"UniqueConstraint", "PrimaryKeyConstraint"}
                    or getattr(constraint, "unique", False)
                ):
                    composite_links.add(value.__name__)
            except Exception:
                orm.setdefault(value.__name__, {})
    subclasses: dict = {}
    for name in orm:
        for base in getattr(sql_alchemy, name).__mro__[1:]:
            if base.__name__ in orm:
                subclasses.setdefault(base.__name__, []).append(name)

    creates: dict = {}
    abstract = {name.strip() for name in
                (os.environ.get(_ABSTRACT_ENV) or "").split(",") if name.strip()}
    skipped_abstract: list = []
    skipped_non_entity: list = []
    other_tables: dict = {}  # ``<X>Create`` bodies with no ORM class ``X``
    unprobed_creates: list = []
    for path, ops in spec.get("paths", {}).items():
        body = (ops.get("post") or {}).get("requestBody", {})
        ref = body.get("content", {}).get("application/json", {}).get("schema", {}).get("$ref", "")
        if ref.endswith("Create") and ref.rsplit("/", 1)[-1] in schemas:
            schema_name = ref.rsplit("/", 1)[-1]
            entity = schema_name[: -len("Create")]
            if entity in abstract:
                # Refusing to instantiate it is the correct behaviour; a
                # concrete subclass carries the same rows.
                skipped_abstract.append(entity)
                continue
            if entity not in orm:
                other_tables[entity] = (path, schema_name)
                continue
            creates[entity] = (path, schema_name)
    for entity, (path, schema_name) in other_tables.items():
        # A ``*Create`` body whose handler instantiates no table (a signup, a login form), or
        # whose handler cannot be read, persists no record a test_api read-back could confirm:
        # reporting it unverified is a blocker no edit clears. One table it instantiates
        # (``NoteRow`` for ``NoteCreate``) is probed as that table; a table with its own
        # create route is probed there.
        try:
            tables = [name for name in _tables_behind(app, path, orm) if name not in creates]
        except _Unknowable:
            tables = []
        if len(tables) == 1:
            creates[tables[0]] = (path, schema_name)
        elif tables:
            unprobed_creates.append({"path": path, "schema": schema_name, "tables": tables})
        else:
            skipped_non_entity.append(entity)
    valid_values = _load_from_parent(_VALUES_ENV)
    for entity, (_, schema_name) in creates.items():
        if valid_values.get(entity):
            schemas[schema_name][_VALID_KEY] = {"sets": valid_values[entity], "taken": {}, "off": False}

    import asyncio

    async def run() -> dict:
        ids: dict = {}
        created_variants: dict = {}  # entity -> the variant of the create the app accepted
        entities: dict = {}
        pending = dict(creates)
        ordinal = 0
        transport = httpx.ASGITransport(app=app)
        auth: dict = {}
        session: dict = {}  # what the probe's login gave, once it logged in
        async with httpx.AsyncClient(transport=transport, base_url="http://probe") as client:
            async def post(path, payload):
                try:
                    response = await client.post(path, json=payload)
                    return response, response.status_code, response.text or ""
                except Exception as exc:
                    return None, "EXC", f"{type(exc).__name__}: {exc}"

            async def request(path, payload, variant):
                response, status, text = await post(path, payload)
                response, status, text = await _sign_in(
                    client, spec, schemas, auth, session, f"POST {path}", status,
                    lambda: post(path, payload)) or (response, status, text)
                attempt = {
                    "variant": " ".join(str(v) for v in variant),
                    "status": status, "outcome": _outcome(status, text),
                    "body": text[:_BODY_CHARS], "payload": payload,
                }
                column = _missing_not_null_column(text)
                if column:
                    attempt["missing_column"] = column
                if _is_duplicate_refusal(status, text):
                    attempt["unique_collision"] = True
                return response, attempt

            async def read_state(read_path, entity_id, count_routes):
                """What the app says exists right now: the row itself and the
                size of every collection. A key the app will not serve comes
                back None, which makes the effect unknown, never a finding."""
                snapshot: dict = {"entity": None, "counts": {}}
                if read_path:
                    url = item_url(read_path, entity_id)
                    try:
                        response = await client.get(url)
                        if response.status_code == 200:
                            snapshot["entity"] = json.loads(
                                json.dumps(response.json(), sort_keys=True, default=str))
                    except Exception:
                        pass
                for name, route in count_routes.items():
                    try:
                        response = await client.get(route)
                        if response.status_code == 200:
                            snapshot["counts"][name] = json.dumps(
                                response.json(), sort_keys=True, default=str)
                    except Exception:
                        continue
                return snapshot

            progress = True
            while pending and progress:
                progress = False
                for entity, (path, schema_name) in list(pending.items()):
                    schema = schemas[schema_name]
                    _, unresolved = _build_payload(
                        schema, schemas, orm[entity], ids, subclasses, ("base",))
                    if unresolved:
                        continue
                    attempts: list = []
                    leaf_retry_used = False
                    given = schema.get(_VALID_KEY)
                    for variant, off in itertools.product(
                            itertools.islice(_variants(schema, schemas), _MAX_VARIANTS),
                            (False, True) if given else (None,)):
                        if given:
                            given["off"] = off  # stays as the accepted create had it
                        ordinal += 1
                        payload, _ = _build_payload(
                            schema, schemas, orm[entity], ids, subclasses, variant,
                            entity=entity, ordinal=ordinal,
                            unique_fields=unique_fields.get(entity, frozenset()))
                        response, attempt = await request(path, payload, variant)
                        optional = sorted(set(payload) - set(schema.get("required", [])))
                        if optional:
                            attempt["optional"] = optional
                        attempts.append(attempt)
                        if (attempt.get("unique_collision") and entity in composite_links
                                and not leaf_retry_used):
                            leaf_retry_used = True
                            target = _leaf_reference(entity, schema, schemas, orm, creates, ids)
                            if target is not None:
                                leaf_path, leaf_schema_name = creates[target]
                                ordinal += 1
                                leaf_payload, _ = _build_payload(
                                    schemas[leaf_schema_name], schemas, orm[target], ids, subclasses,
                                    ("base",), entity=target, ordinal=ordinal,
                                    unique_fields=unique_fields.get(target, frozenset()))
                                leaf_response, leaf_attempt = await request(
                                    leaf_path, leaf_payload, ("fresh reference for", entity))
                                # Keep all observed server failures visible, including
                                # failures in the counterexample fixture itself.
                                entities[target]["attempts"].append(leaf_attempt)
                                try:
                                    fresh_id = (_extract_id(leaf_response.json(), target)
                                                if leaf_attempt["outcome"] == "created" else None)
                                except Exception:
                                    fresh_id = None
                                if fresh_id is not None:
                                    ordinal += 1
                                    payload, _ = _build_payload(
                                        schema, schemas, orm[entity], {**ids, target: fresh_id}, subclasses,
                                        variant, entity=entity, ordinal=ordinal,
                                        unique_fields=unique_fields.get(entity, frozenset()))
                                    response, attempt = await request(path, payload, ("fresh reference", target))
                                    attempts.append(attempt)
                        if attempt["outcome"] == "created":
                            try:
                                ids[entity] = _extract_id(response.json(), entity)
                            except Exception:
                                ids[entity] = None
                            created_variants[entity] = variant
                            break
                    else:
                        if given:
                            given["off"] = False
                    verdict = next(
                        (v for v in _VERDICT_ORDER if any(a["outcome"] == v for a in attempts)),
                        "invalid",
                    )
                    entities[entity] = {"path": path, "verdict": verdict, "attempts": attempts}
                    if verdict == "unauthorized" and session:
                        # An app may open accounts by signing up only: the probe has one, its own.
                        ids[entity] = _own_record_id(getattr(sql_alchemy, entity))
                    if verdict in ("rejected", "crashed"):
                        entities[entity]["site"] = _handler_site(app, path, entity)
                    entities[entity]["deferred_relationships"] = _deferred_relationships(
                        entity, schema, schemas, orm)
                    del pending[entity]
                    progress = True
            for entity, (path, schema_name) in pending.items():
                _, unresolved = _build_payload(
                    schemas[schema_name], schemas, orm.get(entity, {}), ids, subclasses, ("base",))
                entities[entity] = {"path": path, "verdict": "unresolved", "unresolved": unresolved}

            refused = {name: entry for name, entry in entities.items() if entry["verdict"] == "unauthorized"}
            accounts = _account_entities(app, spec, schemas, orm, sql_alchemy) if refused else []
            for name, entry in refused.items():
                if accounts and name not in accounts:
                    continue  # registering only wrote the login value there too
                if ids.get(name) is not None and (auth.get("source") or session.get("known")):
                    # The app knows the account and refused this create alone: not a wall for everyone.
                    entry["verdict"] = "registered"
            for name in accounts:
                if name in refused:
                    # A workflow that signs up and logs in there shows the same where the probe cannot.
                    entries = _auth_routes(spec)
                    refused[name].update(registered_by=entries["register"][0], login=entries["login"][0])

            read_routes = _read_routes(spec, creates)
            for entity, entry in entities.items():
                if entry["verdict"] in CONSTRUCTED and ids.get(entity) is not None:
                    reads = await _read_back(app, client, spec, schemas, auth, session, entity, entry["path"],
                                             read_routes.get(entity), ids[entity])
                    if reads:
                        entry["reads"] = reads

            actions, action_calls, ordinal = await _probe_actions(
                app, spec, request, read_state, schemas, orm, subclasses, unique_fields,
                creates, entities, ids, ordinal, _load_from_parent(_ACTIONS_ENV))

            async def create_fresh(table):
                """``(id, payload)`` of a new ``table`` record, created as the probe, or None."""
                nonlocal ordinal
                path, schema_name = creates[table]
                new_id, ordinal = await _create_instance(
                    request, schemas[schema_name], schemas, orm, subclasses, unique_fields,
                    table, path, ids, ("base",), ordinal, ("account-fresh", table))
                if new_id is None:
                    return None
                payload, _ = _build_payload(
                    schemas[schema_name], schemas, orm.get(table, {}), ids, subclasses, ("base",),
                    entity=table, ordinal=ordinal, unique_fields=unique_fields.get(table, frozenset()))
                return new_id, payload

            async def read_back(table, record_id):
                """The record as the app serves it to the probe, or None."""
                return (await read_state(read_routes.get(table), record_id, {}))["entity"]

            async with httpx.AsyncClient(transport=transport, base_url="http://probe") as anonymous:
                async with httpx.AsyncClient(transport=transport, base_url="http://probe") as member:
                    # The probe's own account was registered only if a request was refused.
                    open_writes, not_checked = await _open_account_writes(
                        app, spec, schemas, orm, creates, create_fresh, read_back, anonymous, member,
                        probe_registered=bool(auth))
            # Last: a create that breaks a rule and is accepted leaves a record no other check expects.
            rules, ordinal = await _probe_rules(
                request, read_state, spec, schemas, orm, subclasses, unique_fields, creates,
                created_variants, ids, ordinal, _load_model_rules())
            # Behind the rules: a deleted record may take records with it that they need.
            for entity, entry in entities.items():
                if entry["verdict"] in CONSTRUCTED and not os.environ.get(_SCREEN_DATA_ENV):
                    writes = await _write_back(app, client, spec, entity, read_routes.get(entity), create_fresh)
                    if writes:
                        entry["reads"] = [*entry.get("reads", []), *writes]
        return {"entities": entities, "actions": actions, "action_calls": action_calls,
                "auth": auth, "open_account_writes": open_writes, "account_writes_not_checked": not_checked,
                "rules": rules}

    try:
        result = asyncio.run(run())
    except Exception as exc:
        return {"boot": "probe_error", "error": f"{type(exc).__name__}: {exc}"[:300]}
    report = {"boot": "ok", "entities": result["entities"], "actions": result["actions"],
              "action_calls": result["action_calls"],
              # Named so a reader can tell "not probed because the model says
              # it is abstract" from "probed and passed".
              "skipped_abstract": sorted(set(skipped_abstract)),
              "skipped_non_entity": sorted(set(skipped_non_entity)),
              "unprobed_creates": unprobed_creates}
    if result["auth"]:
        report["auth"] = result["auth"]
    if result["open_account_writes"]:
        report["open_account_writes"] = result["open_account_writes"]
    if result["account_writes_not_checked"]:
        report["account_writes_not_checked"] = result["account_writes_not_checked"]
    if result["rules"]:
        report["rules"] = result["rules"]
    return report


if __name__ == "__main__":
    print(_MARKER + json.dumps(_probe_cwd(), default=str))
