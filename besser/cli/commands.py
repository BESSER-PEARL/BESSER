"""The ``besser`` commands: each takes parsed arguments and returns a ``Result``."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import hashlib
import importlib.util
import itertools
import json
import logging
import os
import re
import shlex
import shutil
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Collection, Iterable, Iterator, Mapping, Sequence, TypeVar

from besser.BUML.metamodel.bpmn import BPMNModel
from besser.BUML.metamodel.deployment import DeploymentModel, Provider, PublicCluster
from besser.BUML.metamodel.gui import GUIModel, Link, MetricCard, Table
from besser.BUML.metamodel.quantum import QuantumCircuit
from besser.BUML.metamodel.state_machine.agent import Agent
from besser.BUML.metamodel.structural import Class, DomainModel, NamedElement
from besser.cli import loading
from besser.cli import schema as schema_module
from besser.cli.agent_text import lost_in
from besser.cli.agent_files import (
    AGENTS_FILENAME,
    OLD_RECORDS_FILENAME,
    GeneratedDir,
    guide_for,
    guide_topic,
    ignored_dirs,
    read_lf,
    sync_guide,
    sync_ignore,
    update_file,
    write_agent_files,
    written_guide,
)
from besser.cli.config import (
    CONFIG_EXAMPLE,
    CONFIG_FILENAME,
    ConfigError,
    NoOutputError,
    OutputConfig,
    load_config,
    load_default_model,
    load_generators,
    load_test_config,
)
from besser.cli.importing import (
    IMPORT_FORMATS,
    PICTURE_SUFFIXES,
    ImportFormat,
    format_of,
    import_format,
    import_models,
)
from besser.cli.discovery import SKIP_NO_MODEL, SKIP_PY, ModelFiles, SkippedFile, find_model_files
from besser.cli.files import LockError, locked, write_file
from besser.cli.loading import (
    STDIN,
    LoadedModel,
    LoadedModels,
    ModelLoadError,
    NoModelError,
    load_models,
    load_python_text,
)
from besser.cli.migrate_command import BACKUP
from besser.cli.output import (
    EXIT_FAILED,
    EXIT_OK,
    EXIT_USAGE,
    Result,
    ShownPath,
    failure,
    format_traceback,
    plural,
    prints_terse,
    stdout_to_stderr,
)
from besser.cli.model_edit import EditError, Edited, Operation, _plural, _snake, pick_model
from besser.cli.ocl_check import OclOutcome, OclUnavailable, check_ocl, load_checker, parse_problems
from besser.cli.element_edit import ELEMENT_KINDS, lost_elements, lost_values
from besser.cli.operations import ADDS_MODEL, EDITORS, OPERATIONS, kinds_of, model_kind_of, run_operation
from besser.cli.processes import ANSI, run_bounded, shell_quoted
from besser.cli.run_command import NPM_INSTALL, has_new_packages
from besser.cli.starters import DEFAULT_KIND, EMPTY, STARTERS, starter_source
from besser.cli.summary import (
    OVERVIEW_OVER,
    by_reason,
    class_lines,
    class_pages,
    describe_class,
    describe_model,
    summary_lines,
    view_elements,
)
from besser.generators import regeneration
from besser.generators.generator_interface import GeneratorInterface
from besser.generators.registry import (
    GeneratorSpec,
    all_generators,
    clear_registered_generators,
    get_generator,
    register_generator,
)
from besser.generators.runner import (
    GeneratorInputError,
    build_generator,
    check_options,
    kept_options,
    plan_generator,
    preview_generator,
    regenerate_generator,
    run_generator,
)
from besser.generators.settings import option_problem
from besser.utilities import sort_by_timestamp
from besser.utilities.provenance import get_besser_version
from besser.utilities.three_way_merge import merge_available, with_endings_of

if TYPE_CHECKING:  # imports the backend generator
    from besser.generators.backend.route_choice import RouteChoice

# Model kinds the editor has no diagram for, so ``convert`` cannot write them to JSON.
_KINDS_WITHOUT_DIAGRAM = frozenset({"deployment", "feature"})
_BOOLEAN_WORDS = {"true": True, "false": False}
_REGEN_EXTRA = 'pip install "besser[regen]"'
# The first line of a dry run's report.
_DRY_RUN = "Dry run: nothing was written."
# What a dry run says of each file, in the order its counts are given.
_PREVIEW_STATUSES = (regeneration.NEW, regeneration.CHANGED, regeneration.UNCHANGED)
_Outcome = TypeVar("_Outcome")


class _Stopped(Exception):
    """A command cannot go on; carries the ``Result`` to return."""

    def __init__(self, result: Result):
        super().__init__(*result.errors)
        self.result = result


# ── validate ────────────────────────────────────────────────────────────────


@contextlib.contextmanager
def _alone(command: str, path: str | Path, data: dict[str, Any]) -> Iterator[None]:
    """Keep the other ``besser`` processes from working on ``path``, a file or an output folder.

    Raises:
        _Stopped: One of them took too long.
    """
    try:
        with locked(path):
            yield
    except LockError as exc:
        raise _Stopped(failure(command, str(exc), EXIT_FAILED, data)) from exc


# An address the browser opens another page for: cut at "?" or "#", decoded ("%20"), another host ("//", "\\"), another
# folder ("..") or a pattern ("*"); one without "/" in front is read from the page it is opened on. Case does not matter.
_LOST_ROUTE = re.compile(r"^(?!/)|^//|\?[^/]|[#*\\]|%[0-9a-fA-F]{2}|/\.\.?(/|$)")


def _page_problems(model: GUIModel) -> list[str]:
    """What the pages of ``model`` would show broken, though they generate."""
    problems = []
    for screen in sorted((screen for module in model.modules for screen in module.screens), key=lambda s: s.name):
        if _LOST_ROUTE.search(screen.route_path):
            problems.append(f"screen {screen.name}: the browser does not find its page at route_path "
                            f"'{screen.route_path}': write /name or /group/name (letters, digits, - and _)")
        for element in view_elements(screen):
            if isinstance(element, MetricCard) and element.metric_title == "Metric Title":
                problems.append(f"screen {screen.name}: card {element.name} shows the placeholder 'Metric Title': "
                                "give it a metric_title")
            elif isinstance(element, Table) and not element.columns:
                problems.append(f"screen {screen.name}: table {element.name} has no columns, so it shows the API's "
                                "field names: give it a FieldColumn for each attribute to show")
    return problems


def _validate_model(loaded: LoadedModel) -> dict[str, Any]:
    """The outcome of ``validate()`` on one model, in the JSON output's shape."""
    report = {"name": loaded.name, "kind": loaded.kind, "type": type(loaded.model).__name__,
              "validated": hasattr(loaded.model, "validate"), "errors": [], "warnings": []}
    if not report["validated"]:
        return report
    try:
        outcome = loaded.model.validate(raise_exception=False)
    except Exception as exc:  # a model too broken for its own validate()
        report["errors"].append(f"validate() raised {type(exc).__name__}: {exc}")
        return report
    report["errors"].extend(str(error) for error in outcome.get("errors", []))
    report["warnings"].extend(str(warning) for warning in outcome.get("warnings", []))
    if loaded.kind == "domain":
        if not loaded.model.get_classes():
            report["warnings"].append("it has no class: what is generated from it has nothing in it (add one with "
                                      "'besser model add-class NAME name:type')")
        # Generators read the constraints, so one that names nothing of the model breaks the output.
        ocl_errors, ocl_warnings = parse_problems(loaded.model)
        report["errors"].extend(ocl_errors)
        report["warnings"].extend(ocl_warnings)
    if loaded.kind == "gui":
        report["warnings"].extend(_page_problems(loaded.model))
    return report


def _validation_text(path: str, reports: list[dict[str, Any]], loaded: LoadedModels,
                     diagnostics: Sequence[Mapping[str, Any]] = ()) -> list[str]:
    """The report of one file; a message whose line is known (see ``diagnostics``) ends with it."""
    lines_of = {(entry.get("model"), entry["message"]): entry["line"] for entry in diagnostics if "line" in entry}

    def located(model: str, message: str) -> str:
        line = lines_of.get((model, message))
        return f"{message} ({path}, line {line})" if line else message

    lines = [f"{path}: {plural(len(reports), 'model')}"]
    for report in reports:
        if not report["validated"] and not (report["errors"] or report["warnings"]):
            status = "no validation rules"
        elif report["errors"] or report["warnings"]:
            status = f"{plural(len(report['errors']), 'error')}, {plural(len(report['warnings']), 'warning')}"
        else:
            status = "ok"
        lines.append(f"  {report['name']} ({report['type']}): {status}")
        lines.extend(f"    error: {located(report['name'], error)}" for error in report["errors"])
        lines.extend(f"    warning: {located(report['name'], warning)}" for warning in report["warnings"])
    lines.extend(f"  error: {error}" for error in loaded.errors)
    lines.extend(f"  warning: {warning}" for warning in loaded.warnings)
    return lines


_QUOTED_NAME = re.compile(r"'([^']+)'")
_LINE_IN_MESSAGE = re.compile(r": line (\d+): ")


def _definition_line(source: str, message: str) -> int | None:
    """The line of a B-UML script where an element the message names is defined (``name="X"``).

    The first quoted name defined on exactly one line counts: "Attribute 'title' of class 'Book'"
    gives the attribute's line when one attribute is called title, else the class's.
    """
    lines = source.splitlines()
    for name in _QUOTED_NAME.findall(message):
        definition = re.compile(r"""\bname\s*=\s*(['"])""" + re.escape(name) + r"\1")
        found = [number for number, line in enumerate(lines, start=1) if definition.search(line)]
        if len(found) == 1:
            return found[0]
    return None


def _diagnostic(severity: str, file: str, message: str, model: str | None = None,
                source: str | None = None) -> dict[str, Any]:
    """One error or warning with where it is: the file, the model, and the line when it is known."""
    entry: dict[str, Any] = {"severity": severity, "file": file}
    if model is not None:
        entry["model"] = model
    entry["message"] = message
    in_message = _LINE_IN_MESSAGE.search(message)
    line = int(in_message.group(1)) if in_message else _definition_line(source, message) if source else None
    if line is not None:
        entry["line"] = line
    return entry


def _script_source(loaded: LoadedModels) -> str | None:
    """The text of a ``.py`` model file, to find lines in; ``None`` for JSON and standard input."""
    if loaded.suffix != ".py" or not loaded.path.is_file():
        return None
    try:
        return loaded.path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


@dataclasses.dataclass
class _FileCheck:
    """The outcome of ``validate`` on one model file, in the JSON output's ``results`` shape."""

    file: str
    exit_code: int = EXIT_OK
    # Each starts with the model's name, except a load error and what is said of the file as a whole.
    errors: list[str] = dataclasses.field(default_factory=list)
    warnings: list[str] = dataclasses.field(default_factory=list)
    models: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    load_error: str = ""
    # Every error and warning of the file, with where it is (see ``_diagnostic``).
    diagnostics: list[dict[str, Any]] = dataclasses.field(default_factory=list)

    def as_json(self) -> dict[str, Any]:
        return {"file": self.file, "ok": self.exit_code == EXIT_OK, "exit_code": self.exit_code,
                "errors": self.errors, "warnings": self.warnings, "models": self.models}


def _check_file(path: str, loaded: LoadedModels, strict: bool,
                checker: Any | None, exec_py: bool) -> tuple[_FileCheck, OclOutcome | None]:
    """Run ``validate()``, and the OCL check when ``checker`` is given, on the models of ``loaded``.

    OCL invariants are evaluated when running the file's code is allowed: it is a
    ``.py`` file, or ``exec_py`` (see ``besser.cli.ocl_check``).
    """
    check = _FileCheck(file=path, models=[{"file": path, **_validate_model(model)} for model in loaded.models])
    outcome = None
    if checker is not None:
        outcome = check_ocl(loaded.models, checker, evaluate=exec_py or loaded.suffix == ".py")
        for model, report in zip(loaded.models, check.models):
            report["errors"].extend(outcome.errors.get(id(model), []))
            report["warnings"].extend(outcome.warnings.get(id(model), []))
    check.errors = [f"{report['name']}: {error}" for report in check.models for error in report["errors"]]
    check.errors.extend(loaded.errors)
    check.warnings = [f"{report['name']}: {warning}" for report in check.models for warning in report["warnings"]]
    check.warnings.extend(loaded.warnings)
    check.exit_code = EXIT_FAILED if check.errors or (strict and check.warnings) else EXIT_OK
    source = _script_source(loaded)
    for report in check.models:
        for severity in ("error", "warning"):
            check.diagnostics.extend(_diagnostic(severity, path, message, report["name"], source)
                                     for message in report[f"{severity}s"])
    check.diagnostics.extend(_diagnostic("error", path, message) for message in loaded.errors)
    check.diagnostics.extend(_diagnostic("warning", path, message) for message in loaded.warnings)
    return check, outcome


# How the run says that .py files found in a directory were not loaded.
_EXEC_PY_HINT = "pass --exec-py to load the .py files found in a directory"


def _nothing_checked(skipped: Sequence[SkippedFile] = ()) -> dict[str, Any]:
    return {"model_files": [], "models": [], "results": [], "diagnostics": [],
            "skipped": [{"file": entry.path, "reason": entry.reason} for entry in skipped]}


def _nothing_to_validate(model_paths: Sequence[str], found: ModelFiles, exec_py: bool) -> Result:
    where = ", ".join(model_paths)
    skipped_py = sum(skipped.reason == SKIP_PY for skipped in found.skipped)
    if exec_py:
        message = f"nothing to validate: no model file found in {where}"
    elif skipped_py:
        message = (f"nothing to validate: no editor .json export found in {where} "
                   f"({plural(skipped_py, '.py file')} skipped; {_EXEC_PY_HINT})")
    else:
        message = (f"nothing to validate: no editor .json export found in {where} "
                   "(.py models in a directory are loaded with --exec-py)")
    return failure("validate", message, data=_nothing_checked(found.skipped))


def _ocl_note(constraints: int, evaluations: int, unevaluated: int) -> str:
    """The run's one note on the OCL check, from its counts over every file (see ``OclOutcome``)."""
    if not constraints:
        return "OCL: the models have no OCL constraints"
    note = f"OCL: {plural(constraints, 'constraint')} checked"
    if evaluations or not unevaluated:
        note += f", invariants evaluated on {plural(evaluations, 'object model')}"
    if unevaluated:
        note += (f"; invariants not evaluated on {plural(unevaluated, 'object model')} of editor JSON: the OCL "
                 "evaluator runs Python built from the models' values; pass --exec-py to evaluate them")
    return note


def _load_problem(path: str, exc: Exception) -> str:
    """What is said of a model file that does not load: for a B-UML script, in one line with what writes one that does."""
    script = ShownPath(path)
    if not isinstance(exc, ModelLoadError) or exc.__cause__ is None or script.suffix.lower() != ".py":
        return str(exc)
    try:
        text = script.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return str(exc)
    if not _BUML_IMPORT.search(text):  # not a model
        return str(exc)
    again = ""
    if script.name == _INIT_MODEL and "DomainModel(" in text:
        folder = "" if script.parent.as_posix() == "." else f" {shell_quoted(script.parent.as_posix())}"
        kind = " --kind gui" if "GUIModel(" in text else ""
        again = f", or move it away and run 'besser init{folder}{kind} --empty'"
    return (f"{' '.join(str(exc).split())}: repair that{again}; then change it with 'besser model', not by hand: it "
            "writes only a model that loads")


def _load_error_text(path: str, message: str) -> str:
    """A file that does not load, as the report lists it among the files checked."""
    return f"{path}: does not load: {message.removeprefix(f'{ShownPath(path)}: ').removeprefix(f'{path}: ')}"


def _project_models(name_one: str = "name a model file, or a directory of them") -> list[str]:
    """The model files ``besser.toml`` names, that of a single output included; ``name_one``: what to do without one.

    Raises:
        ConfigError: There is no such file, it has a mistake (then a model may be missing here) or it names none.
    """
    if not Path(CONFIG_FILENAME).exists():
        raise ConfigError(f"{name_one}: there is no {CONFIG_FILENAME} here to take it from")
    default = load_default_model(CONFIG_FILENAME)
    try:
        outputs = load_config(CONFIG_FILENAME)
    except NoOutputError:
        outputs = []
    models = list(dict.fromkeys(model for model in (default, *(output.model for output in outputs)) if model))
    if not models:
        raise ConfigError(f"{name_one}: {CONFIG_FILENAME} names none")
    for model in models:
        if Path(model).is_dir():  # a search would skip the .py files in it
            raise ConfigError(f"{CONFIG_FILENAME}: the model {model} is a directory: name a model file")
    return models


def validate(model_paths: Sequence[str], strict: bool = False, exec_py: bool = False, ocl: bool = False) -> Result:
    """Run ``validate()`` on every model of each file, and of each model file found in a directory; without a
    path, on those of the files ``besser.toml`` names.

    With ``ocl``, also check the domain models' OCL constraints and evaluate
    them on the object models. The exit status is the worst file's.
    """
    taken = ""  # what the report says of the files nobody named
    if not model_paths:
        try:
            model_paths = _project_models()
        except ConfigError as exc:
            return failure("validate", str(exc), data=_nothing_checked())
        taken = f"; from {CONFIG_FILENAME}: {', '.join(model_paths)}"
    found = find_model_files(model_paths, exec_py=exec_py)
    skipped = list(found.skipped)
    checker, warnings, notes = None, [], []
    if ocl:
        try:
            checker = load_checker()
        except OclUnavailable as exc:
            warnings.append(str(exc))

    checks: list[_FileCheck] = []
    lines: list[str] = []
    traceback = ""
    constraints = evaluations = unevaluated = 0
    for model_file in found.files:
        load_error = None
        try:
            loaded = load_models(model_file.path)
        except NoModelError as exc:
            # A directory holds files that are not models (helpers, an empty project): skip what it holds;
            # a file named on the command line must be a model.
            if not model_file.explicit:
                skipped.append(SkippedFile(model_file.path, SKIP_NO_MODEL))
                continue
            load_error = exc
        except ModelLoadError as exc:
            load_error = exc
        if load_error is not None:
            problem = _load_problem(model_file.path, load_error)
            checks.append(_FileCheck(file=model_file.path, exit_code=EXIT_USAGE, errors=[problem], load_error=problem,
                                     diagnostics=[_diagnostic("error", model_file.path, problem)]))
            lines.append(_load_error_text(model_file.path, problem))
            traceback += format_traceback(load_error)
            continue
        check, outcome = _check_file(model_file.path, loaded, strict, checker, exec_py)
        checks.append(check)
        if outcome is not None:
            constraints += outcome.constraints
            evaluations += outcome.evaluations
            unevaluated += outcome.unevaluated
        lines.extend(_validation_text(loaded.path.as_posix(), check.models, loaded, check.diagnostics))
    if not checks:
        return _nothing_to_validate(model_paths, dataclasses.replace(found, skipped=skipped), exec_py)

    # With one file a message starts with the model's name; with several, or a directory, with the file's too.
    several = found.searched_directory or len(checks) > 1
    load_errors = [check.load_error for check in checks if check.load_error]
    errors = [f"{check.file}: {error}" if several else error
              for check in checks if not check.load_error for error in check.errors]
    file_warnings = [f"{check.file}: {warning}" if several else warning
                     for check in checks for warning in check.warnings]
    # The report lists the files' messages; the run's own (OCL not installed) go to standard error.
    # A lone file that does not load has no report: its error is printed on its own.
    shown_in_text = frozenset(errors + file_warnings + (load_errors if several else []))
    if not several and load_errors:
        lines = []
    warnings = file_warnings + warnings

    skipped_py = sum(entry.reason == SKIP_PY for entry in skipped)
    not_checked = f"; {plural(skipped_py, '.py file')} not checked ({_EXEC_PY_HINT})" if skipped_py else ""
    if skipped_py:
        notes.append(f"{plural(skipped_py, '.py file')} skipped; {_EXEC_PY_HINT}")
    if checker is not None and len(load_errors) < len(checks):
        notes.append(_ocl_note(constraints, evaluations, unevaluated))

    exit_code = max(check.exit_code for check in checks)
    if strict and warnings:
        exit_code = max(exit_code, EXIT_FAILED)
    counts = f"{plural(len(errors) + len(load_errors), 'error')}, {plural(len(warnings), 'warning')}"
    if errors or load_errors:
        verdict = f"FAILED: {counts}"
    elif exit_code != EXIT_OK:
        verdict = f"FAILED: {counts} (--strict)"
    else:
        verdict = f"OK: {counts}"
    verdict += taken
    skipped_lines = [f"skipped: {entry.path}: {entry.reason}" for entry in skipped]
    return Result(
        command="validate",
        exit_code=exit_code,
        errors=load_errors + errors,
        warnings=warnings,
        notes=notes,
        data={
            "model_files": [check.file for check in checks],
            "models": [report for check in checks for report in check.models],
            "results": [check.as_json() for check in checks],
            "skipped": [{"file": entry.path, "reason": entry.reason} for entry in skipped],
            "diagnostics": [diagnostic for check in checks for diagnostic in check.diagnostics],
        },
        text="\n".join([*lines, *skipped_lines, verdict]) if lines or skipped_lines or taken else "",
        shown_in_text=shown_in_text,
        traceback=traceback,
        # A failure needs its report; a success is its verdict, with the warnings printed on their own.
        brief=f"{verdict}{not_checked}" if exit_code == EXIT_OK else "",
    )


# ── info ────────────────────────────────────────────────────────────────────


def _starter_hint(model_path: str, loaded: LoadedModels) -> str | None:
    """A line for a model file still as ``besser new`` or ``besser init`` wrote it: how to make it one's own.
    It saves reading the file to learn which classes to remove."""
    path = Path(model_path)
    try:
        text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    except (OSError, UnicodeDecodeError):
        return None
    if not any(text == starter_source(kind, path.name).replace("\r\n", "\n") for kind in STARTERS):
        return None
    domains = loaded.of_kind("domain")
    classes = [cls.name for domain in domains for cls in sort_by_timestamp(domain.model.get_classes())]
    if not classes:
        return None
    name = domains[0].model.name
    # An object is an instance of one of the classes, so it goes first.
    objects = [element.name_ for model in loaded.of_kind("object") for element in model.model.objects]
    named = "" if name in classes else f"; 'rename {name} NAME' names the model after your application"
    along = "associations and pages" if loaded.of_kind("gui") else "associations"
    return (f"This is the starter of 'besser init': to replace it, start your 'besser model batch' with "
            f"{', '.join(f'remove {name}' for name in [*sorted(objects), *classes])} "
            f"(their {along} go with them){named}.")


def _project_model() -> str:
    """The model file of the project: the top-level ``model`` of ``besser.toml``, else the one its outputs name.

    Raises:
        ConfigError: As ``_project_models``, or the outputs name several.
    """
    models = _project_models("name a model file")
    if len(models) > 1 and not load_default_model(CONFIG_FILENAME):
        raise ConfigError(f"name a model file: {CONFIG_FILENAME} names {', '.join(models)}")
    return models[0]


def info(model_path: str | None, class_name: str | None = None, everything: bool = False) -> Result:
    """Summarise the models of the file and name the generators that can run on it; or, with
    ``class_name``, describe that class of its domain models. A file with a large domain model (more
    than ``OVERVIEW_OVER`` classes) gets an overview, the names only, unless ``everything``.
    Without ``model_path``, the file is the project's."""
    data: dict[str, Any] = {"model": model_path}
    try:
        model_path = data["model"] = model_path or _project_model()
    except ConfigError as exc:
        return failure("info", str(exc), data=data, cause=exc)
    try:
        loaded = load_models(model_path)
    except ModelLoadError as exc:
        return failure("info", str(exc), data=data, cause=exc)
    # BESSER's backend is described unless the project's own generators write every output.
    outputs = _outputs()
    backend = not outputs or not all(map(_is_own, outputs))
    if class_name is not None:
        return _class_info(loaded, class_name, data, _own_generators("describe_class", loaded.path), backend, outputs)

    warnings = [*loaded.errors, *loaded.warnings]
    notes = [
        f"{loaded.path} holds {plural(len(loaded.of_kind(kind)), kind + ' model')} and names no current one: "
        f"{reason}; generators need --use NAME"
        for kind, reason in loaded.current_unresolved.items()
    ]
    current = {id(marked.model) for marked in loaded.current.values()}
    models = []
    lines = [f"{loaded.path}: {plural(len(loaded.models), 'model')}"]
    overview = not everything and any(len(model.model.get_classes()) > OVERVIEW_OVER
                                      for model in loaded.of_kind("domain"))
    for model in loaded.models:
        is_current = id(model) in current
        choice = _backend_routes(outputs, loaded, model)
        try:
            entry = describe_model(model, current=is_current, everything=everything, choice=choice)
            if not backend and "backend_endpoints" in entry:
                entry["backend_endpoints"] = {}  # not this project's routes: --class X has its generator's
        except Exception as exc:  # a model too broken to walk: say so and keep its name and kind
            entry = {"name": model.name, "kind": model.kind, "type": type(model.model).__name__,
                     "current": is_current, "counts": {}}
            warnings.append(f"{model.name}: cannot be summarised: {type(exc).__name__}: {exc}")
        models.append(entry)
        lines.extend(summary_lines(entry, overview, full=everything, choice=choice))
    if overview:
        lines.append(f"A large model: names only. 'besser info {loaded.path} --class X' shows a class in full"
                     f"{' with its page' if loaded.of_kind('gui') else ''}; --all shows everything.")
    hint = _starter_hint(model_path, loaded)
    if hint:
        lines.append(hint)
    runnable = [spec.id for spec in all_generators() if all(loaded.of_kind(kind) for kind in spec.models)
                and _can_generate(spec, loaded)]
    generators_line = (f"Generators that read {'these models' if len(models) > 1 else 'this model'}: "
                       f"{', '.join(runnable) or 'none'}")
    return Result(
        command="info", warnings=warnings, notes=notes, data={**data, "models": models, "generators": runnable},
        # A coding agent reads the model, not the list of generators besser.toml already chose from.
        text="\n".join([*lines, generators_line]), brief="\n".join(lines), text_is_result=True,
    )


def _can_generate(spec: GeneratorSpec, loaded: LoadedModels) -> bool:
    """Whether the generator takes the file's models (``GeneratorInterface.check_model``): the forecaster reads
    a neural network, but not every one. Yes when it cannot be asked, and without asking where that takes
    long: the generators of a class diagram (their imports) and of an agent (it writes the agent)."""
    if {"domain", "agent"} & set(spec.models) or spec.category == _PROJECT:
        return True
    try:
        models, _ = _models_for(spec, loaded)
        return not spec.load_class().check_model(*(models[kind].model for kind in spec.models))
    except Exception:  # generate reports it
        return True


def _class_info(loaded: LoadedModels, class_name: str, data: dict[str, Any], own: Sequence[_OwnGenerator] = (),
                backend: bool = True, outputs: Sequence[OutputConfig] = ()) -> Result:
    """``info --class``: one class of the file's domain models, in full; ``own``: the project's generators
    that describe what they write for it, in place of BESSER's backend unless ``backend``, whose routes are
    those of the ``outputs``."""
    found = [(model, model.model.get_class_by_name(class_name)) for model in loaded.of_kind("domain")]
    found = [(model, cls) for model, cls in found if cls is not None]
    if not found:
        known = sorted({cls.name for model in loaded.of_kind("domain") for cls in model.model.get_classes()})
        # A screen asked for as a class: say what it is and where it is described.
        screens = [screen for gui in loaded.of_kind("gui") for module in gui.model.modules for screen in module.screens
                   if class_name in (screen.name, screen.description, getattr(screen, "route_path", None))]
        if screens:
            return failure("info", f"'{class_name}' is a screen ({screens[0].route_path or screens[0].name}), not a "
                                   f"class: 'besser info {loaded.path}' lists what each screen shows", data=data)
        return failure("info", f"{loaded.path} has no class named '{class_name}' (it has: {', '.join(known) or 'none'})",
                       data=data)
    warnings: list[str] = []
    entries = []
    for model, cls in found:
        described: dict[str, dict[str, list[str]]] = {}
        for generator in own:
            try:
                said = generator.cls.describe_class(model.model, cls, **generator.output.options)
            except Exception as exc:  # a defect of the project's generator: the class is described without it
                warnings.append(f"the '{generator.spec.id}' generator could not describe {cls.name}: "
                                f"{type(exc).__name__}: {exc}")
                continue
            if said:
                described.setdefault(generator.spec.id, {label: list(texts) for label, texts in said.items()})
        backends = _backends_of(outputs, loaded, model)
        uniform = bool(backends) and all(output.options.get("uniform_responses") is True for output in backends)
        entries.append({"model": model.name, **describe_class(model.model, cls, backend, described,
                                                              _backend_routes(outputs, loaded, model), uniform)})
    for entry in entries:  # and where the class shows: the screens with a table of it
        entry["pages"] = [page for gui in loaded.of_kind("gui") for page in class_pages(gui.model, entry["name"])]
    lines = []
    for entry in entries:
        if len(entries) > 1:
            lines.append(f"{entry['model']}:")
        lines.extend(class_lines(entry))
    return Result(command="info", data={**data, "classes": entries}, warnings=warnings, text="\n".join(lines),
                  text_is_result=True)


# ── new ─────────────────────────────────────────────────────────────────────


def _starter_list() -> Result:
    """The kinds ``new`` writes a starter for, with what each models and the generators that read it."""
    kinds = []
    for kind, starter in STARTERS.items():
        generators = [spec.id for spec in all_generators() if kind in spec.models]
        kinds.append({"kind": kind, "summary": starter.summary, "generators": generators,
                      "editor_diagram": schema_module.editor_diagram_type(kind)})
    width = max(len(kind) for kind in STARTERS)
    lines = ["Kinds (besser new FILE --kind KIND; FILE is a .py file, or a .json file for the editor):"]
    lines.extend(f"  {entry['kind'].ljust(width)}  {entry['summary']}" for entry in kinds)
    return Result(command="new", data={"kinds": kinds}, text="\n".join(lines), text_is_result=True)


def _write_starter_json(kind: str, source: str, target: Path) -> list[str]:
    """Write the starter as an editor project: the starter is loaded and converted, as ``convert`` does."""
    from besser.utilities.web_modeling_editor.backend.constants.constants import TEMP_DIR_PREFIX

    with tempfile.TemporaryDirectory(prefix=TEMP_DIR_PREFIX) as scratch:
        script = Path(scratch, f"{target.stem}.py")
        script.write_text(source, encoding="utf-8")
        loaded = load_models(script)
        content, warnings = _converted(loaded, target.name, write_editor_json)
    write_file(target, content)
    return warnings


def _write_starter_files(kind: str, folder: Path, force: bool, notes: list[str]) -> list[str]:
    """Write the files the starter of ``kind`` names (``Starter.files``) in ``folder`` and return their paths;
    one that exists is kept, and noted, unless ``force``."""
    written = []
    for name, text in STARTERS[kind].files.items():
        path = folder / name
        if path.exists() and not force:
            notes.append(f"kept {path.as_posix()}: it exists")
            continue
        write_file(path, text)
        written.append(path.as_posix())
    return written


def _generated_dirs(config_path: Path, ran: Collection[str] = ()) -> list[GeneratedDir]:
    """The output folders the configuration file at ``config_path`` lists, relative to its folder; none
    when there is no such file or it does not load (``build`` reports that). The class of a project's own
    generator is imported only when it is among ``ran``, the generators a build just ran: else its folder is
    ``unknown``."""
    dirs = []
    for output in _outputs(str(config_path)):
        try:
            path = Path(output.output_dir).relative_to(config_path.parent).as_posix()
        except ValueError:  # outside the project: nothing of the project to keep out of searches
            continue
        left_out = _is_own(output) and output.generator not in ran
        try:
            spec = get_generator(output.generator)
            cls = None if left_out else spec.load_class()
            kinds = () if cls is None or cls.extension_file or spec.category in ("web_framework", "frontend") \
                or getattr(cls, "agent_guide", None) else spec.models
        except Exception:  # an unknown generator, or a project's own that does not import: build reports it
            cls = None
        if not (isinstance(cls, type) and issubclass(cls, GeneratorInterface)):
            dirs.append(GeneratedDir(path, unknown=True, left_out=left_out))
            continue
        guide = getattr(cls, "agent_guide", None)
        on = {name: output.options.get(name) is True if name in spec.options else None
              for name in ("tests", "uniform_responses")}
        dirs.append(GeneratedDir(path, cls.extension_file, "gui" in spec.models, on["tests"], on["uniform_responses"],
                                 guide if isinstance(guide, str) and guide.strip() else None,
                                 frontend_extension_file=getattr(cls, "frontend_extension_file", None), kinds=kinds))
    return dirs


def _write_agent_files(folder: Path, warnings: list[str], notes: list[str], advice: str = "") -> list[str]:
    """Write the agent guide and ignore rules in ``folder``; a file that cannot be written is a warning.

    Only in a project: the guide sends the agent to ``besser apply`` and ``besser model``, which read
    ``besser.toml``, so a folder without one gets no guide (and a note saying so, with ``advice``).
    """
    if not (folder / CONFIG_FILENAME).is_file():
        shown = folder.as_posix()
        notes.append(f"no agent guide: {shown} has no {CONFIG_FILENAME} for it to describe{advice}")
        return []
    try:
        return write_agent_files(folder, _generated_dirs(folder / CONFIG_FILENAME), warnings)
    except (OSError, UnicodeDecodeError) as exc:
        warnings.append(f"the agent guide was not written in {folder}: {exc}")
        return []


def new(path: str | None, kind: str = DEFAULT_KIND, force: bool = False, list_kinds: bool = False,
        agent_files: bool = True) -> Result:
    """Write the starter model of ``kind`` to ``path``: a B-UML script, or an editor project for ``.json``.

    With ``agent_files``, also write the agent guide (``AGENTS.md``, imported by ``CLAUDE.md``) and the
    ``.ignore`` rules that keep generated code out of an agent's searches, beside the model, when that
    folder has a ``besser.toml``. A file the model names is written beside it too (``Starter.files``).
    """
    if list_kinds:
        return _starter_list()
    data: dict[str, Any] = {"model": path, "kind": kind}
    if path is None:
        return failure("new", "name the file to write (besser new model.py), or pass --list for the kinds",
                       data=data)
    if kind not in STARTERS:
        return failure("new", f"unknown kind '{kind}'; kinds: {', '.join(STARTERS)}", data=data)
    target = ShownPath(path)
    suffix = target.suffix.lower()
    if suffix not in (".py", ".json"):
        return failure("new", f"a model file is a B-UML .py file or an editor .json project; got {target.name}",
                       data=data)
    if suffix == ".json" and kind in _KINDS_WITHOUT_DIAGRAM:
        return failure("new", f"the editor has no diagram for a {kind} model: write a .py file", data=data)
    if target.exists() and not force:
        return failure("new", f"{target} exists: pass --force to overwrite it", data=data)
    warnings: list[str] = []
    notes: list[str] = []
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with _alone("new", target, data):
            if suffix == ".py":
                write_file(target, starter_source(kind, target.name))
            else:
                warnings = _write_starter_json(kind, starter_source(kind, target.with_suffix(".py").name), target)
        beside = _write_starter_files(kind, target.parent, force, notes)
    except _Stopped as stopped:
        return stopped.result
    except OSError as exc:
        return failure("new", f"cannot write {target}: {exc}", EXIT_FAILED, data, cause=exc)
    advice = " ('besser init' sets one up)" if _init_generator(kind) else ""
    guide_files = _write_agent_files(target.parent, warnings, notes, advice) if agent_files else []
    shown = shell_quoted(target.as_posix())
    brief = f"Wrote a starter {kind} model to {target}"
    if beside:
        brief += f", and the settings it reads, to fill in: {', '.join(beside)}"
    if guide_files:
        brief += f", and the agent guide: {', '.join(guide_files)}"
    lines = [
        f"{brief}. Next:",
        f"  besser validate {shown}",
        f"  besser info {shown}",
    ]
    generator = STARTERS[kind].generator
    if generator:
        lines.append(f"  besser generate {generator} {shown} -o out")
    lines.append(f"  besser schema {kind}          the classes to write it with")
    return Result(command="new", warnings=warnings, notes=notes, files=[target.as_posix(), *beside, *guide_files],
                  data=data, text="\n".join(lines), brief=f"{brief}.")


# The output 'besser init' configures for a domain model: an API a coding agent can test.
_INIT_GENERATOR = {DEFAULT_KIND: "backend"}
_INIT_MODEL = "model.py"
# The options of a new project's output, off by default for older apps: the API's tests are generated (a 'client'
# fixture, a CRUD test per class), POST and PUT answer what GET does, and of the extra routes there are none, or those
# that the pages use.
_INIT_OPTIONS = {"backend": '{ tests = true, uniform_responses = true, extra_routes = "none" }',
                 "web_app": '{ tests = true, uniform_responses = true, extra_routes = "auto" }'}
_INIT_CONFTEST = "conftest.py"


def _init_options(generator: str, root: Path, folder: str) -> str | None:
    """The options of the output ``folder`` of a new project in ``root``; None when its generator has none to set. A web
    app has a name of its own in Docker: every project has it in ``web_app/``, and Compose would give all of them one
    volume. One that is there already keeps the name it has, or none, and so its records."""
    options = _INIT_OPTIONS.get(generator)
    if generator != "web_app":
        return options
    compose = root / folder / "docker-compose.yml"
    if compose.is_file():
        kept = re.search(r'^name: "([a-z0-9_-]+)"$', compose.read_text(encoding="utf-8", errors="replace"), re.M)
        name = kept and kept.group(1)
    else:
        project = root.resolve()
        own = hashlib.sha256(str(project).encode("utf-8", "surrogateescape")).hexdigest()[:6]
        name = f'{re.sub(r"[^a-z0-9]+", "-", project.name.lower()).strip("-") or "app"}-{own}'
    return options.replace(" }", f', docker_name = "{name}" }}') if name else options


# Generators that write API tests (option 'tests'): the folder of their pytest fixtures in the output's dir.
_INIT_TEST_FIXTURES = {"backend": ("tests",), "web_app": ("backend", "tests")}
# What the generated API tests import; 'besser apply' runs them only when all are installed.
_API_TEST_PACKAGES = ("pytest", "fastapi", "httpx")


def _missing_test_packages() -> list[str]:
    """The packages of ``_API_TEST_PACKAGES`` that this interpreter, the one 'besser apply' tests with, lacks."""
    return [name for name in _API_TEST_PACKAGES if importlib.util.find_spec(name) is None]


def _init_generator(kind: str) -> str | None:
    return _INIT_GENERATOR.get(kind) or STARTERS[kind].generator


def _foreign_file(folder: Path, generator_class: type) -> Path | None:
    """A file in ``folder`` that BESSER did not generate, when it holds one and no record of generated code: the
    folder is the user's. The hand-written files the generated code loads (``extensions.py``) may be there
    before the first build; hidden files and caches do not count."""
    if os.path.lexists(folder / regeneration.RECORD_FILENAME):
        return None
    hooks = {getattr(generator_class, name, None) for name in ("extension_file", "frontend_extension_file")}
    for path in folder.rglob("*"):
        inside = path.relative_to(folder)
        if path.is_file() and inside.as_posix() not in hooks \
                and not any(part.startswith(".") or part == "__pycache__" for part in inside.parts):
            return path
    return None


def _free_dir(root: Path, generator: str) -> str:
    """The folder of ``root`` for the output of a new project: named after its ``generator``, or in
    ``generated/`` when that one holds the user's files."""
    cls = get_generator(generator).load_class()
    for name in itertools.chain([generator, f"generated/{generator}"],
                                (f"generated/{generator}_{number}" for number in itertools.count(2))):
        if _output_dir_problem(str(root / name)) is None and _foreign_file(root / name, cls) is None:
            return name


def _init_config(kind: str, root: Path, folder: str | None, can_test: bool = True) -> str | None:
    """The ``besser.toml`` of a new project in ``root`` whose model is of ``kind``, with its output in ``folder``; None
    when no generator reads it.
    An output that can generate its API tests does, and ``test`` runs them unless ``can_test`` is false.
    An output whose generator cannot merge is overwritten, or every build but the first would refuse it."""
    generator = _init_generator(kind)
    if generator is None:
        return None
    tests = generator in _INIT_TEST_FIXTURES
    options = _init_options(generator, root, folder)
    test = 'test = "python -m pytest -q"' if tests and can_test else '# test = "python -m pytest -q"'
    return (f'model = "{_INIT_MODEL}"\n'
            f"{test}   # what 'besser apply' runs after the build\n\n"
            f"[output.{generator}]\n"
            f'generator = "{generator}"\n'
            f'dir = "{folder}"\n'
            + (f"options = {options}\n" if options else "")
            + ("" if get_generator(generator).supports_regenerate else
               "overwrite = true   # a build replaces the files it generates: edits made in them are lost\n"))


def _fixture_imports(config_path: Path) -> list[tuple[OutputConfig, tuple[str, ...]]]:
    """The outputs of the ``besser.toml`` at ``config_path`` that generate their API tests, each with the
    module path of their ``conftest.py`` from the project folder (one whose dir is no importable path is
    left out)."""
    try:
        outputs = load_config(str(config_path))
    except ConfigError:
        return []
    found = []
    for output in outputs:
        folder = _INIT_TEST_FIXTURES.get(output.generator)
        if folder is None or output.options.get("tests") is not True:
            continue
        try:
            parts = (*Path(output.output_dir).relative_to(config_path.parent).parts, *folder)
        except ValueError:  # outside the project
            continue
        if parts and all(part.isidentifier() for part in parts):
            found.append((output, parts))
    return found


def _init_conftest(output_name: str, parts: tuple[str, ...]) -> str:
    """The project's ``conftest.py``: every test of the project gets the ``client`` fixture of the API tests
    the output ``output_name`` generates in the folder ``parts``; before they exist, a test that takes it says what writes them
    (and the project's other tests run)."""
    shown = "/".join((*parts, "conftest.py"))
    return ('"""pytest fixtures for the tests of this project. client: a TestClient on the generated API, on an\n'
            'empty temporary database (see the conftest.py it comes from)."""\n'
            "import os\n\n"
            "import pytest\n\n"
            f"if not os.path.isfile(os.path.join(os.path.dirname(__file__), {', '.join(map(repr, parts))}, "
            "'conftest.py')):\n"
            "    @pytest.fixture\n"
            "    def client():\n"
            f"        pytest.fail(\"{shown} (the client fixture) is written by 'besser apply' from the output \"\n"
            f"                    \"'{output_name}' of besser.toml (option tests = true): run it first. Turned \"\n"
            "                    \"the option off? Change this file too.\", pytrace=False)\n"
            "else:\n"
            f"    from {'.'.join(parts)}.conftest import client  # noqa: F401\n")


def _builds(kind: str, held: set[str]) -> bool:
    """Whether a project of ``kind`` can be set up on a model file that holds models of the kinds ``held``."""
    generator = _init_generator(kind)
    if kind == "gui" and DEFAULT_KIND in held:  # its pages are added next, with 'besser model add-screen'
        return True
    return held.issuperset(get_generator(generator).models) if generator else kind in held


def init(folder: str = ".", kind: str | None = None, empty: bool = False) -> Result:
    """Set ``folder`` up as a BESSER project: a starter model, a ``besser.toml`` that builds it, and the
    agent guide and ignore rules. A model or configuration file that exists is kept, and the
    configuration written for a model that exists is one that reads it. A kind no generator
    reads gets no ``besser.toml``, and so no guide. ``empty``: the model written has nothing in it."""
    root = Path(folder)
    data: dict[str, Any] = {"folder": folder, "kind": kind or DEFAULT_KIND}
    if kind is not None and kind not in STARTERS:
        return failure("init", f"unknown kind '{kind}'; kinds: {', '.join(STARTERS)}", data=data)
    if empty and data["kind"] not in EMPTY:
        return failure("init", f"--empty is for --kind {' and '.join(EMPTY)}: the {kind} model starts from its example",
                       data=data)
    if root.exists() and not root.is_dir():
        return failure("init", f"{root.as_posix()} is a file: init takes the project's folder (default: the current "
                               f"one), and keeps a {_INIT_MODEL} that is there", data=data)
    files: list[str] = []
    notes: list[str] = []
    warnings: list[str] = []
    no_pages = False
    if (root / _INIT_MODEL).is_file() and not (root / CONFIG_FILENAME).exists():
        try:
            held = {model.kind for model in load_models(root / _INIT_MODEL).models}
        except NoModelError:  # not written yet
            held = set()
        except ModelLoadError as exc:
            return failure("init", f"{exc}; besser.toml follows what {_INIT_MODEL} holds: repair it first", data=data,
                           cause=exc)
        # A GUI before the class diagram it shows, and one a generator reads before one none does.
        fits = sorted((other for other in dict.fromkeys(("gui", DEFAULT_KIND, *STARTERS))
                       if other in held and _builds(other, held)), key=lambda other: _init_generator(other) is None)
        if held and kind is not None and not _builds(kind, held):
            return failure("init", f"{(root / _INIT_MODEL).as_posix()} exists and holds no model for --kind {kind} "
                                   f"(it holds: {', '.join(sorted(held))})"
                                   + (f": use --kind {fits[0]}" if fits else ""), data=data)
        kind = kind or next(iter(fits), None)
        no_pages = kind == "gui" and bool(held) and "gui" not in held
    kind = data["kind"] = kind or DEFAULT_KIND
    try:
        root.mkdir(parents=True, exist_ok=True)
        missing = _missing_test_packages()
        generator = _init_generator(kind)
        output_dir = _free_dir(root, generator) if generator else None
        planned = {_INIT_MODEL: EMPTY[kind] if empty and kind in EMPTY else starter_source(kind, _INIT_MODEL),
                   CONFIG_FILENAME: _init_config(kind, root, output_dir, not missing),
                   **STARTERS[kind].files}
        for name, text in planned.items():
            target = root / name
            if text is None:
                notes.append(f"no {name}: no generator reads a {kind} model")
            elif target.exists():
                notes.append(f"kept {target.as_posix()}: it exists")
            else:
                write_file(target, text)
                files.append(target.as_posix())
        # Read from the besser.toml in place, written or kept: importing a fixture it does not generate
        # would break every test of the project.
        fixture = next(iter(_fixture_imports(root / CONFIG_FILENAME)), None)
        conftest = _init_conftest(fixture[0].name, fixture[1]) if fixture else None
        target = root / _INIT_CONFTEST
        if fixture is None:
            if (root / CONFIG_FILENAME).is_file() and (root / CONFIG_FILENAME).as_posix() not in files:
                notes.append(f"no {_INIT_CONFTEST}: no output of {CONFIG_FILENAME} generates the API tests and "
                             "their client fixture (options = { tests = true } on a backend or web_app output)")
        elif target.exists():
            line = f"from {'.'.join(fixture[1])}.conftest import client"
            held = target.read_text(encoding="utf-8", errors="replace")
            notes.append(f"kept {target.as_posix()}: it exists" + (
                "" if line in held else f"; for the generated client fixture add '{line}' to it"))
        else:
            write_file(target, conftest)
            files.append(target.as_posix())
    except OSError as exc:
        return failure("init", f"cannot write in {root}: {exc}", EXIT_FAILED, data, cause=exc)
    files.extend(_write_agent_files(root, warnings, notes))
    brief = f"Set up {root.as_posix()}: wrote {', '.join(files) or 'nothing (all up to date)'}"
    if output_dir != generator and (root / CONFIG_FILENAME).as_posix() in files:
        brief += f"; the generated code goes to {output_dir}/, as {generator}/ holds your own files"
    if missing and (root / CONFIG_FILENAME).as_posix() in files and conftest is not None:
        # The generated tests are configured but 'test' is commented out: 'besser apply' would fail on an import.
        brief += (f"; to run the generated API tests: pip install {' '.join(missing)}, "
                  f"then uncomment 'test' in {CONFIG_FILENAME}")
    if no_pages:
        brief += f"; {_INIT_MODEL} has no page yet: add them with 'besser model add-screen CLASS', then 'besser apply'"
        text = f"{brief}."
    elif empty and (root / _INIT_MODEL).as_posix() in files:
        brief += f"; {_INIT_MODEL} is empty: fill it with 'besser model batch' (see AGENTS.md), then 'besser apply'"
        text = f"{brief}."
    elif (root / CONFIG_FILENAME).is_file():
        text = f"{brief}.\nNext: edit {_INIT_MODEL}, then run 'besser apply' (validate, build, test)."
    else:
        text = f"{brief}.\nNext: edit {_INIT_MODEL}, then run 'besser validate {_INIT_MODEL}'."
    return Result(command="init", warnings=warnings, notes=notes, files=files, data=data, text=text,
                  brief=f"{brief}.")


# ── guide ───────────────────────────────────────────────────────────────────


def guide(topic: str | None = None) -> Result:
    """The guide a coding agent needs to work in a BESSER project: what 'new' and 'init' write to AGENTS.md
    in the current folder (the lines on the GUI model when an output of its besser.toml reads one). Without a
    besser.toml, the kind is read off model.py, which is not executed. With ``topic``, what the guide leaves out
    on it (``guide_topics.TOPICS``)."""
    if topic is not None:
        text = guide_topic(topic, _generated_dirs(Path(CONFIG_FILENAME)))
        return Result(command="guide", data={"topic": topic, "guide": text}, text=text.rstrip("\n"), text_is_result=True)
    model = Path("model.py")
    source = model.read_text(encoding="utf-8", errors="replace") if model.is_file() else ""
    # The package too: the root classes of deployment and uml_deployment have the same name.
    kinds = [kind for kind, root in loading.MODEL_KINDS if re.search(rf"\b{root.__name__}\(", source)
             and re.search(rf"\b{re.escape(schema_module.KIND_PACKAGES[kind])}\b", source)]
    generated = _generated_dirs(Path(CONFIG_FILENAME))
    not_read = [output.path for output in generated if output.unknown]
    # What a generator of the project says of its output is in AGENTS.md since the last build, which ran it.
    known = guide_for(generated, [] if "domain" in kinds else kinds)
    text = not_read and written_guide(Path()) or known
    notes = [f"the guide does not say how the generator of {', '.join(not_read)} works: 'besser build', which runs it, "
             f"adds that to {AGENTS_FILENAME}"] if not_read and text == known else []
    return Result(command="guide", notes=notes, data={"guide": text}, text=text.rstrip("\n"), text_is_result=True)


# ── generators ──────────────────────────────────────────────────────────────


def _option_value_hint(option: Mapping[str, Any]) -> str:
    """How to write the option's value on the command line."""
    choices = option.get("enum") or option.get("items", {}).get("enum")
    if option["type"] == "boolean":
        return "true|false"
    if option["type"] == "array":
        return ",".join(choices) if choices else f"<{option['items']['type']}>,..."
    return "|".join(map(str, choices)) if choices else f"<{option['type']}>"


def _generator_entry(spec: GeneratorSpec) -> dict[str, Any]:
    return {
        "id": spec.id, "summary": spec.summary, "category": spec.category,
        "models": list(spec.models), "options": spec.options,
        "supports_regenerate": _regenerable(spec),
    }


def _generator_text(spec: GeneratorSpec) -> list[str]:
    lines = [f"{spec.id}  [{', '.join(spec.models)}]  {spec.summary}"]
    for name, option in spec.options.items():
        line = f"    --option {name}={_option_value_hint(option)}"
        if "default" in option:
            default = option["default"]
            if isinstance(default, bool):
                default = str(default).lower()
            elif isinstance(default, list):
                default = ",".join(map(str, default))
            line += f"  (default: {default})"
        lines.append(line)
        if option.get("description"):
            lines.append(f"        {option['description']}")
    return lines


def _regenerable(spec: GeneratorSpec) -> bool | None:
    """Whether the generator takes part in ``regenerate``; None for a project's own (named in ``besser.toml``):
    its class says it, and importing that runs the project's code."""
    return None if spec.category == _PROJECT else spec.supports_regenerate


# The category of a generator a besser.toml declares.
_PROJECT = "project"


@dataclasses.dataclass(frozen=True)
class _ProjectGenerator(GeneratorSpec):
    """A generator a ``besser.toml`` declares, imported from ``folder`` when it is given."""

    folder: str | None = None

    def load_class(self) -> type:
        # After what is there: the folder is for the generator's modules, not to stand in for the standard
        # library's or BESSER's. And only now: no other command may find a module of the project there.
        if self.folder is not None and self.folder not in sys.path:
            sys.path.append(self.folder)
        return super().load_class()


@dataclasses.dataclass(frozen=True)
class _OwnGenerator:
    """An output of ``besser.toml`` written by a generator the project declares, with the generator's class."""

    output: OutputConfig
    spec: GeneratorSpec
    cls: type[GeneratorInterface]


def _outputs(config_path: str = CONFIG_FILENAME) -> list[OutputConfig]:
    """The outputs the configuration file lists; none when there is no such file or it does not load."""
    try:
        return load_config(config_path)
    except ConfigError:
        return []


def _is_own(output: OutputConfig) -> bool:
    """Whether the generator of ``output`` is the project's own (``[generator.NAME]``)."""
    try:
        return get_generator(output.generator).category == _PROJECT
    except KeyError:
        return False


def _backends_of(outputs: Sequence[OutputConfig], loaded: LoadedModels, model: LoadedModel) -> list[OutputConfig]:
    """Those of ``outputs`` that generate a backend from ``model`` of the file ``loaded``."""
    found = []
    for output in outputs:
        if output.generator not in _INIT_TEST_FIXTURES or Path(output.model).resolve() != loaded.path.resolve():
            continue
        try:
            if _models_for(get_generator(output.generator), loaded, output.use)[0]["domain"] is model:
                found.append(output)
        except GeneratorInputError:  # build reports it
            continue
    return found


def _backend_routes(outputs: Sequence[OutputConfig], loaded: LoadedModels, model: LoadedModel) -> RouteChoice | None:
    """The routes of the backends that ``outputs`` generate from ``model`` of the file ``loaded``, with those that an app
    keeps; None, for all routes, when one of them has all or there is no backend."""
    choices: list[RouteChoice] = []
    for output in _backends_of(outputs, loaded, model):
        if not {"http_methods", "extra_routes"} & set(output.options):
            return None
        try:
            spec = get_generator(output.generator)
            models = {kind: found.model for kind, found in _models_for(spec, loaded, output.use)[0].items()}
            choice = build_generator(spec.id, models, output.output_dir, parse_options(spec, output.options))._choose_routes()
        except Exception:  # settings that build refuses, or a model too broken for it: validate and build say so
            return None
        if choice is None:
            return None
        choices.append(choice)
    if len(choices) < 2:
        return choices[0] if choices else None
    from besser.generators.backend.route_choice import RouteChoice

    return RouteChoice(
        frozenset().union(*(choice.methods for choice in choices)),
        tuple(dict.fromkeys(itertools.chain(*(choice.core_methods for choice in choices)))),
        frozenset().union(*(choice.groups for choice in choices)), frozenset().union(*(choice.also for choice in choices)))


def _own_generators(hook: str, model_path: Path) -> list[_OwnGenerator]:
    """The outputs of ``besser.toml`` that a generator of the project writes from the file at ``model_path``, when
    it overrides the class method ``hook`` of ``GeneratorInterface``.

    That imports its class, so only for a ``.py`` model, which was executed as well to load it: a model that is
    data runs no code of the project. Where no generator is registered (``besser mcp``) none is imported. One
    that does not import is left out: ``build`` reports it.
    """
    if model_path.suffix.lower() != ".py":
        return []
    found = []
    for output in _outputs():
        if not _is_own(output) or Path(output.model).resolve() != model_path.resolve():
            continue
        spec = get_generator(output.generator)
        try:
            cls = spec.load_class()
        except Exception:  # its class does not import: build reports it
            continue
        if isinstance(cls, type) and issubclass(cls, GeneratorInterface) \
                and getattr(getattr(cls, hook), "__func__", None) is not getattr(GeneratorInterface, hook).__func__:
            found.append(_OwnGenerator(output, spec, cls))
    return found


def _generator_refusals(loaded: LoadedModels, checked: Sequence[_OwnGenerator], warnings: list[str]) -> list[str]:
    """What the project's generators say they cannot generate from the models of ``loaded``
    (``GeneratorInterface.check_model``). A check that
    cannot run (the file lacks a model the generator reads, or the check raises) refuses nothing: the
    second is a warning, the first is ``build``'s to report."""
    refusals = []
    for generator in checked:
        output, spec = generator.output, generator.spec
        try:
            models, _ = _models_for(spec, loaded, output.use)
        except GeneratorInputError:
            continue
        try:
            problems = generator.cls.check_model(*(models[kind].model for kind in spec.models), **output.options)
        except Exception as exc:  # a defect of the project's generator must not lock the model
            warning = (f"the '{spec.id}' generator (output {output.name}) could not check the model: "
                       f"{type(exc).__name__}: {exc}")
            if warning not in warnings:
                warnings.append(warning)
            continue
        refusals += [f"the '{spec.id}' generator (output {output.name}) cannot generate this: {problem}"
                     for problem in problems or ()]
    return refusals


# Why the [generator.NAME] tables of the project's besser.toml were not read, for the command that then
# does not know a generator by name.
_project_generators_error: str | None = None


def register_project_generators(config_path: str = CONFIG_FILENAME) -> None:
    """Register the generators the configuration file at ``config_path`` declares (``[generator.NAME]``), so
    that every command knows them by name. A missing or invalid file registers none: the command that
    reads the file reports it. Nothing is imported until a generator is used. The generators of an
    earlier call are forgotten: the list is that of one project."""
    global _project_generators_error
    clear_registered_generators()
    _project_generators_error = None
    if not os.path.isfile(config_path):
        return
    try:
        declared = load_generators(config_path)
    except ConfigError as exc:
        _project_generators_error = str(exc)
        return
    for generator in declared:
        try:
            register_generator(_ProjectGenerator(
                id=generator.name, class_path=generator.class_path, category=_PROJECT, output_type="zip",
                file_extension=".zip", models=generator.models, extra_options=generator.options,
                label=generator.label or f"{generator.class_path} (this project's generator)",
                folder=None if generator.path is None else os.path.abspath(generator.path),
            ))
        except ValueError:  # the name of one of BESSER's generators: build says so
            continue


def generators() -> Result:
    """List the registered generators with the models they read and their options."""
    lines = ["Generators (id, the models it reads, what it generates):", ""]
    for spec in all_generators():
        lines.extend(_generator_text(spec))
    regenerable = ", ".join(spec.id for spec in all_generators() if _regenerable(spec))
    lines.extend(["", f"'besser regenerate' keeps hand edits with: {regenerable}"])
    own = ", ".join(spec.id for spec in all_generators() if spec.category == _PROJECT)
    if own:
        lines.append(f"and with a generator of this project whose class says 'regenerable = True' (not looked at: {own})")
    return Result(
        command="generators",
        data={"generators": [_generator_entry(spec) for spec in all_generators()]},
        text="\n".join(lines), text_is_result=True,
    )


# ── generate and regenerate ─────────────────────────────────────────────────


# A generator's options as a command gets them: ``name=value`` arguments, or typed values by name.
Options = Mapping[str, Any] | Sequence[str]


def _parse_option_value(name: str, option: Mapping[str, Any], text: str) -> Any:
    """``text`` as the option's type; a comma-separated list for an array."""
    if option["type"] == "boolean":
        if text.lower() not in _BOOLEAN_WORDS:
            raise GeneratorInputError(f"{name} must be true or false, got {text!r}")
        return _BOOLEAN_WORDS[text.lower()]
    if option["type"] == "integer":
        try:
            return int(text)
        except ValueError:
            raise GeneratorInputError(f"{name} must be an integer, got {text!r}") from None
    if option["type"] == "array":
        return [_parse_option_value(name, option["items"], item.strip()) for item in text.split(",") if item.strip()]
    return text


def _typed(name: str, option: Mapping[str, Any], value: Any) -> Any:
    """``value`` of a configuration file or a tool call: as it is when it fits the option, else read as the command line
    reads its text (``java_version = 21``, ``http_methods = "GET, POST"``)."""
    if option_problem(name, option, value) is None:
        return list(value) if option["type"] == "array" else value
    return _parse_option_value(name, option, _option_text(value))


def parse_options(spec: GeneratorSpec, given: Options) -> dict[str, Any]:
    """The generator's options from ``--option name=value`` arguments, or from typed values by name.

    A text is read as the type the option's schema gives it. An unknown name
    keeps its value: ``run_generator`` refuses it, naming the options there are.

    Raises:
        GeneratorInputError: An argument is not ``name=value`` or a value does not parse.
    """
    schema = spec.options
    if isinstance(given, Mapping):
        values, read = list(given.items()), _typed
    else:
        values, read = [], _parse_option_value
        for assignment in given:
            name, separator, text = assignment.partition("=")
            if not separator or not name:
                raise GeneratorInputError(f"--option takes name=value, got {assignment!r}")
            values.append((name, text))
    options: dict[str, Any] = {}
    for name, value in values:
        name = next((option.name for option in spec.declared if name == option.former_name), name) if name not in schema else name
        options[name] = read(name, schema[name], value) if name in schema else value
    return options


def _one_named(loaded: LoadedModels, kind: str, named: list[LoadedModel], use: Sequence[str],
               current: loading.CurrentModel | None) -> tuple[LoadedModel, str]:
    """The one of ``named``, the models of ``kind`` that ``use`` names, to read, and a note when the
    project's current diagram told models of one name apart (empty otherwise).

    Raises:
        GeneratorInputError: ``use`` names several of them, or one name names several and none is current.
    """
    if len(named) == 1:
        return named[0], ""
    used = sorted({name for model in named for name in model.names.intersection(use)})
    which = "; ".join(model.diagram or model.label for model in named)
    if len(used) > 1:
        raise GeneratorInputError(
            f"--use names {len(named)} {kind} models of {loaded.path} ({', '.join(used)}) and a generator reads one"
        )
    if current is not None and any(model is current.model for model in named):
        return current.model, (
            f"{loaded.path} holds {len(named)} {kind} models named {used[0]} ({which}); using "
            f"{current.model.diagram}, the project's current {current.diagram_type}"
        )
    reason = loaded.current_unresolved.get(kind, "it is none of them")
    raise GeneratorInputError(
        f"--use {used[0]} is ambiguous: {loaded.path} holds {len(named)} {kind} models of that name ({which}) "
        f"and the project names no current one to choose ({reason}); rename the diagrams in the editor"
    )


def _models_for(
    spec: GeneratorSpec, loaded: LoadedModels, use: Sequence[str] = (),
) -> tuple[dict[str, LoadedModel], list[str]]:
    """The one model of each kind the generator reads, and notes on the ones picked among several.

    ``use`` names the model to take among several; without it, an editor project's current
    diagram of that kind (``currentDiagramIndices``) is taken, and a note says so.

    Raises:
        GeneratorInputError: The file holds none of a kind, several with none or several of
            them named and no current diagram, or no model with a name of ``use``.
    """
    unknown = [name for name in use if not any(name in model.names for model in loaded.models)]
    if unknown:
        held = ", ".join(model.name for model in loaded.models)
        raise GeneratorInputError(f"{loaded.path} holds no model named {', '.join(unknown)} (it holds: {held})")
    chosen, notes = {}, []
    for kind in spec.models:
        candidates = loaded.of_kind(kind)
        if not candidates:
            held = ", ".join(sorted({model.kind for model in loaded.models}))
            raise GeneratorInputError(
                f"the '{spec.id}' generator reads a {kind} model and {loaded.path} holds none (it holds: {held})"
            )
        if len(candidates) > 1:
            names = ", ".join(model.name for model in candidates)
            named = [model for model in candidates if model.names.intersection(use)]
            current = loaded.current.get(kind)
            if named:
                model, note = _one_named(loaded, kind, named, use, current)
                named = [model]
                notes.extend([note] if note else [])
            elif current is not None:
                named = [current.model]
                notes.append(
                    f"{loaded.path} holds {len(candidates)} {kind} models ({names}); using {current.model.name}, "
                    f"the project's current {current.diagram_type} (--use NAME picks another)"
                )
            if len(named) != 1:
                message = (
                    f"{loaded.path} holds {len(candidates)} {kind} models ({names}) and the '{spec.id}' "
                    "generator reads one: name it with --use NAME"
                )
                if kind in loaded.current_unresolved:
                    message += f" (the project names no current one: {loaded.current_unresolved[kind]})"
                raise GeneratorInputError(message)
            candidates = named
        chosen[kind] = candidates[0]
    return chosen, notes


def _find_generator(command: str, generator_id: str, data: dict[str, Any]) -> GeneratorSpec:
    try:
        spec = get_generator(generator_id)
    except KeyError:
        known = ", ".join(spec.id for spec in all_generators())
        # A generator of the project that is not known because its besser.toml does not load: say that.
        why = f" (the generators of {CONFIG_FILENAME} were not read: {_project_generators_error})" \
            if _project_generators_error else ""
        raise _Stopped(failure(
            command, f"unknown generator '{generator_id}'; available generators: {known}{why}", data=data,
        )) from None
    if spec.category == _PROJECT:
        # A class BESSER did not write, named in besser.toml: a wrong name is the project's to fix, not a
        # defect to print a traceback for.
        try:
            cls = spec.load_class()
        except Exception as exc:
            raise _Stopped(failure(
                command, f"the '{spec.id}' generator of {CONFIG_FILENAME} cannot be loaded: {spec.class_path}: "
                         f"{type(exc).__name__}: {exc} (its 'class' is 'package.module:ClassName', imported from "
                         "its 'path' or from the installed packages)", data=data,
            )) from None
        if not (isinstance(cls, type) and issubclass(cls, GeneratorInterface)):
            raise _Stopped(failure(
                command, f"the '{spec.id}' generator of {CONFIG_FILENAME} is not a generator: {spec.class_path} "
                         "must be a subclass of besser.generators.GeneratorInterface", data=data))
    return spec


@dataclasses.dataclass
class _GeneratorInput:
    """What the generator runs on, as read from the command line."""

    models: dict[str, Any]  # kind -> the model
    options: dict[str, Any]
    warnings: list[str]
    notes: list[str]
    # The model names a later run passes as --use to read the same models (see ``_rerun_use``).
    use: list[str]
    # Which saved or given choice for "People sign in" counts: a warning of a run that went through.
    sign_in: list[str]


# The generators whose option ``accounts`` has people sign in.
_SIGN_IN = ("backend", "web_app")


def _rerun_use(chosen: dict[str, LoadedModel], loaded: LoadedModels, use: Sequence[str]) -> list[str]:
    """The ``--use`` names that make another run read the models of ``chosen``.

    A kind needs one when ``--use`` was given or the file holds several models of it (the
    project's current diagram, picked without ``--use``, may change before the next run), and
    gets one when the name tells the model from the others of its kind.
    """
    names = []
    for kind, model in chosen.items():
        candidates = loaded.of_kind(kind)
        if (use or len(candidates) > 1) and sum(model.name in other.names for other in candidates) == 1:
            names.append(model.name)
    return names


# The providers the terraform generator supports -> what a cluster's settings file holds: Terraform arguments
# it copies.
_PROVIDER_SETTINGS = {
    Provider.google: 'project = "my-gcp-project"',
    Provider.aws: 'access_key = "..." and secret_key = "...", one per line',
}


def _find_cluster_settings(model: DeploymentModel, folder: Path, root: Path | None) -> list[str]:
    """Point each cluster the terraform generator reads at its settings file: a relative ``config_file`` starts
    at ``folder``, the model file's, wherever the command runs. Returns an error per cluster whose file does
    not exist, or is outside ``root`` when one is given: the generator copies its lines to the output."""
    errors = []
    read = [cluster for cluster in model.clusters
            if isinstance(cluster, PublicCluster) and cluster.provider in _PROVIDER_SETTINGS]
    for cluster in sorted(read, key=lambda cluster: cluster.name):
        path = folder / (cluster.config_file or "")
        if root is not None and not path.resolve().is_relative_to(root):
            errors.append(f"cluster '{cluster.name}' reads its provider settings from its config_file "
                          f"{cluster.config_file!r}, which is outside the root {root}")
        elif not path.is_file():
            errors.append(f"cluster '{cluster.name}' reads its provider settings from its config_file "
                          f"{cluster.config_file!r}, which does not exist (looked for {path.absolute()}); "
                          f"write it, with: {_PROVIDER_SETTINGS[cluster.provider]}")
        cluster.config_file = str(path)
    return errors


def _saved_sign_in(spec: GeneratorSpec, loaded: LoadedModels, models: Mapping[str, LoadedModel], options: dict[str, Any],
                   output_dir: str) -> list[str]:
    """Add the choice that the editor project ``loaded`` has saved for "People sign in" to ``options``, unless they have
    one. Returns the line that says which value counts and why; none when nothing was chosen.

    A saved "off" opens no app that asks people to sign in: the generator keeps that. It says itself, after the run, what
    became of the sign-in of an app that is there, so the line says what the app is generated for, not what it does.

    Raises:
        GeneratorInputError: The saved value is neither true nor false.
    """
    from besser.BUML.metamodel.gui.dashboard import login_components
    from besser.generators.backend.sign_in import OPEN_TO_ALL, TURN_OFF, SignIn

    given, saved = options.get("accounts"), loaded.saved_options.get(spec.id, {}).get("accounts")
    if saved is not None:
        check_options(spec, {"accounts": saved})
    if "gui" in models and login_components(models["gui"].model):
        return [] if False not in (given, saved) else [
            "the app is generated to have people sign in, although accounts is false: a page of the model has a login "
            "component, which turns it on"]
    if given is not None:
        return [] if saved in (None, given) or not given and SignIn(None, output_dir, spec.id).asked else [
            f"accounts={str(given).lower()} as given, not the one saved in {loaded.path}: the app is generated "
            + ("to have people sign in" if given else f"without asking people to sign in, and {OPEN_TO_ALL}")]
    if saved:
        options["accounts"] = True
        return [f"the app is generated to have people sign in, as saved in {loaded.path}; the option {TURN_OFF}"]
    if saved is None or SignIn(None, output_dir, spec.id).asked:
        return []
    return [f"people do not sign in, as saved in {loaded.path}, and {OPEN_TO_ALL}; the option accounts=true turns it on"]


def _generator_input(
    command: str, spec: GeneratorSpec, model_path: str, options: Options, use: Sequence[str],
    data: dict[str, Any], root: Path | None = None,
) -> _GeneratorInput:
    """The models the generator reads and its options, refused when the models have errors.

    Adds ``used`` to ``data``: kind -> the name of the model read.

    Raises:
        _Stopped: The file does not load, an option does not parse, a model has validation errors, the
            diagrams of an editor project reference ones it does not hold, or a cluster's settings file
            does not exist or is outside ``root``.
    """
    try:
        options = parse_options(spec, options)
        loaded = load_models(model_path)
        models, notes = _models_for(spec, loaded, use)
        sign_in = _saved_sign_in(spec, loaded, models, options, data["output_dir"]) if spec.id in _SIGN_IN else []
    except (GeneratorInputError, ModelLoadError) as exc:
        raise _Stopped(failure(command, _load_problem(model_path, exc), data=data, cause=exc)) from exc
    data["used"] = {kind: model.name for kind, model in models.items()}

    reports = [_validate_model(model) for model in models.values()]
    warnings = [*loaded.warnings,
                *(f"{report['name']}: {warning}" for report in reports for warning in report["warnings"])]
    errors = [f"{report['name']}: {error}" for report in reports for error in report["errors"]]
    if errors:
        errors.append("nothing was generated: the model has validation errors")
    elif loaded.errors:
        errors = [*loaded.errors, "nothing was generated: the project's diagrams reference elements or diagrams "
                                  "it does not hold"]
    if errors:
        raise _Stopped(Result(command=command, exit_code=EXIT_FAILED, errors=errors, warnings=warnings,
                              notes=notes, data=data))
    if spec.id == "terraform":  # the one generator that opens it
        errors = _find_cluster_settings(models["deployment"].model, loaded.path.parent, root)
        if errors:
            raise _Stopped(Result(command=command, exit_code=EXIT_USAGE, errors=errors, warnings=warnings,
                                  notes=notes, data=data))
    return _GeneratorInput({kind: model.model for kind, model in models.items()}, options, warnings, notes,
                           _rerun_use(models, loaded, use), sign_in)


def _regenerate_command(spec: GeneratorSpec, model_path: str | None, output_dir: str,
                        options: Options, use: Sequence[str], adopt: bool = False) -> str:
    """The ``besser regenerate`` command line for this output, quoted for the shell and for the message.

    ``model_path`` ``None`` is a placeholder for the model to give.
    """
    tail = ["-o", output_dir, *(word for assignment in option_assignments(options) for word in ("--option", assignment)),
            *(word for name in use for word in ("--use", name))]
    if adopt:
        tail.append("--adopt")
    model = "<that model>" if model_path is None else shell_quoted(model_path)
    command = f"besser regenerate {shell_quoted(spec.id)} {model} {' '.join(map(shell_quoted, tail))}"
    return _named(command)


def _named(command: str) -> str:
    """``command`` as a message names it: in single quotes, unless shell quoting is in it."""
    return f'"{command}"' if "'" in command else f"'{command}'"


def _needs_regen_extra() -> str:
    """What a suggested ``regenerate`` needs installed to merge edits, when it is not."""
    return "" if merge_available() else f" (needs {_REGEN_EXTRA})"


def _file_in_the_way(path: Path) -> Path | None:
    """The nearest of ``path``'s parents that exists, when it is not a directory."""
    for parent in path.parents:
        if os.path.lexists(parent):
            return None if parent.is_dir() else parent
    return None


def _output_dir_problem(output_dir: str) -> str | None:
    """Why ``-o`` cannot be the generator's output directory, or ``None`` when it can."""
    folder = Path(output_dir)
    if os.path.lexists(folder) and not folder.is_dir():
        return f"{output_dir} is a file: -o takes a directory"
    blocking = _file_in_the_way(folder)
    if blocking is not None:
        return f"{output_dir} cannot be created: {blocking.as_posix()} is a file"
    return None


def _require_output_dir(command: str, output_dir: str, data: dict[str, Any]) -> None:
    """Raises: _Stopped: ``-o`` names a file, or a path under one."""
    problem = _output_dir_problem(output_dir)
    if problem:
        raise _Stopped(failure(command, problem, data=data))


def _generator_failure(command: str, spec: GeneratorSpec, exc: Exception, warnings: list[str],
                       data: dict[str, Any], notes: list[str]) -> Result:
    """What a raising generator is reported as: its input refused (2), or a failure (1)."""
    if isinstance(exc, GeneratorInputError):
        return Result(command=command, exit_code=EXIT_USAGE, errors=[str(exc)], warnings=warnings, notes=notes,
                      data=data)
    message = f"the '{spec.id}' generator failed: {type(exc).__name__}: {exc}"
    return Result(command=command, exit_code=EXIT_FAILED, errors=[message], warnings=warnings, notes=notes,
                  data=data, traceback=format_traceback(exc))


def _holds_a_file(folder: Path) -> bool:
    return any(path.is_file() for path in folder.rglob("*"))


def _require_no_output(spec: GeneratorSpec, model_path: str, output_dir: str, options: Options,
                       use: Sequence[str], data: dict[str, Any]) -> None:
    """``generate`` overwrites: refuse a folder that holds something, unless ``--force`` says to.

    The models are not loaded yet, so the ``regenerate`` command named gives ``--use`` as it was given.

    Raises:
        _Stopped: The folder has a regeneration record, or is not empty.
    """
    folder = Path(output_dir)
    if (folder / regeneration.RECORD_FILENAME).exists():
        command = _regenerate_command(spec, model_path, output_dir, options, use)
        message = (
            f"{output_dir} holds generated code and the record of it ({regeneration.RECORD_FILENAME}): "
            f"{command} brings it up to the model and keeps hand edits{_needs_regen_extra()}; --force overwrites them"
        )
    elif folder.is_dir() and any(folder.iterdir()):
        message = f"{output_dir} is not empty and generating overwrites what is there: pass --force to overwrite"
        if not spec.supports_regenerate:
            message += f" (the '{spec.id}' generator does not support 'besser regenerate', which keeps hand edits)"
        elif _holds_a_file(folder):
            adopt = _regenerate_command(spec, model_path, output_dir, options, use, adopt=True)
            message += (f", or keep hand edits with 'besser regenerate' (a folder generated without a record needs "
                        f"{adopt} first; see 'besser regenerate --help')")
        else:
            message += ", or keep hand edits with 'besser regenerate' (see 'besser regenerate --help')"
    else:
        return
    raise _Stopped(failure("generate", message, data=data))


def _with_record(spec: GeneratorSpec, output_dir: str, warnings: list[str],
                 run: Callable[[bool], _Outcome]) -> tuple[_Outcome, bool]:
    """``run(record)`` with the record ``regenerate`` merges against, when the generator and the folder
    can take one, and whether it was; a refused record is a warning in ``warnings``."""
    if spec.supports_regenerate:
        try:
            return run(True), True
        except regeneration.NotRecordableError as exc:
            warnings.append(f"{output_dir} gets no {regeneration.RECORD_FILENAME}, so 'besser regenerate' cannot "
                            f"keep the edits made in it: {exc}")
    return run(False), False


def _record_note(spec: GeneratorSpec, model_path: str, output_dir: str, options: Options,
                 given: _GeneratorInput, dry_run: bool) -> str:
    """The note that ``generate`` records its output, naming the ``regenerate`` command that merges into it."""
    record = Path(output_dir, regeneration.RECORD_FILENAME).as_posix()
    command = _regenerate_command(spec, model_path, output_dir, options, given.use)
    if dry_run:
        return (f"would record the output in {record}: {command} would then bring it up to a changed model "
                f"and keep your edits{_needs_regen_extra()}")
    return (f"recorded the output in {record}: {command} brings it up to a changed model and keeps your edits"
            f"{_needs_regen_extra()}")


# How many of the last lines a generator logged or printed a run that writes nothing reports: the reason
# is at the end, and an agent reads every line it is given.
_GENERATOR_SAID_LINES = 10


class _Tee:
    """``target``, a text stream, that also keeps the lines written to it in ``lines``."""

    def __init__(self, target: Any, lines: collections.deque[str]):
        self._target, self._lines, self._partial = target, lines, ""

    def __getattr__(self, name: str) -> Any:  # flush, fileno, isatty, encoding, ...: the target's
        return getattr(self._target, name)

    def write(self, text: str) -> int:
        self._target.write(text)
        *complete, self._partial = (self._partial + text).split("\n")
        self._lines.extend(line for line in complete if line.strip())
        return len(text)

    def close_line(self) -> None:
        """Keep the last line, written without a newline."""
        if self._partial.strip():
            self._lines.append(self._partial)
        self._partial = ""


# What a generator logs of a README it leaves alone: a warning of the result, as a --json caller must know of it.
_KEPT_README = "was not written by BESSER and is kept as it is"


class _LogLines(logging.Handler):
    """Keeps the messages logged at warning level or above; each still reaches standard error as it would
    without this handler (Python's last-resort handler, when no other handler takes it). The one of
    ``_KEPT_README`` goes to ``warnings`` instead, which the command prints."""

    def __init__(self, lines: collections.deque[str], warnings: list[str]):
        super().__init__(logging.WARNING)
        self._lines, self._warnings = lines, warnings

    def _handled_elsewhere(self, name: str) -> bool:
        logger: logging.Logger | None = logging.getLogger(name)
        while logger is not None:
            if any(handler is not self for handler in logger.handlers):
                return True
            logger = logger.parent if logger.propagate else None
        return False

    def emit(self, record: logging.LogRecord) -> None:
        if _KEPT_README in record.getMessage():
            if record.getMessage() not in self._warnings:  # a run repeated without a record says it again
                self._warnings.append(record.getMessage())
            return
        self._lines.extend(line for line in record.getMessage().splitlines() if line.strip())
        if logging.lastResort is not None and not self._handled_elsewhere(record.name):
            logging.lastResort.handle(record)


@contextlib.contextmanager
def _generator_said(warnings: list[str]) -> Iterator[collections.deque[str]]:
    """Send what is printed to standard error (``stdout_to_stderr``) and keep the last lines a generator
    prints or logs (warnings and errors) while it runs, for a run that writes nothing to say why. That it kept
    the user's README is added to ``warnings``."""
    lines: collections.deque[str] = collections.deque(maxlen=_GENERATOR_SAID_LINES)
    handler = _LogLines(lines, warnings)
    root = logging.getLogger()
    with stdout_to_stderr():
        tee = _Tee(sys.stdout, lines)
        root.addHandler(handler)
        try:
            with contextlib.redirect_stdout(tee):
                yield lines
        finally:
            root.removeHandler(handler)
            tee.close_line()


def _wrote_nothing(spec: GeneratorSpec, said: Sequence[str], dry_run: bool) -> str:
    """The error of a run that writes no file, with the reason the generator gave."""
    head = f"the '{spec.id}' generator {'would write' if dry_run else 'wrote'} no file"
    if not said:
        return f"{head}, and printed and logged nothing that says why"
    return f"{head}; the last it printed and logged: {' | '.join(line.strip() for line in said)}"


def _created_by_run(output_dir: str) -> Path | None:
    """The outermost folder of ``output_dir`` that does not exist yet, which a run would create."""
    folder = Path(output_dir)
    missing = None
    for path in (folder, *folder.parents):
        if os.path.lexists(path):
            break
        missing = path
    return missing


def _remove_empty_output(created: Path | None, output_dir: str, recorded: bool, had_record: bool) -> None:
    """Undo what a run that wrote no file left: the record of nothing it wrote, and the folders it created
    when they hold no file."""
    record = Path(output_dir, regeneration.RECORD_FILENAME)
    if recorded and not had_record:
        with contextlib.suppress(FileNotFoundError):
            record.unlink()
    if created is not None and created.is_dir() and not _holds_a_file(created):
        shutil.rmtree(created, ignore_errors=True)


def _generate_dry_run(spec: GeneratorSpec, model_path: str, output_dir: str, options: Options,
                      given: _GeneratorInput, data: dict[str, Any]) -> Result:
    """What ``generate`` would write, by file: new, changed or unchanged. Nothing is written.

    The record is bookkeeping, not output: it is not listed, and ``recorded`` says whether it would be written.
    """
    warnings, notes = given.warnings, given.notes
    try:
        with _choices_said(given), _logged_once(), _generator_said(warnings) as said:
            plan, data["recorded"] = _with_record(spec, output_dir, warnings, lambda record: preview_generator(
                spec.id, given.models, output_dir, given.options, record=record))
    except regeneration.RegenerationError as exc:
        return Result(command="generate", exit_code=EXIT_USAGE, errors=[str(exc)], warnings=warnings, notes=notes,
                      data=data, traceback=format_traceback(exc))
    except Exception as exc:
        return _generator_failure("generate", spec, exc, warnings, data, notes)

    if data["recorded"]:
        plan.pop(regeneration.RECORD_FILENAME, None)
    if not plan:
        data.update(recorded=False, would_write={})
        return Result(command="generate", exit_code=EXIT_FAILED, warnings=warnings, notes=notes, data=data,
                      errors=[_wrote_nothing(spec, said, dry_run=True)])
    if data["recorded"]:
        notes.append(_record_note(spec, model_path, output_dir, options, given, dry_run=True))
    data["would_write"] = {Path(output_dir, rel).as_posix(): status for rel, status in plan.items()}
    if not spec.supports_regenerate and regeneration.CHANGED in plan.values():
        notes.append(f"the '{spec.id}' generator's output differs from run to run for one model, "
                     "so a file can read as changed when the model is not")
    counts = ", ".join(f"{list(plan.values()).count(status)} {status}" for status in _PREVIEW_STATUSES
                       if status in plan.values())
    lines = [_DRY_RUN, f"The '{spec.id}' generator would write {plural(len(plan), 'file')} in {output_dir}"
                       f"{f' ({counts})' if counts else ''}:"]
    width = max((len(status) for status in plan.values()), default=0)
    lines.extend(f"  {status.ljust(width)}  {path}" for path, status in data["would_write"].items())
    return Result(command="generate", warnings=warnings, notes=notes, data=data, text="\n".join(lines))


def generate(generator_id: str, model_path: str, output_dir: str, options: Options,
             use: Sequence[str] = (), force: bool = False, dry_run: bool = False, root: Path | None = None) -> Result:
    """Validate the models the generator reads, then run it into ``output_dir``, recording its output when
    it supports ``regenerate``; with ``dry_run``, say what it would write instead. ``root``: a file the model
    names must be inside it."""
    data: dict[str, Any] = {"generator": generator_id, "model": model_path, "output_dir": output_dir,
                            "dry_run": dry_run, "recorded": False}
    try:
        spec = _find_generator("generate", generator_id, data)
        # A dry run says what the run would do, and that includes these refusals.
        _require_output_dir("generate", output_dir, data)
        if not force:
            _require_no_output(spec, model_path, output_dir, options, use, data)
        given = _generator_input("generate", spec, model_path, options, use, data, root)
    except _Stopped as stopped:
        return stopped.result
    if dry_run:
        return _generate_dry_run(spec, model_path, output_dir, options, given, data)

    warnings, notes = given.warnings, given.notes
    created = _created_by_run(output_dir)
    had_record = Path(output_dir, regeneration.RECORD_FILENAME).exists()
    try:
        with _alone("generate", output_dir, data), _choices_said(given), _logged_once(), \
                _generator_said(warnings) as said:
            written, data["recorded"] = _with_record(spec, output_dir, warnings, lambda record: run_generator(
                spec.id, given.models, output_dir, given.options, record=record))
            if data["recorded"]:
                regeneration.remove_leftovers(output_dir)
    except _Stopped as stopped:
        return stopped.result
    except regeneration.RegenerationError as exc:
        return Result(command="generate", exit_code=EXIT_USAGE, errors=[str(exc)], warnings=warnings, notes=notes,
                      data=data, traceback=format_traceback(exc))
    except Exception as exc:
        return _generator_failure("generate", spec, exc, warnings, data, notes)

    if not written:
        # A generator that skips what it cannot generate logs why and returns: that is not a success, and
        # the reason goes in the result, which a --json caller or an MCP client reads instead of standard error.
        _remove_empty_output(created, output_dir, data["recorded"], had_record)
        data["recorded"] = False
        return Result(command="generate", exit_code=EXIT_FAILED, warnings=warnings, notes=notes, data=data,
                      errors=[_wrote_nothing(spec, said, dry_run=False)])
    if data["recorded"]:
        notes.append(_record_note(spec, model_path, output_dir, options, given, dry_run=False))
    files = [Path(output_dir, path).as_posix() for path in written]
    summary = f"Generated {plural(len(files), 'file')} in {output_dir} with the '{spec.id}' generator"
    lines = [f"{summary}:", *(f"  {path}" for path in files)]
    return Result(command="generate", warnings=warnings, notes=notes, files=files, data=data,
                  text="\n".join(lines), brief=f"{summary}.")


@contextlib.contextmanager
def _choices_said(given: _GeneratorInput) -> Iterator[None]:
    """Add to the warnings of ``given`` which choice for "People sign in" counted, and what the generator says became of the
    sign-in of the app that is there and of what the settings leave out of it, once the run is through: the command
    prints it itself."""
    from besser.generators.backend import route_choice, sign_in

    loggers = (sign_in.logger, route_choice.logger)
    said: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: said.append(record.getMessage())
    propagated = [logger.propagate for logger in loggers]
    for logger in loggers:
        logger.propagate = False
        logger.addHandler(handler)
    try:
        yield
    finally:
        for logger, propagate in zip(loggers, propagated):
            logger.removeHandler(handler)
            logger.propagate = propagate
    given.warnings.extend([*given.sign_in, *dict.fromkeys(said)])


@contextlib.contextmanager
def _logged_once() -> Iterator[None]:
    """Print a line that a generator logs again, as for each page with the same menu, only the first time."""
    said: set[str] = set()

    def is_new(record: logging.LogRecord) -> bool:
        line = record.getMessage()
        return line not in said and not said.add(line)

    printer = logging.lastResort
    if printer is not None:
        printer.addFilter(is_new)
    try:
        yield
    finally:
        if printer is not None:
            printer.removeFilter(is_new)


@contextlib.contextmanager
def _without_regeneration_log() -> Iterator[None]:
    """Mute the warnings ``regenerate()`` logs about its report: the command prints the report itself."""
    logger = logging.getLogger(regeneration.__name__)
    level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        logger.setLevel(level)


# Report list -> what the command says about the files in it, after the run and in a dry run;
# conflicts are errors instead.
_REPORT_WARNINGS = {
    "merged": (
        "the model's changes were merged into your edits; a clean merge can still break, so run your tests",
        "the model's changes would be merged into your edits; a clean merge can still break, so run your tests",
    ),
    "kept_removed_from_model": (
        "the model no longer produces these files and they may hold your work, so they were kept",
        "the model no longer produces these files and they may hold your work, so they would be kept",
    ),
    "kept_as_yours": (
        "this file is yours since you wrote or edited it; it was kept, and is not generated any more",
        "this file is yours since you wrote or edited it; it would be kept, and not generated any more",
    ),
    "not_restored": (
        "you deleted these files and the model changed them; they stay deleted",
        "you deleted these files and the model changes them; they would stay deleted",
    ),
    "not_merged": (
        "these files clash with the model and cannot be merged as text; they were left as they were",
        "these files clash with the model and cannot be merged as text; they would be left as they are",
    ),
    "differs_from_model": (
        "these files differ from this model's output and count as your edits from now on "
        "(a long list usually means it is not the model, or the version of BESSER, they were generated with)",
        "these files differ from this model's output and would count as your edits from then on "
        "(a long list usually means it is not the model, or the version of BESSER, they were generated with)",
    ),
}
# Report list -> its label in the text report. These lists are the files the run changes.
_REPORT_LABELS = {"written": "written", "merged": "merged", "conflicted": "conflict", "deleted": "deleted"}
_CONFLICT_MARKERS = "('<<<<<<< your edit' ... '>>>>>>> generated from your model')"


def _regeneration_refusal(exc: regeneration.RegenerationError, spec: GeneratorSpec, output_dir: str,
                          options: Options, given: _GeneratorInput, rerun: str) -> str:
    """What the command says of a folder ``regenerate()`` refuses: in its own words, with the next step."""
    if isinstance(exc, regeneration.UnrecordedOutputError):
        # 'besser generate' records its output: such a folder was generated by an older BESSER, or otherwise.
        adopt = _regenerate_command(spec, None, output_dir, options, given.use, adopt=True)
        return (f"{output_dir} holds generated files ({exc.named_files()}) but no {regeneration.RECORD_FILENAME}, "
                "so your edits cannot be told from generated code. Record it once with the model those files came "
                f"from, and the version of BESSER that generated them: {adopt}, then regenerate with the changed model.")
    if isinstance(exc, regeneration.ConflictsPendingError):
        paths = ", ".join(Path(output_dir, rel).as_posix() for rel in exc.files)
        holds = "holds" if len(exc.files) == 1 else "hold"
        return (f"{paths} still {holds} the conflict markers of the last regenerate: resolve them "
                f"{_CONFLICT_MARKERS}, then run {rerun} again.")
    if isinstance(exc, regeneration.MergeNeedsPygit2Error):
        paths = ", ".join(Path(output_dir, rel).as_posix() for rel in exc.files)
        return (f"{paths}: your edits and the model's new output change the same file, and merging them needs "
                f"the pygit2 package, which is not installed: {_REGEN_EXTRA}")
    if isinstance(exc, regeneration.AlreadyRecordedError):
        return (f"{output_dir} already has {regeneration.RECORD_FILENAME}: there is nothing to adopt; "
                "run it without --adopt")
    return str(exc)


def regenerate(generator_id: str, model_path: str, output_dir: str, options: Options,
               use: Sequence[str] = (), adopt: bool = False, dry_run: bool = False,
               rerun: str = "regenerate") -> Result:
    """Bring ``output_dir`` up to the model with the generator, keeping the edits made in it.

    ``rerun`` is the command a conflict message says to run again: ``build`` and ``apply`` name themselves.
    """
    data: dict[str, Any] = {"generator": generator_id, "model": model_path, "output_dir": output_dir,
                            "dry_run": dry_run}
    try:
        spec = _find_generator("regenerate", generator_id, data)
        if not spec.supports_regenerate:
            supported = ", ".join(spec.id for spec in all_generators() if _regenerable(spec))
            raise _Stopped(failure(
                "regenerate",
                f"the '{spec.id}' generator does not support regenerate: its output differs from run to run for "
                f"one model, so a merge could not tell a model change from noise. 'besser generate {spec.id} ... "
                f"--force' overwrites the folder instead. Generators that support it: {supported}",
                data=data,
            ))
        _require_output_dir("regenerate", output_dir, data)
        given = _generator_input("regenerate", spec, model_path, options, use, data)
    except _Stopped as stopped:
        return stopped.result
    warnings, notes = given.warnings, given.notes
    recorded_by, running = regeneration.recorded_version(output_dir), get_besser_version()
    if recorded_by is not None and recorded_by != running:
        notes.append(f"{output_dir} was generated with BESSER {recorded_by} and this is BESSER {running}: "
                     "a file can change because the generator did, not only the model")

    try:
        with _alone("regenerate", output_dir, data), stdout_to_stderr(), _without_regeneration_log(), \
                _choices_said(given), _logged_once():
            kept = kept_options(spec.id, output_dir, given.options)
            if kept:
                # The commands that a refusal names have them too.
                options = [*option_assignments(options), *option_assignments(kept)]
                notes.append(f"{output_dir} was generated with {', '.join(options[-len(kept):])}: kept, as "
                             "you gave no other value")
            report = regenerate_generator(spec.id, given.models, output_dir, {**given.options, **kept}, adopt=adopt,
                                          dry_run=dry_run)
            if not dry_run:
                regeneration.remove_leftovers(output_dir)
    except _Stopped as stopped:
        return stopped.result
    except regeneration.RegenerationError as exc:
        message = _regeneration_refusal(exc, spec, output_dir, options, given, rerun)
        return Result(command="regenerate", exit_code=EXIT_USAGE, errors=[message], warnings=warnings, notes=notes,
                      data=data, traceback=format_traceback(exc))
    except Exception as exc:
        return _generator_failure("regenerate", spec, exc, warnings, data, notes)

    # As ``files``: paths under the -o given, not relative to it.
    lists = {
        name: [Path(output_dir, path).as_posix() for path in paths]
        for name, paths in dataclasses.asdict(report).items()
    }
    data.update(lists, adopted=adopt)
    if dry_run:
        # Every file the run would change, with what it would do to it: the key every dry run has.
        data["would_write"] = dict(sorted((path, name) for name in _REPORT_LABELS for path in lists[name]))
    # A dry run reports what the run would do, in the run's own words.
    warnings.extend(
        f"dry run: {would}: {', '.join(lists[name])}" if dry_run else f"{done}: {', '.join(lists[name])}"
        for name, (done, would) in _REPORT_WARNINGS.items() if lists[name]
    )
    if dry_run:
        errors = [f"{path}: your edit and the model change the same lines: regenerate would write conflict "
                  "markers into it" for path in lists["conflicted"]]
    else:
        errors = [
            f"{path}: your edit and the model changed the same lines. Resolve the conflict markers "
            f"{_CONFLICT_MARKERS}, then run {rerun} again"
            for path in lists["conflicted"]
        ]
    if not dry_run:
        warnings.extend(_stale_databases(lists["written"] + lists["merged"]))
    files = [] if dry_run else sorted(lists["written"] + lists["merged"] + lists["conflicted"])
    lines = _regeneration_text(spec, model_path, output_dir, lists, adopt, dry_run)
    return Result(
        command="regenerate", exit_code=EXIT_FAILED if errors else EXIT_OK, errors=errors, warnings=warnings,
        notes=notes, files=files, data=data, text="\n".join(lines),
        # The files merged or in conflict are named by the warnings and errors; a dry run is read for its list.
        brief="" if dry_run else lines[0].rstrip(":"),
    )


def _stale_databases(changed: Sequence[str]) -> list[str]:
    """A warning per SQLite file left beside a backend whose tables just changed. The generated app changes it at its
    next start and keeps the rows, or does not start when they do not fit the model, as after a rename by hand; the
    tests use a database of their own and stay green."""
    warnings = []
    for path in changed:
        if Path(path).name == "sql_alchemy.py":
            stale = sorted(file.as_posix() for file in Path(path).parent.glob("data/*.db") if BACKUP not in file.name)
            if stale:
                warnings.append(f"the tables changed and {', '.join(stale)} still has the earlier ones: at its next "
                                "start the backend changes it and keeps its rows, or stops and says why; after a "
                                "rename by hand, 'besser migrate' keeps its rows")
    return warnings


def _regeneration_text(spec: GeneratorSpec, model_path: str, output_dir: str, lists: dict[str, list[str]],
                       adopt: bool, dry_run: bool) -> list[str]:
    """The report of a regeneration, or of what it would do."""
    changed = [(label, path) for name, label in _REPORT_LABELS.items() for path in lists[name]]
    counts = ", ".join(f"{len(lists[name])} {label}" for name, label in _REPORT_LABELS.items() if lists[name])
    if adopt and dry_run:
        would = (f"{plural(len(changed), 'missing file')} would be written, no other changed" if changed else
                 "no file would change")
        lines = [_DRY_RUN, f"Adopting would record {output_dir} as the '{spec.id}' generator's output for "
                           f"{model_path}; {would}."]
    elif adopt:
        did = (f"{plural(len(changed), 'missing file')} written, no other changed" if changed else
               "no file was changed")
        lines = [f"Recorded {output_dir} as the '{spec.id}' generator's output for {model_path}; {did}. "
                 "'besser regenerate' now keeps the edits made in it."]
    elif changed and dry_run:
        lines = [_DRY_RUN, f"Regenerating {output_dir} with the '{spec.id}' generator would change "
                           f"{plural(len(changed), 'file')} ({counts}):"]
    elif changed:
        lines = [f"Regenerated {output_dir} with the '{spec.id}' generator ({counts}):"]
    elif dry_run:
        lines = [_DRY_RUN, f"{output_dir} is up to date with {model_path}: no file would change."]
    else:
        lines = [f"{output_dir} is up to date with {model_path}: no file changed."]
    if changed:
        width = max(len(label) for label, _ in changed)
        lines.extend(f"  {label.ljust(width)}  {path}" for label, path in changed)
    return lines


# ── convert ─────────────────────────────────────────────────────────────────


def _write_buml(loaded: LoadedModels, output_path: Path) -> list[str]:
    """Write the models as a B-UML project script, as the editor's export does; it has no warnings."""
    from besser.utilities.buml_code_builder.project_builder import project_to_code

    project_to_code(project=loaded.as_project(), file_path=str(output_path))
    return []


# The creation, save and export time of every editor JSON file convert and new write: a fixed time
# (the Unix epoch), so that a file's bytes depend on the model alone.
_EDITOR_JSON_TIMESTAMP = "1970-01-01T00:00:00+00:00"


def write_editor_json(loaded: LoadedModels, output_path: Path) -> list[str]:
    """Write the models as an editor project export; returns the warnings.

    The editor's importer reads the B-UML code the code builder writes, so the
    models go through it: models -> ``project_to_code`` -> ``project_to_json``.
    """
    from besser.utilities.buml_code_builder.project_builder import project_to_code

    from besser.utilities.web_modeling_editor.backend.constants.constants import API_VERSION, TEMP_DIR_PREFIX
    from besser.utilities.web_modeling_editor.backend.services.converters import reproducible_project_to_json

    left_out = [model for model in loaded.models if model.kind in _KINDS_WITHOUT_DIAGRAM]
    if len(left_out) == len(loaded.models):
        kinds = ", ".join(kind for kind, _ in loading.MODEL_KINDS if kind not in _KINDS_WITHOUT_DIAGRAM)
        raise _Stopped(failure(
            "convert", f"{output_path.name} is an editor project, which holds the models the editor has a diagram "
                       f"for ({kinds}), and {loaded.path} holds none of them (it holds: "
                       f"{', '.join(model.label for model in left_out)}): nothing was written; keep it as a .py file",
        ))
    warnings = [f"{model.label} was left out: the editor has no diagram for a {model.kind} model" for model in left_out]
    with tempfile.TemporaryDirectory(prefix=TEMP_DIR_PREFIX) as temp_dir:
        code_path = os.path.join(temp_dir, "project.py")
        project_to_code(project=loaded.as_project(), file_path=code_path)
        repairs: list[str] = []
        # Ids derived from the models and a fixed time, so the same models write the same file.
        project = reproducible_project_to_json(Path(code_path).read_text(encoding="utf-8"), repairs,
                                               timestamp=_EDITOR_JSON_TIMESTAMP)
    warnings.extend(repairs)

    export = {"project": project, "exportedAt": _EDITOR_JSON_TIMESTAMP, "version": API_VERSION}
    text = json.dumps(export, indent=2) + "\n"
    output_path.write_text(text, encoding="utf-8")
    return warnings + _lost_parts(loaded, output_path, text)


def _lost_of_domain(model: DomainModel, written: DomainModel) -> list[str]:
    """The options of the classes, enumerations, associations and constraints, and of what they hold."""
    def by_path(domain: DomainModel) -> dict[str, Any]:
        found = {"the model": domain}
        for owner in sort_by_timestamp([*domain.get_classes(), *domain.get_enumerations(), *domain.associations,
                                        *domain.constraints]):
            found[owner.name] = owner
            for members in ("attributes", "methods", "literals"):
                for member in sort_by_timestamp(getattr(owner, members, ())):
                    found[f"{owner.name}.{member.name}"] = member
                    found.update({f"{owner.name}.{member.name}({parameter.name})": parameter
                                  for parameter in getattr(member, "parameters", ())})
        for association in sort_by_timestamp(domain.associations):
            found.update({f"{association.name}.{end.name}": end for end in sort_by_timestamp(association.ends)})
        return found

    return lost_values(by_path(model), by_path(written))


def _lost_of_circuit(model: QuantumCircuit, written: QuantumCircuit) -> list[str]:
    """``lost_elements``, and what the gates, which have no name, are given. The editor makes some gates another
    class (a CNOT is a controlled X) and all registers one, so the values are compared, not the gates."""
    def values(circuit: QuantumCircuit) -> collections.Counter:
        return collections.Counter((name, value) for operation in circuit.operations
                                   for name in ("theta", "angle", "output_bit")
                                   if (value := getattr(operation, name, None)))

    left = values(model) - values(written)
    return lost_elements(model, written, options=False) + [
        f"{type(operation).__name__} ({name} {value})" for operation in model.operations for name, value in left
        if getattr(operation, name, None) == value]


def _lost_of_process(model: BPMNModel, written: BPMNModel) -> list[str]:
    """``lost_elements``, and the name of a process: the editor's diagram names a pool, not the process in it."""
    names = {process.name for process in written.processes}
    return lost_elements(model, written) + [f"the name of the process {process.name!r}" for process
                                            in sort_by_timestamp(model.processes) if process.name not in names]


def _lost_of_gui(model: GUIModel, written: GUIModel) -> list[str]:
    """What a GUI model says of itself that no page of the editor shows."""
    def names_and_texts(gui: GUIModel) -> tuple[set[str], set[tuple[str, str]], dict[str, str]]:
        elements = [element for module in gui.modules for screen in module.screens for element in view_elements(screen)]
        return ({module.name for module in gui.modules},
                {(element.name, element.description) for element in elements if element.description},
                {element.label: element.name for element in elements if isinstance(element, Link) and element.label})

    # The editor's version of every model is 1.0.
    lost = [f"{name} {value!r}" for name in ("package", "versionCode", "versionName")
            for value in [getattr(model, name)] if str(value).removesuffix(".0") not in ("", "1")
            and value != getattr(written, name)]
    modules, described, links = names_and_texts(model)
    kept, still_described, still_linked = names_and_texts(written)  # the editor gives a link another name
    lost += [f"the name of the module {name!r}" for name in sorted(modules - kept)]
    lost += [f"the description of {name}" for name, _ in sorted(described - still_described)]
    return lost + [f"the text of {name}" for text, name in links.items() if text not in still_linked]


def _lost_parts(loaded: LoadedModels, output_path: Path, text: str) -> list[str]:
    """A warning per model that holds what the editor's diagram does not, read back from it: what the states of an
    agent or a state machine do, the elements ``besser model add-element`` adds, the options of the elements, and
    names no diagram shows."""
    lost_of = {"agent": lost_in, "state_machine": lost_in, **dict.fromkeys(ELEMENT_KINDS, lost_elements),
               "domain": _lost_of_domain, "quantum": _lost_of_circuit, "bpmn": _lost_of_process, "gui": _lost_of_gui}
    models = [model for kind in lost_of for model in loaded.of_kind(kind)]
    if not models:
        return []
    try:
        read_back = loading.load_json_text(output_path, text)
    except ModelLoadError as exc:  # e.g. a state machine without an initial state
        return [f"the file is written, but besser cannot read it back: {exc}"]
    written = {(model.kind, model.model.name): model.model for model in read_back.models}
    return [f"{output_path.name} does not hold all of {model.label}, the editor's diagram has no place for it: "
            + "; ".join(lost) for model in models if (model.kind, model.model.name) in written
            for lost in [lost_of[model.kind](model.model, written[model.kind, model.model.name])] if lost]


#: The parts of a knowledge graph a warning names one by one.
_LOST_SHOWN = 10


_NAME_ONE = ": name it with --use NAME"


def _write_rdf(loaded: LoadedModels, output_path: Path) -> list[str]:
    """Write the file's knowledge graph as RDF: Turtle, or RDF/XML for ``.owl`` and ``.rdf``."""
    from besser.BUML.metamodel.kg import KGNodeConstraint, KGPropertyConstraint
    from besser.BUML.notations.kg_rdf import lost_in_rdf, owl_file_to_knowledge_graph, serialize_knowledge_graph

    graphs = loaded.of_kind("kg")
    if len(graphs) != 1:
        held = ", ".join(model.label for model in loaded.models)
        raise _Stopped(failure(
            "convert", f"{output_path.name} is RDF, which is written from one knowledge graph, and {loaded.path} "
                       f"holds {len(graphs) or 'none'} (it holds: {held}){_NAME_ONE if graphs else ''}",
        ))
    graph = graphs[0]
    # Constraints that all came from one vocabulary go back to it: written in both, they would be read as two.
    sources = {str(node.metadata.get("source")).split("-")[0] for node in graph.model.nodes
               if isinstance(node, (KGNodeConstraint, KGPropertyConstraint))}
    vocab = sources.pop() if sources in ({"owl"}, {"shacl"}) else "both"
    text = serialize_knowledge_graph(graph.model, fmt=_RDF_SERIALIZATIONS[output_path.suffix.lower()], vocab=vocab)
    output_path.write_text(text, encoding="utf-8")
    warnings = [f"{model.label} was left out: RDF is written from the knowledge graph"
                for model in loaded.models if model.kind != "kg"]
    try:
        lost = lost_in_rdf(graph.model, owl_file_to_knowledge_graph(str(output_path)))
    except Exception as exc:  # an IRI with a space, for one: the parsers raise errors of their own
        return [*warnings, f"the file is written, but besser cannot read it back: {type(exc).__name__}: {exc}"]
    if lost:
        shown = lost[:_LOST_SHOWN] + ([f"and {len(lost) - _LOST_SHOWN} more"] if len(lost) > _LOST_SHOWN else [])
        warnings.append(f"{output_path.name} does not hold all of {graph.label}, read back it lacks: {'; '.join(shown)}")
    return warnings


def _write_plantuml(loaded: LoadedModels, output_path: Path) -> list[str]:
    """Write the file's domain model as a PlantUML class diagram."""
    from besser.BUML.notations.structuralPlantUML import domain_model_to_plantuml

    domains = loaded.of_kind("domain")
    if len(domains) != 1:
        held = ", ".join(model.label for model in loaded.models)
        raise _Stopped(failure(
            "convert", f"{output_path.name} is a PlantUML class diagram, which is written from one domain model, and "
                       f"{loaded.path} holds {len(domains) or 'none'} (it holds: {held}){_NAME_ONE if domains else ''}",
        ))
    text, warnings = domain_model_to_plantuml(domains[0].model)
    output_path.write_text(text, encoding="utf-8", newline="\n")
    return [*(f"{model.label} was left out: a PlantUML class diagram is written from the domain model"
              for model in loaded.models if model.kind != "domain"), *warnings]


# Output suffix of an RDF file -> its rdflib serialization.
_RDF_SERIALIZATIONS = {".ttl": "turtle", ".owl": "xml", ".rdf": "xml"}
_PLANTUML_SUFFIXES = import_format("plantuml").suffixes
# Output suffix -> (the format written, the writer). A format is what ``LoadedModels.suffix`` names.
_WRITERS: dict[str, tuple[str, Callable[[LoadedModels, Path], list[str]]]] = {
    ".json": (".json", write_editor_json),
    ".py": (".py", _write_buml),
    **{suffix: ("rdf", _write_rdf) for suffix in _RDF_SERIALIZATIONS},
    **{suffix: ("plantuml", _write_plantuml) for suffix in _PLANTUML_SUFFIXES},
}
_SAME_FORMAT = (
    "convert turns a B-UML .py file into an editor .json project, or a .json export into "
    "a .py file; got {held} -> {target}"
)


def _import_formats_text() -> str:
    return ", ".join(fmt.name for fmt in IMPORT_FORMATS)


def _source_format(inputs: Sequence[str], source_format: str | ImportFormat | None) -> ImportFormat | None:
    """The import format to read ``inputs`` as; ``None`` for a model file (``.py``, ``.json``, standard input).

    Raises:
        ModelLoadError: The inputs are of no format ``convert`` reads, or of several.
    """
    if isinstance(source_format, ImportFormat):
        return source_format
    if source_format is not None:
        return import_format(source_format)
    formats = []
    for value in inputs:
        path = Path(value)
        if value == STDIN or path.suffix.lower() in (".py", ".json"):
            formats.append(None)
        elif path.is_dir():
            raise ModelLoadError(f"{value} is a directory: name what it holds with --from "
                                 f"({', '.join(fmt.name for fmt in IMPORT_FORMATS if fmt.directory)})")
        elif not path.exists():
            raise ModelLoadError(f"{value}: no such file")
        elif path.suffix.lower() in PICTURE_SUFFIXES:
            raise ModelLoadError(f"{value} is a picture: reading one asks a language model and costs money, so it is "
                                 "done only on the command line, with --from image")
        else:
            fmt = format_of(path)
            if fmt is None:
                known = ", ".join(suffix for fmt in IMPORT_FORMATS for suffix in fmt.suffixes)
                raise ModelLoadError(
                    f"{value}: convert reads a B-UML .py file, an editor .json export, or a file to import "
                    f"({known}); name another file's format with --from ({_import_formats_text()})"
                )
            formats.append(fmt)
    if len(inputs) > 1 and (formats[0] is None or not formats[0].several or len(set(formats)) > 1):
        several = ", ".join(fmt.name for fmt in IMPORT_FORMATS if fmt.several)
        raise ModelLoadError(f"convert reads one input; only these formats take several files: {several}")
    return formats[0]


def _derive_class_diagrams(loaded: LoadedModels) -> tuple[LoadedModels, list[str]]:
    """``loaded`` with each knowledge graph replaced by the class diagram derived from it, and the warnings.

    A class diagram with no class or enumeration is left out, with a warning.

    Raises:
        _Stopped: The file holds no knowledge graph, or none gives a class diagram with something in it.
    """
    from besser.BUML.notations.kg_to_buml import kg_to_class_diagram

    graphs = loaded.of_kind("kg")
    if not graphs:
        held = ", ".join(model.label for model in loaded.models)
        raise _Stopped(failure(
            "convert", f"--class-diagram derives a class diagram from a knowledge graph and {loaded.path} "
                       f"holds none (it holds: {held})",
        ))
    models, warnings, empty = [], [], []
    for model in loaded.models:
        if model.kind != "kg":
            models.append(model)
            continue
        result = kg_to_class_diagram(model.model)
        warnings.extend(f"{model.name}: {warning.message}" for warning in result.warnings)
        derived = result.domain_model
        if derived.get_classes() or derived.get_enumerations():
            models.append(LoadedModel(name=derived.name, kind="domain", model=derived))
        else:
            empty.append(model.label)
    if len(empty) == len(graphs):
        raise _Stopped(Result(command="convert", exit_code=EXIT_FAILED, warnings=warnings, errors=[
            f"--class-diagram derived no class or enumeration from {loaded.path} ({', '.join(empty)}): "
            "nothing was written"]))
    warnings.extend(f"{label} was left out: --class-diagram derived no class or enumeration from it"
                    for label in empty)
    # The file's own Project holds the graphs: the models are wrapped in a new one.
    return dataclasses.replace(loaded, models=models, project=None), warnings


def convert(inputs: str | Sequence[str], output_path: str, dry_run: bool = False,
            source_format: str | ImportFormat | None = None, class_diagram: bool = False,
            use: Sequence[str] = ()) -> Result:
    """Convert a model file to another format, or import a file of another notation as a model.

    ``source_format`` is or names the import format of ``inputs`` (see ``besser.cli.importing``) when
    their suffix does not; ``class_diagram`` writes the class diagram derived from each
    knowledge graph instead of the graph; ``use`` names the models to convert (default: all).
    """
    inputs = [inputs] if isinstance(inputs, str) else list(inputs)
    data: dict[str, Any] = {"input": inputs[0], "inputs": inputs, "output": output_path, "dry_run": dry_run}
    source, target = ShownPath(inputs[0]), ShownPath(output_path)
    written_format, write = _WRITERS.get(target.suffix.lower(), (None, None))
    if write is None:
        return failure(
            "convert", f"convert writes a B-UML .py file, an editor .json project, PlantUML from a domain model "
                       f"({', '.join(_PLANTUML_SUFFIXES)}) or RDF from a knowledge graph "
                       f"({', '.join(_RDF_SERIALIZATIONS)}); got {target.name}", data=data,
        )
    problem = _output_file_problem(target)
    if problem:
        return failure("convert", problem, data=data)

    created = None if dry_run else _created_by_run(str(target.parent))
    try:
        fmt = _source_format(inputs, source_format)
        # Refused before the file is loaded (a .py model is executed): there is nothing to convert.
        if fmt is None and not class_diagram and source.suffix.lower() == written_format:
            return failure("convert", _SAME_FORMAT.format(held=source.name, target=target.name)
                           + _code_hint(source, output_path), data=data)
        if fmt is not None and fmt.name == written_format == "plantuml":
            return failure("convert", f"{source.name} is PlantUML already: convert it to a .py or .json model", data=data)
        overwritten = _overwritten_source(inputs, target)
        if overwritten:
            return failure("convert", overwritten, data=data)
        if fmt is None:
            loaded = load_models(inputs[0])
            warnings = list(loaded.warnings)
        else:
            loaded, warnings = import_models(fmt, inputs)
        source = loaded.path
        classes, loaded = loaded.of_kind("domain"), loaded.only(use)
        bound = [model.label for kind in ("gui", "object") for model in loaded.of_kind(kind)]
        if bound and classes and not loaded.of_kind("domain"):
            return failure("convert", f"{', '.join(bound)} refers to the classes of a domain model: name that one with "
                                      f"--use too ({', '.join(model.label for model in classes)})", data=data)
        if class_diagram:
            loaded, derived = _derive_class_diagrams(loaded)
            warnings.extend(derived)
        elif fmt is None and loaded.suffix == written_format:  # standard input: known once it is loaded
            held = "a B-UML script" if loaded.suffix == ".py" else "editor JSON"
            return failure("convert", _SAME_FORMAT.format(held=f"{held} on standard input", target=target.name),
                           data=data)
        if loaded.errors:
            return Result(command="convert", exit_code=EXIT_FAILED, errors=loaded.errors, data=data)
        content, written_warnings = _converted(loaded, target.name, write)
        if dry_run:
            status = _convert_status(target, content)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with _alone("convert", target, data):
                write_file(target, content)
        warnings.extend(written_warnings)
    except _Stopped as stopped:  # a model the target format cannot hold: nothing was written
        _remove_empty_output(created, str(target.parent), recorded=False, had_record=True)
        return dataclasses.replace(stopped.result, data=data)
    except ModelLoadError as exc:
        return failure("convert", f"{exc}{_code_hint(source, output_path)}", data=data, cause=exc)
    except Exception as exc:
        return failure("convert", f"cannot convert {source}: {type(exc).__name__}: {exc}", EXIT_FAILED, data, exc)

    data["models"] = [{"name": model.name, "kind": model.kind, "type": type(model.model).__name__}
                      for model in loaded.models]
    counts = plural(len(loaded.models), "model")
    if dry_run:
        data["would_write"] = {target.as_posix(): status}
        return Result(command="convert", warnings=warnings, data=data,
                      text=f"{_DRY_RUN}\nConverting {source} ({counts}) {_CONVERT_PREVIEW[status].format(target)}")
    return Result(
        command="convert", warnings=warnings, files=[target.as_posix()], data=data,
        text=f"Converted {source} ({counts}) to {target}",
    )


_BUML_IMPORT = re.compile(r"^(from|import) besser\.BUML\b", re.MULTILINE)
# What the classes that 'convert --from code' reads are made with: SQLAlchemy, Django, Pydantic, dataclasses.
_DATA_CLASS = re.compile(r"\b(Column|mapped_column|Mapped|Model|Abstract(Base)?User|BaseModel|SQLModel|dataclass)\b")


def _code_hint(source: Path, output_path: str) -> str:
    """How to import ``source`` when it is Python code with data classes and no B-UML script, to end an error with;
    else nothing."""
    if source.suffix.lower() != ".py" or not source.is_file():
        return ""
    text = source.read_text(encoding="utf-8", errors="replace")
    if _BUML_IMPORT.search(text) or not (re.search(r"^\s*class \w", text, re.MULTILINE) and _DATA_CLASS.search(text)):
        return ""
    command = f"besser convert {shell_quoted(source.parent.as_posix())} -o {shell_quoted(output_path)} --from code"
    return f". {source.name} is no B-UML script: to import the classes of its code, name its folder: {_named(command)}"


def _overwritten_source(inputs: Sequence[str], target: Path) -> str | None:
    """Why ``target`` cannot be written when it is one of the ``inputs``, or a Python file in an input folder
    (what ``--from code`` reads) that is no B-UML model; ``None`` when it can."""
    if not target.is_file():
        return None
    for value in inputs:
        source = Path(value)
        if source.is_file() and source.samefile(target):
            return f"{target.as_posix()} is the file convert reads: name another output with -o"
        if source.is_dir() and target.suffix.lower() == ".py" and target.resolve().is_relative_to(source.resolve()):
            # A model there is what an earlier convert, or 'besser init', wrote.
            if not _BUML_IMPORT.search(target.read_text(encoding="utf-8", errors="replace")):
                return (f"{target.as_posix()} is one of the source files in {source.as_posix()}: name another "
                        "output with -o")
    return None


def _output_file_problem(target: Path) -> str | None:
    """Why ``-o`` cannot be the converted file, or ``None`` when it can."""
    if target.is_dir():
        return f"{target.as_posix()} is a directory: -o takes a file"
    blocking = _file_in_the_way(target)
    if blocking is not None:
        return f"{target.as_posix()} cannot be created: {blocking.as_posix()} is a file"
    return None


# A dry run's status of the target -> what converting would do to it.
_CONVERT_PREVIEW = {
    regeneration.NEW: "would create {}",
    regeneration.CHANGED: "would overwrite {}",
    regeneration.UNCHANGED: "would leave {} as it is: it holds the same",
}


def _converted(loaded: LoadedModels, name: str, write: Callable[[LoadedModels, Path], list[str]],
               ) -> tuple[bytes, list[str]]:
    """What ``write`` makes of the models for a file called ``name``, and its warnings. It writes a scratch file, so
    a conversion that fails halfway leaves the user's file as it was."""
    from besser.utilities.web_modeling_editor.backend.constants.constants import TEMP_DIR_PREFIX

    with tempfile.TemporaryDirectory(prefix=TEMP_DIR_PREFIX) as scratch:
        converted = Path(scratch, name)
        with stdout_to_stderr():
            warnings = write(loaded, converted)
        return converted.read_bytes(), warnings


def _convert_status(target: Path, content: bytes) -> str:
    """What converting would do to ``target``: it is new, changed or unchanged."""
    if not target.exists():
        return regeneration.NEW
    unchanged = target.is_file() and target.read_bytes() == content
    return regeneration.UNCHANGED if unchanged else regeneration.CHANGED


# ── build ───────────────────────────────────────────────────────────────────


def option_assignments(options: Options | None) -> list[str]:
    """Typed options ({name: value}, as a configuration file or a tool call gives them) as the ``name=value``
    arguments of a command line, for a message; a list of such arguments is returned as it is."""
    if options is None:
        return []
    if not isinstance(options, Mapping):
        return list(options)

    return [f"{name}={_option_text(value)}" for name, value in options.items()]


def _option_text(value: Any) -> str:
    """``value`` as the command line writes it."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return ",".join(_option_text(item) for item in value)
    return str(value)


def _build_output(output: OutputConfig, dry_run: bool, rerun: str) -> Result:
    """Generate one output of the configuration: into an empty directory, or over it when the
    output says ``overwrite``; otherwise bring the directory up to the model, keeping the edits made in it."""
    folder = Path(output.output_dir)
    empty = not os.path.lexists(folder) or (folder.is_dir() and not any(folder.iterdir()))
    try:
        spec = get_generator(output.generator)
    except KeyError:  # generate reports it, naming the generators there are
        spec, regenerable = None, False
    else:
        try:
            regenerable = spec.supports_regenerate
        except Exception:
            if spec.category != _PROJECT:
                raise
            regenerable = None  # a project's own whose class does not import: generate reports it
    if empty or output.overwrite or not regenerable:
        result = generate(output.generator, output.model, output.output_dir, output.options, output.use,
                          force=output.overwrite, dry_run=dry_run)
        if result.exit_code == EXIT_USAGE and not empty and not output.overwrite and regenerable is False \
                and spec is not None:
            result.errors.append(f"to overwrite it on every build, set 'overwrite = true' in [output.{output.name}]")
        return result
    foreign = _foreign_file(folder, spec.load_class())
    if foreign is not None:
        adopt = _regenerate_command(spec, None, output.output_dir, output.options, output.use, adopt=True)
        return failure("regenerate", f"{output.output_dir} holds files ({foreign.as_posix()}, ...) and no "
                       f"{regeneration.RECORD_FILENAME}: if they are yours, give [output.{output.name}] another dir; "
                       f"if BESSER generated them, record them once with the model they came from: {adopt}",
                       data={"generator": output.generator, "model": output.model, "output_dir": output.output_dir,
                             "dry_run": dry_run})
    return regenerate(output.generator, output.model, output.output_dir, output.options, output.use, dry_run=dry_run,
                      rerun=rerun)


# What ``_init_conftest`` names: the folder its fixture comes from, and the output.
_CONFTEST_IMPORT = re.compile(r"^ *from ([\w.]+)\.conftest import client\b", re.MULTILINE)
_CONFTEST_OUTPUT = re.compile(r"\"'(.+)' of besser\.toml \(option tests")


def _is_backend(folder: Path) -> bool:
    """Whether ``folder`` holds what the ``backend`` generator wrote, or, before the first build, only the
    hand-written file that backend loads."""
    cls = get_generator("backend").load_class()
    if os.path.lexists(folder / regeneration.RECORD_FILENAME):
        return regeneration.recorded_generator(str(folder)) == cls.__name__
    return (folder / cls.extension_file).is_file() and _foreign_file(folder, cls) is None


def _follow_backend(root: Path, outputs: Sequence[OutputConfig], dry_run: bool, warnings: list[str]) -> dict[str, str]:
    """Bring a generated backend along when ``besser.toml`` gave it another folder (a ``backend`` output that
    became a ``web_app``, say): left behind, it would keep the user's code, and its tests would clash with
    those of the new one. Returns what was moved, by the name of the output it now belongs to.

    Raises:
        OSError, regeneration.RegenerationError: The folder cannot be moved.
    """
    listed = {Path(output.output_dir).resolve() for output in outputs}
    left = [root / name for name in ignored_dirs(root) if (root / name).resolve() not in listed
            and _is_backend(root / name)]
    homes = []
    for output in outputs:
        if output.generator in _INIT_TEST_FIXTURES:
            folder, inside = Path(output.output_dir), "/".join(_INIT_TEST_FIXTURES[output.generator][:-1])
            cls = get_generator(output.generator).load_class()
            if not os.path.lexists(folder / inside) and _output_dir_problem(str(folder)) is None \
                    and not os.path.lexists(folder / regeneration.RECORD_FILENAME) \
                    and _foreign_file(folder, cls) is None:
                homes.append((output, inside, cls.__name__))
    if len(left) == len(homes) == 1 and not Path(homes[0][0].output_dir).resolve().is_relative_to(left[0].resolve()):
        (old,), ((output, inside, class_name),) = left, homes
        new = (Path(output.output_dir) / inside).as_posix()
        if dry_run:
            return {output.name: f"would move {old.as_posix()}/ to {new}/ first"}
        regeneration.move_output(str(old), output.output_dir, inside, class_name)
        return {output.name: f"moved {old.as_posix()}/ to {new}/"}
    warnings.extend(f"{old.as_posix()}/ is no output of {CONFIG_FILENAME} any more: move your own code out of it and "
                    "delete it, or its tests run too" for old in left)
    return {}


def _follow_conftest(config_path: Path, changed: list[str], warnings: list[str]) -> None:
    """Point the ``conftest.py`` that ``init`` wrote at the fixtures ``besser.toml`` generates now, when the ones
    it names are of no output any more. One that is not as ``init`` wrote it is left as it is, with a warning
    when its import fails."""
    path = config_path.parent / _INIT_CONFTEST
    fixtures = _fixture_imports(config_path)
    try:
        text = read_lf(path)
    except UnicodeDecodeError:  # not the one init wrote
        return
    found = _CONFTEST_IMPORT.search(text)
    if not fixtures or found is None or any(found[1] == ".".join(parts) for _, parts in fixtures):
        return
    old, name, (output, parts) = tuple(found[1].split(".")), _CONFTEST_OUTPUT.search(text), fixtures[0]
    written = _init_conftest(name[1], old) if name else None
    if written and written in text:
        update_file(path, text.replace(written, _init_conftest(output.name, parts)), changed)
    elif not config_path.parent.joinpath(*old, _INIT_CONFTEST).is_file():
        warnings.append(f"{path.as_posix()} takes the client fixture from {'/'.join(old)}/, which is gone: "
                        f"take it from {'/'.join(parts)}/")


def _test_clash(config_path: str, outputs: Sequence[OutputConfig]) -> list[str]:
    """What to do when two outputs generate API tests that the test command of ``besser.toml`` runs together:
    their modules (``main_api``, ``test_generated_api``) have the same names, and Python imports a name once."""
    tested = [output for output in outputs
              if output.generator in _INIT_TEST_FIXTURES and output.options.get("tests") is True]
    if len(tested) < 2 or "pytest" not in (load_test_config(config_path).command or ""):
        return []
    backend = next((output for output in tested if output.generator == "backend"), None)
    app = next((output for output in tested if output.generator == "web_app"), None)
    replaced = f"[output.{app.name}] has a backend in it: when it replaces the other one, remove " \
        f"[output.{backend.name}] and its folder. " if backend and app else ""
    return [f"the API tests of {' and '.join(output.name for output in tested)} cannot run in one pytest run, as "
            f"their modules have the same names, so 'besser apply' fails. {replaced}To keep both, set tests = false "
            "in the options of one"]


def build(names: Sequence[str] = (), config_path: str = CONFIG_FILENAME, dry_run: bool = False,
          rerun: str = "besser build") -> Result:
    """Generate the outputs the configuration file lists, or those of ``names``.

    Each is generated as ``generate`` does the first time and as ``regenerate`` does afterwards.
    The exit status is the worst output's; an output that fails does not stop the others.
    ``rerun`` is the command a conflict message says to run again once the markers are resolved.
    """
    data: dict[str, Any] = {"config": config_path, "dry_run": dry_run, "outputs": []}
    try:
        # A build that read an older model must not write over the output of a later one.
        with _alone("build", config_path, data):
            return _build(names, config_path, dry_run, rerun, data)
    except _Stopped as stopped:
        return stopped.result


def _build(names: Sequence[str], config_path: str, dry_run: bool, rerun: str, data: dict[str, Any]) -> Result:
    """``build()``, while no other build of ``config_path`` runs."""
    try:
        outputs = load_config(config_path)
    except ConfigError as exc:
        return failure("build", str(exc), data=data, cause=exc)
    known = [output.name for output in outputs]
    unknown = [name for name in names if name not in known]
    if unknown:
        return failure("build", f"{config_path} has no output named {', '.join(unknown)} (it has: {', '.join(known)})",
                       data=data)
    selected = [output for output in outputs if not names or output.name in names]

    result = Result(command="build", data=data)
    lines: list[str] = []
    briefs: list[str] = []
    traceback = ""
    result.warnings.extend(_test_clash(config_path, outputs))
    # A second configuration beside besser.toml builds its outputs and nothing more: the generated folders the
    # guide, .ignore and conftest.py name, and the backend to bring along, are those of besser.toml.
    project_file = Path(config_path).with_name(CONFIG_FILENAME)
    of_project = not project_file.is_file() or project_file.samefile(config_path)
    moved: dict[str, str] = {}
    try:
        if of_project:
            moved = _follow_backend(Path(config_path).parent, outputs, dry_run, result.warnings)
        if of_project and not dry_run:
            _follow_conftest(Path(config_path), result.files, result.warnings)
    except (OSError, regeneration.RegenerationError) as exc:
        return failure("build", f"the generated code cannot follow {config_path}: {exc}", EXIT_FAILED, data, cause=exc)
    result.notes.extend(said for name, said in moved.items() if name not in {output.name for output in selected})
    for output in selected:
        built = _build_output(output, dry_run, rerun)
        data["outputs"].append({"name": output.name, **built.as_json()})
        result.exit_code = max(result.exit_code, built.exit_code)
        result.errors.extend(f"{output.name}: {error}" for error in built.errors)
        result.warnings.extend(f"{output.name}: {warning}" for warning in built.warnings)
        result.notes.extend(f"{output.name}: {note}" for note in built.notes)
        result.files.extend(built.files)
        traceback += built.traceback
        status = "ok" if built.exit_code == EXIT_OK else "FAILED"
        lines.append(f"[{output.name}] {output.generator}: {output.model} -> {output.output_dir}: {status}")
        said = moved.get(output.name)
        lines.extend(f"  {line}" for line in ([said] if said else []) + built.text.splitlines())
        ok_brief = built.brief.rstrip(".") if built.exit_code == EXIT_OK else ""
        briefs.append(f"[{output.name}] {f'{said}; ' if said else ''}{ok_brief or status}")
    failed = sum(entry["exit_code"] != EXIT_OK for entry in data["outputs"])
    verdict = f"{'FAILED' if failed else 'OK'}: {plural(len(selected), 'output')}, {failed} failed"
    lines.append(verdict)
    if of_project and not dry_run:
        config_file = Path(config_path)
        generated = _generated_dirs(config_file, ran=[output.generator for output in selected])
        updated = sync_ignore(config_file.parent, generated, result.warnings)
        result.files.extend(updated)
        result.notes.extend(f"updated {path}: the generated folders of {config_path}" for path in updated)
        # The guide says what the outputs and their options (tests, uniform_responses) give the agent.
        guide = sync_guide(config_file.parent, generated, result.warnings)
        result.files.extend(guide)
        result.notes.extend(f"updated {path}: the guide follows the outputs of {config_path}" for path in guide)
    result.text = "\n".join(lines)
    # A dry run is read for its list of files.
    result.brief = "" if dry_run else f"{verdict}: {' '.join(briefs)}"
    result.traceback = traceback
    return result


# ── plan ────────────────────────────────────────────────────────────────────


def _planned(output: OutputConfig, entry: Mapping[str, Any]) -> dict[str, Any]:
    """What the build of ``output`` would make, and why (``plan_generator``), given ``entry``, its dry run. A file is
    listed with what the build does to it, by its path as ``dir`` gives it; one that the user deleted is left out.

    Raises:
        _Stopped, GeneratorInputError, regeneration.RegenerationError: As the dry run, which went through.
    """
    spec = get_generator(output.generator)
    given = _generator_input("plan", spec, output.model, output.options, output.use, {"output_dir": output.output_dir})
    regenerated = entry["command"] == "regenerate"
    options = {**given.options, **(kept_options(spec.id, output.output_dir, given.options) if regenerated else {})}
    disabled = logging.root.manager.disable
    logging.disable(logging.CRITICAL)  # the dry run said it
    try:
        with stdout_to_stderr():
            planned = plan_generator(spec.id, given.models, output.output_dir, options)
    finally:
        logging.disable(disabled)

    would = dict(entry["would_write"])
    files = []
    for file in planned["files"]:
        path = Path(output.output_dir, file["path"])
        state = would.pop(path.as_posix(), None)
        if state is None and not path.is_file():
            continue
        files.append({"path": path.as_posix(), "reason": file["reason"], "state":
                      regeneration.UNCHANGED if state is None else file["state"] if state == "written" else state})
    gone = [{"path": path, "reason": "the model and the settings no longer have it", "state": state}
            for path, state in would.items()]
    for package in planned["packages"]:
        package["file"] = Path(output.output_dir, package["file"]).as_posix()
    return {"name": output.name, "generator": output.generator, "output_dir": output.output_dir, **planned,
            "files": gone + files}


def _plan_lines(planned: Mapping[str, Any]) -> list[str]:
    """The text of one ``_planned``: first what goes, or stays although the settings leave it out."""
    lines = [f"[{planned['name']}] {planned['generator']} -> {planned['output_dir']}"]
    for key, said in (("removed", "Would be taken out"),
                      ("kept", "Left out by the options, and kept until you set remove_left_out = true in them")):
        if planned[key]:
            lines.extend([f"  {said}:", *(f"    {what}" for what in planned[key])])
    tables = {
        "file": [(file["state"], file["path"], file["reason"]) for file in planned["files"]],
        "route": [(route["method"], route["path"], route["reason"]) for route in planned["routes"]],
        "package": [(package["name"], package["reason"]) for package in planned["packages"]],
    }
    for noun, rows in tables.items():
        if rows and prints_terse():
            lines.extend([f"  {plural(len(rows), noun)}:", *(f"    {line}" for line in by_reason(noun, rows))])
        elif rows:
            widths = [max(map(len, column)) for column in zip(*rows)]
            lines.append(f"  {plural(len(rows), noun)}:")
            lines.extend("    " + "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()
                         for row in rows)
    return lines


def plan(names: Sequence[str] = (), config_path: str = CONFIG_FILENAME) -> Result:
    """The files, routes and packages that ``build`` with these arguments would make, each with its reason. Writes
    nothing. What ``build`` would refuse or warn of is reported as ``build`` does."""
    result = build(names, config_path, dry_run=True)
    entries = {entry["name"]: entry for entry in result.data["outputs"]}
    planned: list[dict[str, Any]] = []
    for output in _outputs(config_path):
        entry = entries.get(output.name, {})
        # An output with conflicts is planned too: its other files would be written.
        if entry.get("would_write") is None or entry["exit_code"] != EXIT_OK and not entry.get("conflicted"):
            continue
        try:
            planned.append(_planned(output, entry))
        except _Stopped as stopped:
            result.errors.extend(f"{output.name}: {error}" for error in stopped.result.errors)
            result.exit_code = max(result.exit_code, stopped.result.exit_code)
        except Exception as exc:
            failed = _generator_failure("plan", get_generator(output.generator), exc, [], {}, [])
            result.errors.extend(f"{output.name}: {error}" for error in failed.errors)
            result.exit_code, result.traceback = max(result.exit_code, failed.exit_code), failed.traceback
    if any(output["kept"] for output in planned):  # its list is in the text
        result.shown_in_text = frozenset(warning for warning in result.warnings if "remove_left_out=true" in warning)
    result.command, result.data, result.brief = "plan", {"config": config_path, "outputs": planned}, ""
    result.text = "\n".join([_DRY_RUN, *itertools.chain(*map(_plan_lines, planned))]) if planned else ""
    result.text_is_result = True
    return result


# ── apply ───────────────────────────────────────────────────────────────────

# The lines of the test command's output that 'apply' keeps in its JSON, and prints when the tests fail
# without a summary it knows: the end, where pytest, unittest and npm print their summary.
_TEST_TAIL_LINES = 40
# Where pytest lists the failing tests, one line each with its first error line.
_PYTEST_SUMMARY = re.compile(r"^=+ short test summary info =+$")
# The lines that name a failing test, in the output of a runner that prints no such section.
_FAILURE_LINE = re.compile(r"^(FAILED|ERROR|FAIL:|ERROR:|not ok\b)")
# unittest's header of a failing test; its traceback follows, between separator lines.
_UNITTEST_FAILURE = re.compile(r"^(FAIL|ERROR): ")
_UNITTEST_SEPARATOR = re.compile(r"^(={20,}|-{20,})$")
# pytest's error lines ('E   SyntaxError: ...'): the cause, which its one-line summary cuts or leaves out.
_PYTEST_ERROR_LINE = re.compile(r"^E( |$)")
# A test module pytest could not collect for a reason of its own ('import file mismatch') has no such line: the
# cause is the block under this header.
_PYTEST_NOT_COLLECTED = re.compile(r"^_+ ERROR collecting .* _+$")
_PYTEST_NEXT_BLOCK = re.compile(r"^(={3,}|_{3,}|!{3,}) ")
# The header of a failing test in pytest's report, and what ends the part with its traceback. The line between two
# frames of a traceback ('_ _ _') is no header.
_PYTEST_TEST = re.compile(r"^_+ (?!_ )(.+?) _+$")
_PYTEST_TEST_END = re.compile(r"^(={3,} .* ={3,}|-{3,} Captured .* -{3,})$")
# Between the tracebacks of chained exceptions: the last one is that of what the test raised.
_PYTEST_CHAINED = re.compile(r"^(During handling of the above exception|The above exception was the direct cause)")
# Of how many failing tests 'apply' prints the cause, in how many of pytest's error lines, and how wide.
_CAUSES, _CAUSE_LINES, _CAUSE_WIDTH = 3, 3, 200
# How much of those error lines 'apply' prints: the first error or two, not every traceback.
_ERROR_LINES_BYTES = 600
# A test that fails or errors in pytest's short summary: 'FAILED path::test - reason', 'ERROR path'.
_PYTEST_FAILING = re.compile(r"^(?:FAILED|ERROR) (\S+)")
# Colour codes, which a runner can print even to a pipe: matched lines must not carry them.
# pytest's exit status when it collected no test.
_PYTEST_NO_TESTS = 5


def _error_lines(output: list[str]) -> list[str]:
    """pytest's ``E`` lines, or else the text on the first module it could not collect, up to
    ``_ERROR_LINES_BYTES``: what went wrong and where."""
    errors = [line for line in output if _PYTEST_ERROR_LINE.match(line)]
    if not errors:
        block = itertools.dropwhile(lambda line: not _PYTEST_NOT_COLLECTED.match(line), output)
        next(block, None)
        errors = list(itertools.takewhile(lambda line: not _PYTEST_NEXT_BLOCK.match(line), block))
    kept: list[str] = []
    size = 0
    for line in errors:
        size += len(line.encode("utf-8")) + 1
        if size > _ERROR_LINES_BYTES:
            kept.append("E   ...")
            break
        kept.append(line)
    return kept


def _pytest_summary_start(output: list[str]) -> int | None:
    return next((index for index, line in enumerate(output) if _PYTEST_SUMMARY.match(line.strip())), None)


def _causes(output: list[str]) -> list[str]:
    """Why the first ``_CAUSES`` tests failed that pytest reports: under the name of each, the line of the test, the
    line that raised when that is another one (with ``--tb=short`` only this one), and what it raised."""
    headers = [index for index, line in enumerate(output) if _PYTEST_TEST.match(line)]
    causes: list[list[str]] = []
    for start, end in zip(headers, [*headers[1:], len(output)]):
        failing, raised, previous = [], [], ""
        for line in itertools.takewhile(lambda line: not _PYTEST_TEST_END.match(line), output[start + 1:end]):
            if _PYTEST_CHAINED.match(line):
                failing, raised = [], []
            elif _PYTEST_ERROR_LINE.match(line):
                failing = failing or [f">   {previous.strip()}"]
                raised += [line] if line[1:].strip() else []
            elif line.startswith(">"):
                failing.append(line)
            elif line.strip(" ^~"):
                previous = line
        if raised:
            shown = [*dict.fromkeys([failing[0], failing[-1]]), *raised[:_CAUSE_LINES]]
            causes.append([f"{_PYTEST_TEST.match(output[start])[1]}:",
                           *(line if len(line) <= _CAUSE_WIDTH else f"{line[:_CAUSE_WIDTH]}..." for line in shown)])
    return list(itertools.chain(*causes[:_CAUSES]))


def _failing_lines(output: list[str]) -> list[str]:
    """What to print of the output of tests that fail: pytest's short summary (one line per failing test
    and the counts), after the causes of the first ones, or after its first error lines when a module could not be
    collected (the summary line has no cause), or the lines that name a failure and the last line, or else the end
    of the output."""
    start = _pytest_summary_start(output)
    if start is not None:
        summary = output[start + 1:]
        errored = any(line.startswith("ERROR ") for line in summary)
        uncollected = any(_PYTEST_NOT_COLLECTED.match(line) for line in output[:start])
        causes = [] if uncollected else _causes(output[:start])
        return [*(causes or (_error_lines(output[:start]) if errored else [])), *summary]
    failures = []
    for index, line in enumerate(output):
        if _FAILURE_LINE.match(line.strip()):
            failures.append(line)
            if _UNITTEST_FAILURE.match(line):
                failures.extend(_unittest_cause(output[index + 1:]))
    if failures:
        return [*failures, output[-1]] if output[-1] not in failures else failures
    return output[-_TEST_TAIL_LINES:]


def _unittest_cause(block: list[str]) -> list[str]:
    """The exception line of the traceback under one of unittest's 'FAIL:' or 'ERROR:' headers
    ('AssertionError: 1 != 2'), indented under it; nothing when the block has none. Of chained exceptions
    ('During handling of the above exception, ...'), the last traceback's: the one the test raised."""
    in_traceback, cause = False, None
    for line in block[1:]:  # past the dashes under the header
        if _UNITTEST_SEPARATOR.match(line):
            break
        if line.startswith("Traceback "):
            in_traceback, cause = True, None
        elif in_traceback and cause is None and line.strip() and not line[0].isspace():
            cause = line
    return [f"    {cause}"] if cause else []


def _failing_tests(output: list[str]) -> list[str]:
    """The tests pytest's short summary names as failed or in error, in its order."""
    start = _pytest_summary_start(output)
    if start is None:
        return []
    return [match.group(1) for line in output[start + 1:] if (match := _PYTEST_FAILING.match(line))]


def _test_argv(command: str) -> list[str]:
    """The test command as arguments; a leading ``python`` is the interpreter running besser, which has
    BESSER installed and is there when no ``python`` is on the path."""
    words = shlex.shlex(command, posix=True, punctuation_chars=False)
    words.whitespace_split, words.commenters = True, ""
    if os.name == "nt":
        words.escape = ""  # a backslash separates folders: .venv\\Scripts\\python
    argv = list(words)
    if argv and argv[0] in ("python", "python3"):
        argv[0] = sys.executable
    elif argv and os.name == "nt":
        argv[0] = shutil.which(argv[0]) or argv[0]  # 'npm' is npm.cmd, which only a full name starts
    return argv


# Where an output's frontend is, from the output's dir: its 'frontend' folder ('web_app') or the dir ('react').
_FRONTEND_FOLDERS = ("frontend", "")
_VITE_CONFIGS = ("vite.config.ts", "vite.config.js", "vite.config.mts", "vite.config.mjs")
# A line of the TypeScript compiler that names an error: 'src/pages/Book.tsx(12,5): error TS1005: ...'.
_TSC_ERROR = re.compile(r"\berror TS\d+:")
# How many lines of a frontend check that fails 'apply' prints: the first errors, where the cause is.
_FRONTEND_ERROR_LINES = 12


def _frontends(config_path: str) -> list[Path]:
    """The frontend folder of each output that has one: a ``package.json`` beside a ``tsconfig.json``."""
    try:
        outputs = load_config(config_path)
    except ConfigError:  # build read the same file: only a change in between gets here
        return []
    found = []
    for output in outputs:
        for folder in _FRONTEND_FOLDERS:
            path = Path(output.output_dir) / folder
            if (path / "package.json").is_file() and (path / "tsconfig.json").is_file():
                found.append(path)
                break
    return found


def _frontend_checks(frontend: Path, build_dir: str) -> list[tuple[str, list[str]]]:
    """The checks ``frontend`` can run with the packages installed in it, as (name, command): the TypeScript
    compiler without output, then a Vite build into ``build_dir`` (an import or a syntax error that the
    browser would show as a blank page stops it)."""
    tools = str((frontend / "node_modules" / ".bin").resolve())
    checks = []
    tsc = shutil.which("tsc", path=tools)
    if tsc:
        checks.append(("type-check", [tsc, "--noEmit", "-p", "."]))
    vite = shutil.which("vite", path=tools)
    if vite and any((frontend / name).is_file() for name in _VITE_CONFIGS):
        checks.append(("build", [vite, "build", "--logLevel", "error", "--emptyOutDir", "--outDir", build_dir]))
    return checks


def _frontend_error_lines(name: str, output: list[str]) -> list[str]:
    """What to print of a frontend check that fails: the compiler's error lines, or the lines the build
    printed, the first ``_FRONTEND_ERROR_LINES`` of them."""
    lines = [line for line in output if _TSC_ERROR.search(line)] if name == "type-check" else []
    lines = lines or [line for line in output if line.strip()]
    more = len(lines) - _FRONTEND_ERROR_LINES
    return [*lines[:_FRONTEND_ERROR_LINES], f"... {more} more lines"] if more > 0 else lines


def _check_frontends(config_path: str, timeout: float, notes: list[str], check: bool) -> list[dict[str, Any]]:
    """Install the packages that a build added to a frontend with installed ones, which its page may be open and
    need, then with ``check`` type-check and build it: every output that has one, up to the first step that fails.
    One record per step run (dir, check, exit_code: None when it timed out, output). A frontend whose
    packages are not installed is not checked, and a note in ``notes`` says so."""
    records: list[dict[str, Any]] = []
    for frontend in _frontends(config_path):
        where = frontend.as_posix()
        with tempfile.TemporaryDirectory(prefix="besser-frontend-") as build_dir:
            checks = _frontend_checks(frontend, build_dir) if check else []
            if has_new_packages(frontend):
                checks.insert(0, ("install", [shutil.which("npm") or "npm", *NPM_INSTALL]))
            if check and not checks:
                notes.append(f"frontend not checked: no packages in {where} (run 'npm install' there)")
                continue
            for name, argv in checks:
                try:
                    returncode, printed = run_bounded(argv, frontend, timeout)
                except OSError as exc:
                    notes.append(f"frontend not checked: cannot run the {name} of {where}: {exc}")
                    continue
                output = ANSI.sub("", printed).strip().splitlines()
                records.append({"dir": where, "check": name, "exit_code": returncode,
                                "output": _frontend_error_lines(name, output) if returncode != 0 else []})
                if returncode != 0:
                    return records
                if name == "install":
                    # A dev server that runs read the new pages before their packages: this restarts it, and the
                    # pages that are open load again.
                    for config in (frontend / file for file in _VITE_CONFIGS):
                        if config.is_file():
                            config.touch()
    return records


def apply(config_path: str = CONFIG_FILENAME) -> Result:
    """Build every output of the configuration file, check its frontend, then run its ``test`` command: one
    call per model change.

    The build validates each model first and generates nothing from one with errors. After a build that
    succeeded, a generated frontend whose packages are installed is type-checked and built (unless
    ``frontend_check`` is false): its first errors fail the command before the tests. The tests run from
    the configuration file's folder, without a shell and without besser's standard input, for at most
    ``test_timeout`` seconds. The one-line report always ends with what the tests did.
    """
    built = build((), config_path=config_path, rerun="besser apply")
    result = dataclasses.replace(built, command="apply")
    result.data = {**built.data, "frontend": None, "test": None}
    if built.exit_code != EXIT_OK:
        return result
    try:
        test = load_test_config(config_path)
    except ConfigError as exc:  # build read the same file: only a change in between gets here
        return _tests_not_run(result, built, str(exc), EXIT_USAGE, exc)
    command, config_name = test.command, Path(config_path).name
    # In the one line of every outcome: the app starts and its tests pass without the rule.
    for said in _rules_not_run(config_path):
        result.notes.append(said)
        built = dataclasses.replace(built, text=f"{built.text}\n{said}", brief=f"{built.brief}; {said}")
    noted = len(result.notes)
    checks = _check_frontends(config_path, test.timeout, result.notes, test.frontend_check)
    result.data["frontend"] = checks or None
    if checks and checks[-1]["exit_code"] != 0:
        return _frontend_failed(result, built, checks[-1], test.timeout, config_name)
    unchecked = result.notes[noted:]
    if unchecked:
        # In the one line too: the notes are not printed without -v, and an unchecked page is the
        # case this check exists for.
        said = "; ".join(unchecked)
        built = dataclasses.replace(built, text=f"{built.text}\n{said}", brief=f"{built.brief}; {said}")
    elif checks and test.frontend_check:
        built = dataclasses.replace(built, text=f"{built.text}\nfrontend: ok", brief=f"{built.brief}; frontend: ok")
    if command is None:
        result.notes.append(f"no tests run: {config_path} has no 'test' command")
        return _with_tests(result, built, f"none (set 'test' in {config_name})")
    try:
        returncode, printed = run_bounded(_test_argv(command), Path(config_path).parent, test.timeout)
    except (OSError, ValueError) as exc:
        return _tests_not_run(result, built, f"cannot run the test command '{command}': {exc}", EXIT_FAILED, exc)
    output = ANSI.sub("", printed).strip().splitlines()
    tail = output[-_TEST_TAIL_LINES:]
    result.data["test"] = {"command": command, "exit_code": returncode, "timed_out": returncode is None,
                           "output_tail": tail, "failing": _failing_tests(output)}
    if returncode is None:
        result.exit_code = EXIT_FAILED
        error = (f"the tests timed out after {test.timeout:g} s (test_timeout in {config_name}) and were stopped, "
                 f"with the processes they started: {command}")
        result.errors.append(error)
        result.text = f"FAILED: {error}; build {built.brief}"
        # The FAILED line says it: the error, for --json, is not printed a second time on standard error.
        result.shown_in_text = frozenset({error})
        result.brief = ""
        return result
    if returncode == _PYTEST_NO_TESTS and "pytest" in command:
        return _with_tests(result, built, "none collected")
    if returncode != 0:
        result.exit_code = EXIT_FAILED
        error = f"the tests failed (exit status {returncode}): {command}"
        result.errors.append(error)
        result.text = "\n".join([*_failing_lines(output), *_packages_missing(config_path, output),
                                 f"FAILED: tests (exit status {returncode}); build {built.brief}"])
        # The FAILED line says it: the error, for --json, is not printed a second time on standard error.
        result.shown_in_text = frozenset({error})
        result.brief = ""
        return result
    return _with_tests(result, built, tail[-1].strip() if tail else "no output")


def _frontend_failed(result: Result, built: Result, check: dict[str, Any], timeout: float,
                     config_name: str) -> Result:
    """``result`` failed on a frontend check: its first error lines, then one FAILED line; no test ran."""
    what = f"frontend {check['check']} in {check['dir']}"
    status = (f"timed out after {timeout:g} s: test_timeout in {config_name}" if check["exit_code"] is None
              else f"exit status {check['exit_code']}")
    error = f"the {what} failed ({status})"
    result.exit_code = EXIT_FAILED
    result.errors.append(error)
    result.text = "\n".join([*check["output"], f"FAILED: {what} ({status}); tests not run; build {built.brief}"])
    # The FAILED line says it: the error, for --json, is not printed a second time on standard error.
    result.shown_in_text = frozenset({error})
    result.brief = ""
    return result


def _packages_missing(config_path: str, output: list[str]) -> list[str]:
    """What to install when the tests do not find a module, and a ``requirements.txt`` of the outputs has packages that
    the Python running besser, and so the tests, lacks."""
    if not any("No module named" in line for line in output):
        return []
    import importlib.metadata  # slow to load, and every command would

    said = []
    for file in (Path(output.output_dir, folder, "requirements.txt") for output in load_config(config_path)
                 for folder in ("", "backend")):
        missing = []
        for line in file.read_text(encoding="utf-8").splitlines() if file.is_file() else ():
            if name := re.match(r"[\w.-]+", line):
                try:
                    importlib.metadata.version(name[0])
                except importlib.metadata.PackageNotFoundError:
                    missing.append(name[0])
        if missing:
            said.append(f"the tests need {', '.join(missing)}: {shell_quoted(sys.executable)} -m pip install -r "
                        f"{shell_quoted(file.as_posix())}")
    return said


def _rules_not_run(config_path: str) -> list[str]:
    """What to say of the functions of each output that are written as rules and do not run, and where they are: those of
    a class the model does not have, and those with other parameters than the app gives."""
    from besser.generators.backend.api_generator import rules_with_other_parameters, rules_without_class

    folders = [folder for output in load_config(config_path)
               for folder in (Path(output.output_dir), Path(output.output_dir, "backend"))]
    lost = [f"{name} ({(folder / file).as_posix()}:{line})" for folder in folders
            for file, line, name in rules_without_class(str(folder))]
    other = [f"{name} ({(folder / file).as_posix()}:{line}) works as def {name}{works}" for folder in folders
             for file, line, name, works in rules_with_other_parameters(str(folder))]
    said = []
    if lost:
        said.append(f"not run, as the model has no such class: {', '.join(lost)}; name each after the class it is for, or "
                    "delete it (a helper can stay)")
    if other:
        said.append(f"not run, because of the parameters: {', '.join(other)}" + (
            "; 'before' needs a second parameter with db or session in its name" if any("before)" in one for one in other) else "")
            + " (a helper can stay)")
    return said


def _tests_not_run(result: Result, built: Result, error: str, exit_code: int, cause: BaseException) -> Result:
    """``result`` failed with ``error`` before the tests ran: the build's files, notes and report are kept."""
    result.exit_code = exit_code
    result.errors.append(error)
    result.traceback = format_traceback(cause)
    result.text = f"{built.text}\nFAILED: tests not run"
    result.brief = f"FAILED: tests not run; build {built.brief}"
    return result


def _with_tests(result: Result, built: Result, outcome: str) -> Result:
    """``result`` whose report, and its one line, end with what the tests did."""
    result.text = f"{built.text}\ntests: {outcome}"
    result.brief = f"{built.brief}; tests: {outcome}"
    return result


# ── model ───────────────────────────────────────────────────────────────────

# The model file 'besser model' edits when none is named and there is no besser.toml naming one.
DEFAULT_MODEL_FILE = "model.py"


def default_model_path(config_path: str = CONFIG_FILENAME) -> str:
    """The model file of ``besser.toml`` when it names one, else ``model.py``, also without a ``besser.toml``.

    Raises:
        ConfigError: The file has a mistake, so the model it means is not known for sure.
    """
    if not os.path.lexists(config_path):
        return DEFAULT_MODEL_FILE
    with contextlib.suppress(NoOutputError):
        load_config(config_path)
    return load_default_model(config_path) or DEFAULT_MODEL_FILE


def _read_model_text(path: Path) -> str:
    if path.is_dir():
        raise _Stopped(failure("model", f"{path} is a directory: name the model file with -f FILE"))
    if not path.exists():
        raise _Stopped(failure("model", f"{path}: no such file; name the model file with -f FILE"))
    try:
        return path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise _Stopped(failure("model", f"{path}: cannot be read as UTF-8 text: {exc}")) from exc


# Hand-written code is searched in files of these kinds, outside these folders.
_CODE_SUFFIXES = (".py", ".ts", ".tsx", ".js", ".jsx")
_SKIPPED_FOLDERS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".pytest_cache"}
_MAX_LEFT_BEHIND = 20
# Lines with the word of a renamed or removed member but not its class: up to this many are printed, more are counted
# (``id`` is a word of every file).
_MAX_UNCERTAIN = 5


def _is_other_model(text: str, model_module: str) -> bool:
    """Whether ``text`` is a B-UML model file (it builds a model) that takes nothing from ``model_module``: its
    elements are its own, whatever their names."""
    models = "|".join(model_class.__name__ for _, model_class in loading.MODEL_KINDS)
    return bool(re.search(r"^from besser\.BUML\.metamodel\b", text, re.M)
                and re.search(rf"^\w[^\n]*=\s*({models})\(", text, re.M)
                and not re.search(rf"^(from|import) {re.escape(model_module)}\b", text, re.M))


def _owner_pattern(path: str, model: DomainModel | None) -> re.Pattern[str]:
    """What names the owner of the member ``path`` in code, as a word or part of one (``Book``, ``new_book``,
    ``bookApi``, ``/book/``): its class or a subclass; for an association end, a class it links."""
    owner = path.split(".")[0]
    names = {owner}
    if model is not None:
        element = model.get_type_by_name(owner)
        if isinstance(element, Class):
            names |= {cls.name for cls in element.all_specializations()}
        names |= {end.type.name for a in model.associations if a.name == owner for end in a.ends}
    spelled = {form for name in names for word in (name, _plural(name))
               for form in (word, _snake(word), word.lower(), _snake(word).upper())}
    return _part_of_a_word(spelled)


def _part_of_a_word(names: Iterable[str]) -> re.Pattern[str]:
    return re.compile(rf"(?:(?<![A-Za-z])|(?<=[a-z])(?=[A-Z]))(?:{_any_of(names)})(?![a-z])")


def _any_of(words: Iterable[str]) -> str:
    return "|".join(map(re.escape, sorted(words)))


# What a generated file defines for other files: 'def create_invoice', 'export const invoiceApi', 'invoice_tag = Table('.
_DEFINED = re.compile(r"^(?:export )?(?:async )?(?:(?:def|class|function|const|type|interface) (\w+)|(\w+) = )", re.M)


def _tied_pattern(path: str, model: DomainModel | None, generated: Iterable[str]) -> re.Pattern[str]:
    """What in code goes with the name of the element ``path``: the name, the names that the ``generated`` files define
    with it (``create_invoice``, ``invoiceApi``), and those that are made from it. For a class these are words that
    begin or go on with it (``InvoiceCreate``, ``check_Invoice``), its page, its route, its key in an answer
    (``"invoice"``), its router and its table; for a member its keys in the API (``customer_id``, ``due_from``)."""
    name = path.rsplit(".", 1)[-1]
    spelled = {name, name.lower(), _snake(name)}
    part = _part_of_a_word(spelled)
    defined = {word for text in generated for match in _DEFINED.finditer(text) if part.search(word := match[1] or match[2])}
    ways = [rf"\b(?:{_any_of(defined - spelled | {name})})\b"]
    if "." in path:
        ways.append(rf"\b{re.escape(name)}_(?:ids?|from|to)\b")
    else:
        ways.append(rf"(?<![A-Za-z]){re.escape(name)}(?![a-z])")
        others = {model.name, *(e.name for e in (*model.get_enumerations(), *model.associations))} if model else ()
        if name not in others:
            word = f"(?:{_any_of(spelled - {name} or spelled)})"
            ways += [rf"(?<![A-Za-z]){re.escape(_plural(name))}(?![a-z])", rf"/{word}(?![\w-])", rf"(?P<quote>[\"'`]){word}(?P=quote)",
                     rf"\brouters\b.*\b{word}\b", rf"\b(?i:from|join|into|update)\s+{word}\b"]
    return re.compile("|".join(ways))


def _left_behind(model_path: Path, operations: Sequence[Operation], model: DomainModel | None = None) -> list[str]:
    """One warning per rename or removal whose old name hand-written code still uses: the files and lines,
    so that nobody has to search for them. ``model``: the domain model before them. What a ``.besser_generated.json``
    records as generated, and model files, this one or another, are not hand-written code; a line that somebody
    wrote into a generated file is."""
    names = []
    for operation in operations:
        if operation.name in ("rename", "remove"):
            path = str(operation.args["path"])
            names.append((path, path.rsplit(".", 1)[-1], "." not in path))
    if not names:
        return []
    root = model_path.resolve().parent
    generated: dict[Path, str] = {}
    files: list[Path] = []
    for folder, folders, entries in os.walk(root):
        folders[:] = [name for name in folders if name not in _SKIPPED_FOLDERS]
        if regeneration.RECORD_FILENAME in entries:
            with contextlib.suppress(OSError, ValueError):
                record = json.loads(Path(folder, regeneration.RECORD_FILENAME).read_text(encoding="utf-8"))
                generated.update((Path(folder, rel).resolve(), text) for rel, text in record.get("files", {}).items()
                                 if rel.endswith(_CODE_SUFFIXES))
        files += [Path(folder, name) for name in entries if name.endswith(_CODE_SUFFIXES)]
    warnings = []
    for path, name, is_type in names:
        once: dict[str, list[str]] = {}  # the line numbers of each OLD_RECORDS_FILENAME
        pattern = _tied_pattern(path, model, generated.values())
        owner = None if is_type else _owner_pattern(path, model)
        found = []
        uncertain: list[tuple[str, str]] = []  # (file, line), of a member's word on a line that does not name its class
        for file in sorted(files):
            if file.resolve() == model_path.resolve():
                continue
            written = set(generated.get(file.resolve(), "").splitlines())
            with contextlib.suppress(OSError, UnicodeDecodeError):
                text = file.read_text(encoding="utf-8")
                if _is_other_model(text, model_path.stem):
                    continue
                where = file.relative_to(root).as_posix()
                if file.name == OLD_RECORDS_FILENAME:
                    lines = [str(number) for number, line in enumerate(text.splitlines(), 1) if pattern.search(line)]
                    if lines:
                        once[where] = lines
                    continue
                for number, line in enumerate(text.splitlines(), 1):
                    if line not in written and pattern.search(line):
                        shown = f"{where}:{number}: {_cut(line.strip())}"
                        if owner is None or owner.search(line):
                            found.append(shown)
                        else:
                            uncertain.append((where, shown))
        if len(uncertain) <= _MAX_UNCERTAIN:
            found += [shown for _, shown in uncertain]
            uncertain = []
        if found:
            # The lines themselves: with only their numbers, the next thing done was to print them.
            more = [f"and {len(found) - _MAX_LEFT_BEHIND} more lines"] if len(found) > _MAX_LEFT_BEHIND else []
            warnings.append("\n  ".join([f"hand-written code still names {path}, on these lines:",
                                         *found[:_MAX_LEFT_BEHIND], *more]))
        if uncertain:
            counts = collections.Counter(where for where, _ in uncertain)
            in_files = ", ".join(f"{where} ({count})" for where, count in counts.most_common(_MAX_UNCERTAIN))
            others = f" and {len(counts) - _MAX_UNCERTAIN} more files" if len(counts) > _MAX_UNCERTAIN else ""
            warnings.append(f"{len(uncertain)} {'more ' if found else ''}hand-written lines have the word '{name}' but "
                            f"do not name {path.split('.')[0]}, so they may be about something else: {in_files}{others}")
        # Not with the lines to change: the file runs once for each content.
        warnings += [f"{where} has the word '{name}' too, on line {', '.join(lines)}. If it has run, leave it as it is or "
                     "remove it: changed, it runs again on records that it has converted. Change it only if it has not "
                     "run yet" for where, lines in once.items()]
    return warnings


def _errors_of(loaded: LoadedModels, kinds: Iterable[str], use: Sequence[str]) -> list[str]:
    """The validation errors of the file's model of each of ``kinds`` (none for a kind it has no model of)."""
    return [error for kind in kinds if loaded.of_kind(kind)
            for error in _validate_model(pick_model(loaded, use, kind))["errors"]]


def _with_their_line(errors: Sequence[str], operations: Sequence[Operation],
                     errors_by_step: Sequence[Sequence[str]]) -> list[str]:
    """Each of ``errors`` after the line of the batch it is there since: the model may be invalid between two
    lines, so it is only known at the end which errors stay."""
    named = []
    for error in errors:
        without = [step for step, found in enumerate(errors_by_step) if error not in found]
        named.append(f"{operations[without[-1] + 1 if without else 0].line}: {error}")
    return named


def _agent_refusals(agent: Agent) -> list[str]:
    """Why the ``agent`` generator cannot write an agent that runs from this model (two elements that get one
    name in its code): known at the change, not when the agent starts."""
    level = logging.root.manager.disable
    logging.disable(logging.CRITICAL)  # what it logs is for a build
    try:
        return get_generator("agent").load_class().check_model(agent)
    finally:
        logging.disable(level)


def _not_built(path: Path, kind: str, what: str, generator: str) -> list[str]:
    """A warning when ``besser.toml`` has no output that builds the model of ``kind`` just added to the file at
    ``path``: ``what`` it is, and the ``generator`` to build it with."""
    try:
        outputs = load_config(CONFIG_FILENAME)
    except ConfigError:
        return []
    readers = {spec.id for spec in all_generators() if kind in spec.models}
    outputs = [output for output in outputs if Path(output.model).resolve() == path.resolve()]
    if any(output.generator in readers for output in outputs):
        return []
    folder = _free_dir(Path(), generator)
    backend = next((output for output in outputs if output.generator == "backend"), None)
    if generator == "web_app" and backend is not None:
        # Not beside it: a web app has the backend in it, and two of them clash in one pytest run.
        then = ""
        # What 'init' gives a backend alone: a page can need one of the routes that are left out.
        routes = ', extra_routes = "auto"' if backend.options.get("extra_routes") == "none" else ""
        if os.path.lexists(backend.output_dir):
            then = (f": 'besser apply' then moves {backend.output_dir}/ there, with your code in it"
                    if backend.output_dir in ignored_dirs(Path()) and _is_backend(Path(backend.output_dir)) else
                    f", then move your code out of {backend.output_dir}/ and delete it")
        return [f"no output of {CONFIG_FILENAME} builds {what}; change [output.{backend.name}] to "
                f"generator = \"{generator}\", dir = \"{folder}\"{routes}{then}"]
    options = _init_options(generator, Path(), folder)
    options = f"\n  options = {options}" if options else ""
    return [f"no output of {CONFIG_FILENAME} builds {what}; add:\n  [output.{generator}]\n  "
            f"generator = \"{generator}\"\n  dir = \"{folder}\"{options}"]


def _name_problem(operation: Operation, kind: str) -> str | None:
    """Why the class, association, enumeration or constraint ``operation`` adds cannot have the name it gives."""
    name = operation.args.get("name")
    if kind != "domain" or name is None:
        return None
    try:
        NamedElement(name)
    except ValueError as exc:
        return str(exc)
    return None


_MAX_OBJECT_ERRORS = 5


def _object_errors(loaded: LoadedModels) -> set[str]:
    return {error for model in loaded.of_kind("object") for error in _validate_model(model)["errors"]}


def _object_warnings(before: LoadedModels, operations: Sequence[Operation], steps: Sequence[LoadedModels]) -> list[str]:
    """One warning per object model of the file that a change of its classes made invalid. No refusal: the links a new
    association requires can only be made once it is there. ``steps``: the file after each of ``operations``."""
    known, caused = _object_errors(before), set()
    for operation, step in zip(operations, steps):
        errors = _object_errors(step)
        new = errors - known - caused
        if operation.name == "rename" and caused <= errors:  # an error of before, with the new name in it
            known |= new
        else:
            caused |= new
    warnings = []
    for model in steps[-1].of_kind("object"):
        errors = sorted(error for error in _validate_model(model)["errors"] if error not in known)
        if errors:
            more = f"\n  and {len(errors) - _MAX_OBJECT_ERRORS} more" if len(errors) > _MAX_OBJECT_ERRORS else ""
            warnings.append("\n  ".join([f"the objects of {model.name} now lack a link this change requires, so that model "
                                         "is invalid ('besser model connect OBJECT OBJECT --as END' adds one):",
                                         *errors[:_MAX_OBJECT_ERRORS]]) + more)
    return warnings


def _cut(line: str, width: int = 140) -> str:
    return line if len(line) <= width else line[:width - 3] + "..."


def model(operations: Sequence[Operation], model_path: str | None = None, use: Sequence[str] = ()) -> Result:
    """Make ``operations`` on the models of a ``.py`` model file, and write it if the result is valid.

    The file is written once, after every operation: when the new text loads, holds each change
    and has no validation error the old text did not have. Otherwise nothing is written.
    """
    try:
        path = ShownPath(model_path or default_model_path())
    except ConfigError as exc:
        return failure("model", f"{exc}. No file was changed: correct {CONFIG_FILENAME}, or name the model file with "
                                "-f FILE", data={"changes": []}, cause=exc)
    data: dict[str, Any] = {"model": path.as_posix(), "changes": []}
    try:
        with _alone("model", path, data):  # from the read to the write: an edit made in between would be lost
            return _edit_model(operations, path, use, data)
    except _Stopped as stopped:
        return stopped.result


def _edit_model(operations: Sequence[Operation], path: Path, use: Sequence[str], data: dict[str, Any]) -> Result:
    """``model()``, on the file ``path`` that no other command edits meanwhile."""
    if path.suffix.lower() != ".py":
        return failure("model", f"{path}: 'besser model' edits a B-UML .py file: "
                                f"'besser convert {path} -o model.py' first", data=data)
    raw = _read_model_text(path)
    # Edits are made on "\n" lines, without a byte order mark; a file written with "\r\n" or one gets them back.
    bom = "\ufeff" if raw.startswith("\ufeff") else ""
    text = raw.removeprefix(bom).replace("\r\n", "\n")
    if any("\ud800" <= char <= "\udfff" for operation in operations for char in operation.line):
        return failure("model", f"an argument is not valid UTF-8 text ({path} not changed)", data=data)
    try:
        loaded_before = load_python_text(path, text)[0]
        kind = model_kind_of(operations[0], loaded_before, use)
        if operations[0].name not in ADDS_MODEL:
            pick_model(loaded_before, use, kind)
    except (ModelLoadError, EditError) as exc:
        return failure("model", f"{exc} ({path} not changed)", data=data, cause=exc)
    # The project's generators that check a model (GeneratorInterface.check_model): what one cannot
    # generate is refused here, with the command that adds it, instead of at the next build.
    checked = _own_generators("check_model", path)
    check_warnings: list[str] = []
    refused_before = _generator_refusals(loaded_before, checked, check_warnings) if checked else []
    edits: list[Edited] = []
    # The model of each kind the operations changed, as the last of them left it.
    changed: dict[str, LoadedModel] = {}
    all_after = loaded_before
    steps: list[LoadedModels] = []
    for operation in operations:
        try:
            kind = model_kind_of(operation, all_after, use)
            edited = run_operation(path, text, operation, kind, use)
        except (ModelLoadError, EditError) as exc:
            return failure("model", f"{operation.line}: {exc} ({path} not changed)", data=data, cause=exc)
        try:
            all_after = load_python_text(path, edited.text)[0]
            changed[kind] = pick_model(all_after, use, kind)
        except (ModelLoadError, EditError) as exc:
            if problem := _name_problem(operation, kind):
                return failure("model", f"{operation.line}: {problem} ({path} not changed)", data=data, cause=exc)
            return failure("model", f"{operation.line}: the change would break {path} ({exc}); not changed: "
                                    "make it by hand", EXIT_FAILED, data, exc)
        # Checked on the model of this step: a later operation of a batch may rename or remove what it added.
        missed = edited.check(changed[kind].model)
        if not missed and edited.gui_check is not None:
            missed = edited.gui_check([gui.model for gui in all_after.of_kind("gui")])
        if missed:
            return failure("model", f"{operation.line}: the change did not land as expected ({missed}); {path} "
                                    "not changed: make it by hand", EXIT_FAILED, data)
        edits.append(edited)
        steps.append(all_after)
        text = edited.text
    errors_after = _errors_of(all_after, changed, use)
    errors_before = _errors_of(loaded_before, changed, use)
    new_errors = [error for error in errors_after if error not in errors_before]
    if new_errors and len(operations) > 1:
        new_errors = _with_their_line(new_errors, operations, [_errors_of(step, changed, use) for step in steps])
    data["changes"] = [edited.summary for edited in edits]
    if not new_errors and "agent" in changed:
        new_errors = _agent_refusals(changed["agent"].model)
        if new_errors and loaded_before.of_kind("agent") \
                and _agent_refusals(pick_model(loaded_before, use, "agent").model):
            check_warnings += new_errors  # it was so before: the change is not the cause
            new_errors = []
    if new_errors:
        return Result(command="model", exit_code=EXIT_FAILED, data=data,
                      errors=[*new_errors, f"{path} not changed: the change makes the model invalid"])
    refused = _generator_refusals(all_after, checked, check_warnings) if checked else []
    new_refusals = [refusal for refusal in refused if refusal not in refused_before]
    if new_refusals:
        return Result(command="model", exit_code=EXIT_FAILED, data=data, warnings=check_warnings,
                      errors=[*new_refusals, f"{path} not changed: a generator of {CONFIG_FILENAME} would refuse "
                                             "the model"])
    if _read_model_text(path) != raw:  # an editor saved it
        return failure("model", f"{path} was changed by another program meanwhile, and is not changed by this "
                                "command: run it again", EXIT_FAILED, data)
    try:
        write_file(path, with_endings_of(raw.encode("utf-8"), (bom + text).encode("utf-8")))
    except OSError as exc:
        return failure("model", f"{path} cannot be written: {exc.strerror} ({path} not changed)", EXIT_FAILED, data, exc)
    warnings = [warning for edited in edits for warning in edited.warnings]
    if "domain" in changed:
        before = pick_model(loaded_before, use, "domain").model if loaded_before.of_kind("domain") else None
        warnings += _left_behind(path, operations, before)
        if "object" not in changed:  # else its errors were refused above
            warnings += _object_warnings(loaded_before, operations, steps)
    for kind, loaded_model in changed.items():
        loose_ends = EDITORS[kind].loose_ends
        before = loose_ends(pick_model(loaded_before, use, kind).model) if loaded_before.of_kind(kind) else []
        warnings += [problem for problem in loose_ends(loaded_model.model) if problem not in before]
    if any(operation.name == "add-agent" for operation in operations):
        warnings += _not_built(path, "agent", "the agent", "agent")
    if all_after.of_kind("gui") and not loaded_before.of_kind("gui"):
        warnings += _not_built(path, "gui", "the pages (web_app: the backend and the React pages)", "web_app")
    warnings += [f"still invalid: {error}" for error in errors_after]
    # What a generator refused before the change and still does: the change was not the cause.
    warnings += [*refused, *check_warnings]
    line = f"{path}: {'; '.join(edited.summary for edited in edits)}"
    return Result(command="model", files=[path.as_posix()], data=data, warnings=warnings, text=line, brief=line)


# ── schema ──────────────────────────────────────────────────────────────────

# Topic -> what it describes, besides the model kinds.
_SCHEMA_TOPICS = {
    "project": "an editor project file (.json), as a JSON Schema, and the Project class of a .py file",
    "result": "the object every command prints with --json, as a JSON Schema",
    "config": f"{CONFIG_FILENAME}, the file 'besser build' reads",
    "operations": "the operations of 'besser model' and their arguments",
}


def schema_topics() -> list[str]:
    """What ``besser schema`` takes: the model kinds, then the other formats."""
    return [*STARTERS, *(topic for topic in _SCHEMA_TOPICS if topic not in STARTERS)]


def _schema_overview() -> Result:
    topics = [{"topic": kind, "summary": f"the B-UML classes of {STARTERS[kind].summary.partition(':')[0]} "
                                         f"({root.__name__})"} for kind, root in loading.MODEL_KINDS]
    topics.extend({"topic": topic, "summary": summary} for topic, summary in _SCHEMA_TOPICS.items())
    width = max(len(entry["topic"]) for entry in topics)
    lines = [
        "A model file is a B-UML Python script (.py), which is what to write and edit, or a Web",
        "Modeling Editor project (.json), which is what the editor opens. 'besser convert' turns",
        "one into the other. 'besser new FILE --kind KIND' writes a working example of a kind.",
        "",
        "Topics (besser schema TOPIC):",
        *(f"  {entry['topic'].ljust(width)}  {entry['summary']}" for entry in topics),
    ]
    return Result(command="schema", data={"topic": "", "topics": topics}, text="\n".join(lines),
                  text_is_result=True)


def schema(topic: str | None = None) -> Result:
    """Describe a format the command reads or writes: a model kind, a project, the JSON output, the configuration."""
    if not topic:
        return _schema_overview()
    data: dict[str, Any] = {"topic": topic}
    if topic == "result":
        data["schema"] = schema_module.result_schema()
        text = json.dumps(data["schema"], indent=2)
    elif topic == "config":
        data["example"] = CONFIG_EXAMPLE
        text = CONFIG_EXAMPLE.rstrip("\n")
    elif topic == "operations":
        data["operations"] = [
            {"operation": name, "summary": summary, "model": kinds_of(name)[0], "models": kinds_of(name)}
            for name, summary in OPERATIONS.items()]
        width = max(map(len, OPERATIONS))
        text = "\n".join([
            "The operations of 'besser model', which changes a .py model file in place ('besser model OPERATION "
            "--help' explains the arguments):",
            *(line for kind, title in (
                ("domain", "classes and screens"), ("agent", "a conversational agent (rename and remove work on it too)"),
                ("state_machine", "a state machine (add-state, set-initial, add-transition, remove-transition, rename "
                                  "and remove work on it too)"),
                (ELEMENT_KINDS[0], "the other kinds (rename and remove work on them too)"))
              for line in ["", f"{title}:", *(f"  {entry['operation'].ljust(width)}  {entry['summary']}"
                                              for entry in data["operations"] if entry["model"] == kind)])])
    elif topic == "project":
        data["schema"] = schema_module.project_schema()
        data["description"] = {
            "kind": "project", "root_class": "Project",
            "doc": "In a .py file, a Project names the models the file holds; without one, every model bound "
                   "to a top-level name counts.",
            **schema_module.describe_package(schema_module.PROJECT_PACKAGE),
        }
        text = "\n".join([*schema_module.kind_text(data["description"]), "",
                          "An editor project file (.json), as a JSON Schema:", json.dumps(data["schema"], indent=2)])
    elif topic in schema_module.KIND_PACKAGES:
        data["description"] = schema_module.describe_kind(topic)
        text = "\n".join(schema_module.kind_text(data["description"]))
    else:
        return failure("schema", f"unknown topic '{topic}'; topics: {', '.join(schema_topics())}", data=data)
    return Result(command="schema", data=data, text=text, text_is_result=True)
