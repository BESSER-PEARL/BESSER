"""What ``besser schema`` prints: the formats the command reads and writes, for whoever writes them.

A model kind is described from the metamodel itself (its classes and their constructor
arguments, read with ``inspect``), so the description cannot drift from the code.
"""

from __future__ import annotations

import importlib
import inspect
import re
from typing import Any

from besser.cli.loading import _CONVERTED_DIAGRAM_KINDS, MODEL_KINDS
from besser.cli.output import EXIT_FAILED, EXIT_OK, EXIT_USAGE
from besser.generators.registry import all_generators

# Model kind -> the package its classes are imported from.
KIND_PACKAGES: dict[str, str] = {
    "domain": "besser.BUML.metamodel.structural",
    "object": "besser.BUML.metamodel.object",
    "gui": "besser.BUML.metamodel.gui",
    "agent": "besser.BUML.metamodel.state_machine.agent",
    "state_machine": "besser.BUML.metamodel.state_machine",
    "quantum": "besser.BUML.metamodel.quantum",
    "nn": "besser.BUML.metamodel.nn",
    "bpmn": "besser.BUML.metamodel.bpmn",
    "deployment": "besser.BUML.metamodel.deployment",
    "uml_deployment": "besser.BUML.metamodel.uml_deployment",
    "component": "besser.BUML.metamodel.uml_component",
    "kg": "besser.BUML.metamodel.kg",
    "feature": "besser.BUML.metamodel.feature_model",
}
PROJECT_PACKAGE = "besser.BUML.metamodel.project"

# A dotted path in a signature ("besser.BUML.metamodel.structural.structural.Property"): its last name is enough.
_DOTTED_NAME = re.compile(r"\b(?:[A-Za-z_]\w*\.)+([A-Za-z_]\w*)")


def editor_diagram_type(kind: str) -> str | None:
    """The editor diagram a model of ``kind`` is drawn as, or ``None`` when the editor has none."""
    return next((diagram_type for diagram_type, of in _CONVERTED_DIAGRAM_KINDS if of == kind), None)


def _short(annotation: str) -> str:
    return _DOTTED_NAME.sub(r"\1", annotation)


def _parameters(cls: type) -> list[dict[str, Any]]:
    """The constructor's arguments, in order: name, type and default as written in the metamodel."""
    try:
        signature = inspect.signature(cls.__init__)
    except (TypeError, ValueError):  # no Python signature (a class without its own constructor)
        return []
    parameters = []
    for parameter in list(signature.parameters.values())[1:]:
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        entry: dict[str, Any] = {"name": parameter.name, "required": parameter.default is parameter.empty}
        if parameter.annotation is not parameter.empty:
            annotation = parameter.annotation
            entry["type"] = _short(annotation if isinstance(annotation, str) else inspect.formatannotation(annotation))
        if parameter.default is not parameter.empty:
            entry["default"] = _short(repr(parameter.default))
        parameters.append(entry)
    return parameters


def _signature(name: str, parameters: list[dict[str, Any]]) -> str:
    arguments = []
    for parameter in parameters:
        text = parameter["name"]
        if "type" in parameter:
            text += f": {parameter['type']}"
        if "default" in parameter:
            text += f" = {parameter['default']}" if "type" in parameter else f"={parameter['default']}"
        arguments.append(text)
    return f"{name}({', '.join(arguments)})"


def _first_sentence(obj: Any) -> str:
    """The first paragraph of the docstring, on one line."""
    doc = inspect.getdoc(obj) or ""
    return " ".join(re.split(r"\n\s*\n|\n\s*Args:", doc, maxsplit=1)[0].split())


def describe_package(package: str) -> dict[str, Any]:
    """The public classes a metamodel package defines and the values it exports (``StringType``, ...)."""
    module = importlib.import_module(package)
    # A package that exports nothing at its top level (the agent metamodel) is described from its own module.
    root = package.rsplit(".", 1)[0] if not hasattr(module, "__path__") else package
    classes, values = [], []
    for name, value in vars(module).items():
        if name.startswith("_") or inspect.ismodule(value):
            continue
        defined_in = getattr(value, "__module__", None) or ""
        if inspect.isclass(value):
            if not defined_in.startswith(root):
                continue
            parameters = _parameters(value)
            classes.append({
                "name": name,
                "signature": _signature(name, parameters),
                "doc": _first_sentence(value),
                "bases": [base.__name__ for base in value.__bases__ if base is not object],
                "abstract": inspect.isabstract(value),
                "parameters": parameters,
            })
        elif type(value).__module__.startswith("besser.") or (name.isupper() and name != "TYPE_CHECKING"):
            if not callable(value):
                values.append({"name": name, "type": type(value).__name__})
    return {"import": package, "classes": classes, "values": values}


def describe_kind(kind: str) -> dict[str, Any]:
    """A model kind: its root class, where its classes come from, and the generators that read it."""
    root = dict(MODEL_KINDS)[kind]
    return {
        "kind": kind,
        "root_class": root.__name__,
        "doc": _first_sentence(root),
        "editor_diagram": editor_diagram_type(kind),
        "generators": [spec.id for spec in all_generators() if kind in spec.models],
        **describe_package(KIND_PACKAGES[kind]),
    }


def kind_text(entry: dict[str, Any]) -> list[str]:
    """The text report of ``describe_kind`` (or of the project's description)."""
    lines = [f"{entry['kind']}: a {entry['root_class']}, from {entry['import']}"]
    if entry["doc"]:
        lines.append(f"  {entry['doc']}")
    lines.append(f"  a starter to edit: besser new model.py --kind {entry['kind']}")
    if entry.get("editor_diagram"):
        lines.append(f"  in editor JSON: a {entry['editor_diagram']} of the project ('besser schema project'); "
                     f"besser new model.json --kind {entry['kind']} writes one")
    elif "editor_diagram" in entry:
        lines.append("  in editor JSON: none; the editor has no diagram for it, so it is a .py file only")
    if "generators" in entry:
        lines.append(f"  generators that read it: {', '.join(entry['generators']) or 'none'}")
    lines.extend(["", f"Classes (from {entry['import']} import ...), with their constructor arguments:"])
    for cls in entry["classes"]:
        lines.append(f"  {cls['signature']}")
        if cls["doc"]:
            lines.append(f"      {cls['doc']}")
    if entry["values"]:
        lines.extend(["", "Values: " + ", ".join(value["name"] for value in entry["values"])])
    return lines


# ── the JSON output of the commands ─────────────────────────────────────────

_STRINGS = {"type": "array", "items": {"type": "string"}}
_WOULD_WRITE = {"type": "object", "additionalProperties": {"type": "string"},
                "description": "with --dry-run: path -> what the run would do to it"}
_MODELS_READ = {"type": "object", "additionalProperties": {"type": "string"},
                "description": "model kind -> the name of the model read"}
_REPORT_LISTS = ("written", "merged", "conflicted", "deleted", "kept_removed_from_model", "kept_as_yours",
                 "not_restored", "not_merged", "differs_from_model")

# Command -> the keys it adds to the object every command prints.
COMMAND_KEYS: dict[str, dict[str, Any]] = {
    "version": {"version": {"type": "string"}},
    "new": {
        "model": {"type": "string", "description": "the file written"},
        "kind": {"type": "string"},
        "kinds": {"type": "array", "description": "with --list: per kind its kind, summary, generators (the ids "
                                                "that read it) and editor_diagram (its editor diagram type, "
                                                "null when the editor has none)"},
    },
    "init": {
        "folder": {"type": "string", "description": "the project folder"},
        "kind": {"type": "string", "description": "the kind of the starter model"},
    },
    "guide": {
        "topic": {"type": "string", "description": "the topic asked for, when there is one"},
        "guide": {"type": "string", "description": "the rules for a coding agent, as AGENTS.md has them, or the topic"},
    },
    "schema": {
        "topic": {"type": "string"},
        "topics": {"type": "array", "description": "without a topic: per topic its topic and summary"},
        "schema": {"type": "object", "description": "topics project and result: a JSON Schema"},
        "description": {"type": "object", "description": "a model kind: its classes, values and generators"},
        "example": {"type": "string", "description": "topic config: an example file"},
        "operations": {"type": "array", "description": "topic operations: per operation its operation, summary (with "
                                                       "its arguments), models (the kinds of model that have it) and "
                                                       "model (the first of them)"},
    },
    "validate": {
        "model_files": {**_STRINGS, "description": "the files checked, directories expanded"},
        "models": {"type": "array", "description": "per model: file, name, kind, type, validated, errors, warnings"},
        "results": {"type": "array", "description": "per file: file, ok, exit_code, errors, warnings, models"},
        "skipped": {"type": "array", "description": "per file a directory search left out: file, reason"},
        "diagnostics": {
            "type": "array",
            "description": "every error and warning with where it is",
            "items": {
                "type": "object",
                "required": ["severity", "file", "message"],
                "properties": {
                    "severity": {"enum": ["error", "warning"]},
                    "file": {"type": "string"},
                    "model": {"type": "string", "description": "the model's name; absent for a file that "
                                                               "does not load and for a project's own errors"},
                    "message": {"type": "string"},
                    "line": {"type": "integer", "description": "the line of a .py file where the element the "
                                                               "message names is defined, when it is found"},
                },
            },
        },
    },
    "info": {
        "model": {"type": "string"},
        "models": {"type": "array", "description": "per model: name, kind, type, model_name, current, counts, "
                                                   "elements (names per collection; for the kinds 'besser model "
                                                   "add-element' edits, objects with path, class and in, the element "
                                                   "that holds it, null for the model; a collection of over 50 is "
                                                   "in counts only, without --all); "
                                                   "a domain model's classes (attributes with name, "
                                                   "type, optional, default, derived, read_only, "
                                                   "max_length when it has one, precision and scale when it has them, and "
                                                   "unique when it is: the attributes unique together, itself "
                                                   "included; an association class has association, the name of "
                                                   "its association), "
                                                   "enumerations, associations, "
                                                   "constraints and backend_endpoints (per class, 'METHOD /path/'); a GUI "
                                                   "model's screens (name, page, route, main, tables with name, class "
                                                   "and columns, cards, charts, links, menu, and opens: the screens "
                                                   "its buttons open)"},
        "generators": {**_STRINGS, "description": "the ids of the generators that can run on the file"},
        "classes": {"type": "array", "description": "with --class: per domain model holding it, the class's "
                                                    "model, name, is_abstract, parents, attributes, "
                                                    "association (of an association class: its association), "
                                                    "inherited_attributes, methods, ends, inherited_ends, constraints, "
                                                    "backend_endpoints, backend_code, backend_answers (what each "
                                                    "route answers, with its keys) and pages (the "
                                                    "screens with a table of the class); "
                                                    "backend_passwords (the attributes no answer carries) and backend_links (how a request gives a link "
                                                    "of an association class) when there are any; generators (id -> label -> texts) when "
                                                    "a generator of the project describes the class"},
    },
    "model": {
        "model": {"type": "string", "description": "the .py model file changed"},
        "changes": {**_STRINGS, "description": "what each operation did, in a few words (empty when nothing "
                                               "was written)"},
    },
    "generators": {
        "generators": {"type": "array", "description": "per generator: id, summary, category, models, options "
                                                       "(JSON Schema properties), supports_regenerate "
                                                       "(null: a generator of the project, whose class says it)"},
    },
    "generate": {
        "generator": {"type": "string"}, "model": {"type": "string"}, "output_dir": {"type": "string"},
        "dry_run": {"type": "boolean"},
        "recorded": {"type": "boolean", "description": "whether .besser_generated.json was (or would be) written"},
        "used": _MODELS_READ, "would_write": _WOULD_WRITE,
    },
    "regenerate": {
        "generator": {"type": "string"}, "model": {"type": "string"}, "output_dir": {"type": "string"},
        "dry_run": {"type": "boolean"}, "adopted": {"type": "boolean"},
        "used": _MODELS_READ, "would_write": _WOULD_WRITE,
        **{name: _STRINGS for name in _REPORT_LISTS},
    },
    "build": {
        "config": {"type": "string", "description": "the configuration file read"},
        "dry_run": {"type": "boolean"},
        "outputs": {"type": "array", "description": "per output built: its name and the object of the generate "
                                                    "or regenerate run that built it"},
    },
    "plan": {
        "config": {"type": "string", "description": "the configuration file read"},
        "outputs": {"type": "array", "description": "per output: name, generator, output_dir, files (path, state, reason; "
                                                    "state is new, changed, merged, conflicted, unchanged or deleted), "
                                                    "routes (method, path, reason), packages (name, file, reason), "
                                                    "kept (what the options leave out and the app has: it stays until "
                                                    "remove_left_out is true) and removed (what build would take out)"},
    },
    "apply": {
        "config": {"type": "string", "description": "the configuration file read"},
        "dry_run": {"type": "boolean"},
        "outputs": {"type": "array", "description": "as build"},
        "frontend": {"type": ["array", "null"], "description": "the frontend checks run after the build, up to "
                                                               "the first that failed: dir, check (install, type-check "
                                                               "or build), exit_code (null when it timed out), output "
                                                               "(its first error lines); null when none ran"},
        "test": {"type": ["object", "null"], "description": "the tests run after the build: command, exit_code "
                                                            "(null when they timed out), timed_out (they ran past "
                                                            "test_timeout and were stopped), output_tail (the last "
                                                            "lines), failing (the tests pytest's summary names); "
                                                            "null when none ran"},
    },
    "run": {
        "output_dir": {"type": "string", "description": "the folder run"},
        "app": {"type": "string", "description": "what it holds, in words"},
        "run": {"type": "string", "description": "the command that starts it"},
        "cwd": {"type": "string", "description": "the folder that command runs in"},
        "address": {"type": ["string", "null"], "description": "what to open; null when it has no page of its own"},
        "other_addresses": {**_STRINGS, "description": "the other ports it listens on, and an agent's chat page"},
        "check": {"type": "boolean", "description": "whether --check was given"},
        "answered": {"type": "boolean", "description": "whether it answered before it was stopped or ended"},
        "output_tail": {**_STRINGS, "description": "the last lines of its output, when it failed"},
        "conversation": {"type": "array", "description": "with --say: each message (say; null for what the agent says "
                                                         "first) and the replies to it (replies)"},
    },
    "migrate": {
        "output_dir": {"type": "string", "description": "the output whose database it is"},
        "database": {"type": "string", "description": "the SQLite file; of a server its kind and name, never its "
                                                      "address"},
        "dry_run": {"type": "boolean"},
        "changes": {**_STRINGS, "description": "what was changed, or with dry_run would be; empty when the database has "
                                               "the tables of the model"},
        "backup": {"type": ["string", "null"], "description": "the copy of the file as it was before"},
        "sql": {**_STRINGS, "description": "for a database server, with --dry-run: the statements to run yourself"},
    },
    "component": {
        "action": {"enum": ["add", "remove-unused"]},
        "config": {"type": "string", "description": "the configuration file read"},
        "output": {"type": "string", "description": "the output of it whose frontend it is"},
        "component": {"type": "string", "description": "with add: the component"},
        "unused": {**_STRINGS, "description": "with remove-unused: the files nothing uses, still there"},
        "deleted": {**_STRINGS, "description": "with remove-unused --yes: those files, deleted"},
    },
    "convert": {
        "input": {"type": "string"}, "inputs": _STRINGS, "output": {"type": "string"},
        "dry_run": {"type": "boolean"}, "would_write": _WOULD_WRITE,
        "models": {"type": "array", "description": "per model written: name, kind, type"},
        "plantuml": {"type": "string", "description": "with --from image: the class diagram the language model "
                                                      "read in the picture, before it was converted"},
    },
    "spec-driven": {
        "model": {"type": "string"}, "output_dir": {"type": "string"}, "modify": {"type": "boolean"},
        "provider": {"type": "string"}, "llm": {"type": "string", "description": "the language model"},
        "base_url": {"type": ["string", "null"], "description": "the endpoint, null for the provider's own"},
        "max_cost_usd": {"type": "number"}, "max_minutes": {"type": "number"},
        "outcome": {"enum": ["delivered", "incomplete", "stopped", "failed"],
                    "description": "delivered: an app without a blocker; incomplete: an app that is not finished "
                                   "or has blockers; stopped: with Ctrl-C; failed: no app"},
        "generator": {"type": ["string", "null"], "description": "the BESSER generator that wrote the base"},
        "findings": {"type": "object", "description": "what the checks found, by severity (blocker, warning, "
                                                      "style, not_confirmed): per finding its message and detail"},
        "not_checked": {**_STRINGS, "description": "the checks that could not run, and why"},
        "cost_usd": {"type": "number", "description": "estimated from the tokens and the model's list price"},
        "tokens": {"type": "integer"}, "turns": {"type": "integer"}, "seconds": {"type": "number"},
    },
    "view": {
        "model": {"type": "string"},
        "output": {"type": ["string", "null"], "description": "the file written; null when none was asked for and "
                                                              "the command failed"},
        "models": {"type": "array", "description": "per model drawn: name, kind, type"},
        "opened": {"type": "boolean", "description": "whether the browser was opened"},
        "renderer": {"type": "string", "description": "of an .svg: editor (its render server) or mmdc"},
    },
    "open": {
        "model": {"type": "string"},
        "url": {"type": ["string", "null"], "description": "the address to open: one that opens the model, or the "
                                                           "editor's when import_file is set"},
        "import_file": {"type": ["string", "null"], "description": "the .json file to import in the editor; null "
                                                                   "when the url opens the model"},
        "no_link": {"type": ["string", "null"], "description": "why the editor cannot read the .py file by a link"},
        "opened": {"type": "boolean", "description": "whether the browser was opened"},
    },
    "push": {
        "repository": {"type": "string", "description": "OWNER/REPO"},
        "folder": {"type": "string", "description": "the folder sent"},
        "branch": {"type": ["string", "null"], "description": "the branch pushed to; null in a dry run that names "
                                                               "none (the repository's default branch)"},
        "dry_run": {"type": "boolean"},
        "would_send": {**_STRINGS, "description": "with --dry-run: the files that would be sent"},
        "would_delete": {**_STRINGS, "description": "with --dry-run: the files of the last push that are gone from "
                                                   "the folder, which would be deleted from the repository"},
        "skipped": {"type": "array", "description": "per file or folder left out: path, reason"},
        "status": {"type": "string", "enum": ["pushed", "merged", "conflict", "unchanged", "pull_request"],
                   "description": "merged: with commits made on the branch since the last push; conflict: the branch "
                                  "is untouched and conflict_branch holds the push"},
        "created": {"type": "boolean", "description": "whether the repository was created"},
        "sent": {**_STRINGS, "description": "the files added or changed in the repository"},
        "removed": {**_STRINGS, "description": "the files deleted from it, as they are gone from the folder"},
        "commit": {"type": "string", "description": "the commit the branch is at"},
        "url": {"type": "string", "description": "the repository's address"},
        "conflict_branch": {"type": "string"},
        "pull_request": {"type": "string", "description": "with --pull-request: its address"},
        "render_url": {"type": "string", "description": "with --render: the address that deploys the repository"},
    },
    "completion": {"shell": {"type": "string"}, "script": {"type": "string"}},
}


def result_schema() -> dict[str, Any]:
    """The JSON Schema of the object a command prints with ``--json``."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "besser --json output",
        "description": "One object on standard output per run. The first seven keys are on every command; "
                       "each command adds its own.",
        "type": "object",
        "required": ["ok", "command", "exit_code", "errors", "warnings", "notes", "files"],
        "properties": {
            "ok": {"type": "boolean", "description": "true when exit_code is 0"},
            "command": {"type": "string", "description": "the command that ran ('version' for --version); empty "
                                                         "when the arguments name none"},
            "exit_code": {
                "enum": [EXIT_OK, EXIT_FAILED, EXIT_USAGE],
                "description": "0 success; 1 the command ran and failed (validation errors, a generator that "
                               "raised, conflicts); 2 it could not run (bad arguments, a model that does not load, "
                               "a refused output directory)",
            },
            "errors": {**_STRINGS, "description": "what to fix"},
            "warnings": {**_STRINGS, "description": "never make ok false, except with --strict"},
            "notes": {**_STRINGS, "description": "what the command chose on its own"},
            "files": {**_STRINGS, "description": "the files written; empty with --dry-run"},
        },
        "allOf": [
            {"if": {"properties": {"command": {"const": command}}}, "then": {"properties": keys}}
            for command, keys in COMMAND_KEYS.items()
        ],
    }


def project_schema() -> dict[str, Any]:
    """The JSON Schema of an editor project, from the model the editor backend validates it with."""
    from besser.utilities.web_modeling_editor.backend.models import ProjectInput

    schema = ProjectInput.model_json_schema()
    schema["title"] = "BESSER Web Modeling Editor project"
    schema["description"] = (
        "A project as the editor exports it. A model file is this object, or an export wrapping it as "
        "{\"project\": {...}, \"exportedAt\": ..., \"version\": ...}, or one diagram alone ({\"title\", "
        "\"model\"}). 'diagrams' maps a diagram type to its diagrams; a diagram's 'model' holds 'type', "
        "'nodes' and 'edges' (the v4 format; a v3 diagram, with 'elements' and 'relationships', is refused: "
        "open it in the editor, which upgrades it). 'besser new model.json --kind KIND' writes an example of each."
    )
    return schema
