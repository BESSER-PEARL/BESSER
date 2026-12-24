"""``besser.toml``: the outputs ``besser build`` generates, so their command lines are written once."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CONFIG_FILENAME = "besser.toml"

# What ``besser schema config`` prints: the whole format, by example.
CONFIG_EXAMPLE = '''\
# besser.toml: what 'besser build' generates. Paths are relative to this file.

model = "model.py"              # the model file every output reads, unless it names its own
test = "python -m pytest -q"    # optional: what 'besser apply' runs after the build (no shell)
test_timeout = 600              # optional: seconds before 'besser apply' stops the tests (default 600)
frontend_check = true           # optional: false stops 'besser apply' type-checking and building a frontend

[output.api]                    # one table per output; 'besser build api' builds this one alone
generator = "backend"           # a generator id ('besser generators' lists them)
dir = "generated/api"           # where its code goes
options = { http_methods = ["GET", "POST"] }   # the generator's options, typed

[output.db]
generator = "sqlalchemy"
dir = "generated/db"
model = "other_model.py"        # optional: this output's own model file
use = ["library_model"]         # optional: the model to read when the file holds several of a kind
options = { dbms = "postgresql" }
overwrite = false               # optional: true regenerates from scratch, discarding edits made in dir

[generator.mine]                # optional: a generator of your own, usable as generator = "mine"
class = "my_generators.api:ApiGenerator"   # a GeneratorInterface: (model..., output_dir=None, **options)
path = "tools"                  # optional: the folder to import it from (default: the installed packages)
models = ["domain", "gui"]      # optional: the models its constructor takes, in order (default ["domain"])
label = "our API layer"         # optional: what 'besser generators' says it generates
options = { strict = { type = "boolean", default = false } }   # optional: its options, as JSON Schema properties
'''

# Seconds 'besser apply' lets the test command run: minutes for a real suite, not forever for one that
# starts a server or waits for input.
DEFAULT_TEST_TIMEOUT = 600

_OUTPUT_KEYS = {"generator": str, "dir": str, "model": str, "use": list, "options": dict, "overwrite": bool}
_GENERATOR_KEYS = {"class": str, "path": str, "models": list, "label": str, "options": dict}
# The model kinds a generator's constructor can take (GeneratorSpec.models).
MODEL_KINDS = ("domain", "object", "gui", "agent", "state_machine", "quantum", "nn", "bpmn", "deployment",
               "uml_deployment", "component", "kg", "feature")
# The types of an option a command line and a besser.toml can set (the generators' own options use them).
_OPTION_TYPES = {"boolean": bool, "integer": int, "string": str, "array": list}
_TYPE_NAMES = {str: "a string", list: "a list of strings", dict: "a table", bool: "true or false"}


class ConfigError(Exception):
    """The configuration file is missing or not what ``besser build`` reads."""


class NoOutputError(ConfigError):
    """The configuration file has no ``[output.NAME]`` table, and no mistake in one."""


@dataclass(frozen=True)
class TestConfig:
    """What ``besser apply`` runs after the build: the ``test`` command line and its time limit."""

    __test__ = False  # not a pytest test class, whatever its name

    command: str | None
    timeout: float = DEFAULT_TEST_TIMEOUT
    # Whether 'apply' type-checks and builds a generated frontend before the tests.
    frontend_check: bool = True


@dataclass(frozen=True)
class OutputConfig:
    """One ``[output.NAME]`` table: a generator, the model it reads and where its code goes."""

    name: str
    generator: str
    # As the commands take them: relative to the working directory when the file's folder is.
    model: str
    output_dir: str
    options: dict[str, Any] = field(default_factory=dict)
    use: list[str] = field(default_factory=list)
    overwrite: bool = False


def _read_config(path: str) -> dict[str, Any]:
    """The configuration file at ``path`` as TOML data, with its top-level keys checked.

    Raises:
        ConfigError: The file is missing, is not TOML, or holds a top-level key or value no command reads.
    """
    file = Path(path)
    try:
        data = tomllib.loads(file.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise ConfigError(f"{path}: no such file; 'besser schema config' prints an example to start from") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"{path}: cannot be read: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: not a TOML file: {exc}") from exc

    unknown = sorted(set(data) - {"model", "test", "test_timeout", "frontend_check", "output", "generator"})
    if unknown:
        raise ConfigError(f"{path}: unknown key {', '.join(unknown)}; the file takes 'model', 'test', "
                          "'test_timeout', 'frontend_check', [output.NAME] and [generator.NAME] tables")
    _check_generators(path, data.get("generator", {}))
    for key, what in (("model", "the path of a model file"), ("test", "a command line")):
        if key in data and not isinstance(data[key], str):
            raise ConfigError(f"{path}: {key} must be a string, {what}")
    timeout = data.get("test_timeout", DEFAULT_TEST_TIMEOUT)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not timeout > 0:
        raise ConfigError(f"{path}: test_timeout must be a positive number of seconds")
    if not isinstance(data.get("frontend_check", True), bool):
        raise ConfigError(f"{path}: frontend_check must be true or false")
    return data


@dataclass(frozen=True)
class GeneratorConfig:
    """One ``[generator.NAME]`` table: a generator that is not BESSER's, by the class to import."""

    name: str
    class_path: str  # "package.module:ClassName"
    # The folder the class is imported from, as the commands take paths; None: the installed packages.
    path: str | None = None
    models: tuple[str, ...] = ("domain",)
    label: str | None = None
    options: dict[str, Any] = field(default_factory=dict)


def _check_generators(path: str, tables: Any) -> None:
    """Raise ConfigError for a ``[generator.NAME]`` table that is not what ``load_generators`` reads."""
    if not isinstance(tables, dict) or not all(isinstance(table, dict) for table in tables.values()):
        raise ConfigError(f"{path}: 'generator' holds [generator.NAME] tables, each with a 'class'")
    for name, table in tables.items():
        where = f"{path}: [generator.{name}]"
        unknown = sorted(set(table) - set(_GENERATOR_KEYS))
        if unknown:
            raise ConfigError(f"{where}: unknown key {', '.join(unknown)}; a generator takes "
                              f"{', '.join(_GENERATOR_KEYS)}")
        for key, value in table.items():
            expected = _GENERATOR_KEYS[key]
            if not isinstance(value, expected) or (expected is list and not all(isinstance(v, str) for v in value)):
                raise ConfigError(f"{where}: {key} must be {_TYPE_NAMES[expected]}")
        from besser.generators.registry import GENERATORS  # imports no generator
        if any(name == spec.id for spec in GENERATORS):
            raise ConfigError(f"{where}: '{name}' is one of BESSER's generators: give yours another name")
        module_name, _, class_name = table.get("class", "").partition(":")
        if not module_name or not class_name.isidentifier():
            raise ConfigError(f"{where}: class must name the generator's class as 'package.module:ClassName'")
        models = table.get("models", ["domain"])
        unknown_kinds = [kind for kind in models if kind not in MODEL_KINDS]
        if not models or unknown_kinds or len(set(models)) != len(models):
            raise ConfigError(f"{where}: models must list the models the constructor takes, each once, of "
                              f"{', '.join(MODEL_KINDS)}" + (f"; not {', '.join(unknown_kinds)}" if unknown_kinds else ""))
        for option, schema in table.get("options", {}).items():
            problem = _option_schema_problem(schema)
            if problem:
                raise ConfigError(f"{where}: option {option} {problem}")


def _fits(value: Any, type_name: str) -> bool:
    expected = _OPTION_TYPES[type_name]
    return isinstance(value, expected) and not (expected is int and isinstance(value, bool))


def _option_schema_problem(schema: Any) -> str | None:
    """Why ``schema`` is not an option the commands can read and check, or None: a table with a ``type``
    of ``_OPTION_TYPES``, for an array the ``type`` of its ``items``, and an ``enum`` and a ``default``
    of that type."""
    types = ", ".join(_OPTION_TYPES)
    if not isinstance(schema, dict) or schema.get("type") not in _OPTION_TYPES:
        return f"must be a table with a 'type' of {types}"
    item = schema
    if schema["type"] == "array":
        item = schema.get("items")
        if not isinstance(item, dict) or item.get("type") not in _OPTION_TYPES or item["type"] == "array":
            return "is an array: give the type of its values as items = { type = \"string\" } (boolean, integer or string)"
    for holder, name in ((schema, "option"), (item, "items")) if item is not schema else ((schema, "option"),):
        allowed = holder.get("enum")
        if allowed is not None and (not isinstance(allowed, list) or not allowed
                                    or not all(_fits(value, holder["type"]) for value in allowed)):
            return f"has an enum that is not a list of {holder['type']} values"
    if "description" in schema and not isinstance(schema["description"], str):
        return "has a description that is not a string"
    if "default" in schema:
        default = schema["default"]
        fits = _fits(default, schema["type"]) and (
            schema["type"] != "array" or all(_fits(value, item["type"]) for value in default))
        if not fits:
            return f"has a default that is not of its type ({schema['type']})"
    return None


def load_generators(path: str) -> list[GeneratorConfig]:
    """The ``[generator.NAME]`` tables of the configuration file at ``path``, in the file's order.

    Raises:
        ConfigError: The file is missing, is not TOML, or holds a key or a value no command reads.
    """
    file = Path(path)
    return [
        GeneratorConfig(
            name=name, class_path=table["class"],
            path=(file.parent / table["path"]).as_posix() if "path" in table else None,
            models=tuple(table.get("models", ["domain"])), label=table.get("label"), options=table.get("options", {}),
        )
        for name, table in _read_config(path).get("generator", {}).items()
    ]


def load_test_config(path: str) -> TestConfig:
    """The ``test`` command line of the configuration file at ``path`` (None when it has none) and its time limit.

    Raises:
        ConfigError: The file is missing, is not TOML, or holds a top-level key or value no command reads.
    """
    data = _read_config(path)
    return TestConfig(data.get("test") or None, data.get("test_timeout", DEFAULT_TEST_TIMEOUT),
                      data.get("frontend_check", True))


def load_default_model(path: str) -> str | None:
    """The top-level ``model`` of the configuration file at ``path``, relative to the working directory.

    Raises:
        ConfigError: The file is missing, is not TOML, or holds a top-level key or value no command reads.
    """
    model = _read_config(path).get("model")
    return (Path(path).parent / model).as_posix() if model else None


def load_config(path: str) -> list[OutputConfig]:
    """The outputs of the configuration file at ``path``, in the file's order.

    Raises:
        NoOutputError: The file lists none.
        ConfigError: The file is missing, is not TOML, or holds a key or a value ``build`` does not read.
    """
    file = Path(path)
    data = _read_config(path)
    default_model = data.get("model")
    tables = data.get("output", {})
    if not isinstance(tables, dict) or not tables or not all(isinstance(table, dict) for table in tables.values()):
        error = NoOutputError if tables == {} else ConfigError
        raise error(f"{path}: no output to build: add an [output.NAME] table with 'generator' and 'dir'")

    outputs = []
    # A directory holds one generator's output and its record: a second would overwrite or refuse it.
    dir_owners: dict[str, str] = {}
    for name, table in tables.items():
        where = f"{path}: [output.{name}]"
        unknown = sorted(set(table) - set(_OUTPUT_KEYS))
        if unknown:
            raise ConfigError(f"{where}: unknown key {', '.join(unknown)}; an output takes {', '.join(_OUTPUT_KEYS)}")
        for key, value in table.items():
            expected = _OUTPUT_KEYS[key]
            if not isinstance(value, expected) or (expected is list and not all(isinstance(v, str) for v in value)):
                raise ConfigError(f"{where}: {key} must be {_TYPE_NAMES[expected]}")
        missing = [key for key in ("generator", "dir") if key not in table]
        model = table.get("model", default_model)
        if model is None:
            missing.append("model (or a top-level model)")
        if missing:
            raise ConfigError(f"{where}: missing {', '.join(missing)}")
        for key, value in (("dir", table["dir"]), ("model", model)):
            if value.startswith("~"):  # would name a folder '~' in the project
                raise ConfigError(f"{where}: {key} {value!r}: '~' is not read as your home folder; write a path from the "
                                  f"folder of {file.name}, or a full one")
        # As the file system names it: "out", "./out/" and the absolute path of out are one directory.
        owner = dir_owners.setdefault(os.path.normcase(os.path.abspath(file.parent / table["dir"])), name)
        if owner != name:
            raise ConfigError(f"{where}: dir {table['dir']!r} is also the dir of [output.{owner}]: "
                              "give each output its own directory")
        outputs.append(OutputConfig(
            name=name, generator=table["generator"],
            model=(file.parent / model).as_posix(), output_dir=(file.parent / table["dir"]).as_posix(),
            options=table.get("options", {}), use=table.get("use", []), overwrite=table.get("overwrite", False),
        ))
    return outputs
