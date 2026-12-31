"""``besser component``: add a component of BESSER's library to a generated frontend, for code of your own, and take
the files out that nothing uses."""

from __future__ import annotations

import argparse
import os
import re
import tomllib
from pathlib import Path
from typing import Any, Callable

from besser.cli import commands
from besser.cli.config import CONFIG_FILENAME, ConfigError, OutputConfig, load_config
from besser.cli.files import write_file
from besser.cli.output import EXIT_FAILED, EXIT_OK, Result, failure, plural, stdout_to_stderr
from besser.generators import regeneration
from besser.generators.registry import all_generators, get_generator

ADD, REMOVE_UNUSED = "add", "remove-unused"


class _Refused(Exception):
    """The command cannot run; the message says why."""


def add_parser(add_command: Callable[..., argparse.ArgumentParser]) -> None:
    parser = add_command(
        "component", "add a component of the library to a generated frontend, or take out what nothing uses",
        "A generated frontend holds the components its pages use. Bring another one, for code of your own, or\n"
        "take out the files that nothing uses:\n\n"
        "  besser component add FormBlock        with its styles and npm packages; kept in besser.toml\n"
        "  besser component remove-unused        list the files that no page and no code of yours uses\n"
        "  besser component remove-unused --yes  delete them; a file you edited stays\n\n"
        "Both generate the output again, as 'besser build' does. A wrong NAME lists the components.",
    )
    parser.add_argument("action", choices=(ADD, REMOVE_UNUSED), help="what to do")
    parser.add_argument("name", nargs="?", metavar="NAME", help="with add: the component")
    parser.add_argument("--output", metavar="OUTPUT",
                        help="the output of besser.toml, when several of them have a frontend")
    parser.add_argument("--yes", action="store_true", help="with remove-unused: delete the files it lists")
    parser.add_argument("-c", "--config", default=CONFIG_FILENAME, metavar="FILE",
                        help=f"the configuration file (default: {CONFIG_FILENAME})")


def run(args: argparse.Namespace) -> Result:
    if (args.action == ADD) != (args.name is not None) or (args.action == ADD and args.yes):
        return failure("component", "write 'besser component add NAME' or 'besser component remove-unused [--yes]'",
                       data={"action": args.action})
    if args.action == ADD:
        return add_component(args.name, args.config, args.output)
    return remove_unused(args.config, args.output, delete=args.yes)


def add_component(name: str, config_path: str = CONFIG_FILENAME, output: str | None = None) -> Result:
    """Add the component ``name`` to the frontend that ``config_path`` generates: to the option ``components`` of its
    output, so that it stays, and to the folder. Changes nothing when it is in both.

    ``output`` is the name of the output, needed when several have a frontend.
    """
    from besser.generators.react.used_files import component_names

    data: dict[str, Any] = {"action": ADD, "component": name, "config": config_path}
    path = component_names().get(name)
    if path is None:
        return failure("component", f"there is no component {name!r}. There are: {', '.join(component_names())}",
                       data=data)
    config = Path(config_path)
    before = None
    try:
        with commands._alone("component", config, data):
            target = _frontend_output(config_path, output)
            data["output"] = target.name
            missing = _deleted_files(target, path)
            if name not in target.options.get("components", ()):
                before = config.read_bytes()
                write_file(config, _with_component(before.decode("utf-8"), target.name, name).encode("utf-8"))
            elif not missing and any(os.path.isfile(os.path.join(target.output_dir, folder, path))
                                     for folder in ("", "frontend")):
                said = f"{target.output_dir} has {name} already: nothing changed"
                return Result(command="component", data=data, text=said, brief=said)
            for file, text in missing.items():
                os.makedirs(os.path.dirname(file), exist_ok=True)
                write_file(file, text)
    except commands._Stopped as stopped:
        return stopped.result
    except (_Refused, ConfigError, OSError, UnicodeDecodeError) as exc:
        return failure("component", str(exc), data=data, cause=exc)

    built = commands.build([target.name], config_path)
    result = Result(command="component", exit_code=built.exit_code, errors=built.errors, warnings=built.warnings,
                    notes=built.notes, files=sorted({*built.files, *missing}), data=data, traceback=built.traceback)
    if built.exit_code != EXIT_OK and not built.files:
        if before is not None:
            write_file(config, before)
        result.errors.append(f"{name} was not added")
        return result
    if before is not None:
        result.files.append(config.as_posix())
    result.brief = f"Added {name} to {target.output_dir} ({plural(len(result.files), 'file')} written)"
    result.text = "\n".join([f"{result.brief}:", *(f"  {file}" for file in result.files)])
    return result


def remove_unused(config_path: str = CONFIG_FILENAME, output: str | None = None, delete: bool = False) -> Result:
    """List the generated files of the frontend that no page and no code of the user reaches, and with ``delete`` take
    them out. A file that was edited, and what it imports, counts as used."""
    from besser.generators.runner import build_generator

    data: dict[str, Any] = {"action": REMOVE_UNUSED, "config": config_path, "unused": [], "deleted": []}
    try:
        target = _frontend_output(config_path, output)
        data["output"] = target.name
        spec, assignments = get_generator(target.generator), commands.option_assignments(target.options)
        given = commands._generator_input("component", spec, target.model, assignments, target.use,
                                          {**data, "output_dir": target.output_dir})
        with commands._alone("component", target.output_dir, data), stdout_to_stderr(), \
                commands._without_regeneration_log():
            generator = build_generator(spec.id, given.models, target.output_dir, given.options)
            waiting = regeneration.preview_regeneration(generator)
            if waiting.written or waiting.merged or waiting.conflicted or waiting.deleted:
                raise _Refused(f"{target.output_dir} is not up to date with {target.model} and {config_path}: run 'besser "
                               "build' first, so that this command only deletes what nothing uses")
            generator.drop_unused = True
            report = generator.regenerate() if delete else regeneration.preview_regeneration(generator)
    except commands._Stopped as stopped:
        return stopped.result
    except regeneration.RegenerationError as exc:
        refusal = commands._regeneration_refusal(exc, spec, target.output_dir, assignments, given, "besser build")
        return failure("component", refusal, data=data, cause=exc)
    except (_Refused, ConfigError, ValueError) as exc:
        return failure("component", str(exc), data=data, cause=exc)

    def shown(paths: list[str]) -> list[str]:
        return [Path(target.output_dir, path).as_posix() for path in paths]

    unused = shown(report.deleted)
    result = Result(command="component", data=data, warnings=given.warnings, notes=given.notes)
    data["deleted" if delete else "unused"] = unused
    if delete:
        result.files = sorted(shown([*report.written, *report.merged, *report.conflicted]))
        result.errors = [f"{path}: your edit and the generated code changed the same lines; resolve the conflict markers"
                         for path in shown(report.conflicted)]
        result.exit_code = EXIT_FAILED if result.errors else EXIT_OK
    if not unused:
        result.text = f"{target.output_dir} has no file that nothing uses"
    else:
        head = (f"Deleted {plural(len(unused), 'file')} that nothing used" if delete else
                f"No page and no code of yours uses {plural(len(unused), 'file')}; "
                "delete with 'besser component remove-unused --yes'")
        result.text = "\n".join([f"{head}:", *(f"  {path}" for path in unused)])
    return result


def _frontend_output(config_path: str, name: str | None) -> OutputConfig:
    """The output ``name`` of ``config_path``, or without a name the one with a frontend that can take components."""
    commands.register_project_generators(config_path)
    known = {spec.id: spec for spec in all_generators()}
    found = [output for output in load_config(config_path)
             if output.generator in known and "components" in known[output.generator].options]
    if name is not None:
        found = [output for output in found if output.name == name]
    if len(found) == 1:
        return found[0]
    if found:
        raise _Refused(f"{config_path} has several outputs with a frontend: name one with --output "
                       f"({', '.join(output.name for output in found)})")
    raise _Refused(f"{config_path} has no output {f'{name!r} ' if name else ''}with a React frontend (web_app or react)")


def _deleted_files(target: OutputConfig, component: str) -> dict[str, str]:
    """``component`` and the library files it imports that were generated and that their owner deleted, by path, with
    their text: a build leaves deleted files deleted, and who asks for the component wants them back."""
    from besser.generators.react.used_files import imported_files, library_templates

    found: dict[str, str] = {}
    whole = regeneration.EarlierOutput.read(target.output_dir)
    for earlier in (whole, whole.inside("frontend")):
        waiting, seen = [component], set()
        while waiting:
            rel = waiting.pop()
            if rel in seen or rel not in earlier.recorded:
                continue
            seen.add(rel)
            waiting.extend(imported_files(rel, earlier.recorded[rel], library_templates()))
            path = Path(earlier.folder, rel)
            if not os.path.lexists(path):
                found[path.as_posix()] = earlier.recorded[rel]
    return found


def _with_component(text: str, output: str, name: str) -> str:
    """The configuration ``text`` with ``name`` in the option ``components`` of ``output``, and nothing else changed.

    Raises:
        _Refused: The options are written in a way this does not edit.
    """
    bom, text = text[:text.startswith("\ufeff")], text.removeprefix("\ufeff")
    expected = tomllib.loads(text)
    options = expected["output"][output].setdefault("options", {})
    options["components"] = [name, *options.get("components", [])]
    newline = "\r\n" if "\r\n" in text else "\n"
    table = rf"""^[ \t]*\[[ \t]*output[ \t]*\.[ \t]*["']?{re.escape(output)}["']?[ \t]*"""
    end = r"\][^\n]*(?:\n|\Z)"
    body = r"(?:(?![ \t]*\[)[^\n]*(?:\n|\Z))*?"  # the lines up to the next table
    own = rf"""{table}\.[ \t]*["']?options["']?[ \t]*{end}"""
    inline = rf"{table}{end}{body}[ \t]*options[ \t]*=[ \t]*\{{"
    array = r"components[ \t]*=[ \t]*\["
    entry = f'components = ["{name}"]'
    # The first that says what is expected is the edit: in a list, an inline table, a table, or an output without options
    for place, added in (
            *((where + array, item) for item in (f'"{name}", ', f'"{name}"')
              for where in (rf"{inline}[^\n]*?\b", rf"{own}{body}[ \t]*")),
            (inline, f" {entry},"), (inline, f" {entry} "),
            (own, f"{entry}{newline}"),
            (rf"{table}{end}", f"options = {{ {entry} }}{newline}")):
        match = re.search(place, text, re.MULTILINE)
        if match is None:
            continue
        head = text[:match.end()]
        if added.endswith(newline) and not head.endswith("\n"):
            head += newline
        edited = head + added + text[match.end():]
        try:
            if tomllib.loads(edited) == expected:
                return bom + edited
        except tomllib.TOMLDecodeError:
            pass
    raise _Refused(f'add "{name}" to the option components of [output.{output}] yourself (components = ["{name}"]), '
                   "then run 'besser build': its options are written in a way this command does not edit")
