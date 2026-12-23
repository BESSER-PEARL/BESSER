"""``besser convert picture.png --from image``: a picture of a class diagram as a model, read by a language model.

The one import that is not among ``importing.IMPORT_FORMATS``: it sends the picture to OpenAI and costs money,
so only ``--from image`` reaches it, never a file's extension nor the MCP server.
"""

from __future__ import annotations

import dataclasses
import tempfile
from pathlib import Path
from typing import Sequence

from besser.cli import commands
from besser.cli.importing import PICTURE_SUFFIXES, ImportFormat, import_format
from besser.cli.language_model import API_KEY_ENV, find_key
from besser.cli.output import EXIT_FAILED, EXIT_OK, EXIT_USAGE, Result, failure

NAME = "image"
SUMMARY = "a picture of a class diagram, sent to OpenAI (needs OPENAI_API_KEY or BESSER_API_KEY)"

_KEY_VARIABLE = "OPENAI_API_KEY"
# The longest answer to accept: a diagram of about a hundred classes.
_MAX_TOKENS = 8000


def convert_image(inputs: Sequence[str], output_path: str, dry_run: bool = False,
                  class_diagram: bool = False) -> Result:
    """Ask a language model for the class diagram drawn in a picture and write it as ``output_path``.

    The answer is PlantUML text. It is read by the same parser as a ``.plantuml`` file: as data, refused
    when it does not parse, and never executed.
    """
    data = {"input": inputs[0], "inputs": list(inputs), "output": output_path, "dry_run": dry_run}
    problem = _problem(inputs, output_path, dry_run, class_diagram)
    if problem:
        return failure("convert", problem, data=data)
    try:
        found = find_key([_KEY_VARIABLE])
    except ValueError as exc:
        return failure("convert", str(exc), data=data)
    if found is None:
        return failure("convert", f"--from image asks an OpenAI model and needs an API key: set {_KEY_VARIABLE} or "
                                  f"{API_KEY_ENV} in the environment", data=data)

    from besser.llm import DEFAULT_OPENAI_MODEL, LLMUpstreamError
    from besser.utilities.image_to_buml import request_plantuml

    source = Path(inputs[0])
    try:
        plantuml = request_plantuml(str(source), found[0], max_tokens=_MAX_TOKENS)
    except (LLMUpstreamError, ValueError) as exc:
        return failure("convert", f"{source}: {exc}", EXIT_FAILED, data)
    except OSError as exc:
        return failure("convert", f"{source}: {exc.strerror or exc}", data=data)
    except KeyboardInterrupt:
        return failure("convert", "stopped with Ctrl-C", EXIT_FAILED, data)

    plantuml_format = import_format("plantuml")
    with tempfile.TemporaryDirectory() as folder:
        answer = Path(folder, "answer.plantuml")
        answer.write_text(plantuml, encoding="utf-8")

        def read(_paths):
            return plantuml_format.read([answer])

        result = commands.convert(source.as_posix(), output_path, source_format=ImportFormat(
            NAME, (), plantuml_format.kind, SUMMARY, read))
        # The parser names the scratch file.
        result.errors = [error.replace(f"{answer}: ", "").replace(str(answer), "the answer")
                         for error in result.errors]
    result.data["plantuml"] = plantuml
    if result.exit_code != EXIT_OK:
        # The answer was paid for: it is shown, and the command did run even when the answer does not parse (2).
        errors = result.errors
        if result.exit_code == EXIT_USAGE:
            errors = [f"{DEFAULT_OPENAI_MODEL}'s answer is not a class diagram BESSER reads: {error}"
                      for error in errors]
        return dataclasses.replace(result, exit_code=EXIT_FAILED, errors=errors,
                                   text=f"The answer, to correct by hand and convert as a .plantuml file:\n{plantuml}")
    result.notes.append(f"{DEFAULT_OPENAI_MODEL} read the picture: compare the model with it")
    return result


def _problem(inputs: Sequence[str], output_path: str, dry_run: bool, class_diagram: bool) -> str | None:
    """Why the picture cannot be converted, or ``None``: all that is known without asking the model."""
    source, target = Path(inputs[0]), Path(output_path)
    if len(inputs) > 1:
        return f"--from image reads one picture, got {len(inputs)}"
    if source.suffix.lower() not in PICTURE_SUFFIXES:
        return f"{source}: --from image reads {', '.join(PICTURE_SUFFIXES)}"
    if not source.is_file():
        return f"{source}: no such file"
    if class_diagram:
        return "--class-diagram derives a class diagram from a knowledge graph: a picture is read as a class diagram"
    if dry_run:
        return "--dry-run cannot be combined with --from image: a preview would ask the language model too"
    if target.suffix.lower() not in (".py", ".json"):
        return f"a class diagram is written as .py or .json; got {target.name}"
    return commands._output_file_problem(target)
