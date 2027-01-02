"""The generator's options that a run chooses from the request and every later run of the app keeps.

What a generator offers is declared once, in ``besser.generators.registry``. The run asks for the options in one
forced call whose schema is that declaration (:func:`options_tool`), starts the generator with them and records them
(``generator_options`` of the recipe and of the checkpoint). Regenerating the app's files after a model change starts
the generator with the same options, so nothing that was left out on purpose comes back.
"""

from __future__ import annotations

import copy
import json
import logging
from typing import Any

from besser.generators.registry import GENERATORS, GeneratorSpec
from besser.generators.runner import GeneratorInputError, check_options
from besser.spec_driven_agent.agent.tool_executor import normalize_arguments

logger = logging.getLogger(__name__)

OPTIONS_TOOL = "choose_options"
#: Not asked for: the ``add_component`` tool adds a component when code of the app needs it.
_ADDED_LATER = frozenset({"components"})


def generator_of(tool: Any) -> GeneratorSpec | None:
    """The generator behind the agent's tool named ``tool``; None for any other value (a recipe may hold one)."""
    return next((spec for spec in GENERATORS if spec.agent_tool is not None and spec.agent_tool.name == tool), None)


def options_tool(spec: GeneratorSpec) -> dict[str, Any] | None:
    """The tool the options of ``spec`` are chosen with; None when there is nothing to choose."""
    offered = {name: copy.deepcopy(schema) for name, schema in spec.agent_tool.parameters.items()
               if name not in _ADDED_LATER}
    if not offered:
        return None
    return {"name": OPTIONS_TOOL, "description": f"Choose the options of {spec.agent_tool.name}.",
            "input_schema": {"type": "object", "properties": offered}}


def options_prompt(spec: GeneratorSpec, request: str) -> str:
    return (
        f"User request: {request}\n\n"
        f"The app is started with {spec.agent_tool.name}: {spec.agent_tool.description}\n\n"
        "Give an option only when the request itself asks for what it does, or rules it out ('without Docker': "
        "docker=false; 'a read-only API': http_methods=[\"GET\"]). Leave out every other option, also one whose default "
        "you agree with: its default applies. An option holds for the whole app: leave it out when a part of the app "
        "needs what it takes away. A request that names no such choice gets an empty answer."
    )


def usable_options(spec: GeneratorSpec, answer: Any) -> tuple[dict[str, Any], list[str]]:
    """The options in ``answer`` (a model's, or a recipe's) that ``spec`` offers and that have a value it takes, and
    what is wrong with each other one. An empty value is no choice."""
    answer = answer if isinstance(answer, dict) else {}
    given = {name: value for name, value in answer.items() if value not in (None, "", [])}
    unknown = [f"{str(name)[:40]!r} is no option" for name in given if name not in spec.agent_tool.parameters]
    typed, problems = normalize_arguments(
        {"properties": spec.agent_tool.parameters},
        {name: value for name, value in given.items() if name in spec.agent_tool.parameters})
    options = {}
    for name, value in typed.items():
        try:
            check_options(spec, {name: value})
        except GeneratorInputError as exc:
            problems.append(str(exc))
        else:
            options[name] = value
    return options, unknown + problems


def options_text(options: dict[str, Any]) -> str:
    return ", ".join(f"{name}={json.dumps(value)}" for name, value in options.items())


def options_note(options: dict[str, Any]) -> str:
    """What the agent reads of the options, at the top of the inventory; "" without any."""
    if not options:
        return ""
    return (f"The app was generated with these options, which the user's request asked for: {options_text(options)}. What "
            "they leave out (routes, files) is left out on purpose: do not write it, and do not list or repair it as "
            "missing, unless the newest request asks for it.")
