"""The operations of ``besser model``: which model of the file each changes, and how it is run.

A file can hold a domain model and an agent. Most operations belong to one of them (``add-class``,
``add-intent``); ``rename`` and ``remove`` work on both and go to the one that has the element.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

from besser.cli.agent_edit import AGENT_OPERATIONS, SHARED_OPERATIONS, AgentEditor, names_element
from besser.cli.loading import LoadedModels
from besser.cli.model_edit import DOMAIN_OPERATIONS, EditError, Edited, ModelEditor, Operation, pick_model
from besser.cli.model_edit import resolve as resolve_in_domain

# Operation name -> what it does, the arguments it takes (for help and batch lines) and its function.
OPERATIONS: dict[str, tuple[str, Callable[..., Edited]]] = {**DOMAIN_OPERATIONS, **AGENT_OPERATIONS}
_EDITORS: dict[str, type[ModelEditor]] = {"domain": ModelEditor, "agent": AgentEditor}


def model_kind_of(operation: Operation, loaded: LoadedModels, use: Sequence[str] = ()) -> str:
    """The kind of model ``operation`` changes in the file: ``domain`` or ``agent``.

    Raises:
        EditError: ``rename`` or ``remove`` names an element that both models have.
    """
    if operation.name in AGENT_OPERATIONS:
        return "agent"
    if operation.name not in SHARED_OPERATIONS or not loaded.of_kind("agent"):
        return "domain"
    if not loaded.of_kind("domain"):
        return "agent"
    path = operation.args["path"]
    in_agent = names_element(pick_model(loaded, use, "agent").model, path)
    try:
        resolve_in_domain(pick_model(loaded, use, "domain").model, path)
    except EditError:
        return "agent" if in_agent else "domain"
    if in_agent:
        raise EditError(f"both the domain model and the agent of {loaded.path} have '{path}': write state.{path}, "
                        f"intent.{path} (or llm., tool., ...) for the agent's; rename the agent's to reach the other")
    return "domain"


def run_operation(path: Path, text: str, operation: Operation, kind: str, use: Sequence[str] = ()) -> Edited:
    """Apply ``operation`` to the model of ``kind`` in the text of the model file at ``path``.

    Raises:
        EditError: The operation does not apply to this model, or the file cannot be edited where it is needed.
    """
    function: Any = SHARED_OPERATIONS[operation.name] if kind == "agent" and operation.name in SHARED_OPERATIONS \
        else OPERATIONS[operation.name][1]
    # add-agent is the one operation on a file without the model it is about.
    editor = _EDITORS[kind](path, text, use, required=operation.name != "add-agent")
    return function(editor, **operation.args)
