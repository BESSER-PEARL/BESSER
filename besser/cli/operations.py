"""The operations of ``besser model``: which model of the file each changes, and how it is run.

A file can hold models of several kinds. Each kind that can be edited has one entry in ``EDITORS``. An operation
of one kind (``add-class``, ``add-intent``) goes to the file's model of that kind; one that several kinds have
(``rename``, ``add-state``) goes to the model that holds the element it names. The kinds share the arguments of
such an operation too: one that the model's kind does not take is refused.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Callable, Mapping, NamedTuple, Sequence

from besser.BUML.metamodel.structural import DomainModel
from besser.cli import agent_edit, state_machine_edit
from besser.cli.element_edit import ELEMENT_EDITORS, ELEMENT_OPERATIONS, SHARED_ELEMENT_OPERATIONS, makes
from besser.cli.element_edit import names_element as names_model_element
from besser.cli.loading import LoadedModel, LoadedModels
from besser.cli.model_edit import DOMAIN_OPERATIONS, EditError, Edited, ModelEditor, Operation, new_gui_code
from besser.cli.model_edit import resolve as resolve_in_domain
from besser.cli.request_edit import REQUEST_OPERATIONS

_DOMAIN_OPERATIONS = {**DOMAIN_OPERATIONS, **REQUEST_OPERATIONS}


def _names_in_domain(model: DomainModel, path: str) -> bool:
    try:
        resolve_in_domain(model, path)
    except EditError:
        return False
    return True


class KindEditor(NamedTuple):
    """How the models of one kind are edited."""

    editor: type[ModelEditor]
    # Operation name -> the function that makes it: (editor, **arguments) -> Edited.
    operations: Mapping[str, Callable[..., Edited]]
    # Whether a path, as ``rename`` and ``remove`` take it, names something the model holds.
    names: Callable[[Any, str], bool]
    # What the model holds and can never use, a line each: a warning when a change leaves it so.
    loose_ends: Callable[[Any], list[str]] = lambda model: []


# Model kind -> its editor. The order is the one a message lists the kinds in.
EDITORS: dict[str, KindEditor] = {
    "domain": KindEditor(ModelEditor, {name: run for name, (_, run) in _DOMAIN_OPERATIONS.items()}, _names_in_domain),
    "agent": KindEditor(
        agent_edit.AgentEditor,
        {**{name: run for name, (_, run) in agent_edit.AGENT_OPERATIONS.items()}, **agent_edit.SHARED_OPERATIONS},
        agent_edit.names_element, agent_edit.loose_ends),
    "state_machine": KindEditor(
        state_machine_edit.StateMachineEditor,
        {**{name: run for name, (_, run) in state_machine_edit.STATE_MACHINE_OPERATIONS.items()},
         **state_machine_edit.SHARED_OPERATIONS},
        state_machine_edit.names_element, state_machine_edit.loose_ends),
    **{kind: KindEditor(editor, {**{name: run for name, (_, run) in ELEMENT_OPERATIONS.items()},
                                 **SHARED_ELEMENT_OPERATIONS}, names_model_element)
       for kind, editor in ELEMENT_EDITORS.items()},
}
# Operation name -> its summary with the arguments it takes, for help and batch lines.
OPERATIONS: dict[str, str] = {name: summary for name, (summary, _) in {
    **_DOMAIN_OPERATIONS, **agent_edit.AGENT_OPERATIONS, **state_machine_edit.STATE_MACHINE_OPERATIONS,
    **ELEMENT_OPERATIONS}.items()}
# The operations on a file without the model they are about: they add it.
ADDS_MODEL = ("add-agent", "add-state-machine")
# The arguments of add-class that ask for a page of it.
_PAGE_ARGUMENTS = ("screen", "title", "route", "rows")
# The arguments by which an operation names an element the model holds.
_ELEMENT_ARGUMENTS = ("path", "source", "state_name")


def kinds_of(operation_name: str) -> list[str]:
    """The kinds of model that have the operation."""
    return [kind for kind, editor in EDITORS.items() if operation_name in editor.operations]


def model_kind_of(operation: Operation, loaded: LoadedModels, use: Sequence[str] = ()) -> str:
    """The kind of the model ``operation`` changes in the file.

    Raises:
        EditError: The file holds several models it could change, or none of several kinds.
    """
    kinds = kinds_of(operation.name)
    if len(kinds) == 1:
        return kinds[0]
    held = [kind for kind in kinds if loaded.of_kind(kind)]
    if not held:
        adds = [f"add-{kind.replace('_', '-')}" for kind in kinds]
        start = (f"add one to it ({' or '.join(f'besser model {name} NAME' for name in adds)})"
                 if set(adds) <= set(ADDS_MODEL) else "start one in a file of its own: besser new FILE --kind KIND")
        raise EditError(f"{loaded.path} has no model '{operation.name}' can change ({', '.join(kinds)}); {start}")
    named = [kind for kind in held if any(model.names & set(use) for model in loaded.of_kind(kind))]
    if len(held) == 1 or len(named) == 1:
        return named[0] if len(named) == 1 else held[0]
    if "class_name" in operation.args:  # add-element: the model that can hold one
        makers = [kind for kind in held if makes(kind, loaded, operation.args["class_name"])]
        if len(makers) < 2:
            return makers[0] if makers else held[0]
        held = makers
    path = next((operation.args[name] for name in _ELEMENT_ARGUMENTS if name in operation.args), None)
    if path is None:
        raise EditError(f"{loaded.path} holds several models '{operation.name}' can change ({', '.join(held)}): "
                        "name one with --use")
    holders = [kind for kind in held if any(EDITORS[kind].names(model.model, path) for model in _used(loaded, use, kind))]
    if len(holders) > 1:
        models = " and ".join(f"the {_words(kind)}" for kind in holders)
        prefixed = "" if "domain" not in holders or len(holders) > 2 else \
            f", or write state.{path}, intent.{path} (or llm., tool., ...) for the agent's" if "agent" in holders else \
            f", or write state.{path} or event.{path} for the state machine's" if "state_machine" in holders else ""
        raise EditError(f"both {models} of {loaded.path} have '{path}': name the model with --use{prefixed}")
    return holders[0] if holders else held[0]


def _used(loaded: LoadedModels, use: Sequence[str], kind: str) -> list[LoadedModel]:
    """The file's models of ``kind``: those ``use`` names, else all."""
    models = loaded.of_kind(kind)
    return [model for model in models if model.names & set(use)] or models


def _words(kind: str) -> str:
    return kind.replace("_", " ") + ("" if kind in ("agent", "state_machine") else " model")


def _takes(kind: str, operation_name: str, argument: str) -> bool:
    """Whether the operation has the argument on a model of ``kind``."""
    parameters = inspect.signature(EDITORS[kind].operations[operation_name]).parameters.values()
    return any(parameter.name == argument or parameter.kind is parameter.VAR_KEYWORD for parameter in parameters)


def _arguments(operation: Operation, kind: str) -> dict[str, Any]:
    """The arguments of ``operation`` that it takes on a model of ``kind``.

    Raises:
        EditError: One that only another kind of model takes was given.
    """
    taken = {name: value for name, value in operation.args.items() if _takes(kind, operation.name, name)}
    for name, value in operation.args.items():
        if name not in taken and value is not None and value is not False:
            others = " or ".join(_words(other) for other in kinds_of(operation.name)
                                 if _takes(other, operation.name, name))
            raise EditError(f"--{name.replace('_', '-')} is for the {others} of a file, not for its {_words(kind)}")
    return taken


def _adds_page(operation: Operation) -> bool:
    """Whether ``operation`` adds a page, which the first one adds a GUI model for."""
    return operation.name in ("add-screen", "add-page") or (
        operation.name == "add-class" and any(operation.args[name] not in (None, False) for name in _PAGE_ARGUMENTS))


def _with_gui_model(path: Path, text: str, use: Sequence[str]) -> tuple[str, str]:
    """``text`` with a GUI model that has no screen yet, when it has none, and what was added, for the summary."""
    editor = ModelEditor(path, text, use)
    if editor.gui_models():
        return text, ""
    var, code = new_gui_code(editor)
    state_machine_edit.add_model(editor, var, code)
    return editor.finish(), f"added GUI model {var}; "


def run_operation(path: Path, text: str, operation: Operation, kind: str, use: Sequence[str] = ()) -> Edited:
    """Apply ``operation`` to the model of ``kind`` in the text of the model file at ``path``.

    Raises:
        EditError: The operation does not apply to this model, or the file cannot be edited where it is needed.
    """
    arguments = _arguments(operation, kind)
    text, added = _with_gui_model(path, text, use) if _adds_page(operation) else (text, "")
    editor = EDITORS[kind].editor(path, text, use, required=operation.name not in ADDS_MODEL)
    edited = EDITORS[kind].operations[operation.name](editor, **arguments)
    edited.summary = added + edited.summary
    return edited
