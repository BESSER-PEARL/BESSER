"""The operations of ``besser model``: which model of the file each changes, and how it is run.

A file can hold models of several kinds. Each kind that can be edited has one entry in ``EDITORS``. An operation
of one kind (``add-class``, ``add-intent``) goes to the file's model of that kind; one that several kinds have
(``rename``, ``remove``) goes to the model that holds the element it names.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, NamedTuple, Sequence

from besser.BUML.metamodel.structural import DomainModel
from besser.cli.agent_edit import AGENT_OPERATIONS, SHARED_OPERATIONS, AgentEditor, names_element
from besser.cli.element_edit import ELEMENT_EDITORS, ELEMENT_OPERATIONS, SHARED_ELEMENT_OPERATIONS, makes
from besser.cli.element_edit import names_element as names_model_element
from besser.cli.loading import LoadedModels
from besser.cli.model_edit import DOMAIN_OPERATIONS, EditError, Edited, ModelEditor, Operation, pick_model
from besser.cli.model_edit import resolve as resolve_in_domain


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


# Model kind -> its editor. The order is the one a message lists the kinds in.
EDITORS: dict[str, KindEditor] = {
    "domain": KindEditor(ModelEditor, {name: run for name, (_, run) in DOMAIN_OPERATIONS.items()}, _names_in_domain),
    "agent": KindEditor(AgentEditor, {**{name: run for name, (_, run) in AGENT_OPERATIONS.items()},
                                      **SHARED_OPERATIONS}, names_element),
    **{kind: KindEditor(editor, {**{name: run for name, (_, run) in ELEMENT_OPERATIONS.items()},
                                 **SHARED_ELEMENT_OPERATIONS}, names_model_element)
       for kind, editor in ELEMENT_EDITORS.items()},
}
# Operation name -> its summary with the arguments it takes, for help and batch lines.
OPERATIONS: dict[str, str] = {name: summary for name, (summary, _) in {
    **DOMAIN_OPERATIONS, **AGENT_OPERATIONS, **ELEMENT_OPERATIONS}.items()}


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
        raise EditError(f"{loaded.path} has no model '{operation.name}' can change ({', '.join(kinds)})")
    named = [kind for kind in held if any(model.names & set(use) for model in loaded.of_kind(kind))]
    if len(held) == 1 or len(named) == 1:
        return named[0] if len(named) == 1 else held[0]
    class_name, path = operation.args.get("class_name"), operation.args.get("path", operation.args.get("source"))
    if class_name is not None:
        makers = [kind for kind in held if makes(kind, loaded, class_name)]
        if len(makers) < 2:
            return makers[0] if makers else held[0]
        held = makers
    if path is None:
        raise EditError(f"{loaded.path} holds several models '{operation.name}' can change ({', '.join(held)}): "
                        "name one with --use")
    holders = [kind for kind in held if EDITORS[kind].names(pick_model(loaded, use, kind).model, path)]
    if len(holders) > 1:
        models = " and ".join(f"the {kind}" if kind == "agent" else f"the {kind} model" for kind in holders)
        agent = f", or write state.{path}, intent.{path} (or llm., tool., ...) for the agent's" \
            if "agent" in holders else ""
        raise EditError(f"both {models} of {loaded.path} have '{path}': name the model with --use{agent}")
    return holders[0] if holders else held[0]


def run_operation(path: Path, text: str, operation: Operation, kind: str, use: Sequence[str] = ()) -> Edited:
    """Apply ``operation`` to the model of ``kind`` in the text of the model file at ``path``.

    Raises:
        EditError: The operation does not apply to this model, or the file cannot be edited where it is needed.
    """
    # add-agent is the one operation on a file without the model it is about.
    editor = EDITORS[kind].editor(path, text, use, required=operation.name != "add-agent")
    return EDITORS[kind].operations[operation.name](editor, **operation.args)
