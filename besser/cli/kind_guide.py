"""The guide of a project without a web application: one short text, filled in for the kind of its model.

``agent_files.GUIDE`` describes the generated backend: its routes, ``extensions.py``, its tests. A neural
network, a process or a deployment has none of them. ``tests/cli/test_kind_guide.py`` runs every command below
on the starter of its kind.
"""

from __future__ import annotations

from typing import NamedTuple, Sequence


class _Kind(NamedTuple):
    what: str
    changes: tuple[str, ...]  # operations of 'besser model', as typed after it
    result: str = "`besser view model.py -o model.html` draws it; no generator reads it."
    classes: bool = True  # whether 'besser schema' lists the classes add-element takes


_KINDS = {
    "domain": _Kind(
        "a class diagram",
        ('add-class Loan number:str "due:date?" paid:bool=false', 'add-attribute Book "isbn:str?"',
         'add-association loan_book "loans:Loan[*]" "book:Book[1]"', 'add-constraint Book "self.pages > 0"',
         "rename Book.pages length", "remove Loan.paid"),
        "", classes=False),
    "object": _Kind(
        "objects of the classes in the same file",
        ("add-element Library branch city=Wiltz", "set-element dune title=Messiah", "remove branch",
         'add-attribute Book "isbn:str?"'),
        "The JSON file holds the objects. An object that needs a link goes in one batch with it:\n"
        "`add-element Book hobbit title=Hobbit`, `connect city_library hobbit`.", classes=False),
    "nn": _Kind(
        "a neural network",
        ("add-element DropoutLayer drop rate=0.5 --before output", "set-element drop rate=0.3",
         "rename drop regularize", "remove regularize"),
        "The generated script trains the network when the model has a Configuration and datasets."),
    "quantum": _Kind(
        "a quantum circuit",
        ("add-element PauliZGate target_qubit=1", "set-element PauliZGate target_qubit=0", "remove PauliZGate"),
        "`besser run` runs the circuit and prints the counts (`--install` first, once, when a package is missing)."),
    "bpmn": _Kind(
        "a BPMN process",
        ('add-element Task "Pack order" task_type=manual', 'connect "Ship order" "Pack order"',
         'set-element "Pack order" task_type=user', 'remove "Ship order:Pack order"'),
        "The `.bpmn` file opens in any BPMN tool."),
    "deployment": _Kind(
        "a cloud deployment",
        ("add-element Zone europe-west1-c --in europe-west1", "rename europe-west1-c europe-west1-d",
         "remove europe-west1-d"),
        "It is Terraform code: leave `terraform apply`, which `setup.bat` runs, to the user. `num_nodes` and zones are not\n"
        "written in it: Google's Autopilot chooses them, `nodes.tf` holds those of AWS."),
    "uml_deployment": _Kind(
        "a UML deployment diagram",
        ("add-element Artifact cache --in AppServer", "connect web_ui cache --as DeploymentDependency",
         "rename cache redis", "remove redis"),
        "`besser run` starts it with Docker."),
    "feature": _Kind(
        "a feature model",
        ("add-element Feature Stylus --in EReader --as optional", "rename Stylus Pen", "remove Pen")),
    "component": _Kind(
        "a UML component diagram",
        ("add-element Component Search", "connect WebUI Search --as ComponentDependency", "rename Search Finder",
         "remove Finder")),
    "kg": _Kind(
        "a knowledge graph",
        ('add-element KGClass Publisher', "connect Publisher Person", "remove Publisher")),
    "state_machine": _Kind(
        "a state machine",
        ("add-state refunded --final", "add-transition paid refunded --event refund_sent",
         'set-body paid --code "def send_invoice(session): ..."', "rename parcel_sent shipped_out",
         "remove refunded"), classes=False),
}


def _changes(kind: str) -> str:
    lines = [f"- `{change}`" for change in _KINDS[kind].changes]
    if _KINDS[kind].classes:
        lines.append(f"- the classes and their options: `besser schema {kind}`")
    return "\n".join(lines)


def kind_guide(kinds: Sequence[str], folders: Sequence[str] = ()) -> str | None:
    """The guide for a ``model.py`` with models of ``kinds``, generated into ``folders``; None when it has no
    text for one of the kinds."""
    if not kinds or any(kind not in _KINDS for kind in kinds):
        return None
    what = " and ".join(_KINDS[kind].what for kind in kinds)
    changes = "\n".join(_changes(kind) for kind in kinds)
    results = "".join(f"{_KINDS[kind].result}\n" for kind in kinds if _KINDS[kind].result)
    if folders:
        shown = ", ".join(f"`{folder}/`" for folder in folders)
        intro = f"`model.py` holds {what}; `besser` generates {shown} from it."
        after = (f"Then `besser apply`: it validates the model and brings {shown} up to it. Never edit a generated "
                 "file:\nyour own code goes in another folder.")
    else:
        intro, after = f"`model.py` holds {what}.", "Then `besser validate model.py`."
    return f"""\
## BESSER: model-driven code

{intro}

Read `besser info model.py`: the whole model. Not `model.py`, generated files or `--help`.

Change it with `besser model`: one line back says what changed, and it writes only a valid model. For example:
{changes}
- several changes in one call: `besser model batch - <<'EOF'` with one change per line.

{after}
{results}"""
