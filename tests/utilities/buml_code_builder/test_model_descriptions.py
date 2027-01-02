"""An exported model with a description runs.

The builders write ``Agent('name', metadata=Metadata(description=...))`` and
``ObjectModel(name=..., objects=..., metadata=...)``, but neither class accepted ``metadata``:
an agent or object diagram with a free comment on the canvas gave a file that failed on its
model line with ``unexpected keyword argument 'metadata'``.
"""
import runpy

import pytest

from besser.BUML.metamodel.object import ObjectModel
from besser.BUML.metamodel.project import Project
from besser.BUML.metamodel.state_machine.agent import Agent
from besser.BUML.metamodel.state_machine.state_machine import StateMachine
from besser.BUML.metamodel.structural import Class, DomainModel, Metadata
from besser.utilities.buml_code_builder.agent_model_builder import agent_model_to_code
from besser.utilities.buml_code_builder.domain_model_builder import domain_model_to_code
from besser.utilities.buml_code_builder.project_builder import project_to_code
from besser.utilities.buml_code_builder.state_machine_builder import state_machine_to_code
from besser.utilities.web_modeling_editor.backend.services.converters import agent_buml_to_json, process_agent_diagram

TEXT = 'Greets a "new" user\nand says goodbye'


def _agent():
    agent = Agent("greeter", metadata=Metadata(description=TEXT))
    agent.new_state("start", initial=True)
    return agent


def _state_machine():
    machine = StateMachine("light", metadata=Metadata(description=TEXT))
    machine.new_state("red", initial=True)
    return machine


def _objects():
    box = Class(name="Box")
    return (DomainModel(name="Boxes", types={box}),
            ObjectModel(name="Shelf", objects={box("first").build()}, metadata=Metadata(description=TEXT)))


def _write_alone(kind, path):
    if kind == "agent":
        agent_model_to_code(_agent(), path)
    elif kind == "state-machine":
        state_machine_to_code(_state_machine(), path)
    else:
        domain, objects = _objects()
        domain_model_to_code(domain, path, objectmodel=objects)


@pytest.mark.parametrize("kind, variable", [
    ("agent", "agent"), ("state-machine", "sm"), ("objects", "object_model")])
def test_a_file_with_a_description_runs(kind, variable, tmp_path):
    path = str(tmp_path / "model.py")
    _write_alone(kind, path)

    assert runpy.run_path(path)[variable].metadata.description == TEXT


def test_a_project_with_descriptions_runs(tmp_path):
    path = str(tmp_path / "project.py")
    project_to_code(Project(name="P", models=[*_objects(), _agent(), _state_machine()]), path)

    models = runpy.run_path(path)["project"].models

    assert {type(model).__name__: model.metadata.description for model in models if model.metadata} == {
        "ObjectModel": TEXT, "Agent": TEXT, "StateMachine": TEXT}


def test_the_agent_description_is_read_back_by_the_editor(tmp_path):
    path = tmp_path / "agent.py"
    agent_model_to_code(_agent(), str(path))

    model = agent_buml_to_json(path.read_text(encoding="utf-8"))

    assert process_agent_diagram({"title": "greeter", "model": model}).metadata.description == TEXT
