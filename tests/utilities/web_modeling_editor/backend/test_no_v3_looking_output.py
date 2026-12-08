"""No backend output, and no intermediate of it, looks like a legacy v3 diagram.

``{version: "3.x", elements, relationships}`` is what ``validators/legacy_format``
rejects with HTTP 400, so a converter must not produce it.
"""

from besser.utilities.web_modeling_editor.backend.services.converters import agent_buml_to_json
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json import agent_diagram_converter
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.project_converter import empty_model
from besser.utilities.web_modeling_editor.backend.services.validators.legacy_format import is_legacy_v3_model

AGENT_CODE = '''
from besser.BUML.metamodel.state_machine.agent import Agent

agent = Agent('Bot')
agent.add_intent  # noqa
idle = agent.new_state('idle', initial=True)
'''


def test_the_agent_flat_intermediate_carries_no_version_or_type():
    flat = agent_diagram_converter._agent_buml_to_flat_json(AGENT_CODE)

    assert "version" not in flat and "type" not in flat
    assert set(flat) <= {"size", "elements", "components", "relationships", "config"}


def test_the_flat_intermediate_of_an_unreadable_file_carries_no_version_or_type(monkeypatch):
    def fail(*_args, **_kwargs):
        raise RuntimeError("unsupported statement")

    monkeypatch.setattr(agent_diagram_converter.uuid, "uuid4", fail)
    warnings = []
    flat = agent_diagram_converter._agent_buml_to_flat_json(AGENT_CODE, warnings)

    assert warnings, "the error path was not taken"

    assert "version" not in flat and "type" not in flat


def test_agent_buml_to_json_answers_v4():
    model = agent_buml_to_json(AGENT_CODE)

    assert model["version"] == "4.0.0"
    assert "elements" not in model and "relationships" not in model
    assert not is_legacy_v3_model(model, "AgentDiagram")


def test_the_empty_gui_model_names_the_grapesjs_version_not_a_v3_diagram():
    model = empty_model("GUINoCodeDiagram")

    assert model["version"] == "0.21.13"
    assert not str(model["version"]).startswith("3.")
