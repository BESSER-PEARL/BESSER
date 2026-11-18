"""A state transition's event parameters survive JSON -> B-UML -> JSON unchanged.

The editor writes them as an ordered list of strings (older files: a ``{"0": ...}`` dict). The
converter used to write them back as ``str(params)``, a Python repr the editor cannot read.
"""

import copy
import json
from pathlib import Path

import pytest

from besser.utilities.web_modeling_editor.backend.models.diagram_v4 import DiagramModelV4
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.state_machine_converter import (
    state_machine_object_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.state_machine_processor import (
    process_state_machine,
)

FIXTURE = Path(__file__).resolve().parents[5] / "fixtures" / "v4" / "state_machine_basic.json"


@pytest.mark.parametrize("params", [["order_id", "amount"], {"0": "order_id", "1": "amount"}])
def test_event_params_come_back_as_sent(params):
    diagram = copy.deepcopy(json.loads(FIXTURE.read_text(encoding="utf-8")))
    edge = next(e for e in diagram["model"]["edges"] if e["data"].get("name") == "go")
    edge["data"]["params"] = params

    written = state_machine_object_to_json(process_state_machine(diagram))

    [back] = [e for e in written["edges"] if e["data"].get("name") == "go"]
    assert back["data"]["params"] == params
    DiagramModelV4.model_validate_json(json.dumps(written))
