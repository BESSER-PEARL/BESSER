"""The README.md of a web app downloaded from the editor starts each agent as the readme.txt of that agent does, and its
docker-compose.yml opens a port only for an agent that answers there."""

import copy
import io
import re
import zipfile

import pytest
import yaml

from tests.utilities.web_modeling_editor.backend.spec_driven.test_model_assembly import CLASS_DIAGRAM_MODEL
from tests.utilities.web_modeling_editor.backend.test_deploy_live_urls import AGENT_DIAGRAM, GUI_DIAGRAM
from tests.utilities.web_modeling_editor.backend.test_github_round_trip import _call

ON_TELEGRAM = [{"agentPlatform": "telegram"}, {"system": {"agentPlatform": "telegram"}}]


@pytest.mark.parametrize("config", ON_TELEGRAM, ids=["flat", "in sections"])
def test_an_agent_on_telegram_beside_one_in_the_web_chat(config):
    gui = copy.deepcopy(GUI_DIAGRAM)
    gui["model"]["pages"][0]["frames"][0]["component"]["components"].append(
        {"type": "agent-component", "attributes": {"id": "chat", "agent-name": "Helper"}})
    response = _call("POST", "/besser_api/generate-output-from-project", json={
        "id": "p", "type": "Project", "name": "Library", "createdAt": "2026-01-01T00:00:00Z",
        "currentDiagramType": "GUINoCodeDiagram", "settings": {"generator": "web_app"},
        "diagrams": {"ClassDiagram": [{"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}],
                     "GUINoCodeDiagram": [gui],
                     "AgentDiagram": [{**AGENT_DIAGRAM, "id": "ag2", "title": "Greeter", "config": config},
                                      AGENT_DIAGRAM]},
    })

    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        app, greeter, helper, compose = (archive.read(name).decode("utf-8") for name in (
            "README.md", "agents/greeter/readme.txt", "agents/helper/readme.txt", "docker-compose.yml"))
    commands = [re.findall(r"\n    (python .+)\n", readme)[0] for readme in (greeter, helper)]
    assert commands[0] == "python Greeter.py" and "ws.WEBSOCKET_PORT, 8766)" in commands[1]
    assert re.findall(r"\ncd agents/(.+)\n(python .+)\n", app) == [("greeter", commands[0]), ("helper", commands[1])]
    assert re.findall(r"\n\| Agent (.+) \| (.+) \|", app) == [("Greeter", "on Telegram"),
                                                             ("Helper", "ws://localhost:8766")]
    assert app.count("WEBSOCKET_PORT") == app.count("ws://") == 1
    assert app.count("before you start it, write its bot token") == 2  # with Docker and without
    assert app.count("`agents/greeter/config.yaml`, under `platforms`, `telegram`, as `token`") == 2
    assert "in config.yaml, under platforms, telegram, as token." in greeter and "token" not in helper
    services = yaml.safe_load(compose)["services"]
    assert "ports" not in services["greeter_agent"] and services["helper_agent"]["ports"] == ["8766:8765", "5001:5000"]
    assert 'VITE_AGENT_URLS={"Helper":8766}' in services["frontend"]["build"]["args"]
