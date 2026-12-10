"""A GitHub deploy exports each agent as buml/agent_model_<slug>.py, whatever the agent is called.

The file name comes from the agent diagram's title. ``agent_slug`` keeps only identifier
characters, and the deploy joins it to the export folder with ``safe_join``, which refuses
a path outside that folder; these tests pin that every title still lands in ``buml/``.
"""

import copy
from types import SimpleNamespace

import pytest

from besser.generators.web_app.web_app_generator import agent_slug
from besser.utilities.web_modeling_editor.backend.routers import github_deploy_api
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.utils import sanitize_name
from tests.utilities.web_modeling_editor.backend.spec_driven.test_model_assembly import CLASS_DIAGRAM_MODEL
from tests.utilities.web_modeling_editor.backend.test_deploy_live_urls import (
    AGENT_DIAGRAM, GUI_DIAGRAM, _AgentGenerator, _WebAppGenerator,
)
from tests.utilities.web_modeling_editor.backend.test_github_round_trip import SESSION, _call
from tests.utilities.web_modeling_editor.backend.test_github_round_trip import github  # noqa: F401 (fixture)

TITLES = ["Helper", "My Agent", "../../escape", "..", "/etc/passwd", "a\\..\\b", "．．／x", "Bücher"]


@pytest.mark.parametrize("title", TITLES)
@pytest.mark.parametrize("target", ["agent", "webapp"])
def test_the_agent_model_is_exported_inside_buml(github, monkeypatch, title, target):  # noqa: F811
    agent = copy.deepcopy(AGENT_DIAGRAM)
    agent["title"] = title
    diagrams = {"AgentDiagram": [agent]}
    if target == "webapp":
        gui = copy.deepcopy(GUI_DIAGRAM)
        gui["model"]["pages"][0]["frames"][0]["component"]["components"].append(
            {"type": "agent-component", "attributes": {"id": "chat", "agent-name": title}})
        diagrams.update({"ClassDiagram": [{"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}],
                         "GUINoCodeDiagram": [gui]})
    generator = _AgentGenerator if target == "agent" else _WebAppGenerator
    monkeypatch.setattr(github_deploy_api, "get_generator_info",
                        lambda _name: SimpleNamespace(generator_class=generator))

    r = _call("POST", "/besser_api/github/deploy-webapp", headers=SESSION, json={
        "name": "bot", "diagrams": diagrams, "currentDiagramIndices": {key: 0 for key in diagrams},
        "deploy_config": {"target": target, "repo_name": "bot"},
    })

    assert r.status_code == 200, r.text
    pushed = set(github.files(github.repos["ana/bot"]))
    assert f"buml/agent_model_{agent_slug(sanitize_name(title))}.py" in pushed
    assert [path for path in pushed if "agent_model_" in path and not path.startswith("buml/")] == []


def test_webapp_deploy_refuses_agent_components_when_the_only_agent_has_no_states(github, monkeypatch):  # noqa: F811
    """The skipped agent would leave the deployed app with agent components that cannot work."""
    components_only = {"id": "agent-1", "title": "Helper", "model": {
        "version": "4.0.0", "type": "AgentDiagram", "nodes": [], "edges": [],
        "components": {"i1": {"id": "i1", "type": "AgentIntent", "name": "Greet", "bodies": []}}}}
    gui = copy.deepcopy(GUI_DIAGRAM)
    gui["model"]["pages"][0]["frames"][0]["component"]["components"].append(
        {"type": "agent-component", "attributes": {"id": "chat", "agent-name": "Helper"}})
    diagrams = {"AgentDiagram": [components_only], "GUINoCodeDiagram": [gui],
                "ClassDiagram": [{"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}]}
    monkeypatch.setattr(github_deploy_api, "get_generator_info",
                        lambda _name: SimpleNamespace(generator_class=_WebAppGenerator))

    r = _call("POST", "/besser_api/github/deploy-webapp", headers=SESSION, json={
        "name": "bot", "diagrams": diagrams, "currentDiagramIndices": {key: 0 for key in diagrams},
        "deploy_config": {"target": "webapp", "repo_name": "bot"},
    })

    assert r.status_code == 400, r.text
    assert "'Helper' has no states" in r.json()["detail"]
    assert "ana/bot" not in github.repos
