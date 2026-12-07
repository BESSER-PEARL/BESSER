"""A Render deploy returns the URL the app will live at, on the first deploy too.

BESSER-PEARL/BESSER-Web-Modeling-Editor#49: the live URLs were filled only when a previous
render.yaml gave a service suffix, so a first deploy never told the user where the app is.
The URL must be the service named in the render.yaml pushed by that same deploy.
"""

import re
from types import SimpleNamespace

from besser.utilities.web_modeling_editor.backend.routers import github_deploy_api
from tests.utilities.web_modeling_editor.backend.spec_driven.test_model_assembly import CLASS_DIAGRAM_MODEL
from tests.utilities.web_modeling_editor.backend.test_github_round_trip import SESSION, _call, _write
from tests.utilities.web_modeling_editor.backend.test_github_round_trip import github  # noqa: F401 (fixture)

AGENT_DIAGRAM = {
    "id": "ag1", "title": "Helper", "model": {
        "type": "AgentDiagram",
        "elements": {"init": {"id": "init", "type": "StateInitialNode", "name": ""},
                     "s1": {"id": "s1", "type": "AgentState", "name": "Greet", "bodies": [], "fallbackBodies": []}},
        "relationships": {"t": {"type": "AgentStateTransitionInit", "name": "",
                                "source": {"element": "init"}, "target": {"element": "s1"}}},
    },
}

GUI_DIAGRAM = {
    "id": "gui1", "title": "UI", "model": {
        "title": "Library", "styles": [],
        "pages": [{"id": "home", "name": "Home", "frames": [{"component": {"type": "wrapper", "components": [
            {"type": "text", "tagName": "p", "attributes": {"id": "t"}, "content": "Welcome"},
        ]}}]}],
    },
}


class _AgentGenerator:
    def __init__(self, agent_model, output_dir, **_kwargs):
        self.output_dir = output_dir

    def generate(self):
        _write(self.output_dir, "agent.py", "# agent\n")


class _WebAppGenerator:
    def __init__(self, buml_model, gui_model, output_dir, **_kwargs):
        self.output_dir = output_dir

    def generate(self):
        _write(self.output_dir, "backend/main_api.py", "# backend\n")
        _write(self.output_dir, "frontend/package.json", "{}\n")


def _deploy(fake, monkeypatch, repo, target, use_existing=False):
    """Deploy and return the response and the service names in the render.yaml it pushed."""
    if target == "agent":
        diagrams = {"AgentDiagram": [AGENT_DIAGRAM]}
        generator = _AgentGenerator
    else:
        diagrams = {"ClassDiagram": [{"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}],
                    "GUINoCodeDiagram": [GUI_DIAGRAM]}
        generator = _WebAppGenerator
    monkeypatch.setattr(github_deploy_api, "get_generator_info",
                        lambda _name: SimpleNamespace(generator_class=generator))
    r = _call("POST", "/besser_api/github/deploy-webapp", headers=SESSION, json={
        "name": repo, "diagrams": diagrams, "currentDiagramIndices": {key: 0 for key in diagrams},
        "deploy_config": {"target": target, "repo_name": repo, "use_existing": use_existing},
    })
    assert r.status_code == 200, r.text
    render_yaml = fake.files(fake.repos[f"ana/{repo}"])["render.yaml"][1].decode()
    return r.json(), re.findall(r"^  - type: web\n    name: (\S+)", render_yaml, flags=re.M)


def test_a_first_chatbot_deploy_returns_the_chatbot_url(github, monkeypatch):  # noqa: F811
    data, names = _deploy(github, monkeypatch, "my-chatbot", "agent")

    assert data["is_first_deploy"] is True
    assert data["deployment_urls"]["live_chatbot"] == f"https://{names[0]}.onrender.com"


def test_a_chatbot_redeploy_keeps_its_url(github, monkeypatch):  # noqa: F811
    first, _ = _deploy(github, monkeypatch, "my-chatbot", "agent")
    again, names = _deploy(github, monkeypatch, "my-chatbot", "agent", use_existing=True)

    assert again["is_first_deploy"] is False
    assert again["deployment_urls"]["live_chatbot"] == first["deployment_urls"]["live_chatbot"]
    assert again["deployment_urls"]["live_chatbot"] == f"https://{names[0]}.onrender.com"


def test_a_first_web_app_deploy_returns_the_frontend_and_backend_urls(github, monkeypatch):  # noqa: F811
    data, (backend, frontend) = _deploy(github, monkeypatch, "library", "webapp")

    assert data["is_first_deploy"] is True
    assert data["deployment_urls"]["live_backend"] == f"https://{backend}.onrender.com"
    assert data["deployment_urls"]["live_frontend"] == f"https://{frontend}.onrender.com"


def test_a_long_named_web_app_redeploy_points_at_its_real_frontend(github, monkeypatch):  # noqa: F811
    # 25 characters: "<name>-frontend-<suffix>" passes Render's 40-character limit and is
    # shortened in render.yaml, so a hand-built URL named a host that does not exist.
    repo = "hotel-booking-system-demo"
    first, _ = _deploy(github, monkeypatch, repo, "webapp")
    again, (backend, frontend) = _deploy(github, monkeypatch, repo, "webapp", use_existing=True)

    assert again["is_first_deploy"] is False
    assert again["deployment_urls"]["live_frontend"] == f"https://{frontend}.onrender.com"
    assert again["deployment_urls"]["live_backend"] == f"https://{backend}.onrender.com"
    assert again["deployment_urls"]["live_frontend"] == first["deployment_urls"]["live_frontend"]
