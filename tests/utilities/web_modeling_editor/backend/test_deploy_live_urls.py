"""A Render deploy returns the URL the app will live at, on the first deploy too.

BESSER-PEARL/BESSER-Web-Modeling-Editor#49: the live URLs were filled only when a previous
render.yaml gave a service suffix, so a first deploy never told the user where the app is.
The URL must be the service named in the render.yaml pushed by that same deploy.
"""

import copy
import re
from types import SimpleNamespace

import pytest

from besser.generators.web_app import WebAppGenerator
from besser.utilities.web_modeling_editor.backend.routers import github_deploy_api
from tests.utilities.web_modeling_editor.backend.spec_driven.test_model_assembly import CLASS_DIAGRAM_MODEL
from tests.utilities.web_modeling_editor.backend.test_github_round_trip import SESSION, _call, _write
from tests.utilities.web_modeling_editor.backend.test_github_round_trip import github  # noqa: F401 (fixture)

AGENT_DIAGRAM = {
    "id": "ag1", "title": "Helper", "model": {
        "version": "4.0.0", "type": "AgentDiagram",
        # v4: the initial state is the ``data.initial`` flag (no init node or edge).
        "nodes": [{"id": "s1", "type": "AgentState", "position": {"x": 0, "y": 0}, "width": 200, "height": 100,
                   "data": {"name": "Greet", "initial": True, "bodies": [], "fallbackBodies": []}}],
        "edges": [],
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
    render_yaml = fake.files(fake.repos[f"ana/{repo}".lower()])["render.yaml"][1].decode()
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


def test_a_web_app_deploy_fixes_no_localhost_address(github, monkeypatch):  # noqa: F811
    """The pushed frontend/.env set http://localhost:8000 and ws://localhost:8765, so a phone that opened the app at
    the computer's network address called itself, and the README's backend command answered that computer only."""
    gui = copy.deepcopy(GUI_DIAGRAM)
    gui["model"]["pages"][0]["frames"][0]["component"]["components"].append(
        {"type": "agent-component", "attributes": {"id": "chat", "agent-name": "Q&A Agent"}})
    diagrams = {"ClassDiagram": [{"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}],
                "GUINoCodeDiagram": [gui], "AgentDiagram": [{**AGENT_DIAGRAM, "title": "Q&A Agent"}]}
    monkeypatch.setattr(github_deploy_api, "get_generator_info",
                        lambda _name: SimpleNamespace(generator_class=WebAppGenerator))

    r = _call("POST", "/besser_api/github/deploy-webapp", headers=SESSION, json={
        "name": "library", "diagrams": diagrams, "currentDiagramIndices": {key: 0 for key in diagrams},
        "deploy_config": {"target": "webapp", "repo_name": "library"},
    })

    assert r.status_code == 200, r.text
    pushed = github.files(github.repos["ana/library"])
    settings = [line for line in pushed["frontend/.env"][1].decode().splitlines() if not line.startswith("#")]
    assert settings == []
    # The README of the repository gives the commands of the generated app's own.
    readme = pushed["README.md"][1].decode()
    assert "\ncd backend\npip install -r requirements.txt\npython main_api.py\n" in readme
    assert '\npython "Q&A_Agent.py"\n' in readme and "\nnpm run dev\n" in readme
    assert "http://<address of this computer>:3000" in readme
    headings = [line for line in readme.splitlines() if line.startswith("## ")]
    assert headings.index("## Deploy") < headings.index("## Run it") < headings.index("## Tech Stack")
    assert len(headings) == len(set(headings))


def test_the_local_settings_of_a_deployed_web_app_hold_no_address():
    assert [line for line in github_deploy_api._LOCAL_ENV.splitlines() if not line.startswith("#")] == []


def test_a_web_app_deploy_keeps_the_ignore_files_of_the_repo(github, monkeypatch):  # noqa: F811
    """The generated app came to hold a .gitignore, so deploying again to a repo replaced the one its owner
    keeps there, with rules such as "*.pem". A file the repo lacks is still added."""
    generate = _WebAppGenerator.generate

    def generate_with_ignore_files(self):
        generate(self)
        for path in (".gitignore", "backend/.dockerignore", "frontend/.dockerignore"):
            _write(self.output_dir, path, "# generated\n")

    monkeypatch.setattr(_WebAppGenerator, "generate", generate_with_ignore_files)
    repo = github.create_repo("library", files={".gitignore": "*.pem\n", "backend/.dockerignore": "secrets/\n"})
    _deploy(github, monkeypatch, "library", "webapp", use_existing=True)

    files = {path: content.decode() for path, (_, content) in github.files(repo).items() if path.endswith("ignore")}
    assert files == {".gitignore": "*.pem\n", "backend/.dockerignore": "secrets/\n",
                     "frontend/.dockerignore": "# generated\n"}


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


@pytest.mark.parametrize("repo", ["shop.app", "My_Shop"])
@pytest.mark.parametrize("target", ["webapp", "agent"])
def test_an_existing_repo_is_updated_under_its_exact_name(github, monkeypatch, repo, target):  # noqa: F811
    """The name was sanitized first, so a deploy to ``shop.app`` created a second repository,
    ``shopapp``, and reported success; ``shop.app`` never changed."""
    linked = github.create_repo(repo, files={"README.md": "# x\n"})
    before = github.ref(linked, "main")

    data, names = _deploy(github, monkeypatch, repo, target, use_existing=True)

    assert list(github.repos) == [f"ana/{repo}".lower()]
    assert github.ref(linked, "main") != before
    assert data["repo_name"] == repo and data["repo_url"] == f"https://github.com/ana/{repo}"
    assert all(re.fullmatch(r"[a-z0-9-]+", name) for name in names), names


def test_a_new_repo_still_gets_a_sanitized_name(github, monkeypatch):  # noqa: F811
    assert github_deploy_api._target_repo_name("My Shop.app", False) == "my-shopapp"
    # Not a name GitHub allows, so no existing repository either.
    assert github_deploy_api._target_repo_name("My Shop", True) == "my-shop"
    assert github_deploy_api._target_repo_name("..", True).startswith("besser-app-")


@pytest.mark.parametrize("target", ["webapp", "agent"])
def test_a_repo_that_is_gone_is_created_again_under_a_sanitized_name(github, monkeypatch, target):  # noqa: F811
    """An "existing" repository GitHub does not have is a new one, so its name is sanitized like one."""
    diagrams = {"AgentDiagram": [AGENT_DIAGRAM]} if target == "agent" else {
        "ClassDiagram": [{"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}],
        "GUINoCodeDiagram": [GUI_DIAGRAM]}
    generator = _AgentGenerator if target == "agent" else _WebAppGenerator
    monkeypatch.setattr(github_deploy_api, "get_generator_info", lambda _name: SimpleNamespace(generator_class=generator))
    r = _call("POST", "/besser_api/github/deploy-webapp", headers=SESSION, json={
        "name": "Shop", "diagrams": diagrams, "currentDiagramIndices": {key: 0 for key in diagrams},
        "deploy_config": {"target": target, "repo_name": "shop.app", "use_existing": True}})

    assert r.status_code == 200, r.text
    assert r.json()["repo_name"] == "shopapp" and list(github.repos) == ["ana/shopapp"]
