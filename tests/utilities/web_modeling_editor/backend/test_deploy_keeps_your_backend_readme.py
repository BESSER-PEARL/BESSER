"""A web app deployed from the editor leaves what its repository already has: a ``backend/README.md`` as it is, and the
packages of a component that no page uses."""
import json
import os

from besser.generators.react.used_files import TEMPLATES
from tests.utilities.web_modeling_editor.backend.spec_driven.test_model_assembly import CLASS_DIAGRAM_MODEL
from tests.utilities.web_modeling_editor.backend.test_deploy_live_urls import GUI_DIAGRAM
from tests.utilities.web_modeling_editor.backend.test_github_round_trip import SESSION, _call
from tests.utilities.web_modeling_editor.backend.test_github_round_trip import github  # noqa: F401 (fixture)

OURS = "# Ours\n\nPrint labels with F8.\n"


def _deploy(github):  # noqa: F811
    """Deploy to the repository; returns its files afterwards."""
    diagrams = {"ClassDiagram": [{"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}],
                "GUINoCodeDiagram": [GUI_DIAGRAM]}

    answer = _call("POST", "/besser_api/github/deploy-webapp", headers=SESSION, json={
        "name": "Library", "diagrams": diagrams, "currentDiagramIndices": {key: 0 for key in diagrams},
        "deploy_config": {"target": "webapp", "repo_name": "library", "use_existing": True}})

    assert answer.status_code == 200, answer.text
    assert answer.json()["status"] == "pushed"
    return {path: content.decode("utf-8", errors="replace")
            for path, (_, content) in github.files(github.repos["ana/library"]).items()}


def test_a_deploy_to_a_repository_with_a_backend_readme_keeps_it(github):  # noqa: F811
    """With the real generator, which writes the app in an empty folder and so cannot see the repository's files."""
    github.create_repo("library", files={"backend/README.md": OURS})
    files = _deploy(github)
    assert files["backend/README.md"] == OURS
    assert "FastAPI" in files["backend/main_api.py"]
    assert "leaflet" not in files["frontend/package.json"]


def test_a_component_of_the_repository_keeps_its_packages(github):  # noqa: F811
    """No page has a map, but the repository has one, which code beside it may use."""
    component = "frontend/src/components/runtime/MapBlock.tsx"
    with open(os.path.join(TEMPLATES, component.removeprefix("frontend/")), encoding="utf-8") as handle:
        github.create_repo("library", files={component: handle.read()})
    files = _deploy(github)
    assert component in files
    assert "leaflet" in json.loads(files["frontend/package.json"])["dependencies"]
