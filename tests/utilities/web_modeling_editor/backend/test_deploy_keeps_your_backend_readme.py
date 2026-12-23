"""A web app deployed from the editor leaves the ``backend/README.md`` its repository already has as it is."""
from tests.utilities.web_modeling_editor.backend.spec_driven.test_model_assembly import CLASS_DIAGRAM_MODEL
from tests.utilities.web_modeling_editor.backend.test_deploy_live_urls import GUI_DIAGRAM
from tests.utilities.web_modeling_editor.backend.test_github_round_trip import SESSION, _call
from tests.utilities.web_modeling_editor.backend.test_github_round_trip import github  # noqa: F401 (fixture)

OURS = "# Ours\n\nPrint labels with F8.\n"


def test_a_deploy_to_a_repository_with_a_backend_readme_keeps_it(github):  # noqa: F811
    """With the real generator, which writes the app in an empty folder and so cannot see the repository's files."""
    github.create_repo("library", files={"backend/README.md": OURS})
    diagrams = {"ClassDiagram": [{"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}],
                "GUINoCodeDiagram": [GUI_DIAGRAM]}

    answer = _call("POST", "/besser_api/github/deploy-webapp", headers=SESSION, json={
        "name": "Library", "diagrams": diagrams, "currentDiagramIndices": {key: 0 for key in diagrams},
        "deploy_config": {"target": "webapp", "repo_name": "library", "use_existing": True}})

    assert answer.status_code == 200, answer.text
    assert answer.json()["status"] == "pushed"
    files = {path: content.decode("utf-8", errors="replace")
             for path, (_, content) in github.files(github.repos["ana/library"]).items()}
    assert files["backend/README.md"] == OURS
    assert "FastAPI" in files["backend/main_api.py"]
