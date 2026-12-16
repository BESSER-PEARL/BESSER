"""A repo pushed by an editor release that predates the v4 (React Flow) format.

Production v8.11 wrote ``buml/diagrams.json`` with ``{elements, relationships}``
diagrams. This backend reads v4 only and has no Python v3 -> v4 migrator: the
editor upgrades a v3 model when it opens it. So a v3 model read from a repo is
either handed to the editor untouched (load, import) or, where the backend
would have to interpret it, reported clearly (repo summary) or kept out of a
data merge (a save racing a change to a v3 file goes to a pull request).
"""

import json

import pytest

from besser.utilities.web_modeling_editor.backend.services.deployment import repo_model
from besser.utilities.web_modeling_editor.backend.services.validators.legacy_format import (
    project_holds_legacy_diagrams,
)
from tests.utilities.web_modeling_editor.backend.spec_driven.test_model_assembly import CLASS_DIAGRAM_MODEL
from tests.utilities.web_modeling_editor.backend.test_github_round_trip import SESSION, _call, github  # noqa: F401

V3_CLASS_MODEL = {
    "version": "3.0.0", "type": "ClassDiagram", "size": {"width": 1400, "height": 740},
    "interactive": {"elements": {}, "relationships": {}}, "assessments": {},
    "elements": {
        "c1": {"id": "c1", "name": "Author", "type": "Class", "owner": None,
               "bounds": {"x": 0, "y": 0, "width": 200, "height": 100}, "attributes": [], "methods": []},
    },
    "relationships": {},
}


def _v3_envelope(name: str = "Library") -> dict:
    """A V2 export envelope as editor v8.11 pushed it."""
    return {
        "project": {
            "id": "project_1", "type": "Project", "schemaVersion": 5, "name": name,
            "diagrams": {"ClassDiagram": [{"id": "cd1", "title": "Class Diagram", "model": V3_CLASS_MODEL}]},
            "currentDiagramIndices": {"ClassDiagram": 0},
        },
        "exportedAt": "2026-10-26T00:00:00Z", "version": "2.0.0",
    }


def _v4_envelope(name: str = "Library") -> dict:
    envelope = _v3_envelope(name)
    envelope["project"]["diagrams"]["ClassDiagram"][0]["model"] = CLASS_DIAGRAM_MODEL
    return envelope


def _get(path: str, fake, repo: str):
    return _call("GET", f"/besser_api/github/{path}?owner={fake.login}&repo={repo}&branch=main", headers=SESSION)


def test_the_detector_tells_v3_from_v4_and_non_uml():
    assert project_holds_legacy_diagrams(_v3_envelope())
    assert project_holds_legacy_diagrams(_v3_envelope()["project"])  # a bare project
    assert not project_holds_legacy_diagrams(_v4_envelope())
    assert not project_holds_legacy_diagrams(None)
    assert not project_holds_legacy_diagrams({"project": {"diagrams": "nope"}})
    gui_only = {"project": {"diagrams": {"GUINoCodeDiagram": [{"id": "g", "model": {"version": "0.21.13", "pages": []}}]}}}
    assert not project_holds_legacy_diagrams(gui_only)


def test_the_repo_summary_flags_a_v3_model_with_an_actionable_message(github):  # noqa: F811
    github.create_repo("old", files={repo_model.MODEL_FILE: json.dumps(_v3_envelope()).encode()})

    summary = _get("repo-summary", github, "old")

    assert summary.status_code == 200, summary.text
    body = summary.json()
    assert body["has_model"] is True
    assert body["legacy_format"] is True
    assert body["project_name"] == "Library"
    assert "Open it in the BESSER web editor" in body["message"]


def test_the_repo_summary_of_a_v4_model_is_not_flagged(github):  # noqa: F811
    github.create_repo("new", files={repo_model.MODEL_FILE: json.dumps(_v4_envelope()).encode()})

    body = _get("repo-summary", github, "new").json()

    assert body["legacy_format"] is False
    assert body["message"] is None
    assert body["class_count"] == 2


def test_loading_a_v3_repo_hands_the_model_to_the_editor_untouched(github):  # noqa: F811
    github.create_repo("old", files={repo_model.MODEL_FILE: json.dumps(_v3_envelope()).encode()})

    loaded = _get("project/load", github, "old")

    assert loaded.status_code == 200, loaded.text
    model = loaded.json()["project"]["project"]["diagrams"]["ClassDiagram"][0]["model"]
    assert model == V3_CLASS_MODEL


def test_the_model_history_of_a_v3_repo_does_not_fail(github):  # noqa: F811
    github.create_repo("old", files={repo_model.MODEL_FILE: json.dumps(_v3_envelope()).encode()})

    history = _get("model-history", github, "old")

    assert history.status_code == 200, history.text
    assert len(history.json()["commits"]) == 1


def test_a_save_over_a_v3_repo_with_no_new_commits_writes_the_v4_model(github):  # noqa: F811
    """The normal upgrade path: open in the editor (it migrates), push."""
    github.create_repo("old", files={repo_model.MODEL_FILE: json.dumps(_v3_envelope()).encode()})
    head = _get("repo-summary", github, "old").json()["head_sha"]
    ours = _v4_envelope()

    saved = _call("POST", "/besser_api/github/project/save", headers=SESSION, json={
        "owner": github.login, "repo": "old", "branch": "main", "commit_message": "Upgrade",
        "project_data": ours["project"], "project_export": ours, "base_commit_sha": head,
    })

    assert saved.status_code == 200, saved.text
    assert _get("repo-summary", github, "old").json()["legacy_format"] is False


def test_a_merge_with_a_v3_model_nobody_changed_keeps_the_v4_model():
    """Code-only commits on the branch leave the v3 file as it was: ours replaces it."""
    base = theirs = _v3_envelope()

    merged = repo_model.ModelMerge(_v4_envelope()).merge(json.dumps(base), json.dumps(theirs))

    assert merged is not None
    saved = json.loads(merged.files[repo_model.MODEL_FILE])
    model = saved["project"]["diagrams"]["ClassDiagram"][0]["model"]
    assert "nodes" in model and not model.get("elements")


def test_a_merge_that_would_bring_a_v3_diagram_into_a_v4_model_is_left_for_a_pull_request():
    """A teammate on an old editor added a diagram: merged as data it would sit, v3, beside our v4 ones."""
    base = _v4_envelope()
    theirs = _v4_envelope()
    theirs["project"]["diagrams"]["ClassDiagram"].append({"id": "cd2", "title": "Old", "model": V3_CLASS_MODEL})

    assert repo_model.ModelMerge(_v4_envelope()).merge(json.dumps(base), json.dumps(theirs)) is None


_MALFORMED_V4_ENVELOPES = {
    "non_object_data": [{"id": "a", "type": "class", "data": [1]}],
    "non_string_edge_source": None,
}


def _malformed_v4_envelope(case: str) -> dict:
    envelope = _v4_envelope()
    model = envelope["project"]["diagrams"]["ClassDiagram"][0]["model"] = {
        "version": "4.0.0", "type": "ClassDiagram", "nodes": [], "edges": [],
    }
    if case == "non_object_data":
        model["nodes"] = [{"id": "a", "type": "class", "data": [1]}]
    else:
        model["nodes"] = [{"id": "a", "type": "class", "data": {"name": "A"}}]
        model["edges"] = [{"id": "e", "type": "ClassInheritance", "source": 1, "target": "a", "data": {}}]
    return envelope


@pytest.mark.parametrize("case", sorted(_MALFORMED_V4_ENVELOPES))
def test_a_malformed_v4_model_is_not_legacy_and_never_raises(case):
    envelope = _malformed_v4_envelope(case)
    assert project_holds_legacy_diagrams(envelope) is False
    assert project_holds_legacy_diagrams(envelope["project"]) is False


@pytest.mark.parametrize("case", sorted(_MALFORMED_V4_ENVELOPES))
def test_the_repo_summary_of_a_malformed_v4_model_does_not_raise(case):
    summary = repo_model.summarize(_malformed_v4_envelope(case))
    assert summary["legacy_format"] is False


@pytest.mark.parametrize("case", sorted(_MALFORMED_V4_ENVELOPES))
def test_a_merge_with_a_malformed_v4_theirs_does_not_raise(case):
    base = _v4_envelope()
    theirs = _malformed_v4_envelope(case)
    repo_model.ModelMerge(_v4_envelope()).merge(json.dumps(base), json.dumps(theirs))
