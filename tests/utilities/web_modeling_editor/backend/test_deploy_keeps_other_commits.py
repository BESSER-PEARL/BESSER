"""Redeploying to a repository keeps the commits made since: merged, or left for a pull request.

``/github/deploy-webapp`` pushed the generated app on the branch head with no base commit, so an
edit someone had committed to a generated file, or a class they had saved, was undone without a word.
"""

import json
from types import SimpleNamespace

import pytest

from besser.utilities.web_modeling_editor.backend.routers import github_deploy_api
from besser.utilities.web_modeling_editor.backend.services.deployment import repo_model
from tests.utilities.web_modeling_editor.backend.spec_driven.test_model_assembly import CLASS_DIAGRAM_MODEL
from tests.utilities.web_modeling_editor.backend.test_deploy_live_urls import AGENT_DIAGRAM, GUI_DIAGRAM
from tests.utilities.web_modeling_editor.backend.test_github_round_trip import (
    SESSION,
    _call,
    _envelope,
    _saved_classes,
    _teammate_saves,
    _with_class,
    _write,
)
from tests.utilities.web_modeling_editor.backend.test_github_round_trip import github  # noqa: F401 (fixture)

CODE = "title = 'Library'\n\n\n\n\nport = 8000\n"
TARGETS = pytest.mark.parametrize("target", ["webapp", "agent"])


@pytest.fixture
def deploy(github, monkeypatch):  # noqa: F811
    """``deploy(target, code, model, ...)`` deploys to ana/library; the generated app is ``app.py`` holding ``code``."""
    def run(target, code=CODE, model=CLASS_DIAGRAM_MODEL, base=None, deploys=(), use_existing=True):
        class _Generator:
            def __init__(self, *_models, output_dir, **_kwargs):
                self.output_dir = output_dir

            def generate(self):
                _write(self.output_dir, "app.py", code)
                if target == "webapp":
                    _write(self.output_dir, "frontend/package.json", "{}\n")

        monkeypatch.setattr(github_deploy_api, "get_generator_info",
                            lambda _name: SimpleNamespace(generator_class=_Generator))
        class_diagram = {"id": "cd1", "title": "Library", "model": model}
        diagrams = ({"AgentDiagram": [AGENT_DIAGRAM]} if target == "agent"
                    else {"ClassDiagram": [class_diagram], "GUINoCodeDiagram": [GUI_DIAGRAM]})
        r = _call("POST", "/besser_api/github/deploy-webapp", headers=SESSION, json={
            "name": "Library", "diagrams": diagrams, "currentDiagramIndices": {key: 0 for key in diagrams},
            "projectExport": _envelope(model),
            "deploy_config": {"target": target, "repo_name": "library", "use_existing": use_existing,
                              "base_commit_sha": base, "deploy_commit_shas": list(deploys)},
        })
        assert r.status_code == 200, r.text
        return r.json()

    return run


def _repo(fake):
    return fake.repos["ana/library"]


def _head(fake) -> str:
    return fake.ref(_repo(fake), "main")


def _app(fake, ref="main") -> str:
    return fake.files(_repo(fake), ref)["app.py"][1].decode()


@TARGETS
def test_a_redeploy_nobody_got_in_between_is_a_plain_push(github, deploy, target):  # noqa: F811
    first = deploy(target, use_existing=False)
    assert (first["status"], first["branch"]) == ("pushed", "main")
    assert first["commit_sha"] == first["own_commit_sha"] == _head(github)

    again = deploy(target, CODE.replace("8000", "9000"), base=first["commit_sha"], deploys=[first["own_commit_sha"]])

    assert (again["success"], again["status"], again["conflict_branch"]) == (True, "pushed", None)
    assert again["commit_sha"] == again["own_commit_sha"] == _head(github)
    assert _app(github) == CODE.replace("8000", "9000")
    assert again["is_first_deploy"] is False


@TARGETS
def test_a_teammates_commit_to_a_generated_file_is_kept(github, deploy, target):  # noqa: F811
    first = deploy(target, use_existing=False)
    github.commit_files(_repo(github), {"app.py": CODE.replace("'Library'", "'City library'"), "notes.md": "x\n"},
                        "Better title", author="ben")

    again = deploy(target, CODE.replace("8000", "9000"), base=first["commit_sha"], deploys=[first["own_commit_sha"]])

    assert (again["success"], again["status"]) == (True, "merged")
    assert again["commit_sha"] == _head(github) != again["own_commit_sha"]
    assert _app(github) == CODE.replace("'Library'", "'City library'").replace("8000", "9000")
    assert "notes.md" in github.files(_repo(github))


@TARGETS
def test_a_teammates_edit_the_editor_already_synced_is_kept_too(github, deploy, target):  # noqa: F811
    """After "Get latest" the synced commit holds the edit, so against that commit the generated
    file would read as a decision to undo it."""
    first = deploy(target, use_existing=False)
    edited = CODE.replace("'Library'", "'City library'")
    synced = github.commit_files(_repo(github), {"app.py": edited}, "Better title", author="ben")

    unchanged = deploy(target, base=synced, deploys=[first["own_commit_sha"]])
    assert unchanged["success"] and _app(github) == edited

    again = deploy(target, CODE.replace("8000", "9000"), base=synced, deploys=[unchanged["own_commit_sha"]])
    assert (again["success"], again["status"]) == (True, "merged")
    assert _app(github) == edited.replace("8000", "9000")


@TARGETS
def test_the_same_line_changed_on_both_sides_goes_on_a_branch(github, deploy, target):  # noqa: F811
    first = deploy(target, use_existing=False)
    theirs = CODE.replace("8000", "7000")
    head = github.commit_files(_repo(github), {"app.py": theirs}, "Port", author="ben")

    again = deploy(target, CODE.replace("8000", "9000"), base=first["commit_sha"], deploys=[first["own_commit_sha"]])

    assert (again["success"], again["status"]) == (False, "conflict")
    assert again["conflict_branch"] in again["message"]
    assert _head(github) == head and _app(github) == theirs
    assert _app(github, again["conflict_branch"]) == CODE.replace("8000", "9000")
    assert github.ref(_repo(github), again["conflict_branch"]) == again["own_commit_sha"]


@TARGETS
def test_a_class_a_teammate_saved_is_kept(github, deploy, target):  # noqa: F811
    first = deploy(target, use_existing=False)
    _teammate_saves(github, _repo(github), _with_class(CLASS_DIAGRAM_MODEL, "Member"))

    again = deploy(target, model=_with_class(CLASS_DIAGRAM_MODEL, "Loan"), base=first["commit_sha"],
                   deploys=[first["own_commit_sha"]])

    assert again["status"] == "merged"
    assert _saved_classes(github, _repo(github)) == {"Author", "Book", "Member", "Loan"}

    # The next deploy starts from what this browser holds, which has no Member.
    deploy(target, model=_with_class(CLASS_DIAGRAM_MODEL, "Loan"), base=again["own_commit_sha"],
           deploys=[again["own_commit_sha"]])
    assert _saved_classes(github, _repo(github)) == {"Author", "Book", "Member", "Loan"}


def test_saving_between_two_deploys_is_no_merge(github, deploy):  # noqa: F811
    """The model comes from the save, the code from the deploy: a class added in the save and removed
    since is gone, and nobody else's change is announced."""
    first = deploy("webapp", use_existing=False)
    saved = _teammate_saves(github, _repo(github), _with_class(CLASS_DIAGRAM_MODEL, "Loan"))

    again = deploy("webapp", CODE.replace("8000", "9000"), base=saved, deploys=[first["own_commit_sha"]])

    assert again["status"] == "pushed"
    assert _saved_classes(github, _repo(github)) == {"Author", "Book"}


def test_a_synced_model_and_a_synced_code_edit_are_each_compared_with_their_own_commit(github, deploy):  # noqa: F811
    first = deploy("webapp", use_existing=False)
    edited = CODE.replace("'Library'", "'City library'")
    github.commit_files(_repo(github), {"app.py": edited}, "Better title", author="ben")
    saved = _teammate_saves(github, _repo(github), _with_class(CLASS_DIAGRAM_MODEL, "Loan"))

    # This browser synced Loan, then removed it and changed the code.
    again = deploy("webapp", CODE.replace("8000", "9000"), model=_with_class(CLASS_DIAGRAM_MODEL, "Member"),
                   base=saved, deploys=[first["own_commit_sha"]])

    assert again["status"] == "merged"
    assert _saved_classes(github, _repo(github)) == {"Author", "Book", "Member"}
    assert _app(github) == edited.replace("8000", "9000")


@TARGETS
def test_with_no_known_base_a_file_that_differs_is_not_replaced(github, deploy, target):  # noqa: F811
    """Another browser, or a project deployed before the editor remembered its deploys."""
    deploy(target, use_existing=False)
    edited = CODE.replace("'Library'", "'City library'")
    head = github.commit_files(_repo(github), {"app.py": edited}, "Better title", author="ben")

    again = deploy(target)

    assert (again["success"], again["status"]) == (False, "conflict")
    assert _head(github) == head and _app(github) == edited
    assert _app(github, again["conflict_branch"]) == CODE


def test_with_no_known_deploy_a_synced_edit_is_not_replaced(github, deploy):  # noqa: F811
    deploy("webapp", use_existing=False)
    edited = CODE.replace("'Library'", "'City library'")
    synced = github.commit_files(_repo(github), {"app.py": edited}, "Better title", author="ben")

    assert deploy("webapp", base=synced)["status"] == "conflict"
    assert _app(github) == edited


def test_with_no_known_base_a_class_a_teammate_saved_is_not_removed(github, deploy):  # noqa: F811
    deploy("webapp", use_existing=False)
    _teammate_saves(github, _repo(github), _with_class(CLASS_DIAGRAM_MODEL, "Member"))

    assert deploy("webapp")["status"] == "conflict"
    assert "Member" in _saved_classes(github, _repo(github))


@TARGETS
def test_with_no_known_base_a_deploy_that_replaces_nothing_is_pushed(github, deploy, target):  # noqa: F811
    deploy(target, use_existing=False)

    again = deploy(target)

    assert (again["success"], again["status"]) == (True, "pushed")


@TARGETS
def test_the_first_deploy_to_a_saved_repository_adds_the_app(github, deploy, target):  # noqa: F811
    """"Save to GitHub" made the repository: model files and a README, no app yet."""
    files = {**repo_model.model_files(_envelope()), "README.md": "# Our library\n"}
    repo = github.create_repo("library", files=files)

    data = deploy(target, model=_with_class(CLASS_DIAGRAM_MODEL, "Loan"), base=github.ref(repo, "main"))

    assert (data["success"], data["status"], data["is_first_deploy"]) == (True, "pushed", True)
    assert _app(github) == CODE and "Loan" in _saved_classes(github, repo)
    assert github.files(repo)["README.md"][1] == b"# Our library\n"


def test_after_the_pull_request_is_merged_deploys_land_again(github, deploy):  # noqa: F811
    first = deploy("webapp", use_existing=False)
    github.commit_files(_repo(github), {"app.py": CODE.replace("8000", "7000")}, "Port", author="ben")
    mine = CODE.replace("8000", "9000")
    stuck = deploy("webapp", mine, base=first["commit_sha"], deploys=[first["own_commit_sha"]])
    remembered = [stuck["own_commit_sha"], first["own_commit_sha"]]

    # Not merged yet: that commit is no base, and the deploy conflicts again.
    assert deploy("webapp", mine, base=first["commit_sha"], deploys=remembered)["status"] == "conflict"

    # Merged with both changes kept by hand.
    resolved = CODE.replace("8000", "7000  # was 9000")
    github.commit_files(_repo(github), {"app.py": resolved}, "Resolve", author="ben")
    repo = _repo(github)
    tree = github.out(repo, "rev-parse", "main^{tree}").strip()
    merge = github.out(repo, "commit-tree", tree, "-p", "main", "-p", stuck["own_commit_sha"], "-m", "Merge").strip()
    github.set_ref(repo, "main", merge)

    again = deploy("webapp", mine, base=first["commit_sha"], deploys=remembered)
    assert again["success"] is True
    assert _app(github) == resolved


def test_records_written_since_do_not_make_the_deploy_conflict(github, deploy):  # noqa: F811
    """Two browsers deploy: each deploy rewrites BESSER's records, one line of JSON each."""
    first = deploy("webapp", use_existing=False)
    known = {"base": first["commit_sha"], "deploys": [first["own_commit_sha"]]}
    deploy("webapp", CODE.replace("'Library'", "'City library'"), **known)
    records = {path: content for path, content in github.files(_repo(github)).items() if ".agent-trace" in path}

    again = deploy("webapp", CODE.replace("8000", "9000"), **known)

    assert again["status"] == "merged", again
    assert _app(github) == CODE.replace("'Library'", "'City library'").replace("8000", "9000")
    after = github.files(_repo(github))
    assert {path: content for path, content in after.items() if ".agent-trace" in path} == records
    assert json.loads(after[".besser_attribution.json"][1])


@pytest.mark.parametrize("sha", ["main", "0" * 40, "../../user", 7])
def test_a_base_that_is_no_commit_of_the_branch_counts_as_unknown(github, deploy, sha):  # noqa: F811
    deploy("webapp", use_existing=False)
    edited = CODE.replace("'Library'", "'City library'")
    github.commit_files(_repo(github), {"app.py": edited}, "Better title", author="ben")

    assert deploy("webapp", base=sha, deploys=[sha])["status"] == "conflict"
    assert _app(github) == edited
