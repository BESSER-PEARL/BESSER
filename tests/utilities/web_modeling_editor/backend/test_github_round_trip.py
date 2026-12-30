"""Editor and Spec-Driven Agent round trips against a git-backed GitHub stand-in.

``fake_github.FakeGitHub`` answers GitHub's REST API with real git objects, so
these tests run the real ``GitHubService`` requests (blobs, trees, merges,
paging) and assert on the files GitHub would hold afterwards.
"""

import asyncio
import base64
import hashlib
import json
import os
import threading
import time
import uuid
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from pydantic import SecretStr
from httpx._transports.asgi import ASGITransport

from besser.spec_driven_agent.run_recap import AGENTS_POINTER
from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.routers import spec_driven_router
from besser.utilities.web_modeling_editor.backend.services.spec_driven import github_sync
from besser.utilities.web_modeling_editor.backend.routers import github_deploy_api
from besser.utilities.web_modeling_editor.backend.models.spec_driven import PushSmartToGitHubRequest
from besser.utilities.web_modeling_editor.backend.services.deployment import github_service, repo_model
from besser.utilities.web_modeling_editor.backend.services.deployment.github_service import GitHubService, content_hash
from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    SmartRunEntry,
    _seed_workspace_from_base,
    create_run_workspace,
)
from tests.utilities.web_modeling_editor.backend.fake_github import FakeGitHub, use_fake_github
from tests.utilities.web_modeling_editor.backend.spec_driven.test_model_assembly import CLASS_DIAGRAM_MODEL
from tests.utilities.web_modeling_editor.backend.spec_driven.test_runner import _clear_registry
from besser.utilities.web_modeling_editor.backend.settings import get_settings
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime

SESSION = {"X-GitHub-Session": "sess"}


@pytest.fixture
def github(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "llm_run_workspace_root", str(tmp_path / "runs"))
    asyncio.run(_clear_registry())
    fake = FakeGitHub(root=str(tmp_path / "github"))
    use_fake_github(monkeypatch, fake)
    for module in (spec_driven_router, github_deploy_api):
        monkeypatch.setattr(module, "get_user_token", lambda _sessions, sid: fake.token if sid == "sess" else None)
    yield fake
    asyncio.run(_clear_registry())


def _call(method: str, url: str, **kwargs) -> httpx.Response:
    async def run():
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            return await client.request(method, url, timeout=60, **kwargs)
    return asyncio.run(run())


def _envelope(class_model=CLASS_DIAGRAM_MODEL) -> dict:
    return {
        "project": {
            "id": "proj-1", "type": "BesserProject", "name": "Library", "createdAt": "2026-04-15T00:00:00Z",
            "diagrams": {"ClassDiagram": [{"id": "cd1", "title": "Library", "model": class_model}]},
            "currentDiagramIndices": {"ClassDiagram": 0},
        },
        "exportedAt": "2026-10-26T00:00:00Z", "version": "2.0.0",
    }


def _import(owner: str, repo: str) -> dict:
    r = _call("POST", "/besser_api/spec-driven/import-github-run", json={"owner": owner, "repo": repo},
              headers=SESSION)
    assert r.status_code == 200, r.text
    return r.json()


def _modify_run(base_run_id: str, edit) -> str:
    """A finished modify run seeded from ``base_run_id`` (as the runner seeds it), after ``edit(workdir)``."""
    base = asyncio.run(current_runtime().registry.get(base_run_id))
    run_id = uuid.uuid4().hex
    workdir = create_run_workspace(run_id)
    _seed_workspace_from_base(base.temp_dir, workdir)
    edit(workdir)
    marker = os.path.join(workdir, "README.md")
    asyncio.run(current_runtime().registry.put(run_id, SmartRunEntry(
        file_path=marker, file_name="README.md", is_zip=False, temp_dir=workdir, created_at=time.time(),
    )))
    return run_id


def _push(run_id: str, repo: str, projectExport=None, **deploy) -> httpx.Response:
    body = {"run_id": run_id, "projectExport": projectExport or _envelope(),
            "deploy_config": {"repo_name": repo, "use_existing": True, **deploy}}
    return _call("POST", "/besser_api/spec-driven/push-to-github", json=body, headers=SESSION)


def _write(workdir: str, path: str, text: str) -> None:
    target = os.path.join(workdir, *path.split("/"))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "wb") as fh:
        fh.write(text.encode("utf-8"))


# ---------------------------------------------------------------------
# A Spec-Driven push changes only what the run changed
# ---------------------------------------------------------------------


IMPORTED_REPO = {
    "README.md": "# shop\n",
    "src/app.py": "print('v1')\n",
    "src/old.py": "OLD = 1\n",
    "scripts/run.sh": ("#!/bin/sh\necho run\n", "100755"),
    "current": ("src/app.py", "120000"),
    "build/bundle.js": "console.log('built');\n",
    "dist/app.tar": "binary-ish\n",
    "data/shop.db": "SQLite format 3\0",
    "frontend/node_modules/left-pad/index.js": "module.exports = 1;\n",
}


def test_a_modify_push_keeps_the_files_the_run_never_saw(github):
    """Pushing a run made from an imported repo replaced the whole tree.

    The import skips symlinks, and the run seed and the push skip build output
    and ``*.db``, so the replaced tree lost all of them, and every file came back
    as ``100644``, dropping executable bits.
    """
    repo = github.create_repo("shop", files=IMPORTED_REPO)
    imported = _import("ana", "shop")

    def edit(workdir):
        _write(workdir, "src/app.py", "print('v2')\n")
        _write(workdir, "src/new.py", "NEW = 2\n")
        os.remove(os.path.join(workdir, "src", "old.py"))

    r = _push(_modify_run(imported["run_id"], edit), "shop", base_commit_sha=imported["commit_sha"])

    assert r.status_code == 200, r.text
    files = github.files(repo)
    # What the run changed:
    assert files["src/app.py"][1] == b"print('v2')\n"
    assert files["src/new.py"][1] == b"NEW = 2\n"
    assert "src/old.py" not in files
    # What it never saw, kept as it was:
    assert files["scripts/run.sh"][0] == "100755"
    assert files["current"] == ("120000", b"src/app.py")
    for kept in ("build/bundle.js", "dist/app.tar", "data/shop.db", "frontend/node_modules/left-pad/index.js"):
        assert files[kept][1] == IMPORTED_REPO[kept].encode()
    # The model rides along.
    assert repo_model.MODEL_FILE in files


def test_a_push_sends_only_the_files_that_changed(github):
    github.create_repo("shop", files=IMPORTED_REPO)
    imported = _import("ana", "shop")
    run_id = _modify_run(imported["run_id"], lambda workdir: _write(workdir, "src/app.py", "print('v2')\n"))

    r = _push(run_id, "shop", base_commit_sha=imported["commit_sha"])

    assert r.status_code == 200, r.text
    # src/app.py, the three model files the push adds and the README's BESSER block
    # (this repo had none); nothing else of the repo.
    assert r.json()["files_uploaded"] == 5


def test_a_push_with_nothing_changed_makes_no_commit(github):
    repo = github.create_repo("shop", files=IMPORTED_REPO)
    imported = _import("ana", "shop")
    first_run = _modify_run(imported["run_id"], lambda workdir: None)
    first = _push(first_run, "shop", base_commit_sha=imported["commit_sha"])
    assert first.status_code == 200, first.text
    head = github.ref(repo, "main")

    again = _push(_modify_run(first_run, lambda workdir: None), "shop", base_commit_sha=head)

    assert again.status_code == 200, again.text
    assert github.ref(repo, "main") == head
    assert again.json()["commit_sha"] == head
    assert again.json()["files_uploaded"] == 0


# ---------------------------------------------------------------------
# Repositories the user does not own
# ---------------------------------------------------------------------


def test_a_run_from_an_organization_repo_pushes_back_to_it(github):
    """The push resolved the owner as the signed-in user, so an org repo's run went to ana/<repo>."""
    repo = github.create_repo("crm", owner="acme", files={"src/app.py": "print('v1')\n"})
    imported = _import("acme", "crm")
    run_id = _modify_run(imported["run_id"], lambda workdir: _write(workdir, "src/app.py", "print('v2')\n"))

    r = _push(run_id, "crm", owner="acme", base_commit_sha=imported["commit_sha"])

    assert r.status_code == 200, r.text
    assert r.json()["owner"] == "acme"
    assert github.files(repo)["src/app.py"][1] == b"print('v2')\n"
    assert "ana/crm" not in github.repos


def test_the_repo_list_holds_every_page_and_other_owners_repos(github):
    """The list asked for the owner's repos only, and only the first 100."""
    for index in range(130):
        github.create_repo(f"repo-{index:03d}")
    github.create_repo("crm", owner="acme", can_push=False)

    r = _call("GET", "/besser_api/github/repos", headers=SESSION)

    assert r.status_code == 200, r.text
    listing = {repo["full_name"]: repo for repo in r.json()["repositories"]}
    assert len(listing) == 131
    assert listing["acme/crm"]["can_push"] is False
    assert listing["ana/repo-129"]["can_push"] is True
    assert r.json()["truncated"] is False


def test_a_branch_past_the_first_page_is_pushed_to(github):
    """Branch checks read one page of 100, so a later branch silently fell back to the default."""
    repo = github.create_repo("shop", files={"src/app.py": "print('v1')\n"})
    head = github.ref(repo, "main")
    for index in range(120):
        github.set_ref(repo, f"feature/b{index:03d}", head)
    imported = _import("ana", "shop")
    run_id = _modify_run(imported["run_id"], lambda workdir: _write(workdir, "src/app.py", "print('v2')\n"))

    r = _push(run_id, "shop", branch="feature/b119", base_commit_sha=head)

    assert r.status_code == 200, r.text
    assert r.json()["branch"] == "feature/b119"
    assert github.files(repo, "feature/b119")["src/app.py"][1] == b"print('v2')\n"
    assert github.files(repo)["src/app.py"][1] == b"print('v1')\n"


# ---------------------------------------------------------------------
# Saving the model while someone else changed it
# ---------------------------------------------------------------------


def _with_class(model: dict, name: str, attribute: str = "id: int") -> dict:
    """``model`` plus class ``name``, as the editor adds one."""
    model = json.loads(json.dumps(model))
    attr_name, attr_type = (part.strip() for part in attribute.split(":"))
    model["nodes"].append({
        "id": f"class-{name.lower()}", "type": "class", "position": {"x": 0, "y": 200}, "width": 160, "height": 100,
        "data": {"name": name, "methods": [], "attributes": [{
            "id": f"attr-{name.lower()}", "name": attr_name, "attributeType": attr_type, "visibility": "public",
        }]},
    })
    return model


def _model_repo(github, model=CLASS_DIAGRAM_MODEL):
    """A BESSER repo holding ``model``, as "Create a repository" leaves it."""
    files = {path: content for path, content in repo_model.model_files(_envelope(model)).items()}
    repo = github.create_repo("library", files=files, topics=["besser"])
    return repo, github.ref(repo, "main")


def _teammate_saves(github, repo, model) -> str:
    """Another BESSER user saves ``model`` (every model file, as the editor writes them)."""
    files = repo_model.model_files(_envelope(model))
    return github.commit_files(repo, files, repo_model.with_origin("Add a class", repo_model.ORIGIN_EDITOR),
                               author="ben")


def _save(model, base_sha: str) -> httpx.Response:
    envelope = _envelope(model)
    return _call("POST", "/besser_api/github/project/save", headers=SESSION, json={
        "owner": "ana", "repo": "library", "commit_message": "Add Loan",
        "project_data": envelope["project"], "project_export": envelope, "base_commit_sha": base_sha,
    })


def _saved_classes(github, repo) -> set[str]:
    saved = json.loads(github.files(repo)[repo_model.MODEL_FILE][1])
    nodes = saved["project"]["diagrams"]["ClassDiagram"][0]["model"]["nodes"]
    return {n["data"]["name"] for n in nodes if n["type"] == "class"}


def test_two_people_adding_different_classes_both_keep_theirs(github):
    """Both adds touch the same lines of diagrams.json and of the B-UML sources, so a text merge conflicts."""
    repo, base = _model_repo(github)
    _teammate_saves(github, repo, _with_class(CLASS_DIAGRAM_MODEL, "Member"))

    r = _save(_with_class(CLASS_DIAGRAM_MODEL, "Loan"), base)

    assert r.status_code == 200, r.text
    assert r.json()["status"] == "merged", r.json()
    assert _saved_classes(github, repo) == {"Author", "Book", "Member", "Loan"}
    # The B-UML source is rebuilt from the merged model, not text-merged.
    domain = github.files(repo)["buml/domain_model.py"][1].decode()
    assert "Member" in domain and "Loan" in domain


def test_two_people_who_each_opened_the_repo_can_both_save(github):
    """Live 2026-11-05: opening mints a project id and createdAt, so the second save reported a conflict."""
    repo, base = _model_repo(github)
    ben = _envelope(_with_class(CLASS_DIAGRAM_MODEL, "Member"))
    ben["project"].update(id="project-of-ben", createdAt="2026-11-05T09:00:00Z")
    github.commit_files(repo, repo_model.model_files(ben),
                        repo_model.with_origin("Add a class", repo_model.ORIGIN_EDITOR), author="ben")
    ana = _envelope(_with_class(CLASS_DIAGRAM_MODEL, "Loan"))
    ana["project"].update(id="project-of-ana", createdAt="2026-11-05T09:30:00Z")

    r = _call("POST", "/besser_api/github/project/save", headers=SESSION, json={
        "owner": "ana", "repo": "library", "commit_message": "Add Loan",
        "project_data": ana["project"], "project_export": ana, "base_commit_sha": base,
    })

    assert r.status_code == 200, r.text
    assert r.json()["status"] == "merged", r.json()
    assert _saved_classes(github, repo) == {"Author", "Book", "Member", "Loan"}


def _class_diagrams(*ids: str, index: int = 0) -> dict:
    project = {
        "id": "proj-1", "type": "BesserProject", "name": "Library", "createdAt": "2026-04-15T00:00:00Z",
        "diagrams": {"ClassDiagram": [{"id": d, "title": d, "model": CLASS_DIAGRAM_MODEL} for d in ids]},
        "currentDiagramIndices": {"ClassDiagram": index},
    }
    return {"project": project, "exportedAt": "2026-10-26T00:00:00Z", "version": "2.0.0"}


def _merged_indices(base: dict, ours: dict, theirs: dict) -> tuple[list[str], int]:
    files = repo_model.ModelMerge(ours).merge(json.dumps(base), json.dumps(theirs))
    project = json.loads(files.files[repo_model.MODEL_FILE])["project"]
    return [d["id"] for d in project["diagrams"]["ClassDiagram"]], project["currentDiagramIndices"]["ClassDiagram"]


def test_the_writer_stamp_never_makes_a_merge_conflict(monkeypatch):
    """The model file names the BESSER version that wrote it: two writers' versions are no model change."""
    monkeypatch.setenv("BESSER_BUILD_SHA", "9deaedacf")
    base = {**_class_diagrams("a"), "besserVersion": "8.10.1", "besserBuild": "555203a09"}
    theirs = {**_class_diagrams("a", "b"), "besserVersion": "8.11.0", "besserBuild": "8404dcd27"}

    files = repo_model.ModelMerge(_class_diagrams("a", "c")).merge(json.dumps(base), json.dumps(theirs))

    saved = json.loads(files.files[repo_model.MODEL_FILE])
    assert {d["id"] for d in saved["project"]["diagrams"]["ClassDiagram"]} == {"a", "b", "c"}
    assert saved["besserBuild"] == "9deaedacf"


def test_the_open_diagram_survives_a_merge_that_removes_one_before_it():
    # Found in review: index 2 of three diagrams stayed 2 after the other side deleted the first.
    ids, index = _merged_indices(_class_diagrams("a", "b", "c"), _class_diagrams("a", "b", "c", index=2),
                                 _class_diagrams("b", "c"))

    assert ids == ["b", "c"]
    assert ids[index] == "c"


def test_the_open_diagram_falls_back_when_the_other_side_deleted_it():
    ids, index = _merged_indices(_class_diagrams("a", "b", "c"), _class_diagrams("a", "b", "c", index=2),
                                 _class_diagrams("a", "b"))

    assert ids == ["a", "b"]
    assert index == 1


def test_the_sync_status_says_whose_account_a_commit_is_and_whether_it_is_a_merge(github):
    repo, base = _model_repo(github)
    _teammate_saves(github, repo, _with_class(CLASS_DIAGRAM_MODEL, "Member"))
    assert _save(_with_class(CLASS_DIAGRAM_MODEL, "Loan"), base).json()["status"] == "merged"

    commits = _call("GET", f"/besser_api/github/sync-status?owner=ana&repo=library&branch=main&base_sha={base}",
                    headers=SESSION).json()["commits_since"]

    assert commits[0]["is_merge"] is True
    assert [c["author_login"] for c in commits if c["message"].startswith("Add a class")] == ["ben"]
    assert not next(c for c in commits if c["message"].startswith("Add a class"))["is_merge"]


def _renamed(model: dict, element_id: str, name: str) -> dict:
    model = json.loads(json.dumps(model))
    next(n for n in model["nodes"] if n["id"] == element_id)["data"]["name"] = name
    return model


def test_two_people_renaming_the_same_class_is_a_conflict_kept_for_a_pull_request(github):
    repo, base = _model_repo(github)
    theirs = _teammate_saves(github, repo, _renamed(CLASS_DIAGRAM_MODEL, "class-1", "Writer"))

    r = _save(_renamed(CLASS_DIAGRAM_MODEL, "class-1", "Creator"), base)

    assert r.status_code == 200, r.text
    assert r.json()["status"] == "conflict"
    assert github.ref(repo, "main") == theirs  # nothing landed on the branch
    side = r.json()["conflict_branch"]
    on_side = json.loads(github.files(repo, side)[repo_model.MODEL_FILE][1])
    side_nodes = on_side["project"]["diagrams"]["ClassDiagram"][0]["model"]["nodes"]
    assert next(n for n in side_nodes if n["id"] == "class-1")["data"]["name"] == "Creator"
    assert not any(b.startswith("besser/sync-merge-") or b.startswith("besser/sync-code-")
                   for b in github.out(repo, "for-each-ref", "--format=%(refname:lstrip=2)").split())


def test_an_agent_push_merges_a_teammates_code_and_model_changes(github):
    """The run changed code and the model; meanwhile a teammate changed other code and added a class."""
    files = {**repo_model.model_files(_envelope()), "src/app.py": "print('v1')\n", "src/util.py": "X = 1\n"}
    repo = github.create_repo("library", files=files)
    imported = _import("ana", "library")
    _teammate_saves(github, repo, _with_class(CLASS_DIAGRAM_MODEL, "Member"))
    github.commit_files(repo, {"src/util.py": "X = 2\n"}, "Tweak util", author="ben")

    def edit(workdir):
        _write(workdir, "src/app.py", "print('v2')\n")

    run_id = _modify_run(imported["run_id"], edit)
    body = {"run_id": run_id, "projectExport": _envelope(_with_class(CLASS_DIAGRAM_MODEL, "Loan")),
            "deploy_config": {"repo_name": "library", "use_existing": True,
                              "base_commit_sha": imported["commit_sha"]}}
    r = _call("POST", "/besser_api/spec-driven/push-to-github", json=body, headers=SESSION)

    assert r.status_code == 200, r.text
    assert r.json()["status"] == "merged"
    after = github.files(repo)
    assert after["src/app.py"][1] == b"print('v2')\n"
    assert after["src/util.py"][1] == b"X = 2\n"
    assert _saved_classes(github, repo) == {"Author", "Book", "Member", "Loan"}
    # The next modify run starts from the merged repo.
    assert r.json()["base_run_id"]
    # The scratch and code branches of the merge are gone.
    assert github.out(repo, "for-each-ref", "--format=%(refname:lstrip=2)").split() == ["main"]


def test_the_same_code_lines_changed_on_both_sides_is_a_conflict(github):
    files = {**repo_model.model_files(_envelope()), "src/app.py": "print('v1')\n"}
    repo = github.create_repo("library", files=files)
    imported = _import("ana", "library")
    theirs = github.commit_files(repo, {"src/app.py": "print('theirs')\n"}, "Their change", author="ben")

    run_id = _modify_run(imported["run_id"], lambda workdir: _write(workdir, "src/app.py", "print('ours')\n"))
    r = _push(run_id, "library", base_commit_sha=imported["commit_sha"])

    assert r.status_code == 200, r.text
    assert r.json()["status"] == "conflict"
    assert github.ref(repo, "main") == theirs
    assert github.files(repo, r.json()["conflict_branch"])["src/app.py"][1] == b"print('ours')\n"


# ---------------------------------------------------------------------
# A change kept for a pull request
# ---------------------------------------------------------------------


def _conflicting_save(github):
    repo, base = _model_repo(github)
    _teammate_saves(github, repo, _renamed(CLASS_DIAGRAM_MODEL, "class-1", "Writer"))
    r = _save(_renamed(CLASS_DIAGRAM_MODEL, "class-1", "Creator"), base)
    assert r.json()["status"] == "conflict", r.text
    return repo, r.json()["conflict_branch"]


def _sync_status(pending_branch: str) -> dict:
    r = _call("GET", "/besser_api/github/sync-status", headers=SESSION,
              params={"owner": "ana", "repo": "library", "branch": "main", "pending_branch": pending_branch})
    assert r.status_code == 200, r.text
    return r.json()["pending"]


def test_a_conflict_pull_request_says_what_it_changes_and_is_opened_once(github):
    repo, branch = _conflicting_save(github)
    body = {"owner": "ana", "repo": "library", "head": branch, "base": "main", "title": "Rename Author"}

    first = _call("POST", "/besser_api/github/pull-request", headers=SESSION, json=body)
    again = _call("POST", "/besser_api/github/pull-request", headers=SESSION, json=body)

    assert first.status_code == 200, first.text
    assert again.status_code == 200, again.text
    assert again.json()["number"] == first.json()["number"]
    assert len(repo.pulls) == 1
    assert "- class Writer renamed to Creator" in repo.pulls[0]["body"]


def test_the_sync_status_follows_a_pending_branch_until_its_pull_request_is_merged(github):
    repo, branch = _conflicting_save(github)
    assert _sync_status(branch) == {"branch": branch, "branch_exists": True, "pull_request_number": None,
                                    "pull_request_url": None, "pull_request_state": None}

    number = _call("POST", "/besser_api/github/pull-request", headers=SESSION, json={
        "owner": "ana", "repo": "library", "head": branch, "base": "main", "title": "Rename"}).json()["number"]
    assert _sync_status(branch)["pull_request_state"] == "open"

    # The person resolves it on GitHub: keep theirs, then merge.
    github.commit_files(repo, repo_model.model_files(_envelope(_renamed(CLASS_DIAGRAM_MODEL, "class-1", "Writer"))),
                        "Resolve", branch=branch)
    github.merge_pull(repo, number)

    assert _sync_status(branch)["pull_request_state"] == "merged"


# ---------------------------------------------------------------------
# Signing in and out
# ---------------------------------------------------------------------


def test_sign_in_then_out_revokes_the_token(github, monkeypatch, route_settings):
    from besser.utilities.web_modeling_editor.backend.routers import github_oauth

    route_settings.github_client_id = "client"
    route_settings.github_client_secret = SecretStr("secret")
    route_settings.deployment_url = "http://editor"
    for module in (spec_driven_router, github_deploy_api):
        monkeypatch.setattr(module, "get_user_token", github_oauth.get_user_token)
    verifier = "v" * 43
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    login = _call("GET", "/besser_api/github/auth/login", params={"challenge": challenge})
    state = parse_qs(urlsplit(login.headers["location"]).query)["state"][0]

    callback = _call("GET", "/besser_api/github/auth/callback", params={"code": "c", "state": state})
    assert callback.status_code == 302, callback.text
    code = parse_qs(urlsplit(callback.headers["location"]).fragment)["github_code"][0]
    signed_in = _call("POST", "/besser_api/github/auth/session", json={"code": code, "verifier": verifier}).json()
    session = {"X-GitHub-Session": signed_in["session_id"]}
    assert signed_in["username"] == "ana"
    assert _call("GET", "/besser_api/github/repos", headers=session).status_code == 200

    out = _call("POST", "/besser_api/github/auth/logout", json={"session_id": signed_in["session_id"]})

    assert out.status_code == 200, out.text
    assert github.revoked == [github.token]
    assert _call("GET", "/besser_api/github/repos", headers=session).status_code == 401


def test_a_merged_push_is_reported_as_done_even_if_reading_it_back_fails(github, monkeypatch):
    """The push had landed, then reading the merged repo back failed: the user saw a failed push."""
    files = {**repo_model.model_files(_envelope()), "src/app.py": "print('v1')\n"}
    repo = github.create_repo("library", files=files)
    imported = _import("ana", "library")
    github.commit_files(repo, {"src/util.py": "X = 2\n"}, "Their change", author="ben")
    run_id = _modify_run(imported["run_id"], lambda workdir: _write(workdir, "src/app.py", "print('v2')\n"))

    async def unreadable(*args, **kwargs):
        raise ValueError("Repository archive exceeds the 100 MB size cap")
    monkeypatch.setattr(github_sync, "_import_repo_as_run", unreadable)
    r = _push(run_id, "library", base_commit_sha=imported["commit_sha"])

    assert r.status_code == 200, r.text
    assert r.json()["status"] == "merged"
    assert r.json()["base_run_id"] is None
    assert any("Get latest" in warning for warning in r.json()["warnings"])
    assert github.files(repo)["src/app.py"][1] == b"print('v2')\n"


def test_the_model_history_describes_each_commit_against_its_parent(github):
    """History compared each commit with the one listed next by date, so after a merge
    "Add Loan" read "class Member removed" (Member came from the other branch)."""
    repo, base = _model_repo(github)
    _teammate_saves(github, repo, _with_class(CLASS_DIAGRAM_MODEL, "Member"))
    assert _save(_with_class(CLASS_DIAGRAM_MODEL, "Loan"), base).json()["status"] == "merged"

    r = _call("GET", "/besser_api/github/model-history", headers=SESSION,
              params={"owner": "ana", "repo": "library", "branch": "main"})

    assert r.status_code == 200, r.text
    changes = {c["message"].splitlines()[0]: c["changes"] for c in r.json()["commits"]}
    assert changes["Add Loan"] == ["class Loan added"]
    assert changes["Add a class"] == ["class Member added"]
    # The merge brings Loan into the branch that had Member.
    assert changes["Merge BESSER changes into main"] == ["class Loan added"]


def test_a_merge_commit_is_marked_as_besser_s(github):
    """Found on production: Model history labelled BESSER's merge commit as a person's,
    because the merge was the one BESSER commit written without the BESSER-Origin trailer."""
    repo, base = _model_repo(github)
    _teammate_saves(github, repo, _with_class(CLASS_DIAGRAM_MODEL, "Member"))

    assert _save(_with_class(CLASS_DIAGRAM_MODEL, "Loan"), base).json()["status"] == "merged"

    head = github.out(repo, "log", "-1", "--format=%B", "main")
    assert head.startswith("Merge BESSER changes into main")
    assert repo_model.commit_origin(head) == repo_model.ORIGIN_EDITOR


def test_a_merged_code_push_is_marked_as_the_agent_s(github):
    """The same for a Spec-Driven push merged through GitHub's merge API."""
    files = {**repo_model.model_files(_envelope()), "src/app.py": "print('v1')\n"}
    repo = github.create_repo("library", files=files)
    imported = _import("ana", "library")
    github.commit_files(repo, {"src/util.py": "X = 2\n"}, "Their change", author="ben")
    run_id = _modify_run(imported["run_id"], lambda workdir: _write(workdir, "src/app.py", "print('v2')\n"))

    assert _push(run_id, "library", base_commit_sha=imported["commit_sha"]).json()["status"] == "merged"

    head = github.out(repo, "log", "-1", "--format=%B", "main")
    assert head.startswith("Merge BESSER changes into main")
    assert repo_model.commit_origin(head) == repo_model.ORIGIN_AGENT


def test_a_fresh_run_pushed_into_a_repo_deletes_nothing_it_never_saw(github, tmp_path):
    """Found on experimental: a first generation pushed into the project's repo deleted its
    README, because the run was generated from the model, not seeded from the repo."""
    repo = github.create_repo("library", files={**repo_model.model_files(_envelope()), "README.md": "# Library\n"})
    run_id = uuid.uuid4().hex
    workdir = create_run_workspace(run_id)
    _write(workdir, "backend/main_api.py", "app = None\n")
    asyncio.run(current_runtime().registry.put(run_id, SmartRunEntry(
        file_path=os.path.join(workdir, "backend", "main_api.py"), file_name="app.zip", is_zip=True,
        temp_dir=workdir, created_at=time.time(),
    )))

    r = _push(run_id, "library", base_commit_sha=github.ref(repo, "main"))

    assert r.status_code == 200, r.text
    files = github.files(repo)
    assert files["README.md"][1] == b"# Library\n"
    assert files["backend/main_api.py"][1] == b"app = None\n"


# ---------------------------------------------------------------------
# What a push must never touch or leak
# ---------------------------------------------------------------------


def test_a_push_keeps_paths_the_import_did_not_extract(github):
    """An import is a git archive: export-ignore paths are not in it, so a push read them as deleted."""
    repo = github.create_repo("shop", files={
        ".gitattributes": "tests/ export-ignore\n",
        "src/app.py": "print('v1')\n",
        "tests/test_app.py": "def test_app(): pass\n",
    })
    imported = _import("ana", "shop")
    run_id = _modify_run(imported["run_id"], lambda workdir: _write(workdir, "src/app.py", "print('v2')\n"))

    r = _push(run_id, "shop", base_commit_sha=imported["commit_sha"])

    assert r.status_code == 200, r.text
    files = github.files(repo)
    assert files["src/app.py"][1] == b"print('v2')\n"
    assert files["tests/test_app.py"][1] == b"def test_app(): pass\n"


def test_a_link_planted_at_the_runs_github_record_is_replaced_not_written_through(github, tmp_path):
    """The backend updates the run's GitHub record after a push; the run's sandboxed code can make it a link."""
    victim = tmp_path / "backend_file.py"
    victim.write_text("ORIGINAL = True\n", encoding="utf-8")
    github.create_repo("shop", files={"src/app.py": "print('v1')\n"})
    imported = _import("ana", "shop")

    def plant(workdir):
        _write(workdir, "src/app.py", "print('v2')\n")
        record = os.path.join(workdir, runner_module.GITHUB_SOURCE_FILENAME)
        os.remove(record)
        try:
            os.symlink(victim, record)
        except (OSError, NotImplementedError):
            pytest.skip("this platform cannot create symlinks")

    run_id = _modify_run(imported["run_id"], plant)
    r = _push(run_id, "shop", base_commit_sha=imported["commit_sha"])

    assert r.status_code == 200, r.text
    assert victim.read_text(encoding="utf-8") == "ORIGINAL = True\n"


def test_a_shared_gist_carries_no_agent_credentials(github):
    """Repo saves redacted the agent's keys; sharing the project as a (possibly public) gist did not."""
    key = "sk-proj-" + "a1B2c3D4" * 4
    project = _envelope()["project"]
    project["diagrams"]["AgentDiagram"] = [{
        "id": "ag1", "title": "Helper", "model": {},
        "agentConfigForm": {"nlp": {"openai_api_key": key, "language": "en"}},
        "configYaml": f"nlp:\n  openai:\n    api_key: {key}\n",
    }]

    r = _call("POST", "/besser_api/github/gist/create", headers=SESSION,
              json={"project_data": project, "description": "Library", "is_public": True})

    assert r.status_code == 200, r.text
    (gist,) = github.gists.values()
    (content,) = [f["content"] for f in gist["files"].values()]
    assert key not in content
    assert '"language": "en"' in content


def test_the_fake_refuses_a_repo_name_that_leaves_its_root(tmp_path):
    """CodeQL py/path-injection: a created repo's name was joined into a path unchecked."""
    fake = FakeGitHub(root=str(tmp_path / "github"))

    async def create(name):
        transport = ASGITransport(app=fake.app)
        async with httpx.AsyncClient(transport=transport, base_url="https://api.github.com") as client:
            return await client.post("/user/repos", json={"name": name},
                                     headers={"authorization": f"Bearer {fake.token}"})

    for name in ("../escape", "..", "a/b"):
        assert asyncio.run(create(name)).status_code == 422
    assert not (tmp_path / "escape.git").exists()
    assert asyncio.run(create("shop")).status_code == 201


# ---------------------------------------------------------------------
# Review of #693
# ---------------------------------------------------------------------


GITATTRIBUTES_REPO = {
    ".gitattributes": "*.bat text eol=crlf\nversion.txt export-subst\nid.txt ident\n",
    "run.bat": "@echo off\necho hi\n",
    "version.txt": "$Format:%H$\n",
    "id.txt": "$Id$\n",
    "src/app.py": "print('v1')\n",
}


def test_a_push_leaves_alone_the_files_gitattributes_rewrote_on_import(github):
    """The import is a git archive, which applies ``eol``, ``export-subst`` and ``ident``: the run's
    bytes differed from the blobs, so every push rewrote files the run never touched (run.bat came
    back CRLF, ``$Format:%H$`` became a literal commit id)."""
    repo = github.create_repo("win", files=GITATTRIBUTES_REPO)
    before = github.files(repo)
    imported = _import("ana", "win")
    first_run = _modify_run(imported["run_id"], lambda w: _write(w, "src/app.py", "print('v2')\n"))

    r = _push(first_run, "win", base_commit_sha=imported["commit_sha"])

    assert r.status_code == 200, r.text
    after = github.files(repo)
    assert after["src/app.py"][1] == b"print('v2')\n"
    for untouched in ("run.bat", "version.txt", "id.txt"):
        assert after[untouched] == before[untouched], untouched

    # The record follows the pushed commit: the next push from this run leaves them alone too.
    again = _push(_modify_run(first_run, lambda w: _write(w, "src/app.py", "print('v3')\n")), "win",
                  base_commit_sha=github.ref(repo, "main"))

    assert again.status_code == 200, again.text
    latest = github.files(repo)
    assert latest["src/app.py"][1] == b"print('v3')\n"
    for untouched in ("run.bat", "version.txt", "id.txt"):
        assert latest[untouched] == before[untouched], untouched


def test_a_run_record_without_hashes_is_still_read(github, tmp_path):
    """Records written before the hashes held a list of paths."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / runner_module.GITHUB_SOURCE_FILENAME).write_text(json.dumps(
        {"owner": "ana", "repo": "shop", "commitSha": "a" * 40, "paths": ["src/app.py"]}), encoding="utf-8")

    assert github_sync.run_seed(str(run_dir), "ana", "shop") == ("a" * 40, {"src/app.py": None})


def test_a_teammates_buml_helper_survives_a_model_merge(github):
    """Every ``buml/*.py`` counted as a model file, so a merged save deleted a hand-written one."""
    repo, base = _model_repo(github)
    _teammate_saves(github, repo, _with_class(CLASS_DIAGRAM_MODEL, "Member"))
    github.commit_files(repo, {"buml/seed_data.py": "ROWS = [1, 2, 3]\n"}, "Add seed data", author="ben")

    r = _save(_with_class(CLASS_DIAGRAM_MODEL, "Loan"), base)

    assert r.status_code == 200, r.text
    assert r.json()["status"] == "merged"
    assert github.files(repo)["buml/seed_data.py"][1] == b"ROWS = [1, 2, 3]\n"


def test_a_failed_buml_export_keeps_the_generated_sources(github, monkeypatch):
    """The B-UML export failure was swallowed, so the merge deleted ``domain_model.py`` as no longer produced."""
    repo, base = _model_repo(github)
    _teammate_saves(github, repo, _with_class(CLASS_DIAGRAM_MODEL, "Member"))

    def broken(_export):
        raise RuntimeError("export failed")
    monkeypatch.setattr(repo_model, "_buml_sources", broken)
    r = _save(_with_class(CLASS_DIAGRAM_MODEL, "Loan"), base)

    assert r.status_code == 200, r.text
    assert r.json()["status"] == "merged"
    assert "buml/domain_model.py" in github.files(repo)
    assert any("buml/domain_model.py" in warning for warning in r.json()["warnings"])
    assert _saved_classes(github, repo) == {"Author", "Book", "Member", "Loan"}


def test_deploying_an_agent_commits_no_agent_credentials(github, monkeypatch):
    """/deploy-webapp wrote the raw ``projectExport`` to ``buml/diagrams.json``, agent API keys included."""
    from types import SimpleNamespace

    key = "sk-proj-" + "a1B2c3D4" * 4

    class _Generator:
        def __init__(self, agent_model, output_dir, **_kwargs):
            self.output_dir = output_dir

        def generate(self):
            _write(self.output_dir, "agent.py", "# agent\n")

    monkeypatch.setattr(github_deploy_api, "get_generator_info", lambda _name: SimpleNamespace(generator_class=_Generator))
    agent = {
        "id": "ag1", "title": "Helper", "model": {
            "version": "4.0.0", "type": "AgentDiagram", "edges": [], "components": {},
            "nodes": [{"id": "s1", "type": "AgentState", "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
                       "data": {"name": "Greet", "initial": True, "bodies": [], "fallbackBodies": []}}],
        },
        "configYaml": f"nlp:\n  openai:\n    api_key: {key}\n",
    }
    export = _envelope()
    export["project"]["diagrams"]["AgentDiagram"] = [agent]

    r = _call("POST", "/besser_api/github/deploy-webapp", headers=SESSION, json={
        "name": "Helper", "diagrams": {"AgentDiagram": [agent]}, "currentDiagramIndices": {"AgentDiagram": 0},
        "deploy_config": {"target": "agent", "repo_name": "helper"}, "projectExport": export,
    })

    assert r.status_code == 200, r.text
    files = github.files(github.repos["ana/helper"])
    model = files[repo_model.MODEL_FILE][1].decode()
    assert key not in model
    assert json.loads(model)["project"]["diagrams"]["AgentDiagram"][0]["title"] == "Helper"

    # A deploy push records its generator as a run push does (G32): a later run seeded from this repo
    # found no attribution, so every line read "unknown", and the commit carried no BESSER-Origin.
    traces = [path for path in files if path.startswith(".agent-trace/") and path != ".agent-trace/index.json"]
    assert len(traces) == 1 and ".besser_attribution.json" in files
    record = json.loads(files[traces[0]][1])
    run = record["metadata"]["org.besser-pearl"]["run"]
    assert (run["kind"], run["generator"], run["options"]) == ("generate", "agent", {"target": "agent"})
    lines = record["metadata"]["org.besser-pearl"]["lines"]
    assert lines["generator"] > 0 and lines["unknown"] == lines["human"] == lines["ai"] == 0
    head = github.commit_json(github.repos["ana/helper"], github.ref(github.repos["ana/helper"], "main"))
    message = head["commit"]["message"]
    assert repo_model.commit_origin(message) == repo_model.ORIGIN_EDITOR
    assert f"BESSER-Run: {run['run_id']}" in message


def test_an_import_takes_a_run_slot_and_gives_it_back(github, monkeypatch):
    """An import downloads up to 100 MB, unpacks up to 500 MB and may call an LLM, with no cap at all."""
    github.create_repo("shop", files={"src/app.py": "print('v1')\n"})
    slots = {"taken": 0, "returned": 0}

    def take():
        slots["taken"] += 1
        return True

    def give_back():
        slots["returned"] += 1

    monkeypatch.setattr(current_runtime().slots, "try_acquire", take)
    monkeypatch.setattr(current_runtime().slots, "release", give_back)

    assert _import("ana", "shop")["run_id"]
    missing = _call("POST", "/besser_api/spec-driven/import-github-run", json={"owner": "ana", "repo": "nope"},
                    headers=SESSION)

    assert missing.status_code == 404
    assert slots == {"taken": 2, "returned": 2}


def test_an_import_is_refused_while_every_run_slot_is_taken(github, monkeypatch):
    github.create_repo("shop", files={"src/app.py": "print('v1')\n"})
    monkeypatch.setattr(current_runtime().slots, "try_acquire", lambda: False)

    def no_download(*_args, **_kwargs):
        raise AssertionError("the repo was downloaded")
    monkeypatch.setattr(github_sync, "_import_repo_as_run", no_download)

    r = _call("POST", "/besser_api/spec-driven/import-github-run", json={"owner": "ana", "repo": "shop"},
              headers=SESSION)

    assert r.status_code == 429, r.text


def test_saving_into_an_empty_repository_makes_its_first_commit(github):
    """GitHub's git data API answers 409 "Git Repository is empty" until a repository has a commit."""
    repo = github.create_repo("library")

    r = _save(CLASS_DIAGRAM_MODEL, None)

    assert r.status_code == 200, r.text
    files = github.files(repo)
    assert {repo_model.MODEL_FILE, repo_model.LINK_FILE, "buml/domain_model.py"} <= set(files)
    assert r.json()["commit_sha"] == github.ref(repo, "main")


def test_pushing_a_run_into_an_empty_repository_makes_its_first_commit(github):
    repo = github.create_repo("library")
    run_id = uuid.uuid4().hex
    workdir = create_run_workspace(run_id)
    _write(workdir, "backend/main_api.py", "app = None\n")
    asyncio.run(current_runtime().registry.put(run_id, SmartRunEntry(
        file_path=os.path.join(workdir, "backend", "main_api.py"), file_name="app.zip", is_zip=True,
        temp_dir=workdir, created_at=time.time(),
    )))

    r = _push(run_id, "library")

    assert r.status_code == 200, r.text
    files = github.files(repo)
    assert files["backend/main_api.py"][1] == b"app = None\n"
    assert repo_model.MODEL_FILE in files


def _teammate_pushes_before_our_ref_update(github, repo):
    """Land ben's commit on main once, just before BESSER's first update of main is checked."""
    def land(target, branch):
        if target is repo and branch == "main" and github.before_ref_update is not None:
            github.before_ref_update = None
            github.commit_files(repo, {"src/util.py": "X = 2\n"}, "Their change", author="ben")
    github.before_ref_update = land


def test_a_save_racing_a_teammates_push_is_merged_not_refused(github):
    """The ref update was a fast-forward of the head read moments before: a push landing in between made
    GitHub answer 422 "Update is not a fast forward" and the save failed."""
    repo, base = _model_repo(github)
    _teammate_pushes_before_our_ref_update(github, repo)

    r = _save(_with_class(CLASS_DIAGRAM_MODEL, "Loan"), base)

    assert r.status_code == 200, r.text
    assert r.json()["status"] == "merged"
    files = github.files(repo)
    assert files["src/util.py"][1] == b"X = 2\n"
    assert _saved_classes(github, repo) == {"Author", "Book", "Loan"}


def test_a_push_racing_a_teammates_push_is_merged_not_refused(github):
    """The user saw a 409 for a push GitHub could have merged."""
    repo = github.create_repo("shop", files={"src/app.py": "print('v1')\n"})
    imported = _import("ana", "shop")
    run_id = _modify_run(imported["run_id"], lambda w: _write(w, "src/app.py", "print('v2')\n"))
    _teammate_pushes_before_our_ref_update(github, repo)

    r = _push(run_id, "shop", base_commit_sha=imported["commit_sha"])

    assert r.status_code == 200, r.text
    assert r.json()["status"] == "merged"
    files = github.files(repo)
    assert files["src/app.py"][1] == b"print('v2')\n"
    assert files["src/util.py"][1] == b"X = 2\n"


def _save_with_legacy(base_sha: str, legacy_file_path) -> httpx.Response:
    envelope = _envelope()
    return _call("POST", "/besser_api/github/project/save", headers=SESSION, json={
        "owner": "ana", "repo": "library", "commit_message": "Save", "project_data": envelope["project"],
        "project_export": envelope, "base_commit_sha": base_sha, "legacy_file_path": legacy_file_path,
    })


def test_a_save_removes_the_project_file_the_old_sidebar_saved(github):
    """The old sidebar saved the model at ``<dir>/<project>.json``; after a save the repo held two models."""
    repo = github.create_repo("library", files={
        "models/Library.json": json.dumps(_envelope()["project"]),
        "config/settings.json": json.dumps({"theme": "dark"}),
    })
    head = github.ref(repo, "main")

    r = _save_with_legacy(head, "models/Library.json")

    assert r.status_code == 200, r.text
    files = github.files(repo)
    assert "models/Library.json" not in files
    assert repo_model.MODEL_FILE in files

    # A JSON file that is not a BESSER project is never removed.
    kept = _save_with_legacy(github.ref(repo, "main"), "config/settings.json")
    assert kept.status_code == 200, kept.text
    assert "config/settings.json" in github.files(repo)


def test_the_legacy_project_path_must_stay_inside_the_repo(github):
    repo, base = _model_repo(github)
    for bad in ("../outside.json", "/etc/passwd.json", "models/notes.txt", "models//Library.json"):
        r = _save_with_legacy(base, bad)
        assert r.status_code == 422, (bad, r.text)
    assert github.ref(repo, "main") == base


# ---------------------------------------------------------------------
# The generator's stored output survives the round trip (#659)
# ---------------------------------------------------------------------


def _generated_app(tmp_path) -> dict:
    """A Book/Library FastAPI app as Phase 1 writes it, with the generator's stored output."""
    from tests.spec_driven_agent.shelf_app import generate_backend, shelf_model

    app_dir = tmp_path / "generated"
    app_dir.mkdir()
    generate_backend(app_dir, shelf_model())
    return {p.relative_to(app_dir).as_posix(): p.read_bytes().decode("utf-8")
            for p in app_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts}


def test_an_edited_generated_file_merges_after_an_import_and_the_push_stores_the_new_output(github, tmp_path):
    pytest.importorskip("pygit2")
    from besser.spec_driven_agent.pipeline.regeneration import regenerate
    from besser.spec_driven_agent.state.generator_output import GENERATOR_OUTPUT_FILENAME
    from tests.spec_driven_agent.shelf_app import GENERATOR, shelf_model

    repo = github.create_repo("shelf", files=_generated_app(tmp_path))
    imported = _import("ana", "shelf")

    def edit(workdir):
        # A teammate's edit, committed to the repo between the runs.
        with open(os.path.join(workdir, "backend", "pydantic_classes.py"), "ab") as fh:
            fh.write(b"# validated by hand\n")

    run_id = _modify_run(imported["run_id"], edit)
    workdir = asyncio.run(current_runtime().registry.get(run_id)).temp_dir
    regeneration, reason = regenerate(workdir, GENERATOR, shelf_model(isbn=True), set())
    assert regeneration is not None, reason
    assert regeneration.method == "merge" and "backend/pydantic_classes.py" in regeneration.merged

    r = _push(run_id, "shelf", base_commit_sha=imported["commit_sha"])

    assert r.status_code == 200, r.text
    files = github.files(repo)
    schemas = files["backend/pydantic_classes.py"][1].decode("utf-8")
    assert "isbn: str" in schemas and "# validated by hand" in schemas
    stored = json.loads(files[GENERATOR_OUTPUT_FILENAME][1])
    assert "isbn: str" in stored["files"]["backend/pydantic_classes.py"]


def test_a_push_deletes_a_generator_output_the_run_no_longer_has(github):
    """BESSER's carried files are the run's own: a stale base would mislead the next merge."""
    repo = github.create_repo("shop", files={
        **IMPORTED_REPO, ".besser_generator_output.json": "{}", ".besser_checkpoint.json": "{}"})
    imported = _import("ana", "shop")
    run_id = _modify_run(imported["run_id"], lambda workdir: os.remove(
        os.path.join(workdir, ".besser_generator_output.json")))

    r = _push(run_id, "shop", base_commit_sha=imported["commit_sha"])

    assert r.status_code == 200, r.text
    files = github.files(repo)
    assert ".besser_generator_output.json" not in files
    # A record the run never carries is not the run's to delete.
    assert ".besser_checkpoint.json" in files


def _fresh_run_with_records() -> str:
    run_id = uuid.uuid4().hex
    workdir = create_run_workspace(run_id)
    _write(workdir, "backend/main_api.py", "app = None\n")
    _write(workdir, ".besser_recipe.json", '{"generator_used": "backend"}\n')
    asyncio.run(current_runtime().registry.put(run_id, SmartRunEntry(
        file_path=os.path.join(workdir, "backend", "main_api.py"), file_name="app.zip", is_zip=True,
        temp_dir=workdir, created_at=time.time(),
    )))
    return run_id


def test_a_modify_push_keeps_the_gitattributes_the_first_push_wrote(github):
    """Found in review: the first push writes .gitattributes into the pushed tree only, so a
    modify run seeded from it lacks the file and its push deleted it from the repo."""
    repo = github.create_repo("flip", files={"README.md": "# flip\n"})
    first = _fresh_run_with_records()
    assert _push(first, "flip", base_commit_sha=github.ref(repo, "main")).status_code == 200
    written = github.files(repo)[".gitattributes"][1]
    assert written == b"/.besser_recipe.json linguist-generated=true\n"

    r = _push(_modify_run(first, lambda workdir: _write(workdir, "backend/main_api.py", "app = 1\n")), "flip")

    assert r.status_code == 200, r.text
    assert r.json()["status"] == "pushed"
    assert github.files(repo)[".gitattributes"][1] == written


def test_a_teammates_gitattributes_line_survives_the_next_push(github):
    repo = github.create_repo("flip", files={"README.md": "# flip\n"})
    first = _fresh_run_with_records()
    assert _push(first, "flip", base_commit_sha=github.ref(repo, "main")).status_code == 200
    teammate = github.files(repo)[".gitattributes"][1].decode() + "*.png binary\n"
    github.commit_files(repo, {".gitattributes": teammate}, "Mark images binary", author="ben")

    r = _push(_modify_run(first, lambda workdir: _write(workdir, "backend/main_api.py", "app = 1\n")), "flip")

    assert r.status_code == 200, r.text
    assert r.json()["status"] in ("pushed", "merged")
    assert github.files(repo)[".gitattributes"][1].decode() == teammate


# ---------------------------------------------------------------------
# Coming back to a repo days later
# ---------------------------------------------------------------------


RUN_RECIPE = {
    "instructions": "build a library app",
    "history": [{"instructions": "build a library app", "saved_at": "2026-11-01T10:00:00+00:00",
                 "mode": "create", "files_touched": ["src/app.py"]}],
    "verification": {"notVerified": [{"what": "runtime behaviour"}], "shippedUnenforced": []},
}


def _repo_with_a_pushed_run(github, name: str = "library"):
    """A repo a finished Spec-Driven run was pushed to."""
    repo = github.create_repo(name, files={"README.md": "# Library\n", "src/app.py": "print('v1')\n"})
    run = _modify_run(_import("ana", name)["run_id"], lambda workdir: _write(
        workdir, ".besser_recipe.json", json.dumps(RUN_RECIPE)))
    response = _push(run, name)
    assert response.status_code == 200, response.text
    return repo, response.json()


def test_a_repo_with_code_is_one_a_run_can_continue_from(github):
    github.create_repo("shop", files={"README.md": "# shop\n", "src/app.py": "print('v1')\n"})
    assert _import("ana", "shop")["has_code"] is True


def test_a_repo_holding_only_the_saved_model_has_no_code_to_continue_from(github):
    # "Save it on GitHub" links a project to a repo before any app exists.
    github.create_repo("model-only", files={
        "README.md": "# model-only\n", ".gitignore": "*.pyc\n", "LICENSE": "MIT\n",
        "buml/diagrams.json": json.dumps(_envelope()), "buml/domain_model.py": "x = 1\n",
        ".besser/project.json": "{}\n",
    })
    assert _import("ana", "model-only")["has_code"] is False


def test_an_older_editors_saved_model_is_not_code_either(github):
    github.create_repo("old-save", files={"README.md": "# old\n", "models/library.json": json.dumps(_envelope())})
    imported = _import("ana", "old-save")
    assert imported["has_model"] is True
    assert imported["has_code"] is False


def test_a_push_writes_its_records_into_besser_and_one_pointer_into_agents_md(github):
    repo, pushed = _repo_with_a_pushed_run(github)
    assert pushed["recap"]["runs"][-1]["request"] == "build a library app"
    files = github.files(repo)
    assert files["AGENTS.md"][1].decode() == f"{AGENTS_POINTER}\n"
    index = files[".besser/README.md"][1].decode()
    assert "build a library app" in index and "runtime behaviour" in index
    assert "build a library app" in files[".besser/runs/20261101T100000Z.md"][1].decode()


def test_a_second_push_leaves_agents_md_as_it_was(github):
    repo, _ = _repo_with_a_pushed_run(github)
    before = github.files(repo)["AGENTS.md"][1]
    run = _modify_run(_import("ana", "library")["run_id"], lambda workdir: _write(
        workdir, ".besser_recipe.json", json.dumps({**RUN_RECIPE, "history": [*RUN_RECIPE["history"], {
            "instructions": "add search", "saved_at": "2026-11-02T10:00:00+00:00", "mode": "modify"}]})))
    assert _push(run, "library").status_code == 200
    files = github.files(repo)
    assert files["AGENTS.md"][1] == before
    assert {".besser/runs/20261101T100000Z.md", ".besser/runs/20261102T100000Z.md"} <= set(files)


OLD_AGENTS_RECAP = (
    "Use tabs here.\n\n<!-- besser:begin -->\n## Working on this project\n\n### Recent work\n\n"
    "- 2026-10-01: `build a shop`\n<!-- besser:end -->\n"
)


def test_a_push_moves_an_old_recap_from_agents_md_to_besser(github):
    repo = github.create_repo("library", files={
        "AGENTS.md": OLD_AGENTS_RECAP, "README.md": "# Library\n", "src/app.py": "print('v1')\n",
    })
    run = _modify_run(_import("ana", "library")["run_id"], lambda workdir: _write(
        workdir, ".besser_recipe.json", json.dumps(RUN_RECIPE)))
    assert _push(run, "library").status_code == 200
    files = github.files(repo)
    assert files["AGENTS.md"][1].decode() == f"Use tabs here.\n\n{AGENTS_POINTER}\n"
    assert "build a shop" in files[".besser/previous-recap.md"][1].decode()


def test_a_fresh_run_moves_an_old_recap_too(github):
    # The run never held the repo's file: the push reads it from GitHub, then moves the section.
    repo = github.create_repo("library", files={"AGENTS.md": OLD_AGENTS_RECAP, "src/app.py": "print('v1')\n"})
    workdir = create_run_workspace(uuid.uuid4().hex)
    _write(workdir, "main.py", "print('fresh')\n")
    _write(workdir, ".besser_recipe.json", json.dumps(RUN_RECIPE))
    run_id = uuid.uuid4().hex
    asyncio.run(current_runtime().registry.put(run_id, SmartRunEntry(
        file_path=os.path.join(workdir, "main.py"), file_name="main.py", is_zip=False, temp_dir=workdir,
        created_at=time.time(),
    )))
    assert _push(run_id, "library").status_code == 200
    files = github.files(repo)
    assert files["AGENTS.md"][1].decode() == f"Use tabs here.\n\n{AGENTS_POINTER}\n"
    assert "build a shop" in files[".besser/previous-recap.md"][1].decode()


def test_a_push_keeps_what_a_person_wrote_in_agents_md(github):
    repo = github.create_repo("library", files={
        "AGENTS.md": "Use tabs here.\n", "README.md": "# Library\n", "src/app.py": "print('v1')\n",
    })
    run = _modify_run(_import("ana", "library")["run_id"], lambda workdir: _write(
        workdir, ".besser_recipe.json", json.dumps(RUN_RECIPE)))
    assert _push(run, "library").status_code == 200
    agents = github.files(repo)["AGENTS.md"][1].decode()
    assert agents == f"Use tabs here.\n\n{AGENTS_POINTER}\n"


def test_a_fresh_run_adds_to_the_repos_agents_md_rather_than_replacing_it(github, tmp_path):
    # A run built from the model has no copy of the file; the push used to upload a block-only one over it.
    repo = github.create_repo("library", files={"AGENTS.md": "Use tabs here.\n", "src/app.py": "print('v1')\n"})
    workdir = create_run_workspace(uuid.uuid4().hex)
    _write(workdir, "main.py", "print('fresh')\n")
    _write(workdir, ".besser_recipe.json", json.dumps(RUN_RECIPE))
    run_id = uuid.uuid4().hex
    asyncio.run(current_runtime().registry.put(run_id, SmartRunEntry(
        file_path=os.path.join(workdir, "main.py"), file_name="main.py", is_zip=False, temp_dir=workdir,
        created_at=time.time(),
    )))
    response = _push(run_id, "library")
    assert response.status_code == 200, response.text
    agents = github.files(repo)["AGENTS.md"][1].decode()
    assert agents == f"Use tabs here.\n\n{AGENTS_POINTER}\n"


def test_an_agents_md_that_is_a_link_stays_a_link(github):
    repo = github.create_repo("library", files={
        "CLAUDE.md": "Use tabs here.\n", "AGENTS.md": ("CLAUDE.md", "120000"), "src/app.py": "print('v1')\n",
    })
    run = _modify_run(_import("ana", "library")["run_id"], lambda workdir: _write(
        workdir, ".besser_recipe.json", json.dumps(RUN_RECIPE)))
    response = _push(run, "library")
    assert response.status_code == 200, response.text
    assert github.files(repo)["AGENTS.md"][0] == "120000"
    assert any("AGENTS.md" in warning for warning in response.json()["warnings"])


def test_a_push_lands_without_the_recap_when_github_will_not_show_agents_md(github, monkeypatch, tmp_path):
    # Replacing a file it could not read would lose it, and the recap is not worth failing the push.
    repo = github.create_repo("library", files={"AGENTS.md": "Use tabs here.\n", "src/app.py": "print('v1')\n"})
    workdir = create_run_workspace(uuid.uuid4().hex)
    _write(workdir, "main.py", "print('fresh')\n")
    _write(workdir, ".besser_recipe.json", json.dumps(RUN_RECIPE))
    run_id = uuid.uuid4().hex
    asyncio.run(current_runtime().registry.put(run_id, SmartRunEntry(
        file_path=os.path.join(workdir, "main.py"), file_name="main.py", is_zip=False, temp_dir=workdir,
        created_at=time.time(),
    )))

    real_get_file_content = GitHubService.get_file_content

    async def down_for_agents_md(self, owner, repo_name, file_path, *args, **kwargs):
        if file_path == "AGENTS.md":
            raise httpx.ConnectError("GitHub is down for this one call")
        return await real_get_file_content(self, owner, repo_name, file_path, *args, **kwargs)

    monkeypatch.setattr(GitHubService, "get_file_content", down_for_agents_md)
    response = _push(run_id, "library")
    assert response.status_code == 200, response.text
    assert any("AGENTS.md" in warning for warning in response.json()["warnings"])
    assert github.files(repo)["AGENTS.md"][1] == b"Use tabs here.\n"


def test_an_agents_md_added_after_the_import_does_not_make_the_push_conflict(github):
    repo = github.create_repo("library", files={"src/app.py": "print('v1')\n"})
    run = _modify_run(_import("ana", "library")["run_id"], lambda workdir: (
        _write(workdir, ".besser_recipe.json", json.dumps(RUN_RECIPE)),
        _write(workdir, "src/app.py", "print('v2')\n"),
    ))
    github.commit_files(repo, {"AGENTS.md": "Use tabs here.\n"}, "Teammate adds notes")

    response = _push(run, "library")

    assert response.status_code == 200, response.text
    assert response.json()["status"] != "conflict"
    assert github.files(repo)["AGENTS.md"][1] == b"Use tabs here.\n"
    assert any("AGENTS.md" in warning for warning in response.json()["warnings"])


def test_a_seeded_run_that_wrote_its_own_agents_md_yields_to_a_teammates(github):
    repo = github.create_repo("library", files={"src/app.py": "print('v1')\n"})
    run = _modify_run(_import("ana", "library")["run_id"], lambda workdir: (
        _write(workdir, ".besser_recipe.json", json.dumps(RUN_RECIPE)),
        _write(workdir, "AGENTS.md", "What the run wrote.\n"),
    ))
    github.commit_files(repo, {"AGENTS.md": "Use tabs here.\n"}, "Teammate adds notes")

    response = _push(run, "library")

    assert response.status_code == 200, response.text
    assert response.json()["status"] != "conflict"
    assert github.files(repo)["AGENTS.md"][1] == b"Use tabs here.\n"
    assert any("AGENTS.md" in warning for warning in response.json()["warnings"])


def test_a_fresh_run_that_wrote_its_own_agents_md_yields_to_one_added_after_its_base(github):
    repo = github.create_repo("library", files={"src/app.py": "print('v1')\n"})
    base_sha = github.ref(repo, "main")
    workdir = create_run_workspace(uuid.uuid4().hex)
    _write(workdir, "main.py", "print('fresh')\n")
    _write(workdir, "AGENTS.md", "What the run wrote.\n")
    _write(workdir, ".besser_recipe.json", json.dumps(RUN_RECIPE))
    run_id = uuid.uuid4().hex
    asyncio.run(current_runtime().registry.put(run_id, SmartRunEntry(
        file_path=os.path.join(workdir, "main.py"), file_name="main.py", is_zip=False, temp_dir=workdir,
        created_at=time.time(),
    )))
    github.commit_files(repo, {"AGENTS.md": "Use tabs here.\n"}, "Teammate adds notes")

    response = _push(run_id, "library", base_commit_sha=base_sha)

    assert response.status_code == 200, response.text
    assert response.json()["status"] != "conflict"
    assert github.files(repo)["AGENTS.md"][1] == b"Use tabs here.\n"
    assert any("AGENTS.md" in warning for warning in response.json()["warnings"])


def test_a_fresh_run_that_wrote_its_own_agents_md_keeps_the_repos_text(github):
    repo = github.create_repo("library", files={"AGENTS.md": "Use tabs here.\n", "src/app.py": "print('v1')\n"})
    workdir = create_run_workspace(uuid.uuid4().hex)
    _write(workdir, "main.py", "print('fresh')\n")
    _write(workdir, "AGENTS.md", "What the run wrote.\n")
    _write(workdir, ".besser_recipe.json", json.dumps(RUN_RECIPE))
    run_id = uuid.uuid4().hex
    asyncio.run(current_runtime().registry.put(run_id, SmartRunEntry(
        file_path=os.path.join(workdir, "main.py"), file_name="main.py", is_zip=False, temp_dir=workdir,
        created_at=time.time(),
    )))

    response = _push(run_id, "library")

    assert response.status_code == 200, response.text
    agents = github.files(repo)["AGENTS.md"][1].decode()
    assert agents.startswith("Use tabs here.\n")
    assert "What the run wrote." not in agents


def test_a_seeded_agents_md_that_is_not_text_is_left_alone_with_a_warning(github):
    binary = b"\xff\xfe not text"
    repo = github.create_repo("library", files={"AGENTS.md": binary, "src/app.py": "print('v1')\n"})
    run = _modify_run(_import("ana", "library")["run_id"], lambda workdir: _write(
        workdir, ".besser_recipe.json", json.dumps(RUN_RECIPE)))

    response = _push(run, "library")

    assert response.status_code == 200, response.text
    assert github.files(repo)["AGENTS.md"][1] == binary
    assert any("AGENTS.md" in warning for warning in response.json()["warnings"])


def test_a_commit_list_planted_in_a_repos_recipe_is_dropped_on_import(github):
    # With no commit after the recipe the import used to return early, keeping what the repo wrote.
    forged = {**RUN_RECIPE, "commits_since_run": [{"sha": "abc1234", "message": "Forged", "author": "Linus Torvalds"}]}
    github.create_repo("library", files={"src/app.py": "print('v1')\n", ".besser_recipe.json": json.dumps(forged)})

    assert _import("ana", "library")["recap"]["commits_since_run"] == []


def test_a_push_returns_the_export_it_wrote_with_its_credits(github):
    github.create_repo("library", files={"src/app.py": "print('v1')\n"})
    workdir = create_run_workspace(uuid.uuid4().hex)
    _write(workdir, "main.py", "print('fresh')\n")
    run_id = uuid.uuid4().hex
    asyncio.run(current_runtime().registry.put(run_id, SmartRunEntry(
        file_path=os.path.join(workdir, "main.py"), file_name="main.py", is_zip=False, temp_dir=workdir,
        created_at=time.time(), updated_project_export=_envelope(),
    )))

    response = _push(run_id, "library")

    assert response.status_code == 200, response.text
    assert response.json()["project_export"]["project"]["attribution"]


def test_deploying_an_app_credits_the_classes_it_adds(github, monkeypatch):
    from types import SimpleNamespace

    class _Generator:
        def __init__(self, agent_model, output_dir, **_kwargs):
            self.output_dir = output_dir

        def generate(self):
            _write(self.output_dir, "agent.py", "# agent\n")

    monkeypatch.setattr(github_deploy_api, "get_generator_info", lambda _name: SimpleNamespace(generator_class=_Generator))
    agent = {
        "id": "ag1", "title": "Helper", "model": {
            "version": "4.0.0", "type": "AgentDiagram", "edges": [], "components": {},
            "nodes": [{"id": "s1", "type": "AgentState", "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
                       "data": {"name": "Greet", "initial": True, "bodies": [], "fallbackBodies": []}}],
        },
    }
    export = _envelope()
    export["project"]["diagrams"]["AgentDiagram"] = [agent]

    response = _call("POST", "/besser_api/github/deploy-webapp", headers=SESSION, json={
        "name": "Helper", "diagrams": {"AgentDiagram": [agent]}, "currentDiagramIndices": {"AgentDiagram": 0},
        "deploy_config": {"target": "agent", "repo_name": "helper"}, "projectExport": export,
    })

    assert response.status_code == 200, response.text
    model = json.loads(github.files(github.repos["ana/helper"])[repo_model.MODEL_FILE][1])
    assert {record["addedBy"] for record in model["project"]["attribution"].values()} == {"ana"}


def test_a_forged_recipe_does_not_stop_a_repo_opening_or_a_push(github):
    deep = "[" * 5_000 + "]" * 5_000
    github.create_repo("deep", files={".besser_recipe.json": deep, "src/app.py": "print('v1')\n"})
    assert _import("ana", "deep")["recap"] is None
    surrogate = '{"history": [{"instructions": "add \\ud800 search", "saved_at": "\\ud800"}]}'
    github.create_repo("surrogate", files={".besser_recipe.json": surrogate, "src/app.py": "print('v1')\n"})
    assert _import("ana", "surrogate")["recap"]["runs"]
    run = _modify_run(_import("ana", "surrogate")["run_id"],
                      lambda workdir: _write(workdir, "src/app.py", "print('v2')\n"))
    assert _push(run, "surrogate").status_code == 200


def test_a_run_without_a_recipe_writes_no_recap(github):
    repo = github.create_repo("library", files={"README.md": "# Library\n", "src/app.py": "print('v1')\n"})
    run = _modify_run(_import("ana", "library")["run_id"],
                      lambda workdir: _write(workdir, "src/app.py", "print('v2')\n"))
    response = _push(run, "library")
    assert response.status_code == 200
    assert response.json()["recap"] is None
    assert "AGENTS.md" not in github.files(repo)
    assert ".besser/README.md" not in github.files(repo)


def test_the_next_run_sees_agents_md_without_besser_s_block(github, tmp_path):
    github.create_repo("library", files={
        "AGENTS.md": "Use tabs here.\n\n<!-- besser:begin -->\nold\n<!-- besser:end -->\n",
        "src/app.py": "print('v1')\n",
    })
    base = asyncio.run(current_runtime().registry.get(_import("ana", "library")["run_id"]))
    seeded = tmp_path / "seeded"
    seeded.mkdir()
    _seed_workspace_from_base(base.temp_dir, str(seeded))
    assert (seeded / "AGENTS.md").read_text(encoding="utf-8") == "Use tabs here.\n"
    # The section an earlier push left there moves to the records rather than being lost.
    assert "old" in (seeded / ".besser" / "previous-recap.md").read_text(encoding="utf-8")


def test_an_agents_md_holding_only_the_block_comes_back_on_the_next_push(github):
    repo, _ = _repo_with_a_pushed_run(github)
    # The seed drops the file and the agent works without it: the push renders it again, not deletes it.
    next_run = _modify_run(_import("ana", "library")["run_id"],
                           lambda workdir: _write(workdir, "src/app.py", "print('v2')\n"))
    assert _push(next_run, "library").status_code == 200
    files = github.files(repo)
    assert files["AGENTS.md"][1].decode() == f"{AGENTS_POINTER}\n"
    assert "build a library app" in files[".besser/README.md"][1].decode()


def test_opening_a_repo_returns_the_recap(github):
    _repo_with_a_pushed_run(github)
    recap = _import("ana", "library")["recap"]
    assert recap["runs"][-1] == {"request": "build a library app", "date": "2026-11-01", "mode": "create",
                                 "file_count": 1}
    assert recap["open_items"] == [{"kind": "not_checked", "text": "runtime behaviour"}]
    assert recap["commits_since_run"] == []


def test_a_repo_no_run_was_pushed_to_has_no_recap(github):
    github.create_repo("shop", files={"src/app.py": "print('v1')\n"})
    assert _import("ana", "shop")["recap"] is None


def test_opening_a_repo_reports_the_commits_made_since_the_last_run(github):
    repo, _ = _repo_with_a_pushed_run(github)
    github.commit_files(repo, {"src/extra.py": "EXTRA = 1\n"}, "Teammate adds a helper")
    imported = _import("ana", "library")
    commits = imported["recap"]["commits_since_run"]
    assert [c["message"] for c in commits] == ["Teammate adds a helper"]
    assert len(commits[0]["sha"]) == 7
    # The seed the worker reads carries them, for the next run's notes.
    base = asyncio.run(current_runtime().registry.get(imported["run_id"]))
    with open(os.path.join(base.temp_dir, ".besser_recipe.json"), encoding="utf-8") as fh:
        assert json.load(fh)["commits_since_run"][0]["message"] == "Teammate adds a helper"


def test_a_repo_read_without_the_commit_history_still_opens(github, monkeypatch):
    repo, _ = _repo_with_a_pushed_run(github)
    github.commit_files(repo, {"src/extra.py": "EXTRA = 1\n"}, "Teammate adds a helper")

    async def down(*_args, **_kwargs):
        raise httpx.ConnectError("GitHub is down for this one call")

    monkeypatch.setattr(GitHubService, "compare_commits", down)
    assert _import("ana", "library")["recap"]["commits_since_run"] == []


def test_recording_the_commits_does_not_read_as_a_change_of_the_run(github):
    repo, _ = _repo_with_a_pushed_run(github)
    github.commit_files(repo, {"src/extra.py": "EXTRA = 1\n"}, "Teammate adds a helper")
    before = github.files(repo)[".besser_recipe.json"][1]
    # Pushing the imported run as it is: nothing changed, so the note stays out of the repo.
    assert _push(_import("ana", "library")["run_id"], "library").status_code == 200
    assert github.files(repo)[".besser_recipe.json"][1] == before


# ---------------------------------------------------------------------
# A Spec-Driven push credits the classes it adds
# ---------------------------------------------------------------------


def test_a_push_of_a_run_seeded_before_a_pull_leaves_the_teammates_credit(github):
    github.create_repo("shop", files={**IMPORTED_REPO, repo_model.MODEL_FILE: json.dumps(_envelope())})
    imported = _import("ana", "shop")
    run_id = _modify_run(imported["run_id"], lambda workdir: _write(workdir, "src/new.py", "NEW = 2\n"))
    with_loan = _with_class(CLASS_DIAGRAM_MODEL, "Loan")
    github.login = "ben"
    teammate = _envelope(with_loan)
    saved = _call("POST", "/besser_api/github/project/save", headers=SESSION, json={
        "owner": "ana", "repo": "shop", "commit_message": "Add Loan", "project_data": teammate["project"],
        "project_export": teammate, "base_commit_sha": imported["commit_sha"],
    })
    assert saved.status_code == 200, saved.text
    github.login = "ana"

    # Ana pressed Get latest, so her export holds Ben's class; her run still starts from the older commit.
    r = _call("POST", "/besser_api/spec-driven/push-to-github", headers=SESSION, json={
        "run_id": run_id, "projectExport": _envelope(with_loan),
        "deploy_config": {"owner": "ana", "repo_name": "shop", "use_existing": True},
    })

    assert r.status_code == 200, r.text
    project = json.loads(github.files(github.repos["ana/shop"])[repo_model.MODEL_FILE][1])["project"]
    assert {record["addedBy"] for record in project["attribution"].values()} == {"ben"}


def test_a_spec_driven_push_credits_what_it_adds_to_whoever_pushes(github):
    repo = github.create_repo("shop", files={
        **IMPORTED_REPO, repo_model.MODEL_FILE: json.dumps(_envelope()),
    })
    imported = _import("ana", "shop")
    run_id = _modify_run(imported["run_id"], lambda workdir: _write(workdir, "src/new.py", "NEW = 2\n"))
    github.login = "ben"

    r = _call("POST", "/besser_api/spec-driven/push-to-github", headers=SESSION, json={
        "run_id": run_id, "projectExport": _envelope(_with_class(CLASS_DIAGRAM_MODEL, "Loan")),
        "deploy_config": {"owner": "ana", "repo_name": "shop", "use_existing": True,
                          "base_commit_sha": imported["commit_sha"]},
    })

    assert r.status_code == 200, r.text
    project = json.loads(github.files(repo)[repo_model.MODEL_FILE][1])["project"]
    records = project["attribution"]
    # React Flow keeps an attribute as a row of its class, and the row is credited with the class.
    assert set(records) == {"class-loan", "attr-loan"}
    assert {record["addedBy"] for record in records.values()} == {"ben"}


def test_the_import_names_who_changed_which_files_since_the_last_run(github):
    """commits_since_run kept sha, first message line and git name for the recap only; the seed
    could not credit a hand edit to its author, or a commit made with another AI tool to that tool."""
    repo, _ = _repo_with_a_pushed_run(github)
    github.commit_files(repo, {"src/extra.py": "EXTRA = 1\n"}, "Teammate adds a helper", author="ben")
    github.commit_files(repo, {"src/app.py": "print('v2')\n"},
                        "Refactor\n\nCo-Authored-By: Claude <noreply@anthropic.com>", author="ben")
    imported = _import("ana", "library")
    base = asyncio.run(current_runtime().registry.get(imported["run_id"]))
    with open(os.path.join(base.temp_dir, ".besser_recipe.json"), encoding="utf-8") as fh:
        helper, refactor = json.load(fh)["commits_since_run"]
    assert helper["files"] == ["src/extra.py"] and helper["contributor"] == {"kind": "human", "login": "ben"}
    assert refactor["contributor"] == {"kind": "ai_external", "tool": "claude", "login": "ben"}
    assert helper["committed_at"] and "@" not in json.dumps([helper, refactor])


def _repo_with_a_run_record(github, tmp_path):
    """A repo a run was pushed to: its src/app.py, attribution state and Agent Trace record."""
    from besser.spec_driven_agent.state import agent_trace

    run_dir = str(tmp_path / "run")
    _write(run_dir, "src/app.py", "print('v1')\n")
    state = agent_trace.reconcile_workspace(run_dir, agent_trace.ai_contributor("openai/gpt-4o", "r" * 32))
    agent_trace.write_trace_record(run_dir, agent_trace.build_trace_record(run_dir, state, run_id="r" * 32), "r" * 32)
    pushed = {}
    for root, _dirs, names in os.walk(run_dir):
        for name in names:
            with open(os.path.join(root, name), encoding="utf-8") as fh:
                pushed[os.path.relpath(os.path.join(root, name), run_dir).replace(os.sep, "/")] = fh.read()
    return github.create_repo("library", files={"README.md": "# Library\n", **pushed})


def _assert_the_repos_records_were_kept(github, repo, tmp_path, generated: str):
    """Both records listed, and the state crediting the run's file to ai and the deploy's to the generator."""
    from besser.spec_driven_agent.state import agent_trace

    files = github.files(repo)
    records = sorted(path for path in files if path.startswith(".agent-trace/") and path != ".agent-trace/index.json")
    assert len(records) == 2
    index = json.loads(files[".agent-trace/index.json"][1])
    assert sorted(entry["file"] for entry in index) == records
    (tmp_path / "check").mkdir()
    (tmp_path / "check" / ".besser_attribution.json").write_bytes(files[".besser_attribution.json"][1])
    state = agent_trace.AttributionState.load(str(tmp_path / "check"))
    assert {state.contributors[i]["kind"] for i in state.files["src/app.py"][1]} == {"ai"}
    assert {state.contributors[i]["kind"] for i in state.files[generated][1]} == {"generator"}


def test_a_deploy_to_a_repo_a_run_was_pushed_to_keeps_the_repos_records(github, monkeypatch, tmp_path):
    """Review of 57034ea9e: a deploy to a reused repo wrote a state and an index built from its own files
    only; the push kept the run's src/app.py and its record, but the state lost the file and the index
    listed one record of two."""
    from types import SimpleNamespace

    class _Generator:
        def __init__(self, agent_model, output_dir, **_kwargs):
            self.output_dir = output_dir

        def generate(self):
            _write(self.output_dir, "agent.py", "# agent\n")

    monkeypatch.setattr(github_deploy_api, "get_generator_info",
                        lambda _name: SimpleNamespace(generator_class=_Generator))
    repo = _repo_with_a_run_record(github, tmp_path)
    agent = {"id": "ag1", "title": "Helper", "model": {
        "version": "4.0.0", "type": "AgentDiagram", "edges": [], "components": {},
        "nodes": [{"id": "s1", "type": "AgentState", "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
                   "data": {"name": "Greet", "initial": True, "bodies": [], "fallbackBodies": []}}],
    }}
    r = _call("POST", "/besser_api/github/deploy-webapp", headers=SESSION, json={
        "name": "Helper", "diagrams": {"AgentDiagram": [agent]}, "currentDiagramIndices": {"AgentDiagram": 0},
        "deploy_config": {"target": "agent", "repo_name": "library", "use_existing": True},
    })
    assert r.status_code == 200, r.text
    _assert_the_repos_records_were_kept(github, repo, tmp_path, "agent.py")


def test_a_web_app_deploy_to_a_repo_a_run_was_pushed_to_keeps_the_repos_records(github, monkeypatch, tmp_path):
    """The same review, on the web app path of /deploy-webapp, which has its own copy of the code."""
    from types import SimpleNamespace

    class _Generator:
        def __init__(self, model, gui_model, output_dir, **_kwargs):
            self.output_dir = output_dir

        def generate(self):
            _write(self.output_dir, "backend/main.py", "# backend\n")
            _write(self.output_dir, "frontend/package.json", "{}\n")

    monkeypatch.setattr(github_deploy_api, "get_generator_info",
                        lambda _name: SimpleNamespace(generator_class=_Generator))
    monkeypatch.setattr(github_deploy_api, "process_gui_diagram", lambda *_args: SimpleNamespace(modules=[]))
    monkeypatch.setattr(github_deploy_api, "has_agent_components", lambda _gui: False)
    repo = _repo_with_a_run_record(github, tmp_path)
    r = _call("POST", "/besser_api/github/deploy-webapp", headers=SESSION, json={
        "name": "Library",
        "diagrams": {"ClassDiagram": [{"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}],
                     "GUINoCodeDiagram": [{"id": "gui1", "title": "GUI", "model": {"pages": []}}]},
        "currentDiagramIndices": {"ClassDiagram": 0, "GUINoCodeDiagram": 0},
        "deploy_config": {"repo_name": "library", "use_existing": True},
    })
    assert r.status_code == 200, r.text
    _assert_the_repos_records_were_kept(github, repo, tmp_path, "backend/main.py")


def _status_error(code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "https://api.github.com/repos/ana/library/contents/.agent-trace")
    return httpx.HTTPStatusError("GitHub error", request=request, response=httpx.Response(code, request=request))


_RECORD_READ_FAILURES = ["listing_500", "listing_unreachable", "record_unreadable"]


def _unreadable_records(monkeypatch, failure: str) -> None:
    """GitHub answers everything but the repo's Agent Trace folder, which fails as ``failure`` says."""
    from besser.spec_driven_agent.state import agent_trace

    list_contents, read_file = GitHubService.get_repository_contents, GitHubService.get_file_content

    async def get_repository_contents(self, owner, repo, path="", branch="main"):
        if path == agent_trace.TRACE_DIRNAME and failure == "listing_500":
            raise _status_error(500)
        if path == agent_trace.TRACE_DIRNAME and failure == "listing_unreachable":
            raise httpx.ConnectError("GitHub is unreachable")
        return await list_contents(self, owner, repo, path, branch)

    async def get_file_content(self, owner, repo, path, branch="main", ref=None):
        if path.startswith(f"{agent_trace.TRACE_DIRNAME}/") and failure == "record_unreadable":
            raise httpx.ReadTimeout("GitHub did not answer")
        return await read_file(self, owner, repo, path, branch, ref)

    monkeypatch.setattr(GitHubService, "get_repository_contents", get_repository_contents)
    monkeypatch.setattr(GitHubService, "get_file_content", get_file_content)


@pytest.mark.parametrize("failure", _RECORD_READ_FAILURES)
def test_a_deploy_that_cannot_read_the_repos_records_leaves_them_as_they_are(failure, github, monkeypatch,
                                                                            tmp_path, caplog):
    """Review of #858: when GitHub could not be read, the deploy wrote a state and an index built from
    its own files alone, and the push replaced the repo's: the run's src/app.py lost its author and the
    index lost the run's record. Now the deploy goes through and the repo's records stay as they were."""
    from types import SimpleNamespace

    class _Generator:
        def __init__(self, agent_model, output_dir, **_kwargs):
            self.output_dir = output_dir

        def generate(self):
            _write(self.output_dir, "agent.py", "# agent\n")

    monkeypatch.setattr(github_deploy_api, "get_generator_info",
                        lambda _name: SimpleNamespace(generator_class=_Generator))
    repo = _repo_with_a_run_record(github, tmp_path)
    before = {path: content for path, content in github.files(repo).items()
              if path.startswith(".agent-trace/") or path == ".besser_attribution.json"}
    _unreadable_records(monkeypatch, failure)
    agent = {"id": "ag1", "title": "Helper", "model": {
        "version": "4.0.0", "type": "AgentDiagram", "edges": [], "components": {},
        "nodes": [{"id": "s1", "type": "AgentState", "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
                   "data": {"name": "Greet", "initial": True, "bodies": [], "fallbackBodies": []}}],
    }}
    with caplog.at_level("WARNING"):
        r = _call("POST", "/besser_api/github/deploy-webapp", headers=SESSION, json={
            "name": "Helper", "diagrams": {"AgentDiagram": [agent]}, "currentDiagramIndices": {"AgentDiagram": 0},
            "deploy_config": {"target": "agent", "repo_name": "library", "use_existing": True},
        })

    assert r.status_code == 200, r.text
    after = github.files(repo)
    assert "agent.py" in after
    assert {path: content for path, content in after.items()
            if path.startswith(".agent-trace/") or path == ".besser_attribution.json"} == before
    assert "library" in caplog.text


@pytest.mark.parametrize("failure", _RECORD_READ_FAILURES)
def test_records_that_cannot_be_read_are_reported_and_not_copied(failure, github, monkeypatch, tmp_path, caplog):
    """Not half a folder: on any failure nothing of the repo's is copied, and the caller is told."""
    from besser.spec_driven_agent.state import agent_trace

    _repo_with_a_run_record(github, tmp_path)
    _unreadable_records(monkeypatch, failure)
    workdir = str(tmp_path / "deploy")
    _write(workdir, "backend/main.py", "# backend\n")
    with caplog.at_level("WARNING"):
        read = asyncio.run(repo_model.fetch_attribution_records(
            GitHubService("token"), "ana", "library", "main", workdir))
    assert read is False
    assert not os.path.exists(os.path.join(workdir, agent_trace.ATTRIBUTION_FILENAME))
    assert not os.path.exists(os.path.join(workdir, agent_trace.TRACE_DIRNAME))
    assert "library" in caplog.text


def test_a_repo_with_no_records_reads_as_read(github, tmp_path):
    """No .agent-trace folder and no state file is a repo nobody credited yet, not a failed read."""
    github.create_repo("library", files={"README.md": "# Library\n"})
    workdir = str(tmp_path / "deploy")
    os.makedirs(workdir)
    assert asyncio.run(repo_model.fetch_attribution_records(
        GitHubService("token"), "ana", "library", "main", workdir)) is True
    assert os.listdir(workdir) == []


def test_a_repo_with_many_records_is_read_a_few_at_a_time(tmp_path):
    """Review of #858: every record was read at once (asyncio.gather, no cap)."""
    from besser.spec_driven_agent.state import agent_trace

    names = [f"{i:032x}.json" for i in range(20)]
    reading = {"now": 0, "peak": 0}

    class _ManyRecords:
        async def get_repository_contents(self, owner, repo, path, branch="main"):
            return [{"type": "file", "name": name} for name in names]

        async def get_file_content(self, owner, repo, path, branch="main"):
            reading["now"] += 1
            reading["peak"] = max(reading["peak"], reading["now"])
            await asyncio.sleep(0.01)
            reading["now"] -= 1
            return {"content": "{}"}

    workdir = str(tmp_path / "deploy")
    os.makedirs(workdir)
    assert asyncio.run(repo_model.fetch_attribution_records(_ManyRecords(), "ana", "library", "main", workdir))
    assert sorted(os.listdir(os.path.join(workdir, agent_trace.TRACE_DIRNAME))) == sorted(names)
    assert reading["peak"] <= 4


@pytest.mark.parametrize("trailer", ["AI-Tool: /x", "AI-Tool:   /"])
def test_an_ai_tool_trailer_without_a_name_still_imports_the_repo(github, trailer):
    """Review of b2dc50c8c: `AI-Tool: /x` raised IndexError in _external_ai_tool, outside any except,
    so the repo could not be continued from at all."""
    repo, _ = _repo_with_a_pushed_run(github)
    github.commit_files(repo, {"src/app.py": "print('v2')\n"}, f"Fix\n\n{trailer}", author="bob")
    imported = _import("ana", "library")
    base = asyncio.run(current_runtime().registry.get(imported["run_id"]))
    with open(os.path.join(base.temp_dir, ".besser_recipe.json"), encoding="utf-8") as fh:
        [fix] = json.load(fh)["commits_since_run"]
    assert fix["contributor"] == {"kind": "human", "login": "bob"}


def test_a_push_whose_model_changed_only_its_export_date_makes_no_commit(github, tmp_path):
    """pockindle@944d46f is a commit whose one change is buml/diagrams.json's exportedAt line: an
    iteration with no work in it."""
    repo, base = _model_repo(github)
    workdir = tmp_path / "push"
    workdir.mkdir()
    for path, content in repo_model.model_files({**_envelope(), "exportedAt": "2026-11-26T14:04:47.803Z"}).items():
        target = workdir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    result = asyncio.run(GitHubService(github.token).push_directory_to_repo(
        owner=repo.owner, repo_name=repo.name, directory_path=str(workdir), commit_message="re-push",
        preserve_existing_files=True, base_commit_sha=base))

    assert result["uploaded_files"] == []
    assert github.ref(repo, "main") == base


def test_a_push_whose_model_changed_only_its_editor_version_makes_no_commit(github, tmp_path):
    """Review of #858: the editor stamps `editorVersion` on every export (projectExportUtils.ts
    versionMetadata), so an editor upgrade alone made a commit with no work in it."""
    repo, base = _model_repo(github)
    workdir = tmp_path / "push"
    workdir.mkdir()
    for path, content in repo_model.model_files({**_envelope(), "editorVersion": "4.2.0"}).items():
        target = workdir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    result = asyncio.run(GitHubService(github.token).push_directory_to_repo(
        owner=repo.owner, repo_name=repo.name, directory_path=str(workdir), commit_message="re-push",
        preserve_existing_files=True, base_commit_sha=base))

    assert result["uploaded_files"] == []
    assert github.ref(repo, "main") == base


def test_a_push_whose_model_check_github_does_not_answer_still_commits(github, monkeypatch, tmp_path):
    """Review of #858: the export-stamp check reads the repo's model with no error handling, so one 5xx
    on that extra read aborted every push that changed the model. The model now counts as changed."""
    repo, base = _model_repo(github)
    workdir = tmp_path / "push"
    workdir.mkdir()
    for path, content in repo_model.model_files(_envelope(_with_class(CLASS_DIAGRAM_MODEL, "Loan"))).items():
        target = workdir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    read_file = GitHubService.get_file_content

    async def get_file_content(self, owner, repo_name, path, branch="main", ref=None):
        if path == repo_model.MODEL_FILE and ref == base:
            raise _status_error(502)
        return await read_file(self, owner, repo_name, path, branch, ref)

    monkeypatch.setattr(GitHubService, "get_file_content", get_file_content)
    result = asyncio.run(GitHubService(github.token).push_directory_to_repo(
        owner=repo.owner, repo_name=repo.name, directory_path=str(workdir), commit_message="add Loan",
        preserve_existing_files=True, base_commit_sha=base))

    assert repo_model.MODEL_FILE in result["uploaded_files"]
    assert github.ref(repo, "main") != base


@pytest.mark.parametrize("held, pushed, stored", [
    # `*.bat text eol=crlf`: the repository holds LF, the archive a run starts from has CRLF.
    ("echo 1\necho 2\n", b"echo 1\r\necho two\r\n", "echo 1\necho two\n"),
    ("echo 1\r\necho 2\r\n", b"echo 1\r\necho two\r\n", "echo 1\r\necho two\r\n"),
    # Only the line endings differ: no change to commit.
    ("echo 1\necho 2\n", b"echo 1\r\necho 2\r\n", None),
])
def test_a_push_stores_a_text_file_with_the_line_endings_the_repo_holds(github, tmp_path, held, pushed, stored):
    repo, _ = _model_repo(github)
    base = github.commit_files(repo, {"run.bat": held}, "Add run.bat", author="ana")
    folder = tmp_path / "app"
    folder.mkdir()
    (folder / "run.bat").write_bytes(pushed)
    (folder / "new.bat").write_bytes(b"echo new\r\n")

    result = asyncio.run(GitHubService(github.token).push_directory_to_repo(
        owner=repo.owner, repo_name=repo.name, directory_path=str(folder), commit_message="edit",
        preserve_existing_files=True, base_commit_sha=base))

    assert result["uploaded_files"] == (["new.bat"] if stored is None else ["new.bat", "run.bat"])
    assert github.files(repo)["run.bat"][1] == (held if stored is None else stored).encode()


@pytest.mark.parametrize("received, pushed, stored", [
    # The run got the file with LF and converted it: the new line endings are its change.
    (b"echo 1\necho 2\n", b"echo 1\r\necho 2\r\n", b"echo 1\r\necho 2\r\n"),
    (b"echo 1\necho 2\n", b"echo 1\r\necho two\r\n", b"echo 1\r\necho two\r\n"),
    # `*.bat text eol=crlf`: the archive converted it, not the run.
    (b"echo 1\r\necho 2\r\n", b"echo 1\r\necho two\r\n", b"echo 1\necho two\n"),
])
def test_a_push_keeps_the_line_endings_a_run_converted_a_file_to(github, tmp_path, received, pushed, stored):
    repo, _ = _model_repo(github)
    base = github.commit_files(repo, {"run.bat": "echo 1\necho 2\n"}, "Add run.bat", author="ana")
    folder = tmp_path / "app"
    folder.mkdir()
    (folder / "run.bat").write_bytes(pushed)

    result = asyncio.run(GitHubService(github.token).push_directory_to_repo(
        owner=repo.owner, repo_name=repo.name, directory_path=str(folder), commit_message="edit",
        preserve_existing_files=True, base_commit_sha=base, base_hashes={"run.bat": content_hash(received)}))

    assert result["uploaded_files"] == ["run.bat"]
    assert github.files(repo)["run.bat"][1] == stored


# ---------------------------------------------------------------------
# A repository renamed on GitHub, and names a URL has to escape
# ---------------------------------------------------------------------


@pytest.mark.parametrize("path", ["sync-status", "project/load", "repo-summary", "model-history", "branches"])
def test_a_renamed_repo_is_still_read_under_its_old_name(github, path):
    """GitHub redirects the old name; the backend did not follow and answered 502 "Moved Permanently"."""
    repo, _base = _model_repo(github)
    github.rename_repo(repo, "city-library", owner="acme")

    r = _call("GET", f"/besser_api/github/{path}", headers=SESSION,
              params={"owner": "ana", "repo": "library", "branch": "main"})

    assert r.status_code == 200, r.text


def test_a_save_under_the_old_name_of_a_repo_reaches_it(github):
    repo, base = _model_repo(github)
    github.rename_repo(repo, "city-library")
    _teammate_saves(github, repo, _with_class(CLASS_DIAGRAM_MODEL, "Member"))

    r = _save(_with_class(CLASS_DIAGRAM_MODEL, "Loan"), base)

    assert r.status_code == 200, r.text
    assert _saved_classes(github, repo) == {"Author", "Book", "Member", "Loan"}


def test_a_branch_moving_during_a_save_under_the_old_name_is_still_retried(github):
    """The refused ref update comes from the redirect's URL, not from the one the backend asked."""
    repo, base = _model_repo(github)
    github.rename_repo(repo, "city-library")
    raced = []

    def someone_pushes(_repo, branch):
        if not raced:
            raced.append(github.commit_files(repo, {"notes.md": "hi"}, "notes", branch=branch, author="ben"))

    github.before_ref_update = someone_pushes
    r = _save(_with_class(CLASS_DIAGRAM_MODEL, "Loan"), base)

    assert r.status_code == 200 and raced, r.text
    assert "notes.md" in github.files(repo) and "Loan" in _saved_classes(github, repo)


@pytest.mark.parametrize("branch", ["fix/#12-loans", "50%off", "a%2Fb"])
def test_a_branch_name_a_url_must_escape_loads_syncs_and_saves(github, branch):
    """Everything after a ``#`` was dropped as a URL fragment: 404 "No BESSER model" on load,
    409 "Reference does not exist" on save."""
    repo, base = _model_repo(github)
    github.set_ref(repo, branch, base)
    where = {"owner": "ana", "repo": "library", "branch": branch}

    loaded = _call("GET", "/besser_api/github/project/load", headers=SESSION, params=where)
    synced = _call("GET", "/besser_api/github/sync-status", headers=SESSION, params=where)
    envelope = _envelope(_with_class(CLASS_DIAGRAM_MODEL, "Loan"))
    saved = _call("POST", "/besser_api/github/project/save", headers=SESSION, json={
        **where, "commit_message": "Add Loan", "project_data": envelope["project"],
        "project_export": envelope, "base_commit_sha": base})

    assert loaded.status_code == 200, loaded.text
    assert synced.status_code == 200, synced.text
    assert saved.status_code == 200, saved.text
    assert github.ref(repo, branch) == saved.json()["commit_sha"] != base
    assert github.ref(repo, "main") == base


def test_a_folder_name_with_a_hash_is_listed(github):
    """The contents URLs had the same fault: the folder ``C#`` listed what is in ``C``."""
    github.create_repo("code", files={"C#/app.cs": "class App {}", "C/app.c": "int main;"})
    service = github_deploy_api.create_github_service(github.token)

    listed = asyncio.run(service.get_repository_contents("ana", "code", "C#"))
    content = asyncio.run(service.get_file_content("ana", "code", "C#/app.cs"))

    assert [item["path"] for item in listed] == ["C#/app.cs"]
    assert content["content"] == "class App {}"


def test_a_run_is_pushed_to_an_existing_repo_under_its_exact_name(github):
    """``shop.app`` was sanitized to ``shopapp``: 404 "repo_missing" for a repository that is there."""
    repo = github.create_repo("shop.app", files={"src/app.py": "print('v1')\n"})
    imported = _import("ana", "shop.app")
    run_id = _modify_run(imported["run_id"], lambda workdir: _write(workdir, "src/app.py", "print('v2')\n"))

    r = _push(run_id, "shop.app", base_commit_sha=imported["commit_sha"])

    assert r.status_code == 200, r.text
    assert github.files(repo)["src/app.py"][1] == b"print('v2')\n"


# ---------------------------------------------------------------------
# A push does its file work off the event loop
# ---------------------------------------------------------------------


def test_a_push_reads_and_writes_the_tree_off_the_event_loop(github, monkeypatch):
    """Copying, scanning, hashing and converting ran on the event loop: every other request, live run
    streams included, waited while one user saved a large app."""
    repo = github.create_repo("shop", files={"src/app.py": "print('v1')\n", ".gitignore": "*.log\n"})
    imported = _import("ana", "shop")

    def edit(workdir):
        _write(workdir, "src/app.py", "print('v2')\n")
        _write(workdir, "debug.log", "x\n")

    run_id = _modify_run(imported["run_id"], edit)
    # Someone added a class since, so the model is merged as data and the merged repo imported.
    _teammate_saves(github, repo, _with_class(CLASS_DIAGRAM_MODEL, "Member"))
    on_loop = {}

    def watch(owner, name):
        real = getattr(owner, name)

        def watched(*args, **kwargs):
            on_loop[name] = on_loop.get(name, False) or threading.current_thread() is threading.main_thread()
            return real(*args, **kwargs)
        monkeypatch.setattr(owner, name, staticmethod(watched) if isinstance(owner, type) else watched)

    steps = ("copytree_plain", "_gitignored_files", "copy_results", "_remove_too_large", "scrub_secret_files",
             "_set_aside", "_push_writes", "add_readme_block", "_plain_file_hashes")
    for name in steps:
        watch(github_sync, name)
    model_steps = ("write_model_files", "run_model_record", "write_run_model_record", "model_files")
    for name in model_steps:
        watch(repo_model, name)
    watch(GitHubService, "_collect_push_files")
    watch(github_service, "content_hash")

    r = _push(run_id, "shop", base_commit_sha=imported["commit_sha"])

    assert r.status_code == 200, r.text
    assert set(on_loop) == {*steps, *model_steps, "_collect_push_files", "content_hash"}
    assert [name for name, was_on_loop in on_loop.items() if was_on_loop] == []


def test_a_cancelled_push_waits_for_its_thread_then_removes_its_directory(github, monkeypatch):
    """Guards ``_in_thread``; no earlier version failed here. A thread cannot be stopped: with a plain
    ``asyncio.to_thread`` a directory removed under it would be written again and stay."""
    github.create_repo("shop", files={"src/app.py": "print('v1')\n"})
    imported = _import("ana", "shop")
    entry = asyncio.run(current_runtime().registry.get(imported["run_id"]))
    request = PushSmartToGitHubRequest(run_id=imported["run_id"], projectExport=_envelope(),
                                       deploy_config={"repo_name": "shop", "use_existing": True})
    started, release, used = threading.Event(), threading.Event(), []

    def slow_copy(_source, workdir, *_args, **_kwargs):
        started.set()
        release.wait(5)
        _write(workdir, "late/file.txt", "x")
        used.append(workdir)

    monkeypatch.setattr(github_sync, "copytree_plain", slow_copy)

    async def scenario():
        task = asyncio.create_task(github_sync.push_run_to_github(
            entry, request, github.token, "shop", current_runtime().registry))
        await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done()  # still waiting for the thread
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert used and not os.path.exists(used[0])
