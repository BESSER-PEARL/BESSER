"""What a push or a publish sends arrives where the person sees it going, and nothing else does.

A run that started from one branch and was pushed to another merged the whole first branch into the second; a push
to a branch deleted on GitHub went to the default branch; publishing again to a repository whose default branch is
not ``main`` or ``master`` named new services; and generated code was saved with the passwords and tokens of its agent.
"""

import asyncio
import io
import os
import re
import zipfile

import pytest
import yaml

from besser.utilities.web_modeling_editor.backend.services.deployment import repo_model
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven.test_model_assembly import CLASS_DIAGRAM_MODEL
from tests.utilities.web_modeling_editor.backend.test_deploy_live_urls import AGENT_DIAGRAM, _deploy
from tests.utilities.web_modeling_editor.backend.test_github_round_trip import (
    SESSION, _call, _envelope, _modify_run, _push, _saved_classes, _with_class, _write,
)
from tests.utilities.web_modeling_editor.backend.test_github_round_trip import github  # noqa: F401 (fixture)

APP = "".join(f"LINE_{n} = {n}\n" for n in range(20))


def _model_files(model):
    return repo_model.model_files(_envelope(model))


@pytest.fixture
def shop(github):  # noqa: F811
    """``main``, and ``dev`` with a file, an edited file and a class that ``main`` lacks; ``main`` moved on too."""
    repo = github.create_repo("shop", files={"README.md": "# Shop\n", "src/app.py": APP, "src/old.py": "OLD = 1\n",
                                             **_model_files(CLASS_DIAGRAM_MODEL)})
    github.set_ref(repo, "dev", github.ref(repo, "main"))
    dev_model = _with_class(CLASS_DIAGRAM_MODEL, "Draft")
    github.commit_files(repo, {"src/draft.py": "DRAFT = 1\n", "src/app.py": APP.replace("LINE_1 = 1\n", "LINE_1 = 'dev'\n"),
                               **_model_files(dev_model)}, "Not ready for main", branch="dev")
    github.commit_files(repo, {"src/main_only.py": "MAIN = 1\n"}, "Work on main")
    return repo


DEV_MODEL = _with_class(CLASS_DIAGRAM_MODEL, "Draft")
RUN_MODEL = _with_class(DEV_MODEL, "Loan")


def _run_from(branch, edit):
    answer = _call("POST", "/besser_api/spec-driven/import-github-run", headers=SESSION,
                   json={"owner": "ana", "repo": "shop", "branch": branch})
    assert answer.status_code == 200, answer.text
    return _modify_run(answer.json()["run_id"], edit), answer.json()["commit_sha"]


def _edit(workdir):
    _write(workdir, "src/loan.py", "LOAN = 1\n")
    _write(workdir, "src/app.py", APP.replace("LINE_1 = 1\n", "LINE_1 = 'dev'\n").replace("LINE_18 = 18", "LINE_18 = 'run'"))
    os.remove(os.path.join(workdir, "src", "old.py"))


def _branches(github, repo):  # noqa: F811
    return github.out(repo, "for-each-ref", "--format=%(refname:lstrip=2)", "refs/heads").splitlines()


def _sources(github, repo, ref=None):  # noqa: F811
    return {path: content.decode() for path, (_, content) in github.files(repo, ref).items() if path.startswith("src/")}


ON_MAIN = {"src/app.py": APP.replace("LINE_18 = 18", "LINE_18 = 'run'"), "src/loan.py": "LOAN = 1\n",
           "src/main_only.py": "MAIN = 1\n"}


@pytest.mark.parametrize("model", [DEV_MODEL, RUN_MODEL], ids=["same model", "a new class"])
def test_a_run_from_another_branch_brings_only_its_own_changes(github, shop, model):  # noqa: F811
    run_id, dev = _run_from("dev", _edit)
    before = github.ref(shop, "main")

    answer = _push(run_id, "shop", branch="main", base_commit_sha=dev, projectExport=_envelope(model))

    assert answer.status_code == 200, answer.text
    assert answer.json()["status"] == "merged" and answer.json()["branch"] == "main"
    assert _sources(github, shop) == ON_MAIN
    # One commit on top of main: nothing of dev's history comes along, and no helper branch stays.
    head = github.ref(shop, "main")
    assert github.out(shop, "rev-list", f"{before}..{head}").split() == [head] and answer.json()["commit_sha"] == head
    assert _branches(github, shop) == ["dev", "main"] and github.ref(shop, "dev") == dev
    assert _saved_classes(github, shop) == {"Author", "Book"} | ({"Loan"} if model is RUN_MODEL else set())
    domain = github.files(shop)["buml/domain_model.py"][1].decode()
    assert "Draft" not in domain and ("Loan" in domain) is (model is RUN_MODEL)
    [told] = [warning for warning in answer.json()["warnings"] if "main" in warning]
    assert "only what the run changed" in told


def test_the_same_run_pushed_twice_and_then_to_its_own_branch(github, shop):  # noqa: F811
    run_id, dev = _run_from("dev", _edit)
    assert _push(run_id, "shop", branch="main", projectExport=_envelope(RUN_MODEL)).json()["status"] == "merged"
    head = github.ref(shop, "main")

    again = _push(run_id, "shop", branch="main", projectExport=_envelope(RUN_MODEL))
    own = _push(run_id, "shop", branch="dev", projectExport=_envelope(RUN_MODEL))

    assert again.status_code == 200 and github.ref(shop, "main") == head == again.json()["commit_sha"]
    assert own.json()["status"] == "pushed", own.text
    assert _sources(github, shop, "dev") == {"src/app.py": ON_MAIN["src/app.py"].replace("LINE_1 = 1\n", "LINE_1 = 'dev'\n"),
                                             "src/draft.py": "DRAFT = 1\n", "src/loan.py": "LOAN = 1\n"}


def test_a_pull_request_from_another_branch_shows_only_the_changes_of_the_run(github, shop):  # noqa: F811
    run_id, dev = _run_from("dev", _edit)
    before = github.ref(shop, "main")

    answer = _push(run_id, "shop", branch="main", push_mode="pull_request", projectExport=_envelope(RUN_MODEL))

    assert answer.status_code == 200, answer.text
    assert answer.json()["status"] == "pull_request" and github.ref(shop, "main") == before
    head = answer.json()["pull_request_branch"]
    assert not github.is_ancestor(shop, dev, head) and _sources(github, shop, head) == ON_MAIN
    github.merge_pull(shop, 1)
    assert _sources(github, shop) == ON_MAIN and _saved_classes(github, shop) == {"Author", "Book", "Loan"}


def test_no_pull_request_is_opened_for_what_the_branch_has(github, shop):  # noqa: F811
    """GitHub refuses a pull request without commits."""
    run_id, _ = _run_from("dev", _edit)
    assert _push(run_id, "shop", branch="main", projectExport=_envelope(RUN_MODEL)).json()["status"] == "merged"
    before = github.ref(shop, "main")

    answer = _push(run_id, "shop", branch="main", push_mode="pull_request", projectExport=_envelope(RUN_MODEL))

    assert answer.status_code == 422 and "main already has everything" in answer.json()["detail"]
    assert github.ref(shop, "main") == before and _branches(github, shop) == ["dev", "main"]


@pytest.mark.parametrize("push_mode", ["commit", "pull_request"])
def test_changes_that_do_not_fit_wait_on_a_branch_without_the_other_commits(github, shop, push_mode):  # noqa: F811
    """The run changes the line that dev changed, so main has another text there."""
    run_id, dev = _run_from("dev", lambda workdir: _write(workdir, "src/app.py", APP.replace("LINE_1 = 1", "LINE_1 = 'run'")))
    before = github.ref(shop, "main")

    answer = _push(run_id, "shop", branch="main", push_mode=push_mode, projectExport=_envelope(DEV_MODEL)).json()

    assert github.ref(shop, "main") == before
    waiting = answer["conflict_branch"] or answer["pull_request_branch"]
    assert answer["status"] == ("conflict" if push_mode == "commit" else "pull_request")
    assert _branches(github, shop) == sorted([waiting, "dev", "main"])
    assert not github.is_ancestor(shop, dev, waiting) and "src/draft.py" not in _sources(github, shop, waiting)
    assert "LINE_1 = 'run'" in _sources(github, shop, waiting)["src/app.py"]


def test_generated_code_pushed_beside_the_linked_branch_does_not_bring_that_branch(github, shop):  # noqa: F811
    """The run started from no repository; the editor sends the commit of the project's link, which is on dev."""
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as files:
        files.writestr("src/draft.py", "DRAFT = 1\n")  # as on dev, and main lacks it
        files.writestr("src/loan.py", "LOAN = 1\n")

    answer = _push(_generated("app.zip", archive.getvalue()), "shop", branch="main",
                   base_commit_sha=github.ref(shop, "dev"), projectExport=_envelope(RUN_MODEL))

    assert answer.status_code == 200, answer.text
    assert not github.is_ancestor(shop, "dev", "main")
    assert _sources(github, shop) == {"src/app.py": APP, "src/old.py": "OLD = 1\n", "src/main_only.py": "MAIN = 1\n",
                                      "src/draft.py": "DRAFT = 1\n", "src/loan.py": "LOAN = 1\n"}


@pytest.mark.parametrize("push_mode", ["commit", "pull_request"])
def test_a_push_to_a_branch_that_is_gone_is_refused_by_name(github, shop, push_mode):  # noqa: F811
    run_id, _ = _run_from("dev", _edit)
    github.set_ref(shop, "dev", None)
    before = github.ref(shop, "main")

    answer = _push(run_id, "shop", branch="dev", push_mode=push_mode)

    assert answer.status_code == 422
    assert "dev" in answer.json()["detail"] and "nothing was pushed" in answer.json()["detail"]
    assert github.ref(shop, "main") == before and _branches(github, shop) == ["main"]


@pytest.mark.parametrize("target", ["agent", "webapp"])
@pytest.mark.parametrize("default_branch", ["trunk", "main"])
def test_publishing_again_keeps_the_names_of_the_services(github, monkeypatch, target, default_branch):  # noqa: F811
    repo = github.create_repo("bot", files={"README.md": "# bot\n"}, default_branch=default_branch)
    first, names = _deploy(github, monkeypatch, "bot", target, use_existing=True)

    again, names_again = _deploy(github, monkeypatch, "bot", target, use_existing=True)

    assert first["is_first_deploy"] is True and again["is_first_deploy"] is False
    assert names_again == names and again["branch"] == repo.default_branch


def test_the_names_survive_a_new_default_branch(github, monkeypatch):  # noqa: F811
    """Published to ``main``; then an older ``trunk`` became the default branch."""
    repo = github.create_repo("bot", files={"README.md": "# bot\n"})
    github.set_ref(repo, "trunk", github.ref(repo, "main"))
    _, names = _deploy(github, monkeypatch, "bot", "webapp", use_existing=True)
    repo.default_branch = "trunk"

    assert _deploy(github, monkeypatch, "bot", "webapp", use_existing=True)[1] == names


SECRETS = {"password": "hunter5-shop", "token": "7123456789:AAHx9Yx9Yx9Yx9Yx9Yx9Yx9Yx9Yx9Yx9", "api_key": "mZ4kQ9tLw2Xr7Vb1Nc8Ds5Fg3Hj6Kp0A"}
CONFIG = f"""nlp:
  language: en
  mistral:
    api_key: {SECRETS['api_key']}
platforms:
  websocket:
    port: 8765
  telegram:
    token: {SECRETS['token']}
db:
  streamlit:
    enabled: True
    host: db.shop.lu
    password: {SECRETS['password']}
"""


def _generated(name, content):
    answer = _call("POST", "/besser_api/spec-driven/import-generated-code", headers=SESSION, files={"file": (name, content)})
    assert answer.status_code == 200, answer.text
    return answer.json()["run_id"]


def _generate_agent(config_yaml):
    """The download of the editor's Generate > Agent."""
    answer = _call("POST", "/besser_api/generate-output", json={
        **AGENT_DIAGRAM, "generator": "agent", "configYaml": config_yaml})
    assert answer.status_code == 200, answer.text
    return re.search(r'filename="?([^";]+)', answer.headers["content-disposition"]).group(1), answer.content


def test_a_generated_agent_is_saved_without_its_passwords_and_the_person_is_told(github):  # noqa: F811
    name, content = _generate_agent(CONFIG)
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        [config] = [path for path in archive.namelist() if path.endswith("config.yaml")]
        assert archive.read(config).decode() == CONFIG  # the download has them

    run_id = _generated(name, content)
    answer = _push(run_id, "bot", use_existing=False)

    assert answer.status_code == 200, answer.text
    files = github.files(github.repos["ana/bot"])
    assert [path for path, (_, text) in files.items() for value in SECRETS.values() if value.encode() in text] == []
    saved = yaml.safe_load(files[config][1])
    assert saved["nlp"] == {"language": "en", "mistral": {"api_key": "[REDACTED]"}}
    assert saved["db"]["streamlit"] == {"enabled": True, "host": "db.shop.lu", "password": "[REDACTED]"}
    [told] = answer.json()["warnings"]
    assert config in told and "not saved to GitHub" in told
    # The stored run is as it was generated.
    entry = asyncio.run(current_runtime().registry.get(run_id))
    with open(os.path.join(entry.temp_dir, config), encoding="utf-8") as stored:
        assert stored.read() == CONFIG


def test_generated_code_without_keys_is_saved_as_it_is(github):  # noqa: F811
    name, content = _generate_agent(CONFIG.replace(SECRETS["api_key"], "YOUR-API-KEY").replace(
        SECRETS["token"], "YOUR-BOT-TOKEN").replace(SECRETS["password"], "YOUR-DB-PASSWORD"))

    answer = _push(_generated(name, content), "bot", use_existing=False)

    files = github.files(github.repos["ana/bot"])
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        assert {path: archive.read(path) for path in archive.namelist() if not path.endswith("/")}.items() <= {
            path: text for path, (_, text) in files.items()}.items()
    assert answer.json()["warnings"] == []


def test_a_run_of_the_agent_keeps_the_passwords_its_own_files_need(github):  # noqa: F811
    """A compose file whose services share a password starts as the agent wrote and checked it."""
    compose = "services:\n  db:\n    environment:\n      POSTGRES_PASSWORD: library_dev\n"
    repo = github.create_repo("shop", files={"README.md": "# Shop\n"})
    run_id, _ = _run_from("main", lambda workdir: _write(workdir, "docker-compose.yml", compose))
    asyncio.run(current_runtime().registry.get(run_id)).packaged = True  # as the runner registers a finished run

    assert _push(run_id, "shop").status_code == 200
    assert github.files(repo)["docker-compose.yml"][1].decode() == compose
