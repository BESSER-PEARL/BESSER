"""``besser push`` against a fake GitHub backed by real git repositories: no request leaves the test."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import httpx
import pytest

from besser.cli.main import main
from tests.cli.conftest import LIBRARY_MODEL, LIBRARY_MODEL_WITH_ISBN

pytest.importorskip("pygit2", reason='push needs pip install "besser[github]"')
pytest.importorskip("fastapi", reason='push needs pip install "besser[github]"')

from tests.utilities.web_modeling_editor.backend.fake_github import FakeGitHub, use_fake_github  # noqa: E402

# A name in the token's shape would be found by the secret scan of a commit of this file.
TOKEN = "fake-token-of-the-tests"
OPENAI_KEY = "sk-" + "a1B2c3D4e5F6g7H8i9J0" * 2
CONFIG = 'model = "library.py"\n\n[output.code]\ngenerator = "python"\ndir = "app"\n'


@pytest.fixture
def github(tmp_path, tmp_path_factory, monkeypatch):
    """The fake account ``ana``, a project folder as working directory, and no way to the real GitHub."""
    fake = FakeGitHub(login="ana", token=TOKEN, root=str(tmp_path_factory.mktemp("github")))

    class NoNetwork(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            raise AssertionError(f"a request left the test: {request.url}")

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", NoNetwork)
    use_fake_github(monkeypatch, fake)
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.setattr("besser.cli.push_command.shutil.which", lambda name: None)
    monkeypatch.chdir(tmp_path)
    return fake


@pytest.fixture
def project(github, tmp_path):
    """A project: a model, its besser.toml and the code of one output."""
    (tmp_path / "library.py").write_text(LIBRARY_MODEL, encoding="utf-8")
    (tmp_path / "besser.toml").write_text(CONFIG, encoding="utf-8")
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "main.py").write_text("print('library')\nprint('books')\nprint('end')\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def push(capsys):
    """Run ``besser push ... --json`` and check that the token is in nothing it prints."""
    def run(*arguments, command="push"):
        status = main([command, *arguments, "--json"])
        printed = capsys.readouterr()
        assert TOKEN not in printed.out + printed.err
        assert OPENAI_KEY not in printed.out + printed.err
        assert "Traceback" not in printed.err
        result = json.loads(printed.out)
        assert result["exit_code"] == status
        return SimpleNamespace(status=status, stderr=printed.err, error=" ".join(result["errors"]),
                               warnings=" ".join(result["warnings"]), json=result)
    return run


def texts(github, repo, ref=None):
    return {path: content.decode() for path, (_mode, content) in github.files(repo, ref).items()}


def last_message(github, repo, ref="main"):
    return github.out(repo, "log", "-1", "--format=%B", ref)


# ── a new repository ────────────────────────────────────────────────────────


def test_create_makes_a_private_repository_the_editor_opens(github, project, push):
    result = push("ana/shop", "--create")

    assert result.status == 0, result.error
    repo = github.repos["ana/shop"]
    assert repo.private and repo.topics == ["besser"]
    files = texts(github, repo)
    assert {"library.py", "besser.toml", "app/main.py", "README.md", "buml/diagrams.json", "buml/domain_model.py",
            ".besser/project.json"} == set(files)
    assert set(result.json["sent"]) == set(files)
    assert result.json["url"] == "https://github.com/ana/shop"
    assert "Sending 7 files to ana/shop (new, private), its default branch" in result.stderr
    assert "BESSER-Origin: cli" in last_message(github, repo)
    # The block of the README links the model, and names no record a push of the CLI does not send.
    assert "?buml=https://github.com/ana/shop/blob/main/buml/domain_model.py" in files["README.md"]
    assert ".besser_recipe.json" not in files["README.md"] and "No description" not in files["README.md"]

    # What the editor's "Continue from GitHub" reads is the model.
    from besser.utilities.web_modeling_editor.backend.services.deployment import repo_model
    saved = json.loads(files["buml/diagrams.json"])
    assert repo_model.is_besser_project(saved)
    (project / "saved.json").write_text(files["buml/diagrams.json"], encoding="utf-8")
    assert push("saved.json", command="validate").status == 0


def test_public_makes_a_public_repository(github, project, push):
    assert push("ana/shop", "--create", "--public").status == 0
    assert github.repos["ana/shop"].private is False


def test_a_new_repository_keeps_the_default_branch_of_the_account(github, project, push, monkeypatch):
    create = github.create_repo
    monkeypatch.setattr(github, "create_repo", lambda name, **options: create(name, default_branch="trunk", **options))
    result = push("ana/shop", "--create")
    assert (result.status, result.json["branch"]) == (0, "trunk"), result.error
    repo = github.repos["ana/shop"]
    assert github.out(repo, "for-each-ref", "--format=%(refname:short)", "refs/heads") == "trunk"
    assert "blob/trunk/buml/domain_model.py" in texts(github, repo)["README.md"]


def test_a_missing_repository_is_an_error_that_names_create(github, project, push):
    result = push("ana/shop")

    assert result.status == 2
    assert "ana/shop: no such repository" in result.error and "--create" in result.error
    assert not github.repos


def test_create_refuses_a_repository_that_exists_and_another_account(github, project, push):
    github.create_repo("shop")

    existing, other = push("ana/shop", "--create"), push("team/shop", "--create")

    assert (existing.status, other.status) == (2, 2)
    assert "already exists: push to it without --create" in existing.error
    assert "which is ana, not team" in other.error
    assert list(github.repos) == ["ana/shop"]


def test_a_push_that_fails_after_create_says_the_repository_is_there(github, project, push, monkeypatch):
    from besser.utilities.web_modeling_editor.backend.services.deployment.github_service import GitHubService

    async def fails(*args, **kwargs):
        raise httpx.ConnectError("connection reset")

    monkeypatch.setattr(GitHubService, "push_directory_to_repo", fails)
    result = push("ana/shop", "--create")

    assert result.status == 1
    assert "GitHub cannot be reached: connection reset" in result.error
    assert "ana/shop was created: push to it again without --create" in result.error
    monkeypatch.undo()


def test_an_empty_repository_gets_its_first_commit(github, project, push):
    repo = github.create_repo("shop")

    result = push("ana/shop")

    assert result.status == 0, result.error
    assert "app/main.py" in texts(github, repo) and "README.md" in texts(github, repo)


# ── the arguments and the token ─────────────────────────────────────────────


@pytest.mark.parametrize("arguments, message", [
    (["shop"], "name it as OWNER/REPO"),
    (["https://github.com/ana/shop"], "name it as OWNER/REPO"),
    (["ana/.."], "name it as OWNER/REPO"),
    (["ana/shop", "--public"], "--public goes with --create"),
    (["ana/shop", "--create", "--pull-request"], "cannot be combined"),
    (["ana/shop", "--branch", "a..b"], "not a branch name"),
    (["ana/shop", "--branch", "a?b#c"], "not a branch name"),
    (["ana/shop", "--message", " "], "--message is empty"),
    (["ana/shop", "missing"], "missing: no such folder"),
])
def test_wrong_arguments_exit_2(github, project, push, arguments, message):
    result = push(*arguments)
    assert result.status == 2 and message in result.error


def test_without_a_folder_or_a_besser_toml_it_asks_for_the_folder(github, push):
    result = push("ana/shop")
    assert result.status == 2 and "besser push OWNER/REPO DIR" in result.error


def test_without_a_token_it_says_how_to_give_one(github, project, push, monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN")
    result = push("ana/shop", "--create")
    assert result.status == 2
    assert "GITHUB_TOKEN" in result.error and "gh auth login" in result.error


def test_the_token_of_gh_is_used(github, project, push, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", " ")
    monkeypatch.setattr("besser.cli.push_command.shutil.which", lambda name: "/fake/gh")
    real_run, calls = subprocess.run, []

    def run_gh(command, **kwargs):
        if command[0] != "/fake/gh":
            return real_run(command, **kwargs)
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=TOKEN + "\n", stderr="")

    monkeypatch.setattr(subprocess, "run", run_gh)

    assert push("ana/shop", "--create").status == 0
    assert calls == [["/fake/gh", "auth", "token", "--hostname", "github.com"]]


def test_a_refused_or_malformed_token_is_reported_without_it(github, project, push, monkeypatch):
    github.token = "another"
    refused = push("ana/shop")
    assert refused.status == 1 and "does not accept the token" in refused.error

    monkeypatch.setenv("GITHUB_TOKEN", f"{TOKEN}\nsecond line")
    malformed = push("ana/shop", "--verbose")
    assert malformed.status == 2 and "the token of GITHUB_TOKEN is not one" in malformed.error


def test_a_repository_the_token_cannot_write_to(github, project, push):
    github.create_repo("shop", owner="team", files={"notes.md": "ours\n"}, can_push=False)
    result = push("team/shop")
    assert result.status == 1
    assert "(403): Permission denied" in result.error and "must be able to write to team/shop" in result.error


# ── what is sent ────────────────────────────────────────────────────────────


def test_dry_run_lists_the_files_and_asks_github_nothing(github, project, push, monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_TOKEN")

    def no_client(*args, **kwargs):
        raise AssertionError("a dry run made a GitHub client")

    monkeypatch.setattr(httpx, "AsyncClient", no_client)
    before = sorted(project.rglob("*"))
    result = push("ana/shop", "--create", "--dry-run")

    assert result.status == 0, result.error
    assert result.json["would_send"] == [".besser/project.json", "README.md", "app/main.py", "besser.toml",
                                         "buml/diagrams.json", "buml/domain_model.py", "library.py"]
    assert not github.repos and sorted(project.rglob("*")) == before
    assert main(["push", "ana/shop", "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "dry run: would send 6 files to ana/shop, its default branch:" in printed and "  app/main.py" in printed


def test_secrets_and_junk_are_left_out(github, project, push):
    app = project / "app"
    (project / ".gitignore").write_text("private/\n*.pem\n", encoding="utf-8")
    kept = {".gitignore", "app/.env.example", "app/.besser_generated.json", "app/data/kept.csv"}
    left_out = {
        ".env", "app/.env.local", "app/prod.env", "app/shop.db", "app/shop.db-wal", "app/run.log", "app/.DS_Store",
        "app/node_modules/x/index.js", "app/__pycache__/main.pyc", "app/dist/index.js", "env/pyvenv.cfg", "env/bin/python",
        "private/notes.txt", "app/key.pem", ".git/config", "app/.besser_recipe.json",
    }
    for path in kept - {".gitignore"} | left_out:
        (project / path).parent.mkdir(parents=True, exist_ok=True)
        (project / path).write_text("{}\n", encoding="utf-8")
    (project / ".env").write_text(f"OPENAI_API_KEY={OPENAI_KEY}\n", encoding="utf-8")
    (app / "link.txt").symlink_to(project / ".env")

    result = push("ana/shop", "--create")

    assert result.status == 0, result.error
    sent = set(texts(github, github.repos["ana/shop"]))
    assert kept <= sent and not sent & (left_out | {"app/link.txt"})
    reasons = {entry["path"]: entry["reason"] for entry in result.json["skipped"]}
    assert reasons[".env"] == "an environment file"
    assert reasons["env"] == "a Python virtual environment"
    assert reasons["private/notes.txt"] == reasons["app/key.pem"] == "excluded by .gitignore"
    assert reasons["app/link.txt"] == "a link or a special file"
    assert "app/node_modules" in reasons and ".git" not in reasons


def test_the_gitignore_of_the_repository_around_the_folder_counts(github, project, push):
    (project / ".git").mkdir()
    (project / ".gitignore").write_text("*.local\n", encoding="utf-8")
    (project / "app" / "notes.local").write_text("mine\n", encoding="utf-8")
    assert "app/notes.local" not in push("ana/shop", "app", "--dry-run").json["would_send"]
    assert "notes.local" not in push("ana/shop", "app", "--dry-run").json["would_send"]

    # A repository that ignores its generated folder does not make the push of that folder empty.
    (project / ".gitignore").write_text("app/\n", encoding="utf-8")
    assert "main.py" in push("ana/shop", "app", "--dry-run").json["would_send"]


@pytest.mark.parametrize("path, content, where", [
    ("app/client.py", f"# a client\n\nclient = Client('{OPENAI_KEY}')\n", "app/client.py, line 3"),
    ("app/config.yaml", f"nlp:\n  openai:\n    api_key: {OPENAI_KEY}\n", "app/config.yaml: nlp.openai.api_key"),
    ("app/config.yaml", "db:\n  sql: {password: hunter2hunter2}\n", "app/config.yaml: db.sql.password"),
    ("app/config.ini", "[nlp]\nnlp.openai.api_key = hunter2hunter2\n", "app/config.ini: nlp.nlp.openai.api_key"),
])
@pytest.mark.parametrize("dry_run", [False, True])
def test_a_secret_stops_the_push_and_its_value_is_not_printed(github, project, push, path, content, where, dry_run):
    (project / path).write_text(content, encoding="utf-8")

    result = push("ana/shop", "--create", "--verbose", *(["--dry-run"] if dry_run else []))

    assert result.status == 1
    assert "nothing was sent" in result.error and where in result.error
    assert "hunter2" not in json.dumps(result.json) + result.stderr
    assert not github.repos


def test_a_key_in_the_model_stops_the_push(github, project, push):
    assert push("model.json", "--kind", "agent", command="new").status == 0
    document = json.loads((project / "model.json").read_text(encoding="utf-8"))
    document["project"]["diagrams"]["AgentDiagram"][0]["configYaml"] = "nlp:\n  openai:\n    api_key: hunter2hunter2\n"
    (project / "model.json").write_text(json.dumps(document), encoding="utf-8")

    result = push("ana/shop", "app", "--model", "model.json", "--create")

    assert result.status == 1 and not github.repos
    assert "model.json: project.diagrams.AgentDiagram.0.configYaml.nlp.openai.api_key" in result.error
    assert "hunter2" not in result.error


def test_a_generated_agent_is_sent_with_its_placeholders(github, project, push):
    assert push("bot.py", "--kind", "agent", command="new").status == 0
    assert push("agent", "bot.py", "-o", "bot", command="generate").status == 0
    result = push("ana/bot", "bot", "--model", "bot.py", "--create")
    assert result.status == 0, result.error
    assert "config.yaml" in result.json["sent"]
    assert any(path.startswith("buml/agent_model_") for path in result.json["sent"])


def test_a_password_written_as_a_text_is_a_warning(github, project, push):
    (project / "app" / "settings.py").write_text('SECRET_KEY = "django-insecure-abcdefgh"\n', encoding="utf-8")
    result = push("ana/shop", "--dry-run")
    assert result.status == 0 and "is written as a text in app/settings.py" in result.warnings


def test_without_a_model_the_code_is_sent_with_a_warning(github, project, push):
    os.remove(project / "besser.toml")
    result = push("ana/shop", "app", "--create")
    assert result.status == 0
    assert "the web editor cannot open this repository" in result.warnings and "--model" in result.warnings
    assert set(result.json["sent"]) == {"main.py", "README.md"}


def test_the_model_of_an_output_folder_is_the_one_besser_toml_names(github, project, push):
    result = push("ana/shop", "app", "--create")
    assert result.status == 0 and result.warnings == ""
    assert "buml/domain_model.py" in result.json["sent"]


def test_a_model_that_does_not_load_sends_nothing(github, project, push):
    (project / "library.py").write_text("raise ValueError('broken')\n", encoding="utf-8")
    result = push("ana/shop", "--create")
    assert result.status == 2 and "library.py" in result.error and not github.repos


# ── the next pushes ─────────────────────────────────────────────────────────


@pytest.fixture
def pushed(github, project, push):
    result = push("ana/shop", "--create")
    assert result.status == 0, result.error
    return github.repos["ana/shop"]


def test_a_push_with_no_change_makes_no_commit(github, project, push, pushed):
    head = github.ref(pushed, "main")
    for arguments in ((), ("--pull-request",)):
        result = push("ana/shop", *arguments)
        assert (result.status, result.json["status"], result.json["sent"]) == (0, "unchanged", []), result.error
        assert result.json["commit"] == head and result.json["branch"] == "main"
    assert github.ref(pushed, "main") == head and not pushed.pulls
    assert github.out(pushed, "for-each-ref", "--format=%(refname:short)", "refs/heads") == "main"


def test_a_change_is_sent_and_a_deleted_file_is_deleted(github, project, push, pushed):
    (project / "app" / "old.py").write_text("old\n", encoding="utf-8")
    (project / "app" / "local.py").write_text("shared once\n", encoding="utf-8")
    assert push("ana/shop").status == 0
    (project / "app" / "old.py").unlink()
    (project / ".gitignore").write_text("local.py\n", encoding="utf-8")
    (project / "library.py").write_text(LIBRARY_MODEL_WITH_ISBN, encoding="utf-8")

    assert push("ana/shop", "--dry-run").json["would_delete"] == ["app/old.py"]
    result = push("ana/shop", "--message", "Add the ISBN")

    assert result.status == 0, result.error
    assert result.json["removed"] == ["app/old.py"]
    files = texts(github, pushed)
    # Left out now is not deleted: the file is still in DIR. Nor is the README, which DIR never had.
    assert "app/old.py" not in files and "app/local.py" in files and "README.md" in files
    assert "isbn" in files["buml/domain_model.py"] and "isbn" in files["buml/diagrams.json"]
    assert last_message(github, pushed).startswith("Add the ISBN\n")


def test_commits_made_since_are_merged(github, project, push, pushed):
    theirs = github.commit_files(pushed, {"notes.md": "from Ben\n", "app/main.py": "print('Ben')\n"}, "Ben's work")
    (project / "app" / "extra.py").write_text("mine\n", encoding="utf-8")

    result = push("ana/shop")

    assert (result.status, result.json["status"]) == (0, "merged"), result.error
    files = texts(github, pushed)
    assert files["notes.md"] == "from Ben\n" and files["app/main.py"] == "print('Ben')\n"
    assert files["app/extra.py"] == "mine\n"
    assert github.is_ancestor(pushed, theirs, "main")
    assert "they were merged with yours" in result.warnings


def test_a_conflict_leaves_the_branch_alone(github, project, push, pushed):
    theirs = github.commit_files(pushed, {"app/main.py": "print('Ben')\n"}, "Ben's work")
    (project / "app" / "main.py").write_text("print('Ana')\n", encoding="utf-8")

    result = push("ana/shop")

    assert (result.status, result.json["status"]) == (1, "conflict")
    side = result.json["conflict_branch"]
    assert side in result.error and github.ref(pushed, "main") == theirs
    assert texts(github, pushed, side)["app/main.py"] == "print('Ana')\n"


def test_a_repository_that_holds_other_work_is_not_overwritten(github, project, push):
    repo = github.create_repo("shop", files={"app/main.py": "someone's\n", "LICENSE": "MIT\n"})
    head = github.ref(repo, "main")

    refused = push("ana/shop")

    assert refused.status == 1
    assert "app/main.py" in refused.error and "--pull-request" in refused.error
    assert github.ref(repo, "main") == head

    # Files that replace nothing are added, and nothing is deleted.
    (project / "app" / "main.py").rename(project / "app" / "other.py")
    assert push("ana/shop").status == 0
    assert {"app/main.py", "app/other.py", "LICENSE"} <= set(texts(github, repo))
    assert "README.md" not in texts(github, repo)


def test_a_record_of_a_commit_the_branch_no_longer_has_is_not_used(github, project, push, pushed):
    other = github.commit(pushed, github.tree_of(pushed, "main"), [], "History written again")
    github.set_ref(pushed, "main", other)
    github.commit_files(pushed, {"app/main.py": "print('Ben')\n"}, "Ben's work")
    result = push("ana/shop")
    assert result.status == 1 and "app/main.py" in result.error


def test_pull_request(github, project, push, pushed):
    head = github.ref(pushed, "main")
    (project / "app" / "main.py").write_text("print('new')\n", encoding="utf-8")

    result = push("ana/shop", "--pull-request", "--branch", "ana/new-start", "--message", "Start anew\n\nDetails")

    assert (result.status, result.json["status"]) == (0, "pull_request"), result.error
    assert result.json["pull_request"] == "https://github.com/ana/shop/pull/1"
    pull, = pushed.pulls
    assert (pull["title"], pull["head"]["ref"], pull["base"]["ref"]) == ("Start anew", "ana/new-start", "main")
    assert "`app/main.py`" in pull["body"] and "command line" in pull["body"]
    assert github.ref(pushed, "main") == head

    again = push("ana/shop", "--pull-request", "--branch", "ana/new-start")
    assert again.status == 2 and "is already one" in again.error


def test_a_pull_request_can_replace_other_work_and_the_next_push_starts_from_it(github, project, push):
    repo = github.create_repo("shop", files={"app/main.py": "someone's\n"})
    assert push("ana/shop", "--pull-request").json["status"] == "pull_request"
    github.merge_pull(repo, 1)
    (project / "app" / "main.py").write_text("print('later')\n", encoding="utf-8")
    result = push("ana/shop")
    assert result.status == 0, result.error
    assert texts(github, repo)["app/main.py"] == "print('later')\n"


def test_a_new_branch_starts_from_the_default_one(github, project, push, pushed):
    (project / "app" / "main.py").write_text("print('new')\n", encoding="utf-8")
    result = push("ana/shop", "--branch", "next")
    assert result.status == 0, result.error
    assert github.is_ancestor(pushed, "main", "next")
    assert texts(github, pushed, "next")["app/main.py"] == "print('new')\n"
    assert "'new'" not in texts(github, pushed)["app/main.py"]


# ── Render ──────────────────────────────────────────────────────────────────


@pytest.fixture
def backend(project, push):
    assert push("backend", "library.py", "-o", "api", command="generate").status == 0
    return project


def test_render_adds_the_blueprint_and_prints_the_link(github, backend, push):
    result = push("ana/shop", "api", "--model", "library.py", "--create", "--render")

    assert result.status == 0, result.error
    assert result.json["render_url"] == "https://render.com/deploy?repo=https://github.com/ana/shop"
    repo = github.repos["ana/shop"]
    blueprint = texts(github, repo)["render.yaml"]
    assert "uvicorn main_api:app" in blueprint and not (backend / "api" / "render.yaml").exists()

    # A later push keeps the file, with --render the same services, and without it says nothing of Render.
    (backend / "api" / "extra.py").write_text("x = 1\n", encoding="utf-8")
    for arguments in ((), ("--render",)):
        again = push("ana/shop", "api", "--model", "library.py", *arguments)
        assert again.status == 0 and "render.yaml" not in again.json["sent"] + again.json["removed"]
        assert ("render_url" in again.json) == bool(arguments)
        assert texts(github, repo)["render.yaml"] == blueprint


def test_render_does_not_replace_a_blueprint_of_the_repository(github, backend, push):
    repo = github.create_repo("shop", files={"render.yaml": "services: []\n"})
    result = push("ana/shop", "api", "--render")
    assert result.status == 2 and "a render.yaml that BESSER did not write" in result.error
    assert texts(github, repo) == {"render.yaml": "services: []\n"}


def test_render_names_what_it_supports(github, project, push):
    result = push("ana/shop", "--create", "--render")
    assert result.status == 2 and not github.repos
    assert "no FastAPI backend" in result.error and "--render supports the output of the 'backend'" in result.error


def test_render_refuses_a_folder_name_a_shell_would_read(github, backend, push):
    (backend / "api").rename(backend / "a$(id)")
    result = push("ana/shop", "--dry-run", "--render")
    assert result.status == 2 and "rename the folder" in result.error


def test_render_deploys_an_agent_pushed_as_its_own_repository(github, project, push):
    assert push("bot.py", "--kind", "agent", command="new").status == 0
    assert push("agent", "bot.py", "-o", "bot", command="generate").status == 0
    result = push("ana/bot", "bot", "--model", "bot.py", "--create", "--render")
    assert result.status == 0, result.error
    blueprint = texts(github, github.repos["ana/bot"])["render.yaml"]
    assert push("ana/bot", "bot", "--model", "bot.py", "--render").json["status"] == "unchanged"
    assert "-chatbot-" in blueprint and 'python -u "LibraryAgent.py"' in blueprint


# ── the command among the others ────────────────────────────────────────────


def test_the_result_is_what_the_schema_says(github, project, push):
    from besser.cli.schema import COMMAND_KEYS

    common = {"ok", "command", "exit_code", "errors", "warnings", "notes", "files"}
    for arguments in (("--dry-run",), ("--create",), ("--pull-request",)):
        assert set(push("ana/shop", *arguments).json) <= common | set(COMMAND_KEYS["push"])


def test_a_missing_package_names_the_extra(github, project, push, monkeypatch):
    name = "besser.utilities.web_modeling_editor.backend.services.deployment.gitignore"
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delattr("besser.utilities.web_modeling_editor.backend.services.deployment.gitignore", raising=False)
    monkeypatch.setitem(sys.modules, "pygit2", None)
    result = push("ana/shop", "--dry-run")
    assert result.status == 2 and 'pip install "besser[github]"' in result.error


def test_the_command_line_starts_without_the_editor_backend():
    code = ("import sys; from besser.cli.main import build_parser; build_parser(); "
            "sys.exit(any(name in sys.modules for name in ('asyncio', 'httpx', 'fastapi', "
            "'besser.utilities.web_modeling_editor.backend')))")
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
