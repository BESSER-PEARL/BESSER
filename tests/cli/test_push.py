"""``besser push`` against a fake GitHub backed by real git repositories: no request leaves the test."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from besser.cli import push_command
from besser.cli.main import main
from tests.cli.conftest import LIBRARY_MODEL, LIBRARY_MODEL_WITH_ISBN

pytest.importorskip("pygit2", reason='push needs pip install "besser[github]"')
pytest.importorskip("fastapi", reason='push needs pip install "besser[github]"')

from besser.utilities.web_modeling_editor.backend.services.converters.layout_adoption import EDITOR_ID  # noqa: E402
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


def test_text_files_are_sent_in_one_request_and_a_binary_one_as_it_is(github, project, push, monkeypatch):
    """One request a file took half a minute for 20 files, and GitHub limits the requests that make content."""
    from besser.utilities.web_modeling_editor.backend.services.deployment.github_service import GitHubService

    alone = []
    create_blob = GitHubService.create_blob

    async def recorded(self, owner, repo_name, content):
        alone.append(content)
        return await create_blob(self, owner, repo_name, content)

    monkeypatch.setattr(GitHubService, "create_blob", recorded)
    exact = {"app/logo.png": b"\x89PNG\x00\xff", "app/crlf.txt": "\ufeffé\r\nb".encode(), "app/latin.txt": b"\xe9\n",
             "app/empty.txt": b""}
    for path, content in exact.items():
        (project / path).write_bytes(content)

    assert push("ana/shop", "--create").status == 0
    assert sorted(alone) == sorted([exact["app/logo.png"], exact["app/latin.txt"]])
    pushed = github.files(github.repos["ana/shop"])
    assert {path: pushed[path][1] for path in exact} == exact
    assert push("ana/shop").json["status"] == "unchanged"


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


def test_an_interrupted_push_says_the_repository_is_there(github, project, push, monkeypatch):
    from besser.utilities.web_modeling_editor.backend.services.deployment.github_service import GitHubService

    async def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(GitHubService, "push_directory_to_repo", interrupted)
    result = push("ana/shop", "--create")
    assert result.status == 1
    assert "interrupted" in result.error and "ana/shop was created" in result.error


def test_a_rate_limit_is_not_blamed_on_the_token(github, project, push, monkeypatch):
    from besser.utilities.web_modeling_editor.backend.services.deployment.github_service import GitHubService

    async def limited(self, *args, **kwargs):
        request = httpx.Request("POST", "https://api.github.com/repos/ana/shop/git/trees")
        response = httpx.Response(403, json={"message": "You have exceeded a secondary rate limit."}, request=request)
        raise httpx.HTTPStatusError("403", request=request, response=response)

    github.create_repo("shop")
    monkeypatch.setattr(GitHubService, "_create_tree", limited)
    result = push("ana/shop")
    assert result.status == 1
    assert "secondary rate limit" in result.error and "token" not in result.error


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


def test_a_new_repository_gets_no_second_readme(project, push):
    """Before: a README.md beside the user's README.rst, which GitHub then no longer shows."""
    (project / "README.rst").write_text("Mine\n====\n", encoding="utf-8")
    sent = push("ana/shop", "--create", "--dry-run").json["would_send"]
    assert "README.rst" in sent and "README.md" not in sent
    # A folder of that name is no README, nor is a picture or a module.
    (project / "README.rst").unlink()
    (project / "readme.png").write_bytes(b"\x89PNG")
    (project / "readme.py").write_text("x = 1\n", encoding="utf-8")
    (project / "readme").mkdir()
    (project / "readme" / "notes.txt").write_text("x\n", encoding="utf-8")
    assert "README.md" in push("ana/shop", "--create", "--dry-run").json["would_send"]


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
    ("app/settings.yaml", "openai_api_key: hunter2hunter2\n", "app/settings.yaml: openai_api_key"),
    ("app/api.yml", "env:\n- name: DB_PASSWORD\n  value: hunter2\n", "app/api.yml: env.0.DB_PASSWORD"),
    ("app/compose.yaml", "db:\n  environment:\n    - DB_PASSWORD=hunter2\n", "app/compose.yaml: db.environment.DB_PASSWORD"),
    ("app/chart.yaml", "{{ if .x }}\npassword: hunter2\n{{ end }}\n", "app/chart.yaml: password"),
    ("app/credentials.json", '{"db": {"dbPassword": "hunter2"}}', "app/credentials.json: db.dbPassword"),
    ("app/tsconfig.json", '{\n  // mine\n  "clientSecret": "hunter2",\n}\n', "app/tsconfig.json: clientSecret"),
    ("app/app.toml", 'token = "hunter2"\n', "app/app.toml: token"),
    ("app/cluster.conf", 'secret_key = "hunter2"\n', "app/cluster.conf: secret_key"),
    ("app/cluster.tf", 'provider "aws" {\n  secret_key = "hunter2"\n}\n', "app/cluster.tf: secret_key"),
    ("app/application.properties", "spring.datasource.password=hunter2\n",
     "app/application.properties: spring.datasource.password"),
])
@pytest.mark.parametrize("dry_run", [False, True])
def test_a_secret_stops_the_push_and_its_value_is_not_printed(github, project, push, path, content, where, dry_run):
    (project / path).write_text(content, encoding="utf-8")

    result = push("ana/shop", "--create", "--verbose", *(["--dry-run"] if dry_run else []))

    assert result.status == 1
    assert "nothing was sent" in result.error and where in result.error
    assert "hunter2" not in json.dumps(result.json) + result.stderr
    assert not github.repos

    assert push("ana/shop", "--create", "--send-anyway", path).status == 0
    assert path in texts(github, github.repos["ana/shop"])


@pytest.mark.parametrize("name, content", [
    ("application.properties", "spring.datasource.username=sa\nspring.datasource.password=\n"),
    ("docker-compose.yml", "db:\n  environment:\n    - POSTGRES_PASSWORD=postgres\n    - DB_PASSWORD=${DB_PASSWORD}\n"),
    ("ci.yml", "permissions:\n  id-token: write\nenv:\n  TOKEN: ${{ secrets.TOKEN }}\n"),
    ("package-lock.json", '{"dependencies": {"registry-auth-token": "3.3.2"}}'),
    ("prices.json", '{"gpt": {"input_cost_per_token": 2e-06, "output_cost_per_token": 0}}'),
    ("cluster.tf", 'provider "x" {\n  token = data.x.auth.token\n  password = "${var.password}"\n}\n'),
    ("locales/es.json", '{"password": "Contraseña"}'),
    ("package.json", '{"max_tokens": "four thousand"}'),
])
def test_a_configuration_without_a_secret_is_sent(github, project, push, name, content):
    """Each was found in the output of a generator or in a generated application."""
    (project / "app" / name).parent.mkdir(exist_ok=True)
    (project / "app" / name).write_text(content, encoding="utf-8")
    result = push("ana/shop", "--create")
    assert result.status == 0, result.error
    assert f"app/{name}" in result.json["sent"]


def test_the_files_tools_keep_credentials_in_are_left_out(github, project, push):
    left_out = [".aws/credentials", ".kube/config", ".netrc", ".npmrc", ".pypirc", ".streamlit/secrets.toml",
                "infra/terraform.tfstate", "infra/terraform.tfstate.backup", "infra/prod.tfvars", "kubeconfig",
                "app/.docker/config.json", ".my.cnf", ".mylogin.cnf", "app/server.p12", "app/server.pfx",
                "android/release.jks", "android/upload.keystore", "Shop.KDBX", "deploy.ppk"]
    for path in [*left_out, "infra/prod.tfvars.example"]:
        (project / path).parent.mkdir(exist_ok=True)
        (project / path).write_text("legacy-peer-deps=true\n", encoding="utf-8")

    result = push("ana/shop", "--dry-run", "--send-anyway", ".npmrc")

    assert result.status == 0, result.error
    assert {".npmrc", "infra/prod.tfvars.example"} == {*left_out, "infra/prod.tfvars.example"} & set(result.json["would_send"])
    reasons = {entry["path"]: entry["reason"] for entry in result.json["skipped"]}
    assert reasons[".netrc"] == reasons[".aws"] == "a file tools keep credentials in"


def test_the_docs_name_every_credential_file_left_out():
    from besser.utilities.secret_redaction import _CREDENTIAL_FILES

    page = (Path(__file__).resolve().parents[2] / "docs/source/cli/push.rst").read_text(encoding="utf-8")
    never_sent = page.partition("What is never sent")[2].partition("A secret in a file")[0]
    assert [name for name in _CREDENTIAL_FILES if f"``{name}``" not in never_sent] == []


def test_the_password_in_a_database_address_counts_unless_only_your_network_knows_the_host(github, project, push):
    compose = project / "app" / "compose.yml"
    for host in ("db", "localhost", "192.168.1.7"):
        compose.write_text(f"url: postgresql://shop:hunter2@{host}/shop\n", encoding="utf-8")
        assert push("ana/shop", "--dry-run").status == 0, host
    compose.write_text("url: postgresql://shop:hunter2@db.shop.eu/shop\n", encoding="utf-8")
    assert "app/compose.yml, line 1: database password" in push("ana/shop", "--dry-run").error


@pytest.mark.parametrize("path, message", [
    (".env", ".env is not sent: an environment file"), ("app/gone.py", ". has no such file"),
    (".aws/credentials", ".aws/credentials is not sent: a file tools keep credentials in"),
])
def test_send_anyway_names_a_file_the_push_would_not_send(github, project, push, path, message):
    (project / ".env").write_text("A=1\n", encoding="utf-8")
    (project / ".aws").mkdir()
    result = push("ana/shop", "--create", "--send-anyway", path)
    assert result.status == 2 and message in result.error and not github.repos


def test_the_import_file_of_open_is_left_out(github, project, push):
    for name in ("library.editor.json", "alone.editor.json", "drawn.puml", "drawn.editor.json"):
        (project / name).write_text("{}", encoding="utf-8")
    result = push("ana/shop", "--dry-run")
    assert result.status == 0, result.error
    assert {"alone.editor.json", "drawn.puml"} <= set(result.json["would_send"])
    reasons = {entry["path"]: entry["reason"] for entry in result.json["skipped"]}
    assert set(reasons) == {"library.editor.json", "drawn.editor.json"}
    assert "which 'besser open' wrote" in reasons["library.editor.json"]


def test_an_object_with_a_password_in_the_model_is_no_secret(github, project, push):
    source = LIBRARY_MODEL + """
from besser.BUML.metamodel.object import AttributeLink, DataValue, Object, ObjectModel

account = Class(name="Account", attributes={Property(name="password", type=StringType)})
library_model.types = library_model.types | {account}
ana = Object("ana", account, [AttributeLink(DataValue(StringType, "sesame-open"), next(iter(account.attributes)))])
objects = ObjectModel("Accounts", {ana})
"""
    (project / "library.py").write_text(source, encoding="utf-8")
    result = push("ana/shop", "--create")
    assert result.status == 0, result.error
    assert "sesame-open" in texts(github, github.repos["ana/shop"])["buml/diagrams.json"]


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


def test_a_password_written_in_source_code_is_a_warning(github, project, push):
    (project / "app" / "settings.py").write_text('SECRET_KEY = "django-insecure-abcdefgh"\n', encoding="utf-8")
    result = push("ana/shop", "--dry-run")
    assert result.status == 0 and "is written as a text in app/settings.py" in result.warnings


def _notebook(code):
    return json.dumps({"cells": [{"cell_type": "code", "source": code.splitlines(keepends=True)}]})


@pytest.mark.parametrize("name, content", [
    ("Dockerfile", "FROM python\nENV DEBUG=1 \\\n    API_KEY=hunter2\n"), ("Dockerfile.prod", "ENV API_KEY hunter2\n"),
    ("api.dockerfile", "ARG DB_PASSWORD='hunter2 x'\n"), ("start.sh", "set -e\nexport DB_PASSWORD=hunter2\n"),
    ("start.sh", 'docker run -e "API_KEY=hunter2" shop\n'), ("start.bat", 'set "DB_PASSWORD=hunter2"\r\n'),
    ("start.ps1", '$env:API_KEY = "hunter2"\n'),
    ("web.config", '<appSettings><add key="DbPassword" value="hunter2"/></appSettings>'),
    ("web.config", '<add name="db" connectionString="Server=db;Pwd=hunter2;"/>'),
    ("settings.xml", "<server><id>shop</id><password>hunter2</password></server>"),
    ("persistence.xml", '<property name="hibernate.connection.password">hunter2</property>'),
    ("study.ipynb", _notebook('import os\nos.environ["OPENAI_API_KEY"] = "hunter2"\n')),
    ("study.ipynb", _notebook("client = Client(api_key='hunter2')\n")), ("study.ipynb", _notebook("%env API_KEY=hunter2")),
])
def test_a_password_in_a_script_an_xml_file_or_a_notebook_is_a_warning(name, content):
    assert push_command._script_credentials(f"app/{name}", content)


@pytest.mark.parametrize("name, content", [
    ("Dockerfile", "ARG API_KEY\nENV API_KEY=\nENV API_KEY=\"\" TOKEN=${TOKEN}\nENV TOKEN $TOKEN\n# ENV API_KEY=hunter2\n"
                   "ENV DB_PASSWORD=changeme\nENV API_KEY your-key-here\n"),
    ("start.sh", 'API_KEY=${API_KEY:-}\nTOKEN=$(gh auth token)\nTOKEN=`x`\nPASSWORD="$1"\nMAX_TOKENS=4000\n'
                 'POSTGRES_PASSWORD=postgres\nif [ "$PASSWORD" = "" ]; then x --token=$TOKEN; fi\n'),
    ("start.bat", "set DB_PASSWORD=%1\r\nset /p PASSWORD=Password: \r\nREM set API_KEY=hunter2\r\n"),
    ("start.ps1", "$env:API_KEY = $key\n$token = Get-Token\n"),
    ("web.config", '<assemblyIdentity name="Json" publicKeyToken="30ad4fe6b2a6aeed"/><add key="ApiKey" value="#{ApiKey}#"/>'),
    ("settings.xml", "<!-- <password>repopwd</password> --><password>${env.PASSWORD}</password><password></password>"),
    ("strings.xml", '<string name="password">Your password</string><string name="enter_password">Type it</string>'),
    ("study.ipynb", _notebook("API_KEY = os.environ['API_KEY']\ntoken = getpass('token: ')\nmax_tokens = '9'\n")),
])
def test_a_script_without_a_password_brings_no_warning(name, content):
    assert push_command._script_credentials(f"app/{name}", content) == []


def test_a_password_in_a_dockerfile_is_a_warning_and_its_value_is_not_printed(github, project, push):
    (project / "app" / "Dockerfile").write_text("FROM python\nENV API_KEY=hunter2\n", encoding="utf-8")
    result = push("ana/shop", "--dry-run")
    assert result.status == 0 and "is written as a text in app/Dockerfile" in result.warnings
    assert "hunter2" not in json.dumps(result.json) + result.stderr


def test_a_secret_in_a_utf_16_file_stops_the_push(github, project, push):
    (project / "app" / "config.yaml").write_text("api_key: hunter2hunter2\n", encoding="utf-16")
    (project / "app" / "notes.txt").write_text(f"the key\nis {OPENAI_KEY}\n", encoding="utf-16")
    result = push("ana/shop", "--create")
    assert result.status == 1 and not github.repos
    assert "app/config.yaml: api_key" in result.error and "app/notes.txt, line 2" in result.error


def test_a_config_yaml_that_python_does_not_build_is_still_checked(github, project, push):
    config = project / "app" / "config.yaml"
    config.write_text("key: !vault abc\nday: 2026-99-99\napi_key: !env '${KEY}'\n", encoding="utf-8")
    assert push("ana/shop", "--dry-run").status == 0
    config.write_text("key: !vault abc\nday: 2026-99-99\napi_key: hunter2hunter2\n", encoding="utf-8")
    assert "app/config.yaml: api_key" in push("ana/shop", "--dry-run").error


@pytest.mark.parametrize("name, content", [
    ("config.yaml", "a: " + "[" * 5000), ("config.yml", "a: [\n"), ("config.ini", "no section\n"),
])
def test_a_config_that_cannot_be_checked_stops_the_push(github, project, push, name, content):
    (project / "app" / name).write_text(content, encoding="utf-8")
    result = push("ana/shop", "--create")
    assert result.status == 2 and not github.repos
    assert f"app/{name} cannot be read as" in result.error and ".gitignore" in result.error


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


def test_a_model_without_a_buml_source_is_sent_without_a_traceback(github, project, push, caplog):
    assert push("graph.py", "--kind", "kg", command="new").status == 0
    result = push("ana/graph", "app", "--model", "graph.py", "--create")
    assert result.status == 0 and "buml/diagrams.json" in result.json["sent"]
    assert not caplog.records  # outside pytest a logged warning goes to standard error, with its traceback


def test_a_read_only_readme_is_sent_with_the_block(github, project, push):
    (project / "README.md").write_text("# Mine\n", encoding="utf-8")
    (project / "README.md").chmod(0o444)
    result = push("ana/shop", "--create")
    assert result.status == 0, result.error
    readme = texts(github, github.repos["ana/shop"])["README.md"]
    assert readme.startswith("# Mine\n") and "besser:begin" in readme
    assert (project / "README.md").read_text(encoding="utf-8") == "# Mine\n"


@pytest.mark.skipif(os.name == "nt" or not os.getuid(), reason="needs a folder this user cannot read")
def test_a_folder_that_cannot_be_read_is_an_error_unless_it_is_excluded(github, project, push):
    closed = project / "pgdata"
    closed.mkdir(mode=0)
    try:
        refused = push("ana/shop", "--dry-run")
        assert refused.status == 2 and "pgdata" in refused.error
        (project / ".gitignore").write_text("pgdata/\n", encoding="utf-8")
        result = push("ana/shop", "--dry-run")
        assert result.status == 0, result.error
        assert result.json["skipped"] == [{"path": "pgdata/", "reason": "excluded by .gitignore"}]
    finally:
        closed.chmod(0o700)


@pytest.mark.skipif(os.name == "nt" or os.stat("/usr").st_uid == os.getuid(), reason="needs a folder of another user")
def test_the_gitignore_of_a_folder_of_another_user_is_read():
    from besser.utilities.web_modeling_editor.backend.services.deployment.gitignore import gitignored
    assert gitignored("/usr", ["bin/env"]) == set()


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
    result = push("ana/shop", "-m", "Add the ISBN")

    assert result.status == 0, result.error
    assert result.json["removed"] == ["app/old.py"]
    files = texts(github, pushed)
    # Left out now is not deleted: the file is still in DIR. Nor is the README, which DIR never had.
    assert "app/old.py" not in files and "app/local.py" in files and "README.md" in files
    assert "isbn" in files["buml/domain_model.py"] and "isbn" in files["buml/diagrams.json"]
    assert last_message(github, pushed).startswith("Add the ISBN\n")


def test_a_model_change_keeps_the_ids_and_the_layout_of_the_repository(github, project, push, pushed):
    """Before: one new attribute gave every element another id, credited them all to the last push, and put a
    diagram arranged in the editor back on the grid."""
    path = "buml/diagrams.json"
    saved = json.loads(texts(github, pushed)[path])

    def nodes(document):
        return {node["data"]["name"]: node for node in document["project"]["diagrams"]["ClassDiagram"][0]["model"]["nodes"]}

    nodes(saved)["Book"]["position"] = {"x": 1234, "y": 567}
    github.commit_files(pushed, {path: json.dumps(saved, indent=2)}, "Arranged in the editor")
    first = push("ana/shop")  # takes that commit as the last one it knows
    assert first.status == 0, first.error
    (project / "library.py").write_text(LIBRARY_MODEL_WITH_ISBN, encoding="utf-8")
    assert push("ana/shop").status == 0

    after = json.loads(texts(github, pushed)[path])
    assert after["project"]["id"] == saved["project"]["id"]
    assert after["project"]["diagrams"]["ClassDiagram"][0]["id"] == saved["project"]["diagrams"]["ClassDiagram"][0]["id"]
    assert {name: node["id"] for name, node in nodes(after).items()} == {
        name: node["id"] for name, node in nodes(saved).items()}
    assert nodes(after)["Book"]["position"] == {"x": 1234, "y": 567}
    rows = {row["name"]: row["id"] for row in nodes(saved)["Book"]["data"]["attributes"]}
    assert rows.items() <= {row["name"]: row["id"] for row in nodes(after)["Book"]["data"]["attributes"]}.items()
    assert "isbn" in {row["name"] for row in nodes(after)["Book"]["data"]["attributes"]}


@pytest.mark.parametrize("kind, diagram, old, new", [
    ("object", "ObjectDiagram", "pages=412", "pages=413"),
    ("nn", "NNDiagram", "rate=0.2", "rate=0.3"),
    ("bpmn", "BPMN", 'name="Ship order"', 'name="Send order"'),
    ("component", "ComponentDiagram", 'name="PaymentGateway"', 'name="PayGateway"'),
    ("uml_deployment", "DeploymentDiagram", 'Artifact(name="web_ui"', 'Artifact(name="web_page"'),
])
def test_a_diagram_arranged_in_the_editor_meanwhile_keeps_its_places(github, project, push, kind, diagram, old, new):
    """Before: only class, state machine and agent diagrams did. The push of any other conflicted with an
    arrangement made in the editor, or was refused from a new copy of the folder."""
    path = "buml/diagrams.json"
    assert push("diagram.py", "--kind", kind, command="new").status == 0
    assert push("ana/shop", "app", "--model", "diagram.py", "--create").status == 0
    repo = github.repos["ana/shop"]
    saved = json.loads(texts(github, repo)[path])

    def places(document):
        nodes = document["project"]["diagrams"][diagram][0]["model"]["nodes"]
        return {node["id"]: node["position"] for node in nodes}

    for place in places(saved).values():
        place["x"] += 1000
    github.commit_files(repo, {path: json.dumps(saved, indent=2)}, "Arranged in the editor")
    text = (project / "diagram.py").read_text(encoding="utf-8")
    assert old in text
    (project / "diagram.py").write_text(text.replace(old, new), encoding="utf-8")

    result = push("ana/shop", "app", "--model", "diagram.py")

    assert (result.status, result.json["status"]) == (0, "merged"), result.error
    files = texts(github, repo)
    assert places(json.loads(files[path])) == places(saved)
    assert new.partition("=")[2].strip('"') in files[path]

    # A new copy of the folder, which has no record of a push, was refused: its diagram was another version.
    (project / "app" / ".besser_github_source.json").unlink()
    again = push("ana/shop", "app", "--model", "diagram.py")
    assert again.status == 0, again.error
    assert places(json.loads(texts(github, repo)[path])) == places(saved)


def test_a_page_edited_in_the_editor_meanwhile_is_merged(github, project, push):
    """Before: any change of the GUI gave the frame of every page another id, a conflict with every page edited."""
    path = "buml/diagrams.json"
    assert push("app.py", "--kind", "gui", command="new").status == 0
    assert push("ana/shop", "app", "--model", "app.py", "--create").status == 0
    repo = github.repos["ana/shop"]
    saved = json.loads(texts(github, repo)[path])

    def pages(document):
        return {page["name"]: page["frames"][0] for page in
                document["project"]["diagrams"]["GUINoCodeDiagram"][0]["model"]["pages"]}

    pages(saved)["Books"]["component"]["style"] = {"color": "red"}
    github.commit_files(repo, {path: json.dumps(saved, indent=2)}, "Coloured in the editor")
    text = (project / "app.py").read_text(encoding="utf-8")
    (project / "app.py").write_text(text.replace('content="Authors"', 'content="Writers"'), encoding="utf-8")

    result = push("ana/shop", "app", "--model", "app.py")

    assert (result.status, result.json["status"]) == (0, "merged"), result.error
    after = pages(json.loads(texts(github, repo)[path]))
    assert after["Books"] == pages(saved)["Books"]
    assert after["Authors"]["id"] == pages(saved)["Authors"]["id"] and "Writers" in json.dumps(after["Authors"])


def test_the_pages_of_an_app_still_name_its_classes_after_a_model_change(github, project, push):
    """A page refers to its class by id, so the ids of both have to move together."""
    (project / "besser.toml").write_text(CONFIG.replace("library.py", "app.py"), encoding="utf-8")
    assert main(["init", "shop", "--kind", "gui", "-q"]) == 0
    os.replace(project / "shop" / "model.py", project / "app.py")
    assert push("ana/shop", "app", "--model", "app.py", "--create").status == 0
    repo = github.repos["ana/shop"]
    before = set(EDITOR_ID.findall(texts(github, repo)["buml/diagrams.json"]))
    assert main(["model", "add-attribute", "Author", "born:int?", "--file", "app.py", "-q"]) == 0

    assert push("ana/shop", "app", "--model", "app.py").status == 0
    after = set(EDITOR_ID.findall(texts(github, repo)["buml/diagrams.json"]))
    assert before - after == set()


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

    # A branch that is not there yet is not said to hold them.
    assert "main of ana/shop holds other versions" in push("ana/shop", "--branch", "next").error

    # Files that replace nothing are added, and nothing is deleted.
    (project / "app" / "main.py").rename(project / "app" / "other.py")
    assert push("ana/shop").status == 0
    assert {"app/main.py", "app/other.py", "LICENSE"} <= set(texts(github, repo))
    assert "README.md" not in texts(github, repo)


@pytest.mark.parametrize("arguments", [(), ("--pull-request",)])
@pytest.mark.parametrize("theirs, ours", [("docs/guide.md", "docs"), ("docs", "docs/guide.md")])
def test_a_file_does_not_take_the_place_of_a_folder(github, project, push, theirs, ours, arguments):
    repo = github.create_repo("shop", files={theirs: "someone's\n"})
    assert push("ana/shop").status == 0  # the next push has a record, and it does not name their file
    (project / ours).parent.mkdir(exist_ok=True)
    (project / ours).write_text("mine\n", encoding="utf-8")

    recorded = push("ana/shop", *arguments)
    (project / ".besser_github_source.json").unlink()
    without_record = push("ana/shop", *arguments)

    for result in (recorded, without_record):
        assert result.status == 1 and f"would delete {theirs}" in result.error
    assert texts(github, repo)[theirs] == "someone's\n" and not repo.pulls


def test_a_file_of_the_last_push_can_become_a_folder(github, project, push):
    (project / "docs").write_text("mine\n", encoding="utf-8")
    assert push("ana/shop", "--create").status == 0
    (project / "docs").unlink()
    (project / "docs").mkdir()
    (project / "docs" / "guide.md").write_text("mine\n", encoding="utf-8")
    assert push("ana/shop").status == 0
    assert "docs/guide.md" in texts(github, github.repos["ana/shop"])


def test_a_commit_that_lands_during_the_push_is_kept(github, project, push, pushed):
    (project / "app" / "main.py").write_text("print('Ana')\n", encoding="utf-8")

    def land(repo, branch):
        github.before_ref_update = None
        github.commit_files(repo, {"notes.md": "from Ben\n"}, "Ben's work")

    github.before_ref_update = land
    result = push("ana/shop")
    assert (result.status, result.json["status"]) == (0, "merged"), result.error
    files = texts(github, pushed)
    assert (files["notes.md"], files["app/main.py"]) == ("from Ben\n", "print('Ana')\n")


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


def test_a_pull_request_that_cannot_be_opened_says_the_branch_is_there(github, project, push, pushed, monkeypatch):
    from besser.utilities.web_modeling_editor.backend.services.deployment.github_service import GitHubService

    async def refused(self, *args, **kwargs):
        request = httpx.Request("POST", "https://api.github.com/repos/ana/shop/pulls")
        response = httpx.Response(403, json={"message": "Resource not accessible"}, request=request)
        raise httpx.HTTPStatusError("403", request=request, response=response)

    monkeypatch.setattr(GitHubService, "create_pull_request", refused)
    (project / "app" / "main.py").write_text("print('new')\n", encoding="utf-8")
    result = push("ana/shop", "--pull-request", "--branch", "next")
    assert result.status == 1 and github.ref(pushed, "next")
    assert "Resource not accessible" in result.error
    assert "Branch next was pushed" in result.error and "/compare/main...next" in result.error


def test_a_message_that_starts_with_a_blank_line_titles_the_pull_request(github, project, push, pushed):
    (project / "app" / "main.py").write_text("print('new')\n", encoding="utf-8")
    assert push("ana/shop", "--pull-request", "--message", "\n\nStart anew\n").status == 0
    assert pushed.pulls[0]["title"] == "Start anew"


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


def test_a_new_branch_with_no_change_is_reported_as_pushed(github, project, push, pushed):
    result = push("ana/shop", "--branch", "next")
    assert (result.status, result.json["status"], result.json["sent"]) == (0, "pushed", [])
    assert github.ref(pushed, "next") == result.json["commit"]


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


def test_render_does_not_take_a_service_called_chatbot_for_its_own(github, backend, push):
    """The year of the name read as the suffix BESSER gives a chatbot's service, and the file was replaced."""
    mine = "services:\n  - type: web\n    name: acme-chatbot-2024\n    startCommand: ./mine.sh\n"
    (backend / "render.yaml").write_text(mine, encoding="utf-8")
    result = push("ana/shop", "--create", "--render")
    assert result.status == 2 and "a render.yaml that BESSER did not write" in result.error
    assert not github.repos


def test_render_names_what_it_supports(github, project, push):
    result = push("ana/shop", "--create", "--render")
    assert result.status == 2 and not github.repos
    assert "no FastAPI backend" in result.error and "--render supports the output of the 'backend'" in result.error


def test_render_refuses_an_app_with_accounts(github, project, push):
    """Render's free plan deletes the accounts; the refusal was shown as an unexpected error, with a traceback."""
    assert push("backend", "library.py", "-o", "api", "--option", "accounts=true", command="generate").status == 0
    for arguments in (("--create",), ("--dry-run",)):
        result = push("ana/shop", "api", *arguments, "--render")
        assert result.status == 2 and "unexpected" not in result.error and not github.repos
        assert "--render: people sign in to this app, and Render's free plan deletes its database" in result.error
        assert "--option accounts=false" in result.error


@pytest.mark.parametrize("again", [("regenerate",), ("generate", "--force"), ("generate", "--keep-edits")], ids=" ".join)
def test_render_takes_the_app_once_its_advice_was_followed(github, project, push, again):
    command, *flags = again
    push("backend", "library.py", "-o", "api", "--option", "accounts=true", command="generate")
    # Without the option the sign-in stays, and so does the refusal.
    assert push("backend", "library.py", "-o", "api", *flags, command=command).status == 0
    assert push("ana/shop", "api", "--create", "--dry-run", "--render").status == 2
    assert push("backend", "library.py", "-o", "api", *flags, "--option", "accounts=false", command=command).status == 0
    result = push("ana/shop", "api", "--create", "--render")
    assert result.status == 0, result.error
    assert result.json["render_url"] == "https://render.com/deploy?repo=https://github.com/ana/shop"


def test_render_refuses_a_folder_name_a_shell_would_read(github, backend, push):
    (backend / "api").rename(backend / "a$(id)")
    result = push("ana/shop", "--dry-run", "--render")
    assert result.status == 2 and "rename the folder" in result.error


@pytest.mark.parametrize("repo, service", [("bot", "-chatbot-"), ("library-opening-hours-assistant", "name: besser-")])
def test_render_deploys_an_agent_pushed_as_its_own_repository(github, project, push, repo, service):
    assert push("bot.py", "--kind", "agent", command="new").status == 0
    assert push("agent", "bot.py", "-o", "bot", command="generate").status == 0
    result = push(f"ana/{repo}", "bot", "--model", "bot.py", "--create", "--render")
    assert result.status == 0, result.error
    blueprint = texts(github, github.repos[f"ana/{repo}"])["render.yaml"]
    again = push(f"ana/{repo}", "bot", "--model", "bot.py", "--render")
    assert again.json.get("status") == "unchanged", again.error
    assert service in blueprint and 'python -u "LibraryAgent.py"' in blueprint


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


# ── another folder of the project ───────────────────────────────────────────


@pytest.mark.parametrize("first, second, twice, dropped", [
    (".", "app", "main.py", "app/main.py"), ("app", ".", "app/main.py", "main.py")])
def test_another_folder_of_the_project_does_not_add_the_application_again(
        github, project, push, first, second, twice, dropped):
    """Before: the repository then held app/main.py and main.py, and nothing said so."""
    assert push("ana/shop", first, "--create").status == 0
    repo = github.repos["ana/shop"]
    head = github.ref(repo, "main")
    (project / "app" / "main.py").write_text("print('changed since')\n", encoding="utf-8")

    dry = push("ana/shop", second, "--dry-run")
    refused = [push("ana/shop", second, *arguments) for arguments in ((), ("--pull-request",))]

    assert dry.status == 0 and "a second time" in dry.warnings
    for result in refused:
        assert result.status == 1 and "was pushed to ana/shop before" in result.error
        assert f"besser push ana/shop {first}" in result.error
    assert github.ref(repo, "main") == head and not repo.pulls

    # What the message says puts the folder in the place of the other one.
    os.replace(project / first / ".besser_github_source.json", project / second / ".besser_github_source.json")
    assert push("ana/shop", second).status == 0
    files = texts(github, repo)
    assert twice in files and dropped not in files


def test_the_web_app_of_a_project_is_not_added_beside_its_backend(github, project, push):
    (project / "besser.toml").write_text(
        'model = "library.py"\n\n[output.api]\ngenerator = "backend"\ndir = "api"\n', encoding="utf-8")
    for folder in ("api", "web/backend"):
        assert push("backend", "library.py", "-o", folder, command="generate").status == 0
    (project / "docs").mkdir()
    (project / "docs" / "guide.md").write_text("# Guide\n", encoding="utf-8")
    assert push("ana/shop", "api", "--create").status == 0

    result = push("ana/shop", "web", "--model", "library.py")
    assert result.status == 1 and "besser push ana/shop api" in result.error
    # Other code is added beside it, and the same application can go to a repository or a branch of its own.
    assert push("ana/shop", "docs", "--model", "library.py").status == 0
    assert push("ana/web", "web", "--model", "library.py", "--create").status == 0
    github.create_repo("other", files={"notes.md": "mine\n"})
    assert push("ana/other", "web", "--model", "library.py").status == 0
