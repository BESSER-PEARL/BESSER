"""besser open: a link when GitHub serves the file, else a file to import. Nothing here reaches a network."""

import json
import shutil
import subprocess
import webbrowser
from pathlib import Path

import pytest
import requests

import besser.cli

pytest.importorskip("fastapi")
if shutil.which("git") is None:
    pytest.skip("git is not installed", allow_module_level=True)

STARTERS = Path(besser.cli.__file__).parent / "starters"


@pytest.fixture(autouse=True)
def no_browser(monkeypatch):
    monkeypatch.setattr(webbrowser, "open", lambda url: pytest.fail(f"opened {url}"))


def git(folder, *arguments):
    done = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false",
                           "-c", "core.autocrlf=false", *arguments],
                          cwd=folder, capture_output=True, text=True, check=True)
    return done.stdout.strip()


@pytest.fixture
def pushed(tmp_path, monkeypatch):
    """A model in a folder of a repository pushed to GitHub, and what GitHub serves by address."""
    folder = tmp_path / "repo" / "my models"
    folder.mkdir(parents=True)
    model = folder / "library.py"
    shutil.copyfile(STARTERS / "domain.py", model)
    root = folder.parent
    git(root, "init", "-q")
    git(root, "remote", "add", "origin", "https://user:secret-token@github.com/acme/shop.git")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "model")
    commit = git(root, "rev-parse", "HEAD")
    git(root, "update-ref", "refs/remotes/origin/main", commit)
    served = {f"https://raw.githubusercontent.com/acme/shop/{commit}/my%20models/library.py": model.read_bytes()}

    def get(url, **_kwargs):
        response = requests.Response()
        response.status_code = 200 if url in served else 404
        response._content = served.get(url, b"")
        return response

    monkeypatch.setattr(requests, "get", get)
    return model, commit, served


def run(capsys, *arguments):
    status = besser.cli.main(["open", *map(str, arguments), "--json"])
    return status, json.loads(capsys.readouterr().out)


def test_link_to_a_pushed_file(pushed, capsys):
    model, commit, _ = pushed
    status, result = run(capsys, model)
    assert status == 0 and result["no_link"] is None and result["import_file"] is None and result["files"] == []
    # The editor decodes the address once and gives its path to raw.githubusercontent.com, still percent-encoded.
    assert result["url"] == (f"https://editor.besser-pearl.org/?buml=https://github.com/acme/shop/blob/{commit}/"
                             "my%2520models/library.py")
    status, result = run(capsys, model, "--editor", "http://localhost:8080/")
    assert result["url"].startswith("http://localhost:8080/?buml=https://github.com/acme/shop/blob/")


def test_a_line_that_only_runs_the_script_is_no_warning(pushed, capsys, caplog):
    model, _, served = pushed
    model.write_text(model.read_text(encoding="utf-8") + "\nprint('done')\n", encoding="utf-8")
    git(model.parent, "commit", "-q", "-a", "-m", "print")
    commit = git(model.parent, "rev-parse", "HEAD")
    git(model.parent, "update-ref", "refs/remotes/origin/main", commit)
    served[f"https://raw.githubusercontent.com/acme/shop/{commit}/my%20models/library.py"] = model.read_bytes()
    assert run(capsys, model)[1]["no_link"] is None
    assert "Skipped line" not in caplog.text


def test_ssh_remote(pushed, capsys):
    model, _, _ = pushed
    git(model.parent, "remote", "set-url", "origin", "git@github.com:acme/shop.git")
    assert "/acme/shop/blob/" in run(capsys, model)[1]["url"]


def _modify(model, served):
    model.write_text(model.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")


def _commit(model, served):
    _modify(model, served)
    git(model.parent, "commit", "-q", "-a", "-m", "more")


def _make_private(model, served):
    served.clear()


def _move_elsewhere(model, served):
    git(model.parent, "remote", "set-url", "origin", "https://gitlab.com/acme/shop.git")


@pytest.mark.parametrize("change, reason", [
    (_modify, "not committed"),
    (_commit, "is not pushed"),
    (_make_private, "does not serve it publicly"),
    (_move_elsewhere, "no remote on github.com"),
])
def test_no_link_writes_a_file_to_import(change, reason, pushed, capsys):
    model, _, served = pushed
    change(model, served)
    status, result = run(capsys, model)
    target = model.with_name("library.editor.json")
    assert status == 0 and reason in result["no_link"] and "secret-token" not in json.dumps(result)
    assert (result["url"], result["import_file"]) == ("https://editor.besser-pearl.org", target.as_posix())
    assert "ClassDiagram" in target.read_text(encoding="utf-8")


def test_no_link_when_the_editor_would_import_a_part(pushed, capsys, monkeypatch):
    model, _, served = pushed
    with model.open("a", encoding="utf-8") as file:  # a second domain model and no Project
        file.write('\nother = DomainModel(name="Other", types={Class(name="Shelf")})\n')
    git(model.parent, "commit", "-q", "-a", "-m", "two models")
    commit = git(model.parent, "rev-parse", "HEAD")
    git(model.parent, "update-ref", "refs/remotes/origin/main", commit)
    served[f"https://raw.githubusercontent.com/acme/shop/{commit}/my%20models/library.py"] = model.read_bytes()
    status, result = run(capsys, model)
    assert status == 0 and "import only a part" in result["no_link"] and result["import_file"]


def test_a_file_outside_git(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    monkeypatch.setenv("BESSER_OUTPUT", "full")
    shutil.copyfile(STARTERS / "agent.py", tmp_path / "bot.py")
    assert besser.cli.main(["open", str(tmp_path / "bot.py")]) == 0
    out, notes = capsys.readouterr()
    assert "bot.editor.json there (in a project, a new one if you have none): File > Import > Project file (.json / .py)" in out
    assert "not in a git repository" in notes


def test_editor_json_is_imported_as_it_is(tmp_path, capsys):
    assert besser.cli.main(["convert", str(STARTERS / "domain.py"), "-o", str(tmp_path / "m.json")]) == 0
    capsys.readouterr()
    status, result = run(capsys, tmp_path / "m.json")
    assert (status, result["files"], result["import_file"]) == (0, [], (tmp_path / "m.json").as_posix())
    assert run(capsys, tmp_path / "m.json", "-o", tmp_path / "n.json")[0] == 2


def test_refusals(tmp_path, capsys):
    starter = STARTERS / "domain.py"
    for arguments in (["-"], [tmp_path / "missing.py"], [starter, "-o", tmp_path / "x.py"],
                      [starter, "-o", ""], [starter, "--editor", "editor.example"], [starter, "--editor", "file:///x"],
                      [starter, "--editor", "http://["]):
        status, result = run(capsys, *arguments)
        assert status == 2 and result["errors"], arguments
    assert list(tmp_path.iterdir()) == []


def test_what_is_no_model_file(tmp_path, capsys):
    (tmp_path / "notes.txt").touch()
    for path in (tmp_path, tmp_path / "notes.txt"):
        status, result = run(capsys, path)
        assert status == 2 and "B-UML .py file" in result["errors"][0]
        assert "--from" not in result["errors"][0]  # an option of convert, not of open


def test_github_is_asked_without_the_credentials_of_netrc(pushed, tmp_path, monkeypatch, capsys):
    """With them GitHub serves a private file, which the editor then cannot read."""
    model, _, _ = pushed
    (tmp_path / "netrc").write_text("machine raw.githubusercontent.com login me password token\n", encoding="utf-8")
    monkeypatch.setenv("NETRC", str(tmp_path / "netrc"))
    asked, fake = [], requests.get

    def get(url, auth=None, **given):
        asked.append(requests.Session().prepare_request(requests.Request("GET", url, auth=auth)))
        return fake(url, **given)

    monkeypatch.setattr(requests, "get", get)
    assert run(capsys, model)[1]["no_link"] is None
    assert [request.headers.get("Authorization") for request in asked] == [None]


def test_opens_the_browser_for_a_person(tmp_path, monkeypatch, capsys):
    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url) or True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    monkeypatch.delenv("CI", raising=False)
    assert besser.cli.main(["open", str(STARTERS / "domain.py"), "-o", str(tmp_path / "x.json")]) == 0
    assert opened == ["https://editor.besser-pearl.org"]
    assert capsys.readouterr().out.startswith("Opened https://editor.besser-pearl.org; import ")
