"""``besser open``: a model in the web editor, by a link when GitHub serves its file, else by an import."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, urlsplit

from besser.cli import commands
from besser.cli.browser import open_for_user
from besser.cli.importing import format_of
from besser.cli.loading import STDIN, ModelLoadError, load_json_text, load_models
from besser.cli.output import Result, ShownPath, failure, stdout_to_stderr
from besser.utilities.provenance import EDITOR_URL

# Where the editor imports a project from a file.
_IMPORT_MENU = "File > Import > Project file (.json / .py)"
# A GitHub repository in a remote's URL: https://github.com/o/r.git, git@github.com:o/r.git, ssh://git@github.com/o/r
_GITHUB_REMOTE = re.compile(r"(?:^|[/@])github\.com[:/]/*(?P<owner>[\w.-]+)/(?P<repo>[\w.-]+?)(?:\.git)?/?$")
# MODEL.editor.json beside the model: the project to import. 'besser push' leaves it out.
IMPORT_FILE_SUFFIX = ".editor.json"
_GIT_TIMEOUT_SECONDS = 30
_GITHUB_TIMEOUT_SECONDS = 10


class _NoLink(Exception):
    """The editor cannot read the file by a link; the message says why."""


def add_parser(add_command: Callable[..., argparse.ArgumentParser]) -> None:
    open_ = add_command(
        "open", "open a model in the web editor",
        "Open a model in the web editor, without uploading anything.\n\n"
        "The editor reads a B-UML .py file from a public GitHub repository by a link. When the file is\n"
        "committed, unchanged and pushed to one, that link is opened: it names the commit, and the command\n"
        "first checks that GitHub serves the file and that the editor's importer reads all of it.\n"
        "Otherwise the model is written as an editor project beside it (MODEL.editor.json, overwritten if\n"
        "it exists, or -o) and the editor is opened, for you to import that file:\n"
        f"{_IMPORT_MENU}.\n\n"
        "The address is printed and no browser is opened with --json, in CI and when standard output is\n"
        "not a terminal. A .py model is Python code and is executed to load it.",
    )
    open_.add_argument("model", help="a B-UML .py file, an editor .json export, or a file 'besser convert' imports "
                                    "(.puml, .drawio, .ttl, ...)")
    open_.add_argument("-o", "--output", metavar="FILE",
                       help="write the editor project to this .json file, and make no link; overwritten if it exists")
    open_.add_argument("--editor", default=EDITOR_URL, metavar="URL", help=f"the editor to open (default: {EDITOR_URL})")


def run(args: argparse.Namespace) -> Result:
    data: dict[str, Any] = {"model": args.model, "url": None, "import_file": None, "no_link": None, "opened": False}
    path, editor = ShownPath(args.model), args.editor.rstrip("/")
    try:
        address = urlsplit(editor)
    except ValueError:  # http://[
        address = urlsplit("")
    if address.scheme not in ("http", "https") or not address.netloc or address.query or address.fragment:
        return failure("open", f"--editor takes the address of an editor, such as http://localhost:8080; got "
                               f"{args.editor}", data=data)
    if args.model == STDIN:
        return failure("open", "open takes a file, not standard input", data=data)
    if args.output is not None and Path(args.output).suffix.lower() != ".json":
        return failure("open", f"-o takes the .json file to write; got {Path(args.output).name or repr('')}", data=data)

    if path.suffix.lower() == ".json":
        if args.output:
            return failure("open", f"{path} is editor JSON already, which the editor imports as it is: leave -o out",
                           data=data)
        try:
            loaded = load_models(path)
        except ModelLoadError as exc:
            return failure("open", str(exc), data=data, cause=exc)
        result = Result(command="open", warnings=[*loaded.errors, *loaded.warnings])
        data["import_file"] = path.as_posix()
    else:
        try:
            if path.suffix.lower() != ".py" and format_of(path) is None:
                load_models(path)  # says what is wrong: missing, a directory, or not a model file
            if args.output:
                raise _NoLink("-o asks for a file")
            data["url"] = f"{editor}/?buml={quote(_github_file(path), safe=':/')}"
        except ModelLoadError as exc:
            return failure("open", str(exc), data=data, cause=exc)
        except _NoLink as exc:
            data["no_link"] = str(exc)
        else:
            return _opened(Result(command="open"), "", data, args)
        target = Path(args.output) if args.output else path.with_suffix(IMPORT_FILE_SUFFIX)
        converted = commands.convert(args.model, str(target))
        result = dataclasses.replace(converted, command="open")
        if result.exit_code:
            result.data = data
            return result
        if not args.output:
            result.notes.append(f"no link to the file: {data['no_link']}")
        data["import_file"] = target.as_posix()
    data["url"] = editor
    return _opened(result, f"; import {data['import_file']} there (in a project, a new one if you have none): {_IMPORT_MENU}", data, args)


def _opened(result: Result, todo: str, data: dict[str, Any], args: argparse.Namespace) -> Result:
    """``result`` with ``data["url"]`` open in the browser, or saying to open it; ``todo`` is what is left to do."""
    data["opened"] = open_for_user(data["url"], args)
    result.data, result.text_is_result = data, True
    result.text = f"{'Opened' if data['opened'] else 'Open'} {data['url']}{todo}"
    return result


def _github_file(path: Path) -> str:
    """The github.com address of the file at ``path``, at the commit that last changed it.

    Raises:
        _NoLink: The editor cannot read this content there.
        ModelLoadError: The file does not load.
    """
    if path.suffix.lower() != ".py" or not path.is_file():
        raise _NoLink("the editor reads only a .py file by a link")
    if _git(path, "status", "--porcelain", "--", path.name):
        raise _NoLink("it has changes that are not committed")
    commit = _git(path, "log", "-1", "--format=%H", "--", path.name)
    if not commit:
        raise _NoLink("it is not committed")
    remotes = {match["owner"] + "/" + match["repo"]: None
               for line in _git(path, "remote", "-v").splitlines() if line.endswith("(fetch)")
               for match in [_GITHUB_REMOTE.search(line.split("\t")[-1].removesuffix(" (fetch)"))] if match}
    if not remotes:
        raise _NoLink("its repository has no remote on github.com")
    if not _git(path, "branch", "--remotes", "--contains", commit):
        raise _NoLink(f"the commit {commit[:9]} is not pushed")
    in_repository = quote(_git(path, "rev-parse", "--show-prefix") + path.name)
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ModelLoadError(f"{path}: cannot be read as UTF-8 text: {exc}") from exc
    repository = next((name for name in remotes if _served(name, commit, in_repository) == text), None)
    if repository is None:
        raise _NoLink(f"GitHub does not serve it publicly from {' or '.join(remotes)} (a private repository?)")
    _check_editor_reads(path, text)
    return f"https://github.com/{repository}/blob/{commit}/{in_repository}"


def _git(path: Path, *arguments: str) -> str:
    """What git prints for ``arguments``, run in the folder of ``path``."""
    try:
        done = subprocess.run(
            ["git", *arguments], cwd=path.parent, capture_output=True, encoding="utf-8", errors="replace", check=False,
            timeout=_GIT_TIMEOUT_SECONDS, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0", "GIT_LITERAL_PATHSPECS": "1"},
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise _NoLink(f"git did not run ({type(exc).__name__})") from exc
    if done.returncode:
        raise _NoLink("it is not in a git repository" if "not a git repository" in done.stderr
                      else f"git {arguments[0]} failed: {' '.join(done.stderr.split())[:200]}")
    return done.stdout.strip("\r\n")


def _served(repository: str, commit: str, in_repository: str) -> str | None:
    """The file as anyone reads it from GitHub, at the address the editor makes of the link; ``None`` when it is
    not public."""
    import requests

    try:
        # The auth that adds nothing keeps out the user's ~/.netrc, with which a private file looks public.
        response = requests.get(f"https://raw.githubusercontent.com/{repository}/{commit}/{in_repository}",
                                auth=lambda request: request, timeout=_GITHUB_TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        raise _NoLink(f"GitHub does not answer ({type(exc).__name__})") from exc
    # The newlines of a checkout may differ from those of the repository.
    return response.content.decode("utf-8", "replace").replace("\r\n", "\n") if response.ok else None


def _check_editor_reads(path: Path, text: str) -> None:
    """Import ``text`` as the editor's backend does, which reads most B-UML scripts and not every one.

    Raises:
        _NoLink: It fails, or holds less than the file.
        ModelLoadError: The file does not load.
    """
    from besser.cli.summary import describe_model

    def content(loaded: Any) -> list[tuple[str, dict[str, int]]]:
        return sorted(((model.kind, describe_model(model)["counts"]) for model in loaded.models), key=str)

    own = content(load_models(path))
    # The importer warns about each line that only runs the script: no concern of a user who gets the whole model.
    importer = logging.getLogger("besser.utilities.web_modeling_editor")
    level = importer.level
    importer.setLevel(logging.ERROR)
    try:
        from besser.utilities.web_modeling_editor.backend.services.converters import project_to_json

        with stdout_to_stderr():
            imported = content(load_json_text(path, json.dumps(project_to_json(text))))
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] in ("", "besser"):
            raise
        raise _NoLink("the editor backend's packages are not installed, so its import could not be checked") from exc
    except Exception as exc:  # the importer raises what the script and the metamodel raise
        raise _NoLink(f"the editor cannot import the .py file as it is ({type(exc).__name__}: {exc})") from exc
    finally:
        importer.setLevel(level)
    if imported != own:
        raise _NoLink("the editor would import only a part of the .py file as it is")
