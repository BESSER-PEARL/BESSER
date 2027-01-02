"""``besser push``: put a generated project in a GitHub repository, laid out as the web editor's own push
does, so that the editor opens it too.

The GitHub client, the model files, the README block and the Render blueprints are the editor backend's
(``backend/services/deployment``). They are imported when the command runs.
"""

from __future__ import annotations

import argparse
import codecs
import configparser
import contextlib
import io
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import tempfile
import tomllib
import uuid
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Callable, Iterable

from besser.cli.config import CONFIG_FILENAME, ConfigError, load_config, load_default_model
from besser.cli.output import EXIT_FAILED, EXIT_USAGE, Result, announce, failure, plural, stdout_to_stderr

if TYPE_CHECKING:
    from besser.cli.config import OutputConfig
    from besser.cli.loading import LoadedModels
    from besser.utilities.web_modeling_editor.backend.services.deployment.github_service import GitHubService

_TOKEN_VARIABLES = ("GITHUB_TOKEN", "GH_TOKEN")
_NO_TOKEN = ("no GitHub token: set GITHUB_TOKEN (or GH_TOKEN) to one that can write to the repository, or sign in "
             "with GitHub's command line, 'gh auth login'")
_GH_TIMEOUT = 15  # seconds; 'gh auth token' reads a file or the system's keychain
_REPOSITORY_RE = re.compile(r"([A-Za-z0-9][A-Za-z0-9_-]{0,99})/([A-Za-z0-9._-]{1,100})")
# Stricter than git: the name goes into addresses as it is.
_BRANCH_RE = re.compile(r"(?!.*(?:\.\.|//|/\.|\.lock(?:/|$)))[A-Za-z0-9_][A-Za-z0-9._/-]*(?<![./])")
_NEW_BRANCH = "main"
_NO_DESCRIPTION = "No description"  # what the converters write for a model without one
# Left out besides what the editor's push leaves out (spec_driven_agent's EXCLUDED_OUTPUT_NAMES).
_JUNK_NAMES = frozenset({".DS_Store", ".tox", ".nox", ".idea"})
_JUNK_SUFFIXES = (".db-wal", ".db-shm", ".sqlite-wal", ".sqlite-shm", ".sqlite3-wal", ".sqlite3-shm",
                  ".sqlite-journal", ".sqlite3-journal", ".egg-info")
# The configuration of a BAF agent: one that cannot be read stops the push.
_CONFIG_NAMES = ("config.yaml", "config.yml", "config.ini")
# Their files hold the words of the screens, under keys such as "password".
_TRANSLATION_FOLDERS = frozenset({"i18n", "lang", "locale", "locales", "translations"})
# A folder name that goes into the shell commands of a render.yaml as it is.
_PLAIN_PATH_RE = re.compile(r"[A-Za-z0-9._/-]+")
_RENDER_SUPPORTS = ("--render supports the output of the 'backend' generator, of 'web_app' without agents, and of "
                    "'agent' when its folder is the one pushed")
_SHOWN = 10  # files or folders a message or the report lists before "and N more"


class _Refused(Exception):
    """The push stops; the message is the error."""

    def __init__(self, message: str, exit_code: int = EXIT_USAGE):
        super().__init__(message)
        self.exit_code = exit_code


def add_parser(add_command: Callable[[str, str, str], argparse.ArgumentParser]) -> None:
    """Declare the arguments of ``besser push``."""
    parser = add_command(
        "push", "put a project in a GitHub repository",
        "Commit the files of DIR to a GitHub repository, with the model as the web editor keeps it (buml/), so\n"
        "the editor opens the repository too ('Continue from GitHub').\n\n"
        "The token is read from GITHUB_TOKEN or GH_TOKEN, or asked of GitHub's command line ('gh auth token').\n\n"
        "Never sent: what .gitignore excludes, .env files, files of credentials (.npmrc, .my.cnf, *.p12, ...),\n"
        "dependencies, build output, databases and caches.\n\n"
        "A token or private key of a known form stops the push, and so does a value under a name such as\n"
        "password or api_key in a configuration file (YAML, JSON, TOML, INI, .properties, .conf, .tf). In source\n"
        "code, a script, a Dockerfile, an XML file or a notebook such a value is only a warning: --dry-run shows it\n"
        "before anything is sent.\n\n"
        "History is never rewritten. The commit of the last push is recorded in DIR, so commits made on the\n"
        "branch since are merged, and a file deleted from DIR is deleted from the repository. Without that\n"
        "record the push only adds files: one that would replace a different file is refused.\n\n"
        "A .py model is executed to load it.",
    )
    parser.add_argument("repository", metavar="OWNER/REPO", help="the repository")
    parser.add_argument("folder", metavar="DIR", nargs="?",
                        help=f"the folder to send (default: the working directory, when it holds a {CONFIG_FILENAME})")
    parser.add_argument("--model", "-f", "--file", metavar="MODEL",
                        help=f"the model DIR was generated from (default: the one {CONFIG_FILENAME} names for it)")
    parser.add_argument("--create", action="store_true", help="create the repository, private unless --public")
    parser.add_argument("--public", action="store_true", help="with --create: make it public")
    parser.add_argument("--branch", metavar="NAME",
                        help="the branch to push to, created if missing (default: the repository's default branch)")
    parser.add_argument("-m", "--message", metavar="TEXT", help="the commit message")
    parser.add_argument("--pull-request", action="store_true",
                        help="push to a new branch (named by --branch) and open a pull request to the default branch")
    parser.add_argument("--render", action="store_true",
                        help="add a render.yaml, and print the link that deploys the repository on Render")
    parser.add_argument("--send-anyway", metavar="FILE", action="append", default=[],
                        help="send this file of DIR, named as the message names it, although it holds a secret or is of "
                             "a kind that does; repeat for several")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the files that would be sent; nothing is sent and GitHub is not asked anything")


def run(args: argparse.Namespace) -> Result:
    """Push the folder and report what was sent."""
    data: dict[str, Any] = {"repository": args.repository, "dry_run": args.dry_run}
    token = ""
    logging.disable(logging.WARNING)  # the backend's own log, with tracebacks; ``main`` turns it on again
    try:
        match = _REPOSITORY_RE.fullmatch(args.repository)
        if not match or match[2] in (".", "..") or match[2].endswith(".git"):
            raise _Refused(f"{args.repository!r} is not a repository: name it as OWNER/REPO, as in ana/shop")
        for problem, wrong in (
            ("--public goes with --create", args.public and not args.create),
            ("--create and --pull-request cannot be combined: a new repository has no branch to merge into",
             args.create and args.pull_request),
            ("--message is empty", args.message is not None and not args.message.strip()),
            (f"--branch: {args.branch!r} is not a branch name this command takes (letters, digits and . _ - /)",
             args.branch is not None and not _BRANCH_RE.fullmatch(args.branch)),
        ):
            if wrong:
                raise _Refused(problem)
        folder = _folder(args.folder)
        data["folder"] = folder.as_posix()
        if not args.dry_run:
            token = _token()
        return _run(args, match[1], match[2], folder, token, data)
    except _Refused as refused:
        return failure("push", _without_token(str(refused), token), refused.exit_code, data, cause=refused.__cause__)


def _without_token(text: str, token: str) -> str:
    return text.replace(token, "***") if token else text


def _folder(given: str | None) -> Path:
    if given is None:
        if not Path(CONFIG_FILENAME).is_file():
            raise _Refused(f"name the folder to push: besser push OWNER/REPO DIR (there is no {CONFIG_FILENAME} here, "
                           "whose folder would be the default)")
        given = "."
    folder = Path(given)
    if not folder.is_dir():
        raise _Refused(f"{given}: no such folder")
    return folder


def _token() -> str:
    """The GitHub token of the environment, or of GitHub's command line."""
    source = next((name for name in _TOKEN_VARIABLES if os.environ.get(name, "").strip()), None)
    if source:
        token = os.environ[source].strip()
    else:
        gh = shutil.which("gh")
        if gh is None:
            raise _Refused(_NO_TOKEN)
        source = "'gh auth token'"
        try:
            run_gh = subprocess.run([gh, "auth", "token", "--hostname", "github.com"], capture_output=True,
                                    stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                                    timeout=_GH_TIMEOUT, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise _Refused(f"{_NO_TOKEN} ({source} did not answer: {type(exc).__name__})") from None
        token = run_gh.stdout.strip()
        if run_gh.returncode or not token:
            raise _Refused(_NO_TOKEN)
    # Anything else fails in the HTTP library, with a message that quotes the header.
    if not re.fullmatch(r"[!-~]+", token):
        raise _Refused(f"the token of {source} is not one: it holds a space, a line break or a character that is not ASCII")
    return token


# ── what is sent ────────────────────────────────────────────────────────────


@dataclass
class _Package:
    """The files of one push, copied to a temporary folder where BESSER's own are added."""

    folder: Path
    staged: str
    files: list[str]  # the files of ``folder`` that are sent, as repository paths
    skipped: list[dict[str, str]]
    models: LoadedModels | None = None
    export: dict | None = None  # the model as an editor project
    drawn: bool = False  # whether ``export`` was written from a model without the editor's ids and layout
    warnings: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        """The folder, as a message names it."""
        return "this folder" if self.folder == Path(".") else str(self.folder)

    def all_files(self) -> list[str]:
        """Every file of the push, BESSER's own included."""
        return sorted(Path(root, name).relative_to(self.staged).as_posix()
                      for root, _dirs, names in os.walk(self.staged) for name in names)

    def path(self, repo_path: str) -> str:
        return os.path.join(self.staged, *repo_path.split("/"))

    def text(self, repo_path: str) -> str | None:
        path = Path(self.path(repo_path))
        return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else None

    def gone(self, held: Iterable[str]) -> set[str]:
        """Those of ``held``, the files of the last push, that DIR no longer has. One that is there and left
        out now, as by a new .gitignore line, stays in the repository; so does the model when this push has none."""
        from besser.utilities.web_modeling_editor.backend.services.deployment.repo_model import is_model_path

        sent = set(self.all_files())
        return {path for path in held if path not in sent
                and (bool(self.export) if is_model_path(path)
                     else not os.path.lexists(Path(self.folder, *path.split("/"))))}

    def write(self, repo_path: str, content: str) -> None:
        path = Path(self.path(repo_path))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="")


def _run(args: argparse.Namespace, owner: str, repo: str, folder: Path, token: str, data: dict[str, Any]) -> Result:
    try:
        # Everything the push needs, so a missing package is reported before anything is sent.
        with stdout_to_stderr():
            from besser.utilities.web_modeling_editor.backend.constants.constants import TEMP_DIR_PREFIX
            from besser.utilities.web_modeling_editor.backend.services.deployment import (  # noqa: F401
                chatbot_blueprint, gitignore, repo_model,
            )
            from besser.utilities.web_modeling_editor.backend.services.spec_driven import github_sync  # noqa: F401
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] in ("", "besser"):
            raise
        raise _Refused(f"push needs packages that are not installed (missing module: {exc.name!r}); install them "
                       'with: pip install "besser[github]"') from exc

    with tempfile.TemporaryDirectory(prefix=TEMP_DIR_PREFIX) as staged:
        with stdout_to_stderr():  # the model file and the model writers print
            package = _package(args, folder, staged)
        data["skipped"] = package.skipped
        _refuse_secrets(package, args.send_anyway)
        if args.dry_run:
            return _dry_run(args, owner, repo, package, data)
        return _send(args, owner, repo, package, token, data)


def _package(args: argparse.Namespace, folder: Path, staged: str) -> _Package:
    """Copy what the push sends of ``folder`` to ``staged``, and add the model's files."""
    from besser.utilities.web_modeling_editor.backend.services.deployment import repo_model
    from besser.utilities.workspace_fs import copy_plain_file

    model_path = args.model or _default_model(folder)
    try:
        files, skipped = _collect(folder, model_path, args.send_anyway)
        for path in args.send_anyway:
            if path not in files:
                why = next((entry["reason"] for entry in skipped if f"{path}/".startswith(f"{entry['path']}/")),
                           f"{folder} has no such file (its path there is meant, with /)")
                raise _Refused(f"--send-anyway: {path} is not sent: {why}")
        if not files:
            raise _Refused(f"{folder}: no file to push" + (f" ({_listed(_reasons(skipped))})" if skipped else ""))
        for path in files:
            target = Path(staged, *path.split("/"))
            target.parent.mkdir(parents=True, exist_ok=True)
            copy_plain_file(Path(folder, *path.split("/")), target)
            target.chmod(target.stat().st_mode | stat.S_IWUSR)  # a README or model file is written again here
    except OSError as exc:
        raise _Refused(f"{folder}: cannot be read: {exc}") from exc
    package = _Package(folder, staged, files, skipped)
    if model_path is None:
        package.warnings.append(
            f"no model was sent, so the web editor cannot open this repository: name the model it was generated "
            f"from with --model, or list {package.name} as an output of a {CONFIG_FILENAME}")
        return package
    _read_model(package, model_path)
    if package.export:
        for path in filter(repo_model.is_model_path, files):  # written again from the model
            os.remove(package.path(path))
        _write_model(staged, package.export)
    return package


def _collect(folder: Path, model_path: str | None = None,
             send_anyway: Iterable[str] = ()) -> tuple[list[str], list[dict[str, str]]]:
    """The files of ``folder`` a push sends, and per file or folder it leaves out its path and the reason."""
    from besser.generators.regeneration import RECORD_FILENAME
    from besser.spec_driven_agent.pipeline.constants import is_excluded_output_file
    from besser.utilities.secret_redaction import is_credential_file, is_env_file
    from besser.utilities.web_modeling_editor.backend.services.deployment.github_service import GITHUB_MAX_FILE_BYTES
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import GITHUB_SOURCE_FILENAME
    from besser.utilities.workspace_fs import is_plain_entry

    model = Path(model_path).resolve() if model_path else None

    def reason(path: str, name: str, is_folder: bool, repo_path: str, beside: list[str]) -> str | None:
        if not is_plain_entry(path):
            return "a link or a special file"
        if (is_excluded_output_file(name) or name in _JUNK_NAMES or name.lower().endswith(_JUNK_SUFFIXES)):
            return "dependencies, build output, a database, a log or a cache"
        if is_credential_file(repo_path) and repo_path not in send_anyway:
            return "a file tools keep credentials in"
        if is_folder:
            return "a Python virtual environment" if os.path.isfile(os.path.join(path, "pyvenv.cfg")) else None
        if is_env_file(name):
            return "an environment file"
        if name.startswith(".besser_") and name != RECORD_FILENAME:
            return "a record of BESSER's own"
        if _is_import_file(name, beside) and Path(path).resolve() != model:
            return "a copy of the model beside it, which 'besser open' wrote"
        if os.path.getsize(path) > GITHUB_MAX_FILE_BYTES:
            return f"over {GITHUB_MAX_FILE_BYTES // 1024 ** 2} MB, which GitHub refuses"
        return None

    files, skipped = [], []
    unreadable: list[OSError] = []
    for root, dirs, names in os.walk(folder, onerror=unreadable.append):
        kept = []
        for name in sorted([*dirs, *names]):
            if name in (".git", GITHUB_SOURCE_FILENAME):
                continue
            path = os.path.join(root, name)
            repo_path = Path(path).relative_to(folder).as_posix()
            why = reason(path, name, name in dirs, repo_path, names)
            if why:
                skipped.append({"path": repo_path, "reason": why})
            elif name in dirs:
                kept.append(name)
            else:
                files.append(repo_path)
        dirs[:] = kept
    closed = {f"{Path(error.filename).relative_to(folder).as_posix()}/": error for error in unreadable}
    ignored = _gitignored(folder, [*files, *closed])
    for path, error in closed.items():
        if path not in ignored:
            raise error
    skipped += [{"path": path, "reason": "excluded by .gitignore"} for path in sorted(ignored)]
    return sorted(set(files) - ignored), skipped


def _is_import_file(name: str, beside: list[str]) -> bool:
    """Whether ``name`` is what 'besser open' writes for a model among the files ``beside`` it."""
    from besser.cli.importing import format_of
    from besser.cli.open_command import IMPORT_FILE_SUFFIX

    model = name.removesuffix(IMPORT_FILE_SUFFIX)
    return model != name and any(other.stem == model and (other.suffix.lower() == ".py" or format_of(other) is not None)
                                 for other in map(Path, beside))


def _gitignored(folder: Path, files: list[str]) -> set[str]:
    """Those of ``files`` a ``.gitignore`` excludes: one in ``folder``, or in the git repository around it.

    A repository that ignores the whole folder, as one does with generated code, says nothing about its files.
    """
    from besser.utilities.web_modeling_editor.backend.services.deployment.gitignore import gitignored

    folder = folder.resolve()
    around = next((parent for parent in (folder, *folder.parents) if (parent / ".git").exists()), folder)
    prefix = "" if around == folder else f"{folder.relative_to(around).as_posix()}/"
    if prefix and gitignored(str(around), [prefix]):
        around, prefix = folder, ""
    return {path[len(prefix):] for path in gitignored(str(around), [prefix + path for path in files])}


def _default_model(folder: Path) -> str | None:
    """The model ``folder`` holds or was generated from, by the besser.toml in it or in a folder above it, else
    by the model files of an earlier push; None when nothing says."""
    from besser.utilities.web_modeling_editor.backend.services.deployment.repo_model import MODEL_FILE

    own = folder / CONFIG_FILENAME
    if own.is_file():
        try:
            model = load_default_model(str(own))
            models = {model} if model else {output.model for output in load_config(str(own))}
        except ConfigError as exc:
            raise _Refused(str(exc)) from exc
        if len(models) > 1:
            raise _Refused(f"{own} names several models ({', '.join(sorted(models))}) and a repository holds one: "
                           "choose it with --model")
        return models.pop()
    resolved = folder.resolve()
    for output in _outputs_around(resolved.parents):
        if Path(output.output_dir).resolve() == resolved:
            return output.model
    saved = folder / MODEL_FILE
    return str(saved) if saved.is_file() else None


def _outputs_around(folders: Iterable[Path]) -> list[OutputConfig]:
    """The outputs of the first besser.toml in ``folders``; none for one 'besser build' would refuse."""
    config = next((folder / CONFIG_FILENAME for folder in folders if (folder / CONFIG_FILENAME).is_file()), None)
    try:
        return load_config(str(config)) if config else []
    except ConfigError:
        return []


def _pushed_from(package: _Package, owner: str, repo: str) -> list[tuple[str, str]]:
    """The other folders of the project whose last push to ``owner/repo`` sent files of this push to another path
    there, and the commit of that push: this one would add them a second time."""
    from besser.utilities.web_modeling_editor.backend.services.deployment.github_service import content_hash
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.github_sync import run_seed

    folder = package.folder.resolve()
    inside = {Path(folder, parent) for path in package.files for parent in _folders_of(path)}
    outputs = {Path(output.output_dir).resolve() for output in _outputs_around([folder, *folder.parents])}
    hashes = {}
    for path in package.files:
        content = Path(package.path(path)).read_bytes()
        if content:
            hashes[path] = content_hash(content)

    found = []
    for other in sorted({*folder.parents, *inside, *outputs} - {folder}):
        commit, held = run_seed(str(other), owner, repo)
        if not commit or not held:
            continue
        if other in folder.parents:
            again = any(path.startswith(f"{folder.relative_to(other).as_posix()}/") for path in held)
        else:
            sent = set(held.values())
            again = other in inside or any(digest in sent and path not in held for path, digest in hashes.items())
        if again:
            found.append((os.path.relpath(other), commit))
    return found


def _second_time(package: _Package, repository: str, other: str) -> str:
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import GITHUB_SOURCE_FILENAME

    return (f"{other if other != '.' else 'this folder'} was pushed to {repository} before, and {package.name} holds "
            "the same application: this push would add it a second time, beside the first. Push that folder again "
            f"(besser push {repository} {other}), or put {package.name} in its place: move "
            f"{Path(other, GITHUB_SOURCE_FILENAME)} into {package.name} and push again")


def _read_model(package: _Package, model_path: str) -> None:
    """Load the model and set its editor project, which stays None when the editor draws none of its models."""
    from besser.cli.commands import write_editor_json
    from besser.cli.loading import ModelLoadError, load_models
    from besser.cli.schema import editor_diagram_type
    from besser.utilities.secret_redaction import credential_keys, redact_data
    from besser.utilities.web_modeling_editor.backend.services.deployment.repo_model import (
        AGENT_CONFIG_YAML_FIELDS, is_besser_project, project_of,
    )

    try:
        package.models = load_models(model_path)
    except ModelLoadError as exc:
        raise _Refused(str(exc)) from exc
    package.warnings += package.models.warnings
    if Path(model_path).suffix.lower() == ".json":
        project = json.loads(Path(model_path).read_text(encoding="utf-8-sig"))
        if is_besser_project(project):  # as it is: it holds the layout of the diagrams
            package.export = project
    if package.export is None:
        if not any(editor_diagram_type(model.kind) for model in package.models.models):
            package.warnings.append(f"the web editor has no diagram for the models of {model_path}, so it cannot open "
                                    "this repository; the code was sent without them")
            return
        with tempfile.TemporaryDirectory(prefix="besser_") as scratch, contextlib.redirect_stdout(io.StringIO()):
            target = Path(scratch, f"{Path(model_path).stem}.json")
            package.warnings += write_editor_json(package.models, target)
            package.export = json.loads(target.read_text(encoding="utf-8"))
            package.drawn = True
    # As in the editor's own save: a diagram type with nothing in it is left out, else it gets a B-UML file too.
    diagrams = project_of(package.export)["diagrams"]
    for diagram_type in [name for name, held in diagrams.items() if isinstance(held, list) and all(map(_is_blank, held))]:
        del diagrams[diagram_type]
    keys = credential_keys(package.export, AGENT_CONFIG_YAML_FIELDS)
    if keys or redact_data(package.export, env_style=False)[1]:
        raise _Refused(_secret_message([f"{model_path}: {', '.join(keys) or 'a token in a text'}"]), EXIT_FAILED)


def _write_model(staged: str, export: dict) -> None:
    from besser.utilities.web_modeling_editor.backend.services.deployment.repo_model import write_model_files

    with contextlib.redirect_stdout(io.StringIO()):  # "GUI model code saved to ..." a temporary folder
        write_model_files(staged, export)


def _is_blank(diagram: Any) -> bool:
    """Whether an editor diagram has a canvas and nothing on it, nor an agent's settings."""
    model = diagram.get("model") if isinstance(diagram, dict) else None
    if not isinstance(model, dict) or diagram.get("agentConfigForm"):
        return False
    return ("nodes" in model or "pages" in model) and not any(
        model.get(part) for part in ("nodes", "edges", "components", "pages", "cols"))


# ── secrets ─────────────────────────────────────────────────────────────────


def _refuse_secrets(package: _Package, send_anyway: Iterable[str]) -> None:
    """Stop the push when a file it sends holds a secret, naming the file and what it is, never the value. The files
    of ``send_anyway`` are not looked at."""
    from besser.utilities.secret_redaction import redact_shared_file, redact_text

    found, suspect = [], []
    for path in package.all_files():
        text = None if path in send_anyway else _decoded(Path(package.path(path)).read_bytes())
        if text is None:
            continue
        translation = bool(_TRANSLATION_FOLDERS & {part.lower() for part in path.split("/")[:-1]})
        keys = [] if translation else _config_credentials(path, text)
        kinds: set[str] = set()
        redacted, count = redact_text(text, env_style=False, kinds=kinds)
        if keys:
            found.append(f"{path}: {', '.join(keys)}")
        elif count:
            line = text.count("\n", 0, len(os.path.commonprefix((text, redacted)))) + 1
            found.append(f"{path}, line {line}: {', '.join(sorted(kinds)).replace('_', ' ')}")
        elif not translation and (redact_shared_file(path, text)[1] or _script_credentials(path, text)):
            suspect.append(path)
    if found:
        raise _Refused(f"{_secret_message(found)}. If it is no secret, --send-anyway FILE sends the file", EXIT_FAILED)
    if suspect:
        package.warnings.append(f"a password or a key is written as a text in {_listed(suspect)}: it is sent as it is, "
                                "so replace it before anyone uses the application")


def _decoded(content: bytes) -> str | None:
    """The text of a file, None for a binary one. A UTF-16 file, as Windows tools write, is text full of NUL bytes."""
    if content.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return content.decode("utf-16", errors="replace")
    return None if b"\0" in content else content.decode("utf-8-sig", errors="replace")


def _secret_message(found: list[str]) -> str:
    return (f"nothing was sent: a secret would be, and a repository keeps it in its history ({_listed(found, '; ')}). "
            "Read it from an environment variable, or exclude the file in .gitignore")


def _config_credentials(path: str, text: str) -> list[str]:
    """The keys of a configuration file that hold a credential; none for a file of another format."""
    import yaml

    from besser.utilities.secret_redaction import credential_keys

    name = path.rsplit("/", 1)[-1].lower()
    read = _CONFIG_READERS.get(name) or _CONFIG_READERS.get(PurePosixPath(name).suffix)
    if read is None:
        return []
    try:
        return [key for document in read(text) for key in credential_keys(document)]
    # A ValueError is also what the JSON and TOML readers raise; RecursionError: nested too deep.
    except (ValueError, yaml.YAMLError, configparser.Error, RecursionError):
        if name in _CONFIG_NAMES:
            raise _Refused(f"{path} cannot be read as {'an INI file' if name.endswith('.ini') else 'YAML'}, so a key in "
                           "it would not be found: correct it, or exclude it in .gitignore") from None
        return [key for document in _read_lines(text) for key in credential_keys(document)]


def _read_yaml(text: str) -> list[Any]:
    import yaml

    try:
        return list(yaml.safe_load_all(text))
    except (yaml.YAMLError, ValueError):  # a custom tag or a wrong date, which this loader reads as a text
        return list(yaml.load_all(text, Loader=yaml.BaseLoader))


def _read_ini(text: str) -> list[Any]:
    parser = configparser.RawConfigParser(strict=False, allow_no_value=True)
    parser.optionxform = str
    parser.read_string(text)
    return [{section: dict(parser[section])} for section in parser if parser[section]]


def _read_lines(text: str) -> list[Any]:
    """Each ``name = value`` or ``name: value`` line, for what has no parser here or does not parse."""
    return [{name: value.strip().rstrip(",").strip("\"'")} for name, value in _SETTING_LINE_RE.findall(text)]


def _read_terraform(text: str) -> list[Any]:
    """The settings of a Terraform file that are texts: ``token = data.x.token`` is an expression."""
    return [{name: value} for name, value in _TERRAFORM_TEXT_RE.findall(text)]


_SETTING_LINE_RE = re.compile(r"""(?m)^[^\S\n]*+(?:-[ \t]+|export[ \t]+)?["']?([\w.-]++)["']?[ \t]*[:=][ \t]*(\S[^\n]*)""")
_TERRAFORM_TEXT_RE = re.compile(r'(?m)^[^\S\n]*+"?([\w.-]++)"?[ \t]*[:=][ \t]*"([^"\n]*)"')


def _script_credentials(path: str, text: str) -> list[str]:
    """The names a script, a Dockerfile, an XML file or a notebook gives a credential to."""
    from besser.utilities.secret_redaction import credential_keys

    name = path.rsplit("/", 1)[-1].lower()
    is_dockerfile = name.endswith((".dockerfile", ".containerfile")) or name.split(".")[0] in ("dockerfile", "containerfile")
    read = _read_script if is_dockerfile else _SCRIPT_READERS.get(PurePosixPath(name).suffix)
    # A value another command, a variable or a deployment tool gives (``$KEY``, ``%KEY%``, ``#{Key}``) is none.
    return [key for name, value in (read(text) if read else []) if not value.startswith(_FILLED_IN)
            for key in credential_keys({name: value})]


def _read_script(text: str) -> list[tuple[str, str]]:
    """Each ``NAME=value`` of a shell, batch or PowerShell script or a Dockerfile, and a Dockerfile's
    ``ENV NAME value``."""
    code = "\n".join(line for line in text.splitlines() if not _COMMENT_LINE_RE.match(line))
    found = [(name, quoted or single or bare) for name, quoted, single, bare in _ASSIGNMENT_RE.findall(code)]
    return found + _DOCKER_ENV_RE.findall(code)


def _read_xml(text: str) -> list[tuple[str, str]]:
    """The texts of an XML file by element and attribute, ``<add key="NAME" value="..."/>`` and what a connection
    string holds. Read as text: a parser expands entities, and refuses a file with one mistake."""
    first, *others = text.split("<!--")
    text = first + "".join(part.partition("-->")[2] for part in others)
    found = _XML_ELEMENT_RE.findall(text)
    for attributes, content in _XML_TAG_RE.findall(text):
        values = {name: double or single for name, double, single in _XML_ATTRIBUTE_RE.findall(attributes)}
        found += values.items()
        found.append((values.get("key") or values.get("name") or "", values.get("value") or ""))
        found += [setting for value in (*values.values(), content) for setting in _CONNECTION_PASSWORD_RE.findall(value)]
    return [(_XML_NAMES.get(name.lower(), name), value) for name, value in found]


def _read_notebook(text: str) -> list[tuple[str, str]]:
    """What the code of a notebook assigns, in Python and in its ``!`` and ``%`` lines."""
    try:
        cells = json.loads(text)["cells"]
        code = "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
    except (ValueError, KeyError, TypeError, RecursionError):
        code = text
    commands = "\n".join(line for line in code.splitlines() if line.lstrip().startswith(("!", "%")))
    return [(key or name, value) for key, name, _, value in _PYTHON_TEXT_RE.findall(code)] + _read_script(commands)


_FILLED_IN = ("$", "%", "`", "#{", "{", "__")
_COMMENT_LINE_RE = re.compile(r"(?i)\s*(?:#|::|rem\s|set\s+/p\s)")  # "set /p" asks the user
_ASSIGNMENT_RE = re.compile(r"""(?:^|(?<=[\s"']))(?:\$env:)?([A-Za-z_]\w*+)(?:=|[ \t]+=[ \t]+)(?:"([^"\n]*)"|'([^'\n]*)'|([^\s"';&|]*))""",
                            re.MULTILINE)
_DOCKER_ENV_RE = re.compile(r"(?im)^[ \t]*+ENV[ \t]++([A-Za-z_]\w*+)[ \t]++([^\s=][^\n]*)$")
_PYTHON_TEXT_RE = re.compile(
    r"""(?:["']([A-Za-z_]\w*+)["']\]?[ \t]*+[=:]|(?<!\w)([A-Za-z_]\w*+)[ \t]*+=)[ \t]*+(["'])([^"'\n]*)\3""")
_XML_ELEMENT_RE = re.compile(r"""<(?:(?:property|entry)\s+(?:name|key)=["'])?([\w.:-]++)["']?>([^<>]+)</""")
_XML_TAG_RE = re.compile(r"<[\w.:-]++\s([^<>]*)>([^<>]*)")
_XML_ATTRIBUTE_RE = re.compile(r"""([\w.:-]++)\s*+=\s*+(?:"([^"]*)"|'([^']*)')""")
_CONNECTION_PASSWORD_RE = re.compile(r"(?i)(?<![^;\s])(password|pwd)\s*=\s*([^;]*)")
# The names credential_keys does not know as one, and the public name of a .NET assembly, which is no secret.
_XML_NAMES = {"pwd": "password", "publickeytoken": ""}
_SCRIPT_READERS: dict[str, Callable[[str], list[tuple[str, str]]]] = {
    **dict.fromkeys((".sh", ".bash", ".zsh", ".bat", ".cmd", ".ps1"), _read_script),
    **dict.fromkeys((".xml", ".config", ".pubxml"), _read_xml),
    ".ipynb": _read_notebook,
}
# The configuration formats, by extension or name -> what reads the text as documents.
_CONFIG_READERS: dict[str, Callable[[str], list[Any]]] = {
    ".yaml": _read_yaml, ".yml": _read_yaml,
    ".json": lambda text: [json.loads(text)],
    ".toml": lambda text: [tomllib.loads(text)],
    ".ini": _read_ini, ".cfg": _read_ini, ".conf": _read_ini,
    ".properties": _read_lines, "env": _read_lines, "env.txt": _read_lines,
    ".tf": _read_terraform,
}


# ── Render ──────────────────────────────────────────────────────────────────


def _add_render(package: _Package, repo: str, in_repository: str | None) -> list[str]:
    """Add the Render blueprint of the project (``in_repository``: the repository's own); returns the files."""
    from besser.utilities.buml_code_builder.common import safe_var_name
    from besser.utilities.web_modeling_editor.backend.services.deployment import chatbot_blueprint, render_blueprint

    present = [text for text in (in_repository, package.text("render.yaml")) if text]
    if not all(render_blueprint.is_managed(text) or chatbot_blueprint.is_chatbot_blueprint(text) for text in present):
        raise _Refused("--render: there is already a render.yaml that BESSER did not write, and it is not replaced: "
                       "push without --render, or remove that file first")

    agents = package.models.of_kind("agent") if package.models else []
    if len(agents) == 1 and os.path.isfile(package.path(f"{safe_var_name(agents[0].model.name, lowercase=False)}.py")) \
            and os.path.isfile(package.path("config.yaml")):
        suffix = next((match[1] for match in map(chatbot_blueprint.CHATBOT_NAME_RE.search, present) if match), None)
        chatbot_blueprint.add_chatbot_deployment_configs(package.staged, repo, agents[0].model, service_suffix=suffix)
        return ["render.yaml"]
    suffix = next(filter(None, map(render_blueprint.existing_suffix, present)), None)
    try:
        layout = render_blueprint.detect_layout(package.staged)
        files, _names = render_blueprint.deploy_files(layout, repo, suffix)
    except render_blueprint.LayoutRefused as refused:
        why = {
            "no_requirements": f"{refused.detail} has no requirements.txt beside it",
            "not_fastapi": f"this is a {refused.detail} project",
            "no_backend": "there is no FastAPI backend here (a main_api.py beside a requirements.txt)",
            "several_backends": f"there are several backends here ({refused.detail}); push the folder of one",
            "several_frontends": f"there are several frontends here ({refused.detail}); push the folder of one",
            "agents": "this web application has agents",
            "no_fastapi_app": f"{refused.detail} creates no FastAPI application",
            "accounts": "people sign in to this app, and Render's free plan deletes its database, accounts included, "
                        "each time it sleeps, restarts or is published again: run it on a server of your own, or "
                        "generate it with --option accounts=false, and without a login component on its pages (everybody "
                        "who has the address can then read and change its data)",
        }.get(refused.reason, str(refused))
        raise _Refused(f"--render: {why}. {_RENDER_SUPPORTS}") from None
    for path in filter(None, (layout.backend_dir, layout.frontend_dir, layout.frontend_out)):
        if not _PLAIN_PATH_RE.fullmatch(path):
            raise _Refused(f"--render: rename the folder {path!r}: its name goes into Render's commands, and may hold "
                           "letters, digits and . _ - only")
    for path, content in files.items():
        package.write(path, content)
    if layout.frontend_dir is None:
        package.warnings.append("there is no frontend here: Render runs the API alone")
    return list(files)


# ── the push ────────────────────────────────────────────────────────────────


def _add_readme(package: _Package, owner: str, repo: str, branch: str, new: bool) -> None:
    """Put the "Built with BESSER" block in the README sent; only a repository with no commit gets one
    that DIR does not have."""
    from besser.utilities.provenance import add_readme_block, readme_about, readme_besser_block
    from besser.utilities.web_modeling_editor.backend.services.deployment import repo_model

    source = f"{repo_model.MODEL_DIR}/{repo_model.DOMAIN_SOURCE}"
    project = repo_model.project_of(package.export) if package.export else {}
    description = project.get("description")
    add_readme_block(
        package.staged,
        readme_besser_block(owner, repo, branch, model_source=source if os.path.isfile(package.path(source)) else None,
                            has_trace=bool(project.get("trace")), has_run_records=False),
        title=repo if new else None, about=readme_about(None if description == _NO_DESCRIPTION else description, "Generated"),
    )


def _dry_run(args: argparse.Namespace, owner: str, repo: str, package: _Package, data: dict[str, Any]) -> Result:
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.github_sync import run_seed

    if args.render:
        _add_render(package, repo, None)
    if args.create:
        _add_readme(package, owner, repo, args.branch or _NEW_BRANCH, new=True)
    files = package.all_files()
    branch = args.branch
    base, held = run_seed(str(package.folder), owner, repo)
    gone = sorted(package.gone(held or {}))
    if not base and not args.create:
        package.warnings += [_second_time(package, args.repository, other)
                             for other, _ in _pushed_from(package, owner, repo)[:1]]
    data.update(branch=branch, would_send=files, would_delete=gone)
    if args.pull_request:
        where = f"a new branch{f' {branch}' if branch else ''}, with a pull request"
    else:
        where = f"branch {branch}" if branch else "its default branch"
    created = f" (created, {'public' if args.public else 'private'})" if args.create else ""
    lines = [f"dry run: would send {plural(len(files), 'file')} to {args.repository}{created}, {where}:",
             *(f"  {path}" for path in files)]
    if gone:
        lines += ["and delete there, as the last push sent them and they are gone from the folder:",
                  *(f"  {path}" for path in gone)]
    lines += _skipped_lines(package.skipped)
    return Result("push", data=data, warnings=package.warnings, text="\n".join(lines))


def _send(args: argparse.Namespace, owner: str, repo: str, package: _Package, token: str,
          data: dict[str, Any]) -> Result:
    import asyncio

    import httpx

    from besser.utilities.web_modeling_editor.backend.services.deployment.github_service import (
        create_github_service, github_error_message,
    )

    push = _Push(args, owner, repo, package, create_github_service(token), data)
    try:
        with stdout_to_stderr():
            return asyncio.run(push.run())
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        message = f"GitHub refused the request ({status}): {github_error_message(exc).rstrip('.')}"
        if status == 401:
            message = "GitHub does not accept the token: it is wrong, expired or revoked"
        elif status in (403, 404) and "rate limit" not in message.lower():
            message += (f". The token must be able to write to {args.repository}: 'Contents' (and 'Pull requests' for "
                        "--pull-request, 'Administration' for --create) on a fine-grained token, the 'repo' scope on "
                        "a classic one")
        elif 300 <= status < 400:
            message = f"{args.repository} was renamed or moved: use its new name"
        cause: BaseException = exc
    except httpx.RequestError as exc:
        message, cause = f"GitHub cannot be reached: {str(exc) or type(exc).__name__}", exc
    except json.JSONDecodeError as exc:
        message, cause = "the answer is not GitHub's: a proxy or a sign-in page may be in the way", exc
    except RuntimeError as exc:  # the client's own refusals, as for a repository with too many files
        message, cause = str(exc), exc
    except _Refused as exc:
        message, cause = str(exc), exc
    except KeyboardInterrupt as exc:
        message, cause = "interrupted: the push may be partly done, and can be run again", exc
    if push.done:
        message += f". {push.done}"
    exit_code = cause.exit_code if isinstance(cause, _Refused) else EXIT_FAILED
    raise _Refused(message, exit_code) from cause


class _Push:
    """One push to a repository."""

    def __init__(self, args: argparse.Namespace, owner: str, repo: str, package: _Package, github: GitHubService,
                 data: dict[str, Any]):
        self.args, self.owner, self.repo = args, owner, repo
        self.package, self.github, self.data = package, github, data
        self.done = ""  # what a push that fails has left on GitHub, and how to go on from there

    async def run(self) -> Result:
        from besser.utilities.web_modeling_editor.backend.services.deployment import repo_model
        from besser.utilities.web_modeling_editor.backend.services.spec_driven.github_sync import run_seed

        args, github, package = self.args, self.github, self.package
        default = await self._default_branch()
        login = await self._check_owner() if args.create else None

        # ``target`` is what the push ends up in; ``head`` its commit, None for a branch that is not there yet.
        target = default if args.pull_request or not args.branch else args.branch
        branch = (args.branch or f"besser/update-{uuid.uuid4().hex[:8]}") if args.pull_request else target
        default_head = None if args.create else await github.get_branch_head(self.owner, self.repo, default)
        head = default_head if target == default or args.create else \
            await github.get_branch_head(self.owner, self.repo, target)
        new = args.create or not (head or default_head or await github.get_branches(self.owner, self.repo))
        if args.pull_request:
            if head is None:
                raise _Refused(f"{args.repository} has no commit to open a pull request against: push without "
                               "--pull-request")
            if args.branch and (args.branch == default
                                or await github.get_branch_head(self.owner, self.repo, args.branch)):
                raise _Refused(f"--pull-request makes a new branch, and {args.branch} is already one: choose another "
                               "name with --branch")
        start = head or default_head  # what the branch holds, or will be made from
        if start is None and not new:
            raise _Refused(f"{args.repository} has no {default} branch to make {branch} from: name a branch that "
                           "exists with --branch")
        base, held = run_seed(str(package.folder), self.owner, self.repo)
        if not (base and start and await self._holds(start, base)):
            base = held = None
        held = held or {}
        for other, commit in _pushed_from(package, self.owner, self.repo) if start and not base else ():
            if await self._holds(start, commit):
                raise _Refused(f"nothing was sent: {_second_time(package, args.repository, other)}", EXIT_FAILED)

        if args.render:
            current = await github.get_file_content(self.owner, self.repo, "render.yaml", ref=start) if start else None
            _add_render(package, self.repo, current and current.get("content"))
        if package.drawn and start:
            from besser.utilities.web_modeling_editor.backend.services.converters.layout_adoption import adopt_project

            saved = await repo_model.read_project_file(github, self.owner, self.repo, repo_model.MODEL_FILE, base or start)
            if saved:
                package.export = repo_model.with_project(package.export, adopt_project(
                    repo_model.project_of(saved), repo_model.project_of(package.export)))
        if package.export:
            export = await repo_model.attribute_new_elements(
                github, self.owner, self.repo, package.export, login=login, ref=base or start, branch=target)
            _write_model(package.staged, export)
        _add_readme(package, self.owner, self.repo, target, new)
        if start:
            current = await github.get_tree_entries(self.owner, self.repo, base or start)
            holder = target if head else default
            self._refuse_deleting(current, held, holder)
            if not base and not args.pull_request:
                await self._refuse_replacing(current, start, holder)

        files = package.all_files()
        self.data.update(branch=branch, url=f"https://github.com/{self.owner}/{self.repo}")
        visibility = f" (new, {'public' if args.public else 'private'})" if args.create else ""
        where = "its default branch" if args.create and not args.branch else f"branch {branch}"
        announce(f"Sending {plural(len(files), 'file')} to {self.owner}/{self.repo}{visibility}, {where}")
        if args.create:
            created = await github.create_repository(self.repo, description="Generated by BESSER",
                                                     is_private=not args.public)
            self.data["created"] = True
            self.done = f"{args.repository} was created: push to it again without --create"
            if not args.branch and created.get("default_branch", default) != default:  # an account can choose its name
                default = target = branch = created["default_branch"]
                _add_readme(package, self.owner, self.repo, target, new)

        gone = package.gone(held)
        message = (args.message or ("Add the project" if new or not base else "Update the project")).strip()
        outcome = await github.push_directory_to_repo(
            self.owner, self.repo, package.staged,
            commit_message=repo_model.with_origin(message, repo_model.ORIGIN_CLI),
            branch=branch, base_commit_sha=base or start, keep_path=lambda path: path not in gone,
            model_merge=repo_model.ModelMerge(export) if package.export else None,
            base_hashes={path: digest for path, digest in held.items() if digest},
        )
        # A first commit made through the contents API is not among the files counted as uploaded.
        sent = files if new else outcome["uploaded_files"]
        removed, status = outcome["deleted_files"], outcome["status"]
        if status != "conflict" and not sent and not removed and (head or args.pull_request):
            status = "unchanged"
        if args.pull_request:
            if status == "unchanged":
                await github.delete_branch(self.owner, self.repo, branch)
                outcome["commit_sha"], branch = start, target
            else:
                self.done = (f"Branch {branch} was pushed: open its pull request at "
                             f"{self.data['url']}/compare/{target}...{branch}")
                pull_request = await github.create_pull_request(
                    self.owner, self.repo, head=branch, base=target, title=message.partition("\n")[0],
                    body=repo_model.pull_request_body([], sent + removed, opened_from="command line"))
                status, self.data["pull_request"] = "pull_request", pull_request["html_url"]
        self.data.update(branch=branch, status=status, created=args.create, sent=sent, removed=removed, commit=outcome["commit_sha"])
        package.warnings += outcome["warnings"]
        await self._add_topic(repo_model.BESSER_TOPIC)
        # A pull request may never be merged: it does not take the place of a commit the branch holds.
        if status in ("pushed", "merged") or (status == "unchanged" and not args.pull_request) \
                or (status == "pull_request" and not base):
            self._record(outcome["own_commit_sha"])
        if status == "conflict":
            self.data["conflict_branch"] = outcome["conflict_branch"]
            return failure(
                "push", f"the commits made on {branch} since the last push change the same lines as yours, so nothing "
                        f"was merged: {branch} is as it was and your push is on {outcome['conflict_branch']}. Open a "
                        f"pull request to resolve it: {self.data['url']}/compare/{branch}...{outcome['conflict_branch']}",
                EXIT_FAILED, self.data)
        return self._report(status, branch, default, len(files))

    async def _default_branch(self) -> str:
        """The repository's default branch; for one about to be created, the branch it will most likely get."""
        import httpx

        try:
            default = await self.github.get_default_branch(self.owner, self.repo)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404:
                raise
            if not self.args.create:
                raise _Refused(f"{self.args.repository}: no such repository, or the token cannot see it; add --create "
                               "to create it") from None
            return self.args.branch or _NEW_BRANCH
        if self.args.create:
            raise _Refused(f"{self.args.repository} already exists: push to it without --create")
        return default

    async def _check_owner(self) -> str:
        login = (await self.github.get_authenticated_user())["login"]
        if login.lower() != self.owner.lower():
            raise _Refused(f"--create makes a repository in the account of the token, which is {login}, not "
                           f"{self.owner}: create {self.args.repository} on GitHub first, then push without --create")
        return login

    async def _holds(self, head: str, commit: str) -> bool:
        """Whether ``commit`` is in the history of ``head``."""
        import httpx

        if head == commit:
            return True
        try:
            compared = await self.github.compare_commits(self.owner, self.repo, commit, head)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:  # no such commit any more
                return False
            raise
        return compared["status"] in ("ahead", "identical")

    def _refuse_deleting(self, current: Iterable[str], held: Iterable[str], branch: str) -> None:
        """Refuse a file where the branch has a folder of that name, or the reverse: git would drop what is there.
        Not when it is of the last push (``held``)."""
        sent = set(self.package.all_files())
        folders = {folder for path in sent for folder in _folders_of(path)}
        lost = sorted(path for path in set(current) - set(held) if path in folders or sent & _folders_of(path))
        if lost:
            raise _Refused(
                f"nothing was sent: a file of {self.package.name} has the name of a folder in {branch} of "
                f"{self.args.repository}, or the reverse, and would delete {_listed(lost)}: rename yours", EXIT_FAILED)

    async def _refuse_replacing(self, current: dict[str, dict[str, str]], head: str, branch: str) -> None:
        """Refuse a push that would replace files of the branch it did not start from: they may be someone's work."""
        from besser.utilities.web_modeling_editor.backend.services.deployment import repo_model
        from besser.utilities.web_modeling_editor.backend.services.deployment.github_service import git_blob_sha

        differing = []
        for path in self.package.all_files():
            content = Path(self.package.path(path)).read_bytes()
            if path not in current or current[path]["sha"] == git_blob_sha(content) or path == repo_model.LINK_FILE:
                continue
            if path == repo_model.MODEL_FILE:
                theirs = await self.github.get_file_content(self.owner, self.repo, path, ref=head)
                if repo_model.same_model_file(theirs and theirs.get("content"), content):
                    continue
            differing.append(path)
        if differing:
            raise _Refused(
                f"nothing was sent: {branch} of {self.args.repository} holds other versions of "
                f"{plural(len(differing), 'file')} ({_listed(differing)}), and {self.package.name} has no record of a "
                "push that is in that branch, so they may be someone's work. Add --pull-request to propose yours "
                "instead", EXIT_FAILED)

    async def _add_topic(self, topic: str) -> None:
        import httpx

        try:
            await self.github.add_topic(self.owner, self.repo, topic)
        except httpx.HTTPError:
            self.package.warnings.append(f"the '{topic}' topic could not be set on the repository: the web editor lists "
                                         "repositories that have it first")

    def _record(self, commit: str) -> None:
        """Record in DIR the commit it matches now: the next push starts from it."""
        from besser.utilities.web_modeling_editor.backend.services.deployment.github_service import content_hash
        from besser.utilities.web_modeling_editor.backend.services.deployment.repo_model import is_model_path
        from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import GITHUB_SOURCE_FILENAME
        from besser.utilities.web_modeling_editor.backend.services.spec_driven.workspace_tree import write_run_json

        own = set(self.package.files)
        # Not the README and the Render files the push added: DIR never had them, so it cannot have deleted them.
        paths = {path: content_hash(Path(self.package.path(path)).read_bytes())
                 for path in self.package.all_files() if path in own or is_model_path(path)}
        record = {"owner": self.owner, "repo": self.repo, "commitSha": commit, "paths": paths}
        try:
            write_run_json(str(self.package.folder / GITHUB_SOURCE_FILENAME), record)
        except OSError as exc:
            self.package.warnings.append(f"the push is done, but its commit could not be recorded in "
                                         f"{self.package.name} ({exc}): the next push will not know it")

    def _report(self, status: str, branch: str, default: str, total: int) -> Result:
        from besser.utilities.web_modeling_editor.backend.services.deployment.render_blueprint import RENDER_DEPLOY_URL

        data, warnings = self.data, self.package.warnings
        url = data["url"]
        changes = f"{plural(len(data['sent']), 'file')} added or changed"
        if data["removed"]:
            changes += f", {len(data['removed'])} deleted"
        if status == "unchanged":
            brief = f"{url} is up to date, branch {branch}: {plural(total, 'file')} unchanged"
        elif status == "pull_request":
            brief = f"Opened {data['pull_request']} ({changes})"
        else:
            brief = f"Pushed to {url}, branch {branch}: {changes}"
        if status == "merged":
            warnings.append(f"{branch} had commits made since your last push: they were merged with yours, and "
                            f"{self.package.name} does not have them")
        lines = [brief]
        if self.args.render:
            data["render_url"] = f"{RENDER_DEPLOY_URL}?repo={url}"
            lines.append(f"To deploy it on Render, open {data['render_url']}")
            brief += f"\nTo deploy it on Render, open {data['render_url']}"
            if status == "pull_request" or branch != default:
                warnings.append(f"Render deploys the default branch, {default}: merge {data['branch']} first")
        lines += _skipped_lines(self.package.skipped)
        return Result("push", data=data, warnings=warnings, text="\n".join(lines), brief=brief)


def _folders_of(path: str) -> set[str]:
    return {folder.as_posix() for folder in PurePosixPath(path).parents}


def _listed(items: list[str], separator: str = ", ") -> str:
    more = len(items) - _SHOWN
    return separator.join(items[:_SHOWN]) + (f" and {more} more" if more > 0 else "")


def _reasons(skipped: list[dict[str, str]]) -> list[str]:
    return [f"{entry['path']}: {entry['reason']}" for entry in skipped]


def _skipped_lines(skipped: list[dict[str, str]]) -> list[str]:
    if not skipped:
        return []
    more = len(skipped) - _SHOWN
    return ["Left out:", *(f"  {line}" for line in _reasons(skipped[:_SHOWN])), *([f"  and {more} more"] if more > 0 else [])]
