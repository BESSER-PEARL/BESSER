"""The BESSER files inside a project's GitHub repository.

One layout for every path that writes or reads a repo (the GitHub sidebar
save, the Spec-Driven push, continue-from-GitHub, the repo browser):

- ``buml/diagrams.json``: the project's model, a V2 project-export envelope.
  It is the only model file; ``besser-project.json`` is the legacy name the
  sidebar used and is still read.
- ``buml/domain_model.py``, ``buml/gui_model.py``, ``buml/agent_model_<agent>.py``:
  the same model as B-UML Python source, for people reading the repo. Never
  read back. Other files under ``buml/`` are the repo's own.
- ``.besser/project.json``: which BESSER project the repo belongs to, so any
  browser that opens the repo finds its project again.

Commits BESSER makes carry a ``BESSER-Origin`` trailer, which is how the
history tells the agent's and the editor's commits from a person's.
"""

import asyncio
import fnmatch
import json
import logging
import os
import re
import uuid
from typing import Any, Iterable, Iterator, Mapping, NamedTuple, Optional

import httpx

from besser.generators.web_app.web_app_generator import agent_slug
from besser.spec_driven_agent.pipeline.constants import EXCLUDED_OUTPUT_NAMES
from besser.spec_driven_agent.planning.model_change import describe_model_change, model_summary
from besser.spec_driven_agent.state import agent_trace
from besser.utilities.app_name import is_default_name
from besser.utilities.buml_code_builder import (
    agent_model_to_code,
    domain_model_to_code,
    gui_model_to_code,
)
from besser.utilities.web_modeling_editor.backend.models.project import ProjectInput
from besser.utilities.web_modeling_editor.backend.services.deployment.model_attribution import (
    ATTRIBUTION_KEY,
    attribute_project,
    with_well_formed_records,
    without_records,
)
from besser.utilities.web_modeling_editor.backend.services.deployment.model_merge import (
    MergeConflict,
    merge_documents,
)
from besser.utilities.web_modeling_editor.backend.services.validators.legacy_format import (
    is_legacy_v3_model,
    project_holds_legacy_diagrams,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.model_assembly import (
    assemble_models_from_project,
    class_diagram_model,
    diagram_sha256,
    generation_class_diagram,
)
from besser.utilities.provenance import get_besser_version, get_build_sha
from besser.utilities.secret_redaction import redact_credentials
from besser.utilities.web_modeling_editor.backend.settings import get_settings
from besser.utilities.workspace_fs import is_plain_entry, is_plain_file, read_plain_text, walk_plain, write_atomic_plain

logger = logging.getLogger(__name__)

MODEL_DIR = "buml"
MODEL_FILE = f"{MODEL_DIR}/diagrams.json"
LEGACY_PROJECT_FILE = "besser-project.json"
LINK_FILE = ".besser/project.json"
GITATTRIBUTES_FILE = ".gitattributes"
# Diagrams the link file lists; ``diagrams.json`` holds them all.
_MAX_LINKED_DIAGRAMS = 100
# The old editor sidebar saved the project as ``<dir>/<project-name>.json``.
# Each candidate costs a read, so a repo full of JSON files is capped.
_MAX_SAVED_PROJECT_CANDIDATES = 10
_NOT_SAVED_PROJECT_NAMES = frozenset({"package.json", "package-lock.json", "tsconfig.json"})
_NOT_SAVED_PROJECT_DIRS = frozenset({MODEL_DIR, ".besser", ".git", "node_modules"})
# Git's modes for a file: plain and executable (not a link or a submodule).
REGULAR_FILE_MODES = frozenset({"100644", "100755"})
# What a repo holds besides an app: BESSER's own files and the usual project files.
_NOT_APP_CODE_DIRS = frozenset({MODEL_DIR, ".besser", ".agent-trace", ".git", ".github"})
_NOT_APP_CODE_FILES = (
    "readme*", "license*", "changelog*", "agents.md", "claude.md", ".gitignore", ".gitattributes",
    ".besser_*", "besser_generation.md", "render.yaml", LEGACY_PROJECT_FILE,
)
# The B-UML sources BESSER generates under ``MODEL_DIR``.
DOMAIN_SOURCE = "domain_model.py"
GUI_SOURCE = "gui_model.py"
AGENT_SOURCE_PREFIX = "agent_model_"
LINK_SCHEMA_VERSION = 1
# GitHub topic set on every repo BESSER pushes, so the repo browser can list
# a user's BESSER repos without opening each one.
BESSER_TOPIC = "besser"
ORIGIN_TRAILER = "BESSER-Origin"
RUN_TRAILER = "BESSER-Run"
ORIGIN_AGENT = "spec-driven-agent"
ORIGIN_EDITOR = "editor"
ORIGIN_CLI = "cli"
# The agent diagram's config.yaml text (frontend ``ProjectDiagram``, shared/types/project.ts).
AGENT_CONFIG_YAML_FIELDS = ("configYaml", "agentConfigCustomYaml")
# Files a pull request description lists before "and N more".
PULL_REQUEST_FILE_LIMIT = 30
# In place of a diff: a version that cannot be built is not a version with no classes.
VERSION_NOT_COMPARED = "class diagram not compared: one version could not be read"


_TRAILER_VALUE_LIMIT = 100


def _trailer_value(value: object) -> str:
    """One line: control characters (line breaks included) become spaces, length is capped."""
    return "".join(" " if ord(c) < 32 or ord(c) == 127 else c for c in str(value)).strip()[:_TRAILER_VALUE_LIMIT]


def with_origin(message: str, origin: str,
                ai_headers: "Optional[Mapping[str, str] | Iterable[tuple[str, str]]]" = None) -> str:
    """``message`` with its trailers: the ``ai_headers`` (``AI-Model`` etc.; pairs when a name repeats),
    then ``BESSER-Origin`` last, which marks a BESSER commit."""
    pairs = ai_headers.items() if isinstance(ai_headers, Mapping) else ai_headers or ()
    trailers = [f"{name}: {_trailer_value(value)}" for name, value in pairs if value]
    trailers.append(f"{ORIGIN_TRAILER}: {_trailer_value(origin)}")
    return f"{message.rstrip()}\n\n" + "\n".join(trailers)


def commit_origin(message: str) -> Optional[str]:
    """The ``BESSER-Origin`` of a commit message, or None for a person's commit."""
    return commit_trailer(message, ORIGIN_TRAILER)


def commit_trailer(message: str, name: str) -> Optional[str]:
    """The value of the trailer ``name`` in a commit message's trailer block (its last paragraph), or None."""
    paragraphs = message.replace("\r\n", "\n").rstrip().split("\n\n")
    if len(paragraphs) < 2:
        return None
    prefix = f"{name}:"
    for line in reversed(paragraphs[-1].splitlines()):
        if line.startswith(prefix):
            return line[len(prefix):].strip() or None
    return None


def project_of(export: dict) -> dict:
    """The project inside a V2 export envelope, or ``export`` itself when it is a bare project."""
    inner = export.get("project")
    return inner if isinstance(inner, dict) else export


def with_project(export: dict, project: dict) -> dict:
    """``export`` holding ``project`` in place of its own (see ``project_of``)."""
    return {**export, "project": project} if isinstance(export.get("project"), dict) else project


# Project sidecars generation never sees, kept only as the editor sent them.
_EDITOR_PROJECT_SIDECARS = ("assistantConversation", "assistantUsage")


def in_editor_envelope(run_export: dict, editor_export: Optional[dict]) -> dict:
    """A run's model-synced project inside the envelope the editor sent (trace, versions), with the
    editor's assistant conversation and usage. These come from ``editor_export`` alone, so what the
    user left out stays out; the run's own ``trace`` (a generation-request field) is dropped."""
    editor = editor_export if isinstance(editor_export, dict) else {}
    editor_project = project_of(editor)
    project = {k: v for k, v in project_of(run_export).items() if k not in ("trace", *_EDITOR_PROJECT_SIDECARS)}
    project.update({k: editor_project[k] for k in _EDITOR_PROJECT_SIDECARS if k in editor_project})
    _take_planned_diagrams(project, editor_project)
    return with_project(editor, project) if isinstance(editor.get("project"), dict) else project


def _take_planned_diagrams(project: dict, editor_project: dict) -> None:
    """Give ``project`` the editor's Component diagrams when one was planned by a run (``plannedBy``).

    The editor adds it during the run, so the run's export, which is the project as the run received
    it, lacks that diagram and the user's edits to it. The run reads no other Component diagram.
    """
    ours, theirs = project.get("diagrams"), editor_project.get("diagrams")
    if not isinstance(ours, dict) or not isinstance(theirs, dict):
        return
    # The editor leaves out a type with no content: the user deleted the only one.
    components = theirs.get("ComponentDiagram") or []
    if not any(isinstance(diagram, dict) and diagram.get("plannedBy")
               for diagram in [*(ours.get("ComponentDiagram") or ()), *components]):
        return
    project["diagrams"] = {**ours, "ComponentDiagram": components}
    index = (editor_project.get("currentDiagramIndices") or {}).get("ComponentDiagram", 0)
    project["currentDiagramIndices"] = {**(project.get("currentDiagramIndices") or {}), "ComponentDiagram": index}


async def read_project_file(github, owner: str, repo: str, path: str, ref: str) -> Optional[dict]:
    """``path`` at ``ref`` when it holds a BESSER project, else None."""
    try:
        file_data = await github.get_file_content(owner, repo, path, ref=ref)
        document = json.loads(file_data["content"]) if file_data and file_data.get("content") else None
    except (ValueError, RecursionError):
        return None
    return document if is_besser_project(document) else None


async def attribute_new_elements(
    github, owner: str, repo: str, export: Optional[dict],
    *, login: Optional[str] = None, ref: Optional[str] = None, branch: str = "main", model_path: Optional[str] = None,
) -> Optional[dict]:
    """``export`` with the classes and members it adds over the repo's model credited to the signed-in user.

    ``ref`` is the commit ``export`` was derived from, else the head of ``branch``.
    The credit is not worth a failed save. When GitHub does not answer, ``export`` goes
    with its well-formed records. When the repo's model cannot be read, it goes with none:
    nothing backs them, and a model file anyone can break must not unlock a forged credit.
    """
    if not is_besser_project(export):
        return export
    try:
        login = login or (await github.get_authenticated_user()).get("login")
        base = None
        for path in (MODEL_FILE, model_path or LEGACY_PROJECT_FILE):
            file_data = await github.get_file_content(owner, repo, path, branch=branch, ref=ref)
            if file_data and file_data.get("content"):
                base = json.loads(file_data["content"])
                break
        if base is None:  # An older editor may have saved it elsewhere: all of it is not new.
            commit = ref or await github.get_branch_head(owner, repo, branch)
            for path in saved_project_candidates(await github.get_tree_entries(owner, repo, commit) if commit else ()):
                base = await read_project_file(github, owner, repo, path, commit)
                if base is not None:
                    break
    except httpx.HTTPError:
        logger.warning("GitHub did not answer for the model of %s/%s; new elements are not credited",
                       owner, repo, exc_info=True)
        return with_project(export, with_well_formed_records(project_of(export)))
    # RuntimeError: a model nested too deep to parse (RecursionError), or a tree too large to list.
    except (ValueError, RuntimeError):
        logger.warning("Could not read the model of %s/%s; this save credits nobody", owner, repo, exc_info=True)
        return with_project(export, without_records(project_of(export)))
    if not login:
        logger.warning("GitHub named no user for %s/%s; new elements are not credited", owner, repo)
        return with_project(export, with_well_formed_records(project_of(export)))
    project = project_of(export)
    return with_project(export, attribute_project(project, project_of(base) if is_besser_project(base) else None, login))


def link_record(export: dict, sources: Optional[Mapping[str, str]] = None) -> dict:
    """The ``.besser/project.json`` content for ``export``: the project, and each of its diagrams
    with the B-UML source written from it (``sources``: diagram id -> repo path)."""
    project = project_of(export)
    return {
        "schemaVersion": LINK_SCHEMA_VERSION,
        "projectId": project.get("id"),
        "projectName": project.get("name"),
        # The editor fills in "New_Project"; a name nobody changed names no app.
        "name_is_default": is_default_name(project.get("name")),
        "model": MODEL_FILE,
        "diagrams": [{**entry, "buml_source": (sources or {}).get(entry["id"])} for entry in project_diagrams(export)],
    }


def project_diagrams(export: dict) -> list[dict]:
    """Each diagram of ``export`` as ``{type, id, title, sha256}``; the hash is the one a run records."""
    entries = [{"type": diagram_type, "id": diagram.get("id"), "title": diagram.get("title"),
                "sha256": diagram_sha256(diagram.get("model"))} for diagram_type, diagram in _each_diagram(export)]
    return entries[:_MAX_LINKED_DIAGRAMS]


def _each_diagram(export: dict) -> Iterator[tuple[str, dict]]:
    diagrams = project_of(export).get("diagrams")
    for diagram_type, value in (diagrams.items() if isinstance(diagrams, dict) else ()):
        for diagram in (value if isinstance(value, list) else [value]):
            if isinstance(diagram, dict):
                yield diagram_type, diagram


def holds_changes(before: dict, theirs: dict, ours: dict) -> bool:
    """Whether the diagrams of ``ours`` hold everything ``theirs`` changed since ``before``: merging them adds nothing."""
    def models(export: dict) -> dict:
        found = {}
        for diagram_type, diagram in _each_diagram(export):
            found.setdefault(diagram_type, []).append({"id": diagram.get("id"), "model": diagram.get("model")})
        return found

    # Compared as stored: the repo copy has its credentials redacted.
    own = models(redact_credentials(ours, yaml_fields=AGENT_CONFIG_YAML_FIELDS)[0])
    try:
        return merge_documents(models(before), own, models(theirs)) == own
    except (MergeConflict, RecursionError):
        return False


# v3 elements the v4 editor keeps as fields of another element, or drops: their ids are gone after an upgrade.
_FOLDED_IN_V4 = re.compile(r"Attribute[A-Z]|NNSectionTitle|AgentIntentDescription|AgentStateTransition$")


def missing_elements(theirs: dict, ours: dict) -> list[str]:
    """The names of what the diagrams of ``theirs`` hold and those of ``ours`` do not, compared by id.

    A member goes by ``Class.member``, a nameless association by its two ends, any other nameless
    element by what holds it. Only the outermost of nested missing elements is named.
    """
    known = {diagram["id"] for _, diagram in _each_diagram(ours) if isinstance(diagram.get("id"), str)}
    for _, diagram in _each_diagram(ours):
        known.update(item["id"] for item, _ in _elements(diagram.get("model")))
    missing = {}
    for diagram_type, diagram in _each_diagram(theirs):
        title = _one_line(diagram.get("title")) or diagram_type
        elements = _elements(diagram.get("model"), known)
        if not elements:
            continue
        if not isinstance(diagram.get("id"), str) or diagram["id"] not in known:
            missing[title] = None
            continue
        is_v3 = is_legacy_v3_model(diagram.get("model"), diagram_type)
        names = {item["id"]: _own_name(item) for item, _ in elements}
        for item, holder in elements:
            if item["id"] in known or (is_v3 and _FOLDED_IN_V4.search(str(item.get("type")))):
                continue
            ends = [names.get(end) for end in (item.get("source"), item.get("target")) if isinstance(end, str)]
            name = names[item["id"]] or (" - ".join(ends) if len(ends) == 2 and all(ends) else "")
            missing[".".join(filter(None, (holder, name))) or title] = None
    return list(missing)


def _elements(model: Any, known: Optional[set] = None) -> list[tuple[dict, str]]:
    """Each object with an id inside a diagram's ``model``, with the names of what holds it; nothing inside
    one whose id is not in ``known``. Not recursive: a repository's file may nest deeper than Python calls."""
    found = []
    stack = [(value, "") for value in reversed(list(model.values()))] if isinstance(model, dict) else []
    while stack:
        value, holder = stack.pop()
        if isinstance(value, dict):
            if isinstance(value.get("id"), str):
                found.append((value, holder))
                if known is not None and value["id"] not in known:
                    continue
                holder = ".".join(filter(None, (holder, _own_name(value))))
            value = list(value.values())
        if isinstance(value, list):
            stack.extend((inner, holder) for inner in reversed(value))
    return found


def _own_name(element: dict) -> str:
    data = element.get("data")
    return _one_line(element.get("name")) or (_one_line(data.get("name")) if isinstance(data, dict) else "")


def _one_line(text: Any) -> str:
    return " ".join(text.split())[:60] if isinstance(text, str) else ""


def run_model_record(export: Optional[dict], run: Optional[dict], source: str,
                     run_output: Optional[dict] = None) -> dict:
    """Whether the model pushed with a run is the one the run built: ``source`` says where the pushed
    model came from (``run_export`` or ``editor_export``); ``matches_run`` is None when the run
    recorded no diagrams; ``differing_diagrams`` lists the ids whose hash differs. ``run_output``: the
    run's model-synced export, whose diagrams replace the ones the run read before the sync."""
    run = run if isinstance(run, dict) else {}
    read = [d for d in run.get("input_diagrams") or () if isinstance(d, dict) and d.get("diagram_id")]
    built = {entry["id"]: entry["sha256"] for entry in project_diagrams(run_output or {})}
    pushed = {entry["id"]: entry["sha256"] for entry in project_diagrams(export or {})}
    differing = [d["diagram_id"] for d in read
                 if pushed.get(d["diagram_id"]) != built.get(d["diagram_id"], d.get("sha256"))]
    return {"run_id": run.get("run_id"), "source": source,
            "matches_run": (not differing) if read else None, "differing_diagrams": differing}


def write_run_model_record(workdir: str, record: dict) -> None:
    """Add ``record`` (:func:`run_model_record`) to the link file in ``workdir`` as ``run_model``."""
    path = os.path.join(workdir, *LINK_FILE.split("/"))
    text = read_plain_text(path, root=workdir)
    try:
        link = json.loads(text) if text else None
    except ValueError:
        link = None
    if isinstance(link, dict):
        write_atomic_plain(path, json.dumps({**link, "run_model": record}, indent=2), root=workdir)


# What an envelope says about the backend that wrote it; each write sets it again.
_WRITER_STAMP_KEYS = ("besserVersion", "besserBuild")


def _without_writer_stamp(document):
    """``document`` without the writer's stamp, which is no model change to merge."""
    if not isinstance(document, dict):
        return document
    return {key: value for key, value in document.items() if key not in _WRITER_STAMP_KEYS}


# Top-level envelope keys that change on every export or editor release, not with the model.
_EXPORT_STAMP_KEYS = ("exportedAt", "editorVersion", *_WRITER_STAMP_KEYS)


def same_model_file(old_text: Optional[str], new_content: bytes) -> bool:
    """Whether two ``diagrams.json`` contents differ only in when and by what they were exported."""
    try:
        old, new = json.loads(old_text or ""), json.loads(new_content)
    except (ValueError, RecursionError):
        return False
    if not (isinstance(old, dict) and isinstance(new, dict)):
        return False
    return ({k: v for k, v in old.items() if k not in _EXPORT_STAMP_KEYS}
            == {k: v for k, v in new.items() if k not in _EXPORT_STAMP_KEYS})


class ModelFiles(NamedTuple):
    """The model files of an export and whether its B-UML sources could be written."""
    files: dict[str, bytes]
    sources_built: bool


def model_files(project_export: Optional[dict]) -> dict[str, bytes]:
    """Every BESSER model file for ``project_export``, as repo path -> content.

    The B-UML ``.py`` exports are best effort: a model that fails to build
    still gets its ``diagrams.json`` and link file, with a logged warning.
    """
    return build_model_files(project_export).files


def build_model_files(project_export: Optional[dict]) -> ModelFiles:
    """:func:`model_files`, also saying whether the B-UML sources are among them."""
    if not isinstance(project_export, dict) or not project_export:
        logger.warning("No project export given; the repo gets no BESSER model files")
        return ModelFiles({}, False)

    # Agent diagrams carry the agent's runtime config (LLM keys, bot tokens, DB passwords).
    project_export, findings = redact_credentials(project_export, yaml_fields=AGENT_CONFIG_YAML_FIELDS)
    if findings:
        logger.warning("Redacted %d credential(s) from the model before writing it to the repo", findings)

    if isinstance(project_export.get("project"), dict):
        # The writer's own version, not the browser's cached one (often missing).
        project_export = {**_without_writer_stamp(project_export), "besserVersion": get_besser_version()}
        if get_build_sha():
            project_export["besserBuild"] = get_build_sha()
    files: dict[str, bytes] = {
        MODEL_FILE: json.dumps(project_export, indent=2, default=str).encode("utf-8"),
    }
    link = link_record(project_export)
    try:
        sources, from_diagrams = _buml_sources(project_export)
        files.update(sources)
        link = {**link_record(project_export, from_diagrams), "buml_sources_built": True}
    except Exception as exc:
        logger.warning("Could not export the B-UML model files; continuing without them", exc_info=True)
        # The exception's type only: its message can hold the model's own text.
        link = {**link, "buml_sources_built": False, "buml_export_error": type(exc).__name__}
    files[LINK_FILE] = json.dumps(link, indent=2).encode("utf-8")
    return ModelFiles(files, link["buml_sources_built"])


def _buml_sources(project_export: dict) -> tuple[dict[str, bytes], dict[str, str]]:
    """The B-UML sources, and the repo path written from each diagram (by diagram id)."""
    import tempfile

    assembled = assemble_models_from_project(ProjectInput.model_validate(project_of(project_export)))
    writers = []
    if assembled.domain_model is not None:
        writers.append((DOMAIN_SOURCE, assembled.domain_model, lambda path: domain_model_to_code(
            model=assembled.domain_model, file_path=path, emit_ids=get_settings().buml_emit_ids)))
    if assembled.gui_model is not None:
        writers.append((GUI_SOURCE, assembled.gui_model, lambda path: gui_model_to_code(
            model=assembled.gui_model, file_path=path, domain_model=assembled.domain_model)))
    if assembled.agent_model is not None:
        writers.append((f"{AGENT_SOURCE_PREFIX}{agent_slug(assembled.agent_model.name)}.py", assembled.agent_model,
                        lambda path: agent_model_to_code(assembled.agent_model, path)))

    sources: dict[str, bytes] = {}
    from_diagrams: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="besser_") as scratch:
        for name, model, write in writers:
            path = os.path.join(scratch, name)
            write(path)
            with open(path, "rb") as fh:
                sources[f"{MODEL_DIR}/{name}"] = fh.read()
            for read in assembled.diagrams:
                if read.model is model and read.diagram_id:
                    from_diagrams[read.diagram_id] = f"{MODEL_DIR}/{name}"
    return sources, from_diagrams


def write_model_files(workdir: str, project_export: Optional[dict]) -> None:
    """Write :func:`model_files` into ``workdir`` (a tree about to be pushed)."""
    for repo_path, content in model_files(project_export).items():
        target = os.path.join(workdir, *repo_path.split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "wb") as fh:
            fh.write(content)


# The tool an editor generation's Agent Trace record names.
EDITOR_TOOL_NAME = "BESSER Web Modeling Editor"
# A file of the repo's Agent Trace folder: a record or the index.
_SAFE_TRACE_FILE = re.compile(r"[A-Za-z0-9_-]{1,64}\.json")
# Record reads in flight at once: a repo gains one record per run, and GitHub limits bursts.
_RECORD_READS_AT_ONCE = 4


async def fetch_attribution_records(github, owner: str, repo: str, branch: str, workdir: str) -> bool:
    """Copy the repo's attribution state and Agent Trace folder into ``workdir``; False when they
    could not be read (a repo with none reads fine).

    A push that keeps the repo's other files must extend these, not replace them with
    ones that know only its own files. On failure nothing is copied, and the caller
    must not write records that would replace the repo's.
    """
    paths = [agent_trace.ATTRIBUTION_FILENAME]
    try:
        listing = await github.get_repository_contents(owner, repo, agent_trace.TRACE_DIRNAME, branch=branch)
    except httpx.HTTPStatusError as exc:
        if exc.response is None or exc.response.status_code != 404:
            logger.warning("Could not list %s in %s/%s", agent_trace.TRACE_DIRNAME, owner, repo, exc_info=True)
            return False
        listing = []
    except httpx.HTTPError:
        logger.warning("Could not list %s in %s/%s", agent_trace.TRACE_DIRNAME, owner, repo, exc_info=True)
        return False
    paths += [f"{agent_trace.TRACE_DIRNAME}/{entry['name']}" for entry in listing
              if entry.get("type") == "file" and _SAFE_TRACE_FILE.fullmatch(str(entry.get("name")))]
    reads = asyncio.Semaphore(_RECORD_READS_AT_ONCE)

    async def read(path: str):
        async with reads:
            return await github.get_file_content(owner, repo, path, branch=branch)

    try:
        found = await asyncio.gather(*(read(path) for path in paths))
    except (httpx.HTTPError, UnicodeDecodeError):
        logger.warning("Could not read the attribution records of %s/%s", owner, repo, exc_info=True)
        return False
    for path, file_data in zip(paths, found):
        if file_data and isinstance(file_data.get("content"), str):
            target = os.path.join(workdir, *path.split("/"))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            write_atomic_plain(target, file_data["content"], root=workdir, newline="")
    return True


def write_generation_record(workdir: str, generator: str, options: Mapping[str, object],
                            push_written: Iterable[str] = ()) -> Optional[str]:
    """Credit the files in ``workdir`` to ``generator`` (``push_written``: to ``besser_push``) and write
    the attribution state and ``.agent-trace/<id>.json``, whose run section is the generation's ledger
    entry; returns the generation id, or None (and no record) when attribution failed."""
    generation_id = uuid.uuid4().hex
    version = get_besser_version()
    pushed = set(push_written)
    files = list(agent_trace.iter_attributable_files(workdir, EXCLUDED_OUTPUT_NAMES))
    try:
        agent_trace.reconcile_workspace(workdir, agent_trace.generator_contributor(generator, version),
                                        EXCLUDED_OUTPUT_NAMES, [rel for rel in files if rel not in pushed])
        state = agent_trace.reconcile_workspace(
            workdir, agent_trace.generator_contributor(agent_trace.PUSH_CONTRIBUTOR, version),
            EXCLUDED_OUTPUT_NAMES, [rel for rel in files if rel in pushed])
        record = agent_trace.build_trace_record(workdir, state, run_id=generation_id, besser_version=version,
                                                base_generator=generator, excluded=EXCLUDED_OUTPUT_NAMES)
        record["tool"]["name"] = EDITOR_TOOL_NAME
        record["metadata"][agent_trace.METADATA_KEY]["run"] = {
            "kind": "generate", "run_id": generation_id, "generator": generator, "options": dict(options),
            "besser_version": version, "at": record["timestamp"],
        }
        agent_trace.write_trace_record(workdir, record, generation_id)
        agent_trace.anchor_attribution(workdir, generation_id)
    except Exception:
        logger.warning("The %s generation in %s got no attribution record", generator, workdir, exc_info=True)
        agent_trace.discard_attribution(workdir)
        return None
    return generation_id


def mark_generated(workdir: str, repo_paths: Iterable[str], repo_text: Optional[str] = None) -> None:
    """Mark ``repo_paths`` ``linguist-generated`` in ``workdir``'s ``.gitattributes``, so GitHub folds their diffs.

    ``repo_paths`` are root-level files, or root-level folders as ``<folder>/**``. Only paths present in ``workdir`` are
    marked, and a path a line already gives a ``linguist-generated`` setting is
    left as it is. Every existing line is kept: the run's own file, or ``repo_text`` (the
    repo's file) when the run holds none. The repo's file is written even when
    nothing is added, since the push would otherwise delete it as a file the run dropped.
    """
    target = os.path.join(workdir, GITATTRIBUTES_FILE)
    if os.path.lexists(target) and not is_plain_file(target, root=workdir):
        logger.warning("%s in the pushed tree is not a plain file; its attributes are left alone", GITATTRIBUTES_FILE)
        return
    # Read and written byte for byte (newline=""): the push compares the file with the repo's.
    text = read_plain_text(target, root=workdir, newline="")
    from_repo = text is None and repo_text is not None
    if text is None:
        text = repo_text or ""
    patterns = [fields[0] for fields in map(str.split, text.splitlines())
                if fields and not fields[0].startswith("#") and any(_sets_generated(a) for a in fields[1:])]
    missing = [path for path in repo_paths
               if not any(_matches_root_path(pattern, path) for pattern in patterns) and _present(workdir, path)]
    if not missing:
        if from_repo:
            write_atomic_plain(target, text, root=workdir, newline="")
        return
    eol = "\r\n" if "\r\n" in text else "\n"
    head = (text if text.endswith("\n") else text + eol) if text.strip() else ""
    added = "".join(f"/{path} linguist-generated=true{eol}" for path in missing)
    write_atomic_plain(target, head + added, root=workdir, newline="")


def _sets_generated(attribute: str) -> bool:
    """Whether a ``.gitattributes`` attribute sets, unsets or clears ``linguist-generated``."""
    return attribute.lstrip("-!").split("=", 1)[0] == "linguist-generated"


def _present(workdir: str, path: str) -> bool:
    """Whether a root-level file, or a ``<folder>/**`` folder, is in ``workdir`` (never through a link)."""
    if path.endswith("/**"):
        folder = os.path.join(workdir, path[:-len("/**")])
        return is_plain_entry(folder) and os.path.isdir(folder)
    return is_plain_file(os.path.join(workdir, path), root=workdir)


def _matches_root_path(pattern: str, path: str) -> bool:
    """Whether a ``.gitattributes`` pattern applies to a root-level file, or is a ``<folder>/**`` path itself."""
    if path.endswith("/**"):
        return pattern.lstrip("/") == path
    return _matches_root_file(pattern, path)


def _matches_root_file(pattern: str, name: str) -> bool:
    """Whether a ``.gitattributes`` pattern applies to ``name`` at the repo root (gitignore rules)."""
    if pattern.startswith("**/"):
        pattern = pattern[3:]
    elif pattern.startswith("/"):
        pattern = pattern[1:]
    return "/" not in pattern and fnmatch.fnmatchcase(name, pattern)


def summarize(project_export: dict) -> dict:
    """What a repo card shows about a model: name, diagrams per type, class count.

    ``legacy_format`` is True for a model pushed by an editor that predates the v4
    format: its classes cannot be counted here, and the editor upgrades it on open.
    """
    project = project_of(project_export)
    diagrams = project.get("diagrams") or {}
    counts = {
        kind: len(value) if isinstance(value, list) else 1
        for kind, value in diagrams.items()
        if value
    }
    classes = (_domain_summary(project_export) or {}).get("classes", {})
    return {
        "project_name": project.get("name") or "",
        "project_id": project.get("id"),
        "diagram_counts": counts,
        "class_count": len(classes),
        "class_names": sorted(classes)[:12],
        "legacy_format": project_holds_legacy_diagrams(project_export),
    }


def _domain_summary(project_export: dict) -> Optional[dict]:
    """``model_summary`` of the export's class diagram: ``{}`` when it has none, ``None`` when it cannot be built."""
    # Only the class diagram: assembling the whole project keeps going when it fails and another diagram survives.
    # The old sidebar's files have no ``createdAt``, and nothing here reads it.
    try:
        diagram = generation_class_diagram(ProjectInput.model_validate({"createdAt": "", **project_of(project_export)}))
        return model_summary(class_diagram_model(diagram)) if diagram is not None else {}
    except Exception:
        logger.warning("Could not build the domain model of a repo's diagrams.json", exc_info=True)
        return None


def describe_change(old_export: Optional[dict], new_export: dict) -> list[str]:
    """One line per class-diagram change between two versions of ``diagrams.json``, or ``VERSION_NOT_COMPARED``."""
    new = _domain_summary(new_export)
    old = {} if old_export is None else _domain_summary(old_export)
    if new is None or old is None:
        return [VERSION_NOT_COMPARED]
    return describe_model_change(old, new)


def is_model_path(path: str) -> bool:
    """True for a file BESSER writes from the model: ``diagrams.json``, the link file, the B-UML sources.

    Only the generated names count: a ``buml/seed_data.py`` someone wrote is the repo's own.
    """
    if path in (MODEL_FILE, LINK_FILE):
        return True
    directory, _, name = path.rpartition("/")
    return directory == MODEL_DIR and (
        name in (DOMAIN_SOURCE, GUI_SOURCE) or (name.startswith(AGENT_SOURCE_PREFIX) and name.endswith(".py"))
    )


def has_app_code(directory: str, model_path: Optional[str] = None) -> bool:
    """True when the repo in ``directory`` holds more than a saved model and the usual project files."""
    for root, dirs, files in walk_plain(directory):
        at_top = os.path.samefile(root, directory)
        if at_top:
            dirs[:] = [name for name in dirs if name not in _NOT_APP_CODE_DIRS]
        for name in files:
            if os.path.relpath(os.path.join(root, name), directory).replace(os.sep, "/") == model_path:
                continue
            if not (at_top and any(fnmatch.fnmatch(name.lower(), pattern) for pattern in _NOT_APP_CODE_FILES)):
                return True
    return False


def is_besser_project(document: object) -> bool:
    """True for a parsed model file: a V2 export envelope or a bare project, both holding ``diagrams``."""
    return isinstance(document, dict) and isinstance(project_of(document).get("diagrams"), dict)


def saved_project_candidates(paths: Iterable[str]) -> list[str]:
    """The repo files, other than ``MODEL_FILE`` and ``LEGACY_PROJECT_FILE``, that may hold an older save.

    ``.json`` files outside BESSER's and dependency folders, shallowest first;
    each must still pass ``is_besser_project``.
    """
    candidates = (
        path for path in paths
        if path.endswith(".json") and path != LEGACY_PROJECT_FILE
        and path.rsplit("/", 1)[-1] not in _NOT_SAVED_PROJECT_NAMES
        and not _NOT_SAVED_PROJECT_DIRS.intersection(path.split("/")[:-1])
    )
    return sorted(candidates, key=lambda path: (path.count("/"), path))[:_MAX_SAVED_PROJECT_CANDIDATES]


def find_saved_project(root: str, model_path: Optional[str] = None) -> Optional[tuple[str, dict]]:
    """The repo path and content of a project an older editor saved in the checkout at ``root``.

    ``model_path`` reads that file only (the one the user picked).
    """
    if model_path:
        paths_to_try = [model_path]
    else:
        paths = []
        for directory, dirnames, filenames in os.walk(root):
            dirnames[:] = [name for name in dirnames if name not in _NOT_SAVED_PROJECT_DIRS]
            relative = os.path.relpath(directory, root).replace(os.sep, "/")
            paths += [name if relative == "." else f"{relative}/{name}" for name in filenames]
        paths_to_try = [LEGACY_PROJECT_FILE, *saved_project_candidates(paths)]
    for path in paths_to_try:
        try:
            with open(os.path.join(root, *path.split("/")), encoding="utf-8") as fh:
                document = json.load(fh)
        except (OSError, ValueError, RecursionError):
            continue
        if is_besser_project(document):
            return path, document
    return None


def _builds(project_export: dict) -> bool:
    try:
        assemble_models_from_project(ProjectInput.model_validate(project_of(project_export)))
    except Exception:
        return False
    return True


def _keeping_records(document: Optional[dict], base: Optional[dict]) -> Optional[dict]:
    """``document``, where having no records means nothing was said about them, not that they were deleted."""
    if not is_besser_project(document) or not is_besser_project(base):
        return document
    project = project_of(document)
    if ATTRIBUTION_KEY in project or ATTRIBUTION_KEY not in project_of(base):
        return document
    return with_project(document, {**project, ATTRIBUTION_KEY: project_of(base)[ATTRIBUTION_KEY]})


def _keeping_active_diagrams(merged: dict, ours: dict) -> dict:
    """``merged`` with each open diagram index pointing where ``ours`` was: the merge can add or remove diagrams.

    An index is a position, so it is found again through the diagram's id; a diagram the
    other side deleted falls back to the last one left.
    """
    if not is_besser_project(merged) or not is_besser_project(ours):
        return merged
    project, our_project = project_of(merged), project_of(ours)
    indices = project.get("currentDiagramIndices")
    diagrams, our_diagrams = project.get("diagrams"), our_project.get("diagrams")
    if not all(isinstance(value, dict) for value in (indices, diagrams, our_diagrams)):
        return merged
    resolved = dict(indices)
    for diagram_type, index in indices.items():
        here, there = diagrams.get(diagram_type), our_diagrams.get(diagram_type)
        if not isinstance(here, list) or not here or not isinstance(index, int) or not isinstance(there, list):
            continue
        active = there[index].get("id") if 0 <= index < len(there) and isinstance(there[index], dict) else None
        ids = [diagram.get("id") if isinstance(diagram, dict) else None for diagram in here]
        resolved[diagram_type] = ids.index(active) if active in ids else min(max(index, 0), len(here) - 1)
    return with_project(merged, {**project, "currentDiagramIndices": resolved})


class ModelMerge:
    """How a commit that changed the model is merged with newer commits (``GitHubService.commit_tree``).

    The model files are left out of git's text merge. ``diagrams.json`` is
    merged as data (``model_merge``) and the other model files are written
    again from the result, so the B-UML sources always match the model.
    """

    model_file = MODEL_FILE
    is_model_path = staticmethod(is_model_path)

    def __init__(self, ours_export: dict, base_sha: Optional[str] = None):
        #: The commit ``ours_export`` was derived from, when it is not the parent of the commit to merge.
        self.base_sha = base_sha
        # Compared as stored: the repo copy has its credentials redacted.
        self.ours, _ = redact_credentials(ours_export, yaml_fields=AGENT_CONFIG_YAML_FIELDS)

    def merge(self, base_text: Optional[str], theirs_text: Optional[str],
              prefer_ours: bool = False) -> Optional[ModelFiles]:
        """The model files of the merged model, or None when the two versions conflict. ``prefer_ours`` takes our
        value where both changed one, for a pull request; None is then only a file that cannot be merged at all."""
        try:
            base = _without_writer_stamp(json.loads(base_text)) if base_text else None
            theirs = _without_writer_stamp(json.loads(theirs_text)) if theirs_text else None
            ours = _without_writer_stamp(self.ours)
            if theirs != base and project_holds_legacy_diagrams(theirs):
                # Someone changed a v3 model on the branch meanwhile: its elements and our
                # nodes would be merged into one document no editor reads. A pull request lets
                # them be reconciled; a v3 model nobody changed merges cleanly (ours wins).
                logger.info("The repo's %s changed in the legacy v3 format; the model is not merged", MODEL_FILE)
                return None
            merged = merge_documents(base, _keeping_records(ours, base), _keeping_records(theirs, base), prefer_ours)
            merged = _keeping_active_diagrams(merged, self.ours)
        except (ValueError, RecursionError):
            logger.warning("The repo's %s is not valid JSON; the model is not merged", MODEL_FILE)
            return None
        except MergeConflict as conflict:
            logger.info("Model changes conflict at %s", conflict.path)
            return None
        # A merge of two models that build must build too (no attribute of a deleted class).
        if not prefer_ours and not _builds(merged) and _builds(self.ours) and (theirs is None or _builds(theirs)):
            logger.info("The merged model does not build; treating the merge as a conflict")
            return None
        return build_model_files(merged)


def pull_request_body(
    model_changes: list[str], changed_files: Optional[list[str]] = None, opened_from: str = "editor",
) -> str:
    """The description of a pull request BESSER opens: the model changes, then the files."""
    sections = []
    if model_changes:
        sections.append("**Model changes**\n\n" + "\n".join(f"- {change}" for change in model_changes))
    if changed_files:
        shown = changed_files[:PULL_REQUEST_FILE_LIMIT]
        more = len(changed_files) - len(shown)
        lines = "\n".join(f"- `{path}`" for path in shown) + (f"\n- and {more} more" if more > 0 else "")
        sections.append("**Files**\n\n" + lines)
    sections.append(
        f"Opened from the [BESSER](https://github.com/BESSER-PEARL/BESSER) {opened_from}. "
        f"The model is in `{MODEL_FILE}`; GitHub shows any conflict to resolve before merging."
    )
    return "\n\n".join(sections)
