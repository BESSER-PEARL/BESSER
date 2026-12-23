"""Pushing a generated app to a repository that may hold other people's commits.

A deploy writes the whole app again, so a file that differs from the
repository's is either a change of the model or someone's edit about to be
undone. The commits the editor remembers tell the two apart: the last deploy
holds the code as BESSER generated it, the last sync the model the editor has.
"""

import asyncio
import json
import logging
import os
import re
import uuid
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence

import httpx

from besser.spec_driven_agent.state.agent_trace import (
    METADATA_KEY,
    TRACE_DIRNAME,
    discard_attribution,
    has_ranges,
)
from besser.utilities.provenance import ATTRIBUTION_FILENAME, PROVENANCE_FILENAME
from besser.utilities.web_modeling_editor.backend.services.deployment import repo_model
from besser.utilities.web_modeling_editor.backend.services.deployment.github_service import (
    GitHubService,
    git_blob_sha,
)

logger = logging.getLogger(__name__)


# The search for the last deploy reads one page of history and at most this many deploys in it.
_HISTORY_COMMITS = 100
_MAX_DEPLOYS_READ = 10
_READS_AT_ONCE = 4

_RUN_ID = re.compile(r"[0-9a-f]{32}")


class DeployBase(NamedTuple):
    """What a deploy to an existing repository starts from."""

    head: Optional[str]
    #: The commit on the branch the deploy continues from, or None when unknown.
    start: Optional[str] = None
    #: The commit whose model the editor's comes from, or None when unknown. Off the branch after a squash merge.
    model: Optional[str] = None
    #: The commit on the branch with the last deploy's code as BESSER generated it, or None when unknown.
    code: Optional[str] = None
    #: The files that deploy wrote, each with the line hashes of its record.
    written: Mapping[str, List[dict]] = {}
    #: Names of model elements in the last deploy that the editor lacks, when nothing says it ever had them.
    missing: Sequence[str] = ()


async def find_deploy_base(
    github: GitHubService, owner: str, repo: str, branch: str, generator: str, export: dict,
    synced_sha: Optional[str], deploy_shas: Iterable[str],
) -> DeployBase:
    """The base of a deploy: from the commits the editor remembers, else from the repository's history.

    ``deploy_shas`` are tried in order. A commit that is not on ``branch`` (another
    branch, a rewritten history, an unmerged pull request) says nothing about it,
    unless a squash or rebase merge brought it there as another commit.
    """
    head = await github.get_branch_head(owner, repo, branch)
    if not head:
        return DeployBase(None)

    async def contains(later: str, earlier: Optional[str]) -> bool:
        if not earlier or earlier == later:
            return bool(earlier)
        try:
            comparison = await github.compare_commits(owner, repo, earlier, later)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return False
            raise
        return comparison["status"] == "ahead"

    synced = synced_sha if await contains(head, synced_sha) else None
    for sha in deploy_shas:
        run_id = await _run_id_at(github, owner, repo, sha)
        if not run_id:
            continue
        landed = sha if await contains(head, sha) else await _record_commit(github, owner, repo, run_id, head)
        written = await _files_written(github, owner, repo, landed, run_id, generator) if landed else None
        if written is not None:
            if synced and not await contains(sha, synced):  # Synced since that deploy.
                return DeployBase(head, synced, synced, landed, written)
            return DeployBase(head, landed, sha, landed, written)

    # Seen from a deploy with a model change this editor never loaded, the editor's model would remove
    # that change. An older deploy leaves it to the merge.
    loaded = await _model_commits(github, owner, repo, synced) if synced else {}
    saved = await repo_model.read_project_file(github, owner, repo, repo_model.MODEL_FILE, synced) if synced else None
    commits = await github.get_commits(owner, repo, path=TRACE_DIRNAME, ref=head, per_page=_HISTORY_COMMITS)
    for commit in [c for c in commits if _deploy_run_id(c["message"])][:_MAX_DEPLOYS_READ]:
        sha = commit["sha"]
        written = await _files_written(github, owner, repo, sha, _deploy_run_id(commit["message"]), generator)
        if written is None or not await _is_same_project(github, owner, repo, sha, export):
            continue
        in_deploy = await _model_commits(github, owner, repo, sha)
        if synced and in_deploy.keys() <= loaded.keys():
            return DeployBase(head, synced, synced, sha, written)
        deployed = await repo_model.read_project_file(github, owner, repo, repo_model.MODEL_FILE, sha)
        if deployed is None:
            continue
        if synced:
            # Editors before 9.1 remembered no deploy, not even their own of a model nobody had saved.
            if saved is not None and repo_model.holds_changes(saved, deployed, export):
                return DeployBase(head, sha, sha, sha, written)
        elif all((login or "").lower() == owner.lower() for login in in_deploy.values()):
            # Nothing says what this editor loaded: what it lacks may come from another browser of this account.
            return DeployBase(head, sha, sha, sha, written, repo_model.missing_elements(deployed, export))
    return DeployBase(head, synced, synced)


async def _model_commits(github: GitHubService, owner: str, repo: str, sha: str) -> Dict[str, Optional[str]]:
    """The commits up to ``sha`` that changed the model, each with the account that made it."""
    commits = await github.get_commits(owner, repo, path=repo_model.MODEL_FILE, ref=sha, per_page=_HISTORY_COMMITS)
    return {c["sha"]: c["author_login"] for c in commits}


def _deploy_run_id(message: str) -> Optional[str]:
    """The id of the record a deploy commit's message names; None for any other commit."""
    run_id = repo_model.commit_trailer(message, repo_model.RUN_TRAILER) or ""
    is_deploy = repo_model.commit_origin(message) == repo_model.ORIGIN_EDITOR and _RUN_ID.fullmatch(run_id)
    return run_id if is_deploy else None


async def _run_id_at(github: GitHubService, owner: str, repo: str, sha: str) -> Optional[str]:
    """The id of the record the deploy commit ``sha`` names; None when it is none, or not in the repository."""
    try:
        commits = await github.get_commits(owner, repo, ref=sha, per_page=1)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            return None
        raise
    return _deploy_run_id(commits[0]["message"]) if commits else None


async def _record_commit(github: GitHubService, owner: str, repo: str, run_id: str, head: str) -> Optional[str]:
    """The commit that added a deploy's record to the branch: its merge, whatever message that was given."""
    commits = await github.get_commits(owner, repo, path=_record_path(run_id), ref=head, per_page=1)
    return commits[0]["sha"] if commits else None


def _record_path(run_id: str) -> str:
    return f"{TRACE_DIRNAME}/{run_id}.json"


async def _files_written(
    github: GitHubService, owner: str, repo: str, sha: str, run_id: str, generator: str,
) -> Optional[Dict[str, List[dict]]]:
    """The files deploy ``run_id`` wrote, from its record at ``sha``; None unless it is a deploy by ``generator``."""
    record = await _read_json(github, owner, repo, _record_path(run_id), sha)
    try:
        run = record["metadata"][METADATA_KEY]["run"]
        if (run["kind"], run["generator"]) != ("generate", generator):
            return None
        return {entry["path"]: [r for conversation in entry["conversations"] for r in conversation["ranges"]]
                for entry in record["files"]}
    except (KeyError, TypeError):
        return None


async def _is_same_project(github: GitHubService, owner: str, repo: str, sha: str, export: dict) -> bool:
    """Whether the commit holds the project of ``export``. Opening a repository gives the project a new id
    but keeps its diagrams' ids, so one shared diagram is enough."""
    link = await _read_json(github, owner, repo, repo_model.LINK_FILE, sha)
    if not isinstance(link, dict):
        return False
    project_id = repo_model.project_of(export).get("id")
    if project_id and link.get("projectId") == project_id:
        return True
    diagrams = link.get("diagrams")
    deployed = [d.get("id") for d in diagrams if isinstance(d, dict)] if isinstance(diagrams, list) else []
    return any(d["id"] and d["id"] in deployed for d in repo_model.project_diagrams(export))


async def _read_json(github: GitHubService, owner: str, repo: str, path: str, sha: str) -> Any:
    try:
        found = await github.get_file_content(owner, repo, path, ref=sha)
        return json.loads(found["content"]) if found and found["content"] else None
    except (ValueError, RecursionError):
        return None


async def push_new_app(
    github: GitHubService, owner: str, repo: str, branch: str, workdir: str,
    generator: str, options: Mapping[str, object], message: str,
) -> Dict[str, Any]:
    """Push the app in ``workdir`` to a repository just created for it, replacing its placeholder files."""
    return await github.push_directory_to_repo(
        owner=owner,
        repo_name=repo,
        directory_path=workdir,
        commit_message=_recorded_message(workdir, generator, options, message),
        branch=branch,
        preserve_existing_files=False,
    )


async def push_redeploy(
    github: GitHubService, owner: str, repo: str, branch: str, workdir: str,
    generator: str, options: Mapping[str, object], message: str, export: dict, base: DeployBase,
) -> Dict[str, Any]:
    """Push the app in ``workdir`` to an existing repository, keeping everyone else's commits.

    Files the repository lacks are added and its other files stay. Newer commits
    are merged as ``GitHubService.commit_tree`` does. A generated file may replace
    someone's work when no earlier deploy is known, or when that deploy did not
    write the file it would replace; so may a model that lacks ``base.missing``.
    The deploy then goes on a branch of its own, for a pull request that shows
    those lines, and the status is ``conflict``.

    Returns the ``push_directory_to_repo`` outcome, with ``base.missing`` as ``missing_elements``.
    """
    files = await asyncio.to_thread(github._collect_push_files, workdir)
    code = {path: git_blob_sha(content) for path, (content, _) in files.items()
            if not repo_model.is_model_path(path) and not _is_record(path)}
    parent = base.start or base.head
    trees: Dict[Optional[str], Dict[str, Dict[str, str]]] = {None: {}}
    for sha in {base.head, base.start, base.model, base.code} - {None}:
        trees[sha] = await github.get_tree_entries(owner, repo, sha)

    def code_at(sha: Optional[str]) -> Dict[str, Optional[str]]:
        return {path: trees[sha].get(path, {}).get("sha") for path in code}

    replaced = []
    if base.code:
        # The editor has synced someone's edit of a generated file: seen from that commit, the
        # generated file would undo the edit; seen from the last deploy, it has not changed.
        if code_at(parent) != code_at(base.code):
            parent = base.code
        replaced = await _not_from_deploy(github, owner, repo, base, [
            path for path, sha in code_at(base.code).items()
            if sha not in (None, code[path], _EMPTY_FILE) and trees[base.head].get(path, {}).get("sha") != code[path]])
        if base.missing:
            replaced.append(repo_model.MODEL_FILE)
    else:
        replaced = [path for path, sha in code_at(parent).items() if sha not in (None, code[path])]
        if not base.model and repo_model.MODEL_FILE in trees[parent]:
            current = await github.get_file_content(owner, repo, repo_model.MODEL_FILE, ref=parent)
            if not repo_model.same_model_file(current and current.get("content"), files[repo_model.MODEL_FILE][0]):
                replaced.append(repo_model.MODEL_FILE)

    if await repo_model.fetch_attribution_records(github, owner, repo, branch, workdir):
        message = _recorded_message(workdir, generator, options, message)
        if _records(trees[parent]) != _records(trees[base.head]):
            # Records newer than the parent would conflict as text with these: add only the deploy's own.
            _keep_own_record(workdir, message)
    else:
        os.remove(os.path.join(workdir, PROVENANCE_FILENAME))
        message = repo_model.with_origin(message, repo_model.ORIGIN_EDITOR)

    # Only when it differs from the parent's: the model then merges from it, whatever git would do.
    same_model = trees[base.model].get(repo_model.MODEL_FILE) == trees[parent].get(repo_model.MODEL_FILE)
    target = branch
    if replaced:
        target = f"besser/update-{uuid.uuid4().hex[:8]}"
        logger.info("A deploy to %s/%s may replace someone's %s; it goes on %s",
                    owner, repo, ", ".join(sorted(replaced)[:10]), target)
    outcome = await github.push_directory_to_repo(
        owner=owner,
        repo_name=repo,
        directory_path=workdir,
        commit_message=message,
        branch=target,
        preserve_existing_files=True,
        base_commit_sha=parent,
        model_merge=repo_model.ModelMerge(export, base_sha=None if same_model else base.model),
    )
    outcome["missing_elements"] = list(base.missing)
    return {**outcome, "status": "conflict", "conflict_branch": target} if replaced else outcome


_EMPTY_FILE = git_blob_sha(b"")


async def _not_from_deploy(
    github: GitHubService, owner: str, repo: str, base: DeployBase, paths: List[str],
) -> List[str]:
    """Those of ``paths`` whose content at ``base.code`` is not what that deploy wrote: a file it left alone,
    or one a squash merge or an amended commit mixed with someone's edit."""
    reads = asyncio.Semaphore(_READS_AT_ONCE)

    async def as_written(path: str) -> bool:
        if path not in base.written:
            return False
        async with reads:
            try:
                found = await github.get_file_content(owner, repo, path, ref=base.code)
            except UnicodeDecodeError:
                return False
        try:
            return bool(found) and has_ranges(found["content"] or "", base.written[path])
        except (KeyError, TypeError):
            return False

    kept = await asyncio.gather(*(as_written(path) for path in paths))
    return [path for path, is_ours in zip(paths, kept) if not is_ours]


def _keep_own_record(workdir: str, message: str) -> None:
    """Remove BESSER's records from ``workdir``, but for the one the commit ``message`` names."""
    own = f"{_deploy_run_id(message)}.json"
    discard_attribution(workdir)
    os.remove(os.path.join(workdir, PROVENANCE_FILENAME))
    folder = os.path.join(workdir, TRACE_DIRNAME)
    for name in os.listdir(folder) if os.path.isdir(folder) else ():
        if name != own:
            os.remove(os.path.join(folder, name))


def _is_record(path: str) -> bool:
    return path in (ATTRIBUTION_FILENAME, PROVENANCE_FILENAME) or path.startswith(f"{TRACE_DIRNAME}/")


def _records(tree: Dict[str, Dict[str, str]]) -> Dict[str, str]:
    return {path: entry["sha"] for path, entry in tree.items() if _is_record(path)}


def _recorded_message(workdir: str, generator: str, options: Mapping[str, object], message: str) -> str:
    """Write the deploy's record into ``workdir`` and return its commit message, which names it."""
    generation_id = repo_model.write_generation_record(workdir, generator, options, push_written=("README.md",))
    return repo_model.with_origin(message, repo_model.ORIGIN_EDITOR, [(repo_model.RUN_TRAILER, generation_id)])
