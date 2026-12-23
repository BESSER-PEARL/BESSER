"""Pushing a generated app to a repository that may hold other people's commits.

A deploy writes the whole app again, so a file that differs from the
repository's is either a change of the model or someone's edit about to be
undone. The commits the editor remembers tell the two apart: the last deploy
holds the code as BESSER generated it, the last sync the model the editor has.
"""

import asyncio
import logging
import os
import uuid
from typing import Any, Dict, Iterable, Mapping, NamedTuple, Optional

import httpx

from besser.spec_driven_agent.state.agent_trace import TRACE_DIRNAME
from besser.utilities.provenance import ATTRIBUTION_FILENAME, PROVENANCE_FILENAME
from besser.utilities.web_modeling_editor.backend.services.deployment import repo_model
from besser.utilities.web_modeling_editor.backend.services.deployment.github_service import (
    GitHubService,
    git_blob_sha,
)

logger = logging.getLogger(__name__)


class DeployBase(NamedTuple):
    """What a deploy to an existing repository starts from; every commit is on the branch."""

    head: Optional[str]
    #: The commit whose model the editor's comes from, or None when unknown.
    model: Optional[str]
    #: The last deploy's own commit: the code as BESSER generated it, or None when unknown.
    code: Optional[str]


async def find_deploy_base(
    github: GitHubService, owner: str, repo: str, branch: str,
    synced_sha: Optional[str], deploy_shas: Iterable[str],
) -> DeployBase:
    """The base of a deploy, from the commits the editor remembers.

    ``deploy_shas`` are tried in order. A commit that is not on ``branch`` (another
    branch, a rewritten history, an unmerged pull request) says nothing about it.
    """
    head = await github.get_branch_head(owner, repo, branch)

    async def on_branch(sha: Optional[str]) -> bool:
        if not sha or not head:
            return False
        if sha == head:
            return True
        try:
            comparison = await github.compare_commits(owner, repo, sha, head)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return False
            raise
        return comparison["status"] == "ahead"

    code = None
    for sha in deploy_shas:
        if await on_branch(sha):
            code = sha
            break
    return DeployBase(head, synced_sha if await on_branch(synced_sha) else code, code)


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
    are merged as ``GitHubService.commit_tree`` does. With no known deploy, a
    generated file that differs from the repository's may replace someone's work:
    the deploy then goes on a branch of its own, for a pull request that shows
    those lines, and the status is ``conflict``.

    Returns the ``push_directory_to_repo`` outcome.
    """
    files = await asyncio.to_thread(github._collect_push_files, workdir)
    code = {path: git_blob_sha(content) for path, (content, _) in files.items()
            if not repo_model.is_model_path(path) and not _is_record(path)}
    parent = base.model or base.head
    trees: Dict[Optional[str], Dict[str, Dict[str, str]]] = {None: {}}
    for sha in {base.head, base.model, base.code} - {None}:
        trees[sha] = await github.get_tree_entries(owner, repo, sha)

    def code_at(sha: Optional[str]) -> Dict[str, Optional[str]]:
        return {path: trees[sha].get(path, {}).get("sha") for path in code}

    replaced = []
    if base.code:
        # The editor has synced someone's edit of a generated file: seen from that commit, the
        # generated file would undo the edit; seen from the last deploy, it has not changed.
        if code_at(parent) != code_at(base.code):
            parent = base.code
    else:
        replaced = [path for path, sha in code_at(parent).items() if sha not in (None, code[path])]
        if not base.model and repo_model.MODEL_FILE in trees[parent]:
            current = await github.get_file_content(owner, repo, repo_model.MODEL_FILE, ref=parent)
            if not repo_model.same_model_file(current and current.get("content"), files[repo_model.MODEL_FILE][0]):
                replaced.append(repo_model.MODEL_FILE)

    # BESSER's records of the repository, extended by this deploy, would conflict as text with
    # records newer than its parent: those stay as they are.
    if _records(trees[parent]) == _records(trees[base.head]) and await repo_model.fetch_attribution_records(
            github, owner, repo, branch, workdir):
        message = _recorded_message(workdir, generator, options, message)
    else:
        os.remove(os.path.join(workdir, PROVENANCE_FILENAME))
        message = repo_model.with_origin(message, repo_model.ORIGIN_EDITOR)

    target = branch
    if replaced:
        target = f"besser/update-{uuid.uuid4().hex[:8]}"
        logger.info("A deploy to %s/%s with no known base would replace %s; it goes on %s",
                    owner, repo, ", ".join(sorted(replaced)[:10]), target)
    outcome = await github.push_directory_to_repo(
        owner=owner,
        repo_name=repo,
        directory_path=workdir,
        commit_message=message,
        branch=target,
        preserve_existing_files=True,
        base_commit_sha=parent,
        model_merge=repo_model.ModelMerge(export, base_sha=base.model),
    )
    return {**outcome, "status": "conflict", "conflict_branch": target} if replaced else outcome


def _is_record(path: str) -> bool:
    return path in (ATTRIBUTION_FILENAME, PROVENANCE_FILENAME) or path.startswith(f"{TRACE_DIRNAME}/")


def _records(tree: Dict[str, Dict[str, str]]) -> Dict[str, str]:
    return {path: entry["sha"] for path, entry in tree.items() if _is_record(path)}


def _recorded_message(workdir: str, generator: str, options: Mapping[str, object], message: str) -> str:
    """Write the deploy's record into ``workdir`` and return its commit message, which names it."""
    generation_id = repo_model.write_generation_record(workdir, generator, options, push_written=("README.md",))
    return repo_model.with_origin(message, repo_model.ORIGIN_EDITOR, [("BESSER-Run", generation_id)])
