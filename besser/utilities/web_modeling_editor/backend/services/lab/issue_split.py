"""Splitting a lab change into GitHub issues: one issue per part of the plan's proposed split.

The issues go to the repository of the issue the change started from (BESSER without one), written with the
user's GitHub token. Each names its place in the split and the part before it; the parent issue gets one comment
listing them as tasks.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

import httpx

from besser.spec_driven_agent.lab.contracts import RepoSpec
from besser.utilities.web_modeling_editor.backend.models.lab import LabPlan, LabPlanPart, LabSplitIssue
from besser.utilities.web_modeling_editor.backend.services.deployment.github_service import GitHubService
from besser.utilities.web_modeling_editor.backend.services.lab.pull_requests import PullRequestError, github_failure

logger = logging.getLogger(__name__)

_SIGNATURE = "Planned with BESSER Bootstrapped by @{login}."


def part_issue_body(plan: LabPlan, part: LabPlanPart, index: int, *, parent: Optional[int],
                    previous: Optional[int], login: str) -> str:
    """The body of the issue of part ``index`` (from 0): its place in the split, what it delivers and its steps."""
    whole = f"#{parent}" if parent is not None else f'"{plan.title}"'
    lines = [f"Part {index + 1} of {len(plan.parts)} of {whole}.", "", part.summary, "", "Steps:"]
    lines.extend(f"{number}. {step}" for number, step in enumerate(part.steps, 1))
    lines.extend(["", f"Repositories: {', '.join(part.repos)}"])
    if previous is not None:
        lines.append(f"Comes after #{previous}.")
    lines.extend(["", _SIGNATURE.format(login=login)])
    return "\n".join(lines)


def parent_comment(issues: Sequence[LabSplitIssue], login: str) -> str:
    """The comment on the issue that was split: its parts as tasks, in the order to do them."""
    lines = ["Split into parts, to do in this order:", ""]
    lines.extend(f"- [ ] #{issue.number} {issue.title}" for issue in issues)
    lines.extend(["", _SIGNATURE.format(login=login)])
    return "\n".join(lines)


async def create_part_issues(spec: RepoSpec, plan: LabPlan, *, parent: Optional[int], login: str,
                             access_token: str) -> list[LabSplitIssue]:
    """Create one issue per part of ``plan`` in ``spec``'s repository, in order, and comment on ``parent``.

    Raises:
        PullRequestError: GitHub refused or could not be reached; the message names the issues already created.
    """
    github = GitHubService(access_token)
    created: list[LabSplitIssue] = []
    try:
        for index, part in enumerate(plan.parts):
            body = part_issue_body(plan, part, index, parent=parent,
                                   previous=created[-1].number if created else None, login=login)
            issue = await github.create_issue(spec.github_owner, spec.github_name, part.title, body)
            created.append(LabSplitIssue(repo=spec.key, number=issue["number"], title=part.title,
                                         url=issue["html_url"]))
        if parent is not None:
            await github.create_issue_comment(spec.github_owner, spec.github_name, parent,
                                              parent_comment(created, login))
    except httpx.HTTPError as exc:
        failure = github_failure(exc, "the issues of the split", secrets=[access_token])
        if not created or type(failure) is not PullRequestError:
            raise failure from None
        done = ", ".join(f"#{issue.number}" for issue in created)
        logger.warning("BESSER Lab: a split stopped after creating %s in %s/%s", done, spec.github_owner,
                       spec.github_name)
        raise PullRequestError(f"{failure} Already created in {spec.github_owner}/{spec.github_name}: {done}.") from None
    return created
