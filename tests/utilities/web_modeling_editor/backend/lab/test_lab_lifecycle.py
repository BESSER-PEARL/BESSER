"""A change's life through the service, on a fake GitHub: pull requests, partly merged, merged and closed (D2
decision 16), closed unmerged on a click, update from the base with and without a pull request; and the backend's
lifespan starting and stopping the lab."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest
from fastapi import FastAPI

from besser.spec_driven_agent.lab.contracts import REPO_BESSER, REPO_FRONTEND, ChangeKind
from besser.utilities.web_modeling_editor.backend import backend
from besser.utilities.web_modeling_editor.backend.models.lab import LabPlan, LabPlanPart
from besser.utilities.web_modeling_editor.backend.services.lab.access import LabUser
from besser.utilities.web_modeling_editor.backend.services.lab.pull_requests import PullRequestError
from besser.utilities.web_modeling_editor.backend.services.lab.service import REFUSAL_STATUS, LabRefusal, LabService
from besser.utilities.web_modeling_editor.backend.settings import get_settings
from tests.utilities.web_modeling_editor.backend.lab.conftest import BRANCH, LOGIN, TOKEN
from tests.utilities.web_modeling_editor.backend.lab.test_lab_service import (  # noqa: F401 (lab_env: a fixture)
    done,
    lab_env,
    make_service,
    record,
    run,
)

JORDI = LabUser(login=LOGIN, session_id="session-jordi", access_token=TOKEN)


def _refused(code: str, coroutine) -> LabRefusal:
    with pytest.raises(LabRefusal) as caught:
        asyncio.run(coroutine)
    assert (caught.value.code, caught.value.status) == (code, REFUSAL_STATUS[code])
    return caught.value


def _open(service: LabService, change_id: str):
    return asyncio.run(service.open_pull_requests(JORDI, change_id, title=None, body=None, closes_issues=[]))


def _audit(service: LabService) -> list[tuple[str, str]]:
    return [(entry.action, entry.detail) for entry in service.audit.entries(service.audit.current_month())]


def test_lifecycle_partly_merged_then_merged_and_closable(lab, lab_env):  # noqa: F811 - lab_env is imported
    service = make_service(lab.workspace)
    change_id = lab.change.id
    lab.write(REPO_FRONTEND, "packages/webapp/src/note.ts", "export const note = 1;\n")
    lab.write(REPO_BESSER, "besser/note.py", "NOTE = 1\n")

    opened, _ = _open(service, change_id)

    assert [(view.repo, view.number, view.branch) for view in opened] == [(REPO_FRONTEND, 1, BRANCH),
                                                                         (REPO_BESSER, 1, BRANCH)]
    detail = service.change_detail(change_id)
    assert detail.phase == "in_review" and detail.pullRequests == opened
    assert [item.type for item in detail.thread] == ["pull_requests"]
    assert ("pull_requests_opened", "frontend #1, besser #1") in _audit(service)

    lab.fake.merge_pull(lab.remote(REPO_FRONTEND), 1)
    partly = asyncio.run(service.review(JORDI, change_id))
    assert (partly.lifecycle, partly.closable) == ("partly_merged", False)
    refusal = _refused("state", service.close(JORDI, change_id))
    assert "still open" in refusal.message
    assert service.change_detail(change_id).status == "open"

    lab.fake.merge_pull(lab.remote(REPO_BESSER), 1)
    closed = asyncio.run(service.close(JORDI, change_id))

    assert (closed.status, closed.outcome, closed.phase) == ("closed", "merged", "merged")
    assert closed.closedAt and closed.pullRequests == opened
    assert not Path(lab.layout.root, "changes", change_id).exists()
    assert Path(lab.layout.state_dir, "changes", change_id, "state.json").is_file()
    notice = closed.thread[-1]
    assert notice.type == "notice" and notice.text == 'Change "Add a note element" was merged; the lab closed it.'
    assert ("change_closed", "merged") in _audit(service)
    again = asyncio.run(service.close(JORDI, change_id))  # a second viewer's close answers the detail
    assert (again.status, again.thread) == ("closed", closed.thread)


class _RecordingPreview:
    """A preview pool that records whether the change's trees were still there when it was released."""

    def __init__(self, tree: Path):
        self.tree = tree
        self.trees_present_at_release: list[bool] = []

    def release(self, change_id: str) -> None:
        self.trees_present_at_release.append(self.tree.is_dir())


def test_closing_a_merged_change_stops_its_preview_before_removing_its_trees(lab, lab_env):  # noqa: F811
    # BESSER-PEARL/BESSER#848: a preview still running wrote into the trees while git deleted them ("Directory not
    # empty"), and the close stopped part way.
    service = make_service(lab.workspace)
    change_id = lab.change.id
    lab.write(REPO_BESSER, "besser/note.py", "NOTE = 1\n")
    _open(service, change_id)
    lab.fake.merge_pull(lab.remote(REPO_BESSER), 1)
    service.preview = preview = _RecordingPreview(lab.path(REPO_BESSER))

    closed = asyncio.run(service.close(JORDI, change_id))

    assert closed.status == "closed"
    assert preview.trees_present_at_release == [True]


# -- Splitting a change into issues ---------------------------------------------------------------------------

def _split_plan() -> LabPlan:
    return LabPlan(
        kind=ChangeKind.METAMODEL, title="Call an external API from a button", summary="s",
        steps=["Add ExternalEndpoint", "Emit the button", "Add the Call API action"],
        repos=[REPO_FRONTEND, REPO_BESSER], questions=[],
        parts=[LabPlanPart(title="Add ExternalEndpoint to the GUI metamodel", summary="The metaclass.",
                           steps=["Add ExternalEndpoint"], repos=[REPO_BESSER]),
               LabPlanPart(title="Generate the Call API button", summary="The React runtime.",
                           steps=["Emit the button"], repos=[REPO_BESSER]),
               LabPlanPart(title="Add the Call API action to the editor", summary="The button's traits.",
                           steps=["Add the Call API action"], repos=[REPO_FRONTEND])])


def _planned(service: LabService, lab, plan: LabPlan, *, issue: int | None = 42) -> str:  # noqa: ANN001
    change_id = lab.change.id
    if issue is not None:
        change = service.workspace.get_change(change_id)
        change.issues.append({"repo": REPO_BESSER, "number": issue, "title": "External APIs", "closes": False})
        service.workspace.save_change(change)
    run(service, change_id, LOGIN, step="plan", result=done(change_id, step="plan", plan=plan))
    return change_id


def test_accepting_a_split_makes_one_issue_per_part_in_order_and_tells_the_parent(lab, lab_env):  # noqa: F811
    service = make_service(lab.workspace)
    change_id = _planned(service, lab, _split_plan())

    split = asyncio.run(service.split_change(JORDI, change_id))

    besser = lab.remote(REPO_BESSER)
    assert [(issue.repo, issue.number, issue.title) for issue in split.issues] == [
        (REPO_BESSER, 101, "Add ExternalEndpoint to the GUI metamodel"),
        (REPO_BESSER, 102, "Generate the Call API button"),
        (REPO_BESSER, 103, "Add the Call API action to the editor")]
    assert split.issues[0].url == f"https://github.com/{besser.full_name}/issues/101"
    first, second, third = (issue["body"] for issue in besser.issues)
    assert first.startswith("Part 1 of 3 of #42.\n\nThe metaclass.\n\nSteps:\n1. Add ExternalEndpoint\n")
    assert "Comes after" not in first and f"by @{LOGIN}." in first
    assert "Part 2 of 3 of #42." in second and "Comes after #101." in second
    assert "Repositories: frontend" in third and "Comes after #102." in third
    assert besser.issue_comments == [(42, "Split into parts, to do in this order:\n\n"
                                          "- [ ] #101 Add ExternalEndpoint to the GUI metamodel\n"
                                          "- [ ] #102 Generate the Call API button\n"
                                          "- [ ] #103 Add the Call API action to the editor\n\n"
                                          f"Planned with BESSER Bootstrapped by @{LOGIN}.")]
    notice = service.change_detail(change_id).thread[-1]
    assert notice.type == "notice" and "Split into 3 issues" in notice.text and "goes on with #101" in notice.text
    assert ("change_split", "besser #101, besser #102, besser #103") in _audit(service)

    # A second click (or a retry after the first part's plan failed) makes no second set of issues.
    assert asyncio.run(service.split_change(JORDI, change_id)) == split
    assert len(besser.issues) == 3 and len(besser.issue_comments) == 1


def _pull_body(lab, repo: str) -> str:  # noqa: ANN001
    return lab.remote(repo).pulls[-1]["body"]


def test_a_plan_built_as_one_change_names_the_parts_its_pull_requests_leave_out(lab, lab_env):  # noqa: F811
    # Jordi's change f3f460510377 (2026-12-10): parts 1 and 2 were pushed as BESSER #904; Part 3, in the editor,
    # was in no pull request and nothing said so.
    service = make_service(lab.workspace)
    change_id = _planned(service, lab, _split_plan())
    lab.write(REPO_BESSER, "besser/note.py", "NOTE = 1\n")

    _open(service, change_id)

    left = 'Part 3 "Add the Call API action to the editor" of the plan is not in these pull requests: ' \
           "nothing is pushed in frontend yet."
    assert service.change_detail(change_id).thread[-1].text == left
    body = _pull_body(lab, REPO_BESSER)
    assert f"### Parts left\n\n- {left}" in body and "Part 1" not in body.split("### Parts left")[1]


def test_a_split_change_says_at_its_pull_request_which_parts_come_next(lab, lab_env):  # noqa: F811
    service = make_service(lab.workspace)
    change_id = _planned(service, lab, _split_plan())
    asyncio.run(service.split_change(JORDI, change_id))
    lab.write(REPO_BESSER, "besser/note.py", "NOTE = 1\n")

    _open(service, change_id)

    notice = service.change_detail(change_id).thread[-1].text
    assert notice == ("This change is Part 1 of 3: #101 Add ExternalEndpoint to the GUI metamodel. Still to do, each "
                      "as a change of its own once this one is merged: Part 2 #102 Generate the Call API button; "
                      "Part 3 #103 Add the Call API action to the editor.")
    assert "- This change is Part 1 of 3: #101" in _pull_body(lab, REPO_BESSER)


def test_a_plan_without_parts_adds_no_reminder(lab, lab_env):  # noqa: F811
    service = make_service(lab.workspace)
    change_id = _planned(service, lab, _split_plan().model_copy(update={"parts": []}))
    lab.write(REPO_BESSER, "besser/note.py", "NOTE = 1\n")

    _open(service, change_id)

    assert service.change_detail(change_id).thread[-1].type == "pull_requests"
    assert "### Parts left" not in _pull_body(lab, REPO_BESSER)


def test_a_split_without_a_parent_issue_goes_to_besser_and_names_the_plan(lab, lab_env):  # noqa: F811
    service = make_service(lab.workspace)
    change_id = _planned(service, lab, _split_plan(), issue=None)

    asyncio.run(service.split_change(JORDI, change_id))

    besser = lab.remote(REPO_BESSER)
    assert besser.issues[0]["body"].startswith('Part 1 of 3 of "Call an external API from a button".')
    assert besser.issue_comments == []


def test_a_change_is_split_only_while_its_plan_proposes_it_and_is_not_built(lab, lab_env):  # noqa: F811
    service = make_service(lab.workspace)
    plan = _split_plan()
    change_id = _planned(service, lab, plan.model_copy(update={"parts": []}))
    assert "proposes no split" in _refused("state", service.split_change(JORDI, change_id)).message

    run(service, change_id, LOGIN, step="plan", result=done(change_id, step="plan", plan=plan))
    change = service.workspace.get_change(change_id)
    change.plan_approved = True
    service.workspace.save_change(change)
    assert "can no longer be split" in _refused("state", service.split_change(JORDI, change_id)).message
    assert lab.remote(REPO_BESSER).issues == []


def test_a_split_github_stops_part_way_says_which_issues_exist(lab, lab_env):  # noqa: F811
    service = make_service(lab.workspace)
    change_id = _planned(service, lab, _split_plan())
    lab.fake.issue_limit = 2

    with pytest.raises(PullRequestError) as caught:
        asyncio.run(service.split_change(JORDI, change_id))

    assert "Already created in" in str(caught.value) and "#101, #102" in str(caught.value)
    assert service.change_detail(change_id).thread[-1].type != "notice"


def test_two_viewers_auto_closing_at_once_both_get_the_closed_change(lab, lab_env):  # noqa: F811
    """Every tab showing a merged change closes it; the second close waits for the first, not change_busy."""
    service = make_service(lab.workspace)
    change_id = lab.change.id
    lab.write(REPO_BESSER, "besser/note.py", "NOTE = 1\n")
    _open(service, change_id)
    lab.fake.merge_pull(lab.remote(REPO_BESSER), 1)

    async def both():
        return await asyncio.gather(service.close(JORDI, change_id), service.close(JORDI, change_id))

    first, second = asyncio.run(both())

    assert (first.status, first.outcome) == (second.status, second.outcome) == ("closed", "merged")
    assert second.thread == first.thread
    assert [action for action, _ in _audit(service)].count("change_closed") == 1


def test_closed_unmerged_pull_requests_close_the_change_on_a_click(lab, lab_env):  # noqa: F811
    service = make_service(lab.workspace)
    change_id = lab.change.id
    lab.write(REPO_BESSER, "besser/note.py", "NOTE = 1\n")
    _open(service, change_id)
    lab.fake.close_pull(lab.remote(REPO_BESSER), 1)
    ticket = service.begin_run(change_id, "r1", "ana")
    assert "@ana" in _refused("change_busy", service.close(JORDI, change_id)).message
    service.end_run(ticket, status="cancelled", record=record("r1", "ana", usd=0.1), done=None, error=None)

    closed = asyncio.run(service.close(JORDI, change_id))

    assert (closed.status, closed.outcome, closed.phase) == ("closed", "closed", "closed")
    assert closed.thread[-1].text.endswith("was closed without being merged; the lab closed it.")


def test_update_from_base_without_a_pull_request_merges_locally_and_says_so(lab, lab_env):  # noqa: F811
    service = make_service(lab.workspace)
    change_id = lab.change.id
    lab.write(REPO_BESSER, "besser/note.py", "NOTE = 1\n")
    lab.workspace.commit_all(lab.change, "work", login=LOGIN)
    upstream = lab.fake.commit_files(lab.remote(REPO_BESSER), {"besser/upstream.py": "UP = 1\n"}, "upstream work",
                                     branch="development")

    result = asyncio.run(service.update_from_base(JORDI, change_id, REPO_BESSER))

    assert (result.outcome, result.conflicts) == ("updated", [])
    detail = service.change_detail(change_id)
    assert (detail.thread[-1].type, detail.thread[-1].text) == ("notice", result.message)
    besser = next(base for base in detail.bases if base.repo == REPO_BESSER)
    assert (besser.sha, besser.latest, besser.behind) == (upstream, upstream, 0)
    assert ("base_updated", "besser: updated") in _audit(service)


def test_a_conflicting_update_shows_the_waiting_merge_on_the_change(lab, lab_env):  # noqa: F811
    # Jordi's change f3f460510377 on bootstrapped (2026-12-08): the update conflicted in one file, the base still
    # counted as behind, and every later "Update from development" was refused with "a merge ... in progress".
    service = make_service(lab.workspace)
    change_id = lab.change.id
    lab.write(REPO_BESSER, "README.md", "LAB\n")
    lab.workspace.commit_all(lab.change, "work", login=LOGIN)
    lab.fake.commit_files(lab.remote(REPO_BESSER), {"README.md": "UPSTREAM\n"}, "upstream", branch="development")

    result = asyncio.run(service.update_from_base(JORDI, change_id, REPO_BESSER))

    assert (result.outcome, result.conflicts) == ("conflict", ["README.md"])
    besser = next(base for base in service.change_detail(change_id).bases if base.repo == REPO_BESSER)
    assert (besser.behind, besser.merging) == (1, True)
    others = [base.merging for base in service.change_detail(change_id).bases if base.repo != REPO_BESSER]
    assert others == [False] * len(others)


def test_update_from_base_with_a_pull_request_merges_on_github(lab, lab_env):  # noqa: F811
    service = make_service(lab.workspace)
    change_id = lab.change.id
    lab.write(REPO_BESSER, "besser/note.py", "NOTE = 1\n")
    _open(service, change_id)
    besser = lab.remote(REPO_BESSER)
    upstream = lab.fake.commit_files(besser, {"besser/upstream.py": "UP = 1\n"}, "upstream work",
                                     branch="development")

    result = asyncio.run(service.update_from_base(JORDI, change_id, REPO_BESSER))

    assert result.outcome == "updated" and "GitHub merged" in result.message
    assert lab.fake.is_ancestor(besser, upstream, lab.fake.ref(besser, BRANCH))
    assert service.change_detail(change_id).thread[-1].text == result.message


def test_update_from_base_needs_an_open_change(lab_env):  # noqa: F811
    service = make_service(lab_env.workspace())
    draft = service.workspace.create_draft(owner="ana")

    assert "draft" in _refused("state", service.update_from_base(JORDI, draft.id, REPO_BESSER)).message
    _refused("state", service.open_pull_requests(JORDI, draft.id, title=None, body=None, closes_issues=[]))


# -- Lifespan ------------------------------------------------------------------------------------------------

@pytest.fixture
def quiet_lifespan(monkeypatch):
    """The backend's lifespan without its hourly temp cleanup; the settings read again from the test's env."""
    monkeypatch.setattr(backend, "cleanup_old_temp_files", lambda: None)
    monkeypatch.setattr(backend, "schedule_cleanup", lambda: asyncio.ensure_future(asyncio.sleep(3600)))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_the_lifespan_starts_the_lab_with_its_tasks_and_shuts_it_down(lab_env, quiet_lifespan,  # noqa: F811
                                                                      monkeypatch):
    monkeypatch.setenv("BESSER_LAB_PREVIEW_ENABLED", "true")
    monkeypatch.setenv("BESSER_LAB_PREVIEW_URLS", "https://preview.lab.example.org")
    monkeypatch.setenv("BESSER_LAB_PREVIEW_OPENAI_API_KEY", "preview-test-key")
    monkeypatch.setenv("BESSER_LAB_BASE_REFRESH_MINUTES", "60")
    proxy_ports = []

    async def fake_proxy(settings):
        proxy_ports.append(settings.lab_preview_llm_proxy_port)
        await asyncio.sleep(3600)

    monkeypatch.setattr(backend, "run_preview_llm_proxy", fake_proxy)

    async def main() -> None:
        app = FastAPI()
        async with backend.lifespan(app):
            lab = app.state.lab
            assert isinstance(lab, LabService) and app.state.lab_unavailable == ""
            await asyncio.sleep(0)
            running = {task.get_name(): task for task in asyncio.all_tasks()}
            assert {"lab-base-refresh", "lab-preview-llm-proxy"} <= set(running)
        assert running["lab-base-refresh"].cancelled() and running["lab-preview-llm-proxy"].cancelled()
        assert lab._closed

    asyncio.run(main())
    assert proxy_ports == [9300]


def test_a_lab_that_cannot_start_keeps_the_reason_for_its_routes(lab_env, quiet_lifespan, monkeypatch,  # noqa: F811
                                                                  tmp_path):
    monkeypatch.setenv("BESSER_LAB_WORKSPACE_ROOT", str(tmp_path / "nowhere"))
    monkeypatch.delenv("BESSER_LAB_GIT_ROOT")
    monkeypatch.delenv("BESSER_LAB_STATE_DIR")

    async def main() -> None:
        app = FastAPI()
        async with backend.lifespan(app):
            assert app.state.lab is None
            assert "setup_workspace.sh" in app.state.lab_unavailable
            assert not {"lab-base-refresh", "lab-preview-llm-proxy"} & {t.get_name() for t in asyncio.all_tasks()}

    asyncio.run(main())
    assert not os.path.exists(tmp_path / "nowhere")
