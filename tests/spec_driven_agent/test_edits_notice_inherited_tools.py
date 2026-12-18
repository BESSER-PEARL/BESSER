"""An edit notices the tools an earlier run left in the app.

A run unpacked a toolchain into the app's workspace. Every later edit took all it found at the
start for the app's own, so 13,000 files were delivered again with no word about them. What tells
them from the app is who wrote their lines: the attribution of the seed credits no generator and
no person with one. A repository BESSER has no record of says nothing.
"""
import json
import os

import pytest

from besser.spec_driven_agent.state import agent_trace
from tests.spec_driven_agent.test_run_tools_stay_out_of_the_app import (  # noqa: F401  (own_home: a fixture)
    MANY, _orchestrator, _recipe, _run, own_home,
)

GENERATOR = agent_trace.generator_contributor("web_app", "9.0.0")
AI = agent_trace.ai_contributor("free/model", "a" * 32)
INSTALLED = agent_trace.generator_contributor(agent_trace.PACKAGE_MANAGER)


def _texts(workspace, folder, files=MANY, name="part"):
    (workspace / folder).mkdir(parents=True, exist_ok=True)
    for index in range(files):
        (workspace / folder / f"{name}{index}.txt").write_text(f"{index}\n", encoding="utf-8")


def _seed(workspace, *steps, recipe=None):
    """Each ``(folder, files, contributor)`` as an earlier run left it; then the edit is seeded."""
    for number, (folder, files, contributor) in enumerate(steps):
        _texts(workspace, folder, files, f"f{number}_")
        if contributor:
            agent_trace.reconcile_workspace(str(workspace), contributor)
    if recipe is not None:
        (workspace / ".besser_recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    agent_trace.seed_attribution(str(workspace))
    return workspace


def test_the_first_command_and_the_report_name_it_without_blaming_this_run(
        simple_library_book_model, tmp_path, own_home):  # noqa: F811
    _seed(tmp_path, ("web", 3, GENERATOR), (".kit/lib", MANY, AI))
    orchestrator = _orchestrator(simple_library_book_model, tmp_path, {})

    first, second = _run(orchestrator, "ls"), _run(orchestrator, "ls")

    note = first.get("large_folders_note", "")
    assert ".kit/ (1,001 files" in note and "An earlier run's commands" in note
    assert "Commands put this" not in note and "leave it, unless" in note and "request comes first" in note
    assert "large_folders_note" not in second
    recipe = _recipe(orchestrator, tmp_path)
    assert recipe.get("large_folders_inherited") == [".kit/ (1,001 files, 0 MB)"]
    assert recipe["large_folders_from_commands"] == []
    assert (tmp_path / ".kit" / "lib" / "f1_0.txt").exists()


def test_one_this_run_fills_is_told_from_one_it_inherited(simple_library_book_model, tmp_path, own_home):  # noqa: F811
    _seed(tmp_path, ("web", 3, GENERATOR), (".kit", MANY, AI))
    orchestrator = _orchestrator(simple_library_book_model, tmp_path, {"unpack": lambda: _texts(tmp_path, "pack")})

    note = _run(orchestrator, "unpack").get("large_folders_note", "")

    assert note.index(".kit/ ") < note.index("Commands put this") < note.index("pack/ ")


def test_files_a_command_adds_to_it_do_not_make_it_this_runs(simple_library_book_model, tmp_path):
    _seed(tmp_path, ("web", 3, GENERATOR), (".kit", MANY, AI))
    orchestrator = _orchestrator(simple_library_book_model, tmp_path,
                                 {"build": lambda: _texts(tmp_path, ".kit/cache", name="new")})
    _run(orchestrator, "build")

    recipe = _recipe(orchestrator, tmp_path)

    assert recipe.get("large_folders_inherited") == [".kit/ (2,002 files, 0 MB)"]
    assert recipe["large_folders_from_commands"] == []


@pytest.mark.parametrize("steps", [
    [("packages/core", MANY, None)],                          # a repository BESSER has no record of
    [("client", MANY, GENERATOR)],                            # a generated client
    [("web", 3, AI), ("vendor", MANY, agent_trace.human_contributor())],  # a person's, added since
    [("web", 3, GENERATOR), ("src", 900, AI)],                # under the size
])
def test_the_users_own_folders_are_not_named(simple_library_book_model, tmp_path, own_home, steps):  # noqa: F811
    _seed(tmp_path, *steps)
    orchestrator = _orchestrator(simple_library_book_model, tmp_path, {})

    assert "large_folders_note" not in _run(orchestrator, "ls")
    assert "large_folders_inherited" not in _recipe(orchestrator, tmp_path)


def test_a_folder_a_person_added_without_a_text_file_is_not_named(simple_library_book_model, tmp_path):
    _seed(tmp_path, ("web", 3, AI))
    (tmp_path / "weights").mkdir()
    with open(tmp_path / "weights" / "model.bin", "wb") as handle:
        handle.write(b"\0\1")
        handle.truncate(51 * 1024 ** 2)  # sparse

    orchestrator = _orchestrator(simple_library_book_model, tmp_path, {})

    assert "large_folders_inherited" not in _recipe(orchestrator, tmp_path)


@pytest.mark.parametrize("media", [(1, 51 * 1024 ** 2), (1200, 4)])
def test_a_folder_that_is_large_by_media_beside_a_few_files_of_the_agent_is_not_named(
        simple_library_book_model, tmp_path, media):
    """The app's own media, or a person's images in their repository where the agent wrote one file."""
    count, size = media
    (tmp_path / "web" / "media").mkdir(parents=True)
    for index in range(count):
        with open(tmp_path / "web" / "media" / f"{index}.img", "wb") as handle:
            handle.write(b"\0\1")
            handle.truncate(size)  # sparse
    _seed(tmp_path, ("web/src", 3, AI))

    assert _orchestrator(simple_library_book_model, tmp_path, {})._inherited_folders == ()


def test_one_credited_before_stays_named_when_few_of_its_files_are_text(simple_library_book_model, tmp_path):
    _seed(tmp_path, (".kit", 3, INSTALLED), ("src", 3, AI))
    with open(tmp_path / ".kit" / "tool.bin", "wb") as handle:
        handle.truncate(51 * 1024 ** 2)  # sparse

    assert _orchestrator(simple_library_book_model, tmp_path, {})._inherited_folders == (".kit",)


def test_tools_beside_code_the_agent_wrote_are_told_by_the_seeds_recipe(simple_library_book_model, tmp_path):
    _seed(tmp_path, ("app/src", 3, AI), ("app/.kit", MANY, AI),
          recipe={"output_files": [{"path": "app/src/f0_0.txt", "source": "llm", "llm_modified": True}]})

    assert _orchestrator(simple_library_book_model, tmp_path, {})._inherited_folders == ("app/.kit",)


def test_once_credited_they_are_told_without_a_recipe(simple_library_book_model, tmp_path):
    """The second edit: its seed's recipe calls every file ``seeded``."""
    _seed(tmp_path, ("app/.kit", MANY, INSTALLED), ("app/src", 3, AI))

    assert _orchestrator(simple_library_book_model, tmp_path, {})._inherited_folders == ("app/.kit",)


@pytest.mark.parametrize("folder", [".kit", "kit"])
def test_moving_it_out_floods_no_record(simple_library_book_model, tmp_path, folder):
    workspace = tmp_path / "run"
    workspace.mkdir()
    _seed(workspace, ("web", 3, GENERATOR), (folder, MANY, AI))
    orchestrator = _orchestrator(simple_library_book_model, workspace, {
        "mv": lambda: (workspace / folder).rename(tmp_path / "home"),
        "rm": lambda: os.remove(workspace / "web" / "f0_0.txt")})
    _run(orchestrator, "mv")
    _run(orchestrator, "rm")

    recipe = _recipe(orchestrator, workspace)

    assert recipe.get("deleted_files") == ["web/f0_0.txt"]
    assert recipe["shell_added_or_removed_files"] == ["web/f0_0.txt"]
    assert "large_folders_inherited" not in recipe


def test_a_resume_after_the_move_still_knows_the_folder(simple_library_book_model, tmp_path):
    workspace = tmp_path / "run"
    workspace.mkdir()
    _seed(workspace, ("web", 3, GENERATOR), (".kit", MANY, AI))
    earlier = _orchestrator(simple_library_book_model, workspace, {})
    earlier._modify_mode = True
    state = earlier._modify_checkpoint_state()
    (workspace / ".kit").rename(tmp_path / "home")

    resumed = _orchestrator(simple_library_book_model, workspace, {})
    resumed._restore_modify_state(state)

    assert resumed.installed_folders == (".kit",)
