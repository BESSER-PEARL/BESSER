"""A result the run built in a build folder reaches the download, the push and the next edit's seed."""
from __future__ import annotations

import json
import os
import zipfile

from besser.utilities.web_modeling_editor.backend.services.spec_driven import github_sync
from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    SmartGenerationRunner,
    open_items_ledger,
    verification_states,
)
from tests.spec_driven_agent.test_built_results import _BINARY, SETUP, _zip, bookshelf, put
from tests.spec_driven_agent.test_phase3_toolchain import _build_orchestrator
from tests.utilities.web_modeling_editor.backend._runtime import make_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven.test_push_smart_to_github import (
    _FakeGitHubService,
    _install,
    _post,
    _project_export,
    _seed_run,
    reset_registry,  # noqa: F401
)
from tests.utilities.web_modeling_editor.backend.spec_driven.test_runner import _build_request


def _files(root) -> list[str]:
    return sorted(os.path.relpath(os.path.join(folder, name), root).replace(os.sep, "/")
                  for folder, _dirs, names in os.walk(root) for name in names)


def _built(paths) -> list[str]:
    """The paths in a folder a build or an install writes."""
    return [path for path in paths if {"dist", "build", "node_modules"} & set(path.split("/")[:-1])]


def _packaged(tmp_path):
    result = tmp_path / "besser_llm_example"
    bookshelf(result)
    orchestrator = _build_orchestrator(result)
    orchestrator._save_recipe("Build a desktop installer", 1.0)
    runner = SmartGenerationRunner(_build_request(), runtime=make_runtime())
    runner.temp_dir = str(result)
    runner._t_orchestrator = orchestrator
    done, entry = runner._package_result(str(result))
    return result, done, entry


def test_the_download_the_seed_and_the_kept_workspace_hold_it(tmp_path):
    result, done, entry = _packaged(tmp_path)
    with zipfile.ZipFile(entry.file_path) as archive:
        assert _built(archive.namelist()) == [SETUP]
        assert archive.read(SETUP) == _BINARY
    assert sorted(done.recipe["run"]["excluded_from_delivery"]["paths"]) == [
        "desktop/build/", "dist/", "frontend/dist/", "frontend/node_modules/"]

    # What is kept once the run ended, which a push and the next edit read.
    runner_module.drop_installed_dependencies(str(result))
    assert _built(_files(result)) == [SETUP]

    seeded = tmp_path / "edit"
    runner_module._seed_workspace_from_base(str(result), str(seeded))
    assert _built(_files(seeded)) == [SETUP]
    unpacked = tmp_path / "edit-from-archive"
    unpacked.mkdir()
    runner_module._seed_workspace_from_archive(entry.file_path, str(unpacked), True)
    assert _built(_files(unpacked)) == [SETUP]


def test_dropping_the_builds_first_leaves_the_same_result(tmp_path):
    """A seed taken before the clean-up and one taken after it hold the same files."""
    base = tmp_path / "base"
    bookshelf(base)
    runner_module._seed_workspace_from_base(str(base), str(tmp_path / "before"))
    runner_module.drop_installed_dependencies(str(base))
    runner_module._seed_workspace_from_base(str(base), str(tmp_path / "after"))
    assert _files(tmp_path / "before") == _files(tmp_path / "after")


def _push(monkeypatch, run_id):
    fake = _FakeGitHubService()
    _install(monkeypatch, fake)
    reply = _post({"run_id": run_id, "projectExport": _project_export(),
                   "deploy_config": {"repo_name": "bookshelf"}}, headers={"X-GitHub-Session": "sess"})
    assert reply.status_code == 200, reply.text
    return fake.push["files"], reply.json()["warnings"]


def _packaged_names(result) -> tuple[list[str], dict]:
    orchestrator = _build_orchestrator(result)
    orchestrator._save_recipe("Build it", 1.0)
    runner = SmartGenerationRunner(_build_request(), runtime=make_runtime())
    runner.temp_dir = str(result)
    runner._t_orchestrator = orchestrator
    done, entry = runner._package_result(str(result))
    with zipfile.ZipFile(entry.file_path) as archive:
        return archive.namelist(), done


def test_a_built_file_only_the_readme_names_is_one_line_and_no_open_item(tmp_path):
    result = tmp_path / "besser_llm_example"
    put(result, "README.md", "Run `java -jar target/shelf-0.1.jar`.\n")
    put(result, "src/Shelf.java", "class Shelf {}\n")
    put(result, "target/shelf-0.1.jar", _BINARY)
    names, done = _packaged_names(result)
    assert not [name for name in names if name.startswith("target/")]
    [item] = done.verification.advisory
    assert item.what == ("Built during the run and not in the download: target/shelf-0.1.jar. "
                         "Build it again to get it")
    assert done.verification.counts.shippedUnenforced == 0
    assert not [entry for entry in done.recipe["open_items"] if "shelf-0.1.jar" in entry["what"]]


def test_a_built_file_in_the_download_under_another_name_is_not_called_missing(tmp_path):
    """The recipe, the report and the README of the download say the same, as does the edit that starts from it."""
    result = tmp_path / "besser_llm_example"
    put(result, "README.md", "The build writes `target/shelf-0.1.jar`.\n")
    put(result, "src/Shelf.java", "class Shelf {}\n")
    put(result, "target/shelf-0.1.jar", _BINARY)
    put(result, "deliverables/shelf.jar", _BINARY)
    names, done = _packaged_names(result)
    assert "deliverables/shelf.jar" in names and "target/shelf-0.1.jar" not in names
    assert runner_module.BUILT_LEFT_OUT not in done.recipe
    assert done.verification.advisory == []
    assert "not in the download" not in (result / "BESSER_GENERATION.md").read_text(encoding="utf-8")

    edit = tmp_path / "besser_llm_edit"
    runner_module._seed_workspace_from_base(str(result), str(edit))
    _names, done = _packaged_names(edit)
    assert runner_module.BUILT_LEFT_OUT not in done.recipe


def test_the_deliverables_folder_is_an_ordinary_one(monkeypatch, tmp_path):
    """The prompt sends a finished file there: it reaches every place, an archive too, and a key none."""
    from besser.spec_driven_agent.agent.tools import EXECUTION_TOOLS
    from besser.spec_driven_agent.pipeline.constants import DELIVERABLES_DIR
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator

    assert f"{DELIVERABLES_DIR}/" in next(t for t in EXECUTION_TOOLS if t["name"] == "run_command")["description"]
    rel, plugin, private = (f"{DELIVERABLES_DIR}/{name}" for name in ("bookshelf-setup.bin", "plugin.zip", "a.jks"))
    result = tmp_path / "besser_llm_example"
    put(result, "server.py", "app = None\n")
    put(result, ".gitignore", LLMOrchestrator._GITIGNORE)
    root = type(tmp_path)(_seed_run("4" * 32, with_secret_env=False))
    put(root, ".gitignore", LLMOrchestrator._GITIGNORE)
    for folder in (result, root):
        put(folder, rel, _BINARY)
        put(folder, plugin, _zip({"plugin.txt": "x\n"}))
        put(folder, private, _BINARY)

    def deliverables(paths) -> list[str]:
        return sorted(path for path in paths if path.startswith(f"{DELIVERABLES_DIR}/"))

    names, done = _packaged_names(result)
    assert deliverables(names) == [rel, plugin] and DELIVERABLES_DIR in done.topLevel
    assert deliverables(entry["path"] for entry in done.recipe["output_files"]) == [rel, plugin]
    runner_module.drop_installed_dependencies(str(result))
    runner_module._seed_workspace_from_base(str(result), str(tmp_path / "seed"))
    assert deliverables(_files(tmp_path / "seed")) == [rel, plugin]
    files, warnings = _push(monkeypatch, "4" * 32)
    assert deliverables(files) == [rel, plugin] and warnings == []


def test_a_deliverable_the_gitignore_keeps_out_of_the_push_is_said(monkeypatch, tmp_path):
    root = type(tmp_path)(_seed_run("3" * 32, with_secret_env=False))
    put(root, ".gitignore", "*.bin\n")
    put(root, "deliverables/shelf.bin", _BINARY)
    put(root, "cache/other.bin", _BINARY)
    files, warnings = _push(monkeypatch, "3" * 32)
    assert not [path for path in files if path.endswith(".bin")]
    assert warnings == ["deliverables/shelf.bin was not pushed: the app's .gitignore excludes it. "
                        "The run's download has it."]


def test_the_push_never_deletes_what_it_leaves_out(monkeypatch, tmp_path):
    """The repository holds an earlier version of a file that grew past GitHub's limit, and of one now withheld."""
    root = type(tmp_path)(_seed_run("2" * 32, with_secret_env=False))
    put(root, "deliverables/shelf.bin", _BINARY * 20)
    put(root, "deliverables/shelf.apk", _zip({"release.jks": _BINARY}))
    held = {path: "0" for path in ("deliverables/shelf.bin", "deliverables/shelf.apk", "old.py")}
    github_sync._record_run_seed(str(root), "test-owner", "bookshelf", "a" * 40, held)
    monkeypatch.setattr(github_sync, "GITHUB_MAX_FILE_BYTES", 5_000)
    fake = _FakeGitHubService()
    _install(monkeypatch, fake)
    reply = _post({"run_id": "2" * 32, "projectExport": _project_export(),
                   "deploy_config": {"repo_name": "bookshelf", "use_existing": True}},
                  headers={"X-GitHub-Session": "sess"})
    assert reply.status_code == 200, reply.text
    assert fake.push["preserve_existing_files"] is False  # what is absent and not kept is deleted
    assert [fake.push["keep_path"](path) for path in held] == [True, True, False]


def test_the_push_holds_it_although_the_gitignore_names_its_folder(monkeypatch, tmp_path):
    root = _seed_run("6" * 32, with_secret_env=False)
    bookshelf(type(tmp_path)(root))
    files, warnings = _push(monkeypatch, "6" * 32)
    assert _built(files) == [SETUP]
    assert warnings == []


def test_the_push_says_what_github_refuses_for_its_size(monkeypatch, tmp_path):
    root = _seed_run("5" * 32, with_secret_env=False)
    bookshelf(type(tmp_path)(root))
    put(type(tmp_path)(root), SETUP, _BINARY * 20)
    monkeypatch.setattr(github_sync, "GITHUB_MAX_FILE_BYTES", 5_000)
    files, warnings = _push(monkeypatch, "5" * 32)
    assert _built(files) == []
    assert len(warnings) == 1 and warnings[0].startswith(f"{SETUP} was not pushed")


def test_a_named_file_the_run_did_not_build_is_an_open_item(tmp_path):
    result = tmp_path / "besser_llm_example"
    bookshelf(result)
    (result / SETUP).unlink()
    orchestrator = _build_orchestrator(result)
    orchestrator._validation_issues = [
        issue for issue in orchestrator._verify_workspace() if issue.message.startswith("not delivered:")]
    orchestrator._save_recipe("Build a desktop installer", 1.0)
    recipe = json.loads(json.dumps(orchestrator.saved_recipe))

    states = verification_states(recipe)
    [item] = open_items_ledger({"shippedUnenforced": states["shippedUnenforced"]}, None, "r1")
    assert item["state"] == "not_met"
    assert item["what"].startswith(f"{SETUP} is not in the download")
    assert not [issue for issue in recipe["validation_issues"] if issue["severity"] == "blocker"]


def test_a_run_that_built_nothing_for_the_user_delivers_what_it_did_before(tmp_path):
    base = tmp_path / "base"
    bookshelf(base)
    put(base, "backend/main_api.py", "app = None\n")
    put(base, "scripts/build_desktop.sh", "make\n")
    runner_module._seed_workspace_from_base(str(base), str(tmp_path / "seed"))
    assert _built(_files(tmp_path / "seed")) == []
    runner_module.drop_installed_dependencies(str(base))
    assert not (base / "dist").exists() and not (base / "frontend" / "dist").exists()
