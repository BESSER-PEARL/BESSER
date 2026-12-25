"""The project's own files in a folder named as a build's reach every delivery; a build's output reaches none."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import zipfile
from types import SimpleNamespace

import pytest

from besser.spec_driven_agent.agent.prompt_builder import build_inventory
from besser.spec_driven_agent.state import agent_trace
from besser.spec_driven_agent.state.project_files import record_project_files
from besser.utilities.web_modeling_editor.backend.services.spec_driven import github_sync
from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import SmartGenerationRunner
from tests.spec_driven_agent.test_built_results import _BINARY, put
from tests.spec_driven_agent.test_phase3_toolchain import _build_orchestrator
from tests.utilities.web_modeling_editor.backend._runtime import make_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven.test_push_smart_to_github import (
    reset_registry,  # noqa: F401
)
from tests.utilities.web_modeling_editor.backend.spec_driven.test_runner import _build_request

# One tree per tool: what is written with ``write_file``, then what its build leaves.
TREES = {
    "go": ({"go.mod": "module loans\n", "main.go": "package main\n", "internal/build/version.go": "package build\n"},
           ["build/loans", "dist/loans_linux.tar"]),
    "java": ({"pom.xml": "<project/>\n", "src/main/java/x/target/Target.java": "package x.target;\n"},
             ["target/classes/x/target/Target.class", "target/loans.jar"]),
    "gradle": ({"app/build.gradle.kts": "plugins {}\n", "app/src/main/kotlin/build/Plan.kt": "package build\n"},
               ["app/build/classes/Plan.class", "app/build/libs/app.jar", ".gradle/cache.bin"]),
    "cargo": ({"Cargo.toml": "[package]\n", "src/main.rs": "mod target;\n", "src/target/mod.rs": "pub struct T;\n"},
              ["target/debug/loans", "target/debug/deps/loans.d", "target/debug/build/x/out/gen.rs"]),
    "python": ({"pyproject.toml": "[project]\n", "loans/target/__init__.py": "TARGET = 1\n"},
               ["build/lib/loans/target/__init__.py", "dist/loans-1.0.tar.gz", "dist/loans-1.0-py3-none-any.whl"]),
    "node": ({"package.json": "{}\n", "build/webpack.config.js": "module.exports = {}\n", "src/index.js": "go()\n"},
             ["dist/index.html", "dist/assets/index-1a2b.js", "node_modules/lib/dist/lib.js", "build/cache.bin"]),
    "dotnet": ({"Loans/Loans.csproj": "<Project/>\n", "Loans/Program.cs": "return 0;\n", "bin/setup": "#!/bin/sh\n"},
               ["Loans/bin/Debug/net9.0/Loans.dll", "Loans/bin/Debug/net9.0/Loans.runtimeconfig.json",
                "Loans/obj/project.assets.json"]),
}


def _files(root) -> list[str]:
    return sorted(rel for folder, _dirs, names in os.walk(root) for name in names
                  if not (rel := os.path.relpath(os.path.join(folder, name), root).replace(os.sep, "/")
                          ).startswith((".besser", ".agent-trace", "BESSER_GENERATION", "buml/")))


def _write(orchestrator, files: dict[str, str]) -> None:
    for number, (path, content) in enumerate(files.items()):
        [reply] = orchestrator._execute_tool_blocks([SimpleNamespace(
            type="tool_use", id=str(number), name="write_file", input={"path": path, "content": content})], number)
        assert orchestrator.tool_calls_log[-1]["success"], reply


def _package(result, orchestrator) -> tuple[list[str], object, object]:
    orchestrator._save_recipe("Build it", 1.0)
    runner = SmartGenerationRunner(_build_request(), runtime=make_runtime())
    runner.temp_dir = str(result)
    runner._t_orchestrator = orchestrator
    done, entry = runner._package_result(str(result))
    with zipfile.ZipFile(entry.file_path) as archive:
        names = sorted(name for name in archive.namelist()
                       if not name.startswith((".besser", ".agent-trace", "BESSER_GENERATION", "buml/")))
    return names, done, entry


def _pushed(result, tmp_path, name="push") -> list[str]:
    workdir = tmp_path / name
    workdir.mkdir()
    github_sync._copy_run_tree(str(result), str(workdir))
    return _files(workdir)


@pytest.mark.parametrize("tool", TREES)
def test_every_delivery_holds_the_source_and_no_build(tool, tmp_path):
    source, built = TREES[tool]
    result = tmp_path / "besser_llm_example"
    result.mkdir()
    orchestrator = _build_orchestrator(result)
    _write(orchestrator, source)
    for rel in built:
        put(result, rel, _BINARY)

    assert sorted(orchestrator._workspace_file_list()) == sorted(source)
    assert [item["path"] for item in orchestrator.executor._list_dir(str(result))
            if not item["path"].startswith(".besser")] == sorted(source)
    inventory = build_inventory(str(result), None, "none")
    assert all(rel in inventory for rel in source) and not any(rel in inventory for rel in built)

    names, done, entry = _package(result, orchestrator)
    assert names == sorted(source)
    assert sorted(item["path"] for item in done.recipe["output_files"]) == sorted(source)
    assert _pushed(result, tmp_path) == sorted(source)
    state = agent_trace.AttributionState.load(str(result))
    assert set(source) <= set(state.files) and not set(built) & set(state.files)

    seeded = tmp_path / "edit"
    runner_module._seed_workspace_from_base(str(result), str(seeded))
    assert _files(seeded) == sorted(source)
    unpacked = tmp_path / "edit-from-archive"
    unpacked.mkdir()
    runner_module._seed_workspace_from_archive(entry.file_path, str(unpacked), True)
    record_project_files(str(unpacked))
    assert _files(unpacked) == sorted(source)
    assert set(source) <= _build_orchestrator(unpacked)._files_at_start

    runner_module.drop_installed_dependencies(str(result))
    assert _files(result) == sorted(source)
    assert _pushed(result, tmp_path, "push-later") == sorted(source)


def test_the_builds_left_out_are_named_and_the_source_folder_is_not(tmp_path):
    result = tmp_path / "besser_llm_example"
    result.mkdir()
    orchestrator = _build_orchestrator(result)
    _write(orchestrator, TREES["go"][0] | TREES["dotnet"][0])
    for rel in TREES["go"][1] + TREES["dotnet"][1]:
        put(result, rel, _BINARY)
    _names, done, _entry = _package(result, orchestrator)
    assert done.recipe["run"]["excluded_from_delivery"]["paths"] == ["build/", "dist/", "Loans/bin/", "Loans/obj/"]


def test_secrets_databases_and_dependencies_stay_out_of_a_kept_folder(tmp_path):
    result = tmp_path / "besser_llm_example"
    result.mkdir()
    orchestrator = _build_orchestrator(result)
    key = "sk-ant-REALSECRET0123456789abcdefghij"
    _write(orchestrator, {"main.go": "package main\n", "internal/build/config.go": f'const Key = "{key}"\n',
                          "internal/build/.env": f"OPENAI_API_KEY={key}\n"})
    put(result, "internal/build/test.db", _BINARY)
    put(result, "internal/build/node_modules/lib/index.go", "package lib\n")
    record_project_files(str(result))  # as for a seed that holds them

    names, _done, entry = _package(result, orchestrator)
    assert names == ["internal/build/config.go", "main.go"]
    with zipfile.ZipFile(entry.file_path) as archive:
        assert not [name for name in archive.namelist() if key.encode() in archive.read(name)]
    assert _pushed(result, tmp_path) == ["internal/build/config.go", "main.go"]


def test_an_imported_repository_keeps_a_tracked_dist_and_its_new_bundles(tmp_path):
    """An edit that builds changes the page and renames the bundle: one without the other is a broken page."""
    repo = tmp_path / "repo"
    for rel in ("package.json", "src/app.js", "dist/index.html", "dist/assets/index-old.js", "build/webpack.config.js"):
        put(repo, rel)
    record_project_files(str(repo))
    edit = tmp_path / "besser_llm_edit"
    runner_module._seed_workspace_from_base(str(repo), str(edit))
    record_project_files(str(edit))
    assert _files(edit) == _files(repo)

    orchestrator = _build_orchestrator(edit)
    before = orchestrator._workspace_revision()
    os.remove(edit / "dist/assets/index-old.js")
    put(edit, "dist/index.html", "new\n")
    put(edit, "dist/assets/index-new.js", "new\n")
    put(edit, "build/out.bin", _BINARY)
    assert orchestrator._workspace_revision() == before, "a build is no edit of the source"
    orchestrator.executor.execute("read_file", {"path": "build/webpack.config.js"})
    _write(orchestrator, {"build/webpack.config.js": "edited\n"})
    assert orchestrator._workspace_revision() != before

    names, _done, _entry = _package(edit, orchestrator)
    assert names == ["build/webpack.config.js", "dist/assets/index-new.js", "dist/index.html", "package.json",
                     "src/app.js"]
    # The push deletes what the run held and lost, and nothing it never held.
    own = github_sync.recorded_files(str(edit))
    assert not github_sync._hidden_from_run("dist/assets/index-old.js", [], own)
    assert github_sync._hidden_from_run("target/never/held.rs", [], own)


def test_a_tracked_build_is_delivered_and_stays_out_of_what_the_agent_reads(tmp_path):
    """Its files would fill the inventory; what the agent writes there it sees again, in a later edit too."""
    repo = tmp_path / "repo"
    source = ["pom.xml", "src/main/java/App.java"]
    tracked = [f"{folder}/classes/shop/Part{number}.java" for folder in ("build", "target") for number in range(150)]
    for rel in source:
        put(repo, rel)
    plain = build_inventory(str(repo), None, "none")
    for rel in tracked:
        put(repo, rel, f"class {rel.split('/')[0].title()}Part {{}}\n")
    record_project_files(str(repo))
    assert build_inventory(str(repo), None, "none") == plain

    first = tmp_path / "besser_llm_first"
    runner_module._seed_workspace_from_base(str(repo), str(first))
    record_project_files(str(first))
    orchestrator = _build_orchestrator(first)
    _write(orchestrator, {"src/main/java/build/Plan.java": "class BuildPart {}\n"})
    names, _done, entry = _package(first, orchestrator)
    assert names == sorted([*source, "src/main/java/build/Plan.java", *tracked])

    second = tmp_path / "besser_llm_second"
    runner_module._seed_workspace_from_base(str(first), str(second))
    archive = tmp_path / "besser_llm_archive"
    archive.mkdir()
    runner_module._seed_workspace_from_archive(entry.file_path, str(archive), True)
    for seeded in (second, archive):
        record_project_files(str(seeded))
        assert [item["path"] for item in _build_orchestrator(seeded).executor._list_dir(str(seeded))
                if not item["path"].startswith((".besser", ".agent-trace", "BESSER_GEN", "buml/"))] == [
                    "pom.xml", "src/main/java/App.java", "src/main/java/build/Plan.java"]
        found = _build_orchestrator(seeded).executor.execute("search_in_files", {"pattern": "class BuildPart"})
        assert "Plan.java" in found and "build/classes" not in found
        assert len(github_sync.recorded_files(str(seeded))) == len(tracked) + 1


def test_an_edit_of_an_app_made_before_the_record_keeps_what_was_written_beside_a_csproj(tmp_path):
    base = tmp_path / "besser_llm_base"
    base.mkdir()
    orchestrator = _build_orchestrator(base)
    _write(orchestrator, {"Loans.csproj": "<Project/>\n", "bin/setup": "#!/bin/sh\n"})
    put(base, "bin/Debug/net9.0/Loans.dll", _BINARY)
    orchestrator._save_recipe("Build it", 1.0)
    os.remove(base / ".besser_project_files.json")

    edit = tmp_path / "besser_llm_edit"
    runner_module._seed_workspace_from_base(str(base), str(edit))
    record_project_files(str(edit))
    assert _files(edit) == ["Loans.csproj", "bin/setup"] == _pushed(base, tmp_path)
    assert "bin/setup" in build_inventory(str(edit), None, "none")
    runner_module.drop_installed_dependencies(str(base))
    assert _files(base) == ["Loans.csproj", "bin/setup"]


def test_an_import_records_what_the_repository_holds_in_build_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_module, "_run_workspace_root", lambda: str(tmp_path))

    class _GitHub:
        async def download_repo_tarball(self, owner, repo, ref, dest_dir):
            put(tmp_path / os.path.basename(dest_dir), "internal/build/version.go")

        async def get_commits(self, *_args, **_kwargs):
            return []

    _run_id, folder = asyncio.run(github_sync._import_repo_as_run(
        _GitHub(), "ana", "loans", "a" * 40, make_runtime().registry))
    runner_module._seed_workspace_from_base(folder, str(tmp_path / "edit"))
    assert _files(tmp_path / "edit") == ["internal/build/version.go"]


def test_a_failed_run_kept_for_a_resume_keeps_the_source(tmp_path):
    """No recipe is written then."""
    result = tmp_path / "besser_llm_example"
    result.mkdir()
    _write(_build_orchestrator(result), TREES["cargo"][0])
    put(result, "target/debug/loans", _BINARY)
    runner = SmartGenerationRunner(_build_request(), runtime=make_runtime())
    runner.temp_dir = str(result)
    runner._drop_dependencies_of_kept_workspace()
    assert _files(result) == sorted(TREES["cargo"][0])


@pytest.mark.parametrize("command, working_dir", [
    ("mkdir -p internal/build && cat > internal/build/version.go <<'EOF'\npackage build\nEOF", ""),
    ("cd internal && mkdir -p build && cat <<EOF | tee build/version.go\npackage build\nEOF", ""),
    ("mkdir -p build\ncat <<-'EOF' >> \"build/version.go\"\npackage build\nEOF\ngo vet ./... || true", "internal"),
])
def test_source_a_command_writes_from_a_heredoc_is_the_agents_own(command, working_dir, tmp_path):
    (tmp_path / "internal").mkdir()
    subprocess.run(command, shell=True, check=True, cwd=tmp_path / working_dir, capture_output=True)
    orchestrator = _build_orchestrator(tmp_path)
    orchestrator._record_project_files("run_command", {"command": command, "working_dir": working_dir})
    put(tmp_path, "internal/build/loans", _BINARY)
    assert "internal/build/version.go" in orchestrator._workspace_file_list()
    assert "internal/build/loans" not in orchestrator._workspace_file_list()


@pytest.mark.parametrize("command", [
    "npx esbuild src/a.ts --bundle > dist/bundle.js",
    "npx sass src/a.scss > dist/bundle.js && npm run build | tee dist/bundle.js",
    "node build.mjs <<EOF > dist/bundle.js\nlet a\nEOF",
    "cat <<EOF | npx esbuild > dist/bundle.js\nlet a\nEOF",
    # The text itself may name the command.
    "cat > README.md <<'EOF'\nRun:\n> dist/bundle.js\nnpx esbuild src/a.ts > dist/bundle.js\nEOF",
])
def test_what_a_build_command_prints_stays_out_of_every_delivery(command, tmp_path):
    result = tmp_path / "besser_llm_example"
    result.mkdir()
    orchestrator = _build_orchestrator(result)
    _write(orchestrator, {"src/a.ts": "let a = 1\n", "README.md": "# Demo\n"})
    for name in ("bundle.js", "chunk.js"):
        put(result, f"dist/{name}", "let a=1;\n")
    orchestrator._record_project_files("run_command", {"command": command})

    assert "dist/bundle.js" not in build_inventory(str(result), None, "none")
    names, _done, entry = _package(result, orchestrator)
    assert names == ["README.md", "src/a.ts"] == _pushed(result, tmp_path)
    seeded = tmp_path / "edit"
    runner_module._seed_workspace_from_base(str(result), str(seeded))
    assert _files(seeded) == ["README.md", "src/a.ts"]


def test_a_script_kept_in_a_build_folder_does_not_bring_the_bundles_beside_it(tmp_path):
    orchestrator = _build_orchestrator(tmp_path)
    _write(orchestrator, {"build/bundle.js": "require('esbuild')\n"})
    for number in range(3):
        put(tmp_path, f"build/chunk-{number}.js", "let a=1;\n")
    assert orchestrator._workspace_file_list() == ["build/bundle.js"]


def test_a_damaged_record_is_no_record(tmp_path):
    put(tmp_path, ".besser_project_files.json", json.dumps(["build/a.go"]))
    put(tmp_path, "build/a.go")
    assert _build_orchestrator(tmp_path)._workspace_file_list() == []
