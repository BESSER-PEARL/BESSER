"""Tools a run installs for itself belong in its ``$HOME``, not in the app it delivers.

A run unpacked a build toolchain into a folder of its workspace: the folder's name is on no
exclusion list, so thousands of its files were delivered, seeded and stored with the app. Another run
used ``$HOME``, which is deleted with the run, and delivered the app alone. The agent is told where
tools go, and told again by the command that fills a folder; whether a folder is a tool or part of
the app is its decision, so nothing is deleted and what stays is reported.
"""
import json
from types import SimpleNamespace

import pytest

from besser.spec_driven_agent.agent.tool_executor import _check_command_safety
from besser.spec_driven_agent.agent.tools import get_tools_for, parse_tool_result
from besser.spec_driven_agent.execution import sandbox
from besser.spec_driven_agent.execution.shell_session import ShellResult
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UsageTracker

MANY = 1001


def _fill(folder, files=MANY, size=0):
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(files):
        (folder / f"part{index}.bin").write_bytes(b"\x7fELF")
    if size:
        with open(folder / "large.bin", "wb") as handle:
            handle.truncate(size)  # sparse


class _Shell:
    """The run's shell: each command is the function that does what it would have done."""

    cwd = ""

    def __init__(self, commands, timed_out=False):
        self.commands, self.timed_out = commands, timed_out

    def relative_cwd(self):
        return "."

    def stop_processes(self, *args, **kwargs):
        pass

    def run(self, command, **kwargs):
        self.commands.get(command, lambda: None)()
        return ShellResult(None if self.timed_out else 0, "", "", timed_out=self.timed_out, persistent=True)


def _orchestrator(model, workspace, commands, **shell):
    client = SimpleNamespace(model="mock-model", usage=UsageTracker("mock-model"))
    orchestrator = LLMOrchestrator(llm_client=client, domain_model=model, output_dir=str(workspace),
                                   enable_checkpointing=False, allow_shell_tools=True)
    orchestrator.executor._shell = _Shell(commands, **shell)
    return orchestrator


def _run(orchestrator, command):
    return parse_tool_result(orchestrator.executor.execute("run_command", {"command": command}))


def _recipe(orchestrator, workspace):
    orchestrator._save_recipe("build it", 1.0)
    return json.loads((workspace / ".besser_recipe.json").read_text(encoding="utf-8"))


@pytest.fixture
def own_home(monkeypatch):
    monkeypatch.setattr(sandbox, "_policy", lambda: "auto")
    monkeypatch.setattr(sandbox, "sandbox_selftest_error", lambda: None)


def _description():
    tools = get_tools_for(has_domain_model=True, allow_shell=True)
    return next(tool["description"] for tool in tools if tool["name"] == "run_command")


# What the agent is told before it installs anything

def test_run_command_names_home_as_the_place_for_the_runs_tools(own_home):
    assert "under $HOME" in _description() and "no delivered file may name it" in _description()


def test_home_is_not_named_where_it_is_the_operators(monkeypatch):
    monkeypatch.setattr(sandbox, "sandbox_selftest_error", lambda: "no namespace sandbox")
    assert "$HOME" not in _description()
    monkeypatch.setattr(sandbox, "sandbox_selftest_error", lambda: None)
    monkeypatch.setattr(sandbox, "_policy", lambda: "off")
    assert "$HOME" not in _description()


# What the command that fills a folder answers

@pytest.mark.parametrize("folder,files,size", [(".kit", MANY, 0), ("kit/unpacked", MANY, 0),
                                               ("kit", 3, 51 * 1024 ** 2)])
def test_a_command_that_fills_a_folder_says_it_is_delivered(simple_library_book_model, tmp_path, own_home,
                                                            folder, files, size):
    orchestrator = _orchestrator(simple_library_book_model, tmp_path,
                                 {"unpack": lambda: _fill(tmp_path / folder, files, size)})

    note = _run(orchestrator, "unpack").get("large_folders_note", "")

    assert f"{folder.split('/')[0]}/ " in note and "delivered" in note and "$HOME" in note
    assert "no delivered file may name it" in note and "update the paths" not in note


def test_the_note_is_given_once_and_also_by_a_command_that_timed_out(simple_library_book_model, tmp_path, own_home):
    orchestrator = _orchestrator(simple_library_book_model, tmp_path,
                                 {"unpack": lambda: _fill(tmp_path / ".kit")}, timed_out=True)

    first, second = _run(orchestrator, "unpack"), _run(orchestrator, "build")

    assert ".kit/ " in first.get("large_folders_note", "")
    assert "large_folders_note" not in second


def test_nothing_is_sent_to_the_operators_home(simple_library_book_model, tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox, "sandbox_selftest_error", lambda: "no namespace sandbox")
    orchestrator = _orchestrator(simple_library_book_model, tmp_path,
                                 {"unpack": lambda: _fill(tmp_path / ".kit")})

    assert "large_folders_note" not in _run(orchestrator, "unpack")
    assert _recipe(orchestrator, tmp_path).get("large_folders_from_commands") == [".kit/ (1,001 files, 0 MB)"]


@pytest.mark.parametrize("command", ['mkdir -p "$HOME/kit" && mv .kit "$HOME/kit"', "mv .kit ~/kit"])
def test_the_move_the_note_asks_for_is_not_refused(command):
    assert _check_command_safety(command) is None


def test_tools_inside_an_app_folder_are_told_from_the_app(simple_library_book_model, tmp_path, own_home):
    orchestrator = _orchestrator(simple_library_book_model, tmp_path,
                                 {"unpack": lambda: _fill(tmp_path / "web" / ".kit")})
    orchestrator.executor._generator_files.add("web/src/main.ts")

    assert "web/.kit/ " in _run(orchestrator, "unpack").get("large_folders_note", "")


def _wrapper(workspace):
    _fill(workspace / "wrapper", files=2)


def _generated_client(workspace):
    _fill(workspace / "client")


def _finished_file(workspace):
    _fill(workspace / "deliverables", files=1, size=60 * 1024 ** 2)


def _dependencies_and_build(workspace):
    _fill(workspace / "node_modules" / "lib")
    _fill(workspace / "dist" / "assets")


@pytest.mark.parametrize("fill", [_wrapper, _generated_client, _finished_file, _dependencies_and_build])
def test_the_apps_own_folders_get_no_note(simple_library_book_model, tmp_path, own_home, fill):
    orchestrator = _orchestrator(simple_library_book_model, tmp_path, {"make": lambda: fill(tmp_path)})
    orchestrator.executor._generator_files.update(f"client/part{index}.bin" for index in range(MANY))

    assert "large_folders_note" not in _run(orchestrator, "make")
    assert _recipe(orchestrator, tmp_path).get("large_folders_from_commands", []) == []


def test_a_folder_there_at_the_start_gets_no_note(simple_library_book_model, tmp_path, own_home):
    _fill(tmp_path / "packages" / "core")
    orchestrator = _orchestrator(simple_library_book_model, tmp_path, {})

    assert "large_folders_note" not in _run(orchestrator, "build")
    assert _recipe(orchestrator, tmp_path).get("large_folders_from_commands", []) == []


# A file that names what is deleted with the run

def test_a_command_written_file_naming_the_runs_home_is_reported_and_never_deleted(simple_library_book_model, tmp_path):
    """No write tool wrote them, so nothing says they are not the app's, the root script included."""
    workspace = tmp_path / "besser_llm_0123abcd_x1"
    workspace.mkdir()
    (workspace / "kit.cfg").write_text("kit=/opt/kit\n", encoding="utf-8")
    named = f"kit={sandbox.sandbox_home(str(workspace))}/kit\n"

    def configure():
        for rel in ("kit.cfg", "desktop/kit.properties", "build-desktop.sh"):
            (workspace / rel).parent.mkdir(exist_ok=True)
            (workspace / rel).write_text(named, encoding="utf-8")
        # A compiled program holds the folder it was built in and does not need it.
        (workspace / "desktop" / "shelf.bin").write_bytes(b"\x7fELF\0" + named.encode())

    orchestrator = _orchestrator(simple_library_book_model, workspace, {"configure": configure})
    _run(orchestrator, "configure")

    recipe = _recipe(orchestrator, workspace)

    assert recipe["temporary_path_files"] == ["build-desktop.sh", "desktop/kit.properties", "kit.cfg"]
    assert recipe["scratch_files_removed"] == []
    assert (workspace / "build-desktop.sh").exists()


# What the run says of a folder that stayed

def test_a_folder_that_stayed_is_delivered_and_reported(simple_library_book_model, tmp_path):
    """Model weights or a vendored library look the same from outside: nothing is deleted."""
    orchestrator = _orchestrator(simple_library_book_model, tmp_path,
                                 {"fetch": lambda: _fill(tmp_path / "weights", files=2, size=51 * 1024 ** 2)})
    _run(orchestrator, "fetch")

    recipe = _recipe(orchestrator, tmp_path)

    assert recipe.get("large_folders_from_commands") == ["weights/ (3 files, 51 MB)"]
    assert (tmp_path / "weights" / "large.bin").exists()
    assert "weights/large.bin" in [entry["path"] for entry in recipe["output_files"]]


def test_a_folder_the_agent_moved_out_is_not_reported(simple_library_book_model, tmp_path, own_home):
    workspace = tmp_path / "run"
    workspace.mkdir()
    orchestrator = _orchestrator(simple_library_book_model, workspace, {
        "unpack": lambda: _fill(workspace / ".kit"),
        "mv": lambda: (workspace / ".kit").rename(tmp_path / "home")})
    assert _run(orchestrator, "unpack").get("large_folders_note")
    _run(orchestrator, "mv")

    recipe = _recipe(orchestrator, workspace)

    assert recipe.get("large_folders_from_commands", []) == []
    assert recipe["output_files"] == []
