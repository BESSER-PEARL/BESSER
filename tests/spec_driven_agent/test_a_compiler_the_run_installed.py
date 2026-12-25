"""The agent unpacked Go into its own $HOME (``$HOME/go/bin``, ``$HOME/gosdk/go/bin``: recorded runs,
December 2026), and ``go vet ./... && go build`` ended with 0. The final check read the server's PATH
alone and told the user that nothing had compiled the Go code."""
import os
import shutil
import subprocess

import pytest

import besser.spec_driven_agent.execution.sandbox as sandbox_mod
from besser.spec_driven_agent.validation import toolchain
from besser.spec_driven_agent.validation.issues import uncompiled_language

PROJECTS = {
    "Go": ("go", toolchain._collect_go_issues, {"go.mod": "module library\n\ngo 1.22\n", "main.go": "package main\n"}),
    "Rust": ("cargo", toolchain._collect_cargo_issues,
             {"Cargo.toml": '[package]\nname = "x"\n', "src/main.rs": "fn main() {}\n"}),
    "Kotlin": ("kotlinc", toolchain._collect_kotlinc_issues,
               {"build.gradle.kts": "plugins {}\n", "src/main/kotlin/App.kt": "fun main() {}\n"}),
    "Java": ("javac", toolchain._collect_javac_issues,
             {"pom.xml": "<project/>\n", "src/main/java/x/Main.java": "package x;\nclass Main {}\n"}),
}


class _Sandbox:
    """Stands in for ``run_confined``: records each command and answers the compile with ``error``."""

    def __init__(self, error="", broken=(), refuses=False):
        self.calls, self.error, self.broken, self.refuses = [], error, broken, refuses

    def __call__(self, argv, **kwargs):
        self.calls.append((argv, kwargs))
        if self.refuses:
            raise sandbox_mod.SandboxUnavailable("no sandbox")
        if any(part in argv[0] for part in self.broken):
            return subprocess.CompletedProcess(argv, 126, "", "Exec format error")
        error = self.error if len(argv) > 2 else ""
        return subprocess.CompletedProcess(argv, 1 if error else 0, "", error)


@pytest.fixture
def server(tmp_path, monkeypatch):
    """A server without compilers, whose shell gives the run its own ``$HOME``."""
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: None)
    monkeypatch.setattr(sandbox_mod, "shell_home_is_the_runs", lambda: True)

    def unconfined(*args, **kwargs):
        raise AssertionError("a compiler the model fetched ran beside the server")
    monkeypatch.setattr(toolchain, "run_bounded", unconfined)
    workspace = tmp_path / "run"
    workspace.mkdir()
    return workspace


def _project(workspace, language):
    binary, collect, files = PROJECTS[language]
    for rel, text in files.items():
        path = workspace / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return binary, lambda: collect(str(workspace))


def _install(workspace, folder, binary):
    path = workspace.parent / f"{workspace.name}.sandbox-home" / folder / binary
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o755)
    return str(path)


@pytest.mark.parametrize("language", PROJECTS)
@pytest.mark.parametrize("folder", ["go/bin", "gosdk/go/bin", ".cargo/bin"])
def test_the_final_check_compiles_with_it_inside_the_sandbox(server, monkeypatch, language, folder):
    binary, check = _project(server, language)
    installed = _install(server, folder, binary)
    sandbox = _Sandbox()
    monkeypatch.setattr(sandbox_mod, "run_confined", sandbox)
    assert check() == []
    assert len(sandbox.calls) == 2, "its version, then the compile"
    for argv, kwargs in sandbox.calls:
        assert argv[0] == installed and kwargs["require_sandbox"] is True and not kwargs.get("network")
        assert kwargs["env"]["PATH"].split(os.pathsep)[0] == os.path.dirname(installed)


def test_a_compile_error_it_finds_is_a_finding(server, monkeypatch):
    binary, check = _project(server, "Go")
    _install(server, "go/bin", binary)
    monkeypatch.setattr(sandbox_mod, "run_confined", _Sandbox("# library\n./main.go:3:5: undefined: broken\n"))
    assert check() == ["go [.]: ./main.go:3:5: undefined: broken"]


@pytest.mark.parametrize("language", PROJECTS)
def test_without_one_the_user_is_still_told(server, monkeypatch, language):
    _, check = _project(server, language)
    sandbox = _Sandbox()
    monkeypatch.setattr(sandbox_mod, "run_confined", sandbox)
    assert uncompiled_language(check()[0]) == language and sandbox.calls == []


def test_one_for_another_processor_is_passed_over(server, monkeypatch):
    """Two of the recorded runs unpacked the amd64 build on an arm64 server first."""
    binary, check = _project(server, "Go")
    _install(server, "amd64/bin", binary)
    monkeypatch.setattr(sandbox_mod, "run_confined", _Sandbox(broken=("amd64",)))
    assert uncompiled_language(check()[0]) == "Go"
    working = _install(server, "go/bin", binary)
    sandbox = _Sandbox(broken=("amd64",))
    monkeypatch.setattr(sandbox_mod, "run_confined", sandbox)
    assert check() == [] and sandbox.calls[-1][0][0] == working


def test_nothing_of_the_run_starts_without_its_sandbox(server, monkeypatch):
    binary, check = _project(server, "Go")
    _install(server, "go/bin", binary)
    monkeypatch.setattr(sandbox_mod, "run_confined", _Sandbox(refuses=True))
    assert uncompiled_language(check()[0]) == "Go"
    sandbox = _Sandbox()
    monkeypatch.setattr(sandbox_mod, "run_confined", sandbox)
    monkeypatch.setattr(sandbox_mod, "shell_home_is_the_runs", lambda: False)
    assert uncompiled_language(check()[0]) == "Go" and sandbox.calls == []


def test_modules_are_read_where_the_agent_fetched_them(server, monkeypatch):
    binary, check = _project(server, "Go")
    _install(server, "go/bin", binary)
    home = server.parent / "run.sandbox-home"
    (home / "gopath" / "pkg" / "mod" / "github.com").mkdir(parents=True)
    sandbox = _Sandbox()
    monkeypatch.setattr(sandbox_mod, "run_confined", sandbox)
    check()
    env = sandbox.calls[-1][1]["env"]
    assert env["GOMODCACHE"] == str(home / "gopath" / "pkg" / "mod") and env["GOPATH"] != str(home / "go")
