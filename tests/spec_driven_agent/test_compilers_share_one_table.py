"""Rust, Kotlin, Java and Go are treated as TypeScript is by everything that reads a compiler's
finding: the note of a compile that did not run, the rule that keeps a repair, the re-run command.
"""
import shutil
import subprocess

import pytest

import besser.spec_driven_agent.execution.sandbox as sandbox_mod
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.pipeline.phase3_repair import _SOURCE_DEFECT_PREFIXES
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.validation import toolchain
from besser.spec_driven_agent.validation.issues import (
    _classify_issue,
    hidden_families,
    is_not_confirmed,
    uncompiled_language,
)
from besser.spec_driven_agent.validation.user_wording import user_sentence

# language: (binary, collector, files of one project in ``svc``, a compile error, dependencies it lacks)
PROJECTS = {
    "Rust": ("cargo", toolchain._collect_cargo_issues,
             {"svc/Cargo.toml": '[package]\nname = "x"\n', "svc/src/main.rs": "fn main() {}\n"},
             "src/main.rs:3:5: error[E0308]: mismatched types", "error: failed to get `serde` as a dependency"),
    "Kotlin": ("kotlinc", toolchain._collect_kotlinc_issues,
               {"svc/build.gradle.kts": 'dependencies { implementation("io.ktor:ktor-server-core:2.3.0") }\n',
                "svc/src/main/kotlin/App.kt": "import io.ktor.server.application.Application\nfun main() {}\n"},
               "App.kt:3:5: error: type mismatch", "App.kt:1:8: error: unresolved reference: io"),
    "Java": ("javac", toolchain._collect_javac_issues,
             {"svc/pom.xml": "<project/>\n", "svc/src/main/java/x/Main.java": "package x;\nclass Main {}\n"},
             "Main.java:3: error: incompatible types", "Main.java:2: error: package org.acme does not exist"),
    "Go": ("go", toolchain._collect_go_issues,
           {"svc/go.mod": "module x\n", "svc/main.go": "package main\n"},
           "./main.go:3:5: undefined: broken", "main.go:2:2: missing go.sum entry for module"),
}


class _Client:
    model = "mock-model"
    usage = UsageTracker("mock-model")

    def chat(self, *args, **kwargs):  # pragma: no cover - never called
        raise AssertionError("never called")


@pytest.fixture
def orch(tmp_path, simple_library_book_model):
    return LLMOrchestrator(llm_client=_Client(), domain_model=simple_library_book_model,
                           output_dir=str(tmp_path / "unused"), enable_tracing=False)


def _write(root, files):
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def _compiler(monkeypatch, binary, stderr="", raises=None):
    """``binary`` on PATH, printing ``stderr`` (a clean compile when empty) or raising."""
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: f"/tools/{name}" if name == binary else None)

    def run(args, **kwargs):
        if raises:
            raise raises
        return subprocess.CompletedProcess(args, 1 if stderr else 0, "", stderr)

    monkeypatch.setattr(toolchain, "run_bounded", run)
    monkeypatch.setattr(sandbox_mod, "run_confined", run)


def _not_kept(orch, before, after):
    """Why an attempt that fixed a syntax error is not kept, given the compiler's findings around it."""
    fixed = _classify_issue("Syntax error in cli.py line 1: bad")
    before, after = [fixed, *map(_classify_issue, before)], [*map(_classify_issue, after)]
    blockers = [i for i in before if i.severity == "blocker"], [i for i in after if i.severity == "blocker"]
    return orch._attempt_not_kept(*blockers, hidden_families(before), True, False, False,
                                  (0,) * 5, (0,) * 5, after_issues=after)


@pytest.mark.parametrize("language, cause", [
    *((language, cause) for language in PROJECTS for cause in ("missing", "timeout")),
    ("Rust", "dependencies"), ("Go", "dependencies")])
def test_a_repair_is_kept_when_the_compiler_runs_for_the_first_time(orch, tmp_path, monkeypatch, language, cause):
    binary, collect, files, error, unfetched = PROJECTS[language]
    _write(tmp_path, files)
    _compiler(monkeypatch, None if cause == "missing" else binary, unfetched,
              subprocess.TimeoutExpired(binary, 1) if cause == "timeout" else None)
    note, = before = collect(str(tmp_path))
    assert uncompiled_language(note) == language and is_not_confirmed(_classify_issue(note))
    assert user_sentence(note).startswith(f"Not run: the {language} compiler")

    _compiler(monkeypatch, binary, error)
    after = collect(str(tmp_path))
    assert _classify_issue(after[0]).severity == "blocker"
    assert _not_kept(orch, before, after) is None


@pytest.mark.parametrize("language", PROJECTS)
def test_a_repair_that_adds_a_compile_error_is_reverted(orch, tmp_path, monkeypatch, language):
    binary, collect, files, error, unfetched = PROJECTS[language]
    _write(tmp_path, files)
    _compiler(monkeypatch, binary)
    clean = collect(str(tmp_path))
    assert clean == []
    _compiler(monkeypatch, binary, error)
    broken = collect(str(tmp_path))
    assert "added an observed failure" in _not_kept(orch, clean, broken)

    # What did not run in another project, or for another compiler of this folder, excuses nothing.
    _write(tmp_path / "other", files)
    _compiler(monkeypatch, binary, raises=subprocess.TimeoutExpired(binary, 1))
    elsewhere = [note for note in collect(str(tmp_path)) if "[other/" in note]
    assert elsewhere and "added an observed failure" in _not_kept(orch, elsewhere, broken)
    tsc = "validation unverified: tsc [svc] did not run completely (timed out after 60s) - x"
    assert "added an observed failure" in _not_kept(orch, [tsc], broken)


@pytest.mark.parametrize("language, syntax_error", [
    ("Kotlin", "App.kt:3:5: error: expecting '}'"), ("Java", "Main.java:3: error: ';' expected")])
def test_a_syntax_error_beside_unseen_dependencies_is_judged(orch, tmp_path, monkeypatch, language, syntax_error):
    """These compilers parse before they miss a package: a syntax error added is reverted, one fixed is kept."""
    binary, collect, files, _, unseen = PROJECTS[language]
    _write(tmp_path, files)
    _compiler(monkeypatch, binary, unseen)
    parsed = collect(str(tmp_path))
    assert uncompiled_language(parsed[0]) == language
    _compiler(monkeypatch, binary, syntax_error)
    broken = collect(str(tmp_path))
    assert "added an observed failure" in _not_kept(orch, parsed, broken)
    before, after = [*map(_classify_issue, broken)], [*map(_classify_issue, parsed)]
    assert orch._attempt_not_kept(before, [], hidden_families(before), True, False, False,
                                  (0,) * 5, (0,) * 5, after_issues=after) is None


@pytest.mark.parametrize("language", PROJECTS)
def test_a_compile_error_gets_a_rerun_command_and_user_wording(tmp_path, monkeypatch, language):
    binary, collect, files, error, _ = PROJECTS[language]
    _write(tmp_path, files)
    _compiler(monkeypatch, binary, error)
    finding, = collect(str(tmp_path))
    command, = toolchain._toolchain_commands_for([_classify_issue(finding)])
    assert binary in command and "working_dir='svc" in command
    assert finding.startswith(_SOURCE_DEFECT_PREFIXES)
    assert user_sentence(finding) == "The code does not compile."


def test_the_fix_prompt_names_the_go_rerun_command(orch, monkeypatch):
    prompts = []

    def chat(*args, **kwargs):
        prompts.append(str(kwargs.get("messages") or args))
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text": "done"}]}

    monkeypatch.setattr(orch.client, "chat", chat)
    orch.allow_shell_tools = True
    orch._invoke_phase3_fix_loop([_classify_issue("go [svc]: ./main.go:3:5: undefined: broken")], True)
    assert "go vet ./..." in prompts[0]


ANDROID = {"build.gradle.kts": "", "app/build.gradle.kts": 'plugins { id("com.android.application") }\n',
           "app/src/main/java/x/MainActivity.kt": "class MainActivity\n",
           "core/build.gradle.kts": 'plugins { id("com.android.library") }\n',
           "core/src/main/java/x/Core.kt": "class Core\n"}


@pytest.mark.parametrize("files, count", [
    (ANDROID, 2),
    ({"build.gradle.kts": "", "src/commonMain/kotlin/A.kt": "class A\n"}, 1),
    ({"tool.kt": "fun main() {}\n"}, 1),
])
@pytest.mark.parametrize("installed", [True, False])
def test_kotlin_that_is_not_compiled_is_said_once_and_does_not_block(tmp_path, monkeypatch, files, count, installed):
    _write(tmp_path, files)
    _compiler(monkeypatch, "kotlinc" if installed else None, raises=AssertionError("kotlinc ran"))
    note, = toolchain._collect_kotlinc_issues(str(tmp_path))
    assert uncompiled_language(note) == "Kotlin" and f"{count} file(s) were not compiled" in note
    assert _classify_issue(note).severity == "warning"


def test_the_tests_of_a_compiled_kotlin_module_add_no_note(tmp_path, monkeypatch):
    _write(tmp_path, {**PROJECTS["Kotlin"][2], "svc/src/test/kotlin/AppTest.kt": "class AppTest\n"})
    _compiler(monkeypatch, "kotlinc")
    assert toolchain._collect_kotlinc_issues(str(tmp_path)) == []


def test_rust_without_a_manifest_is_said(tmp_path):
    _write(tmp_path, {"tool.rs": "fn main() {}\n"})
    note, = toolchain._collect_cargo_issues(str(tmp_path))
    assert uncompiled_language(note) == "Rust"
