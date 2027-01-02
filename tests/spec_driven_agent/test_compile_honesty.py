"""Compile honesty (step-up plan S16, WS3).

Before: a compiled language nothing on the server compiles (Dart, C#, Swift, Go, and Java)
got a ``validation: the <language> compiler did not run`` note, a plain warning that counted
nowhere: a Flutter run read plain ``completed`` with ``notConfirmedCount`` 0 and no gap, though
not one of its files was compiled. Java was in that list even on the worker, which ships a JDK.

Now (decision D2 (a): no new outcome label): the note is ``validation unverified:``, so it adds 1
to ``notConfirmedCount``; it is a ``build`` gap the server sets (``checksOff``), so the run still
reads ``completed``; and it does not keep the checkpoint, since a resume cannot install a
compiler. With toolchain validation on, ``javac`` type-checks Java when it is on PATH (no
annotation processor runs, time-capped); a type error is a ``javac [...]`` blocker, and Java
whose dependencies javac cannot see is not compiled, never a blocker.

Reduced live baseline (S12 is not run): the 4 E0 Clinic rows on Sonnet at ``1cc9eca49`` and the
36 earlier rows in ``harness-out/live/`` are FastAPI apps; none carries an uncompiled note, so
none of them changes. Every behaviour here is proven offline; the real ``javac`` test runs where
a working JDK is installed (the Linux verify image), and is skipped on a host with the macOS stub.
"""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.state.checkpoint import CHECKPOINT_FILENAME
from besser.spec_driven_agent.validation import toolchain
from besser.spec_driven_agent.validation.issues import (
    _classify_issue,
    is_completion_issue,
    is_configured_off,
    is_not_confirmed,
    required_check_unverified,
)
from besser.spec_driven_agent.validation.toolchain import _collect_uncompiled_source_issues
from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_record

DART_GAP = ("build", "nothing on this server compiled its Dart code", True)


class _Client:
    model = "mock-model"
    max_tokens = 4096

    def __init__(self) -> None:
        self.usage = UsageTracker("mock-model")

    def chat(self, **kwargs):  # pragma: no cover - no test here may call the LLM
        raise AssertionError("no LLM call expected")


@pytest.fixture
def orch(simple_library_book_model, tmp_path):
    orchestrator = LLMOrchestrator(
        llm_client=_Client(), domain_model=simple_library_book_model,
        output_dir=str(tmp_path), enable_checkpointing=True, enable_tracing=False,
    )
    orchestrator._validation_issues = []
    return orchestrator


def _flutter(root) -> None:
    (root / "lib").mkdir()
    (root / "lib" / "main.dart").write_text("void main() {}\n", encoding="utf-8")


def _done_counts(findings, gaps):
    """The done event's ``notConfirmedCount`` and ``checksOff``, as the runner computes them."""
    not_confirmed = sum(1 for issue in findings if is_not_confirmed(issue) and not is_configured_off(issue))
    return not_confirmed, [kind for kind, _, off in map(run_record.as_gap, gaps) if off]


# ---------------------------------------------------------------------------
# The uncompiled-source note
# ---------------------------------------------------------------------------

def test_an_uncompiled_language_is_not_confirmed_and_counted(tmp_path):
    _flutter(tmp_path)
    note, = _collect_uncompiled_source_issues(str(tmp_path), frozenset())
    issue = _classify_issue(note)
    assert note.startswith("validation unverified: the Dart compiler did not run")
    assert "1 file(s) were not compiled" in note
    assert issue.severity == "warning" and not is_completion_issue(issue)
    # notConfirmedCount: a check that reached no conclusion, and no server switch says so.
    assert is_not_confirmed(issue) and not is_configured_off(issue)


def test_the_note_keeps_the_user_wording_of_a_check_that_did_not_run(tmp_path):
    from besser.spec_driven_agent.validation.user_wording import user_sentence

    _flutter(tmp_path)
    note, = _collect_uncompiled_source_issues(str(tmp_path), frozenset())
    said = user_sentence(note)
    assert said.startswith("Not run: the Dart compiler (the build server has no Dart toolchain")
    assert user_sentence("javac [.]: Main.java:4: error: x") == "The code does not compile."


def test_a_dart_project_is_a_build_gap_the_server_sets_and_still_reads_completed(orch, tmp_path):
    _flutter(tmp_path)
    orch._validation_issues = [_classify_issue(m) for m in _collect_uncompiled_source_issues(
        str(tmp_path), frozenset())]
    gaps = orch.verification_gaps()
    assert DART_GAP in gaps
    assert _done_counts(orch._validation_issues, gaps) == (1, ["build"])
    facts = run_record.RunFacts()
    facts.stop(stop_reason="completed", cancelled=False, cap_breach=False, timed_out=False,
               incomplete=False, blocker_count=0, cost=0.1, not_confirmed=1, gaps=gaps)
    # D2 (a): no label change; the counter and the gap carry the evidence.
    assert facts.outcome == "completed"
    assert run_record.run_gaps(gaps) == []


def test_two_uncompiled_languages_are_one_gap(orch, tmp_path):
    _flutter(tmp_path)
    (tmp_path / "server.go").write_text("package main\n", encoding="utf-8")
    orch._validation_issues = [_classify_issue(m) for m in _collect_uncompiled_source_issues(
        str(tmp_path), frozenset())]
    assert [gap for gap in orch.verification_gaps() if gap[0] == "build"] == [
        ("build", "nothing on this server compiled its Dart and Go code", True)]


def test_a_switched_off_build_and_an_uncompiled_language_are_two_build_gaps(orch, tmp_path):
    """A React frontend and a Dart app on a server with toolchain validation off: two ``build``
    gaps the server sets, each with its reason. The done event names the class once
    (``test_checks_off_names_each_class_once.py``)."""
    _flutter(tmp_path)
    (tmp_path / "package.json").write_text('{"name": "app", "scripts": {"build": "vite build"}}', encoding="utf-8")
    (tmp_path / "index.html").write_text('<div id="root"></div>', encoding="utf-8")
    orch.enable_toolchain_validation = False
    orch._validation_issues = [_classify_issue(m) for m in _collect_uncompiled_source_issues(
        str(tmp_path), frozenset())]
    assert [gap for gap in orch.verification_gaps() if gap[0] == "build"] == [
        ("build", "the build check is off on this server", True), DART_GAP]


def test_an_uncompiled_language_does_not_keep_the_checkpoint(orch, tmp_path):
    """A resume cannot install a compiler: keeping the checkpoint would only offer a resume that
    ends the same way. Before, the note was no not-confirmed finding, so it kept none either."""
    _flutter(tmp_path)
    checkpoint = tmp_path / CHECKPOINT_FILENAME
    orch._phase2_exited_cleanly = True
    orch._validation_issues = [_classify_issue(m) for m in _collect_uncompiled_source_issues(
        str(tmp_path), frozenset())]
    checkpoint.write_text("{}", encoding="utf-8")
    orch._finish_checkpoint()
    assert not checkpoint.exists()


def test_a_check_a_resume_can_settle_still_keeps_the_checkpoint(orch, tmp_path):
    """The exemption is the uncompiled note only, not every ``validation unverified:``."""
    checkpoint = tmp_path / CHECKPOINT_FILENAME
    orch._phase2_exited_cleanly = True
    orch._checkpointing_enabled = False  # keep the file as written: no refresh from a real checkpoint
    orch._validation_issues = [_classify_issue(required_check_unverified("tsc [frontend]", "timed out after 60s"))]
    checkpoint.write_text("{}", encoding="utf-8")
    orch._finish_checkpoint()
    assert checkpoint.exists()


# ---------------------------------------------------------------------------
# javac
# ---------------------------------------------------------------------------

_TYPE_ERROR = (
    "{root}/src/main/java/demo/Main.java:4: error: incompatible types: String cannot be converted to int\n"
    '        int count = "three";\n'
    "                     ^\n"
    "1 error\n"
)


def _java(root, body: str = 'int count = "three";', imports: str = "") -> None:
    package = root / "src" / "main" / "java" / "demo"
    package.mkdir(parents=True)
    (root / "pom.xml").write_text("<project/>\n", encoding="utf-8")
    (package / "Main.java").write_text(
        f"package demo;\n{imports}\npublic class Main {{\n    void run() {{ {body} }}\n}}\n", encoding="utf-8")


def _fake_javac(monkeypatch, *, returncode: int = 1, stderr: str = "", calls: list | None = None):
    real_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: "/usr/bin/javac" if name == "javac"
                        else real_which(name, *a, **k))

    def run(args, **kwargs):
        if calls is not None:
            calls.append((list(args), kwargs))
        return subprocess.CompletedProcess(args, returncode, "", stderr.format(root=kwargs["cwd"]))

    monkeypatch.setattr(toolchain, "run_bounded", run)


def test_a_java_type_error_is_a_blocker(tmp_path, monkeypatch):
    _java(tmp_path)
    calls = []
    _fake_javac(monkeypatch, stderr=_TYPE_ERROR, calls=calls)
    issues = toolchain._collect_javac_issues(str(tmp_path))
    assert issues == ["javac [.]: src/main/java/demo/Main.java:4: error: incompatible types: "
                      "String cannot be converted to int"]
    assert _classify_issue(issues[0]).severity == "blocker"
    (argv, kwargs), = calls
    # No annotation processor runs (one on the class path would be model-written code), and it is time-capped.
    assert "-proc:none" in argv and kwargs["timeout"] == toolchain._JAVAC_TIMEOUT_SECONDS
    # The class path is the empty scratch output folder: no class file in the workspace is read.
    assert argv[argv.index("-cp") + 1] == argv[argv.index("-d") + 1]
    assert argv[-1] == str(tmp_path / "src" / "main" / "java" / "demo" / "Main.java")


def test_build_output_is_not_compiled_again(tmp_path, monkeypatch):
    """``mvn package`` copies generated sources under ``target/``: passed again, each class would
    be a ``duplicate class`` blocker."""
    _java(tmp_path)
    copied = tmp_path / "target" / "generated-sources" / "demo"
    copied.mkdir(parents=True)
    (copied / "Main.java").write_text("package demo;\npublic class Main {}\n", encoding="utf-8")
    calls = []
    _fake_javac(monkeypatch, returncode=0, calls=calls)
    assert toolchain._collect_javac_issues(str(tmp_path)) == []
    (argv, _), = calls
    assert [arg for arg in argv if arg.endswith(".java")] == [
        str(tmp_path / "src" / "main" / "java" / "demo" / "Main.java")]


def test_java_whose_dependencies_javac_cannot_see_is_not_compiled_and_no_blocker(tmp_path, monkeypatch):
    """A Spring project's Maven dependencies are not on the build server: each import of one is
    an error, which says nothing about the generated code."""
    _java(tmp_path, body="", imports="import org.springframework.boot.SpringApplication;")
    _fake_javac(monkeypatch, stderr=(
        "{root}/src/main/java/demo/Main.java:2: error: package org.springframework.boot does not exist\n"
        "import org.springframework.boot.SpringApplication;\n"
        "                               ^\n"
        "{root}/src/main/java/demo/Main.java:4: error: cannot find symbol\n"
        "2 errors\n"))
    note, = toolchain._collect_javac_issues(str(tmp_path))
    issue = _classify_issue(note)
    assert note.startswith("validation unverified: the Java compiler [.] did not run")
    assert "org.springframework.boot" in note
    assert is_not_confirmed(issue) and not is_completion_issue(issue)


_JAVAFX_MODULE_INFO = "module demo {\n    requires javafx.controls;\n}\n"
# What javac 21 prints for that module-info (the S51 image): it stops at the module, no package error follows.
_JAVAFX_MODULE_NOT_FOUND = (
    "{root}/src/main/java/module-info.java:2: error: module not found: javafx.controls\n"
    "    requires javafx.controls;\n"
    "                   ^\n"
    "1 error\n"
)


def test_a_module_javac_cannot_see_is_not_compiled_and_no_blocker(tmp_path, monkeypatch):
    """A JavaFX app's ``module-info.java`` requires a module the JDK does not ship. Before, javac's
    ``module not found`` was a ``javac [.]:`` blocker the repair loop would "fix" by editing a
    correct ``requires``."""
    _java(tmp_path, body="")
    (tmp_path / "src" / "main" / "java" / "module-info.java").write_text(_JAVAFX_MODULE_INFO, encoding="utf-8")
    _fake_javac(monkeypatch, stderr=_JAVAFX_MODULE_NOT_FOUND)
    note, = toolchain._collect_javac_issues(str(tmp_path))
    assert toolchain.JAVAC_DEPENDENCIES_UNSEEN + " (module javafx.controls not found)" in note
    assert is_not_confirmed(_classify_issue(note)) and not is_completion_issue(_classify_issue(note))


def test_a_javac_that_cannot_start_is_not_a_blocker(tmp_path, monkeypatch):
    """The macOS ``/usr/bin/javac`` stub exits 1 with no located error."""
    _java(tmp_path)
    _fake_javac(monkeypatch, stderr="The operation couldn't be completed. Unable to locate a Java Runtime.\n")
    note, = toolchain._collect_javac_issues(str(tmp_path))
    assert note.startswith("validation unverified: the Java compiler [.] did not run")
    assert not is_completion_issue(_classify_issue(note))


def test_a_javac_that_times_out_is_not_a_blocker(tmp_path, monkeypatch):
    _java(tmp_path)
    _fake_javac(monkeypatch)

    def slow(args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    monkeypatch.setattr(toolchain, "run_bounded", slow)
    note, = toolchain._collect_javac_issues(str(tmp_path))
    assert note.startswith("validation unverified: the Java compiler [.] did not run") and "timed out" in note


def test_no_javac_on_path_is_the_uncompiled_note(tmp_path, monkeypatch):
    _java(tmp_path)
    real_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: None if name == "javac"
                        else real_which(name, *a, **k))
    note, = toolchain._collect_javac_issues(str(tmp_path))
    assert note.startswith("validation unverified: the Java compiler did not run completely (the build server "
                           "has no Java toolchain; 1 file(s)")


def test_a_workspace_without_java_runs_no_javac(tmp_path, monkeypatch):
    calls = []
    _fake_javac(monkeypatch, calls=calls)
    _flutter(tmp_path)
    assert toolchain._collect_javac_issues(str(tmp_path)) == [] and calls == []


def test_each_build_file_folder_is_its_own_javac_module(tmp_path, monkeypatch):
    for module in ("api", "core"):
        (tmp_path / module).mkdir()
        _java(tmp_path / module)
    calls = []
    _fake_javac(monkeypatch, returncode=0, calls=calls)
    assert toolchain._collect_javac_issues(str(tmp_path)) == []
    assert sorted(os.path.relpath(kwargs["cwd"], tmp_path) for _, kwargs in calls) == ["api", "core"]


def test_toolchain_validation_compiles_java_instead_of_noting_it(orch, tmp_path, monkeypatch):
    """Phase 3 with the toolchain on: a javac blocker, and no uncompiled note for Java beside it."""
    _java(tmp_path)
    _fake_javac(monkeypatch, stderr=_TYPE_ERROR)
    orch.enable_toolchain_validation = True
    messages = [issue.message for issue in orch._verify_workspace()]
    assert any(m.startswith("javac [.]: ") for m in messages)
    assert not any("Java compiler" in m for m in messages)


def test_toolchain_validation_off_still_notes_java(orch, tmp_path, monkeypatch):
    _java(tmp_path)
    calls = []
    _fake_javac(monkeypatch, calls=calls)
    messages = [issue.message for issue in orch._verify_workspace()]
    assert calls == []
    assert any(m.startswith("validation unverified: the Java compiler did not run") for m in messages)


def _javac_works() -> bool:
    javac = shutil.which("javac")
    if not javac:
        return False
    try:
        return subprocess.run([javac, "-version"], capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


@pytest.mark.skipif(not _javac_works(), reason="no working javac on this host (the macOS stub, or none)")
def test_a_real_java_type_error_is_a_blocker_and_good_java_is_clean(tmp_path):
    bad, good, spring, javafx = tmp_path / "bad", tmp_path / "good", tmp_path / "spring", tmp_path / "javafx"
    for folder in (bad, good, spring, javafx):
        folder.mkdir()
    _java(bad)
    _java(good, body='String count = "three";')
    _java(spring, body="SpringApplication.run(Main.class);",
          imports="import org.springframework.boot.SpringApplication;")
    _java(javafx, body="", imports="import javafx.application.Application;")
    (javafx / "src" / "main" / "java" / "module-info.java").write_text(_JAVAFX_MODULE_INFO, encoding="utf-8")
    note, = toolchain._collect_javac_issues(str(javafx))
    assert toolchain.JAVAC_DEPENDENCIES_UNSEEN + " (module javafx.controls not found)" in note
    blockers = toolchain._collect_javac_issues(str(bad))
    assert blockers == ["javac [.]: src/main/java/demo/Main.java:4: error: incompatible types: "
                        "String cannot be converted to int"]
    assert _classify_issue(blockers[0]).severity == "blocker"
    assert toolchain._collect_javac_issues(str(good)) == []
    note, = toolchain._collect_javac_issues(str(spring))
    assert toolchain.JAVAC_DEPENDENCIES_UNSEEN + " (package org.springframework.boot does not exist)" in note
    assert not is_completion_issue(_classify_issue(note))
    # javac wrote no class file into the workspace.
    assert not list(good.rglob("*.class"))


def test_a_javac_blocker_gets_its_re_run_command():
    from besser.spec_driven_agent.validation.issues import ValidationIssue

    blocker = ValidationIssue("blocker", "javac [api]: src/Main.java:4: error: x")
    assert toolchain._toolchain_commands_for([blocker], shell_tools=False) == [
        '`javac -proc:none -nowarn -d /tmp/out $(find . -name "*.java")` in api']
