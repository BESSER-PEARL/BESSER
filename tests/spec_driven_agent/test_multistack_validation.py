"""Tests for multi-stack validation generality and false-blocker fixes."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from besser.spec_driven_agent.execution import sandbox as sandbox_mod
from besser.spec_driven_agent.validation import toolchain, ui_probe
from besser.spec_driven_agent.validation.frontend_contract import collect_frontend_contract_issues
from besser.spec_driven_agent.validation.issues import (
    _classify_issue,
    finding_families,
    is_completion_issue,
    is_not_confirmed,
    uncompiled_language,
)


def _write_files(root, files: dict[str, str]) -> str:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return str(root)


# ---------------------------------------------------------------------------
# 1. Next.js Server Actions in frontend_contract.py
# ---------------------------------------------------------------------------


def test_nextjs_server_action_in_separate_actions_file_is_not_flagged(tmp_path):
    workspace = _write_files(tmp_path, {
        "app/actions.ts": (
            '"use server";\n'
            "export async function createBook(formData: FormData) {\n"
            "  const title = formData.get('title');\n"
            "  await db.book.create({ data: { title } });\n"
            "}\n"
        ),
        "app/page.tsx": (
            "import { createBook } from './actions';\n"
            "export default function Page() {\n"
            "  return <form action={createBook}><input name='title' /><button type='submit'>Save</button></form>;\n"
            "}\n"
        ),
    })
    assert collect_frontend_contract_issues(workspace) == []


def test_nextjs_inline_server_action_and_single_quotes_are_not_flagged(tmp_path):
    workspace = _write_files(tmp_path, {
        "src/app/page.tsx": (
            "export default function NewItem() {\n"
            "  async function saveItem(formData: FormData) {\n"
            "    'use server';\n"
            "    await prisma.item.create({ data: { name: String(formData.get('name')) } });\n"
            "  }\n"
            "  return <form action={saveItem}><input name='name' /></form>;\n"
            "}\n"
        ),
    })
    assert collect_frontend_contract_issues(workspace) == []


@pytest.mark.parametrize("hook", ["useActionState", "useFormState"])
def test_nextjs_action_state_hooks_are_not_flagged(tmp_path, hook):
    workspace = _write_files(tmp_path, {
        "src/components/ItemForm.tsx": (
            f"import {{ {hook} }} from 'react';\n"
            "import { createItem } from '../actions';\n"
            "export function ItemForm() {\n"
            f"  const [state, formAction] = {hook}(createItem, null);\n"
            "  return <form action={formAction}><input name='title' /></form>;\n"
            "}\n"
        ),
    })
    assert collect_frontend_contract_issues(workspace) == []


def test_nextjs_onsubmit_calling_use_server_action_is_not_flagged(tmp_path):
    workspace = _write_files(tmp_path, {
        "app/actions.ts": '"use server";\nexport async function save(fd: FormData) {}\n',
        "app/Form.tsx": (
            "import { save } from './actions';\n"
            "export function Form() {\n"
            "  const handle = async (e: React.FormEvent<HTMLFormElement>) => {\n"
            "    e.preventDefault();\n"
            "    await save(new FormData(e.currentTarget));\n"
            "  };\n"
            "  return <form onSubmit={handle}><input name='x' /></form>;\n"
            "}\n"
        ),
    })
    assert collect_frontend_contract_issues(workspace) == []


@pytest.mark.parametrize("form_jsx", [
    "<form><input name='title' /><button type='submit'>Save</button></form>",
    '<form action="/api/save" method="POST"><input name="title" /></form>',
    '<form action={"/api/save"}><input name="title" /></form>',
    "// 'use server'\n<form><input name='title' /></form>",
])
def test_broken_plain_html_forms_are_still_flagged(tmp_path, form_jsx):
    workspace = _write_files(tmp_path, {
        "src/App.tsx": f"export default function App() {{ return ({form_jsx}); }}\n",
    })
    issues = collect_frontend_contract_issues(workspace)
    assert any("renders forms but makes no HTTP" in i for i in issues), issues
    assert all(_classify_issue(i).severity == "blocker" for i in issues)


def test_noop_onsubmit_is_still_flagged_even_with_use_server(tmp_path):
    workspace = _write_files(tmp_path, {
        "app/actions.ts": '"use server";\nexport async function save() {}\n',
        "app/Page.tsx": (
            "export default function Page() {\n"
            "  return <form onSubmit={() => {}}><input /></form>;\n"
            "}\n"
        ),
    })
    issues = collect_frontend_contract_issues(workspace)
    assert any("onSubmit does nothing" in i for i in issues), issues


@pytest.mark.parametrize("files", [
    {
        "src/App.tsx": (
            '/* \n "use server" \n */\n'
            "export default function App() {\n"
            "  return <form><input name='title' /><button type='submit'>Save</button></form>;\n"
            "}\n"
        ),
    },
    {
        "src/App.tsx": (
            "const doc = `\n"
            '"use server";\n'
            "`;\n"
            "export default function App() {\n"
            "  return <form><input name='title' /><button type='submit'>Save</button></form>;\n"
            "}\n"
        ),
    },
    {
        "app/actions.ts": '/*\n"use server";\n*/\nexport async function noop() {}\n',
        "app/page.tsx": (
            "export default function Page() {\n"
            "  return <form><input name='title' /></form>;\n"
            "}\n"
        ),
    },
])
def test_use_server_in_comment_or_template_literal_does_not_suppress_form_blocker(tmp_path, files):
    workspace = _write_files(tmp_path, files)
    issues = collect_frontend_contract_issues(workspace)
    assert any("renders forms but makes no HTTP" in i for i in issues), issues
    assert all(_classify_issue(i).severity == "blocker" for i in issues)


def test_real_use_server_with_leading_comment_still_passes(tmp_path):
    workspace = _write_files(tmp_path, {
        "app/actions.ts": (
            "/* server actions */\n"
            '/* doc */ "use server";\n'
            "export async function createItem(formData: FormData) {}\n"
        ),
        "app/page.tsx": (
            "import { createItem } from './actions';\n"
            "export default function Page() {\n"
            "  return <form action={createItem}><input name='title' /></form>;\n"
            "}\n"
        ),
    })
    assert collect_frontend_contract_issues(workspace) == []


# ---------------------------------------------------------------------------
# 2. Next.js .next/ handling in ui_probe.py
# ---------------------------------------------------------------------------


def test_ui_probe_reports_nextjs_ssr_build_honestly(tmp_path, monkeypatch):
    (tmp_path / "frontend" / ".next" / "server").mkdir(parents=True)
    monkeypatch.setattr(ui_probe, "find_browser", lambda: "/usr/bin/chromium")
    report = ui_probe.collect_screen_report(str(tmp_path), ["frontend"])
    assert len(report["issues"]) == 1
    msg = report["issues"][0]
    assert msg.startswith("screens: not run (")
    assert ".next/" in msg
    assert "Node runtime" in msg
    assert "no index.html to serve" not in msg
    assert _classify_issue(msg).severity == "warning"


def test_ui_probe_still_uses_static_out_index_if_present_alongside_dot_next(tmp_path):
    (tmp_path / "frontend" / ".next").mkdir(parents=True)
    out = tmp_path / "frontend" / "out"
    out.mkdir(parents=True)
    (out / "index.html").write_text("<html></html>", encoding="utf-8")
    assert ui_probe._build_output(str(tmp_path / "frontend")) == str(out)


def test_ui_probe_keeps_no_index_html_note_when_no_dot_next_exists(tmp_path, monkeypatch):
    (tmp_path / "frontend").mkdir(parents=True)
    monkeypatch.setattr(ui_probe, "find_browser", lambda: "/usr/bin/chromium")
    report = ui_probe.collect_screen_report(str(tmp_path), ["frontend"])
    assert report["issues"] == ["screens: not run ([frontend] the build wrote no index.html to serve)"]


# ---------------------------------------------------------------------------
# 3. Kotlin Spring Boot false blocker in toolchain.py::_collect_kotlinc_issues
# ---------------------------------------------------------------------------


def _fake_kotlinc(monkeypatch, *, returncode: int = 1, stderr: str = ""):
    real_which = shutil.which
    monkeypatch.setattr(
        shutil, "which",
        lambda name, *a, **k: "/usr/bin/kotlinc" if name == "kotlinc" else real_which(name, *a, **k),
    )
    monkeypatch.setattr(
        toolchain, "run_bounded",
        lambda args, **kwargs: subprocess.CompletedProcess(args, returncode, "", stderr),
    )


def _kotlin_spring_project(tmp_path, build_file: str = "build.gradle.kts") -> str:
    src = tmp_path / "backend" / "src" / "main" / "kotlin" / "com" / "example"
    src.mkdir(parents=True)
    if build_file == "build.gradle.kts":
        (tmp_path / "backend" / "build.gradle.kts").write_text(
            'plugins { kotlin("jvm") version "1.9.22" }\n'
            'dependencies { implementation("org.springframework.boot:spring-boot-starter-web:3.2.0") }\n',
            encoding="utf-8",
        )
    elif build_file == "build.gradle":
        (tmp_path / "backend" / "build.gradle").write_text(
            "dependencies {\n  implementation 'org.springframework.boot:spring-boot-starter-data-jpa:3.2.0'\n}\n",
            encoding="utf-8",
        )
    else:
        (tmp_path / "backend" / "pom.xml").write_text(
            "<project><dependencies><dependency>"
            "<groupId>org.springframework.boot</groupId>"
            "<artifactId>spring-boot-starter-web</artifactId>"
            "</dependency></dependencies></project>\n",
            encoding="utf-8",
        )
    (src / "App.kt").write_text(
        "package com.example\n"
        "import org.springframework.boot.autoconfigure.SpringBootApplication\n"
        "import jakarta.persistence.Entity\n"
        "@SpringBootApplication\nclass App\n",
        encoding="utf-8",
    )
    return str(tmp_path)


@pytest.mark.parametrize("build_file, stderr", [
    ("build.gradle.kts", "backend/src/main/kotlin/com/example/App.kt:2:12: error: unresolved reference: springframework\n"
                         "backend/src/main/kotlin/com/example/App.kt:3:8: error: unresolved reference: jakarta\n"
                         "backend/src/main/kotlin/com/example/App.kt:4:2: error: unresolved reference: SpringBootApplication\n"),
    ("build.gradle", "backend/src/main/kotlin/com/example/App.kt:2:12: error: unresolved reference 'springframework'.\n"),
    ("pom.xml", "backend/src/main/kotlin/com/example/App.kt:2:12: error: unresolved reference: org\n"),
])
def test_kotlin_spring_missing_deps_emits_unverified_not_blocker(tmp_path, monkeypatch, build_file, stderr):
    workspace = _kotlin_spring_project(tmp_path, build_file=build_file)
    _fake_kotlinc(monkeypatch, stderr=stderr)
    issues = toolchain._collect_kotlinc_issues(workspace)
    assert len(issues) == 1
    note = issues[0]
    assert note.startswith("validation unverified:")
    assert toolchain.KOTLINC_DEPENDENCIES_UNSEEN in note
    assert uncompiled_language(note) == "Kotlin"
    classified = _classify_issue(note)
    assert is_not_confirmed(classified) and not is_completion_issue(classified)


def test_kotlin_spring_syntax_error_still_blocks(tmp_path, monkeypatch):
    workspace = _kotlin_spring_project(tmp_path)
    _fake_kotlinc(
        monkeypatch,
        stderr="backend/src/main/kotlin/com/example/App.kt:5:1: error: expecting '}'\n",
    )
    issues = toolchain._collect_kotlinc_issues(workspace)
    assert len(issues) == 1
    assert issues[0].startswith("kotlinc [backend/src/main/kotlin]: ")
    assert _classify_issue(issues[0]).severity == "blocker"


def test_kotlin_standalone_without_external_deps_still_blocks(tmp_path, monkeypatch):
    src = tmp_path / "svc" / "src" / "main" / "kotlin"
    src.mkdir(parents=True)
    (tmp_path / "svc" / "build.gradle.kts").write_text('plugins { kotlin("jvm") }\n', encoding="utf-8")
    (src / "App.kt").write_text("fun main() { missingHelper() }\n", encoding="utf-8")
    _fake_kotlinc(monkeypatch, stderr="svc/src/main/kotlin/App.kt:1:14: error: unresolved reference: missingHelper\n")
    issues = toolchain._collect_kotlinc_issues(str(tmp_path))
    assert len(issues) == 1
    assert issues[0].startswith("kotlinc [svc/src/main/kotlin]: ")
    assert _classify_issue(issues[0]).severity == "blocker"


def test_kotlin_with_external_deps_but_local_type_error_still_blocks(tmp_path, monkeypatch):
    workspace = _kotlin_spring_project(tmp_path)
    _fake_kotlinc(
        monkeypatch,
        stderr="backend/src/main/kotlin/com/example/App.kt:5:18: error: initializer type mismatch: expected Int, got String\n",
    )
    issues = toolchain._collect_kotlinc_issues(workspace)
    assert len(issues) == 1
    assert issues[0].startswith("kotlinc [backend/src/main/kotlin]: ")
    assert _classify_issue(issues[0]).severity == "blocker"


# ---------------------------------------------------------------------------
# 4. Bounded go vet check in toolchain.py and issues.py
# ---------------------------------------------------------------------------


def _fake_go(monkeypatch, *, returncode: int = 0, stdout: str = "", stderr: str = "", calls: list | None = None):
    real_which = shutil.which
    monkeypatch.setattr(
        shutil, "which",
        lambda name, *a, **k: "/usr/local/go/bin/go" if name == "go" else real_which(name, *a, **k),
    )

    def _confined(argv, **kwargs):
        if calls is not None:
            calls.append((list(argv), kwargs))
        return subprocess.CompletedProcess(argv, returncode, stdout, stderr)

    monkeypatch.setattr(sandbox_mod, "run_confined", _confined)


def _go_project(tmp_path, subdir: str = "backend") -> str:
    mod = tmp_path / subdir if subdir != "." else tmp_path
    mod.mkdir(parents=True, exist_ok=True)
    (mod / "go.mod").write_text("module example.com/app\n\ngo 1.22\n", encoding="utf-8")
    (mod / "main.go").write_text("package main\nfunc main() {}\n", encoding="utf-8")
    return str(tmp_path)


def test_go_vet_clean_runs_confined_offline(tmp_path, monkeypatch):
    workspace = _go_project(tmp_path)
    calls = []
    _fake_go(monkeypatch, returncode=0, calls=calls)
    assert toolchain._collect_go_issues(workspace) == []
    (argv, kwargs), = calls
    assert argv == ["/usr/local/go/bin/go", "vet", "./..."]
    assert kwargs["cwd"] == str(tmp_path / "backend")
    assert kwargs["env"]["GOPROXY"] == "off"
    assert kwargs["env"]["GOCACHE"].startswith(sandbox_mod.sandbox_home(workspace))
    assert kwargs["timeout"] == toolchain._GO_VET_TIMEOUT_SECONDS


def test_go_vet_no_go_mod_returns_empty(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text("print(1)\n", encoding="utf-8")
    calls = []
    _fake_go(monkeypatch, calls=calls)
    assert toolchain._collect_go_issues(str(tmp_path)) == []
    assert calls == []


def test_go_files_without_go_mod_emit_uncompiled_note(tmp_path, monkeypatch):
    (tmp_path / "cmd" / "server").mkdir(parents=True)
    (tmp_path / "cmd" / "server" / "main.go").write_text("package main\nfunc main() {}\n", encoding="utf-8")
    calls = []
    _fake_go(monkeypatch, calls=calls)
    issues = toolchain._collect_go_issues(str(tmp_path))
    assert calls == []
    assert len(issues) == 1
    assert issues[0].startswith("validation unverified:")
    assert "no go.mod found to run go vet" in issues[0]
    assert uncompiled_language(issues[0]) == "Go"
    classified = _classify_issue(issues[0])
    assert is_not_confirmed(classified) and not is_completion_issue(classified)


def test_go_files_outside_go_mod_module_emit_uncompiled_note(tmp_path, monkeypatch):
    workspace = _go_project(tmp_path, subdir="backend")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "tool.go").write_text("package main\nfunc main() {}\n", encoding="utf-8")
    calls = []
    _fake_go(monkeypatch, returncode=0, calls=calls)
    issues = toolchain._collect_go_issues(workspace)
    assert len(calls) == 1
    assert len(issues) == 1
    assert "no go.mod found to run go vet" in issues[0]
    assert uncompiled_language(issues[0]) == "Go"
    assert not is_completion_issue(_classify_issue(issues[0]))


def test_go_subpackage_inside_go_mod_does_not_emit_uncompiled_note(tmp_path, monkeypatch):
    workspace = _go_project(tmp_path, subdir="backend")
    (tmp_path / "backend" / "cmd" / "api").mkdir(parents=True)
    (tmp_path / "backend" / "cmd" / "api" / "server.go").write_text("package main\nfunc main() {}\n", encoding="utf-8")
    calls = []
    _fake_go(monkeypatch, returncode=0, calls=calls)
    assert toolchain._collect_go_issues(workspace) == []
    assert len(calls) == 1


def test_go_vet_missing_binary_reports_unverified_and_uncompiled_fallback(tmp_path, monkeypatch):
    workspace = _go_project(tmp_path)
    real_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name, *a, **k: None if name == "go" else real_which(name, *a, **k))
    issues = toolchain._collect_go_issues(workspace)
    assert len(issues) == 1
    assert issues[0].startswith("validation unverified:")
    assert uncompiled_language(issues[0]) == "Go"
    assert not is_completion_issue(_classify_issue(issues[0]))
    uncompiled = toolchain._collect_uncompiled_source_issues(workspace, frozenset())
    assert any("Go" in u for u in uncompiled)


@pytest.mark.parametrize("stderr", [
    'main.go:4:2: missing go.sum entry for module providing package github.com/gin-gonic/gin; to add it:\n\tgo mod download',
    "main.go:4:2: no required module provides package github.com/gin-gonic/gin; to add it:\n\tgo get github.com/gin-gonic/gin",
    'go: github.com/gin-gonic/gin@v1.9.1: module lookup disabled by GOPROXY=off',
    'go: Get "https://proxy.golang.org/...": dial tcp: lookup proxy.golang.org: Temporary failure in name resolution',
])
def test_go_vet_offline_module_errors_emit_validation_unverified(tmp_path, monkeypatch, stderr):
    workspace = _go_project(tmp_path)
    _fake_go(monkeypatch, returncode=1, stderr=stderr)
    issues = toolchain._collect_go_issues(workspace)
    assert len(issues) == 1
    assert issues[0].startswith("validation unverified: the Go compiler [backend] did not run")
    classified = _classify_issue(issues[0])
    assert is_not_confirmed(classified) and not is_completion_issue(classified)


@pytest.mark.parametrize("exc", [
    sandbox_mod.SandboxUnavailable("no sandbox"),
    subprocess.TimeoutExpired(["go", "vet", "./..."], 120),
    OSError("go vanished"),
])
def test_go_vet_runner_failures_emit_validation_unverified(tmp_path, monkeypatch, exc):
    workspace = _go_project(tmp_path)
    real_which = shutil.which
    monkeypatch.setattr(
        shutil, "which",
        lambda name, *a, **k: "/usr/local/go/bin/go" if name == "go" else real_which(name, *a, **k),
    )

    def _boom(*_a, **_k):
        raise exc

    monkeypatch.setattr(sandbox_mod, "run_confined", _boom)
    issues = toolchain._collect_go_issues(workspace)
    assert len(issues) == 1
    assert issues[0].startswith("validation unverified: the Go compiler [backend] did not run")
    assert not is_completion_issue(_classify_issue(issues[0]))


def test_go_vet_real_errors_emit_go_blockers_and_truncate(tmp_path, monkeypatch):
    workspace = _go_project(tmp_path)
    stderr = "# example.com/app\n" + "\n".join(
        f"./main.go:{i}:5: undefined: broken_{i}" for i in range(1, 13)
    )
    _fake_go(monkeypatch, returncode=1, stderr=stderr)
    issues = toolchain._collect_go_issues(workspace)
    assert len(issues) == 11
    assert issues[0] == "go [backend]: ./main.go:1:5: undefined: broken_1"
    assert _classify_issue(issues[0]).severity == "blocker"
    assert finding_families(issues[0]) == {("go", "backend")}
    assert issues[-1] == "go [backend]: (+2 more errors truncated)"
    assert _classify_issue(issues[-1]).severity == "style"
    assert toolchain._toolchain_commands_for([_classify_issue(issues[0])], shell_tools=False) == [
        "`go vet ./...` in backend"
    ]
