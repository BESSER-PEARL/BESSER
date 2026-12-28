"""The agent built the frontend, then deleted ``node_modules`` to leave the folder tidy (recorded run,
December 2026). The final check needs it, and asked the model for ``npm install``: a repair attempt of
three turns that changed no line. The harness installs by itself, as it does for a generated frontend."""
import json
import subprocess
from pathlib import Path

import pytest

import besser.spec_driven_agent.execution.sandbox as sandbox_mod
from besser.BUML.metamodel.structural import Class, DomainModel
from besser.spec_driven_agent.pipeline import orchestrator as orchestrator_mod
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator

# The package.json of the recorded run.
MANIFEST = {
    "name": "library-frontend", "private": True, "version": "1.0.0", "type": "module",
    "scripts": {"dev": "vite", "build": "vite build", "preview": "vite preview"},
    "dependencies": {"react": "^18.3.1", "react-dom": "^18.3.1", "react-router-dom": "^6.26.2"},
    "devDependencies": {"@vitejs/plugin-react": "^4.3.1", "vite": "^5.4.8"},
}


class _Usage:
    estimated_cost = 0.0


class _Client:
    model = "mock-model"
    usage = _Usage()


class _Npm:
    def __init__(self, works=True):
        self.works, self.installs, self.builds = works, [], 0

    def __call__(self, command, **kwargs):
        if command[1:3] == ["run", "build"]:
            self.builds += 1
        elif command[1] in ("install", "ci"):
            self.installs.append((command, kwargs))
            if not self.works:
                return subprocess.CompletedProcess(command, 1, "", "no network")
            (Path(kwargs["cwd"]) / "node_modules").mkdir()
        return subprocess.CompletedProcess(command, 0, "", "")


@pytest.fixture
def npm(monkeypatch):
    npm = _Npm()
    monkeypatch.setattr("shutil.which", lambda name, *a, **k: "/tools/npm" if name == "npm" else None)
    monkeypatch.setattr(sandbox_mod, "run_confined", npm)
    monkeypatch.setattr(orchestrator_mod, "run_confined", npm)
    return npm


def _orch(tmp_path, *, shell=True):
    frontend = tmp_path / "frontend"
    (frontend / "src").mkdir(parents=True)
    (frontend / "package.json").write_text(json.dumps(MANIFEST), encoding="utf-8")
    (frontend / "vite.config.js").write_text(
        "import { defineConfig } from 'vite';\nimport react from '@vitejs/plugin-react';\n"
        "export default defineConfig({ plugins: [react()] });\n", encoding="utf-8")
    (frontend / "index.html").write_text(
        '<div id="root"></div><script type="module" src="/src/main.jsx"></script>', encoding="utf-8")
    (frontend / "src" / "main.jsx").write_text(
        "import React from 'react';\nimport { createRoot } from 'react-dom/client';\n"
        "createRoot(document.getElementById('root')).render(<p>Library</p>);\n", encoding="utf-8")
    # A Node package no check builds: nothing is installed for it.
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "package.json").write_text('{"name": "tools"}', encoding="utf-8")
    return LLMOrchestrator(
        llm_client=_Client(), domain_model=DomainModel(name="Library", types={Class(name="Book")}),
        output_dir=str(tmp_path), enable_tracing=False, enable_checkpointing=False,
        enable_toolchain_validation=True, allow_shell_tools=shell, enable_import_smoke_check=False,
        enable_requirements_ledger=False)


def _setup(issues):
    return [issue.message for issue in issues if issue.message.startswith("verification setup:")]


def test_the_final_check_installs_and_builds_without_a_repair_attempt(tmp_path, npm):
    orch = _orch(tmp_path)
    before = orch._workspace_revision()
    assert _setup(orch._collect_validation_issues()) == []
    (command, kwargs), = npm.installs
    assert kwargs["cwd"].endswith("frontend") and kwargs["network"] is True
    assert "--ignore-scripts" in command and "--no-package-lock" in command
    assert npm.builds == 1 and orch._workspace_revision() == before, "the app is left as the agent wrote it"
    orch._collect_validation_issues()
    assert len(npm.installs) == 1


def test_validate_app_still_installs_nothing(tmp_path, npm):
    result = _orch(tmp_path)._validate_app()
    assert npm.installs == [] and any("npm install" in issue or "install" in issue for issue in result["issues"])


def test_a_failed_install_is_asked_of_the_agent_and_not_repeated(tmp_path, npm):
    npm.works = False
    orch = _orch(tmp_path)
    assert len(_setup(orch._collect_validation_issues())) == 1
    assert len(_setup(orch._collect_validation_issues())) == 1 and len(npm.installs) == 1


def test_it_does_not_install_where_shell_tools_are_off(tmp_path, npm):
    _orch(tmp_path, shell=False)._collect_validation_issues()
    assert npm.installs == []
