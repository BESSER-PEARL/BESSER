"""The frontend checks judge the app, not the place they run in.

The build ran with ``CI=true``, where Create React App fails on a lint warning, and with no network, where
a Next.js app with a web font cannot build: both were blockers of a good app. And the type check of a
project made with ``npm create vite`` read no file and passed.
"""

from __future__ import annotations

import json
import os
import subprocess

import pytest

from besser.spec_driven_agent.execution import sandbox
from besser.spec_driven_agent.validation import toolchain
from besser.spec_driven_agent.validation.frontend_build import collect_frontend_build_issues
from besser.spec_driven_agent.validation.issues import _classify_issue

# What Next.js 15 and 16 print with no network (cut).
_FONT_15 = ("Failed to fetch font `Inter`: https://fonts.googleapis.com/css2?family=Inter\n"
            "Failed to compile.\n\napp/layout.js\n`next/font` error:\nFailed to fetch `Inter` from Google Fonts.\n")
_FONT_16 = ("Error: Turbopack build failed with 1 error:\n[next]/internal/font/google/inter_396b12ce.module.css\n"
            "Error: next/font: error:\nFailed to fetch Inter from Google Fonts.\n")
_FETCH = ("Error occurred prerendering page \"/\".\n[TypeError: fetch failed] {\n"
          "  [cause]: [Error: getaddrinfo ENOTFOUND api.example.com] {\n    code: 'ENOTFOUND'\n")


def _build(tmp_path, monkeypatch, code: int, output: str, verdicts=None) -> tuple[list[str], dict]:
    (tmp_path / "node_modules").mkdir(exist_ok=True)
    (tmp_path / "index.html").write_text("<div></div>", encoding="utf-8")
    (tmp_path / "package.json").write_text(json.dumps({"scripts": {"build": "x"}}), encoding="utf-8")
    seen: dict = {}

    def run(argv, **kwargs):
        seen.update(kwargs["env"])
        return subprocess.CompletedProcess(argv, code, output, "")

    monkeypatch.setenv("CI", "true")
    monkeypatch.setattr("shutil.which", lambda name: "/tools/npm")
    monkeypatch.setattr(sandbox, "run_confined", run)
    return collect_frontend_build_issues(
        str(tmp_path), enabled=True, allow_shell=True, source_revision=lambda: "1",
        build_verdicts={} if verdicts is None else verdicts, can_run=lambda: True), seen


def test_the_build_runs_as_a_users_does(tmp_path, monkeypatch):
    issues, env = _build(tmp_path, monkeypatch, 0, "")
    assert issues == [] and env and "CI" not in env


@pytest.mark.parametrize("output", [_FONT_15, _FONT_16, _FETCH])
def test_a_download_the_check_cannot_make_is_no_defect(tmp_path, monkeypatch, output):
    verdicts: dict = {}
    issues, _env = _build(tmp_path, monkeypatch, 1, output, verdicts)

    assert [_classify_issue(issue).severity for issue in issues] == ["warning"]
    assert "no network" in issues[0]
    assert verdicts == {}, "neither a pass nor a failure"


@pytest.mark.parametrize("output, network", [
    (_FONT_15 + "./app/page.js\nModule not found: Can't resolve './missing'\n", True),
    (_FONT_16 + "./app/page.js:1:1\nError: Module not found: Can't resolve './missing'\n", True),
    (_FONT_15 + "Error:   x Unexpected token. Did you mean `{'}'}`\nCaused by:\n    Syntax Error\n", True),
    (_FONT_15 + "Error: Cannot find module './missing-template.cjs'\ncode: 'MODULE_NOT_FOUND'\n", True),
    ("Error: Cannot find module './missing-template.cjs'\n" + _FONT_15, True),
    (_FONT_16 + "Error: ENOENT: no such file or directory, open 'template.html'\n", True),
    (_FONT_16 + "Error: Build plugin rejected configuration\n", True),
    (_FONT_15 + "[eslint]\nsrc/App.js\n  Line 7:15: 'total' is not defined  no-undef\n", True),
    ("Error occurred prerendering page \"/\".\nReferenceError: undefinedThing is not defined\n", False),
    ("[eslint]\nsrc/App.js\n  Line 7:15:  'total' is not defined  no-undef\n", False),
    ("TypeError: fetch failed: connect ECONNREFUSED 127.0.0.1:8000\n", False),
])
def test_a_defect_stays_a_blocker_beside_a_failed_download(tmp_path, monkeypatch, output, network):
    issues, _env = _build(tmp_path, monkeypatch, 1, output)

    assert [_classify_issue(issue).severity for issue in issues] == ["blocker"]
    assert ("no network" in issues[0]) is network


def test_a_mixed_build_failure_remains_a_cached_blocker(tmp_path, monkeypatch):
    verdicts = {}
    output = "Error: getaddrinfo ENOTFOUND fonts.invalid\nError: Cannot find module './template.cjs'\n"
    issues, _ = _build(tmp_path, monkeypatch, 1, output, verdicts)

    assert verdicts and "Cannot find module" in issues[0]
    again, _ = _build(tmp_path, monkeypatch, 0, "", verdicts)
    assert again == issues


@pytest.mark.parametrize("endpoint, severity", [("127.0.0.1:49279", "warning"), ("127.0.0.1:8000", "blocker")])
def test_a_refused_proxy_is_distinguished_from_an_apps_service(tmp_path, monkeypatch, endpoint, severity):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:49279")
    output = f"Error: connect ECONNREFUSED {endpoint}\n  errno: -61,\n  code: 'ECONNREFUSED',\n" + _FONT_15

    issues, _ = _build(tmp_path, monkeypatch, 1, output)

    assert [_classify_issue(issue).severity for issue in issues] == [severity]


def _tsc(tmp_path, monkeypatch, files: dict, said: dict, installed: bool = True) -> tuple[list[str], list[str]]:
    """The findings, and the configs tsc read, when it prints ``said[config]``."""
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    if installed:
        (tmp_path / "node_modules").mkdir()
    read = []

    def run(argv, *, cwd, **_kwargs):
        config = argv[-1]
        if config == toolchain._TSC_PROBE_NAME:
            with open(os.path.join(cwd, config), encoding="utf-8") as handle:
                config = json.load(handle)["extends"].removeprefix("./")
        read.append(config)
        out = said.get(config, "")
        return subprocess.CompletedProcess(argv, 2 if out else 0, out, "")

    monkeypatch.setattr("shutil.which", lambda name: "/tools/tsc" if name == "tsc" else None)
    monkeypatch.setattr(sandbox, "run_confined", run)
    return toolchain._collect_tsc_issues(str(tmp_path), True, True, {"node_modules"}), read


_VITE = {
    "tsconfig.json": '{\n  // npm create vite\n  "files": [],\n  "references": [\n'
                     '    { "path": "./tsconfig.app.json" },\n    { "path": "./tsconfig.node.json" },\n  ],\n}',
    "tsconfig.app.json": '{"include": ["src"]}',
    "tsconfig.node.json": '{"include": ["vite.config.ts"]}',
}
_UNDEFINED = "src/App.tsx(5,1): error TS2304: Cannot find name 'cuont'.\n"


@pytest.mark.parametrize("installed", [True, False])
def test_the_projects_a_vite_tsconfig_refers_to_are_checked(tmp_path, monkeypatch, installed):
    issues, read = _tsc(tmp_path, monkeypatch, _VITE, {"tsconfig.app.json": _UNDEFINED}, installed)

    assert read == (["."] if installed else ["tsconfig.json"]) + ["tsconfig.app.json", "tsconfig.node.json"]
    assert f"tsc [.]: {_UNDEFINED.strip()}" in issues
    assert not (tmp_path / toolchain._TSC_PROBE_NAME).exists()


def test_a_good_vite_project_has_no_finding(tmp_path, monkeypatch):
    assert _tsc(tmp_path, monkeypatch, _VITE, {})[0] == []


@pytest.mark.parametrize("files, expected", [
    ({"tsconfig.json": '{"include": ["src"], "references": [{"path": "./tsconfig.node.json"}]}'}, ["."]),
    ({"tsconfig.json": "{broken"}, ["."]),
    ({"tsconfig.json": '{"files": [], "references": [{"path": "../other"}, {"path": "./web"}]}',
      "web/tsconfig.json": '{"files": [], "references": [{"path": "./tsconfig.app.json"}, {"path": ".."}]}',
      "web/tsconfig.app.json": "{}"}, [".", "web/tsconfig.json", "web/tsconfig.app.json"]),
])
def test_other_configs_are_read_as_they_are(tmp_path, monkeypatch, files, expected):
    assert _tsc(tmp_path, monkeypatch, files, {})[1][:len(expected)] == expected


def test_a_component_only_its_own_compiler_reads_is_no_type_error(tmp_path, monkeypatch):
    said = ("src/main.ts(2,17): error TS2307: Cannot find module './App.vue' or its corresponding type "
            "declarations.\n")
    assert _tsc(tmp_path, monkeypatch, _VITE, {"tsconfig.app.json": said})[0] == []


@pytest.mark.parametrize("diagnostic", [
    "tsconfig.json(1,45): error TS6046: Argument for '--target' option must be: 'es2022'.",
    "tsconfig.json(1,63): error TS5024: Compiler option 'references' requires a value of type object.",
])
@pytest.mark.parametrize("installed", [True, False])
def test_a_solution_config_is_validated_as_well_as_its_sources(tmp_path, monkeypatch, diagnostic, installed):
    issues, _ = _tsc(tmp_path, monkeypatch, _VITE, {".": diagnostic, "tsconfig.json": diagnostic}, installed)

    assert f"tsc [.]: {diagnostic}" in issues
