"""Required frontend-build evidence, without granting shell/install permission."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from urllib.parse import urlsplit

from besser.spec_driven_agent.execution.process import _safe_subprocess_env, timeout_cause
from besser.spec_driven_agent.validation.issues import required_check_unverified, required_dependency_setup
from besser.utilities.workspace_fs import walk_plain

_EXCLUDED = {"node_modules", ".git", ".venv", "venv", "__pycache__", "dist", "build",
             ".next", "target", ".gradle"}
# The build runs with no network: a web font or data it downloads cannot be fetched here.
_DOWNLOAD_FAILED_RE = re.compile(r"\b(?:ENOTFOUND|EAI_AGAIN|ENETUNREACH)\b|Failed to fetch [^\n]*Google Fonts")
# Inspect every diagnostic, including errors from build scripts and plugins.
# Only known download diagnostics and their build summaries can be discounted.
_DIAGNOSTIC_RE = re.compile(
    r"\b(?:\w*error\w*|fail(?:ed|ure)|cannot|can't|fatal)\b|(?-i:\bE[A-Z_]{3,}\b)"
    r"|not (?:found|defined|exported)|Unexpected token", re.I)
# So can lines that never state the error: a warning, a stack or code frame, and what npm adds at the end.
_DOWNLOAD_CONTEXT_RE = re.compile(
    r"(?:\w*Error: )?Failed to fetch .*|.*TypeError: fetch failed.*|.*next/font.*error:.*"
    r"|.*Inlining of fonts failed\. .*"
    r"|(?:Error: )?Module not found: Can't resolve '@vercel/turbopack-next/internal/font/[^']+'"
    r"|Failed to compile\.?|(?:Error: )?(?:Turbopack )?[Bb]uild failed with \d+ errors?:?"
    r"|> Build failed because of webpack errors|Error occurred prerendering page .*"
    r"|.*Export encountered (?:an error|errors) on .*|> Build error occurred"
    r"|\[?(?:Error: )?Failed to collect page data for .*"
    r"|(?:\d+:\d+\s+)?[Ww]arn(?:ing)?\b.*|at \S.*|(?:> )?\d+ \|.*|npm (?:ERR!|error)(?: .*)?"
)
_APP_FRAMEWORKS = {"next", "nuxt", "@angular/core", "@sveltejs/kit"}


def _only_download_errors(output: str, env: dict) -> bool:
    """Whether every reported failure belongs to the unavailable download.

    A refused connection is attributable to this check only when it names
    the proxy passed to the build, rather than a service the app needs.
    """
    proxies = []
    for name, value in env.items():
        if name.upper() in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"}:
            try:
                proxy = urlsplit(value)
                if proxy.hostname and proxy.port:
                    proxies.append(f"connect ECONNREFUSED {proxy.hostname}:{proxy.port}")
            except ValueError:
                pass
    for line in output.splitlines():
        line = line.strip()
        if not _DIAGNOSTIC_RE.search(line):
            continue
        if (_DOWNLOAD_FAILED_RE.search(line) or _DOWNLOAD_CONTEXT_RE.fullmatch(line)
                or any(message in line for message in proxies)
                or (proxies and line.endswith("'ECONNREFUSED',"))):
            continue
        return False
    return True


def _has_html_entry(folder: str) -> bool:
    return any(os.path.isfile(os.path.join(folder, path)) for path in ("index.html", "public/index.html"))


def _is_framework_app(folder: str, manifest: dict) -> bool:
    dependencies = {
        name for key in ("dependencies", "devDependencies")
        for name in (manifest.get(key) if isinstance(manifest.get(key), dict) else {})
    }
    return bool(dependencies & _APP_FRAMEWORKS) and any(
        os.path.isdir(os.path.join(folder, path)) for path in ("app", "pages", "src", "server"))


def is_web_app_manifest(path: str) -> bool:
    """Whether the ``package.json`` at ``path`` is a web app's: one
    :func:`collect_frontend_build_issues` builds, not a library or another Node program."""
    folder = os.path.dirname(path)
    if _has_html_entry(folder):
        return True
    try:
        with open(path, encoding="utf-8-sig") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError):
        return False
    return isinstance(manifest, dict) and _is_framework_app(folder, manifest)


def install_markers(project_dir: str) -> tuple:
    """Stat of ``node_modules`` and npm's install record in it.

    ``node_modules`` is outside the workspace revision, yet decides what a
    build or ``tsc`` can resolve; an install changes these.
    """
    markers = []
    for path in ("node_modules", "node_modules/.package-lock.json"):
        try:
            stat = os.stat(os.path.join(project_dir, path))
            markers.append((stat.st_mtime_ns, stat.st_size))
        except OSError:
            markers.append(None)
    return tuple(markers)


def collect_frontend_build_issues(
    output_dir: str, *, enabled: bool, allow_shell: bool,
    source_revision: Callable[[], str], build_verdicts: dict,
    can_run: Callable[[], bool], timeout: float = 120, rewritten_builds: dict | None = None,
) -> list[str]:
    """Build discovered web apps only when explicitly authorized and installed.

    A generic successful shell command is not build evidence. This
    harness-owned check records its verdict - the failure finding, or ``None``
    for a pass - in ``build_verdicts`` per unchanged source and
    dependency-install markers, so Phase 3 does not rebuild (up to 120 s) a
    tree it already judged. A build that did not finish (timeout, no sandbox,
    source changed meanwhile) is no verdict and runs again. Entries are
    in-memory only; a resumed run checks again. The build script is
    model-authored, so it runs sandboxed with no network. ``rewritten_builds``
    maps a folder to the build script the final check's repair writes before it
    builds; that folder is not built until then.
    """
    from besser.spec_driven_agent.execution.sandbox import SandboxUnavailable, run_confined

    workspace = os.path.realpath(output_dir)
    issues = []

    def contained(path: str) -> bool:
        try:
            return os.path.commonpath([workspace, os.path.realpath(path)]) == workspace
        except ValueError:
            return False

    for folder, dirs, files in walk_plain(workspace):
        dirs[:] = sorted(d for d in dirs if d not in _EXCLUDED
                         and not d.startswith(".besser_") and contained(os.path.join(folder, d)))
        if "package.json" not in files:
            continue
        rel = os.path.relpath(folder, workspace).replace("\\", "/")
        label = f"frontend build [{rel}]"
        html_entry = _has_html_entry(folder)
        manifest_path = os.path.realpath(os.path.join(folder, "package.json"))
        try:
            if not contained(manifest_path):
                if html_entry:
                    issues.append(required_check_unverified(label, "package manifest is outside the workspace"))
                continue
            with open(manifest_path, encoding="utf-8-sig") as handle:
                manifest = json.load(handle)
            if not isinstance(manifest, dict):
                raise ValueError("package.json must contain an object")
        except (OSError, ValueError) as exc:
            if html_entry:
                issues.append(f"{label}: cannot read a valid package.json: {exc}")
            continue
        if not html_entry and not _is_framework_app(folder, manifest):
            continue  # libraries and unrelated Node packages are not web apps
        scripts = manifest.get("scripts") or {}
        build = scripts.get("build") if isinstance(scripts, dict) else None
        reason = None
        if not enabled:
            reason = "toolchain validation is disabled"
        elif not allow_shell:
            reason = "configured build scripts require explicitly enabled shell tools"
        elif not isinstance(build, str) or not build.strip():
            reason = "package.json has no configured build script"
        elif not can_run():
            reason = "validation was stopped or its budget exhausted"
        npm = None if reason else shutil.which("npm") or shutil.which("npm.cmd")
        if not reason and not npm:
            reason = "npm is unavailable"
        if reason:
            issues.append(required_check_unverified(label, reason))
            continue
        if not os.path.isdir(os.path.join(folder, "node_modules")):
            issues.append(required_dependency_setup(label, rel))
            continue  # the agent may use its authorized install tool; never install here
        rewritten = (rewritten_builds or {}).get(rel)
        if rewritten:
            issues.append(required_check_unverified(
                label, f'scripts.build is "{build}"; the final check rewrites it to "{rewritten}" before building'))
            continue
        revision = source_revision()
        key = (rel, revision, install_markers(folder), build)
        if key in build_verdicts:
            if build_verdicts[key]:
                issues.append(build_verdicts[key])
            continue
        try:
            # Without ``CI``: with it Create React App fails the build on a lint warning, and a user's build does not.
            env = _safe_subprocess_env()
            result = run_confined(
                [npm, "run", "build"], workspace=output_dir, cwd=folder, env=env,
                timeout=max(1, min(timeout, 120)),
            )
        except SandboxUnavailable as exc:
            issues.append(required_check_unverified(label, str(exc)))
            continue
        except subprocess.TimeoutExpired as exc:
            issues.append(required_check_unverified(label, timeout_cause(exc, "configured build timed out")))
            continue
        except OSError as exc:
            issues.append(required_check_unverified(label, f"could not launch build: {exc}"))
            continue
        unchanged = source_revision() == revision
        if result.returncode != 0:
            output = ((result.stdout or "") + "\n" + (result.stderr or "")).strip()
            finding = (f"{label}: configured npm run build failed (exit {result.returncode}): "
                       + (output[-2500:] or "no diagnostic output"))
            if _DOWNLOAD_FAILED_RE.search(output):
                if not _only_download_errors(output, env):
                    finding += "\n(This check has no network: the failed downloads above are no fault of the app.)"
                else:
                    finding = required_check_unverified(
                        label, "the build downloads a font or data, and this check has no network")
            issues.append(finding)
            if unchanged and finding.startswith(label):
                build_verdicts[key] = finding
        elif not unchanged:
            issues.append(required_check_unverified(label, "source changed during build; rerun against the final files"))
        else:
            build_verdicts[key] = None
    return issues
