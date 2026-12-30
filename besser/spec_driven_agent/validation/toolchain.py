"""Whether the generated project compiles on its own toolchain.

One collector per toolchain - ruff for Python, ``tsc`` for TypeScript,
``cargo check`` for Rust, ``kotlinc`` for Kotlin, ``javac`` for Java, ``go vet`` for Go
(``issues.COMPILERS``) - plus the two helpers that turn what they report into the
re-run commands and the reminder Phase 3 puts in front of the model.

A missing or disabled compiler is an unverified check, never a source defect:
reporting clean because nothing ran is how a frontend that does not compile
passes validation.

The run state each collector needs - the workspace, the tool-call log, the
two shell/toolchain permissions, the warn-once flag - is passed in. The flag
stays an orchestrator attribute and comes back out with the ruff issue list.
"""

from __future__ import annotations

import json
import logging
import os
import re as _re
import stat
from typing import NamedTuple

from besser.spec_driven_agent.state.checkpoint import _SNAPSHOT_DIR
from besser.spec_driven_agent.execution.process import (
    CommandStopped,
    _safe_subprocess_env,
    apply_child_limits,
    run_bounded,
    timeout_cause,
)
from besser.spec_driven_agent.validation.issues import (
    COMPILERS,
    DEPENDENCIES_UNSEEN,
    ValidationIssue,
    _check_did_not_run,
    required_check_unverified,
    required_dependency_setup,
    uncompiled_sources,
    _RUFF_BLOCKER_CODES,
    _RUFF_LINE_RE,
)
from besser.utilities.workspace_fs import (
    copy_plain_file,
    is_plain_file,
    is_plain_relpath,
    open_plain,
    open_plain_write,
    walk_plain,
    write_atomic_plain_bytes,
)
from besser.spec_driven_agent.pipeline.constants import WORKSPACE_SKIP_DIRS

logger = logging.getLogger(__name__)

# Compiled languages with no Phase 3 compiler check. ``.rs``, ``.kt`` and ``.java``
# are checked only when toolchain validation is on (see the orchestrator).
_UNCOMPILED_LANGUAGES = {
    ".dart": "Dart", ".cs": "C#", ".swift": "Swift", ".java": "Java", ".go": "Go",
    ".c": "C", ".cpp": "C++", ".cc": "C++", ".m": "Objective-C", ".gd": "GDScript",
    ".scala": "Scala", ".rs": "Rust", ".kt": "Kotlin",
}


def no_toolchain(language: str, count: int) -> str:
    """The note for ``count`` ``language`` files on a host that has no compiler for them."""
    return uncompiled_sources(
        language, f"the build server has no {language} toolchain; {count} file(s) were not compiled")


def _collect_uncompiled_source_issues(output_dir: str, compiled: frozenset[str]) -> list[str]:
    """One not-confirmed note per compiled language that nothing here compiles.

    A Flutter, .NET or Swift project gets no compiler check on the build
    server; without this note the run reads as verified. ``compiled`` holds the
    extensions a collector checks on this run (Rust, Kotlin and Java with the
    toolchain on).
    """
    counts: dict[str, int] = {}
    for root, dirs, files in walk_plain(output_dir):
        rel_root = os.path.relpath(root, output_dir).replace("\\", "/")
        if rel_root.startswith(_SNAPSHOT_DIR):
            dirs[:] = []
            continue
        dirs[:] = [d for d in dirs if d not in WORKSPACE_SKIP_DIRS and not d.startswith(".")]
        for name in files:
            ext = os.path.splitext(name)[1].lower()
            if ext in _UNCOMPILED_LANGUAGES and ext not in compiled:
                language = _UNCOMPILED_LANGUAGES[ext]
                counts[language] = counts.get(language, 0) + 1
    return [no_toolchain(language, count) for language, count in sorted(counts.items())]


# Formatting a few generated files takes seconds; more means ruff is stuck.
_RUFF_FORMAT_TIMEOUT_SECONDS = 60


def format_python_files(output_dir: str, rel_paths: list[str]) -> list[str]:
    """``ruff format`` the given workspace files; returns SKIPPED notes, if any.

    Formatting changes layout only (ruff checks the AST is unchanged), so it
    cannot alter what the validated code does. ruff writes in place and empties a
    file on a full disk, so it formats copies; an original is replaced whole or kept.
    """
    import shutil as _shutil
    import subprocess
    import tempfile

    # A model-planted link, at the file or at any parent directory, must never
    # point the formatter outside the workspace.
    paths = [p for p in rel_paths if is_plain_file(os.path.join(output_dir, p), root=output_dir)]
    if not paths:
        return []
    ruff_bin = _shutil.which("ruff")
    if not ruff_bin:
        return [_check_did_not_run(
            "ruff format", "ruff is not installed on this host; the generated Python ships unformatted")]
    try:
        with tempfile.TemporaryDirectory(prefix="besser_format_") as copies:
            for path in paths:
                copy = os.path.join(copies, path)
                os.makedirs(os.path.dirname(copy), exist_ok=True)
                copy_plain_file(os.path.join(output_dir, path), copy, root=output_dir, dst_root=copies)
            # --isolated: a model-written ruff.toml / pyproject.toml is not read,
            # so its "extend" cannot make ruff open files outside the workspace.
            result = run_bounded(
                [ruff_bin, "format", "--isolated", "--no-cache", "--", *paths],
                timeout=_RUFF_FORMAT_TIMEOUT_SECONDS, cwd=copies, env=_safe_subprocess_env(),
            )
            if result.returncode != 0:
                # A file it could not parse, or a copy it could not write: none is taken.
                detail = (result.stderr or result.stdout or "").strip().splitlines()[:1]
                return [_check_did_not_run(
                    "ruff format", f"the files were left unformatted: {detail[0] if detail else 'no output'}")]
            for path in paths:
                copy, original = os.path.join(copies, path), os.path.join(output_dir, path)
                with open_plain(copy, "rb", root=copies) as fh:
                    content = fh.read()
                write_atomic_plain_bytes(original, content, root=output_dir,
                                         mode=stat.S_IMODE(os.lstat(original).st_mode))
    except (subprocess.TimeoutExpired, OSError) as exc:
        cause = exc.reason if isinstance(exc, CommandStopped) else type(exc).__name__
        return [_check_did_not_run("ruff format", f"it could not run: {cause}")]
    return []


def _is_android_module(module_dir: str) -> bool:
    """An Android module needs the Android SDK, which bare kotlinc lacks."""
    if os.path.isfile(os.path.join(module_dir, "src", "main", "AndroidManifest.xml")):
        return True
    for build_file in ("build.gradle.kts", "build.gradle"):
        path = os.path.join(module_dir, build_file)
        try:
            with open_plain(path, encoding="utf-8", errors="replace") as fh:
                if "com.android" in fh.read():
                    return True
        except OSError:
            continue
    return False


def _toolchain_commands_for(
    toolchain_blockers: list[ValidationIssue], *, shell_tools: bool = True
) -> list[str]:
    """Pick the right re-run command for each toolchain in the report.

    Looks at the prefix on each blocker message (``issues.COMPILERS``) and
    returns the matching command (in the project's folder) the LLM should invoke via
    ``run_command`` to verify its fix. Without shell tools there is no
    ``run_command``, so each line names the check the harness re-runs.
    The list is deduplicated so the same command isn't suggested twice
    for a multi-error report.
    """
    commands: list[str] = []
    seen: set[str] = set()
    for issue in toolchain_blockers:
        compiler = next((c for c in COMPILERS if issue.message.startswith(c.prefix)), None)
        # The bracketed sub-path: ``tsc [frontend]:`` -> ``frontend``
        match = _re.match(r"\w+ \[([^\]]+)\]:", issue.message)
        if not compiler or not match:
            continue
        command, working_dir = compiler.rerun, match.group(1)
        cmd = (f"run_command: command='{command}', working_dir='{working_dir}'" if shell_tools
               else f"`{command}` in {working_dir}")
        if cmd not in seen:
            commands.append(cmd)
            seen.add(cmd)
    return commands


# How many ruff lines Phase 3 reports. Blocker-code lines are always kept
# even past this, then files the LLM edited, then the rest.
_RUFF_MAX_REPORTED = 20
# An undefined name (F821) or a redefinition (F811), keyed per file and name.
_RUFF_REPEATED_NAME_RE = _re.compile(
    r"^(?P<file>.+?):\d+:\d+: (?P<code>F821|F811) [^`]*`(?P<name>[^`]+)`")
# The python contract's undefined name, keyed the same way.
PYTHON_CONTRACT_REPEATED_NAME_RE = _re.compile(
    r"^python contract: (?P<file>.+?) line \d+: undefined name '(?P<name>[^']+)'")
# A real concise-format line always carries a file, a position and a rule.
_CONCISE_FINDING_RE = _re.compile(r"^.+?:\d+:\d+: \S+ ")
# ruff's I/O error: the file (or the target itself) could not be read.
_RUFF_UNREADABLE_RE = _re.compile(r"^.+?:\d+:\d+: E902 ")


def _collect_ruff_issues(
    output_dir: str,
    tool_calls_log: list[dict],
    write_tools: frozenset[str],
    warned_missing: bool,
) -> tuple[list[str], bool]:
    """Run ``ruff check`` across the workspace when available.

    Returns a list of concise issue strings. Times out / unparseable
    output are skipped silently (nice-to-have checks). A MISSING ruff
    binary, however, is reported loudly: ``_classify_issue`` promotes
    ruff's undefined-name findings to blockers ("ships green, boots
    dead"), so when ruff is absent that whole class of defect is
    invisible and a "0 blockers" result is not the verification it
    looks like.

    ``warned_missing`` comes in and goes back out with the issue list so the
    warning still fires once per orchestrator, which owns the flag.
    """
    import shutil as _shutil
    import subprocess

    ruff_bin = _shutil.which("ruff")
    if not ruff_bin:
        if not warned_missing:
            warned_missing = True
            logger.warning(
                "Phase 3: ruff is not installed on this host — Python "
                "undefined-name/import checks are SKIPPED, so '0 blockers' "
                "does not cover import-time NameErrors. Install ruff in the "
                "image to enable them."
            )
        # The skipped-check wording, so the run report lists it as not
        # verified; no ruff rule code, so _classify_issue keeps it a warning.
        return [_check_did_not_run(
            "ruff", "ruff is not installed on this host; install it to enable "
            "the Python undefined-name/import checks",
        )], warned_missing

    output_dir = os.path.abspath(output_dir)  # the cwd is pinned to it below
    try:
        result = subprocess.run(
            [
                ruff_bin, "check",
                "--output-format=concise",
                "--no-cache",
                "--exit-zero",
                # Only defects that break or silently misbehave at runtime:
                # syntax/IO (E9), format-string errors (F5), repeated dict keys
                # and invalid comparisons (F6), misplaced statements (F7),
                # undefined names (F82) and redefinitions (F811); `raise
                # NotImplemented` (F901), a value returned from __init__
                # (PLE0101), a non-string in __all__ (PLE0604) and a logging call
                # whose argument count does not match its format (PLE1205/1206).
                # Ruff's defaults add style rules that flag the scaffold's own
                # idioms (B008 on Depends(...)). --isolated: a ruff.toml or
                # pyproject section in the app is not read, so it cannot
                # ignore F821 or select other rules. --ignore-noqa: nor can a
                # noqa comment in the generated code.
                "--isolated",
                "--ignore-noqa",
                "--select", "E9,F5,F6,F7,F82,F811,F901,PLE0101,PLE0604,PLE1205,PLE1206",
                # The snapshot, the harness's own files (e.g. the runbook's
                # .besser_probe.py) and installed dependencies are not the app.
                # --exclude REPLACES ruff's defaults (node_modules, .venv, ...),
                # so they are listed here. One list: with an absolute target, a
                # separate --extend-exclude replaces --exclude.
                "--exclude", ",".join([_SNAPSHOT_DIR, ".besser_*", *sorted(WORKSPACE_SKIP_DIRS)]),
                output_dir,
            ],
            capture_output=True, text=True, timeout=30,
            # Pin the cwd: ruff prints paths relative to it whenever the target
            # sits underneath, so the spelling of its output -- and therefore
            # whether the edited-files ranking matches anything -- otherwise
            # depends on where the server process happens to have been started.
            cwd=output_dir,
            env=_safe_subprocess_env(),
            # Ruff parses model-written code: it gets the per-process limits too.
            preexec_fn=None if os.name == "nt" else apply_child_limits,
        )
    except subprocess.TimeoutExpired:
        return [_check_did_not_run("ruff", "timed out after 30s")], warned_missing
    except (OSError, subprocess.SubprocessError) as exc:
        return [_check_did_not_run("ruff", f"could not be launched: {exc}")], warned_missing

    # --exit-zero means findings alone never set a non-zero status, so a
    # non-zero code here is ruff itself failing (unreadable config, a
    # panic); treating it as clean would report a check that never ran.
    if result.returncode != 0:
        detail = (result.stderr or "").strip().splitlines()
        reason = detail[-1][:200] if detail else f"exit code {result.returncode}"
        return [_check_did_not_run("ruff", reason)], warned_missing

    # Concise format is ``<path>:<line>:<col>: <rule> <message>``; ruff also
    # prints its own trailer ("Found 630 errors.", "No fixes available ..."),
    # which carries no rule code and would become a warning about nothing.
    lines = [line.strip() for line in (result.stdout or "").strip().splitlines()
             if _CONCISE_FINDING_RE.match(line.strip())]
    # E902 is ruff failing to read a file (exit 0 under --exit-zero): that file
    # was not linted, so it is a skipped check, not a finding.
    unread = [line for line in lines if _RUFF_UNREADABLE_RE.match(line)]
    lines = [line for line in lines if line not in unread]
    skipped = [_check_did_not_run("ruff", f"it could not read {len(unread)} file(s), first: {unread[0]}")
               ] if unread else []
    if not lines:
        return skipped, warned_missing
    # ruff sorts by path, so a plain head-of-output cap keeps the same
    # scaffold files and drops a real F821 late in the alphabet. Keep every
    # blocker-code line, then the rest with files the LLM edited this run first.
    touched = _llm_edited_paths(output_dir, tool_calls_log, write_tools)
    blockers = []
    edited, rest = [], []
    for line in lines:
        match = _RUFF_LINE_RE.search(line)
        code = match.group(1) if match else None
        if code in _RUFF_BLOCKER_CODES:
            blockers.append(line)
        else:
            (edited if _ruff_line_path(line, output_dir) in touched else rest).append(line)
    blockers = _collapse_repeated_names(blockers, _RUFF_REPEATED_NAME_RE)
    ordered = blockers + edited + rest
    kept = ordered[:max(_RUFF_MAX_REPORTED, len(blockers))]
    issues = [f"ruff: {line}" for line in kept]
    if len(ordered) > len(kept):
        issues.append(f"ruff: (+{len(ordered) - len(kept)} more issues truncated)")
    return skipped + issues, warned_missing


_SYNTAX_ERROR_RE = _re.compile(r"^Syntax error in (?P<file>.+?) line \d+:")
_CONTRACT_UNDEFINED_RE = _re.compile(
    r"^python contract: (?P<file>.+?) line (?P<line>\d+): undefined name '(?P<name>[^']+)'")
_CONTRACT_FILE_RE = _re.compile(r"^python contract: (?P<file>.+?) line \d+:")
_RUFF_UNDEFINED_RE = _re.compile(
    r"^ruff: (?P<file>.+?):(?P<line>\d+):\d+: F821 Undefined name `(?P<name>[^`]+)`")
_RUFF_FILE_RE = _re.compile(r"^ruff: (?P<file>.+?):\d+:\d+: ")


def drop_duplicate_python_findings(raw_issues: list[str]) -> list[str]:
    """One finding per Python defect, not one per collector that saw it.

    A file that does not parse is ``Syntax error in``; the python contract and
    ruff report the same parse failure again. An undefined name is reported by
    both ruff (F821) and the python contract (which also judges names behind a
    star import); the contract's line is kept, since ``validate_app`` shows the
    model only the contract.
    """
    unparseable = {m.group("file") for m in map(_SYNTAX_ERROR_RE.match, raw_issues) if m}
    contract_names = {(m.group("file"), m.group("line"), m.group("name"))
                      for m in map(_CONTRACT_UNDEFINED_RE.match, raw_issues) if m}
    kept = []
    for issue in raw_issues:
        located = _CONTRACT_FILE_RE.match(issue) or _RUFF_FILE_RE.match(issue)
        if located and located.group("file") in unparseable:
            continue
        undefined = _RUFF_UNDEFINED_RE.match(issue)
        if undefined and (undefined.group("file"), undefined.group("line"),
                          undefined.group("name")) in contract_names:
            continue
        kept.append(issue)
    return kept


def _llm_edited_paths(
    output_dir: str, tool_calls_log: list[dict], write_tools: frozenset[str]
) -> set[str]:
    """Absolute, normalised paths the LLM wrote to in this run."""
    edited = set()
    for call in tool_calls_log:
        if call.get("tool") not in write_tools or call.get("success") is False:
            continue
        path = (call.get("input") or {}).get("path")
        if isinstance(path, str) and path.strip():
            edited.add(os.path.normcase(os.path.normpath(
                os.path.join(output_dir, path.replace("\\", "/")))))
    return edited


def _ruff_line_path(line: str, output_dir: str = "") -> str:
    """The file part of a concise ruff line, or "" when unparseable.

    ``<path>:<line>:<col>: <CODE> <message>`` — a Windows drive letter
    puts an extra colon in the path, so split from the right.

    Resolved against ``output_dir`` because ruff prints its paths relative to
    the CWD whenever the target sits under it. The caller compares against the
    absolute paths in _llm_edited_paths, which would otherwise never match
    from a cwd above the workspace.
    os.path.join returns the second argument unchanged when it is absolute, so
    this handles both spellings without branching.
    """
    head = line.rsplit(":", 3)
    if len(head) != 4:
        return ""
    return os.path.normcase(os.path.normpath(os.path.join(output_dir, head[0])))


def _collect_tsc_issues(
    output_dir: str,
    allow_shell_tools: bool,
    enable_toolchain_validation: bool,
    excluded_dirs: set[str],
    without_dependencies: bool = True,
) -> list[str]:
    """Run ``tsc --noEmit`` for any TypeScript project in the workspace.

    Looks for ``tsconfig.json`` files (skipping the snapshot dir) and
    runs ``tsc --noEmit`` against each project root. A disabled or missing
    compiler is unverified, not a source defect for automatic repair.
    Sandboxed: a project-local tsc is package-authored code.
    ``without_dependencies=False`` only asks for the install of a project
    whose dependencies the agent can install, without a partial check on it.
    """
    import shutil as _shutil
    import subprocess

    from besser.spec_driven_agent.execution.sandbox import SandboxUnavailable, run_confined

    tsconfigs: list[str] = []
    workspace = os.path.realpath(output_dir)
    for root, dirs, files in walk_plain(output_dir):
        retained = []
        for directory in dirs:
            if directory in excluded_dirs or directory.startswith(".besser_"):
                continue
            try:
                if os.path.commonpath([workspace, os.path.realpath(os.path.join(root, directory))]) == workspace:
                    retained.append(directory)
            except ValueError:
                continue
        dirs[:] = retained
        rel_root = os.path.relpath(root, output_dir).replace("\\", "/")
        if rel_root.startswith(_SNAPSHOT_DIR):
            continue
        # Skip node_modules — running tsc there is both meaningless
        # and extremely slow.
        if "node_modules" in rel_root.split("/"):
            continue
        if "tsconfig.json" in files:
            try:
                if os.path.commonpath([workspace, os.path.realpath(os.path.join(root, "tsconfig.json"))]) == workspace:
                    tsconfigs.append(root)
            except ValueError:
                continue

    if not tsconfigs:
        return []

    global_tsc = _shutil.which("tsc") or _shutil.which("tsc.cmd")
    issues: list[str] = []
    for project_dir in tsconfigs:
        rel = os.path.relpath(project_dir, output_dir).replace("\\", "/") or "."
        if not enable_toolchain_validation:
            issues.append(required_check_unverified(
                f"tsc [{rel}]", "toolchain validation is disabled"))
            continue
        deps_installed = os.path.isdir(os.path.join(project_dir, "node_modules"))
        tsc_bin = global_tsc
        if allow_shell_tools:
            # Project executables are package-authored code. Only prefer
            # them when shell execution was explicitly authorized.
            local_tsc = os.path.join(project_dir, "node_modules", ".bin",
                                     "tsc.cmd" if os.name == "nt" else "tsc")
            if os.path.isfile(local_tsc):
                tsc_bin = local_tsc
        setup_allowed = (
            not deps_installed and allow_shell_tools
            and os.path.isfile(os.path.join(project_dir, "package.json"))
            and bool(_shutil.which("npm") or _shutil.which("npm.cmd"))
        )
        if setup_allowed:
            issues.append(required_dependency_setup(f"tsc [{rel}]", rel))
        if setup_allowed and not without_dependencies:
            continue
        if not tsc_bin:
            if not setup_allowed:
                issues.append(required_check_unverified(f"tsc [{rel}]", "TypeScript compiler is unavailable"))
            continue
        if not deps_installed and not setup_allowed:
            issues.append(required_check_unverified(f"tsc [{rel}]", "dependencies are not installed; only partial source checks are possible"))
        has_components = _holds_component_files(project_dir, excluded_dirs)
        configs = {"tsconfig.json": False} if has_components else _tsc_configs(project_dir)
        results = []
        certain: set[str] = set()  # errors of the projects that read nothing tsc -b builds of others
        try:
            for config, refers in configs.items():
                project_arg, cleanup = _tsc_project_arg(project_dir, deps_installed, config)
                try:
                    results.append(run_confined(
                        [tsc_bin, "--noEmit", "-p", project_arg],
                        workspace=output_dir, cwd=project_dir, timeout=60,
                        env=_safe_subprocess_env(),
                    ))
                finally:
                    cleanup()
                said = results[-1].stdout or ""
                if has_components or not (refers or _TSC_NOT_BUILT in said):
                    certain.update(_error_lines(said))
        except SandboxUnavailable as exc:
            issues.append(required_check_unverified(
                f"tsc [{rel}]", str(exc)))
            if not results:
                continue
        except subprocess.TimeoutExpired as exc:
            issues.append(required_check_unverified(f"tsc [{rel}]", timeout_cause(exc, "timed out after 60s")))
            if not results:
                continue
        except OSError as exc:
            issues.append(
                required_check_unverified(f"tsc [{rel}]", f"could not be launched: {exc}")
            )
            if not results:
                continue

        # tsc emits errors on stdout (not stderr) in the classic
        # ``file(line,col): error TSxxxx: message`` format.
        err_lines = [line for result in results for line in _error_lines(result.stdout or "")]
        if len(results) > 1:
            err_lines = list(dict.fromkeys(err_lines))  # two projects can read the same file
        result = next((result for result in results if result.returncode != 0), results[0])
        if not err_lines and result.returncode == 0:
            continue
        if not err_lines:
            # Non-zero exit with nothing parseable — a missing typescript
            # install, a broken tsconfig. Reporting clean here is how a
            # frontend that does not compile passes validation.
            detail = (
                (result.stderr or "").strip().splitlines()
                + (result.stdout or "").strip().splitlines()
            )
            tail = detail[-1][:200] if detail else f"exit code {result.returncode}"
            issues.append(f"tsc [{rel}]: {tail}")
            continue
        if not deps_installed:
            err_lines = _demote_tsc_without_deps(
                err_lines, rel, issues, "" if has_components else project_dir)
        else:
            unsure = [line for line in err_lines if line not in certain]
            err_lines = [line for line in err_lines if line in certain] + _demote_tsc_without_deps(
                unsure, rel, issues, project_dir, missing=_NOT_BUILT)
        if not err_lines:
            continue
        # One name repeated 8 times would fill the cap and hide the other
        # 7 distinct names behind "truncated", costing a whole fix round.
        err_lines = _collapse_repeated_names(err_lines)
        for line in err_lines[:10]:
            issues.append(f"tsc [{rel}]: {line}")
        if len(err_lines) > 10:
            issues.append(f"tsc [{rel}]: (+{len(err_lines) - 10} more errors truncated)")
    return issues


def _error_lines(output: str) -> list[str]:
    return [line.strip() for line in output.splitlines() if "error" in line.lower()]


def _collapse_repeated_names(err_lines: list[str], pattern: _re.Pattern | None = None) -> list[str]:
    """Keep the first occurrence of each name per file, with ``(+N more uses)``.

    ``pattern`` (default: tsc's TS2304) captures ``file`` and ``name``; any
    other named group (a rule code) is part of the key too. One missing import
    used in every endpoint is one cause, not one blocker per use.
    """
    pattern = pattern or _TSC_UNDEFINED_NAME_RE
    first: dict[tuple, int] = {}
    repeats: dict[tuple, int] = {}
    kept: list[str] = []
    for line in err_lines:
        match = pattern.match(line.strip())
        if not match:
            kept.append(line)
            continue
        key = tuple(match.groupdict().values())
        if key in first:
            repeats[key] = repeats.get(key, 0) + 1
            continue
        first[key] = len(kept)
        kept.append(line)
    for key, count in repeats.items():
        kept[first[key]] += f" (+{count} more uses)"
    return kept


# A relative import names a file the run was supposed to write; a bare
# one names a package. Only the first is checkable without an install.
_TSC_MISSING_MODULE_RE = _re.compile(
    r"error TS2307:.*?Cannot find module ['\"](?P<spec>[^'\"]+)['\"]")
# TS1000-TS1999 is the syntactic range; no dependency install can change it.
_TSC_SYNTAX_RE = _re.compile(r"error TS1\d{3}:")
# Invalid option names/types/values are config syntax, independent of packages.
_TSC_INVALID_OPTION_RE = _re.compile(r"error TS(?:5023|5024|5025|6046):")


# Written next to the real tsconfig so its relative include/exclude/baseUrl
# still resolve, then removed.
_TSC_PROBE_NAME = "tsconfig.besser-probe.json"
# target/moduleResolution are overridden too: TypeScript 7 REMOVED
# `target: es5` and `moduleResolution: node`, which every CRA-era
# scaffold still carries, and a removed option is TS5108 at config
# time -- the same zero-files-checked abort this probe exists to
# avoid. Neither option affects TS2304, the only code promoted here.
_TSC_PROBE_BODY = (
    '{\n  "extends": "./%s",\n'
    '  "compilerOptions": {\n'
    '    "types": [], "noEmit": true,\n'
    '    "target": "es2020", "module": "esnext", "moduleResolution": "bundler"\n'
    '  }\n}\n'
)


# Plain tsc cannot read these files; the framework's own build can.
_COMPONENT_FILE_SUFFIXES = (".vue", ".svelte", ".astro")


def _holds_component_files(project_dir: str, excluded_dirs: set[str]) -> bool:
    """Whether the project has a component file of its own.

    Then the ``references`` of its ``tsconfig.json`` are not followed: whatever a source file takes from a
    component has no type for plain tsc, so a good app would get errors. Its own build judges it.
    """
    for _root, dirs, files in walk_plain(project_dir):
        dirs[:] = [d for d in dirs
                   if d not in excluded_dirs and d != "node_modules" and not d.startswith(".besser_")]
        if any(name.lower().endswith(_COMPONENT_FILE_SUFFIXES) for name in files):
            return True
    return False


# A project reads the declarations ``tsc -b`` builds of the ones it refers to: here they are missing or old.
_TSC_NOT_BUILT = "TS6305"


def _tsc_configs(project_dir: str) -> dict[str, bool]:
    """The solution and source configs of ``project_dir``, relative to it, and whether each one that is
    referred to refers to others itself.

    ``npm create vite`` writes a ``tsconfig.json`` with ``"files": []`` and ``references``, Nx adds
    ``"include": []``: with ``-p`` tsc checks no source there, so check its configuration and the
    projects it refers to.
    """
    from besser.spec_driven_agent.validation.write_diagnostics import _jsonc_to_json

    found: dict[str, bool] = {}
    pending = ["tsconfig.json"]
    while pending:
        config = pending.pop(0)
        if config in found:
            continue
        found[config] = False
        try:
            with open_plain(os.path.join(project_dir, config), root=project_dir, encoding="utf-8-sig") as handle:
                options = json.loads(_jsonc_to_json(handle.read()))
        except (OSError, ValueError):
            options = None  # tsc says what is wrong with it
        references = options.get("references") if isinstance(options, dict) else None
        if not (isinstance(references, list) and references):
            continue
        named = [options[key] for key in ("files", "include") if key in options]
        if not named or any(named):  # it has sources of its own
            found[config] = config != "tsconfig.json"
            continue
        for reference in references:
            path = reference.get("path") if isinstance(reference, dict) else None
            if isinstance(path, str) and path:
                target = os.path.normpath(os.path.join(os.path.dirname(config), path))
                if os.path.isdir(os.path.join(project_dir, target)):
                    target = os.path.join(target, "tsconfig.json")
                if is_plain_relpath(target.replace("\\", "/")):
                    pending.append(target.replace("\\", "/"))
    return found


def _tsc_project_arg(project_dir: str, deps_installed: bool, config: str = "tsconfig.json"):
    """Return the ``-p`` target for tsc, plus a cleanup callable.

    A ``types`` entry naming an uninstalled package (``"types":
    ["vite/client"]``, which every Vite scaffold carries) makes tsc abort
    at config resolution: it emits TS2688 and type-checks ZERO files, so
    a frontend with real errors would read as clean.

    Clearing ``types`` costs nothing when deps are missing — those types
    cannot resolve either way — and lets tsc actually read the source.
    There is no CLI equivalent: ``--types ""`` is TS6044 and
    ``--typeRoots`` does not suppress an explicit ``types`` entry.
    """
    own = "." if config == "tsconfig.json" else config
    if deps_installed:
        return own, lambda: None

    probe = os.path.join(project_dir, _TSC_PROBE_NAME)
    try:
        with open_plain_write(probe, "w", root=project_dir, encoding="utf-8") as handle:
            handle.write(_TSC_PROBE_BODY % config)
    except OSError:
        return own, lambda: None

    def cleanup():
        try:
            os.remove(probe)
        except OSError:
            pass

    return _TSC_PROBE_NAME, cleanup


# TS2304 means a name has no binding in scope. That is true whether or not
# packages are installed -- EXCEPT for names a package contributes as a
# global type declaration, which are unresolvable only because of the
# missing install.
_TSC_PACKAGE_GLOBALS = frozenset({
    # test runners (vitest / jest globals)
    "describe", "it", "test", "expect", "vi", "jest", "suite", "assert",
    "beforeEach", "afterEach", "beforeAll", "afterAll", "afterFile",
    # node
    "process", "Buffer", "__dirname", "__filename", "global", "require",
    "module", "exports", "NodeJS", "globalThis",
    # react UMD global / JSX namespace
    "React", "JSX",
})

_TSC_UNDEFINED_NAME_RE = _re.compile(
    r"^(?P<file>[^(]+)\(.*?error TS2304: Cannot find name '(?P<name>[^']+)'"
)

# The same with a similar name to suggest is TS2552.
_TSC_UNKNOWN_NAME_RE = _re.compile(r"error TS(?:2304|2552):")


def _is_real_undefined_name(line: str) -> bool:
    """True for a TS2304 that a ``npm install`` would not have fixed."""
    match = _TSC_UNDEFINED_NAME_RE.match(line.strip())
    if not match:
        return False
    if match.group("name") in _TSC_PACKAGE_GLOBALS:
        return False
    path = match.group("file").replace("\\", "/").lower()
    base = path.rsplit("/", 1)[-1]
    # Test files pull in runner globals we cannot enumerate; skip them.
    if "__tests__" in path or "__mocks__" in path:
        return False
    return not any(
        f".{kind}." in base for kind in ("test", "spec", "stories", "cy")
    )


def _import_is_there(project_dir: str, line: str, spec: str) -> bool:
    """Whether the file a relative import names exists; a bundler's ``?react`` or ``?url`` is no part of its name."""
    source = _re.split(r"\(\d+,\d+\): error ", line, maxsplit=1)[0]  # a folder may be named (shop)
    return os.path.isfile(os.path.join(project_dir, os.path.dirname(source), spec.partition("?")[0]))


_NOT_INSTALLED = ("without node_modules installed — package imports and their types cannot "
                  "resolve, so these are advisory, not blockers. Run npm install")
_NOT_BUILT = ("in a project that refers to others — it reads what tsc -b builds of them, which is missing or "
              "may be old, so these are advisory, not blockers. Run tsc -b")


def _demote_tsc_without_deps(
    err_lines: list[str], rel: str, issues: list[str], project_dir: str = "", missing: str = _NOT_INSTALLED
) -> list[str]:
    """Keep only the tsc errors that survive a missing ``node_modules``.

    We never run ``npm install`` during validation — it needs network
    the host may not have, and on a proxied corporate network it fails
    outright. So tsc runs against an uninstalled tree, where every
    package import is unresolvable and the type errors cascade from
    there (e.g. ``error TS2688: Cannot find type definition file for
    'vite/client'`` on a frontend that runs fine once installed).

    What tsc CAN still tell us truthfully is whether a locally
    referenced file exists: ``import Foo from './components/Foo'``
    where the run never wrote that file is a genuine break either way.
    Everything else is reported, but as advisory — it must not drive
    the Phase-3 fix loop, which would spend its budget "fixing"
    imports that are already correct.

    ``project_dir`` is where an import's file is looked up: an image or a
    stylesheet that is there only lacks the types of a missing package
    (``vite/client``). Empty for an app with component files, whose own
    build judges it: its imports and config options are judged by tsc's
    words alone. ``missing`` says what stands in for the packages: with
    ``_NOT_BUILT`` the output of the projects this one refers to.
    """
    real: list[str] = []
    demoted = 0
    for line in err_lines:
        match = _TSC_MISSING_MODULE_RE.search(line)
        if match and match.group("spec").startswith(".") and not (
                project_dir and _import_is_there(project_dir, line, match.group("spec"))):
            real.append(line)
        elif _is_real_undefined_name(line) or (missing == _NOT_BUILT and _TSC_UNKNOWN_NAME_RE.search(line)):
            real.append(line)  # with the packages there, no name lacks its declaration for want of one
        elif (_TSC_SYNTAX_RE.search(line)
              or (project_dir and _TSC_INVALID_OPTION_RE.search(line) and _TSC_PROBE_NAME + "(" not in line)):
            # TS1xxx is the grammar, not the type system: an unparseable file
            # is unparseable installed or not. Invalid app options also stay
            # blockers, but an older compiler rejecting our probe's options
            # says nothing about the app's own config.
            real.append(line)
        else:
            demoted += 1
            if demoted <= 5:
                issues.append(f"tsc-advisory [{rel}]: {line}")
    if demoted:
        issues.append(
            f"tsc-advisory [{rel}]: {demoted} type error(s) reported {missing} before trusting them."
        )
    return real


# cargo's wording when a dependency cannot be downloaded or resolved offline.
_CARGO_FETCH_FAILED_RE = _re.compile(
    r"failed to (?:get `|download|load source for dependency|query replaced source)"
    r"|[Cc]ould(?: not|n't) resolve host|--offline"
)


# How deep below the run's ``$HOME`` an installed compiler's ``bin`` folder is looked for
# (``go/bin``, ``sdk/go/bin``, ``.rustup/toolchains/<name>/bin``), and how long it may take to give its version.
_OWN_COMPILER_DEPTH = 4
_VERSION_TIMEOUT_SECONDS = 60
_VERSION_ARGS = {"go": "version", "cargo": "--version", "kotlinc": "-version", "javac": "-version"}


class _Compiler(NamedTuple):
    """A compiler the checks may start. ``own``: the run installed it into its ``$HOME``, so it is
    code the model fetched and runs in the run's sandbox only, never beside the server."""

    path: str
    own: bool = False

    def env(self) -> dict[str, str]:
        """The checks' environment, with the compiler's folder on PATH when only the run has it."""
        env = _safe_subprocess_env()
        if self.own:
            env["PATH"] = os.pathsep.join(filter(None, [os.path.dirname(self.path), env.get("PATH")]))
        return env

    def run(self, args: list[str], *, workspace: str, cwd: str, timeout: float):
        """The server's own ``javac`` or ``kotlinc``, which run no code of the project, as they are;
        the run's in its sandbox. Raises ``OSError`` when that sandbox does not start."""
        if not self.own:
            return run_bounded([self.path, *args], timeout=timeout, cwd=cwd, env=self.env())
        from besser.spec_driven_agent.execution.sandbox import SandboxUnavailable, run_confined

        try:
            return run_confined([self.path, *args], workspace=workspace, cwd=cwd, timeout=timeout,
                                env=self.env(), require_sandbox=True)
        except SandboxUnavailable as exc:
            raise OSError(str(exc)) from exc


def _home_folders(home: str, depth: int) -> list[str]:
    """``home`` and the folders below it, nearest first, without following links."""
    level, folders = [home], []
    for _ in range(depth + 1):
        folders += level
        below = []
        for folder in level:
            try:
                with os.scandir(folder) as entries:
                    below += sorted(entry.path for entry in entries if entry.is_dir(follow_symlinks=False)
                                    and entry.name not in ("node_modules", "cache", "src"))
            except OSError:
                continue
        level = below
    return folders


def _find_compiler(output_dir: str, *names: str) -> _Compiler | None:
    """The compiler ``names[0]`` (or another spelling of it): the server's, else one this run
    installed into its own ``$HOME`` and that starts in the sandbox.

    The agent installs a compiler the server lacks and builds with it; reading the server's PATH
    alone told the user that nothing had compiled the code.
    """
    import shutil
    import subprocess

    from besser.spec_driven_agent.execution.sandbox import (
        SandboxUnavailable, run_confined, sandbox_home, shell_home_is_the_runs,
    )

    for name in names:
        if path := shutil.which(name):
            return _Compiler(path)
    home = sandbox_home(output_dir)
    if not (os.path.isdir(home) and shell_home_is_the_runs()):
        return None
    for folder in _home_folders(home, _OWN_COMPILER_DEPTH):
        path = os.path.join(folder, names[0])
        if os.path.basename(folder) != "bin" or not (os.path.isfile(path) and os.access(path, os.X_OK)):
            continue
        found = _Compiler(path, own=True)
        try:  # one for another processor, or half unpacked, says nothing about the code
            if run_confined([path, _VERSION_ARGS[names[0]]], workspace=output_dir, cwd=output_dir, env=found.env(),
                            timeout=_VERSION_TIMEOUT_SECONDS, require_sandbox=True).returncode == 0:
                return found
        except (SandboxUnavailable, subprocess.TimeoutExpired, OSError):
            logger.info("The %s this run installed does not start", names[0], exc_info=True)
    return None


def _collect_cargo_issues(output_dir: str) -> list[str]:
    """Run ``cargo check`` for any Rust crate in the workspace.

    Mirrors ``_collect_tsc_issues`` for the Rust toolchain. Looks
    for ``Cargo.toml`` files at any depth (skipping the snapshot
    dir and any ``target/`` build output) and runs ``cargo check
    --message-format=short`` per crate. When crates exist but ``cargo``
    is neither on PATH nor installed by the run it reports the check as not run, like tsc.

    ``cargo check`` is used in preference to ``cargo build``: it
    runs the front-end and type-checker without producing artifacts,
    which is what the per-project compile-pass criterion actually
    cares about and is ~3-5× faster.

    Sandboxed with no network: build.rs and proc-macros are generated code.
    Dependencies therefore resolve only if this run already fetched them
    (``run_command`` shares the run's sandbox ``$HOME``).
    """
    import subprocess

    from besser.spec_driven_agent.execution.sandbox import (
        SandboxUnavailable, run_confined, sandbox_home,
    )

    crates: list[str] = []
    sources = 0
    for root, _, files in walk_plain(output_dir):
        rel_root = os.path.relpath(root, output_dir).replace("\\", "/")
        if rel_root.startswith(_SNAPSHOT_DIR):
            continue
        # ``target/`` is the cargo build cache — running cargo
        # inside it is meaningless. Also skip any vendored deps.
        parts = rel_root.split("/")
        if "target" in parts or "vendor" in parts:
            continue
        sources += sum(name.endswith(".rs") for name in files)
        if "Cargo.toml" in files:
            crates.append(root)

    if not crates:
        return ([uncompiled_sources("Rust", f"no Cargo.toml found; {sources} file(s) were not compiled")]
                if sources else [])
    cargo = _find_compiler(output_dir, "cargo", "cargo.exe")
    if not cargo:
        # A Rust project that nothing compiled is unverified, not clean.
        return [no_toolchain("Rust", sources)]

    # Redirect cargo's build cache OUT of the user workspace: without
    # this, ``target/`` (thousands of files for a typical axum crate)
    # lands inside the output dir — bloating the download zip. Per run, not
    # per host: a cache shared across runs lets one run's build outputs
    # feed another's. Repeat checks within the run stay incremental.
    # Strip secrets from the env handed to cargo (it can execute build.rs /
    # proc-macros from generated crates).
    cargo_env = cargo.env()
    cargo_env.setdefault(
        "CARGO_TARGET_DIR",
        os.path.join(sandbox_home(output_dir), "cargo-target"),
    )

    issues: list[str] = []
    for crate_dir in crates:
        rel = os.path.relpath(crate_dir, output_dir).replace("\\", "/") or "."
        try:
            result = run_confined(
                [
                    cargo.path, "check",
                    "--message-format=short",
                    "--quiet",
                ],
                workspace=output_dir, cwd=crate_dir, timeout=180,
                env=cargo_env, require_sandbox=cargo.own,
            )
        except SandboxUnavailable as exc:
            issues.append(uncompiled_sources("Rust", str(exc), rel))
            continue
        except subprocess.TimeoutExpired as exc:
            issues.append(uncompiled_sources("Rust", timeout_cause(exc, "timed out after 180s"), rel))
            continue
        except OSError as exc:
            issues.append(uncompiled_sources("Rust", f"could not be launched: {exc}", rel))
            continue

        # cargo emits diagnostics on stderr in short format like:
        #   src/main.rs:12:5: error[E0308]: mismatched types
        err_lines = []
        for ln in (result.stderr or "").splitlines():
            s = ln.strip()
            if not s:
                continue
            if s.startswith("error") or ": error" in s:
                err_lines.append(s)
        if not err_lines and result.returncode == 0:
            continue
        if result.returncode != 0 and _CARGO_FETCH_FAILED_RE.search(result.stderr or ""):
            # No network in the sandbox: an unfetched dependency is not a
            # compile error in the generated code.
            issues.append(uncompiled_sources("Rust", "its dependencies could not be fetched", rel))
            continue
        if not err_lines:
            # Non-zero exit with no parseable error lines (rare —
            # network failure resolving deps, missing rustc, etc.).
            # Surface a single summary line so the LLM can decide
            # whether to address it.
            summary = (result.stderr or "").strip().splitlines()
            tail = summary[-1] if summary else "cargo check failed with no output"
            issues.append(f"cargo [{rel}]: {tail[:200]}")
            continue
        for line in err_lines[:10]:
            issues.append(f"cargo [{rel}]: {line}")
        if len(err_lines) > 10:
            issues.append(
                f"cargo [{rel}]: (+{len(err_lines) - 10} more errors truncated)"
            )
    return issues


KOTLINC_DEPENDENCIES_UNSEEN = f"kotlinc {DEPENDENCIES_UNSEEN}"
_KOTLIN_LAYOUT = "only src/main/kotlin of a Gradle or Maven module is compiled here"
_KOTLIN_PACKAGE_RE = _re.compile(r"^[^\S\n]*package\s+(?P<package>[\w.]+)", _re.M)
_KOTLIN_IMPORT_RE = _re.compile(r"^[^\S\n]*import\s+(?P<path>[\w.*]+)", _re.M)
_KOTLIN_UNRESOLVED_RE = _re.compile(
    r": error: [Uu]nresolved reference(?::\s*|\s+['\"])(?P<name>[A-Za-z_][\w.]*)"
)
_KOTLIN_SYNTAX_RE = _re.compile(
    r": error: (?:expecting |unexpected token|syntax error)", _re.IGNORECASE
)
_KOTLIN_EXTERNAL_ROOTS = frozenset({
    "org", "com", "io", "net", "jakarta", "javax", "springframework", "hibernate",
    "ktor", "kotlinx", "micrometer", "reactor", "fasterxml", "slf4j", "junit", "mockk",
})
_GRADLE_DEP_CONFIG_RE = _re.compile(
    r"\b(?:implementation|api|compileOnly|runtimeOnly|kapt|ksp|annotationProcessor|compile)\b"
)
_GRADLE_EXTERNAL_COORD_RE = _re.compile(r"""['"][\w.-]+:[\w.-]+""")


def _kotlin_module_has_external_deps(module_dir: str) -> bool:
    """Whether ``module_dir``'s Gradle or Maven build file declares external dependencies."""
    for build_file in ("build.gradle.kts", "build.gradle"):
        path = os.path.join(module_dir, build_file)
        try:
            with open_plain(path, encoding="utf-8", errors="replace") as fh:
                raw = fh.read()
        except OSError:
            continue
        text = _re.sub(r"//.*", "", raw)
        if any(marker in text for marker in (
            "org.springframework.boot", "io.spring.dependency-management",
            'kotlin("plugin.spring")', 'kotlin("plugin.jpa")',
            "kotlin('plugin.spring')", "kotlin('plugin.jpa')",
        )):
            return True
        for line in text.splitlines():
            if not _GRADLE_DEP_CONFIG_RE.search(line):
                continue
            if (
                _GRADLE_EXTERNAL_COORD_RE.search(line)
                or "libs." in line
                or "platform(" in line
                or 'kotlin("reflect")' in line
                or "kotlin('reflect')" in line
            ):
                return True
    pom_path = os.path.join(module_dir, "pom.xml")
    try:
        with open_plain(pom_path, encoding="utf-8", errors="replace") as fh:
            pom = fh.read()
    except OSError:
        return False
    # Split, not a search for "<dependency ... </dependency>": that one reads to the end from every unclosed tag.
    for part in pom.split("</dependency>")[:-1]:
        opening = _re.search(r"<dependency\b", part)
        dep = part[opening.end():] if opening else ""
        if "<groupId>" in dep and "kotlin-stdlib" not in dep:
            return True
    return False


def _kotlin_external_import_tokens(kt_files: list[str]) -> set[str]:
    """External package segments and imported symbols referenced by ``kt_files``."""
    declared: set[str] = set()
    imports: list[str] = []
    for path in kt_files:
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            continue
        pkg = _KOTLIN_PACKAGE_RE.search(text)
        if pkg:
            parts = pkg.group("package").split(".")
            for i in range(1, len(parts) + 1):
                declared.add(".".join(parts[:i]))
        for match in _KOTLIN_IMPORT_RE.finditer(text):
            imports.append(match.group("path"))

    tokens = set(_KOTLIN_EXTERNAL_ROOTS)
    for imp in imports:
        if imp.startswith(("kotlin.", "java.")):
            continue
        if any(imp == d or imp.startswith(d + ".") for d in declared):
            continue
        for seg in imp.split("."):
            if seg and seg != "*":
                tokens.add(seg)
    return tokens


def _collect_kotlinc_issues(output_dir: str) -> list[str]:
    """Run ``kotlinc`` against ``.kt`` sources in the workspace.

    Kotlin / Spring projects from Phase 0.5 ship with a Gradle or Maven
    build, but invoking the Gradle/Maven wrapper would pull the network
    on first run and is far too slow for an inner-loop check. We
    instead run the standalone ``kotlinc`` compiler on the
    ``src/main/kotlin`` tree with no class-path.

    When the build file declares external dependencies and bare ``kotlinc``
    fails on unresolved external references because it has no dependency
    classpath, it emits ``validation unverified:`` (honest, non-blocking)
    instead of false ``kotlinc [...]`` blockers, mirroring ``_collect_javac_issues``.
    Syntax/type errors in standalone Kotlin files with no external deps
    still surface as blockers.

    Kotlin it cannot compile (no ``kotlinc``, an Android module, another
    source layout) is one ``uncompiled_sources`` note, never a blocker.
    """
    import subprocess

    # ``src/main/kotlin`` of a Gradle or Maven module is compiled; one note counts
    # every other Kotlin source, except a compiled module's tests.
    sources = _jvm_modules(output_dir, ".kt")
    if not sources:
        return []
    kotlinc = _find_compiler(output_dir, "kotlinc", "kotlinc.bat", "kotlinc.cmd")
    if not kotlinc:
        return [no_toolchain("Kotlin", sum(map(len, sources.values())))]
    modules: list[tuple[str, str]] = []
    skipped: dict[str, list[str]] = {}
    not_compiled = 0
    for rel, paths in sorted(sources.items()):
        root = os.path.normpath(os.path.join(output_dir, rel))
        src_main_kotlin = os.path.join(root, "src", "main", "kotlin")
        if _is_android_module(root):
            reason, left = "Android module: the build server has no Android SDK", paths
        elif os.path.isdir(src_main_kotlin) and any(
                os.path.isfile(os.path.join(root, name)) for name in _JAVA_BUILD_FILES):
            modules.append((root, src_main_kotlin))
            compiled = (src_main_kotlin + os.sep, os.path.join(root, "src", "test") + os.sep)
            left = [path for path in paths if not path.startswith(compiled)]
            reason = _KOTLIN_LAYOUT
        else:
            reason, left = _KOTLIN_LAYOUT, paths
        if left:
            skipped.setdefault(reason, []).append(rel)
            not_compiled += len(left)
    issues: list[str] = []
    if skipped:
        issues.append(uncompiled_sources(
            "Kotlin", f"{'; '.join(skipped)}; {not_compiled} file(s) were not compiled",
            *(rel for rels in skipped.values() for rel in rels)))

    for module_dir, src_root in modules:
        module_rel = (
            os.path.relpath(src_root, output_dir).replace("\\", "/") or "."
        )
        # Collect every .kt file under the source root. Limited to
        # 200 sources per invocation to keep the command line in
        # bounds on Windows; if a project exceeds that, the rest
        # are skipped (and the LLM still sees the first batch).
        kt_files: list[str] = []
        for kt_root, _, kt_files_in_dir in walk_plain(src_root):
            for fname in kt_files_in_dir:
                if fname.endswith(".kt"):
                    kt_files.append(os.path.join(kt_root, fname))
                    if len(kt_files) >= 200:
                        break
            if len(kt_files) >= 200:
                break
        if not kt_files:
            continue

        try:
            result = kotlinc.run(["-nowarn", "-d", os.devnull, *kt_files],
                                 workspace=output_dir, timeout=180, cwd=output_dir)
        except subprocess.TimeoutExpired as exc:
            # A timed-out module must not read as "compiled clean".
            issues.append(uncompiled_sources("Kotlin", timeout_cause(exc, "timed out after 180s"), module_rel))
            continue
        except OSError as exc:
            issues.append(uncompiled_sources("Kotlin", f"could not be launched: {exc}", module_rel))
            continue

        # kotlinc reports diagnostics on stderr as
        #   /abs/path/Foo.kt:12:5: error: unresolved reference: Bar
        err_lines = []
        for ln in (result.stderr or "").splitlines():
            s = ln.strip()
            if not s or ": warning:" in s:
                continue
            if ": error:" in s or s.startswith("error:"):
                # Strip the absolute path prefix so the LLM sees
                # the location relative to the workspace.
                err_lines.append(
                    s.replace(output_dir + os.sep, "")
                     .replace(output_dir + "/", "")
                )
        if not err_lines and result.returncode == 0:
            continue
        if not err_lines:
            tail = (result.stderr or "").strip().splitlines()
            summary = tail[-1] if tail else "kotlinc failed with no output"
            issues.append(f"kotlinc [{module_rel}]: {summary[:200]}")
            continue
        if _kotlin_module_has_external_deps(module_dir):
            syntax_errors = [ln for ln in err_lines if _KOTLIN_SYNTAX_RE.search(ln)]
            if syntax_errors:
                err_lines = syntax_errors
            else:
                external_tokens = _kotlin_external_import_tokens(kt_files)
                missing_ext = [
                    m.group("name")
                    for ln in err_lines
                    if (m := _KOTLIN_UNRESOLVED_RE.search(ln))
                    and m.group("name").split(".", 1)[0] in external_tokens
                ]
                if missing_ext:
                    issues.append(uncompiled_sources(
                        "Kotlin",
                        f"{KOTLINC_DEPENDENCIES_UNSEEN} (unresolved reference {missing_ext[0]}); "
                        f"{len(kt_files)} file(s) were not compiled", module_rel,
                    ))
                    continue
        for line in err_lines[:10]:
            issues.append(f"kotlinc [{module_rel}]: {line}")
        if len(err_lines) > 10:
            issues.append(
                f"kotlinc [{module_rel}]: "
                f"(+{len(err_lines) - 10} more errors truncated)"
            )
    return issues


# A few hundred files type-check in seconds; longer means javac is stuck.
_JAVAC_TIMEOUT_SECONDS = 120
# How many javac errors per module Phase 3 reports, like tsc / cargo / kotlinc.
_JAVAC_MAX_REPORTED = 10
_JAVA_BUILD_FILES = ("pom.xml", "build.gradle", "build.gradle.kts")
# Folders of Java build output: compiled classes and copied sources, not the app's source.
_JAVA_OUTPUT_DIRS = frozenset({"target", "build", "out"})
# javac's located error: ``<path>.java:<line>: error: <message>``.
_JAVAC_ERROR_RE = _re.compile(r"^.+?\.java:\d+: error: ")
# javac's errors for code the build server does not have: a package, or a module a
# ``module-info.java`` requires (javac then stops before any package error).
_JAVAC_UNSEEN_RE = _re.compile(r"\.java:\d+: error: (?:package (?P<package>[\w.]+) does not exist"
                               r"|module not found: (?P<module>[\w.]+))")
_JAVA_PACKAGE_RE = _re.compile(r"^[^\S\n]*package\s+(?P<package>[\w.]+)\s*;", _re.M)
# Java that javac could not compile without the project's dependencies: settled by the tree alone.
JAVAC_DEPENDENCIES_UNSEEN = f"javac {DEPENDENCIES_UNSEEN}"


def _jvm_modules(output_dir: str, extension: str) -> dict[str, list[str]]:
    """The workspace's ``extension`` files (full paths) by module: the nearest folder above them that
    holds a Maven or Gradle build file, else the workspace (``"."``). Build output is skipped."""
    modules: dict[str, list[str]] = {}
    roots: set[str] = set()
    for root, dirs, files in walk_plain(output_dir):
        rel_root = os.path.relpath(root, output_dir).replace("\\", "/")
        if rel_root.startswith(_SNAPSHOT_DIR):
            dirs[:] = []
            continue
        dirs[:] = [d for d in dirs if d not in WORKSPACE_SKIP_DIRS and d not in _JAVA_OUTPUT_DIRS
                   and not d.startswith(".")]
        if any(name in files for name in _JAVA_BUILD_FILES):
            roots.add(rel_root)
        sources = [os.path.join(root, name) for name in files if name.endswith(extension)]
        if sources:
            module = rel_root
            while module not in roots and module != ".":
                module = module.rpartition("/")[0] or "."
            modules.setdefault(module, []).extend(sources)
    return modules


def _declared_java_packages(paths: list[str]) -> set[str]:
    """The packages the given sources declare."""
    declared = set()
    for path in paths:
        try:
            with open(path, encoding="utf-8", errors="replace") as handle:
                match = _JAVA_PACKAGE_RE.search(handle.read())
        except OSError:
            continue
        if match:
            declared.add(match["package"])
    return declared


def _javac_module_issues(output_dir: str, javac: _Compiler, rel: str, sources: list[str]) -> list[str]:
    """``javac`` over one module's sources; see :func:`_collect_javac_issues`."""
    import subprocess
    import tempfile

    not_compiled = f"{len(sources)} file(s) were not compiled"
    # Classes go to a scratch folder, never into the workspace. ``-proc:none``: no annotation
    # processor runs (one on a class path would be code the model wrote); the class path is that
    # empty folder, so no class file the model wrote is read either.
    # The run's own javac sees no temporary folder of the server: its scratch folder is in the run's home.
    from besser.spec_driven_agent.execution.sandbox import sandbox_home

    with tempfile.TemporaryDirectory(prefix="besser_javac_",
                                     dir=sandbox_home(output_dir) if javac.own else None) as classes:
        try:
            result = javac.run(
                ["-proc:none", "-nowarn", "-encoding", "UTF-8", "-cp", classes, "-d", classes, *sorted(sources)],
                workspace=output_dir, timeout=_JAVAC_TIMEOUT_SECONDS,
                cwd=os.path.normpath(os.path.join(output_dir, rel)),
            )
        except subprocess.TimeoutExpired as exc:
            cause = timeout_cause(exc, f"javac timed out after {_JAVAC_TIMEOUT_SECONDS}s")
            return [uncompiled_sources("Java", f"{cause}; {not_compiled}", rel)]
        except OSError as exc:
            return [uncompiled_sources("Java", f"javac could not be launched: {exc}; {not_compiled}", rel)]
    if result.returncode == 0:
        return []
    lines = [line.strip() for line in (result.stderr or "").splitlines() if line.strip()]
    errors = [line for line in lines if _JAVAC_ERROR_RE.match(line)]
    if not errors:
        # javac itself failed (no JDK behind the macOS stub, a bad flag): nothing was checked.
        tail = lines[-1][:200] if lines else f"exit code {result.returncode}"
        return [uncompiled_sources("Java", f"javac did not run: {tail}; {not_compiled}", rel)]
    unseen = [match for match in map(_JAVAC_UNSEEN_RE.search, errors) if match]
    declared = _declared_java_packages(sources)
    missing = sorted({f"package {match['package']} does not exist" for match in unseen
                      if match["package"] and match["package"] not in declared}
                     | {f"module {match['module']} not found" for match in unseen if match["module"]})
    if missing:
        # A package the module does not declare, or a required module, is a dependency the build
        # server does not have (a Maven or Gradle one, JavaFX, another module): every use of it is
        # an error that says nothing about the generated code.
        return [uncompiled_sources("Java", f"{JAVAC_DEPENDENCIES_UNSEEN} ({missing[0]}); {not_compiled}", rel)]
    located = [line.removeprefix(output_dir.rstrip("/\\") + os.sep) for line in errors]
    issues = [f"javac [{rel}]: {line}" for line in located[:_JAVAC_MAX_REPORTED]]
    if len(located) > _JAVAC_MAX_REPORTED:
        issues.append(f"javac [{rel}]: (+{len(located) - _JAVAC_MAX_REPORTED} more errors truncated)")
    return issues


def _collect_javac_issues(output_dir: str) -> list[str]:
    """Type-check the workspace's Java with ``javac``, once per module (``_jvm_modules``).

    A type error is a ``javac [<module>]:`` blocker. Java that did not compile for a reason its
    code does not show (no ``javac``, a timeout, javac failing to start, or a package the module
    does not declare, such as a Maven dependency) is an ``uncompiled_sources`` note for the whole
    module, never a blocker: Java with dependencies is not compiled here.
    """
    modules = _jvm_modules(output_dir, ".java")
    if not modules:
        return []
    javac = _find_compiler(output_dir, "javac")
    if not javac:
        return [no_toolchain("Java", sum(map(len, modules.values())))]
    return [issue for rel, sources in sorted(modules.items())
            for issue in _javac_module_issues(output_dir, javac, rel, sources)]


_GO_VET_TIMEOUT_SECONDS = 120
_GO_MAX_REPORTED = 10
_GO_FETCH_FAILED_RE = _re.compile(
    r"missing go\.sum entry"
    r"|no required module provides package"
    r"|cannot find module providing package"
    r"|module lookup disabled by GOPROXY=off|toolchain not available"
    r"|dial tcp|no such host|connection refused|network is unreachable"
    r"|Temporary failure in name resolution|TLS handshake timeout",
    _re.IGNORECASE,
)
_GO_DIAGNOSTIC_RE = _re.compile(r"^(?:\./)?[^\s:]+\.go:\d+(?::\d+)?: ")


def _collect_go_issues(output_dir: str) -> list[str]:
    """Run bounded ``go vet ./...`` for any Go module (``go.mod``) in the workspace.

    Runs inside ``run_confined`` with ``GOPROXY=off`` and a per-run cache under
    ``sandbox_home``. Missing/unfetched external modules emit
    ``validation unverified:`` instead of false blockers; real Go compile/vet
    errors emit ``go [<project>]:`` blockers.
    """
    import subprocess

    from besser.spec_driven_agent.execution.sandbox import (
        SandboxUnavailable, run_confined, sandbox_home,
    )

    go_modules: list[str] = []
    go_file_dirs: list[str] = []
    for root, dirs, files in walk_plain(output_dir):
        rel_root = os.path.relpath(root, output_dir).replace("\\", "/")
        if rel_root.startswith(_SNAPSHOT_DIR):
            dirs[:] = []
            continue
        dirs[:] = [
            d for d in dirs
            if d not in WORKSPACE_SKIP_DIRS and d != "vendor" and not d.startswith(".")
        ]
        if "go.mod" in files:
            go_modules.append(root)
        if any(os.path.splitext(name)[1].lower() == ".go" for name in files):
            go_file_dirs.append(root)

    norm_modules = [os.path.normpath(m) for m in go_modules]
    has_unmod_go = any(
        not any(
            (nd := os.path.normpath(d)) == nm or nd.startswith(nm.rstrip(os.sep) + os.sep)
            for nm in norm_modules
        )
        for d in go_file_dirs
    )

    if not go_modules:
        return [uncompiled_sources("Go", "no go.mod found to run go vet")] if has_unmod_go else []

    go = _find_compiler(output_dir, "go", "go.exe")
    if not go:
        return [uncompiled_sources("Go", "the build server has no Go toolchain")]

    go_home = os.path.join(sandbox_home(output_dir), "go")
    go_env = go.env()
    if go.own:
        # Often unpacked into $HOME/go itself, which cannot be GOPATH too; the modules lie wherever
        # the agent's GOPATH was.
        go_env.setdefault("GOPATH", os.path.join(sandbox_home(output_dir), "gopath"))
        fetched = next((folder for folder in _home_folders(sandbox_home(output_dir), _OWN_COMPILER_DEPTH)
                        if folder.endswith(os.path.join("pkg", "mod"))), None)
        if fetched:
            go_env.setdefault("GOMODCACHE", fetched)
    go_env.setdefault("GOPATH", go_home)
    go_env.setdefault("GOCACHE", os.path.join(go_home, "cache"))
    go_env.setdefault("GOMODCACHE", os.path.join(go_home, "pkg", "mod"))
    go_env.setdefault("GOPROXY", "off")

    issues: list[str] = []
    for mod_dir in go_modules:
        rel = os.path.relpath(mod_dir, output_dir).replace("\\", "/") or "."
        try:
            result = run_confined(
                [go.path, "vet", "./..."],
                workspace=output_dir, cwd=mod_dir,
                timeout=_GO_VET_TIMEOUT_SECONDS, env=go_env, require_sandbox=go.own,
            )
        except SandboxUnavailable as exc:
            issues.append(uncompiled_sources("Go", str(exc), rel))
            continue
        except subprocess.TimeoutExpired as exc:
            issues.append(uncompiled_sources(
                "Go", timeout_cause(exc, f"timed out after {_GO_VET_TIMEOUT_SECONDS}s"), rel))
            continue
        except OSError as exc:
            issues.append(uncompiled_sources("Go", f"could not be launched: {exc}", rel))
            continue

        if result.returncode == 0:
            continue

        combined = "\n".join(part for part in (result.stderr, result.stdout) if part)
        if _GO_FETCH_FAILED_RE.search(combined):
            issues.append(uncompiled_sources("Go", "external Go modules could not be resolved offline", rel))
            continue

        raw_lines = [
            ln.strip() for ln in combined.splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")
        ]
        diag_lines = [ln for ln in raw_lines if _GO_DIAGNOSTIC_RE.match(ln)]
        err_lines = diag_lines or [ln for ln in raw_lines if not ln.startswith("exit status ")] or raw_lines
        if not err_lines:
            issues.append(f"go [{rel}]: go vet failed with exit code {result.returncode}")
            continue
        for line in err_lines[:_GO_MAX_REPORTED]:
            issues.append(f"go [{rel}]: {line}")
        if len(err_lines) > _GO_MAX_REPORTED:
            issues.append(
                f"go [{rel}]: (+{len(err_lines) - _GO_MAX_REPORTED} more errors truncated)"
            )
    if has_unmod_go:  # "." is no module then, so this covers none of the modules above
        issues.append(uncompiled_sources("Go", "no go.mod found to run go vet", "."))
    return issues
