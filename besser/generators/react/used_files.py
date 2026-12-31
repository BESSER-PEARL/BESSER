"""Which files and packages of the component library a generated frontend gets.

A file is written when a page, the app shell or the user's own code imports it, when the option ``components`` names it,
or when the app has it already: from an app that exists, nothing is taken without its owner (``EarlierOutput.drop_unused``).
"""
from __future__ import annotations

import json
import os
import posixpath
import re
from typing import Collection, Dict, Iterable, Iterator, List, Set

from besser.generators.regeneration import EarlierOutput
from besser.utilities.workspace_fs import walk_plain

TEMPLATES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
# The folders of the library. Everything else in templates/ is part of every app.
_LIBRARY_FOLDERS = ("src/components/", "src/contexts/", "src/accounts/", "public/")
_COMPONENTS = "src/components/"
ACCOUNTS = "src/accounts/"
STYLESHEET = "src/index.css"
CHART_BLOCK = "src/components/runtime/ChartBlock.tsx"
# What a page calls each chart, and the file that draws it: ChartBlock loads them by these names.
CHARTS = {f"{name}-chart": f"src/components/charts/{file}ChartComponent.tsx" for name, file in (
    ("bar", "Bar"), ("line", "Line"), ("pie", "Pie"), ("radar", "Radar"), ("radial-bar", "RadialBar"))}

_CODE = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".css")
_NOT_CODE = frozenset({"node_modules", "build", "dist", "coverage"})
_IMPORT = re.compile(r"""(?:\bfrom|\bimport|\brequire)\s*\(?\s*(["'`])([^"'`\n]+)\1""")
_GLOB = re.compile(r"\bimport\.meta\.glob\b[^(]*\(([^)]*)\)")
_QUOTED = re.compile(r"""(["'`])([^"'`\n]+)\1""")
# import(path), whose file only a run of the app knows
_COMPUTED = re.compile(r"""\b(?:import|require)\(\s*[^\s"'`)]""")


def library_templates() -> Dict[str, str]:
    """Each file of the library, by its path in the app, with its template."""
    found = {}
    for root, _, names in os.walk(TEMPLATES):
        for name in names:
            template = os.path.relpath(os.path.join(root, name), TEMPLATES).replace(os.sep, "/")
            if template.startswith(_LIBRARY_FOLDERS):
                found[template.removesuffix(".j2")] = template
    return dict(sorted(found.items()))


def component_names() -> Dict[str, str]:
    """The components an app can ask for, by name, with the file of each."""
    return {posixpath.basename(rel)[:-4]: rel for rel in library_templates()
            if rel.startswith(_COMPONENTS) and rel.endswith(".tsx") and posixpath.basename(rel)[0].isupper()}


def _specifiers(text: str) -> Iterator[str]:
    """What ``text`` imports; one that is put together or a glob ends with ``*`` after the part that is fixed."""
    for match in _IMPORT.finditer(text):
        yield re.sub(r"\$\{.*", "*", match[2], flags=re.DOTALL)
    for call in _GLOB.finditer(text):
        for match in _QUOTED.finditer(call[1]):
            yield re.sub(r"[*{].*", "*", match[2])


def imported_files(rel: str, text: str, library: Iterable[str]) -> Set[str]:
    """The files of ``library`` that the file ``rel`` with ``text`` needs. An import that cannot be followed needs every
    file it may mean."""
    if _COMPUTED.search(text):
        return set(library)
    found = {path for path in library if path.startswith("public/") and path.removeprefix("public") in text}
    for specifier in _specifiers(text):
        wanted, any_of = specifier.split("?")[0].removesuffix("*"), specifier.endswith("*")
        if wanted.startswith("."):
            folder = posixpath.dirname(rel)
            wanted = posixpath.normpath(posixpath.join(folder, wanted)) + ("/" if any_of and wanted.endswith("/") else "")
        else:  # an alias of the project ("@/components/..."), or a package, which matches no file
            wanted = "/" + wanted.partition("/")[2]
            if wanted.count("/") < 2:
                continue
        for path in library:
            place = path if specifier.startswith(".") else path[max(path.rfind(wanted), 0):]
            module = re.sub(r"\.[jt]sx?$", "", wanted)
            if place.startswith(wanted) if any_of else place in (
                    wanted, *(module + end for end in (".ts", ".tsx", "/index.ts", "/index.tsx"))):
                found.add(path)
    return found


def imported_packages(text: str) -> Set[str]:
    """The npm packages ``text`` imports."""
    return {"/".join(name.split("/")[:2 if name.startswith("@") else 1])
            for name in _specifiers(text) if not name.startswith((".", "/"))}


def users_code(earlier: EarlierOutput) -> Dict[str, str]:
    """The code in the app's folder that is not as BESSER generated it: the user's own files, and the edited ones."""
    code = {}
    for root, dirs, names in walk_plain(earlier.folder) if os.path.isdir(earlier.folder) else ():
        dirs[:] = sorted(name for name in dirs if name not in _NOT_CODE and not name.startswith("."))
        for name in sorted(names):
            rel = os.path.relpath(os.path.join(root, name), earlier.folder).replace(os.sep, "/")
            if rel.endswith(_CODE) and earlier.is_edited(rel):
                code[rel] = earlier.text(rel) or ""
    return code


def charts_to_load(users: Dict[str, str], pages: Iterable[str], wanted: Set[str]) -> List[str]:
    """The charts that ChartBlock can show: those the pages and the user's code name, and those that ``wanted`` holds. All
    of them when code uses ChartBlock and does not say with which."""
    def named(text: str) -> Set[str]:
        return {name for name in CHARTS if re.search(rf"""["'`]{name}["'`]""", text)}

    unsaid = any(CHART_BLOCK in imported_files(rel, text, [CHART_BLOCK]) and not named(text) for rel, text in users.items())
    loaded = {name for text in (*pages, *users.values()) for name in named(text)}
    loaded |= {name for name, path in CHARTS.items() if path in wanted}
    return [name for name in CHARTS if unsaid or not loaded or name in loaded]


def packages_left_out(library: Dict[str, str], written: Collection[str], code: Iterable[str]) -> Set[str]:
    """The packages that only files of the library import that are not among ``written``. ``code`` is that of the app."""
    left_out = set()
    for rel, template in library.items():
        if rel not in written and rel.endswith(_CODE):
            with open(os.path.join(TEMPLATES, template), encoding="utf-8") as handle:
                left_out |= imported_packages(handle.read())
    return left_out - {name for text in code for name in imported_packages(text)}


def _without(dependencies: Dict[str, str], left_out: Set[str]) -> Dict[str, str]:
    return {name: version for name, version in dependencies.items()
            if name.removeprefix("@types/") not in left_out}


def without_packages(manifest: str, left_out: Set[str]) -> str:
    """The ``package.json`` or ``package-lock.json`` with the text ``manifest`` without the packages ``left_out``, and
    in a lock file without what only they need."""
    data = json.loads(manifest)
    locked = data.get("packages")
    for holder in (data, locked[""]) if locked else (data,):
        for section in ("dependencies", "devDependencies"):
            if section in holder:
                holder[section] = _without(holder[section], left_out)
    if locked:
        needed, waiting = {""}, [""]
        while waiting:
            path = waiting.pop()
            entry = locked[path]
            for section in ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies"):
                for name in entry.get(section, {}):
                    found = _locked_path(locked, path, name)
                    if found and found not in needed:
                        needed.add(found)
                        waiting.append(found)
        data["packages"] = {path: entry for path, entry in locked.items() if path in needed}
    return json.dumps(data, indent=2, ensure_ascii=False) + manifest[len(manifest.rstrip()):]


def _locked_path(locked: Dict[str, dict], path: str, name: str) -> str | None:
    """Where Node.js finds the package ``name`` from the one at ``path``: in the nearest ``node_modules``."""
    while True:
        found = f"{path}/node_modules/{name}".lstrip("/")
        if found in locked or not path:
            return found if found in locked else None
        path = path.rpartition("node_modules/")[0].rstrip("/")
