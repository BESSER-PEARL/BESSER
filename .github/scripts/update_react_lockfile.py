"""Resolve the generated React app's dependencies again and write its lockfile template.

Run it after a change to the dependencies in ``package.json.j2``, and to pick up new releases
within the declared ranges. A Map component adds dependencies, so both variants are resolved and
the lines that differ are written under a condition. Fails, after writing the template, when
``npm audit`` reports a high or critical finding. Needs npm and network access.

Usage: python .github/scripts/update_react_lockfile.py
"""
import difflib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import jinja2

TEMPLATES = Path(__file__).resolve().parents[2] / "besser/generators/react/templates"
# The npm of the generated image (node:20). npm 11 writes fields npm 10 removes on the first install.
NPM = "npm@10.8.2"


def resolve(used_components: set) -> tuple[list[str], bool]:
    """The lines of the lockfile npm writes for the app that uses ``used_components``, and whether its audit passes."""
    environment = jinja2.Environment(loader=jinja2.FileSystemLoader(TEMPLATES), trim_blocks=True, lstrip_blocks=True)
    npx = [shutil.which("npx") or sys.exit("npm is not installed"), "--yes", NPM]
    with tempfile.TemporaryDirectory(prefix="besser_") as folder:
        manifest = environment.get_template("package.json.j2").render(used_components=used_components)
        Path(folder, "package.json").write_text(manifest, encoding="utf-8")
        subprocess.run([*npx, "install", "--package-lock-only", "--no-audit", "--no-fund"], cwd=folder, check=True)
        audit = subprocess.run([*npx, "audit", "--audit-level=high"], cwd=folder)
        return Path(folder, "package-lock.json").read_text(encoding="utf-8").splitlines(), audit.returncode == 0


def merge(plain: list[str], with_map: list[str]) -> str:
    """One template that renders to ``with_map`` for an app with a Map and to ``plain`` for one without."""
    lines = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, plain, with_map, autojunk=False).get_opcodes():
        if tag == "equal":
            lines += plain[i1:i2]
            continue
        lines += ["{% if 'Map' in used_components %}", *with_map[j1:j2]]
        if i1 != i2:
            lines += ["{% else %}", *plain[i1:i2]]
        lines.append("{% endif %}")
    return "\n".join(lines) + "\n"


plain, plain_passes = resolve(set())
with_map, map_passes = resolve({"Map"})
(TEMPLATES / "package-lock.json.j2").write_text(merge(plain, with_map), encoding="utf-8", newline="\n")
if not (plain_passes and map_passes):
    sys.exit("npm audit reports a high or critical finding")
