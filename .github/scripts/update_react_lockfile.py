"""Resolve the generated React app's dependencies again and write its lockfile template.

Run it after a change to the dependencies in ``package.json.j2``, and to pick up new releases
within the declared ranges. The template holds every package; an app gets the entries it needs
(``besser/generators/react/used_files.py``). Fails, after writing the template, when
``npm audit`` reports a high or critical finding. Needs npm and network access.

Usage: python .github/scripts/update_react_lockfile.py
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import jinja2

TEMPLATES = Path(__file__).resolve().parents[2] / "besser/generators/react/templates"
# The npm of the generated image (node:20). npm 11 writes fields npm 10 removes on the first install.
NPM = "npm@10.8.2"

environment = jinja2.Environment(loader=jinja2.FileSystemLoader(TEMPLATES), trim_blocks=True, lstrip_blocks=True)
npx = [shutil.which("npx") or sys.exit("npm is not installed"), "--yes", NPM]
with tempfile.TemporaryDirectory(prefix="besser_") as folder:
    manifest = environment.get_template("package.json.j2").render()
    Path(folder, "package.json").write_text(manifest, encoding="utf-8")
    subprocess.run([*npx, "install", "--package-lock-only", "--no-audit", "--no-fund"], cwd=folder, check=True)
    audit = subprocess.run([*npx, "audit", "--audit-level=high"], cwd=folder)
    lock = Path(folder, "package-lock.json").read_text(encoding="utf-8")
(TEMPLATES / "package-lock.json.j2").write_text(lock, encoding="utf-8", newline="\n")
if audit.returncode:
    sys.exit("npm audit reports a high or critical finding")
