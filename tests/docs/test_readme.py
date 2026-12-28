"""README.md is the first thing a new user follows, on GitHub and on PyPI."""
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_quickstart_installs_what_the_generated_backend_needs(tmp_path):
    """It ran ``library_api/main_api.py`` right after ``pip install besser``, which has no fastapi."""
    snippet, after = re.search(r"```python\n(.*?)```\n(.*?)\n\w", README, re.S).groups()
    commands = [line.split("#")[0].split() for line in after.splitlines() if line.strip()]
    assert [command[:-1] for command in commands] == [["pip", "install", "-r"], ["python"]]

    subprocess.run([sys.executable, "-c", snippet], cwd=tmp_path, check=True,
                   env={**os.environ, "PYTHONPATH": str(ROOT)})

    requirements, app = (tmp_path / command[-1] for command in commands)
    assert "fastapi" in requirements.read_text()
    assert app.is_file()


def test_the_commands_run_in_the_order_they_are_listed(tmp_path):
    block = README[README.index("    besser init "):].split("\n\n")[0]
    # Not here: an installation needs the network, and the default port may be in use.
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    block, runs = re.subn(r"besser run --install --check", f"besser run --check --port {port}", block)
    assert runs == 1
    script = f'set -e; shopt -s failglob; besser() {{ "{sys.executable}" -m besser "$@"; }}\n{block}'
    run = subprocess.run(["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True, check=False,
                         env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert run.returncode == 0, run.stdout + run.stderr
    assert {"backend", "tables", "model.html"} <= {path.name for path in tmp_path.iterdir()}


def test_links_and_images_are_absolute():
    """PyPI shows the README too, where a path of this repository leads nowhere."""
    targets = re.findall(r"\]\(([^)\s]+)", README) + re.findall(r'(?:src|href)="([^"]+)"', README)
    assert [target for target in targets if not re.match(r"https?://|mailto:|#", target)] == []
