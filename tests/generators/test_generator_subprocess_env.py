"""A generator's child process gets the scrubbed environment, never the server's.

``SQLGenerator`` runs a script generated from the model; the Spec-Driven Agent
calls it with the worker's own environment, which holds provider keys.
"""

import ast
import subprocess
from pathlib import Path
from unittest import mock

import besser.generators
from besser.generators.sql import SQLGenerator
from besser.utilities.subprocess_env import safe_subprocess_env

_GENERATORS = Path(besser.generators.__file__).resolve().parent
_SPAWNS = {"subprocess.Popen", "subprocess.run", "subprocess.call", "subprocess.check_call",
           "subprocess.check_output", "os.system", "os.popen"}


def _is_scrub_call(node) -> bool:
    return isinstance(node, ast.Call) and ast.unparse(node.func).endswith("safe_subprocess_env")


def test_every_generator_spawn_passes_the_scrubbed_environment():
    unscrubbed = []
    for path in sorted(_GENERATORS.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        # A name counts only when this file binds it to the helper's result and to nothing
        # else (Django keeps it for its two commands).
        bound: dict[str, set[bool]] = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    if isinstance(target, ast.Name):
                        bound.setdefault(target.id, set()).add(_is_scrub_call(node.value))
        scrubbed_names = {name for name, kinds in bound.items() if kinds == {True}}
        for node in ast.walk(tree):
            # ``from subprocess import run`` would hide a spawn from the scan below.
            if isinstance(node, ast.ImportFrom) and node.module == "subprocess":
                unscrubbed.append(f"{path.relative_to(_GENERATORS)}:{node.lineno} (from subprocess import)")
            if isinstance(node, ast.Call) and ast.unparse(node.func) in _SPAWNS:
                env = next((kw.value for kw in node.keywords if kw.arg == "env"), None)
                scrubbed = _is_scrub_call(env) or (isinstance(env, ast.Name) and env.id in scrubbed_names)
                if not scrubbed:
                    unscrubbed.append(f"{path.relative_to(_GENERATORS)}:{node.lineno}")
    assert unscrubbed == []


def test_the_sql_generator_script_gets_no_server_secret(monkeypatch, library_book_author_model, tmp_path):
    monkeypatch.setenv("BESSER_TEST_PROVIDER_API_KEY", "not-a-real-key")
    real_run = subprocess.run
    with mock.patch("besser.generators.sql.sql_generator.subprocess.run", side_effect=real_run) as run:
        SQLGenerator(model=library_book_author_model, output_dir=str(tmp_path), sql_dialect="sqlite").generate()

    env = run.call_args.kwargs["env"]
    assert env == safe_subprocess_env()
    assert "BESSER_TEST_PROVIDER_API_KEY" not in env
    assert (tmp_path / "tables_sqlite.sql").is_file()
