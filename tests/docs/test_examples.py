"""The complete Python samples the documentation includes.

Nothing ran them, so renamed arguments and the naming rules of the metamodel broke the
quantum, GUI, map, object, JSON Schema and mobile app samples with CI green. A sample that
stands on its own goes in ``examples/documentation/``, included with ``literalinclude``.
"""
import os
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from besser.generators.agents.baf_generator import BAFGenerator
from besser.generators.qiskit import QiskitGenerator

ROOT = Path(__file__).resolve().parents[2]
STRUCTURAL = ROOT / "tests/BUML/metamodel/structural/library"
SAMPLES = [
    *sorted((ROOT / "examples/documentation").glob("*.py")),
    STRUCTURAL / "library.py",
    ROOT / "tests/BUML/metamodel/object/library_object.py",
]


@pytest.mark.parametrize("sample", SAMPLES, ids=lambda path: path.name)
def test_a_documented_sample_runs(sample, tmp_path):
    """Each raised a TypeError, NameError or ValueError when copied from its page."""
    # library_gui.py imports the model of library.py, as the mobile application page tells.
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), str(STRUCTURAL)])}
    run = subprocess.run([sys.executable, str(sample)], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_the_quantum_sample_generates_valid_python(tmp_path):
    """The sample's CNOT became a comment inside a call, so qiskit_circuit.py was a SyntaxError."""
    circuit = runpy.run_path(str(ROOT / "examples/documentation/quantum_circuit.py"))["circuit"]

    QiskitGenerator(circuit, output_dir=str(tmp_path)).generate()

    code = (tmp_path / "qiskit_circuit.py").read_text(encoding="utf-8")
    compile(code, "qiskit_circuit.py", "exec")
    assert "[q[0], q[1]]" in code, "the controlled gate of the Bell state is missing"


def test_the_agent_sample_is_valid_and_answers_a_greeting(tmp_path):
    """Its states and intents shared names, and no transition left the first state, so it never answered."""
    agent = runpy.run_path(str(ROOT / "examples/documentation/greetings_agent.py"))["agent"]

    assert agent.validate(raise_exception=False)["errors"] == []
    BAFGenerator(agent, output_dir=str(tmp_path)).generate()

    code = (tmp_path / "Greetings_Agent.py").read_text(encoding="utf-8")
    assert "initial_state.when_intent_matched(hello_intent).go_to(hello_state)" in code
    assert "session.reply('Hi!')" in code


def test_the_dpp_sample_writes_the_file_its_page_names(tmp_path):
    """The page sent the reader to ``output/models.py``, which nothing writes."""
    pytest.importorskip("django")
    shutil.copytree(ROOT / "docs/source/code_eg/dpp", tmp_path, dirs_exist_ok=True)
    run = subprocess.run([sys.executable, "dpp.py"], cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT)},
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr

    page = (ROOT / "docs/source/examples/dpp.rst").read_text(encoding="utf-8")
    named = re.search(r"will be stored in the ``(.+?)``", page).group(1)
    assert "class" in (tmp_path / named).read_text(encoding="utf-8")


def test_the_generator_skeleton_generates(library_book_author_model, tmp_path, monkeypatch):
    """The guide's skeleton called ``render_template`` and ``write_file``, which no generator has."""
    monkeypatch.syspath_prepend(str(ROOT / "examples/documentation"))
    from my_generator import MyGenerator

    MyGenerator(library_book_author_model, output_dir=str(tmp_path)).generate()

    assert sorted(path.name for path in tmp_path.iterdir()) == ["Author.py", "Book.py", "Library.py"]
    assert "class Book:" in (tmp_path / "Book.py").read_text()
