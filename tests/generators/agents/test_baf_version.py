"""One BAF release is used wherever BESSER installs the Agentic Framework."""
import pathlib
import re

import pytest

from besser.BUML.metamodel.state_machine.agent import Agent
from besser.generators.agents.baf_generator import BAFGenerator
from besser.generators.agents.baf_version import BAF_VERSION, PYARROW_REQUIREMENT
from besser.generators.docker_compose import docker_compose_generator

ROOT = pathlib.Path(__file__).resolve().parents[3]
# `besser-agentic-framework[extras,llms]==4.6.1`, with or without extras
PIN = re.compile(r"besser-agentic-framework(?:\[[^\]]*\])?==([0-9][0-9A-Za-z.]*)")
# frontend is a separate repo (a submodule); releases/ are history
SKIPPED_PARTS = {"frontend", "releases", "node_modules", "__pycache__", ".git"}
SOURCE_SUFFIXES = {".py", ".j2", ".txt", ".rst", ".md", ".yml", ".yaml", ".toml", ".cfg"}


def test_docker_compose_uses_the_shared_version():
    assert docker_compose_generator.BAF_VERSION == BAF_VERSION


def test_every_pin_in_besser_is_the_shared_version():
    found = {}
    for base in (ROOT / "besser", ROOT / "docs" / "source"):
        for path in base.rglob("*"):
            if not path.is_file() or SKIPPED_PARTS & set(path.parts):
                continue
            if path.suffix not in SOURCE_SUFFIXES and path.name != "Dockerfile":
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for version in PIN.findall(text):
                found.setdefault(version, []).append(str(path.relative_to(ROOT)))
    stale = {version: files for version, files in found.items() if version != BAF_VERSION}
    assert not stale, f"pins that differ from BAF_VERSION {BAF_VERSION}: {stale}"
    # the simulator image's requirements are a plain file, so they are the one place the pin is written out
    simulator = "besser/utilities/web_modeling_editor/agent_simulator/requirements.txt".replace("/", __import__("os").sep)
    assert any(simulator in f for f in found.get(BAF_VERSION, []))


# The test sessions of the editor start no chat page. The build command on Render is shared by the agents of a web app,
# which start none either, and by a chatbot, whose PyArrow test_render_agent_torch.py checks.
NO_CHAT_PAGE = {"requirements.txt", "chatbot_blueprint.py"}


def test_every_install_that_shows_a_chat_page_pins_pyarrow():
    """The newest PyArrow does not load with the NumPy that BAF pins: the page opened with an ImportError."""
    installs = [
        (path.name, line) for path in (ROOT / "besser").rglob("*")
        if path.suffix in (".py", ".j2", ".txt") and not SKIPPED_PARTS & set(path.parts)
        for line in path.read_text(encoding="utf-8").splitlines() if re.search(r"(agentic-framework\[.*\]|baf_package})==", line)
    ]
    assert len(installs) >= 7
    assert [install for install in installs
            if install[0] not in NO_CHAT_PAGE and "pyarrow_requirement" not in install[1].lower()] == []


@pytest.mark.parametrize("llm, extras", [("gpt-4o-mini", "extras,llms"), (None, "extras,llms,torch")])
def test_the_readme_installs_what_the_agent_needs(tmp_path, llm, extras):
    """Not ``[all]``: it holds TensorFlow, which has no package for a Mac with an Apple chip, so nothing installs.
    In quotes, because zsh, the shell of a Mac, takes the brackets for a file name pattern."""
    agent = Agent("Helper")
    agent.new_state("start", initial=True)
    if llm:
        agent.new_llm(llm, provider="openai", parameters={})
    BAFGenerator(agent, output_dir=str(tmp_path)).generate()
    readme = (tmp_path / "readme.txt").read_text(encoding="utf-8")
    assert f'\n\n    pip install "besser-agentic-framework[{extras}]=={BAF_VERSION}" "{PYARROW_REQUIREMENT}"\n\n' in readme
    assert readme.count("pip install") == 1
