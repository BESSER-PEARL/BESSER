"""Render blueprints install PyTorch, and the packages of a document store, whenever the generated agent needs them.

An agent with no intent classifier set and no LLM gets BAF's classical (PyTorch)
classifier from the BAF generator, without ``intentRecognitionTechnology`` being
``classical`` in its config.
"""
import builtins
import json
import os
import pathlib
import re

import pytest

from besser.BUML.metamodel.structural import DomainModel
from besser.BUML.metamodel.state_machine.agent import LLMOpenAI, RAGTextSplitter, RAGVectorStore
from besser.generators.agents.baf_generator import BAFGenerator
from besser.generators.agents.baf_version import PYARROW_REQUIREMENT
from besser.generators.web_app.web_app_generator import WebAppGenerator, agent_slug
from besser.utilities.web_modeling_editor.backend.routers.github_deploy_api import _add_deployment_configs
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.agent_diagram_processor import (
    process_agent_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.deployment.chatbot_blueprint import (
    add_chatbot_deployment_configs,
    agent_build_command,
)

FIXTURE = (pathlib.Path(__file__).parents[3] / "generators" / "fixtures"
           / "library_template_agent_diagram.json")
TORCH_INSTALL = "pip install torch==2.6.0+cpu"
TORCH_AGENT = "ic_config = SimpleIntentClassifierConfiguration()\n"


def _library_agent(with_llm=False):
    agent = process_agent_diagram(json.loads(FIXTURE.read_text(encoding="utf-8")))
    if with_llm:
        LLMOpenAI(agent=agent, name="gpt-4o-mini", parameters={})
    return agent


def _chatbot_blueprint(tmp_path, agent):
    BAFGenerator(agent, output_dir=str(tmp_path), config={}).generate()
    add_chatbot_deployment_configs(str(tmp_path), "library_agent", agent_model=agent,
                                   agent_config={}, service_suffix="a1b2c3")
    return (tmp_path / "render.yaml").read_text(encoding="utf-8")


def _web_app_blueprint(tmp_path, agent):
    BAFGenerator(agent, output_dir=str(tmp_path / "agents" / agent_slug(agent.name)), config={}).generate()
    (tmp_path / "frontend").mkdir()  # the blueprint also writes the frontend's .env.production
    _add_deployment_configs(str(tmp_path), "library_app", agent_models=[agent],
                            agent_configs={agent.name: {}}, service_suffix="a1b2c3")
    return (tmp_path / "render.yaml").read_text(encoding="utf-8")


def test_chatbot_without_llm_installs_torch(tmp_path):
    blueprint = _chatbot_blueprint(tmp_path, _library_agent())
    assert TORCH_INSTALL in blueprint and f" {PYARROW_REQUIREMENT} " in blueprint


def test_chatbot_with_llm_does_not_install_torch(tmp_path):
    blueprint = _chatbot_blueprint(tmp_path, _library_agent(with_llm=True))
    assert TORCH_INSTALL not in blueprint and f" {PYARROW_REQUIREMENT} " in blueprint


def test_web_app_agent_without_llm_installs_torch(tmp_path):
    assert TORCH_INSTALL in _web_app_blueprint(tmp_path, _library_agent())


def test_web_app_agent_with_llm_does_not_install_torch(tmp_path):
    assert TORCH_INSTALL not in _web_app_blueprint(tmp_path, _library_agent(with_llm=True))


@pytest.mark.parametrize("agent_file", ["../../etc/passwd", "../outside.py", "/etc/passwd"])
def test_agent_file_outside_generation_dir_is_not_opened(tmp_path, monkeypatch, agent_file):
    base_dir = tmp_path / "generated"
    base_dir.mkdir()
    # A torch-building agent outside base_dir: reading it would flip the answer for a non-classical IC.
    (tmp_path / "outside.py").write_text(TORCH_AGENT, encoding="utf-8")
    opened = []
    real_open = builtins.open
    monkeypatch.setattr(builtins, "open", lambda path, *a, **kw: opened.append(path) or real_open(path, *a, **kw))

    assert TORCH_INSTALL not in agent_build_command(str(base_dir), agent_file, "llm-based")
    assert TORCH_INSTALL in agent_build_command(str(base_dir), agent_file, "classical")
    assert opened == []


def test_agent_file_inside_generation_dir_is_read(tmp_path):
    (tmp_path / "agents" / "a").mkdir(parents=True)
    (tmp_path / "agents" / "a" / "a.py").write_text(TORCH_AGENT, encoding="utf-8")

    assert TORCH_INSTALL in agent_build_command(str(tmp_path), "agents/a/a.py", "llm-based")


def test_a_config_file_outside_the_generation_dir_is_not_opened(tmp_path, monkeypatch):
    base_dir = tmp_path / "generated"
    base_dir.mkdir()
    outside = tmp_path / "outside.yaml"
    outside.write_text("nlp: {}\n", encoding="utf-8")
    (base_dir / "config.yaml").symlink_to(outside)
    opened = []
    real_open = builtins.open
    monkeypatch.setattr(builtins, "open", lambda path, *a, **kw: opened.append(os.path.realpath(path))
                        or real_open(path, *a, **kw))

    add_chatbot_deployment_configs(str(base_dir), "bot", agent_model=_library_agent(), service_suffix="a1b2c3")

    assert os.path.realpath(base_dir / "render.yaml") in opened
    assert os.path.realpath(outside) not in opened


def _with_documents(agent):
    agent.new_rag("docs", RAGVectorStore("openai"), RAGTextSplitter("recursive_character", 1000, 100), "gpt-4o-mini")
    return agent


@pytest.mark.parametrize("blueprint", [_chatbot_blueprint, _web_app_blueprint])
@pytest.mark.parametrize("with_llm", [True, False])
def test_an_agent_with_a_document_store_installs_its_packages(tmp_path, blueprint, with_llm):
    """Its code imports langchain at the top, which is in BAF's extras only: the service stopped with an ImportError."""
    render_yaml = blueprint(tmp_path, _with_documents(_library_agent(with_llm)))

    assert re.findall(r"besser-agentic-framework\[(.*?)\]", render_yaml) == ["extras,llms"]
    assert (TORCH_INSTALL in render_yaml) is not with_llm
    assert "scikit-learn==" not in render_yaml  # the extras ask for a newer one, and pip would refuse both


@pytest.mark.parametrize("config", [{}, {"intentRecognitionTechnology": "classical"}])
@pytest.mark.parametrize("with_documents", [True, False])
def test_the_image_of_an_agent_installs_what_its_document_store_needs(tmp_path, config, with_documents):
    agent = _library_agent(with_llm=True)
    if with_documents:
        _with_documents(agent)
    generator = WebAppGenerator(DomainModel("Library"), None, output_dir=str(tmp_path), agent_models=[agent],
                                agent_configs={agent.name: config})
    generator._generate_docker_files(generator.env)
    dockerfile = (tmp_path / "agents" / agent_slug(agent.name) / "Dockerfile").read_text(encoding="utf-8")

    assert dockerfile.startswith("FROM python:3.11-slim\n")
    assert f"besser-agentic-framework[{'extras,llms' if with_documents else 'llms'}]==" in dockerfile
    assert (TORCH_INSTALL in dockerfile.replace("--no-cache-dir ", "")) is bool(config)
    assert ("scikit-learn==1.6.1" in dockerfile) is (bool(config) and not with_documents)
