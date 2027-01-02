"""The agents of one app can run at the same time on one computer.

Each one's config.yaml asked for port 5000 for its Streamlit UI, so the page of the second agent did not open.
"""
import re

import pytest

from besser.BUML.metamodel.gui import GUIModel, Module, Screen, Text
from besser.BUML.metamodel.state_machine.agent import Agent
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.generators.agents.baf_generator import BAFGenerator
from besser.generators.web_app import WebAppGenerator
from besser.generators.web_app.streamlit_ports import configured_port, with_port

yaml = pytest.importorskip("yaml")

# What the editor sends once its config form was opened, here with a comment of the user's.
EDITOR_YAML = """# the shop's agent
platforms:
  websocket:
    host: localhost
    port: 8765
    streamlit:
      host: localhost
      port: {port}  # chat page
"""


def _agent(name):
    agent = Agent(name)
    agent.new_state("initial", initial=True)
    return agent


def _generate(folder, **config_yamls):
    """The config.yaml of each agent, in order; None as its text is the default one."""
    domain = DomainModel("Shop", types={Class("Book", attributes={Property("title", StringType)})})
    screen = Screen(name="Home", description="Home", is_main_page=True, view_elements={Text(name="t", content="Hi")})
    gui = GUIModel(name="ShopGUI", package="", versionCode="1", versionName="1.0", description="",
                   modules={Module(name="M", screens={screen})})
    WebAppGenerator(domain, gui, output_dir=str(folder), agent_models=[_agent(name) for name in config_yamls],
                    agent_config_yamls=config_yamls, link_agent_database=False).generate()
    return [(folder / "agents" / name / "config.yaml").read_text(encoding="utf-8") for name in config_yamls]


def _ports(texts):
    return [yaml.safe_load(text)["platforms"]["websocket"]["streamlit"]["port"] for text in texts]


def test_each_agent_has_a_port_of_its_own(tmp_path):
    texts = _generate(tmp_path / "app", first=None, second=None, third=None)

    assert _ports(texts) == [5000, 5001, 5002]
    # Nothing else of the default config differs, its comments included, and the first agent keeps all of it.
    BAFGenerator(_agent("first"), output_dir=str(tmp_path / "alone")).generate()
    alone = (tmp_path / "alone" / "config.yaml").read_text(encoding="utf-8")
    assert texts[0] == alone
    assert [text.replace(f"port: {port}\n", "port: 5000\n") for text, port in zip(texts, (5000, 5001, 5002))] == [alone] * 3


@pytest.mark.parametrize("set_ports, ports", [
    ((None, 7000), [5000, 7000]),
    ((7000, None), [7000, 5001]),
    ((5001, None, None), [5001, 5002, 5003]),
    ((None, 5000), [5001, 5000]),
    # The user's own choice, if an odd one.
    ((7000, 7000), [7000, 7000]),
])
def test_a_port_the_user_set_stays(tmp_path, set_ports, ports):
    config_yamls = {f"agent{place}": port and EDITOR_YAML.format(port=port) for place, port in enumerate(set_ports)}
    texts = _generate(tmp_path, **config_yamls)

    assert _ports(texts) == ports
    for text, config_yaml in zip(texts, config_yamls.values()):
        assert config_yaml in (None, text)


def test_the_port_the_editor_fills_in_for_every_agent_is_kept_by_the_first(tmp_path, caplog):
    editor_yaml = EDITOR_YAML.format(port=5000)
    texts = _generate(tmp_path, first=editor_yaml, second=editor_yaml)

    assert texts == [editor_yaml, EDITOR_YAML.format(port=5001)]
    assert "Agent 'second'" in caplog.text and "gets port 5001" in caplog.text


@pytest.mark.parametrize("config_yaml", [
    "",
    "# nothing yet",
    "agent:\n  check_transitions_delay: 5  # seconds\n",
    "platforms:\n  websocket:\n    port: 8765\n",
    "platforms:\n  websocket:\n    streamlit:\n  telegram:\n    token: T\n",
    "platforms:\n  websocket:\n    streamlit:\n      port:\n      host: localhost\n",
    "platforms: {websocket: {host: localhost}}\n",
    # A key that is there twice, as the editor's form followed by the user's own YAML can have it: the last one counts.
    "platforms:\n  websocket: {port: 1}\nplatforms:\n  telegram:\n    token: T\n",
])
def test_a_config_without_the_port_gets_it_and_keeps_the_rest(config_yaml):
    text = with_port(config_yaml, 5001)
    settings = yaml.safe_load(text)

    assert settings["platforms"]["websocket"]["streamlit"].pop("port") == 5001
    assert _filled_in(settings) == _filled_in(yaml.safe_load(config_yaml))
    assert all(comment in text for comment in re.findall(r"#.*", config_yaml))


def _filled_in(section):
    """The settings of a section, without its empty ones."""
    if not isinstance(section, dict):
        return section
    settings = {key: _filled_in(value) for key, value in section.items()}
    return {key: value for key, value in settings.items() if value} or None


def test_an_agent_whose_config_names_no_port_gets_one(tmp_path):
    config_yaml = "agent:\n  check_transitions_delay: 5  # seconds\n"
    first, second = _generate(tmp_path, first=config_yaml, second=config_yaml)

    assert first == config_yaml  # 5000 is the framework's default
    assert _ports([second]) == [5001] and config_yaml in second


@pytest.mark.parametrize("config_yaml", ["platforms: [", "- a list\n", "platforms: text\n"])
def test_a_config_that_no_agent_reads_is_left_alone(config_yaml, caplog):
    assert with_port(config_yaml, 5001) == config_yaml
    assert configured_port(config_yaml) is None
    assert "cannot be read" in caplog.text


@pytest.mark.parametrize("port", [None, 7000])
def test_in_docker_the_page_is_on_the_port_that_the_compose_file_publishes(tmp_path, monkeypatch, port):
    _generate(tmp_path, first=None, second=port and EDITOR_YAML.format(port=port))
    services = yaml.safe_load((tmp_path / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    dockerfile = (tmp_path / "agents" / "second" / "Dockerfile").read_text(encoding="utf-8")
    monkeypatch.chdir(tmp_path / "agents" / "second")
    exec(re.search(r'^RUN python -c "(.*config\.yaml.*)"$', dockerfile, re.MULTILINE).group(1), {})  # pylint: disable=exec-used
    inside = _ports([(tmp_path / "agents" / "second" / "config.yaml").read_text(encoding="utf-8")])[0]

    assert f"5001:{inside}" in services["second_agent"]["ports"]
