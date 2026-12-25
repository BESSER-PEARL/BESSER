"""The readme.txt of an agent in a web app: the web app looks for it on another port than its config.yaml has, and may
show its chat. One on Telegram has no port, and needs a token."""
import json
import re

import pytest
import yaml

from besser.BUML.metamodel.gui import GUIModel, Module, Screen, Text, ViewContainer
from besser.BUML.metamodel.gui.dashboard import AgentComponent
from besser.BUML.metamodel.state_machine.agent import Agent
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.generators.web_app import WebAppGenerator

WITHOUT_PAGE = {"agentPlatform": "websocket"}
TELEGRAM = {"agentPlatform": "telegram"}
NAMES = ["Help_Desk", "Sales"]


def _generate(folder, chats, config=WITHOUT_PAGE, on_telegram=(), **options):
    """A web app with two agents and a chat, inside a box, for each name of ``chats``."""
    domain = DomainModel("Shop", types={Class("Book", attributes={Property("title", StringType)})})
    box = ViewContainer(name="box", description="", view_elements={
        Text(name="t", content="Hi"), *(AgentComponent(name=f"chat{n}", agent_name=chat) for n, chat in enumerate(chats))})
    screen = Screen(name="Home", description="Home", is_main_page=True, view_elements={box})
    gui = GUIModel(name="ShopGUI", package="", versionCode="1", versionName="1.0", description="",
                   modules={Module(name="M", screens={screen})})
    agents = [Agent(name) for name in NAMES]
    for agent in agents:
        agent.new_state("initial", initial=True)
    WebAppGenerator(domain, gui, output_dir=str(folder), agent_models=agents,
                    agent_configs={**dict.fromkeys(NAMES, config), **dict.fromkeys(on_telegram, TELEGRAM)},
                    **options).generate()
    return [(folder / "agents" / name.lower() / "readme.txt").read_text(encoding="utf-8") for name in NAMES]


def test_each_readme_gives_the_port_the_web_app_starts_the_agent_on(tmp_path):
    readmes = _generate(tmp_path, NAMES)
    readme_of_the_app = (tmp_path / "README.md").read_text(encoding="utf-8")
    for name, readme, port in zip(NAMES, readmes, (8765, 8766)):
        assert f"| Agent {name} | ws://localhost:{port} |" in readme_of_the_app
        assert re.search(rf"WEBSOCKET_PORT, {port}\).+{name}\.py", readme_of_the_app)
        assert f"\n    ws://localhost:{port}\n" in readme
        assert re.findall(r"\n    python -m websockets (.+)\n", readme) == [f"ws://localhost:{port}"]
    # The readme's own command starts the second agent where its config.yaml says.
    assert "config.yaml" not in readmes[0].split("To start the agent")[1].split("In case your agent")[0]
    assert "at the address in its config.yaml instead: ws://localhost:8765\n" in readmes[1]


@pytest.mark.parametrize("platform", ["websocket", "streamlit"])
def test_each_readme_has_the_command_that_starts_the_agent_for_the_web_app(tmp_path, platform):
    """In full: it sent people to the README.md of the app, which the editor replaces when it pushes to GitHub."""
    readmes = _generate(tmp_path, NAMES, config={"agentPlatform": platform})
    readme_of_the_app = (tmp_path / "README.md").read_text(encoding="utf-8")
    for name, readme, port in zip(NAMES, readmes, (8765, 8766)):
        first = re.findall(r"\n    (python .+)\n", readme)[0]
        assert f"agent.set_property(ws.WEBSOCKET_PORT, {port}); agent.run()" in first and first.endswith(f' "{name}.py"')
        assert f"\n{first}\n" in readme_of_the_app
        assert "README.md" not in readme


@pytest.mark.parametrize("on_telegram", [NAMES, NAMES[:1], NAMES[1:]], ids=["both", "the first", "the second"])
def test_an_agent_on_telegram_has_no_command_for_a_websocket(tmp_path, on_telegram):
    """Neither in its readme.txt nor in the README.md of the app, which give the same command; the other agent has its
    own there."""
    readmes = _generate(tmp_path, [name for name in NAMES if name not in on_telegram], on_telegram=on_telegram)
    readme_of_the_app = (tmp_path / "README.md").read_text(encoding="utf-8")
    for name, readme, port in zip(NAMES, readmes, (8765, 8766)):
        command = re.findall(r"\n    (python .+)\n", readme)[0]
        assert f"\ncd agents/{name.lower()}\n{command}\n" in readme_of_the_app
        if name in on_telegram:
            assert command == f"python {name}.py" and f"To start the agent, run:\n    {command}\n" in readme
            assert "WEBSOCKET" not in readme and "web app" not in readme
            assert f"| Agent {name} | on Telegram |" in readme_of_the_app
        else:
            assert f"agent.set_property(ws.WEBSOCKET_PORT, {port}); agent.run()" in command
            assert f"| Agent {name} | ws://localhost:{port} |" in readme_of_the_app
    others = len(NAMES) - len(on_telegram)
    assert readme_of_the_app.count("WEBSOCKET_PORT") == readme_of_the_app.count("ws://") == others
    assert ("on its port above" in readme_of_the_app) == bool(others)
    assert ("One that is not on Telegram listens on the network" in readme_of_the_app) == bool(others)


@pytest.mark.parametrize("on_telegram", [[], NAMES, NAMES[:1], NAMES[1:]],
                         ids=["none", "both", "the first", "the second"])
def test_the_readmes_say_where_the_bot_token_goes_before_each_start(tmp_path, on_telegram):
    """Whoever followed them got a traceback: "The token `YOUR-BOT-TOKEN` was rejected by the server"."""
    readmes = _generate(tmp_path, NAMES, on_telegram=on_telegram)
    readme_of_the_app = (tmp_path / "README.md").read_text(encoding="utf-8")
    with_docker, without_docker = re.split("\n## Run it with(?:out)? Docker\n", readme_of_the_app)[1:]
    for name, readme in zip(NAMES, readmes):
        folder = f"agents/{name.lower()}"
        config = yaml.safe_load((tmp_path / folder / "config.yaml").read_text(encoding="utf-8"))
        assert config["platforms"]["telegram"]["token"] == "YOUR-BOT-TOKEN"
        where = f"`{folder}/config.yaml`, under `platforms`, `telegram`, as `token`.\n"
        starts = [(with_docker, "\ndocker compose up"), (without_docker, f"\ncd {folder}\n")]
        if name in on_telegram:
            assert "in config.yaml, under platforms, telegram, as token.\n" in readme.split("To start the agent")[0]
            assert all(f"{name} is on Telegram: before you start it" in part.split(start)[0]
                       and where in part.split(start)[0] for part, start in starts)
        else:
            assert "token" not in readme and where not in readme_of_the_app


@pytest.mark.parametrize("on_telegram", [[], NAMES, NAMES[:1], NAMES[1:]],
                         ids=["none", "both", "the first", "the second"])
def test_docker_compose_has_no_port_and_no_address_for_an_agent_on_telegram(tmp_path, on_telegram):
    _generate(tmp_path, [name for name in NAMES if name not in on_telegram], on_telegram=on_telegram)
    text = (tmp_path / "docker-compose.yml").read_text(encoding="utf-8")
    services = yaml.safe_load(text)["services"]
    published = {name: services[f"{name.lower()}_agent"].get("ports") for name in NAMES}
    assert published == {name: None if name in on_telegram else [f"{8765 + place}:8765", f"{5000 + place}:5000"]
                         for place, name in enumerate(NAMES)}
    addresses = dict(argument.partition("=")[::2] for argument in services["frontend"]["build"]["args"])
    others = {name: 8765 + place for place, name in enumerate(NAMES) if name not in on_telegram}
    assert json.loads(addresses.get("VITE_AGENT_URLS", "{}")) == others
    assert ("VITE_AGENT_URLS" in text) == bool(others)  # an app whose agents are all on Telegram looks for none
    assert ("each agent below that is not on Telegram" in text) == (len(others) == 1)


def test_the_port_of_the_users_config_yaml_is_not_the_web_apps(tmp_path):
    config_yaml = "platforms:\n  websocket:\n    host: 192.0.2.7\n    port: 9001\n"
    first, _ = _generate(tmp_path, NAMES, agent_config_yamls={NAMES[0]: config_yaml})
    assert "python -m websockets ws://localhost:8765\n" in first
    assert "at the address in its config.yaml instead: ws://192.0.2.7:9001\n" in first


@pytest.mark.parametrize("chats, shown", [
    (["Help Desk", "Sales"], [True, True]),  # the title of the diagram, and the name of the agent
    (["Sales"], [False, True]), (["Help-Desk"], [True, False]),
    ([""], [True, False]),  # such a chat talks to the first agent
    (["Gone"], [False, False]),  # and one that names no agent of the app to none
    ([], [False, False]),
])
def test_a_readme_says_there_is_no_chat_page_only_when_the_web_app_shows_no_chat(tmp_path, chats, shown):
    for readme, has_chat in zip(_generate(tmp_path, chats), shown):
        assert ("This agent has no chat page." in readme) != has_chat
        assert ("change use_ui=False to use_ui=True" in readme) != has_chat
        assert ("The web app shows the chat of this agent." in readme) == has_chat


def test_an_agent_with_a_chat_page_of_its_own_has_the_same_readme_in_a_web_app(tmp_path):
    for readme in _generate(tmp_path, NAMES, config={"agentPlatform": "streamlit"}):
        assert ".py\n\nIn case your agent uses an LLM" in readme
