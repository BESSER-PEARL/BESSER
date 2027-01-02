"""The readme of an agent: the command that starts it and, without a chat page, how to reach it and how to get one."""
import asyncio
import re
import shutil
import subprocess
import sys
import zipfile

import pytest

from besser.BUML.metamodel.state_machine.agent import (
    Agent, AgentReply, ReceiveTextEvent, SimpleIntentClassifierConfiguration, TelegramPlatform, WebSocketPlatform,
)
from besser.BUML.metamodel.state_machine.state_machine import Body
from besser.generators.agents.baf_generator import BAFGenerator, GenerationMode
from besser.generators.docker_compose.docker_compose_generator import _a2a_descriptor_from_tags
from besser.utilities.web_modeling_editor.backend.services.generation.agents import generate_agent_output

WITHOUT_PAGE = {"agentPlatform": "websocket", "agentPlatformUseStreamlit": False}
ONLY_AGENTS = "only talks to other agents"


def _agent():
    """A coder that waits for the message of a reviewer, as the editor tags it."""
    agent = Agent("Coder")
    agent.new_llm("gpt-4o-mini", provider="openai", parameters={})
    greet, fix = agent.new_state("greet", initial=True), agent.new_state("fix")
    greet.when_intent_matched(agent.new_intent("recv_Reviewer_fix", ["Fix it"])).go_to(fix)
    agent._a2a = {
        "inbound": [{"peer": "Reviewer", "ref": "", "source_state": "greet", "target_state": "fix",
                     "intent": "recv_Reviewer_fix"}],
        "outbound": [{"peer": "Reviewer", "ref": "id-of-the-reviewer", "state": "fix"}],
    }
    return agent


def _readme(agent, folder, config=None, **options):
    BAFGenerator(agent, output_dir=str(folder), generation_mode=GenerationMode.CODE_ONLY, config=config,
                 **options).generate()
    return (folder / "readme.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize("config_yaml, address", [
    (None, "ws://localhost:8765"),
    ("platforms:\n  websocket:\n    host: 192.0.2.7\n    port: 9001\n", "ws://192.0.2.7:9001"),
    ("platforms:\n  websocket:\n    host: 0.0.0.0\n    port: '9002'\n", "ws://localhost:9002"),
    ("platforms:\n  websocket:\n    port: YOUR-PORT\n", "ws://localhost:8765"),  # BAF takes its default one
    ("platforms:\n", "ws://localhost:8765"), ("", "ws://localhost:8765"), ("a: [", "ws://localhost:8765"),
])
def test_an_agent_without_a_chat_page_says_how_to_reach_it(tmp_path, config_yaml, address):
    readme = _readme(_agent(), tmp_path, WITHOUT_PAGE, config_yaml=config_yaml)
    assert "This agent has no chat page." in readme
    assert f"\n    {address}\n" in readme
    assert f"\n    python -m websockets {address}\n" in readme
    assert "change use_ui=False to use_ui=True in Coder.py" in readme
    assert (tmp_path / "Coder.py").read_text(encoding="utf-8").count("use_ui=False") == 1
    assert "Docker" not in readme


@pytest.mark.parametrize("port, options, may_change", [
    (8765, {}, True), (9001, {}, False),  # a port of the user stays
    (8765, {"web_app_port": 8766}, True), (8765, {"web_app_port": 8765}, False),  # where the web app looks for it
])
def test_the_readme_says_when_the_address_can_be_another_one(tmp_path, port, options, may_change):
    config_yaml = f"platforms:\n  websocket:\n    port: {port}\n"
    readme = _readme(_agent(), tmp_path, WITHOUT_PAGE, config_yaml=config_yaml, **options)
    note = ("\n\nWhen another program has this port already, the agent takes a free one for that run, and\n"
            "the terminal shows its address.\n\n")
    assert (f"ws://localhost:{port}{note}" in readme) == ("another program" in readme) == may_change


FIRST_START = "The first start on a computer needs internet: the classical intent classifier"


def _with_classical_ic(of_a_state):
    agent = _agent()
    if of_a_state:
        agent.states[0].ic_config = SimpleIntentClassifierConfiguration()
    else:
        agent.default_ic_config = SimpleIntentClassifierConfiguration()
    return agent


def _without_llm(intents=True):
    agent = Agent("Coder")
    waiting = agent.new_state("waiting", initial=True)
    if intents:
        waiting.when_intent_matched(agent.new_intent("hello", ["hi"])).go_to(waiting)
    else:
        waiting.when_no_intent_matched().go_to(waiting)
    return agent


@pytest.mark.parametrize("make, config, classical", [
    (_without_llm, None, True),
    (_agent, {"intentRecognitionTechnology": "classical"}, True),
    (lambda: _with_classical_ic(of_a_state=False), None, True),
    (lambda: _with_classical_ic(of_a_state=True), None, True),
    (_agent, None, False),  # its LLM reads the intents
    (lambda: _without_llm(intents=False), None, False),  # the classifier has nothing to learn, and nothing is downloaded
])
def test_an_agent_with_the_classical_classifier_says_that_its_first_start_needs_internet(
        tmp_path, make, config, classical):
    """It stops there without the tokenizer of NLTK."""
    readme = _readme(make(), tmp_path, config)
    assert (FIRST_START in readme) == ("internet" in readme) == classical
    if classical:
        assert readme.index(FIRST_START) < readme.index("To start the agent, run:")


@pytest.mark.parametrize("host, address", [("::1", "ws://[::1]:9003"), ("fe80::1", "ws://[fe80::1]:9003"),
                                           ("::", "ws://localhost:9003")])
def test_the_address_of_an_ipv6_host_has_brackets(tmp_path, host, address):
    config_yaml = f"platforms:\n  websocket:\n    host: '{host}'\n    port: 9003\n"
    readme = _readme(_agent(), tmp_path, WITHOUT_PAGE, config_yaml=config_yaml)
    assert f"\n    {address}\n" in readme
    command = re.search(r"\n    python -m websockets (.+)\n", readme)[1]
    for shell in filter(None, map(shutil.which, ("sh", "zsh"))):  # zsh takes [::1] for a pattern
        done = subprocess.run([shell, "-c", f"echo {command}"], capture_output=True, text=True, check=False)
        assert (done.stdout, done.stderr) == (f"{address}\n", "")


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no file with such a name")
@pytest.mark.parametrize("name", ["Coder", "it's_ok", 'a_"b"_c', """it's_"so"_$HOME""", "`date`", "50%_\\_off!"])
def test_the_start_command_names_the_file_of_the_agent(tmp_path, name):
    """A shell read a_"b"_c.py as another file."""
    agent = _agent()
    agent.name = name
    command = re.search(r"To start the agent, run:\n    python (.+)\n", _readme(agent, tmp_path, WITHOUT_PAGE))[1]
    for shell in filter(None, map(shutil.which, ("sh", "zsh"))):
        assert subprocess.run([shell, "-c", f"ls {command}"], cwd=tmp_path, capture_output=True, text=True,
                              check=True).stdout == f"{name}.py\n"


@pytest.mark.parametrize("options", [{}, {"web_app_port": 8766}])
@pytest.mark.parametrize("name, on_windows", [("Coder", False), ("it's_ok", False), ("Help_me!", True), ("a$b", True),
                                              ('a_"b"_!', False)])  # no file has such a name there
def test_the_windows_command_prompt_gets_double_quotes(tmp_path, name, on_windows, options):
    """It reads the single quotes that ! and $ need elsewhere as a part of the name."""
    agent = _agent()
    agent.name = name
    readme = _readme(agent, tmp_path, WITHOUT_PAGE, **options)
    hint = f'\nIn the Windows Command Prompt, write the name of the file as "{name}.py".\n'
    assert (hint in readme) == ("Windows" in readme) == on_windows
    assert (f"'{name}.py'\n" in readme) == ("!" in name or "$" in name)


@pytest.mark.parametrize("config, platform", [
    (None, None), (None, WebSocketPlatform), (None, TelegramPlatform), ({"agentPlatform": "telegram"}, None),
    ({"agentPlatform": "streamlit"}, None), ({**WITHOUT_PAGE, "agentPlatformUseStreamlit": True}, None),
])
def test_the_readme_of_any_other_agent_stays_as_it_is(tmp_path, config, platform):
    agent = _agent()
    if platform:
        agent.platforms.append(platform())
    readme = _readme(agent, tmp_path, config)
    assert "\n    python Coder.py\n\nIn case your agent uses an LLM" in readme
    assert "chat page" not in readme and ONLY_AGENTS not in readme
    on_telegram = platform is TelegramPlatform or (config or {}).get("agentPlatform") == "telegram"
    assert ("This agent is on Telegram. Before you start it" in readme.split("To start the agent")[0]) == on_telegram
    assert ("in config.yaml, under platforms, telegram, as token.\n" in readme) == on_telegram


def test_a_reply_about_telegram_does_not_put_an_agent_there(tmp_path):
    """It was looked for in the generated code, which holds the texts of the agent too."""
    agent = _agent()
    agent.states[0].set_body(Body("greet_body", actions=[AgentReply("Write agent.use_telegram_platform() for that.")]))
    readme = _readme(agent, tmp_path, WITHOUT_PAGE)
    assert "agent.use_telegram_platform()" in (tmp_path / "Coder.py").read_text(encoding="utf-8")
    assert "on Telegram" not in readme


def test_an_agent_that_waits_for_other_agents_says_so(tmp_path):
    assert f"{ONLY_AGENTS} (Reviewer)" in _readme(_agent(), tmp_path, WITHOUT_PAGE)


def _with_a_person(agent):
    agent._a2a["outbound"].append({"peer": "Maintainer", "ref": "", "state": "fix"})


def _with_a_message_of_anybody(agent):
    agent.states[1].when_event(ReceiveTextEvent()).go_to(agent.states[0])


def _with_a_global_state(agent):
    agent.new_state("help").set_global(agent.new_intent("help", ["Help"]))


@pytest.mark.parametrize("change", [
    _with_a_person, _with_a_message_of_anybody, _with_a_global_state, lambda agent: delattr(agent, "_a2a"),
])
def test_an_agent_that_people_write_to_does_not(tmp_path, change):
    agent = _agent()
    change(agent)
    readme = _readme(agent, tmp_path, WITHOUT_PAGE)
    assert "This agent has no chat page." in readme and ONLY_AGENTS not in readme


@pytest.mark.parametrize("change", [None, _with_a_person, _with_a_message_of_anybody, lambda agent: delattr(agent, "_a2a")])
def test_a_personalized_variant_can_talk_to_people(tmp_path, change):
    variant = _agent()
    if change:
        change(variant)
    config = {**WITHOUT_PAGE, "personalizationMapping": [{"name": "Teen", "user_profile": {}, "agent_model": variant}]}
    assert (f"{ONLY_AGENTS} (Reviewer)" in _readme(_agent(), tmp_path, config)) == (change is None)


@pytest.mark.parametrize("a2a_server", [True, False])
def test_a_worker_of_docker_compose_only_talks_to_other_agents(tmp_path, a2a_server):
    """It has no WebSocket either: ``platform = None``."""
    agent = _agent()
    agent._human_facing = False
    if not a2a_server:
        agent._a2a["inbound"] = []
    descriptor = _a2a_descriptor_from_tags(agent, {"coder", "reviewer"}, self_service="coder")
    assert descriptor["a2a_server"] == a2a_server
    readme = _readme(agent, tmp_path, WITHOUT_PAGE, a2a_descriptor=descriptor, deployment_component_metadata=True,
                     config_yaml="platforms:\n  a2a:\n    port: 8100\n")
    assert f"This agent has no chat page: it {ONLY_AGENTS}.\n" in readme
    assert ("/a2a on port 8100" in readme) == a2a_server
    assert "ws://" not in readme and "use_ui" not in readme


def test_an_agent_of_docker_compose_names_the_published_port(tmp_path):
    readme = _readme(_agent(), tmp_path, WITHOUT_PAGE, deployment_component_metadata=True, bind_host="0.0.0.0")
    assert "\n    ws://localhost:8765\n" in readme
    assert "the address has the port that docker-compose.yml\npublishes for it" in readme


def _diagram(tag="a2a:in;peer=Reviewer;ref=id-of-the-reviewer;flow=f1"):
    """The coder as the editor sends it. The tags are in the diagram; the converter alone leaves them out."""
    def node(name, kind="AgentState"):
        return {"id": name, "type": kind, "position": {"x": 0, "y": 0}, "data": {"name": name}}

    def edge(source, target, kind="AgentStateTransition", **data):
        return {"id": f"{source}-{target}", "type": kind, "source": source, "target": target, "data": data}

    return {
        "version": "4.0.0", "type": "AgentDiagram", "nodes": [node("start", "StateInitialNode"), node("greet"), node("fix")],
        "edges": [
            edge("start", "greet", "AgentStateTransitionInit"),
            edge("greet", "fix", name=tag, transitionType="predefined",
                 predefined={"predefinedType": "when_intent_matched", "intentName": "recv_Reviewer_fix"}),
        ],
        "components": {"i": {"id": "i", "type": "AgentIntent", "name": "recv_Reviewer_fix", "bodies": []}},
    }


PROFILE = {"version": "4.0.0", "type": "UserDiagram", "nodes": [], "edges": []}


@pytest.mark.parametrize("config, folders", [
    ({}, [""]),
    ({"baseModel": _diagram(), "variations": [{"name": "Short", "model": _diagram(), "config": WITHOUT_PAGE}]},
     ["", "Short/"]),
    ({"languages": {"source": "english", "target": ["french"]}}, ["default/", "french/"]),
    ({"configurations": [{"name": "Short", "configuration": WITHOUT_PAGE}]}, ["Short/"]),  # the first has a chat page
    ({"personalizationMapping": [{"name": "Teen", "user_profile": PROFILE, "agent_model": _diagram()}]}, [""]),
])
def test_each_download_of_the_editor_knows_the_other_agents(config, folders):
    output = asyncio.run(generate_agent_output(
        {"title": "Coder", "model": _diagram(), "config": {**WITHOUT_PAGE, **config}}))
    with zipfile.ZipFile(output.content) as archive:
        for folder in folders:
            assert f"{ONLY_AGENTS} (Reviewer)" in archive.read(f"{folder}readme.txt").decode("utf-8")


def test_a_personalized_download_whose_variant_talks_to_people_does_not_say_so():
    mapping = [{"name": "Teen", "user_profile": PROFILE, "agent_model": _diagram(tag="")}]
    output = asyncio.run(generate_agent_output(
        {"title": "Coder", "model": _diagram(), "config": {**WITHOUT_PAGE, "personalizationMapping": mapping}}))
    with zipfile.ZipFile(output.content) as archive:
        assert ONLY_AGENTS not in archive.read("readme.txt").decode("utf-8")
