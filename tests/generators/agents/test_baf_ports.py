"""Generated agents run next to each other: one that finds the ports of every new agent taken gets free ones.

The function that does it is run from the generated file on real ports, with a stand-in for BAF.
"""
import ast
import logging
import socket
import symtable
import sys
import threading
from types import SimpleNamespace

import pytest

from besser.BUML.metamodel.state_machine.agent import Agent, AgentReply, ReceiveTextEvent, TelegramPlatform
from besser.BUML.metamodel.state_machine.state_machine import Body
from besser.generators.agents.baf_generator import BAFGenerator, GenerationMode
from besser.generators.docker_compose.docker_compose_generator import _a2a_descriptor_from_tags

FUNCTION = "_give_free_ports"


def _agent():
    agent = Agent("Helper")
    waiting, answering = agent.new_state("waiting", initial=True), agent.new_state("answering")
    answering.set_body(Body("answer", actions=[AgentReply("Hi")]))
    waiting.when_event(ReceiveTextEvent()).go_to(answering)
    answering.go_to(waiting)
    return agent


def _generate(agent, folder, **options):
    BAFGenerator(agent, output_dir=str(folder), generation_mode=GenerationMode.CODE_ONLY, **options).generate()
    return (folder / f"{agent.name}.py").read_text(encoding="utf-8")


def _listen(port=0, host="localhost"):
    return socket.create_server((host, port))


def _is_free(port):
    try:
        _listen(port).close()
    except OSError:
        return False
    return True


@pytest.fixture
def new_agent(tmp_path, monkeypatch):
    """An agent that is about to open its ports. ``usual``, the ports that every agent has at first, are two that are
    free here, and ``websocket`` and ``page`` are what its config.yaml has instead."""
    code = ast.parse(_generate(_agent(), tmp_path))
    part = [node for node in code.body if getattr(node, "name", "") == FUNCTION]
    probes = [_listen(), _listen()]
    usual = [probe.getsockname()[1] for probe in probes]
    for probe in probes:
        probe.close()
    names = SimpleNamespace(
        WEBSOCKET_HOST=SimpleNamespace(name="platforms.websocket.host", default_value="localhost"),
        WEBSOCKET_PORT=SimpleNamespace(name="platforms.websocket.port", default_value=usual[0]),
        STREAMLIT_HOST=SimpleNamespace(name="platforms.websocket.streamlit.host", default_value="localhost"),
        STREAMLIT_PORT=SimpleNamespace(name="platforms.websocket.streamlit.port", default_value=usual[1]))
    monkeypatch.setitem(sys.modules, "baf", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "baf.platforms", SimpleNamespace(websocket=names))
    monkeypatch.setitem(sys.modules, "tornado", None)  # Streamlit's, and no requirement of an agent
    opened = []

    def make(websocket=None, page=None, use_ui=True):
        config = {names.WEBSOCKET_PORT.name: websocket, names.STREAMLIT_PORT.name: page}

        def get_property(prop):
            value = config.get(prop.name)
            return prop.default_value if value is None else value

        agent = SimpleNamespace(get_property=get_property,
                                set_property=lambda prop, value: config.update({prop.name: value}))
        platform = SimpleNamespace(
            _use_ui=use_ui, initialize=lambda: opened.append(_listen(get_property(names.WEBSOCKET_PORT))))
        module = {"agent": agent, "__name__": "generated"}
        exec(compile(ast.Module(part, []), "generated", "exec"), module)
        module[FUNCTION](platform)
        return SimpleNamespace(
            start=platform.initialize, websocket=lambda: get_property(names.WEBSOCKET_PORT),
            page=lambda: get_property(names.STREAMLIT_PORT))

    yield SimpleNamespace(make=make, usual=usual, opened=opened)
    for server in opened:
        server.close()


def test_an_agent_alone_has_the_usual_ports(new_agent, caplog):
    agent = new_agent.make()
    agent.start()
    assert [agent.websocket(), agent.page()] == new_agent.usual
    assert not caplog.messages


@pytest.mark.parametrize("host", ["localhost", ""])  # "": every interface, like an agent of a web app
def test_next_to_another_agent_both_ports_are_free_ones(new_agent, caplog, host):
    """The second agent stopped with 'Address already in use'. On macOS it took the messages of a web app's agent."""
    websocket, page = new_agent.usual
    with _listen(websocket, host):
        agent = new_agent.make()
        with caplog.at_level(logging.WARNING):
            agent.start()
        assert agent.websocket() not in new_agent.usual and agent.page() not in new_agent.usual
        assert new_agent.opened[0].getsockname()[1] == agent.websocket() != agent.page()
        assert _is_free(agent.page())  # Streamlit opens it a moment later
    assert caplog.messages == [
        "This agent runs next to another program: for this run, "
        f"platforms.websocket.port is {agent.websocket()} instead of {websocket}.",
        "This agent runs next to another program: for this run, "
        f"platforms.websocket.streamlit.port is {agent.page()} instead of {page}."]


@pytest.mark.parametrize("family, address", [(socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")])
def test_only_the_port_of_the_page_is_taken(new_agent, caplog, family, address):
    """Streamlit opens it on both addresses of localhost, and a Node server for instance may have one of them."""
    websocket, page = new_agent.usual
    try:
        other = socket.create_server((address, page), family=family)
    except OSError:
        pytest.skip(f"this computer has no {address}")
    with other:
        agent = new_agent.make()
        agent.start()
    assert agent.websocket() == websocket and agent.page() != page
    assert len(caplog.messages) == 1


def test_a_port_of_the_user_stays(new_agent):
    """Something else may look for the agent there, so it stops as it did, and says why."""
    with _listen() as other, _listen() as other_page:
        port, page = other.getsockname()[1], other_page.getsockname()[1]
        agent = new_agent.make(websocket=port, page=page)
        with pytest.raises(OSError, match="in use"):
            agent.start()
        assert (agent.websocket(), agent.page()) == (port, page)
        # The page keeps its port too when only the WebSocket has the usual one.
        with _listen(new_agent.usual[0]):
            agent = new_agent.make(page=page)
            agent.start()
        assert agent.websocket() != new_agent.usual[0] and agent.page() == page


def test_an_agent_without_a_page_says_nothing_about_one(new_agent, caplog):
    with _listen(new_agent.usual[0]):
        agent = new_agent.make(use_ui=False)
        agent.start()
    assert agent.page() == new_agent.usual[1]
    assert len(caplog.messages) == 1 and "streamlit" not in caplog.text


def test_agents_that_start_at_the_same_moment_have_different_ports(new_agent):
    agents = [new_agent.make() for _ in range(4)]
    together = threading.Barrier(len(agents))

    def start(agent):
        together.wait()
        agent.start()

    threads = [threading.Thread(target=start, args=(agent,)) for agent in agents]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    assert len(new_agent.opened) == len(agents)
    assert len({agent.websocket() for agent in agents}) == len({agent.page() for agent in agents}) == len(agents)


def test_only_the_start_with_python_changes_ports(tmp_path):
    """A web app looks for its agents at ports of its own, and starts them without the ``__main__`` part."""
    last = ast.parse(_generate(_agent(), tmp_path)).body[-1]
    assert isinstance(last, ast.If) and ast.unparse(last.test) == "__name__ == '__main__'"
    assert [ast.unparse(line) for line in last.body] == [f"{FUNCTION}(agent._platforms[0])", "agent.run()"]


@pytest.mark.parametrize("kind", ["telegram config", "telegram model", "a2a"])
def test_an_agent_without_a_websocket_has_none_of_it(tmp_path, kind):
    """The other agents know the port of one that only talks to them (A2A): it must not change."""
    agent, options = _agent(), {}
    if kind == "telegram config":
        options["config"] = {"agentPlatform": "telegram"}
    elif kind == "telegram model":
        agent.platforms.append(TelegramPlatform())
    else:
        agent._human_facing = False
        agent._a2a = {"inbound": [{"peer": "Boss", "ref": "id-of-the-boss", "source_state": "waiting",
                                   "target_state": "answering", "intent": "recv_Boss"}], "outbound": []}
        options["a2a_descriptor"] = _a2a_descriptor_from_tags(agent, {"helper", "boss"}, self_service="helper")
        assert options["a2a_descriptor"]["a2a_server"]
    code = _generate(agent, tmp_path, **options)
    assert FUNCTION not in code and code.rstrip().endswith("agent.run()")


@pytest.mark.parametrize("new", [Agent.new_state, Agent.new_intent])
def test_the_function_shares_no_name_with_the_states_and_intents(tmp_path, new):
    """They are variables of the same file: with a state ``socket``, ``socket()`` there would call the state."""
    code = _generate(_agent(), tmp_path / "plain")
    pending = [table for table in symtable.symtable(code, "generated", "exec").get_children()
               if table.get_name() == FUNCTION]
    from_module, written = set(), set()
    while pending:
        table = pending.pop()
        pending += table.get_children()
        written |= set(table.get_identifiers())
        from_module |= {symbol.get_name() for symbol in table.get_symbols() if symbol.is_global()}
    assert from_module == {"agent", "__name__"}
    agent = _agent()
    for name in sorted(name for name in written - from_module if name.isidentifier() and not name.startswith("_")):
        new(agent, name)
    assert FUNCTION in _generate(agent, tmp_path / "named")
