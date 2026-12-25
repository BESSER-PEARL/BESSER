"""BAFGenerator output for agent-testing features.

Covers session-variable interpolation, ``store_in_session`` / ``send_reply``,
custom input prompts, GUI replies (``guis/`` package), GUI and form-submit
transitions, the ``use_ui`` flag under ``test_mode`` and workspace folders.
Every test also checks that each generated ``.py`` file compiles.
"""

import ast
import copy
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import besser.generators.agents
from besser.BUML.metamodel.gui import GUIModel, Module, Screen, Text
from besser.BUML.metamodel.state_machine.agent import (
    Agent, AgentReply, GUIEvent, GUIReplyAction, LLMReply, TelegramPlatform, WebSocketPlatform, WebSocketReplyMarkdown,
)
from besser.BUML.metamodel.state_machine.state_machine import Body
from besser.generators.agents.baf_generator import (
    BAFGenerator, GenerationMode, collect_gui_modules, extract_braced_vars, workspace_rel_dir,
)


def _generate(agent: Agent, output_dir, test_mode: bool = False, config: dict = None) -> str:
    """Generate ``agent`` into ``output_dir``, compile every emitted .py file and return the agent source."""
    BAFGenerator(
        model=agent,
        output_dir=str(output_dir),
        config=config,
        generation_mode=GenerationMode.CODE_ONLY,
        test_mode=test_mode,
    ).generate()
    for root, _dirs, files in os.walk(str(output_dir)):
        for file_name in files:
            if file_name.endswith(".py"):
                path = os.path.join(root, file_name)
                with open(path, encoding="utf-8") as f:
                    compile(f.read(), path, "exec")
    with open(os.path.join(str(output_dir), f"{agent.name}.py"), encoding="utf-8") as f:
        return f.read()


def _function_source(code: str, name: str) -> str:
    """Return the source of the top-level function ``name`` in ``code``."""
    for node in ast.parse(code).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(code, node)
    raise AssertionError(f"function {name!r} not found in generated code")


def _agent_with_body(actions, fallback_actions=None) -> Agent:
    agent = Agent("feature_agent")
    agent.platforms.append(WebSocketPlatform())
    agent.new_llm(name="gpt-4o", provider="openai", parameters={})
    initial = agent.new_state(name="initial", initial=True)
    done = agent.new_state(name="done")
    initial.set_body(Body("initial_body", actions=actions))
    if fallback_actions is not None:
        initial.set_fallback_body(Body("initial_fallback", actions=fallback_actions))
    initial.go_to(done)
    return agent


def _gui_model(name: str = "order_gui") -> GUIModel:
    text = Text(name="title", content="Place your order")
    screen = Screen(name="order_screen", description="", view_elements={text}, is_main_page=True)
    module = Module(name="order_module", screens={screen})
    return GUIModel(name=name, package="", versionCode="1", versionName="1.0", description="",
                    modules={module})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def test_extract_braced_vars_is_unique_and_ordered():
    assert extract_braced_vars("{b} and {a} and {b} {not-a-var}") == ["b", "a"]
    assert extract_braced_vars(None) == []


def test_workspace_rel_dir():
    assert workspace_rel_dir("/tmp/sandbox", "Sandbox") == "tmp/sandbox"
    assert workspace_rel_dir("C:\\data\\ws", "ws") == "data/ws"
    assert workspace_rel_dir("   ", "My Space") == "my_space"
    with pytest.raises(ValueError, match="Workspace 'evil'"):
        workspace_rel_dir("../outside", "evil")


# ---------------------------------------------------------------------------
# Session variables, store_in_session, send_reply, custom input prompt
# ---------------------------------------------------------------------------

def test_session_var_interpolation_in_body_and_fallback(tmp_path):
    message = "Hi {name}, you said {user_message}"
    agent = _agent_with_body(
        [AgentReply(message, use_session_vars=True)],
        fallback_actions=[WebSocketReplyMarkdown("**{name}**", use_session_vars=True)],
    )
    code = _generate(agent, tmp_path)

    body = _function_source(code, "initial_body")
    assert "reply_text = 'Hi {name}, you said {user_message}'" in body
    assert "reply_text = reply_text.replace('{name}', str(session.get('name') or ''))" in body
    assert "reply_text = reply_text.replace('{user_message}', str(session.event.message or ''))" in body
    assert "session.get('user_message')" not in body
    assert "session.reply(reply_text)" in body

    fallback = _function_source(code, "initial_fallback")
    assert "_ws_msg = _ws_msg.replace('{name}', str(session.get('name') or ''))" in fallback
    assert "platform.reply_markdown(session, _ws_msg)" in fallback


def test_message_without_session_vars_is_a_literal(tmp_path):
    code = _generate(_agent_with_body([AgentReply("Hi {name}")]), tmp_path)
    body = _function_source(code, "initial_body")
    assert "reply_text = 'Hi {name}'" in body
    assert ".replace(" not in body


def test_store_in_session_and_send_reply_false(tmp_path):
    agent = _agent_with_body([
        LLMReply(prompt="Summarize", store_in_session="summary", send_reply=False),
        LLMReply(prompt="Answer", store_in_session="answer"),
    ])
    body = _function_source(_generate(agent, tmp_path), "initial_body")
    silent, sent = body.split("# Action 2")
    assert 'session.set("summary", message)' in silent
    assert "session.reply(message)" not in silent
    assert 'session.set("answer", message)' in sent
    assert "session.reply(message)" in sent


def test_custom_input_prompt_with_session_vars(tmp_path):
    agent = _agent_with_body([
        LLMReply(prompt="Tone: {tone}", llm_name="gpt-4o", input_prompt_mode="custom",
                 custom_input_prompt="Question about {topic}: {user_message}",
                 custom_input_prompt_use_session_vars=True, system_prompt_use_session_vars=True),
    ])
    body = _function_source(_generate(agent, tmp_path), "initial_body")
    assert "_llm_input = 'Question about {topic}: {user_message}'" in body
    assert "_llm_input = _llm_input.replace('{topic}', str(session.get('topic') or ''))" in body
    assert "_llm_sys = _llm_sys.replace('{tone}', str(session.get('tone') or ''))" in body
    assert "message = gpt_4o.predict(message=_llm_input, session=session, system_message=_llm_sys)" in body


def test_custom_input_prompt_without_session_vars_is_not_interpolated(tmp_path):
    agent = _agent_with_body([
        LLMReply(input_prompt_mode="custom", custom_input_prompt="Literal {topic}"),
    ])
    body = _function_source(_generate(agent, tmp_path), "initial_body")
    assert "_llm_input = 'Literal {topic}'" in body
    assert "_llm_input.replace(" not in body
    assert "message = default_llm.predict(message=_llm_input, session=session)" in body


# ---------------------------------------------------------------------------
# GUI replies
# ---------------------------------------------------------------------------

def test_gui_reply_generates_guis_package(tmp_path):
    agent = _agent_with_body(
        [GUIReplyAction(gui_id="order-form", width="80%", is_form=True)],
        fallback_actions=[GUIReplyAction(gui_id="order-form")],
    )
    agent.add_gui_model("order-form", _gui_model())
    code = _generate(agent, tmp_path)

    assert code.count("from guis.order_form import gui as order_form") == 1
    assert "platform.reply_gui(session, order_form)" in _function_source(code, "initial_body")
    assert "platform.reply_gui(session, order_form)" in _function_source(code, "initial_fallback")

    guis_dir = tmp_path / "guis"
    assert sorted(os.listdir(guis_dir)) == ["__init__.py", "order_form.py"]
    gui_code = (guis_dir / "order_form.py").read_text(encoding="utf-8")
    assert "gui_model = GUIModel(" in gui_code
    assert 'name="order_gui"' in gui_code
    assert "from baf.core.gui.agent_gui import AgentGUI" in gui_code
    assert 'gui_id="order-form",' in gui_code
    assert "persist=True," in gui_code
    assert 'width="80%",' in gui_code


def test_gui_reply_without_registered_gui_model_raises(tmp_path):
    agent = _agent_with_body([GUIReplyAction(gui_id="missing")])
    with pytest.raises(ValueError, match="'missing'"):
        _generate(agent, tmp_path)


def test_gui_ids_with_same_module_name_raise():
    agent = _agent_with_body([GUIReplyAction(gui_id="order-form"), GUIReplyAction(gui_id="order form")])
    with pytest.raises(ValueError, match="guis/order_form.py"):
        collect_gui_modules(agent)


def test_no_gui_reply_generates_no_guis_package(tmp_path):
    code = _generate(_agent_with_body([AgentReply("hello")]), tmp_path)
    assert "GUI IMPORTS" not in code
    assert not (tmp_path / "guis").exists()


# ---------------------------------------------------------------------------
# Transitions
# ---------------------------------------------------------------------------

def test_gui_event_and_form_submit_transitions(tmp_path):
    agent = Agent("gui_flow")
    agent.platforms.append(WebSocketPlatform())
    ask = agent.new_state(name="ask", initial=True)
    clicked = agent.new_state(name="clicked")
    submitted = agent.new_state(name="submitted")
    ask.set_body(Body("ask_body", actions=[GUIReplyAction(gui_id="order-form", is_form=True)]))
    agent.add_gui_model("order-form", _gui_model())
    ask.when_event(GUIEvent(message_id="order-form")).go_to(clicked)
    ask.when_form_submitted(form_id="order-form").go_to(submitted)
    clicked.when_form_submitted().go_to(submitted)
    code = _generate(agent, tmp_path)
    assert 'ask.when_event(GUIEvent(message_id="order-form")).go_to(clicked)' in code
    assert 'ask.when_form_submitted(form_id="order-form").go_to(submitted)' in code
    assert "clicked.when_form_submitted().go_to(submitted)" in code


def test_file_types_are_emitted_as_python_literals(tmp_path):
    agent = _agent_with_body([AgentReply("send a file")])
    initial = agent.states[0]
    initial.when_file_received(["pdf", "it's"]).go_to(agent.states[1])
    code = _generate(agent, tmp_path)
    call = next(line for line in code.splitlines() if line.startswith("initial.when_file_received("))
    types_literal = call[len("initial.when_file_received("):call.index(").go_to(done)")]
    assert ast.literal_eval(types_literal) == ["pdf", "it's"]


# ---------------------------------------------------------------------------
# use_ui and test_mode
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("test_mode, expected", [(False, "True"), (True, "False")])
def test_websocket_platform_use_ui_follows_test_mode(tmp_path, test_mode, expected):
    code = _generate(_agent_with_body([AgentReply("hi")]), tmp_path, test_mode=test_mode)
    platform_lines = [line for line in code.splitlines() if "use_websocket_platform(" in line]
    assert platform_lines
    assert all(line == f"platform = agent.use_websocket_platform(use_ui={expected})" for line in platform_lines)


@pytest.mark.parametrize("test_mode, expected", [(False, "True"), (True, "False")])
def test_streamlit_platform_use_ui_follows_test_mode(tmp_path, test_mode, expected):
    agent = Agent("streamlit_agent")
    agent.new_state(name="initial", initial=True).set_body(Body("initial_body", actions=[AgentReply("hi")]))
    code = _generate(agent, tmp_path, test_mode=test_mode, config={"agentPlatform": "streamlit"})
    assert f"platform = agent.use_websocket_platform(use_ui={expected})" in code
    assert f"use_ui={'False' if expected == 'True' else 'True'}" not in code



@pytest.mark.parametrize("platform, asks_nothing", [("websocket", True), ("streamlit", True), (None, True), ("telegram", False)])
def test_the_chat_page_does_not_wait_for_an_email_address(tmp_path, platform, asks_nothing):
    """Streamlit asks for one in the terminal, once per computer; a value the user gave the variable stays."""
    agent = _agent_with_body([AgentReply("hi")])
    code = _generate(agent, tmp_path / "agent", config={"agentPlatform": platform} if platform else None)
    setting = "os.environ.setdefault('STREAMLIT_SERVER_SHOW_EMAIL_PROMPT', 'false')\n"
    assert code.count(setting) == int(asks_nothing)
    assert not asks_nothing or code.index(setting) < code.index("platform = agent.use_websocket_platform(")
    assert setting not in _generate(agent, tmp_path / "test_mode", test_mode=True), "a test session has no chat page"


@pytest.mark.parametrize("config", [None, {"agentPlatform": "websocket"}, {"agentPlatform": "streamlit"}])
def test_platform_is_created_once(tmp_path, config):
    agent = _agent_with_body([AgentReply("hi")])
    agent.platforms.append(TelegramPlatform())
    code = _generate(agent, tmp_path, config=config)
    platform_calls = [line for line in code.splitlines()
                      if "agent.use_websocket_platform(" in line or "agent.use_telegram_platform(" in line]
    assert len(platform_calls) == 1, platform_calls
    assert platform_calls[0].startswith("platform = agent.use_websocket_platform(")


def test_baf_generator_imports_first_in_a_fresh_interpreter():
    """Importing the generator first must not hit the web editor backend import cycle."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(sys.modules["besser"].__file__)))
    env = dict(os.environ, PYTHONPATH=repo_root)
    for statement in ("from besser.generators.agents.baf_generator import BAFGenerator",
                      "from besser.generators.agents import BAFGenerator"):
        result = subprocess.run([sys.executable, "-c", statement], capture_output=True, text=True, env=env,
                                cwd=repo_root, timeout=300)
        assert result.returncode == 0, result.stderr

def test_test_mode_creates_workspace_dirs_and_rejects_escaping_paths(tmp_path):
    agent = _agent_with_body([AgentReply("hi")])
    agent.new_workspace(name="docs", path="/srv/docs")
    agent.new_workspace(name="ScratchSpace", path="")
    _generate(agent, tmp_path / "ok", test_mode=True)
    assert (tmp_path / "ok" / "srv" / "docs").is_dir()
    assert (tmp_path / "ok" / "scratchspace").is_dir()

    _generate(agent, tmp_path / "no_test_mode")
    assert not (tmp_path / "no_test_mode" / "srv").exists()

    agent.new_workspace(name="evil", path="../../outside")
    with pytest.raises(ValueError, match="Workspace 'evil'"):
        _generate(agent, tmp_path / "bad", test_mode=True)


# ---------------------------------------------------------------------------
# CustomCodeAction body shared across states: 'session: Session' annotation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("annotation", ["Session", "'Session'", '"Session"'])
def test_shared_custom_code_body_resolves_regardless_of_session_quoting(tmp_path, annotation):
    """A Body shared by two states must still resolve on the second state.

    The template only emits the ``def`` once (keyed by body name) and aliases
    the body's own name to the user's function name so later states referring
    to the same body can still find a callable. That alias used to depend on
    a regex that only recognized an unquoted ``session: Session`` annotation,
    so a quoted one (or no annotation at all) silently dropped the alias and
    left the second state's ``set_body(...)`` call pointing at an undefined name.
    """
    from besser.BUML.metamodel.state_machine.state_machine import CustomCodeAction

    agent = Agent("shared_body_agent")
    agent.platforms.append(WebSocketPlatform())
    first = agent.new_state(name="first", initial=True)
    second = agent.new_state(name="second")
    shared_body = Body("shared_body", actions=[CustomCodeAction(source=f"""
def my_custom_body(session: {annotation}):
    session.reply('hi')
""")])
    first.set_body(shared_body)
    second.set_body(shared_body)
    first.go_to(second)

    code = _generate(agent, tmp_path)

    assert "def my_custom_body(" in code
    set_body_targets = [line.split(".set_body(", 1)[1].rstrip(")\n")
                         for line in code.splitlines() if ".set_body(" in line]
    assert len(set_body_targets) == 2
    for target in set_body_targets:
        assert target == "my_custom_body" or f"{target} = my_custom_body" in code, (
            f"'{target}' passed to set_body() is never defined in the generated code"
        )


@pytest.mark.parametrize("name, variable", [("qwen3:8b", "qwen3_8b"), ("openai/GPT-4o", "openai_gpt_4o")])
def test_a_reply_calls_its_llm_by_the_variable_that_holds_it(tmp_path, name, variable):
    """The definition used safe_var_name and the calls another rule: qwen3:8b.predict(...) is no Python."""
    from besser.BUML.metamodel.state_machine.agent import DBReply, LLMChatReply, LLMReply, WebCrawlLLMReply

    agent = Agent("namer")
    agent.new_llm(name, provider="ollama")
    agent.new_state("start", initial=True).set_body(Body("start_body", actions=[
        LLMReply(prompt="Be brief", llm_name=name), LLMChatReply(llm_name=name), DBReply(llm_name=name),
        WebCrawlLLMReply(initial_url="https://example.org", llm_name=name)]))
    BAFGenerator(agent, output_dir=str(tmp_path)).generate()
    code = (tmp_path / "namer.py").read_text(encoding="utf-8")

    compile(code, "namer.py", "exec")
    assert f"{variable} = LLMOllama(" in code
    assert f"{variable}.predict(" in code and f"_chat({variable}, session)" in code and f"llm={variable}" in code


@pytest.mark.parametrize("target, literal", [(18, "18"), (0.5, "0.5"), (True, "True"), ("it's", '"it\'s"'), ("18", "'18'")])
def test_a_variable_is_compared_with_a_value_of_its_own_type(tmp_path, target, literal):
    """BAF runs operator.ge(session value, target): a number written as text raised a TypeError."""
    import operator

    from besser.utilities.buml_code_builder.agent_model_builder import agent_model_to_code

    agent = Agent("comparer")
    start = agent.new_state("start", initial=True)
    start.when_variable_matches_operation("age", operator.ge, target).go_to(agent.new_state("adult"))
    BAFGenerator(agent, output_dir=str(tmp_path)).generate()
    code = (tmp_path / "comparer.py").read_text(encoding="utf-8")
    agent_model_to_code(agent, str(tmp_path / "model.py"))

    compile(code, "comparer.py", "exec")
    assert f"when_condition(_variable_matches('age', operator.ge, {literal}))" in code
    written = re.search(r"target=(.*)\n", (tmp_path / "model.py").read_text(encoding="utf-8")).group(1)
    assert ast.literal_eval(written) == target and type(ast.literal_eval(written)) is type(target)


def test_an_ordering_is_false_while_the_variable_is_not_set(tmp_path):
    """BAF passes None for an unset variable: None >= 18 raised, and BAF then checked no other transition of the
    state, so the agent answered nothing, not even its fallback."""
    import operator
    import re
    from types import SimpleNamespace

    agent = Agent("comparer")
    start = agent.new_state("start", initial=True)
    start.when_variable_matches_operation("age", operator.ge, 18).go_to(agent.new_state("adult"))
    start.when_variable_matches_operation("role", operator.ne, "guest").go_to(agent.new_state("member"))
    start.when_variable_matches_operation("role", operator.eq, "guest").go_to(agent.new_state("guest"))
    start.when_variable_matches_operation("role", operator.eq, None).go_to(agent.new_state("unknown"))
    BAFGenerator(agent, output_dir=str(tmp_path)).generate()
    code = (tmp_path / "comparer.py").read_text(encoding="utf-8")

    helper = re.search(r"def _variable_matches.*?return condition\n", code, re.S).group()
    module = {"Session": object}
    exec(helper, module)
    condition = module["_variable_matches"]("age", operator.ge, 18)
    assert [condition(SimpleNamespace(get=values.get)) for values in ({}, {"age": 17}, {"age": 18})] == [
        False, False, True]
    assert condition.__name__ == "age ge 18"  # what BAF logs, also when the comparison raises
    # The editor keeps every target as text, and an answer of the user is text too: 18 >= '18' raised, '9' >= '18' was true.
    for value, target, expected in [(18, "18", True), (9, "18", False), ("9", 18, False), ("9", "18", False),
                                    ("b", "a", True), ("soon", 18, False)]:
        assert module["_variable_matches"]("age", operator.ge, target)(SimpleNamespace(get={"age": value}.get)) is expected
    # == and != never raise: an unset variable equals no target, so != is true ("not signed in yet"). A comparison
    # with None asks whether it is set.
    assert "start.when_variable_matches_operation('role', operator.ne, 'guest').go_to(member)" in code
    assert "start.when_variable_matches_operation('role', operator.eq, 'guest').go_to(guest)" in code
    assert "start.when_variable_matches_operation('role', operator.eq, None).go_to(unknown)" in code


def test_a_new_agent_does_not_ask_for_a_database_that_is_not_there():
    """Every start logged that the host YOUR-DB-HOST has no address."""
    template = (Path(besser.generators.agents.__file__).parent / "templates" / "baf_config_template.py.j2").read_text()
    for database in ("monitoring", "streamlit"):
        assert f"  {database}:\n    enabled: False\n" in template


@pytest.mark.parametrize("enabled", [False, True])
def test_a_personalized_agent_asks_for_a_login_only_with_a_database_for_it(tmp_path, enabled):
    """BAF raises an error instead of opening the chat page when users log in and db.streamlit is off, its default."""
    agent = Agent("helper")
    agent.new_state("start", initial=True).set_body(Body("start_body", actions=[AgentReply("Good day")]))
    mapping = [{"name": "Young", "agent_model": copy.deepcopy(agent), "configuration": {}}]
    code = _generate(agent, tmp_path, config={"agentPlatform": "streamlit", "personalizationMapping": mapping})
    call = re.search(r"^platform = (agent\.use_websocket_platform\(.*\))$", code, re.M).group(1)
    config = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))
    assert config["db"]["streamlit"]["enabled"] is False

    asked = {}
    eval(call, {"agent": SimpleNamespace(config={"db.streamlit.enabled": enabled},
                                         use_websocket_platform=lambda **given: asked.update(given))})
    assert asked == {"use_ui": True, "authenticate_users": enabled}


def test_a_chat_reply_sends_the_message_and_the_conversation_without_a_monitoring_database(tmp_path):
    """BAF reads the conversation from that database only: without one, the LLM got no message of the user at all."""
    from types import SimpleNamespace

    from besser.BUML.metamodel.state_machine.agent import LLMChatReply

    agent = Agent("chatter")
    agent.new_llm("gpt-4o-mini", provider="openai")
    agent.new_state("start", initial=True).set_body(Body("start_body", actions=[LLMChatReply(prompt="Be kind")]))
    code = _generate(agent, tmp_path)
    assert "message = _chat(default_llm, session, 'Be kind')" in code

    asked, variables = [], {}
    llm = SimpleNamespace(num_previous_messages=1, chat=lambda **given: "from the database",
                          predict=lambda **given: asked.append(given) or f"answer {len(asked)}")
    database = SimpleNamespace(connected=False)
    module = {"Session": object, "agent": SimpleNamespace(_monitoring_db=database)}
    exec(re.search(r"def _chat\(.*?return message\n", code, re.S).group(), module)
    for text in ("Hello", "And now?"):
        session = SimpleNamespace(event=SimpleNamespace(message=text), get=variables.get, set=variables.__setitem__)
        module["_chat"](llm, session, "Be kind")

    assert [(given["message"], given["system_message"]) for given in asked] == [
        ("Hello", "Be kind"),
        ("And now?", "Be kind\n\nThe conversation so far:\nUser: Hello\nAssistant: answer 1")]
    # With the database and a number of messages set, BAF's own way.
    database.connected, llm.num_previous_messages = True, 5
    assert module["_chat"](llm, session) == "from the database"


def test_an_agent_with_a_speech_reply_has_a_voice(tmp_path):
    """Only the configuration of the output modality made one: the reply raised KeyError: 'en' and said nothing."""
    from besser.BUML.metamodel.state_machine.agent import WebSocketReplySpeech

    agent = Agent("speaker")
    state = agent.new_state("start", initial=True)
    assert "OpenAIText2Speech(agent" not in _generate(agent, tmp_path / "silent")
    state.set_fallback_body(Body("start_fallback", actions=[WebSocketReplySpeech("Hello")]))
    assert 'tts = OpenAIText2Speech(agent=agent, model_name="gpt-4o-mini-tts")' in _generate(agent, tmp_path / "speaks")


def test_a_rag_starts_without_documents_and_holds_each_once_after_two_starts(tmp_path, monkeypatch):
    """Chroma refuses an empty list, so a new agent stopped at its start; and each start added the PDFs again to the
    store kept from the last one, until copies of one text were all that was found."""
    import runpy

    from besser.BUML.metamodel.state_machine.agent import RAGReply, RAGTextSplitter, RAGVectorStore

    agent = Agent("reader")
    agent.new_llm("gpt-4o-mini", provider="openai")
    agent.new_rag(name="rules", vector_store=RAGVectorStore(embedding_provider="ollama"),
                  splitter=RAGTextSplitter(splitter_type="recursive_character", chunk_size=1000, chunk_overlap=100),
                  llm_name="gpt-4o-mini")
    agent.new_state("start", initial=True).set_body(Body("start_body", actions=[RAGReply("rules")]))
    _generate(agent, tmp_path)

    rag = pytest.importorskip("baf.nlp.rag.rag")
    pytest.importorskip("chromadb")
    from langchain_community.embeddings import OllamaEmbeddings
    from langchain_core.documents.base import Document

    monkeypatch.setattr(OllamaEmbeddings, "embed_documents", lambda self, texts: [[1.0, 0.0] for _ in texts])
    monkeypatch.setattr(rag, "PyPDFLoader", lambda path: type("Loader", (), {
        "load": lambda self: [Document(page_content="Ten cents a day.")]})())
    monkeypatch.chdir(tmp_path)

    def documents():
        return runpy.run_path(str(tmp_path / "reader.py"))["rules"].vector_store.get()["documents"]

    assert documents() == []
    (tmp_path / "rules" / "fines.pdf").write_bytes(b"%PDF-1.4")
    assert documents() == documents() == ["Ten cents a day."]


@pytest.mark.parametrize("options, reason", [
    ({"config": {"agentLanguage": "french"}}, "personalization calls an LLM"),
    ({"config_yaml": "nlp:\n  openai:\n    api_key: sk-mine\n"}, "a copy of the keys"),
])
def test_regenerate_refuses_an_agent_it_cannot_write_twice_or_record(tmp_path, options, reason):
    from besser.generators.regeneration import RegenerationError

    agent = Agent("plain")
    agent.new_state("start", initial=True)

    with pytest.raises(RegenerationError, match=reason):
        BAFGenerator(agent, output_dir=str(tmp_path / "out"), **options).regenerate()
    assert not (tmp_path / "out" / ".besser_generated.json").exists()


def _functions(code: str) -> dict:
    return {node.name: node for node in ast.walk(ast.parse(code)) if isinstance(node, ast.FunctionDef)}


@pytest.mark.parametrize("annotation", ["", ": Session", ": AgentSession", ": 'Session'"])
def test_a_body_function_has_the_signature_baf_compares(tmp_path, annotation):
    """BAF raises BodySignatureError at start for any annotation but Session: the starter agent did not run."""
    from besser.BUML.metamodel.state_machine.state_machine import CustomCodeAction

    agent = Agent("typed")
    start = agent.new_state("start", initial=True)
    start.set_body(Body("b", actions=[CustomCodeAction(source=f"def save(session{annotation}):\n    pass\n")]))
    start.set_fallback_body(Body("f", actions=[CustomCodeAction(source=f"def again(session{annotation}):\n    pass\n")]))
    BAFGenerator(agent, output_dir=str(tmp_path)).generate()
    functions = _functions((tmp_path / "typed.py").read_text(encoding="utf-8"))

    assert [ast.unparse(functions[name].args) for name in ("save", "again")] == ["session: Session"] * 2


@pytest.mark.parametrize("body_name", ["start_body", "save"])  # besser convert names both alike
def test_a_body_runs_its_replies_and_its_functions_in_order(tmp_path, body_name):
    """Only the function was generated: the replies beside it were lost."""
    from besser.BUML.metamodel.state_machine.agent import AgentReply
    from besser.BUML.metamodel.state_machine.state_machine import CustomCodeAction

    agent = Agent("mixed")
    agent.new_state("start", initial=True).set_body(Body(body_name, actions=[
        AgentReply("One"), CustomCodeAction(source="def save(session):\n    session.reply('Two')\n"), AgentReply("Three")]))
    BAFGenerator(agent, output_dir=str(tmp_path)).generate()
    code = (tmp_path / "mixed.py").read_text(encoding="utf-8")

    said = []
    target = code.split("start.set_body(", 1)[1].split(")", 1)[0]
    namespace = {"Session": object}
    exec(compile(ast.Module(list(_functions(code).values()), []), "mixed.py", "exec"), namespace)
    namespace[target](type("Session", (), {"reply": lambda self, text: said.append(text)})())
    assert said == ["One", "Two", "Three"]


def test_texts_with_line_breaks_give_python(tmp_path):
    """Prompts, queries and sentences were escaped for quotes only: a line break ended the string."""
    from besser.BUML.metamodel.state_machine.agent import (
        DBReply, LLMChatReply, LLMReply, RAGReply, RAGTextSplitter, RAGVectorStore, WebSocketReplyOptions,
    )

    text = "One\n'two' \\ {three}"
    agent = Agent("lines")
    agent.new_llm("gpt-4o-mini")
    agent.new_intent("ask", [text], description=text)
    agent.new_rag("docs", RAGVectorStore("openai"), RAGTextSplitter("recursive_character", 10, 1), "gpt-4o-mini", text)
    agent.new_state("start", initial=True).set_body(Body("b", actions=[
        LLMReply(prompt=text), LLMChatReply(prompt=text), RAGReply("docs", prompt=text),
        DBReply(db_query_mode="sql", db_sql_query=text), WebSocketReplyOptions([text], label=text)]))
    BAFGenerator(agent, output_dir=str(tmp_path)).generate()
    tree = ast.parse((tmp_path / "lines.py").read_text(encoding="utf-8"))

    assert [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)].count(text) == 9


def test_an_llm_or_rag_gets_a_variable_of_its_own(tmp_path):
    """One variable held the LLM, then the state of the same name: the reply asked the state."""
    from besser.BUML.metamodel.state_machine.agent import LLMReply, RAGReply, RAGTextSplitter, RAGVectorStore

    agent = Agent("shared")
    for name in ("hours", "gpt-4o", "gpt_4o", "gpt.4o"):
        agent.new_llm(name)
    agent.new_rag("hours", RAGVectorStore("openai"), RAGTextSplitter("recursive_character", 10, 1), "gpt-4o")
    agent.new_state("hours", initial=True).set_body(Body("b", actions=[
        *(LLMReply(llm_name=llm.name) for llm in agent.llms), RAGReply("hours")]))
    BAFGenerator(agent, output_dir=str(tmp_path)).generate()
    code = (tmp_path / "shared.py").read_text(encoding="utf-8")

    for variable in ("hours_llm", "gpt_4o", "gpt_4o_llm", "gpt_4o_llm_2"):
        assert code.count(f"\n{variable} = LLMOpenAI(") == 1 and f"{variable}.predict(" in code
    assert "\nhours_rag = RAG(" in code and "hours_rag.run(" in code and "\nhours = agent.new_state(" in code


@pytest.mark.parametrize("name, runs", [
    ("Session", False), ("operator", False), ("b", False), ("helper", False), ("message", True), ("reply_text", True),
])
def test_a_state_named_like_something_the_agent_uses_is_refused(tmp_path, name, runs):
    import operator

    from besser.BUML.metamodel.state_machine.state_machine import CustomCodeAction

    agent = Agent("named")
    start = agent.new_state("start", initial=True)
    start.set_body(Body("b", actions=[CustomCodeAction(
        source="def helper(session):\n    message = session.event\n    session.reply(message.text)\n")]))
    other = agent.new_state(name)
    other.when_variable_matches_operation("age", operator.ge, 18).go_to(start)
    generator = BAFGenerator(agent, output_dir=str(tmp_path / "out"))

    if runs:
        assert BAFGenerator.check_model(agent) == []
        generator.generate()
        return
    assert f"the state '{name}' has the name of something else" in BAFGenerator.check_model(agent)[0]
    with pytest.raises(ValueError, match="rename it"):
        generator.generate()


@pytest.mark.parametrize("used", ["error.args[0]", "error.name"])
def test_a_state_named_like_an_exception_variable_is_generated(tmp_path, used):
    from besser.BUML.metamodel.state_machine.state_machine import CustomCodeAction

    agent = Agent("named")
    start, error = agent.new_state("start", initial=True), agent.new_state("error")
    start.set_body(Body("b", actions=[CustomCodeAction(source=(
        "def check(session):\n    try:\n        int('x')\n    except ValueError as error:\n"
        "        session.reply(error.args[0])\n") if used != "error.name" else
        "def check(session):\n    session.reply(error.name)\n")]))
    start.when_no_intent_matched().go_to(error)
    error.when_no_intent_matched().go_to(start)
    assert BAFGenerator.check_model(agent) == []
    BAFGenerator(agent, output_dir=str(tmp_path)).generate()
    assert f"session.reply({used})" in (tmp_path / "named.py").read_text(encoding="utf-8")


# The body of a function of an agent with a state ``error``, and whether it runs: ``shout`` is no attribute of a state.
_BODIES_WITH_AN_ERROR = [
    ("error = Loud()\nerror.shout()", True),
    ("error: Loud = Loud()\nerror.shout()", True),
    ("[error, *_] = [Loud()]\nerror.shout()", True),
    ("try:\n    raise Loud()\nexcept Loud as error:\n    error.shout()", True),
    ("try:\n    raise ExceptionGroup('all', [Loud()])\nexcept* Loud as error:\n    error.exceptions[0].shout()", True),
    ("with Loud() as error:\n    error.shout()", True),
    ("for error in [Loud()]:\n    error.shout()", True),
    ("if error := Loud():\n    error.shout()", True),
    ("[error := Loud() for _ in 'a']\nerror.shout()", True),
    ("import math as error\nerror.floor(1.5)", True),
    ("from math import floor as error\nerror(1.5)", True),
    ("def error():\n    pass\nerror()", True),
    ("class error:\n    shout = 1\nerror.shout", True),
    ("match Loud():\n    case error:\n        error.shout()", True),
    ("match Loud():\n    case Loud() as error:\n        error.shout()", True),
    ("match [1, 2]:\n    case [1, *error]:\n        error.append(3)", True),
    ("match {'a': 1, 'b': 2}:\n    case {'a': 1, **error}:\n        error.items()", True),
    ("[error.shout() for error in [Loud()]]", True),
    ("{error.shout(): error.shout() for error in [Loud()] if error.shout() is None}", True),
    ("(lambda error: error.shout())(Loud())", True),
    ("def inner(*error, **other):\n    error.count(1)\ninner()", True),
    ("error = Loud()\ndef inner():\n    error.shout()\ninner()", True),
    ("error = None\ndef inner():\n    nonlocal error\n    error = Loud()\n    error.shout()\ninner()", True),
    ("class Inner:\n    error = Loud()\n    error.shout()", True),
    ("global error\nerror = Loud()\nerror.shout()", True),
    ("error.name", True),
    ("error.shout()", False),
    ("error()", False),
    ("global error\nerror.shout()", False),
    ("[error for error in [Loud()]]\nerror.shout()", False),
    ("[item for error in [Loud()] for item in 'a']\nerror.shout()", False),
    ("[error for error in error.shout()]", False),
    ("def inner(error):\n    error.shout()\ninner(Loud())\nerror.shout()", False),
    ("error = Loud()\ndef inner():\n    global error\n    error.shout()\ninner()", False),
    ("class Inner:\n    error = Loud()\n    def go(self):\n        error.shout()\nInner().go()", False),
    # An attribute the code gives the state itself, or one that every object has.
    ("error.visits = 1\nerror.visits += 1\nerror.visits", True),
    ("error.visits, error.last = 1, [2]\nerror.last.append(error.visits)", True),
    ("try:\n    error.visits += 1\nexcept AttributeError:\n    error.visits = 1", True),
    ("def count():\n    return error.visits\nerror.visits = 1\ncount()", True),
    ("error.__class__.__name__", True),
    ("error.visits += 1", False),
    ("error.visits: int\nerror.visits", False),
    ("error.visits = 1\nerror.shout()", False),
    ("def inner(error):\n    error.visits = 1\ninner(Loud())\nerror.visits", False),
    ("error._visits", False),
]
if sys.version_info >= (3, 12):
    _BODIES_WITH_AN_ERROR += [
        ("def first[error](item: error) -> error:\n    return item\nfirst(1)", True),
        ("class Box[error]:\n    def get(self, item: error) -> error:\n        return item\nBox().get(1)", True),
        ("class Inner:\n    error = int\n    def go[T](self, item: error) -> T:\n        return item\nInner().go(1)", True),
        ("def first[error](item: error) -> error:\n    return item\nerror.shout()", False),
    ]


@pytest.mark.parametrize("body, runs", _BODIES_WITH_AN_ERROR)
def test_a_name_that_code_binds_is_told_from_the_state(body, runs):
    """Each body is run as well, so what is expected of the check is what Python does."""
    from besser.generators.agents.module_names import module_problems

    agent = Agent("named")
    agent.new_state("error", initial=True)
    code = "error = agent.new_state('error', initial=True)\ndef check(session):\n" + textwrap.indent(body, "    ") + "\n"
    loud = type("Loud", (Exception,), {
        "shout": lambda self: None, "__enter__": lambda self: self, "__exit__": lambda self, *_: None})
    namespace = {"agent": Agent("run"), "Loud": loud}
    exec(code, namespace)
    if runs:
        namespace["check"](None)
    else:
        with pytest.raises((AttributeError, TypeError)):
            namespace["check"](None)

    problems = module_problems(code, agent)
    assert problems == [] if runs else "the state 'error' has the name of something else" in problems[0]


@pytest.mark.parametrize("name", ["help", "print"])
@pytest.mark.parametrize("body, runs", [
    ("{0}.visits = getattr({0}, 'visits', 0) + 1\nsession.reply({0}.visits)", True),
    ("session.reply({0}.visits)", False),
    ("{0}.visits = 1\n{0}()", False),
    ("session.reply({0}.__doc__)", False),  # what a builtin has itself can be meant
])
def test_a_state_named_like_a_builtin_keeps_an_attribute(name, body, runs):
    from besser.BUML.metamodel.state_machine.state_machine import CustomCodeAction

    agent = Agent("named")
    start, other = agent.new_state("start", initial=True), agent.new_state(name)
    start.when_no_intent_matched().go_to(other)
    other.set_body(Body("b", actions=[CustomCodeAction(
        source="def visit(session):\n" + textwrap.indent(body.format(name), "    ") + "\n")]))
    problems = BAFGenerator.check_model(agent)
    assert problems == [] if runs else f"the state '{name}' has the name of something else" in problems[0]


@pytest.mark.parametrize("name", ["greeting", "hello"])
@pytest.mark.parametrize("used_after", [False, True])
def test_a_function_named_like_a_state_or_intent_the_module_is_done_with(tmp_path, name, used_after):
    """The name is the function's from its definition on: it clashes only when the state or intent is used after it."""
    from besser.BUML.metamodel.state_machine.agent import Intent
    from besser.BUML.metamodel.state_machine.state_machine import CustomCodeAction

    agent = Agent("named")
    hello = Intent("hello", ["hi"])
    agent.intents.append(hello)
    greeting, menu = agent.new_state("greeting", initial=True), agent.new_state("menu")
    greeting.when_intent_matched(hello).go_to(menu)
    menu.set_body(Body("b", actions=[CustomCodeAction(
        source=f"def {name}(session):\n    session.reply({name}.__name__)\n")]))
    if used_after:
        menu.when_intent_matched(hello).go_to(greeting)
        with pytest.raises(ValueError, match=f"'{name}' has the name of something else"):
            BAFGenerator(agent, output_dir=str(tmp_path)).generate()
        return
    menu.when_no_intent_matched().go_to(menu)
    BAFGenerator(agent, output_dir=str(tmp_path)).generate()
    code = (tmp_path / "named.py").read_text(encoding="utf-8")
    assert code.index("greeting.when_intent_matched(hello).go_to(menu)") < code.index(f"def {name}(session")
    assert f"menu.set_body({name})" in code


@pytest.mark.parametrize("statement", [
    "for error in ['a']:\n    error.upper()", "error, other = 'a', 'b'\nerror.upper()",
    "try:\n    int('x')\nexcept ValueError as error:\n    error.args", "[error.upper() for error in ['a']]",
    "shout = lambda error: error.upper()",
])
def test_code_beside_the_functions_binds_names_too(statement):
    from besser.generators.agents.module_names import module_problems

    agent = Agent("named")
    agent.new_state("error", initial=True)
    code = "error = agent.new_state('error', initial=True)\n" + statement + "\n"
    exec(code, {"agent": Agent("run")})
    assert module_problems(code, agent) == []


@pytest.mark.parametrize("name, before, used", [
    ("logging", "import logging", "logging.raiseExceptions = False"),
    ("Session", "from x import Session", "Session.limit = 5"),
    ("helper", "def helper():\n    pass", "helper.calls = 1"),
    ("print", "", "print.__class__"),
    ("Session", "from x import Session", "Session.__doc__"),
])
def test_an_attribute_of_something_else_with_the_name_of_a_state_is_refused(name, before, used):
    """The code means the module, the class or the function, and would reach the state without an error."""
    from besser.generators.agents.module_names import module_problems

    agent = Agent("named")
    agent.new_state(name, initial=True)
    code = f"{before}\n{name} = agent.new_state('{name}', initial=True)\ndef check(session):\n    {used}\n"
    assert f"the state '{name}' has the name of something else" in module_problems(code, agent)[0]


def test_a_global_the_code_assigns_is_not_the_state():
    """One function gives the name its own value, another uses it."""
    from besser.generators.agents.module_names import module_problems

    agent = Agent("named")
    agent.new_state("error", initial=True)
    code = ("error = agent.new_state('error', initial=True)\n"
            "def fill(session):\n    global error\n    error = []\n"
            "def check(session):\n    error.append(1)\n")
    assert module_problems(code, agent) == []


def test_code_that_is_not_python_is_refused(tmp_path):
    from besser.BUML.metamodel.state_machine.state_machine import CustomCodeAction

    agent = Agent("broken")
    agent.new_state("start", initial=True).set_body(Body("b", actions=[CustomCodeAction(source="def f(session):\n    x = (\n")]))
    with pytest.raises(ValueError, match="is not valid Python"):
        BAFGenerator(agent, output_dir=str(tmp_path)).generate()


def test_a_condition_calls_its_function_whatever_its_name(tmp_path):
    """With the params the function takes, and under the name it has, which may not be the condition's."""
    from besser.BUML.metamodel.state_machine.state_machine import Condition

    agent = Agent("decides")
    start, end = agent.new_state("start", initial=True), agent.new_state("end")
    start.when_condition(Condition("ready", source="def ready(session, params):\n    return True\n")).with_condition(
        Condition("vip", source="def is_vip(session):\n    return True\n")).go_to(end)
    BAFGenerator(agent, output_dir=str(tmp_path)).generate()

    assert "start.when_condition(lambda session: ready(session, {}) and is_vip(session)).go_to(end)" in (
        tmp_path / "decides.py").read_text(encoding="utf-8")


def test_the_options_of_an_llm_and_a_simple_classifier_are_those_baf_takes(tmp_path):
    """num_words and activation_hidden_layers raised a TypeError at start; global_context was left out."""
    from besser.BUML.metamodel.state_machine.agent import SimpleIntentClassifierConfiguration

    agent = Agent("configured")
    agent.new_llm("gpt-4o-mini", global_context="It's a\nlibrary")
    agent.default_ic_config = SimpleIntentClassifierConfiguration(num_epochs=50)
    agent.new_state("start", initial=True)
    BAFGenerator(agent, output_dir=str(tmp_path)).generate()
    tree = ast.parse((tmp_path / "configured.py").read_text(encoding="utf-8"))
    given = {node.func.id: {keyword.arg: keyword.value for keyword in node.keywords} for node in ast.walk(tree)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}

    assert given["LLMOpenAI"]["global_context"].value == "It's a\nlibrary"
    assert given["SimpleIntentClassifierConfiguration"]["num_epochs"].value == 50
    assert not {"num_words", "activation_hidden_layers"} & set(given["SimpleIntentClassifierConfiguration"])
