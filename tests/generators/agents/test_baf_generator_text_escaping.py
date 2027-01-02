"""Text of an agent model stays text in the generated agent."""

import ast
import operator
import os

import pytest

from besser.BUML.metamodel.state_machine.agent import (
    Agent, AgentReply, DBReply, LLMChatReply, LLMIntentClassifierConfiguration, LLMReply, RAGReply,
    RAGTextSplitter, RAGVectorStore, SimpleIntentClassifierConfiguration, WebCrawlLLMReply, WebSocketReplyOptions,
)
from besser.BUML.metamodel.state_machine.state_machine import Body, Condition
from besser.generators.agents import baf_generator
from besser.generators.agents.baf_generator import BAFGenerator, GenerationMode

# A line break, both quotes, a backslash, and a payload that is code once a quote ends the string.
HOSTILE = "First 'line'\n\"second\" \\ C:\\new\r\tx'+CANARY+'"


def _agent(*actions, name="Helper") -> Agent:
    agent = Agent(name)
    agent.new_llm(name="gpt-4o-mini", provider="openai", parameters={})
    start = agent.new_state("start", initial=True)
    reply = agent.new_state("reply")
    greet = agent.new_intent("greet", ["hello"])
    start.when_intent_matched(greet).go_to(reply)
    reply.set_body(Body("reply_body", actions=list(actions) or [AgentReply("Ok")]))
    return agent


def _source(agent, out, **options) -> str:
    BAFGenerator(agent, output_dir=str(out), generation_mode=GenerationMode.CODE_ONLY, **options).generate()
    with open(os.path.join(str(out), f"{agent.name}.py"), encoding="utf-8") as f:
        return f.read()


def _with_rag(**rag) -> Agent:
    agent = _agent(RAGReply("docs", prompt=HOSTILE))
    store = RAGVectorStore(embedding_provider="ollama", embedding_parameters={"base_url": HOSTILE, "model": HOSTILE},
                           persist_directory=HOSTILE)
    agent.new_rag("docs", store, RAGTextSplitter("recursive_character", 1000, 100), "gpt-4o-mini", llm_prompt=HOSTILE)
    return agent


def _with_intent_texts() -> Agent:
    agent = _agent()
    agent.new_intent("other", [HOSTILE], description=HOSTILE)
    return agent


def _with_entity() -> Agent:
    agent = _agent()
    agent.new_entity("city", entries={HOSTILE: [HOSTILE]}, description=HOSTILE)
    return agent


def _with_variable_condition() -> Agent:
    agent = _agent()
    states = {state.name: state for state in agent.states}
    states["reply"].when_variable_matches_operation(HOSTILE, operator.eq, HOSTILE).go_to(states["start"])
    return agent


def _with_ic(ic_config) -> Agent:
    agent = _agent()
    agent.default_ic_config = ic_config
    return agent


CASES = {
    "llm_prompt": lambda: _agent(LLMReply(prompt=HOSTILE)),
    "chat_prompt": lambda: _agent(LLMChatReply(prompt=HOSTILE)),
    "sql_query": lambda: _agent(DBReply(db_query_mode="sql", db_sql_query=HOSTILE)),
    "db_name_sql": lambda: _agent(DBReply(db_selection_type="custom", db_custom_name=HOSTILE, db_query_mode="sql",
                                          db_sql_query="SELECT 1")),
    "db_name_llm": lambda: _agent(DBReply(db_selection_type="custom", db_custom_name=HOSTILE)),
    "crawl": lambda: _agent(WebCrawlLLMReply(initial_url=HOSTILE, base_url_prefix=HOSTILE,
                                             system_message_prefix=HOSTILE, run_crawl=True)),
    "crawl_format": lambda: _agent(WebCrawlLLMReply(initial_url="https://x.org", crawl_format=HOSTILE, run_crawl=True)),
    "crawl_not_run": lambda: _agent(WebCrawlLLMReply(initial_url=HOSTILE, run_crawl=False,
                                                     no_crawl_error_message=HOSTILE)),
    "options": lambda: _agent(WebSocketReplyOptions([HOSTILE], label=HOSTILE)),
    "rag": _with_rag,
    "intent": _with_intent_texts,
    "entity": _with_entity,
    "variable_condition": _with_variable_condition,
    "simple_ic": lambda: _with_ic(SimpleIntentClassifierConfiguration(
        activation_last_layer=HOSTILE, activation_hidden_layers=HOSTILE)),
    "llm_ic": lambda: _with_ic(LLMIntentClassifierConfiguration(llm_name=HOSTILE)),
}


def _hostile_literals(code: str) -> list:
    """The string literals of ``code`` that hold the payload; fails when any of it became code."""
    tree = ast.parse(code)
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert "CANARY" not in names, "model text became an expression"
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and "CANARY" in node.value]


@pytest.mark.parametrize("case", CASES)
def test_model_text_round_trips_as_a_string_literal(tmp_path, case):
    """A two-line prompt, SQL query or description ended the string literal it was written in, so the
    download succeeded and the agent stopped with a SyntaxError; an apostrophe could even turn the
    rest of the text into code (``L'Aquila``, ``x'+CANARY+'``)."""
    literals = _hostile_literals(_source(CASES[case](), tmp_path))
    assert literals
    assert all(HOSTILE in literal for literal in literals)


def test_agent_name_with_an_apostrophe(tmp_path):
    """An agent called ``it's ok`` generated ``Agent('it's_ok')``, which does not parse, and an agent
    called ``x'+CANARY+'`` ran the text between the quotes."""
    assert "agent = Agent('it\\'s_ok')" in _source(_agent(name="it's_ok"), tmp_path / "a")
    assert _hostile_literals(_source(_agent(name="x'+CANARY+'"), tmp_path / "b")) == ["x'+CANARY+'"]
    assert 'python "it\'s_ok.py"' in (tmp_path / "a" / "readme.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["ask?", "class", "f();x"])
def test_state_and_intent_names_must_be_identifiers(tmp_path, name):
    """A state or intent name is written as a Python variable: ``ask?`` and ``class`` gave a file that
    does not parse, and ``f();x`` gave one that calls ``f()``."""
    agent = _agent()
    agent.new_state(name)
    with pytest.raises(ValueError, match="cannot be used in the generated Python code"):
        _source(agent, tmp_path / "state")
    agent = _agent()
    agent.new_intent(name, ["hi"])
    with pytest.raises(ValueError, match="Intent name"):
        _source(agent, tmp_path / "intent")
    agent = _agent()
    agent.states[0].set_body(Body(name, actions=[AgentReply("Ok")]))
    with pytest.raises(ValueError, match="Body name"):
        _source(agent, tmp_path / "body")
    profile = _agent()
    profile.new_intent(name, ["hi"])
    mapping = [{"name": "Ana", "configuration": {}, "user_profile": {}, "agent_model": profile}]
    with pytest.raises(ValueError, match="Intent name"):
        _source(_agent(), tmp_path / "profile", config={"personalizationMapping": mapping})


@pytest.mark.parametrize("config", [{"agentLanguage": "french"}, {}])
def test_personalized_only_accepts_any_name(tmp_path, monkeypatch, config):
    """Only the generated code needs Python names, but personalizing a diagram with a state called
    ``whats_up?`` was refused too, and without a personalization setting the agent was rendered anyway."""
    monkeypatch.setattr(baf_generator, "configure_agent", lambda *args, **kwargs: None)
    agent = _agent()
    agent.new_state("whats_up?")
    agent.new_intent("class", ["hi"])
    BAFGenerator(agent, output_dir=str(tmp_path), config=config,
                 generation_mode=GenerationMode.PERSONALIZED_ONLY).generate()
    exported = {"personalized_agent_model.py", "personalized_agent_model.json"} if config else set()
    assert {path.name for path in tmp_path.iterdir()} == exported


def test_personalization_profile_with_an_apostrophe(tmp_path):
    """A profile name became part of the variable names, so a profile called ``John's`` gave
    ``start_John's = ...``."""
    mapping = [{"name": "John's", "configuration": {}, "user_profile": {}, "agent_model": _agent()}]
    code = _source(_agent(), tmp_path, config={"personalizationMapping": mapping})
    ast.parse(code)
    assert "start_John_s = agent.new_state('start_John_s'" in code
    assert "'user_profile', operator.eq, 'John\\'s'" in code


def test_custom_code_with_a_syntax_error_is_refused(tmp_path):
    """Only the exported model was parsed, never the agent itself: a custom condition with a syntax
    error came back as a successful download (and as valid in the simulator) and stopped at start-up."""
    agent = _agent()
    reply = next(state for state in agent.states if state.name == "reply")
    broken = Condition("is_ready", source="def is_ready(session):\n    return (\n")
    reply.when_condition(broken).go_to(agent.states[0])
    with pytest.raises(ValueError, match="'Helper.py' is not valid Python"):
        _source(agent, tmp_path)


LLM_ACTIONS = {
    "reply": lambda name: LLMReply(prompt="Be nice", llm_name=name),
    "chat": lambda name: LLMChatReply(prompt="Be nice", llm_name=name),
    "db": lambda name: DBReply(llm_name=name),
    "crawl": lambda name: WebCrawlLLMReply(initial_url="https://x.org", llm_name=name),
}


@pytest.mark.parametrize("action", LLM_ACTIONS)
@pytest.mark.parametrize("name, variable", [
    ("llama3.2:3b", "llama3_2_3b"), ("openai/gpt-4o", "openai_gpt_4o"), ("Qwen-Max", "qwen_max"),
    ("gpt.4o.mini", "gpt_4o_mini_llm"),
])
def test_actions_use_the_variable_their_llm_is_defined_as(tmp_path, action, name, variable):
    """The action spelled the variable in its own way: ``llama3.2:3b`` gave a SyntaxError,
    ``openai/gpt-4o`` and ``Qwen-Max`` a NameError on the first message, and ``gpt.4o.mini`` replaced
    ``gpt-4o-mini``, whose variable has the same name."""
    agent = _agent(LLM_ACTIONS[action](name))
    agent.new_llm(name=name, provider="openai", parameters={})
    tree = ast.parse(_source(agent, tmp_path))
    models = {node.targets[0].id: ast.literal_eval(node.value.keywords[1].value) for node in tree.body
              if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
              and getattr(node.value.func, "id", "") == "LLMOpenAI"}
    assert models == {"gpt_4o_mini": "gpt-4o-mini", variable: name}
    body = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "reply_body")
    assert variable in {node.id for node in ast.walk(body) if isinstance(node, ast.Name)}


def test_unknown_llm_name_is_refused(tmp_path):
    """A name no LLM has gave a NameError on the first message. The model check already refused it,
    except in a web-crawl reply."""
    agent = _agent(WebCrawlLLMReply(initial_url="https://x.org", llm_name="missing"))
    with pytest.raises(ValueError, match="'missing'"):
        agent.validate()
    with pytest.raises(ValueError, match="'missing'"):
        _source(agent, tmp_path)


def test_tool_code_with_a_syntax_error_is_refused(tmp_path):
    """tools.py is imported by the agent, so a tool that does not parse stopped it as well."""
    agent = _agent()
    agent.new_tool("lookup", description="Looks up", code="def lookup(:\n    return 1\n")
    with pytest.raises(ValueError, match="'tools.py' is not valid Python"):
        _source(agent, tmp_path)
