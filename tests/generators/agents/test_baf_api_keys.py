"""A generated agent says in the chat which API key is missing or refused, and shows no part of a key.

The functions that do it are run from the generated file, so most tests need no BAF; the last ones run whole agents.
"""

import ast
import os
import runpy
import threading
import time
import traceback
from types import SimpleNamespace

import pytest
import yaml

from besser.BUML.metamodel.state_machine.agent import (
    Agent, AgentReply, LLMReply, RAGReply, RAGTextSplitter, RAGVectorStore, ReceiveTextEvent,
)
from besser.BUML.metamodel.state_machine.state_machine import Body
from besser.generators.agents.baf_generator import BAFGenerator, GenerationMode

MISSING = "The OpenAI API key is missing: set api_key under openai in config.yaml and restart the agent."
REFUSED = "OpenAI refused the API key: correct api_key under openai in config.yaml and restart the agent."
KEY = "sk-invented-0123456789-tail"


@pytest.fixture(autouse=True)
def no_key_in_the_environment(monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "REPLICATE_API_TOKEN"):
        monkeypatch.delenv(name, raising=False)


def _generate(agent, folder, **options):
    BAFGenerator(agent, output_dir=str(folder), generation_mode=GenerationMode.CODE_ONLY, **options).generate()
    return (folder / f"{agent.name}.py").read_text(encoding="utf-8")


def _agent(*providers, name="Helper"):
    """An agent that answers each message with its first LLM."""
    agent = Agent(name)
    for provider in providers:
        agent.new_llm(f"{provider}-model", provider=provider, parameters={})
    waiting, answering = agent.new_state("waiting", initial=True), agent.new_state("answering")
    answering.set_body(Body("answer", actions=[LLMReply() if providers else AgentReply("Hi")]))
    waiting.when_event(ReceiveTextEvent()).go_to(answering)
    answering.go_to(waiting)
    return agent


class ProviderError(Exception):
    """What the client of a provider raises: the text repeats a part of the key."""

    def __init__(self, status_code, text=f"Incorrect API key provided: {KEY[:8]}****{KEY[-4:]}"):
        super().__init__(f"Error code: {status_code} - {text}")
        self.status_code = status_code


@pytest.fixture
def helper(tmp_path):
    """Run the key functions of a generated agent whose config.yaml holds ``key``, around an LLM that ``does``."""
    code = _generate(_agent("openai"), tmp_path)
    parts = [node for node in ast.parse(code).body
             if getattr(node, "name", "") in ("_KeyProblem", "_tell_key_problems")
             or "_KEY_IN_ENVIRONMENT" in ast.unparse(node)]
    assert len(parts) == 4

    def run(key, does, parameters=None):
        said = []
        session = SimpleNamespace(event="first message", reply=said.append, _event_thread=threading.current_thread())
        agent = SimpleNamespace(config={"nlp.openai.api_key": key}, _sessions={"1": session})
        module = {"agent": agent, "os": os}
        exec(compile(ast.Module(parts, []), "generated", "exec"), module)

        class Model:
            def __init__(self):
                self.parameters = parameters or {}

            def predict(self, message, session=None):
                return does(message)

            def intent_classification(self, message):
                return does(message)

        model = Model()
        module["_tell_key_problems"](model, "OpenAI", "openai", "api_key")
        return SimpleNamespace(model=model, said=said, session=session, agent=agent, problem=module["_KeyProblem"])
    return run


def _raises(error):
    def does(message):
        raise error
    return does


@pytest.mark.parametrize("key", ["YOUR-API-KEY", "", None])
@pytest.mark.parametrize("error", [ProviderError(401), ConnectionError("no internet")])
def test_a_missing_key_is_named_in_the_chat(helper, key, error):
    run = helper(key, _raises(error))
    with pytest.raises(run.problem, match="missing"):
        run.model.predict("Hello")
    assert run.said == [MISSING]


@pytest.mark.parametrize("error", [
    ProviderError(401), ProviderError(400, "API key not valid. Please pass a valid API key."),  # Google answers 400
])
def test_a_refused_key_is_named_without_a_part_of_it(helper, error):
    """The provider's text went to the log, and a reasoning state put it in the chat."""
    run = helper(KEY, _raises(error))
    with pytest.raises(run.problem) as caught:
        run.model.predict("Hello")
    log = "".join(traceback.format_exception(caught.value))
    assert run.said == [REFUSED]
    assert REFUSED in log and "Error code" not in log
    assert not any(part in log for part in (KEY[:8], KEY[-4:]))


@pytest.mark.parametrize("key, parameters, error", [
    (KEY, {}, ProviderError(429, "Rate limit reached")),
    (KEY, {}, ProviderError(400, "Unknown model")),
    (KEY, {}, ConnectionError("no internet")),
    ("YOUR-API-KEY", {"base_url": "http://localhost:1234/v1"}, ConnectionError("not started")),
    ("YOUR-API-KEY", {"api_key": KEY}, ProviderError(429, "Rate limit reached")),
])
def test_any_other_error_stays_as_it_is(helper, key, parameters, error):
    run = helper(key, _raises(error), parameters)
    with pytest.raises(type(error)) as caught:
        run.model.predict("Hello")
    assert caught.value is error
    assert run.said == []


def test_an_llm_that_answers_is_left_alone(helper):
    run = helper(KEY, lambda message: f"You said {message}")
    assert run.model.predict("Hello", session=run.session) == "You said Hello"
    # A server on this computer needs no key.
    local = helper("YOUR-API-KEY", lambda message: "Hi", {"base_url": "http://localhost:1234/v1"})
    assert local.model.predict("Hello") == "Hi"
    assert run.said == local.said == []


def test_the_problem_is_told_once_per_message(helper):
    """The LLM reads the intent of a message, and then the reply of the state asks it again."""
    run = helper("YOUR-API-KEY", _raises(ProviderError(401)))
    for message, times in (("first message", 1), ("second message", 2)):
        run.session.event = message
        for ask in (run.model.intent_classification, run.model.predict):
            with pytest.raises(run.problem):
                ask(message)
        assert run.said == [MISSING] * times


def test_only_the_session_that_asks_is_told(helper):
    run = helper("YOUR-API-KEY", _raises(ProviderError(401)))
    other = []
    run.agent._sessions["2"] = SimpleNamespace(event="x", reply=other.append, _event_thread=threading.Thread())
    with pytest.raises(run.problem):
        run.model.predict("Hello")
    assert (run.said, other) == ([MISSING], [])


def test_a_key_in_the_environment_is_still_used(helper, monkeypatch):
    """OpenAI's client reads OPENAI_API_KEY only when config.yaml has no key at all."""
    assert helper(None, _raises(ProviderError(401))).agent.config["nlp.openai.api_key"] == "YOUR-API-KEY"
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    run = helper(None, _raises(ConnectionError("no internet")))
    assert run.agent.config["nlp.openai.api_key"] is None
    with pytest.raises(ConnectionError):
        run.model.predict("Hello")


LOCAL = {"ollama", "huggingface"}


@pytest.mark.parametrize("provider", sorted(Agent._LLM_PROVIDERS))
def test_each_provider_names_a_key_that_config_yaml_has(tmp_path, provider):
    code = _generate(_agent(provider), tmp_path)
    calls = [node for node in ast.walk(ast.parse(code)) if isinstance(node, ast.Call)
             and getattr(node.func, "id", "") == "_tell_key_problems"]
    assert len(calls) == (0 if provider in LOCAL else 1)
    assert ("_KeyProblem" in code) == (provider not in LOCAL)
    for call in calls:
        _name, section, field = (argument.value for argument in call.args[1:])
        config = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))
        assert config["nlp"][section][field].startswith("YOUR-")
        assert f"for _place in ['nlp.{section}.{field}']:" in code


def test_an_agent_without_an_llm_has_none_of_it(tmp_path):
    code = _generate(_agent(), tmp_path)
    assert "_KeyProblem" not in code and "_tell_key_problems" not in code


def test_states_may_have_the_names_the_functions_use_inside(tmp_path):
    agent = _agent("openai")
    for name in ("call", "error", "key", "method", "missing", "notice", "problem", "provider", "refused", "service",
                 "session", "status", "told", "wraps"):
        agent.new_state(name)
    _generate(agent, tmp_path)


def _reader(embeddings):
    agent = Agent("reader")
    agent.new_llm("local", provider="ollama", parameters={})
    agent.new_rag(name="rules", vector_store=RAGVectorStore(embedding_provider=embeddings),
                  splitter=RAGTextSplitter(splitter_type="recursive_character", chunk_size=1000, chunk_overlap=100),
                  llm_name="local")
    waiting, answering = agent.new_state("waiting", initial=True), agent.new_state("answering")
    answering.set_body(Body("answer", actions=[RAGReply("rules")]))
    waiting.when_event(ReceiveTextEvent()).go_to(answering)
    answering.go_to(waiting)
    return agent


def test_a_rag_names_the_key_only_when_it_embeds_with_openai(tmp_path):
    assert "_tell_key_problems(rules, 'OpenAI', 'openai', 'api_key')" in _generate(_reader("openai"), tmp_path / "a")
    assert "_KeyProblem" not in _generate(_reader("ollama"), tmp_path / "b")


# --- With BAF ---------------------------------------------------------------------------------------------------------

@pytest.fixture
def chat(tmp_path, monkeypatch):
    """Send a message to a generated agent, without a network: the answers it gives, up to ``count``."""
    pytest.importorskip("baf.core.agent")
    openai = pytest.importorskip("openai")
    from baf.library.transition.events.base_events import ReceiveTextEvent as Received
    from openai.resources.chat.completions import Completions

    def refuse(self, **given):
        raise openai.AuthenticationError(f"Incorrect API key provided: {KEY[:8]}****{KEY[-4:]}", body=None,
                                         response=SimpleNamespace(request=None, status_code=401, headers={}))

    monkeypatch.setattr(Completions, "create", refuse)
    started = []

    def say(model, count, key="YOUR-API-KEY"):
        _generate(model, tmp_path)
        config = tmp_path / "config.yaml"
        config.write_text(config.read_text(encoding="utf-8").replace("api_key: YOUR-API-KEY", f"api_key: {key}"),
                          encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        agent = runpy.run_path(str(tmp_path / f"{model.name}.py"))["agent"]
        platform, answers = agent._platforms[0], []
        platform.running = True
        platform.reply = lambda session, message: answers.append(message)
        agent.train()
        agent.get_or_create_session("1", platform)
        started.append(agent)
        agent.receive_event(Received("Hello", "1", human=True))
        end = time.time() + 20
        while len(answers) < count and time.time() < end:
            time.sleep(0.05)
        time.sleep(0.3)  # for one too many
        return answers

    yield say
    for agent in started:
        session = agent._sessions["1"]
        session._event_loop.call_soon_threadsafe(session._event_loop.stop)
        session._event_thread.join(5)


@pytest.mark.parametrize("key, sentence", [("YOUR-API-KEY", MISSING), ("", MISSING), (KEY, REFUSED)])
def test_the_chat_of_an_agent_that_answers_with_an_llm(chat, capfd, caplog, key, sentence):
    assert chat(_agent("openai"), 1, key) == [sentence]
    log = "".join(capfd.readouterr()) + caplog.text
    assert sentence in log
    assert not any(part in log for part in (KEY[:8], KEY[-4:]))


def test_an_agent_that_reads_intents_with_an_llm_keeps_its_own_fallback(chat):
    agent = Agent("Helper")
    agent.new_llm("gpt-4o-mini", provider="openai", parameters={})
    waiting, greeting = agent.new_state("waiting", initial=True), agent.new_state("greeting")
    waiting.set_fallback_body(Body("lost", actions=[AgentReply("I did not get that")]))
    waiting.when_intent_matched(agent.new_intent("hello", ["hi"])).go_to(greeting)
    assert chat(agent, 2) == [MISSING, "I did not get that"]


@pytest.mark.parametrize("reads_intents", [False, True])
def test_a_reasoning_state_answers_with_the_sentence_or_its_fallback(chat, reads_intents):
    """BAF put the provider's error, a part of the key included, in the chat."""
    agent = Agent("Helper")
    agent.new_llm("gpt-4o-mini", provider="openai", parameters={})
    waiting = agent.new_state("waiting", initial=True)
    thinking = agent.new_reasoning_state("thinking", llm="gpt-4o-mini", fallback_message="I could not finish")
    if reads_intents:
        waiting.when_intent_matched(agent.new_intent("hello", ["hi"])).go_to(waiting)
        waiting.when_no_intent_matched().go_to(thinking)
    else:
        waiting.when_event(ReceiveTextEvent()).go_to(thinking)
    thinking.go_to(waiting)
    answers = chat(agent, 1 + reads_intents, KEY)
    assert answers == ([REFUSED, "I could not finish"] if reads_intents else [REFUSED])


def test_a_rag_without_a_key_starts_and_says_so(chat, tmp_path, monkeypatch, caplog):
    """With a document in its folder the agent stopped at its start, before the chat page opened."""
    pytest.importorskip("chromadb")
    openai = pytest.importorskip("openai")
    rag = pytest.importorskip("baf.nlp.rag.rag")
    from langchain_core.documents.base import Document
    from openai.resources.embeddings import Embeddings

    def refuse(self, **given):
        raise openai.AuthenticationError("Incorrect API key provided", body=None,
                                         response=SimpleNamespace(request=None, status_code=401, headers={}))

    monkeypatch.setattr(Embeddings, "create", refuse)
    monkeypatch.setattr(rag, "PyPDFLoader", lambda path: SimpleNamespace(
        load=lambda: [Document(page_content="Ten cents a day.")]))
    (tmp_path / "rules").mkdir()
    (tmp_path / "rules" / "fines.pdf").write_bytes(b"%PDF-1.4")
    assert chat(_reader("openai"), 1) == [MISSING]
    assert f"The documents of rules are not indexed. {MISSING}" in caplog.text
