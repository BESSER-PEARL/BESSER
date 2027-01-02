"""A generated agent says in the chat which API key is missing or refused, and shows no part of a key.

The functions that do it are run from the generated file, so most tests need no BAF; the last ones run whole agents.
"""

import ast
import builtins
import json
import keyword
import logging
import os
import re
import runpy
import symtable
import sys
import threading
import time
import traceback
from types import SimpleNamespace

import pytest
import yaml

from besser.BUML.metamodel.state_machine.agent import (
    Agent, AgentReply, DBReply, LLMChatReply, LLMReply, RAGReply, RAGTextSplitter, RAGVectorStore, ReceiveTextEvent,
    WebCrawlLLMReply,
)
from besser.BUML.metamodel.state_machine.state_machine import Body, CustomCodeAction
from besser.generators.agents.baf_generator import BAFGenerator, GenerationMode

MISSING = "The OpenAI API key is missing: set api_key under openai in config.yaml and restart the agent."
REFUSED = "OpenAI refused the API key: correct api_key under openai in config.yaml and restart the agent."
REFUSED_ELSEWHERE = "OpenAI refused the API key: correct {} and restart the agent."
OFFLINE = "There is no connection to OpenAI: check the internet connection and ask again."
MISSING_ANTHROPIC = MISSING.replace("OpenAI", "Anthropic").replace("openai", "anthropic")
BAD_LOGIN = ("The Anthropic login does not work: correct ANTHROPIC_AUTH_TOKEN or the login profile and restart the "
             "agent.")
KEY = "sk-invented-0123456789-tail"
OPENAI_CLIENT = ("deepseek", "google", "groq", "meta", "mistral", "openai", "openrouter", "qwen", "together", "xai")
KEY_FUNCTIONS = ("_KeyProblem", "_tell_key_problems", "_unless_unread")
BUILTINS = [name for name in dir(builtins) if not name.startswith("_") and not keyword.iskeyword(name)]


@pytest.fixture(autouse=True)
def no_key_in_the_environment(monkeypatch, tmp_path_factory):
    """Nor a login of the person who runs the tests: Anthropic's client looks for one in the home folder."""
    for name in list(os.environ):
        if name in ("OPENAI_API_KEY", "REPLICATE_API_TOKEN") or name.startswith("ANTHROPIC_"):
            monkeypatch.delenv(name)
    home = str(tmp_path_factory.mktemp("home"))
    for name in ("HOME", "USERPROFILE", "APPDATA"):
        monkeypatch.setenv(name, home)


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


def _greeter(fallback="I did not get that"):
    """An agent that reads the intent of each message with an LLM."""
    agent = Agent("Helper")
    agent.new_llm("gpt-4o-mini", provider="openai", parameters={})
    waiting, greeting = agent.new_state("waiting", initial=True), agent.new_state("greeting")
    if fallback:
        waiting.set_fallback_body(Body("lost", actions=[AgentReply(fallback)]))
    waiting.when_intent_matched(agent.new_intent("hello", ["hi"])).go_to(greeting)
    greeting.set_body(Body("greet", actions=[AgentReply("Good day")]))
    return agent


class ProviderError(Exception):
    """What the client of a provider raises: the text repeats a part of the key."""

    def __init__(self, status_code, text=f"Incorrect API key provided: {KEY[:8]}****{KEY[-4:]}"):
        super().__init__(f"Error code: {status_code} - {text}")
        self.status_code = status_code


@pytest.fixture
def helper(tmp_path, request):
    """Run the key functions of a generated agent whose config.yaml holds ``key``, around an LLM that ``does``. The
    agent has a state with the name of each builtin. ``_agent("openai")``, or what the parameter of the fixture makes."""
    code = _generate(getattr(request, "param", lambda: _agent("openai"))(), tmp_path)
    parts = [node for node in ast.parse(code).body
             if getattr(node, "name", "") in KEY_FUNCTIONS or "_place" in ast.unparse(node)]
    assert len(parts) == 4

    def run(key, does, parameters=None, client=None):
        said = []
        session = SimpleNamespace(event="first message", reply=said.append, _event_thread=threading.current_thread())
        agent = SimpleNamespace(config={"nlp.openai.api_key": key}, _sessions={"1": session})
        module = {"agent": agent, "os": os}
        exec(compile(ast.Module(parts, []), "generated", "exec"), module)
        module.update(dict.fromkeys(BUILTINS, "a state"))

        class Model:
            name = "gpt-4o-mini"

            def __init__(self):
                self.parameters = parameters or {}
                self.client = client

            def predict(self, message, session=None):
                return does(message)

            def intent_classification(self, message):
                return does(message)

            def run_retrieval(self, question):
                return does(question)

            def run(self, question, llm):
                """As a RAG of BAF: the documents first, then its LLM."""
                self.run_retrieval(question)
                return llm(question)

        model = Model()
        module["_tell_key_problems"](model, "OpenAI", "openai", "api_key")
        return SimpleNamespace(model=model, said=said, session=session, agent=agent, problem=module["_KeyProblem"],
                               unless_unread=module["_unless_unread"])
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
    Exception("You did not pass a valid authentication token"),  # Replicate 0.23.1, which BAF installs: no status
    ConnectionError("The credential for the `authorization` header contains a line break or control character."),
    UnicodeEncodeError("ascii", f"Bearer {KEY}\u2026", 34, 35, "ordinal not in range(128)"),  # OpenAI and Replicate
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
    (KEY, {}, ProviderError(502, "Upstream request failed (HTTP 404)")),  # words that count only for a login
    (KEY, {}, ProviderError(403, "This credential may not use the model")),
    (KEY, {}, ConnectionError("The credential store of the proxy is closed")),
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


@pytest.mark.parametrize("key, said", [("YOUR-API-KEY", [MISSING]), (KEY, [REFUSED, "I did not get that"])])
def test_a_message_that_no_llm_read_gets_no_fallback(helper, key, said):
    """Right after the missing key, 'I did not get that' sounds as if the question were the problem."""
    run = helper(key, _raises(ProviderError(401)))
    fallback = run.unless_unread(lambda session: session.reply("I did not get that"))
    with pytest.raises(run.problem):
        run.model.intent_classification("Hello")
    fallback(run.session)
    assert run.said == said
    run.session.event = "a message that was read"
    fallback(run.session)
    assert run.said == [*said, "I did not get that"]


@pytest.mark.parametrize("asks, answers", [
    ([True], True), ([False, True], True), ([False], False), (["the one without a key"], False), ([], False),
])
def test_a_fallback_that_asks_an_llm_that_can_answer_runs(helper, asks, answers):
    run = helper("YOUR-API-KEY", _raises(ProviderError(401)))

    def answer(session):
        session.reply("An answer")
    answer._llms = [SimpleNamespace(_can_answer=lambda able=able: able) if able in (True, False) else run.model
                    for able in asks]
    with pytest.raises(run.problem):
        run.model.intent_classification("Hello")
    run.unless_unread(answer)(run.session)
    assert run.said == [MISSING, *["An answer"] * answers]


@pytest.mark.parametrize("key, parameters, able", [
    ("YOUR-API-KEY", {}, False), ("", {}, False), (KEY, {}, True), ("YOUR-API-KEY", {"api_key": KEY}, True),
    ("YOUR-API-KEY", {"base_url": "http://localhost:1234/v1"}, True),
])
def test_an_llm_knows_whether_it_can_answer(helper, key, parameters, able):
    assert bool(helper(key, _raises(ProviderError(401)), parameters).model._can_answer()) is able


def _with_a_second_llm(*actions, **parameters):
    """The first of its two LLMs reads the intents; ``actions`` are its fallback."""
    agent = _greeter()
    agent.new_llm("second", provider="openai", parameters=parameters)
    agent.new_rag("docs", RAGVectorStore("ollama"), RAGTextSplitter("recursive_character", 10, 1), "second")
    agent.states[0].set_fallback_body(Body("lost", actions=list(actions)))
    return agent


OWN_CODE = """def own(session: AgentSession):
    session.reply(ask(session))

def ask(session):
    return second.predict(session.event.message)
"""


@pytest.mark.parametrize("actions, asked", [
    ([LLMReply(llm_name="second")], "second"), ([AgentReply("One moment"), LLMChatReply(llm_name="second")], "second"),
    ([LLMReply()], "default_llm"), ([RAGReply("docs")], "second"), ([DBReply(llm_name="second")], "second"),
    ([WebCrawlLLMReply("https://example.org", llm_name="second")], "second"),
    ([LLMReply(), LLMReply(llm_name="second")], "default_llm, second"),
    ([CustomCodeAction(source=OWN_CODE)], "second"),
    ([AgentReply("I asked second")], None), ([DBReply(db_query_mode="sql", llm_name="second")], None),
])
def test_a_fallback_knows_the_llms_it_asks(tmp_path, actions, asked):
    variant = {"personalizationMapping": [
        {"name": "Teen", "agent_model": _with_a_second_llm(*actions), "configuration": {}}]}
    code = _generate(_with_a_second_llm(*actions), tmp_path, config=variant)
    assert re.findall(r"^\w+\._llms = \[(.*)\]", code, re.MULTILINE) == ([asked] * 2 if asked else [])


def test_every_state_of_an_agent_with_a_key_has_such_a_fallback(tmp_path):
    """Also those without a fallback of their own, for which BAF has one, and those of a personalized variant."""
    loop = "for _state in agent.states:\n    _state.set_fallback_body(_unless_unread(_state._fallback_body))\n"
    variant = {"personalizationMapping": [{"name": "Teen", "agent_model": _greeter(), "configuration": {}}]}
    code = _generate(_greeter(), tmp_path, config=variant)
    assert code.count(loop) == 1
    assert "greeting_Teen" in code and "new_state(" not in code.split(loop)[1]
    assert "set_fallback_body(" not in code.split(loop)[1]


def test_only_the_session_that_asks_is_told(helper):
    run = helper("YOUR-API-KEY", _raises(ProviderError(401)))
    other = []
    run.agent._sessions["2"] = SimpleNamespace(event="x", reply=other.append, _event_thread=threading.Thread())
    with pytest.raises(run.problem):
        run.model.predict("Hello")
    assert (run.said, other) == ([MISSING], [])


@pytest.mark.parametrize("key, variable, parameters, place", [
    (None, "OPENAI_API_KEY", {}, "it in the environment variables"),
    (KEY, "OPENAI_API_KEY", {}, "api_key under openai in config.yaml"),  # BAF takes config.yaml first
    ("YOUR-API-KEY", "ANTHROPIC_API_KEY", {"api_key": KEY}, "api_key in the parameters of gpt-4o-mini"),
])
def test_a_refused_key_is_named_where_it_comes_from(helper, monkeypatch, key, variable, parameters, place):
    monkeypatch.setenv(variable, KEY)
    run = helper(key, _raises(ProviderError(401)), parameters)
    with pytest.raises(run.problem):
        run.model.predict("Hello")
    assert run.said == [REFUSED_ELSEWHERE.format(place)]


def _with_a_login(helper, does, client=SimpleNamespace(api_key=None)):
    """What an Anthropic agent has when its client uses ANTHROPIC_AUTH_TOKEN or a login profile: no key at all."""
    run = helper(None, does, client=client)
    run.agent.config["nlp.openai.api_key"] = None
    return run, BAD_LOGIN.replace("Anthropic", "OpenAI", 1)


@pytest.mark.parametrize("error, told", [
    (ProviderError(401), True),
    (ProviderError(403, "OAuth token has been revoked. Please obtain a new token."), True),
    (ProviderError(403, "OAuth authentication is currently not allowed for this organization."), True),
    (ProviderError(400, "This credential is only authorized for use with Claude Code"), True),
    (ProviderError(403, "Account is no longer a member of the organization associated with this token"), True),
    (ProviderError(403, "Request not allowed"), True),
    (ProviderError(400, "prompt is too long: 250000 tokens > 200000 maximum"), False),
    (ProviderError(403, "Your API key does not have permission to use the specified resource."), False),
    (ProviderError(403, "Your organization does not have access to the model"), False),
    (ProviderError(429, "This request would exceed the rate limit"), False),
    (ProviderError(500, "Internal server error"), False),
    (ConnectionError("no internet"), False), (IndexError("list index out of range"), False),
])
def test_a_refused_login_is_not_called_a_key(helper, error, told):
    pytest.importorskip("anthropic")
    run, sentence = _with_a_login(helper, _raises(error))
    with pytest.raises(run.problem if told else type(error)):
        run.model.predict("Hello")
    assert run.said == ([sentence] if told else [])


@pytest.mark.parametrize("status, text, told", [
    (400, "user_oauth refresh failed (HTTP 400): invalid_grant", True),
    (403, "Token exchange failed (HTTP 403): access_denied", True),
    (503, "user_oauth refresh failed (HTTP 503)", False),
    (None, "user_oauth refresh failed to reach token endpoint: Connection refused", False),
])
def test_a_login_that_cannot_be_renewed_is_told(helper, status, text, told):
    """But not when only the connection or the server failed."""
    error = pytest.importorskip("anthropic").AnthropicError(text)
    error.status_code = status
    run, sentence = _with_a_login(helper, _raises(error))
    with pytest.raises(run.problem if told else type(error)):
        run.model.predict("Hello")
    assert run.said == ([sentence] if told else [])


def _write_profile(folder, monkeypatch, config=None, credentials=None):
    """A login profile of Anthropic's client. It refuses files that others can read."""
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(folder))
    folder.mkdir(mode=0o700)
    for name, content in (("configs", config and json.dumps(config)), ("credentials", credentials)):
        (folder / name).mkdir(mode=0o700)
        if content is not None:
            (folder / name / "default.json").write_text(content, encoding="utf-8")
            (folder / name / "default.json").chmod(0o600)


USER_LOGIN = {"authentication": {"type": "user_oauth"}}


@pytest.mark.parametrize("config, credentials", [
    ({"authentication": {"type": "unknown"}}, None), ({"authentication": {}}, None),
    ({"organization_id": "o", "authentication": {"type": "oidc_federation", "federation_rule_id": "f"}}, None),
    (USER_LOGIN, None), (USER_LOGIN, f"{{ {KEY}"), (USER_LOGIN, "{}"),
])
def test_a_login_profile_that_the_client_cannot_use_is_told(helper, tmp_path, monkeypatch, config, credentials):
    """The client accepts the profile at the start and fails at the first message, before it asks Anthropic."""
    anthropic = pytest.importorskip("anthropic")
    _write_profile(tmp_path / "login", monkeypatch, config, credentials)
    client = anthropic.Anthropic(base_url="http://127.0.0.1:9", max_retries=0)
    if not getattr(client, "credentials", None):
        pytest.skip("this version of Anthropic's client knows no login profile")
    run, sentence = _with_a_login(helper, lambda message: client.messages.create(
        model="a-model", max_tokens=9, messages=[{"role": "user", "content": message}]), client)
    with pytest.raises(run.problem) as caught:
        run.model.predict("Hello")
    assert run.said == [sentence]
    assert KEY not in "".join(traceback.format_exception(caught.value))


def test_a_key_with_a_space_at_its_end_is_not_shown(helper):
    """OpenAI's client puts the whole key in the cause of its error, and the log shows that."""
    assert helper(f"{KEY} ", _raises(None)).agent.config["nlp.openai.api_key"] == KEY

    def send(message):
        raise ConnectionError("Connection error.") from ValueError(f"Illegal header value b'Bearer {KEY} '")

    run = helper("YOUR-API-KEY", send, {"api_key": f"{KEY} "})
    with pytest.raises(run.problem) as caught:
        run.model.predict("Hello")
    assert run.said == [REFUSED_ELSEWHERE.format("api_key in the parameters of gpt-4o-mini")]
    assert KEY not in "".join(traceback.format_exception(caught.value))


def test_the_key_of_another_provider_is_not_the_missing_one(helper, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    run = helper(None, _raises(ProviderError(401)))
    assert run.agent.config["nlp.openai.api_key"] == "YOUR-API-KEY"
    with pytest.raises(run.problem):
        run.model.predict("Hello")
    assert run.said == [MISSING]


def test_replicate_takes_the_variable_before_config_yaml(tmp_path, monkeypatch):
    """So the YOUR-API-KEY that config.yaml still has does not say that the key is missing."""
    code = _generate(_agent("replicate"), tmp_path)
    loop = next(node for node in ast.parse(code).body if isinstance(node, ast.For))
    monkeypatch.setenv("REPLICATE_API_TOKEN", KEY)
    agent = SimpleNamespace(config={"nlp.replicate.api_key": "YOUR-API-KEY"})
    exec(compile(ast.Module([loop], []), "generated", "exec"), {"agent": agent, "os": os})
    assert agent.config == {"nlp.replicate.api_key": None}


def test_a_key_in_the_environment_is_still_used(helper, monkeypatch):
    """OpenAI's client reads OPENAI_API_KEY only when config.yaml has no key at all."""
    assert helper(None, _raises(ProviderError(401))).agent.config["nlp.openai.api_key"] == "YOUR-API-KEY"
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    run = helper(None, _raises(ConnectionError("no internet")))
    assert run.agent.config["nlp.openai.api_key"] is None
    with pytest.raises(ConnectionError):
        run.model.predict("Hello")


@pytest.mark.parametrize("provider, variable, value, used", [
    *((provider, "OPENAI_API_KEY", None, None) for provider in OPENAI_CLIENT),
    ("deepseek", "OPENAI_API_KEY", "", "YOUR-API-KEY"),  # OpenAI's client takes "" for a key, and not the variable
    ("deepseek", "OPENAI_API_KEY", KEY, KEY),
    ("deepseek", "ANTHROPIC_API_KEY", None, "YOUR-API-KEY"),
    ("anthropic", "OPENAI_API_KEY", None, "YOUR-API-KEY"),
    ("huggingface_api", "OPENAI_API_KEY", None, "YOUR-API-KEY"),
])
def test_a_variable_serves_the_providers_whose_client_reads_it(tmp_path, monkeypatch, provider, variable, value, used):
    """Without a value BAF passes no key, and the client of the provider looks for one itself."""
    monkeypatch.setenv(variable, KEY)
    loop = next(node for node in ast.parse(_generate(_agent(provider), tmp_path)).body if isinstance(node, ast.For))
    place = next(iter(ast.literal_eval(loop.iter.func.value)))
    agent = SimpleNamespace(config={place: value})
    exec(compile(ast.Module([loop], []), "generated", "exec"), {"agent": agent, "os": os})
    assert agent.config == {place: used}


def _no_profile():
    raise RuntimeError(f"Config file of {KEY} not found")


@pytest.mark.parametrize("client, value, used", [
    (lambda: {"auth_token": KEY}, None, None),  # ANTHROPIC_AUTH_TOKEN
    (lambda: {"credentials": object()}, None, None),  # a login profile
    (lambda: {"credentials": object()}, "", None),
    (lambda: {"credentials": object()}, KEY, KEY),
    (lambda: {"credentials": object()}, "YOUR-API-KEY", "YOUR-API-KEY"),
    (lambda: {}, None, "YOUR-API-KEY"),
    (_no_profile, None, "YOUR-API-KEY"),  # raised where BAF makes the client, it would stop the agent at its start
])
def test_anthropic_without_a_key_uses_the_login_its_client_has(tmp_path, monkeypatch, caplog, client, value, used):
    class Client(SimpleNamespace):
        def __init__(self):
            super().__init__(**{"api_key": None, "auth_token": None, **client()})

        def __enter__(self):
            return self

        def __exit__(self, *_error):
            pass

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=Client))
    code = _generate(_agent("anthropic", "openai"), tmp_path)
    loop = next(node for node in ast.parse(code).body if isinstance(node, ast.For))
    agent = SimpleNamespace(config={"nlp.anthropic.api_key": value, "nlp.openai.api_key": None})
    exec(compile(ast.Module([loop], []), "generated", "exec"),
         {"agent": agent, "os": os, "logging": logging, "__name__": "generated"})
    assert agent.config == {"nlp.anthropic.api_key": used, "nlp.openai.api_key": "YOUR-API-KEY"}
    assert caplog.messages == (["Anthropic's client cannot use its login: RuntimeError"] if client is _no_profile else [])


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
        assert f"for _place, _variable in {{'nlp.{section}.{field}': " in code


def test_an_agent_without_an_llm_has_none_of_it(tmp_path):
    code = _generate(_agent(), tmp_path)
    assert not any(name in code for name in KEY_FUNCTIONS)


def _reader(embeddings):
    agent = Agent("reader")
    agent.new_llm("local", provider="ollama", parameters={})
    # Chroma keeps one client per folder name in a process: no other test may start a RAG of this name.
    agent.new_rag(name="handbook", vector_store=RAGVectorStore(embedding_provider=embeddings),
                  splitter=RAGTextSplitter(splitter_type="recursive_character", chunk_size=1000, chunk_overlap=100),
                  llm_name="local")
    waiting, answering = agent.new_state("waiting", initial=True), agent.new_state("answering")
    answering.set_body(Body("answer", actions=[RAGReply("handbook")]))
    waiting.when_event(ReceiveTextEvent()).go_to(answering)
    answering.go_to(waiting)
    return agent


def test_a_rag_names_the_key_only_when_it_embeds_with_openai(tmp_path):
    assert "_tell_key_problems(handbook, 'OpenAI', 'openai', 'api_key')" in _generate(_reader("openai"), tmp_path / "a")
    assert "_KeyProblem" not in _generate(_reader("ollama"), tmp_path / "b")


class APIConnectionError(Exception):
    """As the clients of OpenAI and Anthropic name it."""


class TransportError(Exception):
    """As httpx names it, which the client of Replicate uses."""


READER = pytest.mark.parametrize("helper", [lambda: _reader("openai")], indirect=True, ids=["reader"])


@READER
@pytest.mark.parametrize("error", [
    ConnectionError("no internet"), type("ConnectError", (TransportError,), {})("no internet"),
    type("APITimeoutError", (APIConnectionError,), {})("Request timed out."),
])
def test_an_agent_with_documents_says_that_it_is_offline(helper, caplog, error):
    """A question to it had no answer at all. Its LLM is asked first, when the state reads intents. The log says why: a
    proxy or a certificate can be the reason, too."""
    run = helper(KEY, _raises(error))
    for ask in (run.model.intent_classification, run.model.predict):
        with pytest.raises(run.problem, match="no connection"):
            ask("Hello")
    assert run.said == [OFFLINE]
    assert caplog.messages == [f"No connection to OpenAI: {error!r}"] * 2


@READER
@pytest.mark.parametrize("error", [
    ConnectionError("not started"), APIConnectionError("not started"), ProviderError(401, "Unauthorized")])
def test_the_llm_of_a_rag_is_not_told_as_openai(helper, error):
    """It can run on another server, like Ollama. Only the documents are searched with OpenAI."""
    run = helper(KEY, lambda question: [])
    with pytest.raises(type(error), match=str(error)):
        run.model.run("When?", _raises(error))
    assert run.said == []
    run = helper(KEY, _raises(error))
    with pytest.raises(run.problem):
        run.model.run("When?", lambda question: "At nine")
    assert run.said == [REFUSED if isinstance(error, ProviderError) else OFFLINE]


@READER
@pytest.mark.parametrize("key, parameters, error, said", [
    ("YOUR-API-KEY", {}, ConnectionError("no internet"), [MISSING]),
    (KEY, {}, ConnectionError("The `authorization` header contains a line break"), [REFUSED]),
    (KEY, {}, ProviderError(429, "Rate limit reached"), []),
    (KEY, {}, FileNotFoundError("hours.pdf"), []),
    (KEY, {"base_url": "http://localhost:1234/v1"}, ConnectionError("not started"), []),  # this is not the internet
])
def test_an_agent_with_documents_tells_any_other_error_as_before(helper, key, parameters, error, said):
    run = helper(key, _raises(error), parameters)
    with pytest.raises(run.problem if said else type(error)):
        run.model.predict("Hello")
    assert run.said == said


def test_documents_that_were_not_indexed_are_at_the_next_question(tmp_path):
    """Without them the answer would look as if they say nothing. Two people can ask at once."""
    code = _generate(_reader("openai"), tmp_path)
    assert "        _index_at_question(handbook, './handbook')\n" in code.split("except _KeyProblem as _problem:")[1]
    part = [node for node in ast.parse(code).body if getattr(node, "name", "") == "_index_at_question"]
    module = {}
    exec(compile(ast.Module(part, []), "generated", "exec"), module)
    online, indexed = threading.Event(), []

    def load_pdfs(folder):
        if not online.is_set():
            raise ConnectionError("no internet")
        time.sleep(0.05)
        indexed.append(folder)

    rag = SimpleNamespace(load_pdfs=load_pdfs, run=lambda question, session=None: (question, session, [*indexed]))
    module["_index_at_question"](rag, "./handbook")
    with pytest.raises(ConnectionError):
        rag.run("When?")
    online.set()
    answers = []
    people = [threading.Thread(target=lambda: answers.append(rag.run("When?", session="1"))) for _ in range(3)]
    for person in people:
        person.start()
    for person in people:
        person.join(10)
    assert answers == [("When?", "1", ["./handbook"])] * 3


def test_only_an_agent_whose_documents_need_openai_tells_it(tmp_path):
    for name, agent in (("llm", _agent("openai")), ("local", _reader("ollama"))):
        code = _generate(agent, tmp_path / name)
        assert "no connection to" not in code and "_index_at_question" not in code


def _key_functions(code):
    """The names the key functions of the agent read from its module, and all that is written in them."""
    functions = (*KEY_FUNCTIONS, "_index_at_question") if "_index_at_question" in code else KEY_FUNCTIONS
    pending = [table for table in symtable.symtable(code, "generated", "exec").get_children()
               if table.get_name() in functions]
    assert len(pending) == len(functions)
    from_module, written = set(), set()
    while pending:
        table = pending.pop()
        pending += table.get_children()
        written |= set(table.get_identifiers())
        from_module |= {symbol.get_name() for symbol in table.get_symbols() if symbol.is_global()}
    return from_module, written


@pytest.mark.parametrize("make", [lambda: _agent("openai"), lambda: _reader("openai")])
def test_the_functions_read_no_name_a_state_may_have(tmp_path, make):
    """The states and intents are variables of the same file: with a state ``next``, ``next()`` there calls the state.
    A builtin the functions use has to be in their import from ``builtins``."""
    code = _generate(make(), tmp_path)
    assert _key_functions(code)[0] <= {"agent", "_KeyProblem", "__name__"}


@pytest.mark.parametrize("new", [Agent.new_state, Agent.new_intent])
@pytest.mark.parametrize("make", [_agent, _reader])
def test_the_functions_take_no_name_from_the_states_and_intents(tmp_path, make, new):
    """An agent that needs a key may have every name that the same agent on a local model may have."""
    written = _key_functions(_generate(make("openai"), tmp_path / "plain"))[1]
    names = sorted({*BUILTINS, *(name for name in written if not name.startswith("_"))})
    refused = {}
    for provider in ("openai", "ollama"):
        agent = make(provider)
        for name in names:
            new(agent, name)
        try:
            _generate(agent, tmp_path / provider)
            refused[provider] = []
        except ValueError as error:
            refused[provider] = re.findall(r"the (?:state|intent) '(\w+)' has the name", str(error))
    assert refused["openai"] == refused["ollama"]
    assert not {"next", "list", "set", "str"} & set(refused["openai"])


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


def test_the_key_of_another_provider_does_not_stop_the_agent_at_its_start(chat, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    assert chat(_agent("openai"), 1, "") == [MISSING]


@pytest.mark.parametrize("login, accepted, answer", [
    ("token", True, "Good day"), ("profile", True, "Good day"),
    ("token", False, BAD_LOGIN), ("profile", False, BAD_LOGIN),
    (None, False, MISSING_ANTHROPIC), ("empty folder", False, MISSING_ANTHROPIC),
])
def test_an_anthropic_agent_without_a_key_answers_with_another_login(
        chat, tmp_path, monkeypatch, capfd, caplog, login, accepted, answer):
    """The placeholder key kept Anthropic's client from its other logins."""
    anthropic = pytest.importorskip("anthropic")
    from anthropic.resources.messages import Messages
    if login != "token" and not hasattr(anthropic.Anthropic(auth_token="x"), "credentials"):
        pytest.skip("this version of Anthropic's client knows no login profile")

    def create(self, **given):
        used = self._client.auth_token or (self._client.credentials and self._client.credentials().token)
        assert used == (KEY if login in ("token", "profile") else None)
        if accepted:
            return SimpleNamespace(content=[SimpleNamespace(text="Good day")])
        raise anthropic.AuthenticationError(f"invalid key {used}", body=None, response=SimpleNamespace(
            request=None, status_code=401, headers={}))

    monkeypatch.setattr(Messages, "create", create)
    if login == "token":
        monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", KEY)
    elif login:
        profile = USER_LOGIN, json.dumps({"type": "oauth_token", "access_token": KEY})
        _write_profile(tmp_path / "login", monkeypatch, *(profile if login == "profile" else ()))
    assert chat(_agent("anthropic"), 1, "") == [answer]
    log = "".join(capfd.readouterr()) + caplog.text
    assert not any(part in log for part in (KEY[:8], KEY[-4:]))


@pytest.mark.parametrize("new", [Agent.new_state, Agent.new_intent])
def test_the_sentence_comes_in_an_agent_with_the_names_of_builtins(chat, new):
    agent = _agent("openai")
    for name in ("next", "list", "set", "str", "getattr", "setattr", "hasattr", "any", "map", "Exception"):
        new(agent, name)
    assert chat(agent, 1, KEY) == [REFUSED]


@pytest.mark.parametrize("fallback", ["I did not get that", None])  # None: BAF's own, "Sorry, I didn't get it"
def test_without_a_key_the_chat_of_an_agent_that_reads_intents_names_only_the_key(chat, fallback):
    assert chat(_greeter(fallback), 1) == [MISSING]


def test_with_a_refused_key_the_fallback_stays(chat):
    assert chat(_greeter(), 2, KEY) == [REFUSED, "I did not get that"]


@pytest.mark.parametrize("fallback", [LLMReply(llm_name="second"), CustomCodeAction(source=OWN_CODE)])
@pytest.mark.parametrize("parameters, answers", [({"api_key": KEY}, [MISSING, "An answer"]), ({}, [MISSING])])
def test_the_fallback_answers_with_a_second_llm_that_has_a_key(chat, monkeypatch, fallback, parameters, answers):
    from openai.resources.chat.completions import Completions
    refuse = Completions.create

    def create(self, **given):
        if self._client.api_key != KEY:
            return refuse(self, **given)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="An answer"))])

    monkeypatch.setattr(Completions, "create", create)
    agent = _with_a_second_llm(fallback, **parameters)
    agent.rags.clear()
    assert chat(agent, len(answers)) == answers


@pytest.mark.parametrize("score, answer", [(1.0, "Good day"), (0.0, "I did not get that")])
def test_with_a_key_the_answers_and_the_fallback_stay(chat, monkeypatch, score, answer):
    from openai.resources.chat.completions import Completions
    read = SimpleNamespace(message=SimpleNamespace(content=json.dumps({"hello": {"score": score}})))
    monkeypatch.setattr(Completions, "create", lambda self, **given: SimpleNamespace(choices=[read]))
    assert chat(_greeter(), 1, KEY) == [answer]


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
    (tmp_path / "handbook").mkdir()
    (tmp_path / "handbook" / "fines.pdf").write_bytes(b"%PDF-1.4")
    assert chat(_reader("openai"), 1) == [MISSING]
    assert f"The documents of handbook are not indexed. {MISSING}" in caplog.text


def test_a_rag_without_internet_starts_and_says_so(chat, tmp_path, monkeypatch, caplog):
    """It stopped at its start, because the embeddings first download the tokenizer of OpenAI."""
    pytest.importorskip("chromadb")
    tiktoken = pytest.importorskip("tiktoken")
    rag = pytest.importorskip("baf.nlp.rag.rag")
    from langchain_core.documents.base import Document
    from requests.exceptions import ConnectionError as NotConnected

    def offline(name):
        raise NotConnected("Failed to resolve 'openaipublic.blob.core.windows.net'")

    monkeypatch.setattr(tiktoken, "encoding_for_model", offline)
    monkeypatch.setattr(rag, "PyPDFLoader", lambda path: SimpleNamespace(
        load=lambda: [Document(page_content="Ten cents a day.")]))
    agent = _reader("openai")
    agent.rags[0].name = "leaflet"  # see _reader
    agent.states[1].body.actions[0].rag_db_name = "leaflet"
    (tmp_path / "leaflet").mkdir()
    (tmp_path / "leaflet" / "fines.pdf").write_bytes(b"%PDF-1.4")
    assert chat(agent, 1, KEY) == [OFFLINE]
    assert f"The documents of leaflet are not indexed. {OFFLINE}" in caplog.text


@pytest.mark.parametrize("error, reason", [("offline", "Connection error."), ("refused", "Unauthorized")])
def test_the_chat_does_not_blame_openai_for_the_llm_of_a_rag(chat, monkeypatch, capfd, error, reason):
    """The documents are searched with OpenAI, and Ollama is not started or refuses the question. The chat sent the
    user to their internet connection or their OpenAI key, and the log did not name Ollama."""
    pytest.importorskip("chromadb")
    openai = pytest.importorskip("openai")
    pytest.importorskip("baf.nlp.rag.rag")
    from langchain_community.embeddings import OpenAIEmbeddings
    from openai.resources.chat.completions import Completions

    def fail(self, **given):
        if error == "offline":
            raise openai.APIConnectionError(request=None)
        raise openai.AuthenticationError(reason, body=None, response=SimpleNamespace(
            request=None, status_code=401, headers={}))

    monkeypatch.setattr(OpenAIEmbeddings, "embed_query", lambda self, text: [0.5, 0.5])
    monkeypatch.setattr(Completions, "create", fail)
    agent = _reader("openai")
    agent.rags[0].name = f"notes_{error}"  # see _reader
    waiting, answering = agent.states
    answering.body.actions[0].rag_db_name = agent.rags[0].name
    after = agent.new_state("after")
    after.set_body(Body("ask_more", actions=[AgentReply("Anything else?")]))
    answering.transitions.clear()
    answering.go_to(after)
    after.go_to(waiting)
    assert chat(agent, 1, KEY) == ["Anything else?"]
    log = "".join(capfd.readouterr())
    assert reason in log and "llm_ollama.py" in log
