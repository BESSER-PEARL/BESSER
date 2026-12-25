"""An agent with no intent classifier set must still match its training sentences.

The default used to be ``LLMIntentClassifierConfiguration(llm_name="")`` even when
the agent had no LLM. BAF's LLM classifier then looks up ``_llms[""]``, swallows
the KeyError and predicts nothing, so every message, training sentences included,
got the fallback reply. Without an LLM the generator now emits BAF's classical
classifier.

``fixtures/library_template_agent_diagram.json`` is the AgentDiagram of the web
editor's "Library (Full Stack)" template
(``packages/webapp/src/main/templates/pattern/project/library_full_stack.json``
in BESSER-Web-Modeling-Editor): intents with training sentences, no LLM.
"""
import ast
import builtins
import copy
import importlib.util
import json
import logging
import pathlib
import re
import runpy
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

from besser.BUML.metamodel.state_machine.agent import (
    Agent, LLMIntentClassifierConfiguration, LLMOpenAI, SimpleIntentClassifierConfiguration,
)
from besser.generators.agents.baf_generator import BAFGenerator, GenerationMode
from besser.generators.docker_compose.docker_compose_generator import _a2a_descriptor_from_tags
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.agent_diagram_processor import (
    process_agent_diagram,
)

FIXTURE = pathlib.Path(__file__).parent.parent / "fixtures" / "library_template_agent_diagram.json"


def _library_agent():
    return process_agent_diagram(json.loads(FIXTURE.read_text(encoding="utf-8")))


def _generate(agent, output_dir, config=None):
    BAFGenerator(agent, output_dir=str(output_dir), config=config,
                 generation_mode=GenerationMode.CODE_ONLY).generate()
    return (output_dir / f"{agent.name}.py").read_text(encoding="utf-8")


def test_library_agent_without_llm_uses_classical_classifier(tmp_path, caplog):
    agent = _library_agent()
    assert not agent.llms and any(intent.training_sentences for intent in agent.intents)

    with caplog.at_level(logging.WARNING, logger="besser.generators.agents.baf_generator"):
        code = _generate(agent, tmp_path)

    assert "ic_config = SimpleIntentClassifierConfiguration()" in code
    assert "LLMIntentClassifierConfiguration(" not in code
    assert 'llm_name=""' not in code
    assert any("classical intent classifier" in record.getMessage() for record in caplog.records)
    assert "needs PyTorch" in (tmp_path / "readme.txt").read_text(encoding="utf-8")


def test_agent_with_llm_keeps_llm_classifier(tmp_path, caplog):
    agent = _library_agent()
    LLMOpenAI(agent=agent, name="gpt-4o-mini", parameters={})

    with caplog.at_level(logging.WARNING, logger="besser.generators.agents.baf_generator"):
        code = _generate(agent, tmp_path)

    assert 'ic_config = LLMIntentClassifierConfiguration(\n    llm_name="gpt-4o-mini",' in code
    assert "SimpleIntentClassifierConfiguration()" not in code
    assert not any("classical intent classifier" in record.getMessage() for record in caplog.records)
    assert "needs PyTorch" not in (tmp_path / "readme.txt").read_text(encoding="utf-8")


def test_llm_named_in_config_keeps_llm_classifier(tmp_path):
    code = _generate(_library_agent(), tmp_path, config={"llm": {"name": "gpt-4o"}})

    assert 'ic_config = LLMIntentClassifierConfiguration(\n    llm_name="gpt-4o",' in code
    assert "SimpleIntentClassifierConfiguration()" not in code


def test_explicit_classical_choice_is_not_the_fallback(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="besser.generators.agents.baf_generator"):
        code = _generate(_library_agent(), tmp_path, config={"intentRecognitionTechnology": "classical"})

    assert "framework='pytorch'" in code
    assert "SimpleIntentClassifierConfiguration()" not in code
    assert not any("classical intent classifier" in record.getMessage() for record in caplog.records)


HEADLESS_SCRIPT = textwrap.dedent("""
    import importlib, json, os, sys, torch
    os.chdir(sys.argv[1])
    sys.path.insert(0, sys.argv[1])
    agent = importlib.import_module(sys.argv[2]).agent
    torch.manual_seed(0)
    agent.train()
    engine = agent.nlp_engine
    results = []
    for state, classifier in engine._intent_classifiers.items():
        if type(classifier).__name__ == "LLMIntentClassifier":  # would call the LLM
            continue
        for intent in state.intents:
            for sentence in intent.training_sentences:
                best = engine.get_best_intent_prediction(classifier.predict(sentence))
                results.append([sentence, intent.name, best.intent.name if best else None])
        for message in sys.argv[3:]:
            best = engine.get_best_intent_prediction(classifier.predict(message))
            results.append([message, state.name, best.intent.name if best else None])
    print("RESULTS " + json.dumps(results))
""")


@pytest.mark.skipif(
    importlib.util.find_spec("baf") is None or importlib.util.find_spec("torch") is None,
    reason="running a generated agent needs besser-agentic-framework and torch",
)
def test_generated_library_agent_matches_its_training_sentences(tmp_path):
    agent = _library_agent()
    _generate(agent, tmp_path)

    completed = subprocess.run(
        [sys.executable, "-c", HEADLESS_SCRIPT, str(tmp_path), agent.name],
        capture_output=True, text=True, timeout=600, check=True,
    )

    line = next(line for line in completed.stdout.splitlines() if line.startswith("RESULTS "))
    results = json.loads(line[len("RESULTS "):])
    assert results
    assert [(sentence, expected) for sentence, expected, _ in results] == \
        [(sentence, predicted) for sentence, _, predicted in results]


CLASSICAL = SimpleIntentClassifierConfiguration()
LLM_BASED = LLMIntentClassifierConfiguration(llm_name="gpt-4o-mini", use_training_sentences=True)


def _agent_without_phrases(default=None, start=None, hello=None):
    """An agent whose states ``start`` and ``hello`` can have a classifier of their own; ``hello`` waits only then."""
    agent = Agent("Quiet")
    agent.default_ic_config = default
    if default or start or hello:
        LLMOpenAI(agent=agent, name="gpt-4o-mini", parameters={})
    greeting = agent.new_intent("Greeting", description="The user says hello")
    first, second = agent.new_state("start", initial=True, ic_config=start), agent.new_state("hello", ic_config=hello)
    first.when_intent_matched(greeting).go_to(second)
    if hello:
        second.when_intent_matched(greeting).go_to(first)
    else:
        second.go_to(first)
    return agent


STATES_WITH_THE_CLASSICAL_CLASSIFIER = {
    "on the state": {"start": CLASSICAL},
    "next to an LLM state": {"start": CLASSICAL, "hello": LLM_BASED},
    "after an LLM state": {"default": CLASSICAL, "start": LLM_BASED, "hello": CLASSICAL},
}


@pytest.mark.parametrize("config", [None, {"intentRecognitionTechnology": "classical"}])
def test_an_intent_without_a_phrase_is_known_by_its_name(config, tmp_path, caplog):
    """BAF ended with ``num_samples=0`` when it trained a state whose intents have no phrase."""
    with caplog.at_level(logging.WARNING, logger="besser.generators.agents.baf_generator"):
        code = _generate(_agent_without_phrases(), tmp_path, config=config)

    assert "Greeting = agent.new_intent('Greeting', [\n    'Greeting'," in code
    assert any("no training phrase: Greeting. Add phrases" in record.getMessage() for record in caplog.records)
    assert "\n- Greeting\n" in (tmp_path / "readme.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize("classifiers", STATES_WITH_THE_CLASSICAL_CLASSIFIER.values(),
                         ids=STATES_WITH_THE_CLASSICAL_CLASSIFIER)
def test_a_state_with_the_classical_classifier_knows_the_intent_by_its_name(classifiers, tmp_path, caplog):
    """The classifier of the state counts, not only the default one of the agent."""
    with caplog.at_level(logging.WARNING, logger="besser.generators.agents.baf_generator"):
        code = _generate(_agent_without_phrases(**classifiers), tmp_path)

    assert "Greeting = agent.new_intent('Greeting', [\n    'Greeting'," in code
    assert any("no training phrase: Greeting. Add phrases" in record.getMessage() for record in caplog.records)
    assert "\n- Greeting\n" in (tmp_path / "readme.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize("default, config", [(CLASSICAL, None), (None, {"intentRecognitionTechnology": "classical"})])
def test_a_state_with_the_llm_classifier_gets_no_invented_phrase(default, config, tmp_path, caplog):
    """Neither for its own intent nor for a global one, which BAF adds to the states that wait for the user."""
    agent = _agent_without_phrases(default=default, start=LLM_BASED)
    agent.new_state("helping").set_global(agent.new_intent("Help"))

    with caplog.at_level(logging.WARNING, logger="besser.generators.agents.baf_generator"):
        code = _generate(agent, tmp_path, config=config)

    assert "SimpleIntentClassifierConfiguration(\n" in code
    assert "Greeting = agent.new_intent('Greeting', [\n    ]," in code and "Help = agent.new_intent('Help', [\n    ])" in code
    assert "training phrase" not in code + caplog.text + (tmp_path / "readme.txt").read_text(encoding="utf-8")


def _phrases(code):
    """The training phrases of each intent in the generated agent."""
    return {call.args[0].value: [phrase.value for phrase in call.args[1].elts] for call in ast.walk(ast.parse(code))
            if isinstance(call, ast.Call) and getattr(call.func, "attr", "") == "new_intent"}


@pytest.mark.parametrize("name, phrases, known, words", [
    ("Say_goodbye", [], ["Say_goodbye"], "say goodbye"),
    ("Say_goodbye", [""], ["", "Say_goodbye"], "say goodbye"),
    ("Say_goodbye", ["bye"], ["bye"], None),
    ("_show__orders_", [], ["_show__orders_"], "show orders"),
    ("_private", [], ["_private"], "private"),
    ("Greeting", [], ["Greeting"], None),
    ("_", [], ["_"], None),
])
def test_an_intent_without_a_phrase_is_known_by_the_words_of_its_name(name, phrases, known, words, tmp_path):
    """The classifier learns only the name: with the words too, it would read messages for other intents differently."""
    agent = Agent("Quiet")
    start, elsewhere = agent.new_state("start", initial=True), agent.new_state("elsewhere")
    start.when_intent_matched(agent.new_intent(name, phrases)).go_to(elsewhere)
    start.when_intent_matched(agent.new_intent("Order", ["a pizza"])).go_to(start)
    elsewhere.when_intent_matched(agent.new_intent("Bye", ["say goodbye"])).go_to(start)

    code = _generate(agent, tmp_path)

    assert _phrases(code) == {name: known, "Order": ["a pizza"], "Bye": ["say goodbye"]}
    assert (f"\n_know_by_words({ {name: words} })\n" in code) is bool(words)
    assert ("_know_by_words" in code) is bool(words)


def _agent_with_a_rival(name, phrase, where="start", fragment=None):
    """An agent whose start waits for ``name`` and ``Say_goodbye``, both without a phrase. The intent ``Rival`` with
    ``phrase``, in which ``fragment`` is a parameter, is awaited in the state ``where``, or is the intent of a global
    state."""
    agent = Agent("Quiet")
    agent.default_ic_config = CLASSICAL
    LLMOpenAI(agent=agent, name="gpt-4o-mini", parameters={})
    start = agent.new_state("start", initial=True)
    states = {"start": start, "elsewhere": agent.new_state("elsewhere"),
              "asks the LLM": agent.new_state("asking", ic_config=LLM_BASED)}
    bare, rival = agent.new_intent(name), agent.new_intent("Rival", [phrase, "something else"])
    if fragment:
        rival.parameter("what", fragment, agent.new_entity("thing", entries={fragment: [], "pasta": []}))
    start.when_intent_matched(bare).go_to(start)
    start.when_intent_matched(agent.new_intent("Say_goodbye")).go_to(start)
    if where == "global":
        agent.new_state("helping").set_global(rival)
    else:
        states[where].when_intent_matched(rival).go_to(start)
    states["asks the LLM"].when_intent_matched(bare).go_to(start)
    return agent


# The name of an intent without a phrase, a phrase of another intent of the state, the parameter in it, and whether the
# words of the name could be that phrase.
RIVALS = [
    ("Show_book", "show books", None, True),
    ("Show_book", "Show book!", None, True),
    ("Show_book", "Show books?", None, True),
    ("Whats_new", "What's new?", None, True),
    ("Check_in_now", "check-in now", None, True),
    ("Order_pizza", "order pizza", "pizza", True),
    ("Order_pasta", "Order pizzas, please?", "pizzas", False),
    ("Order_pasta_please", "Order pizzas, please?", "pizzas", True),
    ("Show_book", "show all books", None, False),
    ("I_do_know", "I don't know", None, False),
    ("Show_book", "pizza", "pizza", False),
]


@pytest.mark.parametrize("name, phrase, fragment, taken", RIVALS)
def test_words_that_could_be_a_phrase_of_another_intent_are_left_to_it(
        name, phrase, fragment, taken, tmp_path, monkeypatch):
    """The function of the generated agent, with a stand-in for BAF that reads "books" like "book", as BAF does."""
    code = _generate(_agent_with_a_rival(name, phrase, fragment=fragment), tmp_path)
    parts = [node for node in ast.parse(code).body if "_know_by_words" in ast.unparse(node)]
    assert len(parts) == 2
    for module, stand_in in {
        "baf.nlp.preprocessing.text_preprocessing": SimpleNamespace(
            process_text=lambda text, engine: " ".join(word.rstrip("s") for word in text.split())),
        "baf.nlp.utils": SimpleNamespace(
            replace_value_in_sentence=lambda text, value, new: re.sub(rf"\b{re.escape(value)}\b", new, text, count=1)),
    }.items():
        monkeypatch.setitem(sys.modules, module, stand_in)

    parameters = [SimpleNamespace(fragment=fragment)] if fragment else []
    intents = [SimpleNamespace(name=intent, training_sentences=phrases, parameters=parameters)
               for intent, phrases in _phrases(code).items()]
    classifier = SimpleNamespace(
        predict=lambda message: [SimpleNamespace(intent=intent, score=.2) for intent in intents])
    state = type("State", (), {"intents": intents, "ic_config": SimpleIntentClassifierConfiguration()})()
    engine = SimpleNamespace(_intent_classifiers={})
    engine.initialize = lambda: engine._intent_classifiers.update({state: classifier})
    a_state_of_that_name = dict.fromkeys(name for name in dir(builtins) if not name.startswith("_"))
    exec(compile(ast.Module(parts, []), "generated", "exec"), {  # pylint: disable=exec-used
        **a_state_of_that_name, "agent": SimpleNamespace(nlp_engine=engine),
        "SimpleIntentClassifierConfiguration": SimpleIntentClassifierConfiguration})
    engine.initialize()

    def scores(message):
        return {prediction.intent.name: prediction.score for prediction in classifier.predict(message)}

    as_before = dict.fromkeys([name, "Rival", "Say_goodbye"], .2)
    assert scores(name.replace("_", " ")) == (as_before if taken else {**dict.fromkeys(as_before, 0), name: 1})
    assert scores("Say goodbye!") == {**dict.fromkeys(as_before, 0), "Say_goodbye": 1}
    assert scores("please say goodbye") == as_before


@pytest.mark.parametrize("name, phrase, fragment, where, language, taken", [
    *[(name, phrase, fragment, "start", "en", taken) for name, phrase, fragment, taken in RIVALS],
    ("Show_book", "show books", None, "global", "en", True),
    ("Buch_zeigen", "Bücher zeigen", None, "start", "de", True),
    ("Buch_zeigen", "Bücher zeigen", None, "start", "german", True),
    ("Buch_zeigen", "Bücher zeigen", None, "start", "en", False),
    ("Show_book", "show books", None, "elsewhere", "en", False),
    ("Show_book", "show books", None, "asks the LLM", "en", False),
])
@pytest.mark.parametrize("personalized", [False, True])
def test_only_the_words_of_a_name_are_read_differently_than_by_baf(
        name, phrase, fragment, where, language, taken, personalized, tmp_path, monkeypatch):
    pytest.importorskip("baf.core.agent")
    pytest.importorskip("torch")
    # Another test may have changed the home folder while NLTK was imported.
    data = importlib.import_module("nltk.data")
    monkeypatch.setattr(data, "path", [str(pathlib.Path.home() / "nltk_data"), *data.path])
    agent = _agent_with_a_rival(name, phrase, where, fragment)
    variant = {"personalizationMapping": [
        {"name": "Young", "agent_model": copy.deepcopy(agent), "configuration": {}}]}
    _generate(agent, tmp_path, config=variant if personalized else None)
    config = tmp_path / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8").replace("language: en", f"language: {language}"),
                      encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    generated = runpy.run_path("Quiet.py")["agent"]
    generated._init_global_states()
    generated.nlp_engine.initialize()
    generated.nlp_engine.ner.train()
    classifiers = {state.name: classifier for state, classifier in generated.nlp_engine._intent_classifiers.items()}

    for suffix in ["", "_Young"] if personalized else [""]:
        classifier = classifiers["start" + suffix]

        def answers(message, predict):
            return {prediction.intent.name: float(prediction.score) for prediction in predict(message)}

        def by_baf(message):
            return answers(message, lambda text: type(classifier).predict(classifier, text))

        words = name.replace("_", " ")
        for message, expected in {words: None if taken else name, words.lower() + "?": None if taken else name,
                                  "say goodbye": "Say_goodbye", phrase: None, "something else": None,
                                  "say something": None, "goodbye": None}.items():
            assert answers(message, classifier.predict) == (
                {intent: float(intent == expected + suffix) for intent in by_baf(message)} if expected
                else by_baf(message)), message


def _agent_with_help(default, connect, profiles=(), **classifiers):
    """An agent with a global state ``helping``, whose intent ``Get_help`` has no phrase, and the options to generate it
    with. The states other than ``start`` wait for something only when ``connect`` says so."""
    agent = Agent("Quiet")
    agent.default_ic_config = default
    LLMOpenAI(agent=agent, name="gpt-4o-mini", parameters={})
    states = [agent.new_state(name, initial=name == "start", ic_config=classifiers.get(name))
              for name in ("start", "hello", "helping", "more")]
    states[0].when_intent_matched(agent.new_intent("Greeting", ["hi"])).go_to(states[1])
    states[2].set_global(agent.new_intent("Get_help"))
    connect(*states)
    config = {"personalizationMapping": [
        {"name": profile, "agent_model": copy.deepcopy(agent), "configuration": {}} for profile in profiles]}
    return agent, {"config": config if profiles else None}


def _agent_that_sends():
    """A state that sends to another agent waits too, although it goes on by itself."""
    agent, options = _agent_with_help(
        LLM_BASED, lambda start, hello, helping, more: hello.go_to(start), hello=CLASSICAL)
    agent._a2a = {"inbound": [], "outbound": [{"peer": "Peer", "flow": "order", "state": "hello"}]}
    return agent, {**options, "a2a_descriptor": _a2a_descriptor_from_tags(agent, {"quiet", "peer"})}


def _unconnected(*states):
    pass


def _back_to_start(start, hello, helping, more):
    hello.go_to(start)
    more.go_to(start)


def _help_waits_for_a_file(start, hello, helping, more):
    helping.when_file_received("application/pdf").go_to(start)


def _help_leads_on(start, hello, helping, more):
    helping.when_no_intent_matched().go_to(more)
    more.when_no_intent_matched().go_to(start)


def _help_goes_on(start, hello, helping, more):
    _back_to_start(start, hello, helping, more)
    helping.go_to(more)


# Whether a state with the classical classifier reads the intent of a global state, for each agent.
GLOBAL_INTENTS = {
    "a state that waits": (lambda: _agent_with_help(CLASSICAL, _unconnected), True),
    "only an LLM state": (lambda: _agent_with_help(CLASSICAL, _unconnected, start=LLM_BASED), False),
    "only LLM states of a variant": (
        lambda: _agent_with_help(CLASSICAL, _back_to_start, ["Young"], start=LLM_BASED), False),
    "a state that only switches the profile": (
        lambda: _agent_with_help(LLM_BASED, _unconnected, ["Young"], hello=CLASSICAL), True),
    "the global state itself": (
        lambda: _agent_with_help(LLM_BASED, _help_waits_for_a_file, helping=CLASSICAL), False),
    "its copy in a variant": (
        lambda: _agent_with_help(LLM_BASED, _help_waits_for_a_file, ["Young"], helping=CLASSICAL), True),
    "its copy that waits for nothing": (
        lambda: _agent_with_help(LLM_BASED, _unconnected, ["Young"], helping=CLASSICAL), False),
    "its copy that switches the profile": (
        lambda: _agent_with_help(LLM_BASED, _unconnected, ["Young", "Old"], helping=CLASSICAL), True),
    "a state the global one leads to": (lambda: _agent_with_help(CLASSICAL, _help_leads_on, start=LLM_BASED), False),
    "the router to the variants": (
        lambda: _agent_with_help(CLASSICAL, _help_goes_on, ["Young"], start=LLM_BASED), True),
    "a state that sends to an agent": (_agent_that_sends, True),
}


@pytest.mark.parametrize("make, read", GLOBAL_INTENTS.values(), ids=GLOBAL_INTENTS)
def test_a_global_intent_gets_a_phrase_when_the_classical_classifier_reads_it(make, read, tmp_path, caplog):
    agent, options = make()
    with caplog.at_level(logging.WARNING, logger="besser.generators.agents.baf_generator"):
        BAFGenerator(agent, output_dir=str(tmp_path), generation_mode=GenerationMode.CODE_ONLY, **options).generate()

    known = ["Get_help"] if read else []
    assert _phrases((tmp_path / "Quiet.py").read_text(encoding="utf-8"))["Get_help"] == known
    assert ("no training phrase: Get_help." in caplog.text) is read
    assert ("\n- Get_help\n" in (tmp_path / "readme.txt").read_text(encoding="utf-8")) is read


@pytest.mark.parametrize("make, read", GLOBAL_INTENTS.values(), ids=GLOBAL_INTENTS)
def test_baf_gives_the_global_intents_to_the_same_states(make, read, tmp_path, monkeypatch):
    pytest.importorskip("baf.core.agent")
    agent, options = make()
    BAFGenerator(agent, output_dir=str(tmp_path), generation_mode=GenerationMode.CODE_ONLY, **options).generate()
    monkeypatch.chdir(tmp_path)
    generated = runpy.run_path("Quiet.py")["agent"]
    generated._init_global_states()  # what its start does before the training

    assert read is any(intent.name == "Get_help" for state in generated.states for intent in state.intents
                       if type(state.ic_config).__name__ == "SimpleIntentClassifierConfiguration")


def test_the_llm_classifier_gets_no_invented_phrase(tmp_path, caplog):
    """It reads the description of the intent, so an agent without phrases works."""
    agent = _agent_without_phrases()
    LLMOpenAI(agent=agent, name="gpt-4o-mini", parameters={})

    with caplog.at_level(logging.WARNING, logger="besser.generators.agents.baf_generator"):
        code = _generate(agent, tmp_path)

    assert "Greeting = agent.new_intent('Greeting', [\n    ]," in code
    assert "training phrase" not in code + caplog.text + (tmp_path / "readme.txt").read_text(encoding="utf-8")


def test_an_intent_the_classifier_never_reads_gets_no_phrase(tmp_path, caplog):
    """One that no state waits for, and one that only another agent sends (A2A), which BAF leaves out of the training."""
    agent = _agent_without_phrases()
    agent.new_intent("Other")
    agent._a2a = {"outbound": [], "inbound": [
        {"peer": "Peer", "flow": "order", "source_state": "start", "target_state": "hello", "intent": "Greeting"}]}

    BAFGenerator(agent, output_dir=str(tmp_path), config={"intentRecognitionTechnology": "classical"},
                 a2a_descriptor=_a2a_descriptor_from_tags(agent, {"quiet", "peer"})).generate()

    code = (tmp_path / "Quiet.py").read_text(encoding="utf-8")
    assert "Greeting = agent.new_intent('Greeting', [\n    ]," in code
    assert "Other = agent.new_intent('Other', [\n    ])" in code
    assert "training phrase" not in caplog.text


@pytest.mark.skipif(
    importlib.util.find_spec("baf") is None or importlib.util.find_spec("torch") is None,
    reason="running a generated agent needs besser-agentic-framework and torch",
)
@pytest.mark.parametrize("classifiers", [{}, *STATES_WITH_THE_CLASSICAL_CLASSIFIER.values()],
                         ids=["as fallback", *STATES_WITH_THE_CLASSICAL_CLASSIFIER])
def test_an_agent_without_phrases_trains(classifiers, tmp_path):
    _generate(_agent_without_phrases(**classifiers), tmp_path)

    completed = subprocess.run([sys.executable, "-c", HEADLESS_SCRIPT, str(tmp_path), "Quiet"],
                               capture_output=True, text=True, timeout=600, check=False)

    assert completed.returncode == 0, completed.stderr
    assert 'RESULTS [["Greeting", "Greeting", "Greeting"]]' in completed.stdout


@pytest.mark.skipif(
    importlib.util.find_spec("baf") is None or importlib.util.find_spec("torch") is None,
    reason="running a generated agent needs besser-agentic-framework and torch",
)
@pytest.mark.parametrize("case", ["a state that only switches the profile", "its copy in a variant"])
def test_a_personalized_agent_understands_the_words_of_a_global_intent(case, tmp_path):
    """BAF ended with ``num_samples=0``."""
    agent, options = GLOBAL_INTENTS[case][0]()
    _generate(agent, tmp_path, **options)

    completed = subprocess.run([sys.executable, "-c", HEADLESS_SCRIPT, str(tmp_path), "Quiet", "get help"],
                               capture_output=True, text=True, timeout=600, check=False)

    assert completed.returncode == 0, completed.stderr
    assert re.search(r'\["get help", "\w+", "Get_help"\]', completed.stdout)


@pytest.mark.skipif(
    importlib.util.find_spec("baf") is None or importlib.util.find_spec("torch") is None,
    reason="running a generated agent needs besser-agentic-framework and torch",
)
@pytest.mark.parametrize("name, phrase, fragment, message", [
    ("Show_book", "show books", None, "show books"),
    ("Show_book", "Show books?", None, "show books"),
    ("I_do_know", "I don't know", None, "I don't know"),
    ("Order_pizza", "order pizza", "pizza", "order pizza"),
    ("Order_pizza", "order pizza", "pizza", "order pasta"),
    ("Pizza_menu", "order pizza", "pizza", "order pizza"),
])
@pytest.mark.parametrize("where", ["start", "global"])
def test_a_phrase_reaches_its_intent_and_not_one_whose_name_has_its_words(
        name, phrase, fragment, message, where, tmp_path):
    """"show books" went to ``Show_book``, which the state waits for first, and "order pizza" to ``Pizza_menu``."""
    _generate(_agent_with_a_rival(name, phrase, where, fragment), tmp_path)

    completed = subprocess.run(
        [sys.executable, "-c", HEADLESS_SCRIPT, str(tmp_path), "Quiet", message, "say goodbye", name],
        capture_output=True, text=True, timeout=600, check=False)

    assert completed.returncode == 0, completed.stderr
    results = json.loads(next(line for line in completed.stdout.splitlines() if line.startswith("RESULTS "))[8:])
    for expected in [[message, "start", "Rival"], ["say goodbye", "start", "Say_goodbye"], [name, "start", name]]:
        assert expected in results


@pytest.mark.skipif(
    importlib.util.find_spec("baf") is None or importlib.util.find_spec("torch") is None,
    reason="running a generated agent needs besser-agentic-framework and torch",
)
def test_two_names_that_differ_by_an_ending_are_both_known_by_their_words(tmp_path):
    agent = Agent("Quiet")
    start = agent.new_state("start", initial=True)
    for name in ("View_order", "View_orders"):
        start.when_intent_matched(agent.new_intent(name)).go_to(start)
    _generate(agent, tmp_path)

    completed = subprocess.run(
        [sys.executable, "-c", HEADLESS_SCRIPT, str(tmp_path), "Quiet", "view order", "view orders"],
        capture_output=True, text=True, timeout=600, check=False)

    assert completed.returncode == 0, completed.stderr
    for name in ("View_order", "View_orders"):
        assert f'["{name}", "{name}", "{name}"]' in completed.stdout
        assert f'["{name.replace("_", " ").lower()}", "start", "{name}"]' in completed.stdout
