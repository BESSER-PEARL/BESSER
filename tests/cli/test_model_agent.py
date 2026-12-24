"""``besser model`` on a conversational agent: each operation, on the two ways an agent file is written.

``besser new`` gives a state's actions to ``Body(...)``; ``besser convert`` adds them one statement each and
runs a function through a ``CustomCodeAction``. The model left is read back with ``besser info --json``.
"""

import argparse
import difflib

import pytest

from besser.cli.starters import starter_source

STARTER = starter_source("agent", "model.py")

# As besser convert writes an agent: statements, a comment over each state, the project last.
CONVERTED = '''\
from besser.BUML.metamodel.state_machine.state_machine import Body, CustomCodeAction
from besser.BUML.metamodel.state_machine.agent import Agent, AgentReply
from besser.BUML.metamodel.project import Project
from besser.BUML.metamodel.structural import Metadata

agent = Agent('LibraryAgent')

# INTENTS
greeting = agent.new_intent('greeting', [
    'Hi',
    'Hello',
],
)
borrow_book = agent.new_intent('borrow_book', [
    'How do I borrow a book?',
],
)

default_llm = None

# STATES
idle = agent.new_state('idle', initial=True)
welcome = agent.new_state('welcome')
borrowing = agent.new_state('borrowing')

# idle state
idle_fallback_body = Body('idle_fallback_body')
idle_fallback_body.add_action(AgentReply('Sorry?'))

idle.set_fallback_body(idle_fallback_body)
idle.when_intent_matched(greeting).go_to(welcome)

idle.when_intent_matched(borrow_book).go_to(borrowing)

# welcome state
welcome_body = Body('welcome_body')
welcome_body.add_action(AgentReply('Hello!'))

welcome.set_body(welcome_body)
welcome.go_to(idle)

# borrowing state
def borrowing_body(session):
    session.reply("Show your card.")
CustomCodeAction_borrowing = CustomCodeAction(callable=borrowing_body)
borrowing_body = Body('borrowing_body')
borrowing_body.add_action(CustomCodeAction_borrowing)

borrowing.set_body(borrowing_body)
borrowing.go_to(idle)

project = Project(name="model", models=[agent], owner="Unknown", metadata=Metadata(description="None"))
'''

BOTH = pytest.mark.parametrize("source", [STARTER, CONVERTED], ids=["starter", "converted"])

DOMAIN = '''\
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType

idle = Class(name="idle", attributes={Property(name="title", type=StringType)})
book = Class(name="Book", attributes={Property(name="title", type=StringType)})
library_model = DomainModel(name="Library", types={idle, book})
'''


@pytest.fixture
def besser(besser_in_process):
    return besser_in_process


@pytest.fixture
def edit(besser, tmp_path):
    """Write ``source`` to model.py, run the operations on it as a batch, and return the run and the new text."""
    def run(source, *operations, output=None):
        (tmp_path / "model.py").write_text(source, encoding="utf-8")
        result = besser("model", "batch", "-", stdin="\n".join(operations), output=output)
        return result, (tmp_path / "model.py").read_text(encoding="utf-8")
    return run


@pytest.fixture
def agent_of(besser):
    """The agent of model.py as ``besser info --json`` gives it, its states by name."""
    def read(path="model.py"):
        models = besser("info", path, "--json").json["models"]
        agent = next(model for model in models if model["kind"] == "agent")["agent"]
        return {**agent, "states": {state["name"]: state for state in agent["states"]}}
    return read


def _added_and_removed(before, after):
    diff = list(difflib.ndiff(before.splitlines(), after.splitlines()))
    return [line[2:] for line in diff if line.startswith("+ ")], [line[2:] for line in diff if line.startswith("- ")]


@BOTH
def test_a_new_topic_is_an_intent_a_state_and_its_transitions(edit, agent_of, source):
    run, text = edit(source, 'add-intent returns "How do I return a book?" "I want to give a book back"',
                     'add-state returning --reply "Use the box."', "add-transition idle returning --intent returns",
                     "add-transition returning idle")

    assert run.returncode == 0, run.stderr
    assert run.stderr == ""  # the state is reached once the batch is done: no warning
    added, removed = _added_and_removed(source, text)
    assert removed == []
    assert 'returning_body = Body(name="returning_body", actions=[AgentReply(message="Use the box.")])' in added
    agent = agent_of()
    assert agent["intents"][-1] == {"name": "returns", "description": None, "training_sentences": [
        "How do I return a book?", "I want to give a book back"]}
    assert agent["states"]["returning"] == {
        "name": "returning", "initial": False, "replies": ['"Use the box."'], "fallback": [],
        "transitions": [{"to": "idle", "trigger": "at once"}]}
    assert {"to": "returning", "trigger": "on returns"} in agent["states"]["idle"]["transitions"]


@BOTH
def test_sentences_are_added_beside_those_written_or_replace_them(edit, agent_of, source):
    _, text = edit(source, 'add-sentences greeting "Hey" "Hi"')
    added, removed = _added_and_removed(source, text)
    assert '"Hey"' in added[-1] and len(removed) == (1 if source is STARTER else 0)
    assert agent_of()["intents"][0]["training_sentences"][-2:] == [*(["Good morning"] if source is STARTER else ["Hello"]), "Hey"]

    run, _ = edit(text, 'set-sentences greeting "Yo"')
    assert run.stdout == "model.py: intent 'greeting' now has 1 training sentence\n"
    assert agent_of()["intents"][0]["training_sentences"] == ["Yo"]


@BOTH
def test_replies_are_replaced_added_and_removed(edit, agent_of, source):
    _, text = edit(source, 'set-reply welcome "Welcome {name}" --session-vars', 'add-reply welcome "Pick" --options A B',
                   'add-reply idle "Again?" --fallback')
    states = agent_of()["states"]
    assert states["welcome"]["replies"] == ['"Welcome {name}"', 'options "Pick" A | B']
    assert len(states["idle"]["fallback"]) == 2
    assert text.count("welcome_body = ") == 1 and "welcome_body_2" not in text

    edit(text, "remove-reply welcome")
    assert agent_of()["states"]["welcome"]["replies"] == []


def test_the_text_of_a_reply_can_follow_an_option(edit, agent_of):
    """argparse leaves the text over up to Python 3.11: a session's batch of 18 lines failed on it."""
    edit(STARTER, 'set-reply idle --fallback "Only the library."')
    assert agent_of()["states"]["idle"]["fallback"] == ['"Only the library."']
    from besser.cli.main import _take_options

    args = argparse.Namespace(text=None)
    assert _take_options("set-reply", args, ["Only the library."]) == [] and args.text == "Only the library."
    assert _take_options("set-reply", args, ["again"]) == ["again"]


@BOTH
def test_replacing_a_function_takes_it_along_and_says_so(edit, agent_of, source):
    run, text = edit(source, 'set-reply borrowing "Show your card."')

    assert "removed the function borrowing_body(), which only that body ran" in run.stderr
    assert "def borrowing_body" not in text and "CustomCodeAction_borrowing" not in text
    assert agent_of()["states"]["borrowing"]["replies"] == ['"Show your card."']


def test_a_function_another_state_runs_stays(edit):
    shared = STARTER + '\nwelcome.set_fallback_body(Body(name="again", callable=borrowing_body))\n'
    run, text = edit(shared, 'set-reply borrowing "Show your card."')

    assert run.returncode == 0 and "def borrowing_body" in text


@BOTH
def test_code_runs_in_a_state_and_decides_a_transition(edit, agent_of, source):
    run, text = edit(source, r'add-reply welcome --code "def save(session):\n    session.set(\"seen\", True)"',
                     "remove-transition welcome idle" if source is CONVERTED else "# the starter's waits already",
                     'add-transition welcome borrowing --condition "def seen(session): return session.get(\'seen\')"')

    assert run.returncode == 0, run.stderr
    assert "def save(session):\n    session.set(\"seen\", True)\n" in text
    assert "def seen(session):\n    return session.get('seen')\n" in text  # one line becomes two
    welcome = agent_of()["states"]["welcome"]
    assert welcome["replies"][-1] == "code save()"
    assert welcome["transitions"][-1] == {"to": "borrowing", "trigger": "when seen()"}


@pytest.mark.parametrize("options, trigger", [
    ("--no-match", "when no intent matches"),
    ('--when "age >= 18"', "when age >= 18"),
    ('--when "plan == pro"', "when plan == 'pro'"),
    ("--on-file application/pdf", "on a file of type application/pdf"),
    ("--on-file", "on a file"),
])
def test_the_triggers_of_a_transition(edit, agent_of, options, trigger):
    run, _ = edit(STARTER, f"add-transition idle welcome {options}")

    assert run.stdout == f"model.py: added transition idle -> welcome {trigger}\n"
    assert agent_of()["states"]["idle"]["transitions"][-1] == {"to": "welcome", "trigger": trigger}


@BOTH
def test_removing_an_intent_takes_its_transitions_and_names_what_is_left_alone(edit, agent_of, source):
    run, text = edit(source, "remove borrow_book")

    assert "removed intent 'borrow_book' and the transitions idle -> borrowing" in run.stdout
    assert "no transition leads to state 'borrowing'" in run.stderr
    assert "borrow_book" not in text
    assert "on borrow_book" not in str(agent_of()["states"])


@BOTH
def test_removing_a_state_takes_its_statements_and_the_transitions_to_it(edit, agent_of, source):
    run, text = edit(source, "remove borrowing")

    assert run.returncode == 0, run.stderr
    assert "borrowing" not in text.replace("asked_to_borrow", "").split('"""', 2)[-1].replace("opening hours or borrowing", "")
    assert "borrowing" not in agent_of()["states"]


@BOTH
def test_a_renamed_state_and_intent_are_renamed_where_they_are_used(edit, agent_of, source):
    _, text = edit(source, "rename welcome hello", "rename borrow_book loan", "rename LibraryAgent Librarian")

    assert "welcome" not in text and "borrow_book" not in text
    assert "hello_body" in text and ("# hello state" in text) is (source is CONVERTED)
    states = agent_of()["states"]
    assert {"to": "hello", "trigger": "on greeting"} in states["idle"]["transitions"]
    assert {"to": "borrowing", "trigger": "on loan"} in states["idle"]["transitions"]


@BOTH
def test_another_state_becomes_the_initial_one(edit, agent_of, source):
    run, _ = edit(source, "set-initial welcome")

    assert run.returncode == 0, run.stderr
    assert [name for name, state in agent_of()["states"].items() if state["initial"]] == ["welcome"]
    assert list(agent_of()["states"])[0] == "welcome"  # BAF takes the first state created
    assert "is the initial state" in edit(STARTER, "remove idle")[0].stderr


@BOTH
def test_llms_and_the_replies_that_ask_them(edit, agent_of, source):
    run, text = edit(source, "add-llm gpt-4o-mini", "add-llm qwen3:8b --provider ollama --parameter temperature=0.2",
                     'add-reply welcome "Be kind" --as chat --llm qwen3:8b --save-as tip', "set-default-llm qwen3:8b",
                     "set-option qwen3:8b parameters.num_ctx=8192", "rename gpt-4o-mini gpt-4o")

    assert run.returncode == 0, run.stderr
    agent = agent_of()
    assert agent["llms"] == [
        {"name": "gpt-4o", "provider": "openai", "parameters": {}, "default": False},
        {"name": "qwen3:8b", "provider": "ollama", "parameters": {"temperature": 0.2, "num_ctx": 8192}, "default": True},
    ]
    assert agent["states"]["welcome"]["replies"][-1] == 'chat "Be kind" (qwen3:8b), saved as tip'
    assert "default_llm = None" not in text
    refused, _ = edit(text, "remove qwen3:8b")
    assert refused.returncode == 1 and "references LLM 'qwen3:8b'" in refused.stderr


def test_a_reasoning_state_with_what_it_uses(edit, agent_of, besser):
    run, _ = edit(
        STARTER, "add-llm gpt-4o-mini", 'add-reasoning-state helper --prompt "Help." --max-steps 5',
        "add-transition welcome helper --no-match", "add-transition helper helper --no-match", r'''add-tool --code "def find(title: str):\n    '''
        r"""'''Find a book.'''\n    return title" """.strip(), r'add-skill polite "# Politeness\nSay please."',
        'add-workspace docs ./docs --read-only --description "The manuals"', "add-rag manuals",
        'add-reply welcome "Only from these" --rag manuals', "set-option helper max_steps=12 system_prompt=Assist.")

    assert run.returncode == 0, run.stderr
    assert run.stderr == ""
    agent = agent_of()
    assert agent["states"]["helper"]["reasoning"] == {"llm": "gpt-4o-mini", "max_steps": 12, "system_prompt": "Assist."}
    assert agent["tools"] == [{"name": "find", "description": "Find a book."}]
    assert agent["workspaces"] == [{"name": "docs", "path": "./docs", "writable": False}]
    assert agent["states"]["welcome"]["replies"][-1] == 'rag "Only from these" (manuals)'
    generated = besser("generate", "agent", "model.py", "-o", "out")
    assert generated.returncode == 0, generated.stderr


def test_every_kind_of_reply_generates_python(edit, besser, tmp_path):
    run, _ = edit(
        STARTER, "add-llm openai/gpt-4o --provider openrouter", "add-rag manuals",
        'add-reply welcome "**Hi**" --as markdown', 'add-reply welcome "<b>Hi</b>" --as html',
        'add-reply welcome "Hi" --as speech', "add-reply welcome --options Yes No", "add-reply welcome --as llm",
        'add-reply welcome "Kindly" --as chat --llm openai/gpt-4o', "add-reply welcome --rag manuals",
        "add-reply welcome --as db", 'add-reply welcome --sql "SELECT 1"', "add-reply welcome https://example.org --as web",
        'add-transition welcome idle --when "age >= 18"')

    assert run.returncode == 0, run.stderr
    assert besser("generate", "agent", "model.py", "-o", "out").returncode == 0
    code = (tmp_path / "out" / "LibraryAgent.py").read_text(encoding="utf-8")
    compile(code, "LibraryAgent.py", "exec")
    assert "when_condition(_variable_matches('age', operator.ge, 18))" in code


def test_an_agent_joins_a_file_with_a_domain_model(edit, besser, agent_of):
    run, text = edit(DOMAIN, "add-agent Support", 'add-intent ask "Help me"', "add-class Author name:str",
                     'add-state helping --reply "Sure."', "add-transition idle helping --intent ask")

    assert run.returncode == 0, run.stderr
    assert agent_of()["states"]["idle"]["initial"] is True
    assert "idle_2 = support.new_state" in text  # the class has the variable 'idle'
    assert "class Author" in besser("info", "model.py").stdout

    both, _ = edit(text, "remove idle")
    assert both.returncode == 2 and "both the domain model and the agent of model.py have 'idle'" in both.stderr
    assert edit(text, "rename Book Novel", "rename state.idle start")[0].returncode == 0
    assert "start" in agent_of()["states"]


def test_an_agent_joins_the_project_that_lists_the_models(edit, agent_of):
    source = DOMAIN + '''
from besser.BUML.metamodel.project import Project
from besser.BUML.metamodel.structural import Metadata

project = Project(name="Shop", models=[library_model], owner="Us", metadata=Metadata(description="A shop"))
'''
    run, text = edit(source, "add-agent Support")

    assert run.returncode == 0, run.stderr
    assert text.index("support = Agent(") < text.index("project = Project(") and list(agent_of()["states"]) == ["idle"]


@pytest.mark.parametrize("operation, message", [
    ("add-intent greeting Hey", "intent 'greeting' exists already"),
    ("add-intent idle Hey", "a state and an intent cannot have the same name"),
    ("add-state Welcome", "state 'welcome' exists already"),
    ('add-state "my state"', "'my state' cannot name a state"),
    ("add-intent class Hey", "'class' cannot name an intent"),
    ("add-transition idle nowhere", "no state 'nowhere' in agent LibraryAgent (it has: idle, welcome"),
    ("add-transition idle hours --intent greeting", "goes to 'welcome' on greeting already"),
    ("add-transition hours welcome --intent greeting", "goes to 'idle' at once, so nothing else can happen"),
    ("add-transition idle hours", "has transitions that wait for the user"),
    ("add-transition idle hours --no-match --on-file pdf", "a transition has one trigger"),
    ('add-transition idle hours --when "age"', "write NAME OPERATOR VALUE"),
    ('add-transition idle hours --when "age >="', "write NAME OPERATOR VALUE"),
    ('add-reply welcome "Hi" --as llm', "needs an LLM and the agent has none: besser model add-llm"),
    ("add-reply welcome --as markdown", "a markdown reply needs its text"),
    ("add-reply welcome Hi --save-as x", "--save-as keeps the answer of"),
    ('add-reply welcome --code "x = 1"', "write one function"),
    ('add-reply welcome --code "def f(a, b): pass"', "takes one parameter, 'session'"),
    ('add-tool --code "def find(title): return title"', "needs a description"),
    ("set-option idle max_steps=3", "state 'idle' has no options"),
    ("set-initial idle", "is the initial state already"),
    ("remove LibraryAgent", "is the agent itself"),
    ("rename LibraryAgent 'My agent'", "cannot name an agent"),
    ("rename nothing something", "no 'nothing' in agent LibraryAgent"),
    ("add-class Book", "model.py has no domain model"),
    ("add-agent Other", "has an agent already (LibraryAgent)"),
])
def test_what_cannot_be_done_is_refused_and_nothing_is_written(edit, operation, message):
    run, text = edit(STARTER, 'add-intent before "Just before"', operation)

    assert run.returncode == 2 and message in run.stderr, run.stderr
    assert "Traceback" not in run.stderr
    assert text == STARTER


def test_what_the_file_builds_with_its_own_code_is_refused(edit):
    looped = STARTER + "\nfor state in (welcome,):\n    state.when_no_intent_matched().go_to(idle)\n"
    run, text = edit(looped, "remove-transition welcome hours")

    assert run.returncode == 2 and "with code of its own; edit them by hand" in run.stderr
    assert text == looped


def test_text_with_placeholders_that_stay_is_a_warning(edit):
    run, _ = edit(STARTER, 'set-reply welcome "Hello {name}"')

    assert run.returncode == 0 and "{name} is sent as written: with --session-vars" in run.stderr


def test_info_prints_the_conversation(besser, write):
    text = besser("info", write("model.py", STARTER), output=None).stdout

    assert '    intent greeting: "Hi", "Hello", "Good morning"\n' in text
    assert ('    state idle (initial): else "Sorry, I did not understand that."\n'
            "      -> welcome on greeting\n") in text
    assert "    state borrowing: code borrowing_body()\n      -> idle at once" in text


def test_a_project_is_rebuilt_after_a_change_and_keeps_the_keys_of_config_yaml(besser, tmp_path):
    pytest.importorskip("pygit2")
    assert besser("init", "--kind", "agent").returncode == 0
    assert besser("apply").returncode == 0
    config = tmp_path / "agent" / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8").replace("YOUR-API-KEY", "sk-mine"), encoding="utf-8")

    besser("model", "add-llm", "qwen3:8b", "--provider", "ollama")  # writes an ollama section in config.yaml
    besser("model", "rename", "LibraryAgent", "Librarian")
    run = besser("apply")

    assert run.returncode == 0, run.stderr
    assert "sk-mine" in config.read_text(encoding="utf-8") and "ollama:" in config.read_text(encoding="utf-8")
    assert (tmp_path / "agent" / "Librarian.py").exists() and not (tmp_path / "agent" / "LibraryAgent.py").exists()
    assert "sk-mine" not in (tmp_path / "agent" / ".besser_generated.json").read_text(encoding="utf-8")


def test_the_guide_of_an_agent_project_is_about_the_agent(besser, tmp_path):
    besser("init", "--kind", "agent")
    guide = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")

    assert "add-transition idle hours --intent opening_hours" in guide and "`agent/config.yaml`" in guide
    assert "add-class" not in guide and "extensions.py" not in guide


@BOTH
def test_a_text_of_several_lines_is_kept_as_given(edit, agent_of, source):
    run, _ = edit(source, "add-llm gpt-4o-mini", r'add-reply welcome "One:\\n- two\\n  - three" --as llm',
                  r'set-reply borrowing "Four\\nfive"', "add-reasoning-state helper",
                  r'set-option helper "system_prompt=Six\\nseven" max_steps=3', "add-transition idle helper --no-match")

    assert run.returncode == 0, run.stderr
    states = agent_of()["states"]
    assert states["welcome"]["replies"][-1] == 'llm "One:\n- two\n  - three"'
    assert states["borrowing"]["replies"] == ['"Four\nfive"']
    assert states["helper"]["reasoning"]["system_prompt"] == "Six\nseven"


def test_info_cuts_long_texts_unless_asked(edit, besser):
    long_text = "Answer as a librarian. " * 20
    edit(STARTER, "add-llm gpt-4o-mini", f'add-reply welcome "Line one\\\\n{long_text}" --as llm')

    short, full = besser("info", "model.py").stdout, besser("info", "model.py", "--all").stdout
    assert long_text not in short and 'llm "Line one\\nAnswer as a librarian.' in short and "..." in short
    assert long_text in full


def test_convert_says_what_the_editor_has_no_place_for(edit, besser):
    edit(STARTER, 'add-reply borrowing --code "def log(session): print(1)"', 'add-transition idle welcome --when "age >= 18"',
         'add-transition idle hours --when "visits == 3"', 'add-transition idle hours --when "vip != true"',
         'add-transition idle hours --when "name == None"')
    run = besser("convert", "model.py", "-o", "model.json", output=None)

    assert run.returncode == 0
    # A target is text there, and the agent compares '18', '3' and 'True' as what they read as; None asks whether the
    # variable is set. Code beside other code is kept.
    assert run.stderr.rstrip().endswith("the editor's diagram has no place for it: state idle: -> hours when name == None")
    edit(STARTER, "remove borrowing", "remove borrow_book")
    assert besser("convert", "model.py", "-o", "model.json", output=None).stderr == ""


def test_a_rag_names_the_folder_the_generator_makes(edit, besser, tmp_path):
    run, _ = edit(STARTER, "add-llm gpt-4o-mini", "add-rag MyDocs", "add-reply welcome --rag MyDocs")
    besser("generate", "agent", "model.py", "-o", "out")

    assert "the generated folder mydocs/" in run.stdout and (tmp_path / "out" / "mydocs" / "README.txt").exists()


@pytest.mark.parametrize("operations, name", [
    (["add-state Session --reply hi"], "state 'Session'"),
    (["rename welcome agent"], "state 'agent'"),
    (["add-state welcome_body"], "state 'welcome_body'"),
    (['add-intent str "text"', 'set-reply welcome "Hi {name}" --session-vars'], "intent 'str'"),
])
def test_a_name_the_generated_agent_uses_is_refused_at_the_change(edit, operations, name):
    """Each was accepted and generated; the agent then crashed at start or at its first reply."""
    run, text = edit(STARTER, *operations)

    assert run.returncode == 1 and f"the {name} has the name of something else in the generated agent" in run.stderr
    assert text == STARTER


def test_a_transition_is_removed_by_any_of_its_triggers(edit, agent_of):
    added = ['--when "mood == happy"', '--when "mood == sad"', "--no-match", "--on-file pdf",
             '--condition "def late(session): return False"']
    _, text = edit(STARTER, *(f"add-transition welcome idle {trigger}" for trigger in added))
    refused, _ = edit(text, "remove-transition welcome idle")
    wrong, _ = edit(text, 'remove-transition welcome idle --when "mood == calm"')
    run, left = edit(text, *(f"remove-transition welcome idle {trigger}" for trigger in [*added[:-1], "--condition late"]))

    assert refused.returncode == 2 and "name one by its trigger" in refused.stderr
    assert wrong.returncode == 2 and "there is one when mood == 'happy' and one" in wrong.stderr
    assert run.returncode == 0, run.stderr
    assert [way["to"] for way in agent_of()["states"]["welcome"]["transitions"]] == ["hours", "borrowing"]
    assert "def late" not in left


def test_states_that_never_wait_for_the_user_are_a_warning(edit):
    """The agent sent 100,000 replies in 12 seconds."""
    loop = ['add-state advice --reply "Read."', 'add-transition idle advice --when "vip == True"']
    assert "goes round" not in edit(STARTER, *loop, "add-transition advice idle --no-match")[0].stderr
    run, _ = edit(STARTER, *loop, "add-transition advice idle")
    assert "idle -> advice -> idle goes round without waiting for the user" in run.stderr


def test_a_reasoning_state_that_answers_only_once_is_a_warning(edit):
    """A session that built one saw its second message stay without an answer."""
    run, text = edit(STARTER, "add-llm gpt-4o-mini", "add-reasoning-state helper", "add-transition idle helper --no-match")
    assert run.returncode == 0 and ("reasoning state 'helper' answers one message and then no other: besser model "
                                    "add-transition helper helper --no-match") in run.stderr
    run, _ = edit(text, "add-transition helper helper --no-match")
    assert run.returncode == 0 and run.stderr == ""


def test_a_database_reply_says_where_its_database_is_set(edit):
    run, _ = edit(STARTER, "add-llm gpt-4o-mini", "add-reply welcome --as db")
    assert "db1 of the generated config.yaml (set it there; SQLite: dialect: sqlite, file: PATH)" in run.stdout


def test_a_fallback_behind_a_no_match_transition_is_a_warning(edit):
    run, _ = edit(STARTER, "add-transition idle welcome --no-match")
    assert "the fallback of state 'idle' never runs" in run.stderr


def test_a_backslash_n_is_a_line_break_and_a_doubled_one_is_not(edit, agent_of):
    run, _ = edit(STARTER, r"set-reply welcome 'one\ntwo'", r"set-reply hours 'C:\\new'", "add-state x --reply 'Hi {a}' --session-vars")
    states = agent_of()["states"]

    assert states["welcome"]["replies"] == ['"one\ntwo"'] and states["hours"]["replies"] == ['"C:\\new"']
    assert "now only reply 'one\\ntwo'" in run.stdout and "sent as written" not in run.stderr


def test_an_agent_that_no_output_builds_is_a_warning(besser, tmp_path):
    besser("init")
    run = besser("model", "add-agent", "Helper")
    assert run.returncode == 0 and "no output of besser.toml builds the agent; add:\n  [output.agent]" in run.stderr
    with (tmp_path / "besser.toml").open("a", encoding="utf-8") as config:
        config.write('\n[output.agent]\ngenerator = "agent"\ndir = "agent"\n')
    assert besser("build", "agent").returncode == 0 and (tmp_path / "agent" / "Helper.py").exists()


def test_new_sentences_keep_the_comments_of_those_that_stay(edit):
    source = STARTER.replace('"Good morning"', '"Good morning",  # before noon\n')
    assert "# before noon" in source

    run, text = edit(source, 'set-sentences greeting "Good morning" "Yo"')

    assert run.returncode == 0 and '"Good morning",  # before noon\n' in text and '"Yo"' in text and '"Hello"' not in text
