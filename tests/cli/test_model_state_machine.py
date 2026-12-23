"""``besser model`` on a state machine: each operation, on the ways such a file is written.

``besser new`` gives a state its body in one call and calls a condition ``<function>_condition``; ``besser convert``
gives a function and its body (or condition) one name, passes ``initial=False`` and calls a state's variable
``<name>_state``. The model left is read back with ``besser info --json``.
"""

import difflib
import json

import pytest

from besser.cli.main import main
from besser.cli.starters import starter_source

STARTER = starter_source("state_machine", "model.py")

# As besser convert writes a state machine.
CONVERTED = '''\
import datetime
from besser.BUML.metamodel.state_machine.state_machine import StateMachine, Session, Body, Event, Condition
from besser.BUML.metamodel.structural import Metadata

sm = StateMachine(name='OrderLifecycle')

def paid_body(session: Session):
    session.set("invoice_sent", True)

paid_body = Body(name='paid_body', callable=paid_body)

def cancelled_body(session: Session):
    session.set("refund_due", session.get("amount_paid"))

cancelled_body = Body(name='cancelled_body', callable=cancelled_body)

payment_received = Event(name='payment_received')

order_cancelled = Event(name='order_cancelled')

parcel_sent = Event(name='parcel_sent')

parcel_received = Event(name='parcel_received')

def refund_allowed(session: Session, params: dict):
    return session.get("amount_paid") <= session.get("refund_limit")

refund_allowed = Condition(name='refund_allowed', callable=refund_allowed)

created_state = sm.new_state(name='created', initial=True, final=False)
paid_state = sm.new_state(name='paid', initial=False, final=False)
shipped_state = sm.new_state(name='shipped', initial=False, final=False)
delivered_state = sm.new_state(name='delivered', initial=False, final=True)
cancelled_state = sm.new_state(name='cancelled', initial=False, final=True)

paid_state.set_body(body=paid_body)
cancelled_state.set_body(body=cancelled_body)

created_state.when_event(payment_received).go_to(paid_state)
created_state.when_event(order_cancelled).go_to(cancelled_state)
paid_state.when_event(parcel_sent).go_to(shipped_state)
paid_state.when_event(order_cancelled).with_condition(refund_allowed).go_to(cancelled_state)
shipped_state.when_event(parcel_received).go_to(delivered_state)
'''

BOTH = pytest.mark.parametrize("source", [STARTER, CONVERTED], ids=["starter", "converted"])

# States, transitions and bodies the file makes with code of its own.
LOOPED = '''\
from besser.BUML.metamodel.state_machine import Body, Event, StateMachine

m = StateMachine("M")
for name in ("a", "b"):
    m.new_state(name, initial=name == "a")
c = m.new_state("c")
d = m.new_state("d")
for state in (c, d):
    state.when_event(Event("tick")).go_to(c)
c.when_event(Event("tock")).go_to(d)
for state in (c, d):
    state.set_body(Body("wait", callable=lambda session: None))
m.new_state("e")
'''

DOMAIN = '''\
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType

# The books
book = Class(name="Book", attributes={Property(name="title", type=StringType)})
library_model = DomainModel(name="Library", types={book})
'''


class Shell:
    """``besser`` run in this process, from the test's folder."""

    def __init__(self, folder, capsys):
        self.path = folder / "model.py"
        self._capsys = capsys

    def __call__(self, *args):
        """The exit status, standard output and standard error of one command."""
        status = main([str(arg) for arg in args])
        output = self._capsys.readouterr()
        return status, output.out, output.err

    def edit(self, *operation):
        return self("model", *operation)

    def states(self, file="model.py"):
        models = json.loads(self("info", file, "--json")[1])["models"]
        machine = next(model for model in models if model["kind"] == "state_machine")["state_machine"]
        return {state["name"]: state for state in machine["states"]}


@pytest.fixture
def shell(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BESSER_OUTPUT", raising=False)
    return Shell(tmp_path, capsys)


def _changed(before, after):
    diff = list(difflib.ndiff(before.splitlines(), after.splitlines()))
    return [line[2:] for line in diff if line.startswith("+ ")], [line[2:] for line in diff if line.startswith("- ")]


@BOTH
def test_a_state_and_the_events_that_lead_to_it_are_added(shell, source):
    shell.path.write_text(source, encoding="utf-8")
    status, out, err = shell.edit("add-state", "returned", "--final")
    assert (status, out) == (0, "model.py: added state 'returned', a final one\n")
    assert "no transition leads to state 'returned': besser model add-transition FROM returned --event EVENT" in err

    assert shell.edit("add-transition", "shipped", "returned", "--event", "parcel_refused")[1:] == (
        "model.py: added transition shipped -> returned on event parcel_refused (a new event)\n", "")
    shell.edit("add-transition", "created", "returned", "--event", "parcel_received")

    added, removed = _changed(source, shell.path.read_text(encoding="utf-8"))
    state = "_state" if source is CONVERTED else ""
    machine = "sm" if source is CONVERTED else "order_lifecycle"
    assert removed == []
    assert sorted(added) == sorted([
        f'returned{state} = {machine}.new_state(name="returned", final=True)',
        'parcel_refused = Event(name="parcel_refused")',
        f"shipped{state}.when_event(parcel_refused).go_to(returned{state})",
        f"created{state}.when_event(parcel_received).go_to(returned{state})"])
    states = shell.states()
    assert states["returned"] == {"name": "returned", "initial": False, "final": True, "body": [], "fallback": [],
                                  "transitions": []}
    assert states["shipped"]["transitions"][-1] == {"to": "returned", "trigger": "on event parcel_refused"}


@BOTH
def test_a_transition_waits_for_a_condition_a_guarded_event_or_nothing(shell, source):
    shell.path.write_text(source, encoding="utf-8")
    shell.edit("add-state", "checked")
    late = "def late(session: Session, params: dict): return params['days'] > 3"
    assert shell.edit("add-transition", "paid", "checked", "--condition", late)[1] == (
        "model.py: added transition paid -> checked when late()\n")
    shell.edit("add-transition", "shipped", "checked", "--event", "order_cancelled", "--condition", "refund_allowed")
    assert shell.edit("add-transition", "checked", "delivered")[1] == (
        "model.py: added transition checked -> delivered at once\n")

    text, states = shell.path.read_text(encoding="utf-8"), shell.states()
    assert "def late(session: Session, params: dict):\n    return params['days'] > 3\n" in text
    assert text.count("def refund_allowed(") == 1  # the condition of the file, by its name
    assert states["paid"]["transitions"][-1] == {"to": "checked", "trigger": "when late()"}
    assert states["shipped"]["transitions"][-1]["trigger"] == "on event order_cancelled when refund_allowed()"
    assert states["checked"]["transitions"] == [{"to": "delivered", "trigger": "at once"}]


@BOTH
def test_a_state_runs_functions(shell, source):
    shell.path.write_text(source, encoding="utf-8")
    status, out, err = shell.edit("set-body", "paid", "--code", "def send_invoice(session):\n    # by mail\n    session.set('sent', 1)")
    assert (status, out) == (0, "model.py: state 'paid' runs send_invoice()\n")
    assert "removed the function paid_body(), which only that body ran" in err
    assert shell.edit("set-body", "paid", "--fallback", "--code", "def report(session): session.set('failed', 1)")[1] == (
        "model.py: state 'paid', when something fails, runs report()\n")
    assert shell.edit("add-state", "archived", "--code", "def archive(session): pass")[1] == (
        "model.py: added state 'archived' running archive()\n")
    text, states = shell.path.read_text(encoding="utf-8"), shell.states()
    assert "paid_body" not in text and "    # by mail\n" in text
    assert (states["paid"]["body"], states["paid"]["fallback"]) == (["code send_invoice()"], ["code report()"])
    assert states["archived"]["body"] == ["code archive()"]

    shell.edit("remove-body", "paid", "--fallback")
    shell.edit("remove-body", "cancelled")
    states = shell.states()
    assert (states["paid"]["body"], states["paid"]["fallback"]) == (["code send_invoice()"], [])
    assert states["cancelled"]["body"] == []
    assert "def report" not in shell.path.read_text(encoding="utf-8")
    assert "state 'cancelled' has no body" in shell.edit("remove-body", "cancelled")[2]


def test_the_session_a_function_names_is_imported(shell):
    shell.path.write_text(DOMAIN, encoding="utf-8")
    shell.edit("add-state-machine", "Loan")
    status, _, err = shell.edit("add-state", "lent", "--code", "def remind(session: Session): pass")
    assert status == 0, err
    assert "import Body, Session, StateMachine\n" in shell.path.read_text(encoding="utf-8")


@BOTH
def test_another_state_becomes_the_initial_one(shell, source):
    """besser convert writes initial=False: a second initial= argument was a syntax error."""
    shell.path.write_text(source, encoding="utf-8")
    status, _, err = shell.edit("set-initial", "paid")
    assert status == 0, err
    assert [name for name, state in shell.states().items() if state["initial"]] == ["paid"]
    assert list(shell.states())[0] == "paid"
    assert "'paid' is the initial state: make another one initial first" in shell.edit("remove", "paid")[2]


def test_states_out_of_reach_are_reported_by_the_one_to_lead_a_transition_to(shell):
    """Another initial state gave a warning per state, also for those the file has a transition to."""
    shell.path.write_text(STARTER, encoding="utf-8")
    assert shell.edit("add-state", "draft")[0] == 0
    _, _, err = shell.edit("set-initial", "draft")
    assert err == ("warning: no transition leads to state 'created': besser model add-transition FROM created "
                   "--event EVENT\n")
    # Of states that lead to each other, one is enough; what it leads to is not named either.
    assert shell.edit("add-transition", "shipped", "created", "--event", "lost")[0] == 0
    assert shell.edit("add-transition", "draft", "cancelled", "--event", "dropped")[0] == 0
    _, _, err = shell.edit("rename", "draft", "sketch")
    assert err == ""
    from besser.cli.state_machine_edit import loose_ends
    from besser.cli.loading import load_models

    assert loose_ends(load_models(shell.path).of_kind("state_machine")[0].model) == [
        "state 'created' cannot be reached from the initial state: besser model add-transition FROM created "
        "--event EVENT"]


@BOTH
def test_states_events_and_the_machine_are_renamed_where_they_are_used(shell, source):
    shell.path.write_text(source, encoding="utf-8")
    shell.edit("rename", "shipped", "on_its_way")
    shell.edit("rename", "order_cancelled", "called_off")
    assert shell.edit("rename", "OrderLifecycle", "Order")[1] == (
        "model.py: renamed state machine 'OrderLifecycle' to 'Order'\n")
    shell.edit("rename", "paid", "settled")

    text, states = shell.path.read_text(encoding="utf-8"), shell.states()
    for old in ("shipped", "order_cancelled", "OrderLifecycle", "paid.", "paid_state"):
        assert old not in text, old
    assert states["settled"]["body"] == ["code paid_body()"]  # the function keeps its name
    assert states["settled"]["transitions"] == [
        {"to": "on_its_way", "trigger": "on event parcel_sent"},
        {"to": "cancelled", "trigger": "on event called_off when refund_allowed()"}]
    assert states["created"]["transitions"][-1] == {"to": "cancelled", "trigger": "on event called_off"}


@BOTH
def test_a_removed_element_takes_what_only_it_used(shell, source):
    shell.path.write_text(source, encoding="utf-8")
    status, out, err = shell.edit("remove", "cancelled")
    assert out == "model.py: removed state 'cancelled' and the transitions created -> cancelled, paid -> cancelled\n"
    assert status == 0 and "removed the event 'order_cancelled', which only 'cancelled' used" in err
    text = shell.path.read_text(encoding="utf-8")
    assert not [word for word in ("cancelled_body", "order_cancelled", "refund_allowed") if word in text]

    _, out, err = shell.edit("remove", "parcel_received")
    assert out == "model.py: removed event 'parcel_received' and the transitions shipped -> delivered\n"
    assert "no transition leads to state 'delivered'" in err
    assert "parcel_received" not in shell.path.read_text(encoding="utf-8")


@BOTH
def test_a_transition_is_removed_by_its_event_or_its_condition(shell, source):
    shell.path.write_text(source, encoding="utf-8")
    shell.edit("add-transition", "paid", "cancelled", "--event", "payment_lost")
    before = shell.path.read_text(encoding="utf-8")
    status, _, err = shell.edit("remove-transition", "paid", "cancelled")
    assert status == 2 and "on event order_cancelled when refund_allowed() and on event payment_lost: name one" in err
    assert shell.path.read_text(encoding="utf-8") == before
    assert "no transition from 'paid' to 'cancelled' on event parcel_sent (there is one" in \
        shell.edit("remove-transition", "paid", "cancelled", "--event", "parcel_sent")[2]

    assert shell.edit("remove-transition", "paid", "cancelled", "--event", "payment_lost")[1] == (
        "model.py: removed transition paid -> cancelled on event payment_lost, with the event 'payment_lost', "
        "which nothing else uses\n")
    shell.edit("remove-transition", "paid", "cancelled", "--condition", "refund_allowed")
    assert [way["to"] for way in shell.states()["paid"]["transitions"]] == ["shipped"]
    text = shell.path.read_text(encoding="utf-8")
    assert "refund_allowed" not in text and "order_cancelled" in text  # another transition waits for the event


@BOTH
def test_an_edited_machine_opens_in_the_editor(shell, source):
    """A body named after its state, not its function, was left out of the editor's diagram."""
    pytest.importorskip("fastapi")
    shell.path.write_text(source, encoding="utf-8")
    shell.edit("add-state", "returned", "--final", "--code", "def restock(session): session.set('stock', 1)")
    shell.edit("set-body", "shipped", "--fallback", "--code", "def trace(session): session.set('lost', 1)")
    shell.edit("add-transition", "shipped", "returned", "--event", "refused", "--condition",
               "def undamaged(session, params): return True")
    shell.edit("rename", "paid", "settled")
    status, _, err = shell("convert", "model.py", "-o", "model.json")
    assert (status, err) == (0, "")
    assert shell.states("model.json") == shell.states()

    shell.edit("add-state", "lost")
    shell.edit("add-transition", "lost", "returned")
    status, _, err = shell("convert", "model.py", "-o", "model.json")
    assert (status, err) == (0, "")
    assert shell.states("model.json") == shell.states()  # a transition without a trigger too


def test_a_machine_joins_a_file(shell):
    shell.path.write_text(DOMAIN, encoding="utf-8")
    status, out, err = shell.edit("add-state-machine", "BookLife")
    assert (status, out) == (0, "model.py: added state machine BookLife\n")
    assert "state machine BookLife has no initial state: besser model add-state NAME" in err
    assert shell.edit("add-state", "shelved") == (0, "model.py: added state 'shelved' (the initial one)\n", "")
    shell.edit("add-state", "lent")
    shell.edit("add-transition", "shelved", "lent", "--event", "borrowed")
    shell.edit("add-transition", "lent", "shelved")

    added, removed = _changed(DOMAIN, shell.path.read_text(encoding="utf-8"))
    assert removed == [] and 'book_life = StateMachine(name="BookLife")' in added
    assert shell.states()["shelved"]["transitions"] == [{"to": "lent", "trigger": "on event borrowed"}]
    assert "has a state machine already (BookLife)" in shell.edit("add-state-machine", "Other")[2]


def test_a_machine_joins_the_project_that_lists_the_models(shell):
    shell.path.write_text(DOMAIN + '''
from besser.BUML.metamodel.project import Project
from besser.BUML.metamodel.structural import Metadata
project = Project(name="P", models=[library_model], owner="me", metadata=Metadata(description="x"))
''', encoding="utf-8")
    shell.edit("add-state-machine", "BookLife")
    status, _, err = shell.edit("add-state", "shelved")
    assert status == 0, err
    assert "models=[library_model,book_life]" in "".join(shell.path.read_text(encoding="utf-8").split())


def test_events_written_in_the_transitions_are_events(shell):
    shell.path.write_text(starter_source("project", "model.py"), encoding="utf-8")
    shell.edit("add-transition", "overdue", "on_loan", "--event", "book_borrowed")
    assert 'overdue.when_event(Event(name="book_borrowed")).go_to(on_loan)\n' in shell.path.read_text(encoding="utf-8")
    shell.edit("rename", "book_borrowed", "lent")
    states = shell.states()
    assert states["available"]["transitions"] == [{"to": "on_loan", "trigger": "on event lent"}]
    assert states["overdue"]["transitions"][-1] == {"to": "on_loan", "trigger": "on event lent"}
    shell.edit("remove", "event.lent")
    assert "lent" not in {event for state in shell.states().values() for way in state["transitions"]
                          for event in way["trigger"].split()}


def test_an_agent_and_a_machine_in_one_file(shell):
    shell.path.write_text(starter_source("agent", "model.py") + '''
from besser.BUML.metamodel.state_machine import StateMachine
loan = StateMachine("Loan")
idle_loan = loan.new_state("idle", initial=True)
lent = loan.new_state("lent")
''', encoding="utf-8")
    assert "added transition lent -> idle on event back" in shell.edit("add-transition", "lent", "idle", "--event", "back")[1]
    assert "both the agent and the state machine of model.py have 'idle'" in shell.edit("rename", "idle", "rest")[2]
    assert "holds several models 'add-state' can change (agent, state_machine)" in shell.edit("add-state", "x")[2]
    status, _, err = shell("model", "--use", "Loan", "rename", "idle", "rest")
    assert status == 0, err
    assert list(shell.states()) == ["rest", "lent"]
    status, out, _ = shell("model", "--use", "LibraryAgent", "add-state", "log", "--code", "def note(session): pass")
    assert (status, out) == (0, "model.py: added state 'log' running note()\n")


@pytest.mark.parametrize("operation, message", [
    (["add-state", "x", "--reply", "hi"], "--reply is for the agent of a file, not for its state machine"),
    (["add-state", "x", "--session-vars"], "--session-vars is for the agent of a file"),
    (["add-transition", "created", "shipped", "--intent", "hi"], "--intent is for the agent of a file"),
    (["add-transition", "created", "shipped", "--no-match"], "--no-match is for the agent of a file"),
    (["add-transition", "created", "shipped", "--on-file"], "--on-file is for the agent of a file"),
    (["remove-transition", "created", "paid", "--when", "a > 1"], "--when is for the agent of a file"),
    (["rename", "paid", "settled", "--keep-pages"], "--keep-pages is for the domain model of a file"),
    (["set-reply", "paid", "hi"], "model.py has no agent (it holds: state_machine)"),
    (["add-class", "Book"], "model.py has no domain model"),
    (["add-state", "Paid"], "a state 'paid' exists already"),
    (["add-state", "in stock"], "'in stock' cannot name a state: use letters, digits and _"),
    (["add-state", "x", "--code", "x = 1"], "--code: write one function (def name(session): ...)"),
    (["add-transition", "created", "nowhere"], "no state 'nowhere' in state machine OrderLifecycle (it has: created, "),
    (["add-transition", "created", "shipped", "--event", "payment_received"],
     "'created' goes to 'paid' on event payment_received already"),
    (["add-transition", "created", "shipped", "--event", "Payment_Received"],
     "an event 'payment_received' exists already"),
    (["add-transition", "created", "shipped", "--event", "refund_allowed"], "is a function the machine runs"),
    (["add-transition", "created", "shipped", "--condition", "late"],
     "no condition 'late' in model.py: give its code, def late(session, params): ..."),
    (["add-transition", "created", "shipped", "--condition", "def late(session): return True"],
     "the function takes the parameters session, params"),
    (["add-transition", "created", "shipped"], "has transitions that wait for an event or a condition"),
    (["add-transition", "delivered", "created", "--event", "x"], "'delivered' is a final state"),
    (["set-initial", "created"], "is the initial state already"),
    (["remove", "OrderLifecycle"], "is the state machine itself"),
    (["rename", "OrderLifecycle", "My machine"], "cannot name a state machine"),
])
def test_what_cannot_be_done_is_refused_and_nothing_is_written(shell, operation, message):
    shell.path.write_text(STARTER, encoding="utf-8")
    status, _, err = shell.edit(*operation)
    assert status == 2 and message in err, err
    assert "Traceback" not in err
    assert shell.path.read_text(encoding="utf-8") == STARTER


def test_an_option_of_a_state_machine_is_refused_on_an_agent(shell):
    source = starter_source("agent", "model.py")
    shell.path.write_text(source, encoding="utf-8")
    for operation in (["add-state", "x", "--final"], ["add-transition", "idle", "welcome", "--event", "x"]):
        status, _, err = shell.edit(*operation)
        assert status == 2 and f"{operation[-1] if operation[-1] != 'x' else '--event'} is for the state machine" in err
    assert "model.py has no state machine (it holds: agent)" in shell.edit("remove-body", "idle")[2]
    assert shell.path.read_text(encoding="utf-8") == source


@pytest.mark.parametrize("operation, message", [
    (["rename", "b", "x"], "line 5 of model.py makes the state 'b' with code of its own"),
    (["add-transition", "c", "d", "--event", "x"], "line 9 of model.py makes transitions of 'c' with code of its own"),
    (["rename", "tick", "x"], "line 9 of model.py makes the event 'tick' with code of its own"),
    (["set-body", "c", "--code", "def f(session): pass"], "line 12 of model.py sets the body of 'c' with code of its own"),
    (["add-transition", "e", "d", "--event", "x"], "line 13 of model.py: the state 'e' has no variable"),
])
def test_what_the_file_makes_in_a_loop_is_refused_with_its_line(shell, operation, message):
    shell.path.write_text(LOOPED, encoding="utf-8")
    status, _, err = shell.edit(*operation)
    assert status == 2 and message in err, err
    assert shell.path.read_text(encoding="utf-8") == LOOPED


def test_what_a_helper_makes_is_refused_with_its_line(shell):
    source = '''\
from besser.BUML.metamodel.state_machine import StateMachine
def build():
    machine = StateMachine("M")
    machine.new_state("a", initial=True)
    return machine
m = build()
'''
    shell.path.write_text(source, encoding="utf-8")
    assert "line 4 of model.py makes the state 'a' with code of its own" in shell.edit("add-state", "b")[2]
    assert "line 3 of model.py makes the state machine 'M' with code of its own" in shell.edit("rename", "M", "N")[2]
    assert shell.path.read_text(encoding="utf-8") == source


def test_a_file_changed_between_two_commands_of_a_process_is_read_again(shell):
    """The text kept for inspect by an edit was read for the functions of the file written since."""
    shell.path.write_text(STARTER, encoding="utf-8")
    shell.edit("set-body", "created", "--code", "def welcome(session): pass")
    source = "from besser.BUML.metamodel.state_machine import Body, StateMachine\n\n\ndef hello(session):\n    pass\n\n\n" \
             "m = StateMachine('M')\na = m.new_state('a', initial=True)\na.set_body(Body('hello', callable=hello))\n"
    shell.path.write_text(source, encoding="utf-8")
    assert shell.states()["a"]["body"] == ["code hello()"]


def test_info_says_what_the_machine_does(shell):
    shell.path.write_text(STARTER, encoding="utf-8")
    status, text, err = shell("info", "model.py")
    assert status == 0, err
    assert ("    state created (initial)\n      -> paid on event payment_received\n"
            "      -> cancelled on event order_cancelled\n") in text
    assert ("    state paid: code paid_body()\n      -> shipped on event parcel_sent\n"
            "      -> cancelled on event order_cancelled when refund_allowed()\n") in text
    assert "    state delivered (final)\n" in text


# ── files and code written in other ways ─────────────────────────────────────

HEAD = "from besser.BUML.metamodel.state_machine import Body, Condition, Event, StateMachine\n"
MACHINE = HEAD + '''
m = StateMachine("M")
a = m.new_state("a", initial=True)  # where it starts
b = m.new_state(
    name="b",  # ticket (12)
)
'''


def _edited(shell, source, *operation):
    """The file ``source`` after ``operation``, which must succeed."""
    shell.path.write_text(source, encoding="utf-8")
    status, _, err = shell.edit(*operation)
    assert status == 0, err
    return shell.path.read_text(encoding="utf-8")


def test_a_class_is_renamed_in_a_file_with_two_machines(shell):
    """It was refused: the file holds 2 state machines, name one."""
    text = _edited(shell, DOMAIN + HEAD + 'm = StateMachine("M")\nn = StateMachine("N")\n', "rename", "Book", "Volume")
    assert 'volume = Class(name="Volume"' in text


@pytest.mark.parametrize("source, message", [
    ('b, c = m.new_state("b"), m.new_state("c")\n', "c would go too"),
    ('b = m.new_state("b")\nc = m.new_state("c")\na.when_event(Event("t")).go_to(m.states[1])\n',
     "other transitions would change"),
])
def test_removing_a_state_takes_no_other_one_along(shell, source, message):
    source = HEAD + 'm = StateMachine("M")\na = m.new_state("a", initial=True)\n' + source
    shell.path.write_text(source, encoding="utf-8")
    status, _, err = shell.edit("remove", "b")
    assert status == 1 and message in err
    assert shell.path.read_text(encoding="utf-8") == source


def test_a_loop_of_other_states_does_not_stop_a_removal(shell):
    loop = 'for state in (a,):\n    state.when_event(Event("t")).go_to(a)\n'
    text = _edited(shell, MACHINE + loop, "remove", "b")
    assert loop in text and "new_state(\n" not in text


def test_a_function_goes_with_its_decorator(shell):
    """The decorator stayed, on the function after it."""
    text = _edited(shell, MACHINE + '''
@functools.lru_cache
def first(session):
    pass


def second(session):
    pass


a.set_body(Body("first", callable=first))
b.set_body(Body("second", callable=second))
'''.replace("@", "import functools\n\n\n@", 1), "remove-body", "a")
    assert "@" not in text and "def second" in text


def test_the_variables_of_a_function_are_its_own(shell):
    """Renaming a state renamed them, but not the parameters: tax() returned a state."""
    functions = '''

def tax(b):
    return b * 2


def run(session):
    from os import path as b
    session.set("tax", tax(b))


def label(session):
    session.set("name", b.name)


def count(session):
    b = 0

    def add():
        nonlocal b
        b += 1
    add()


first = lambda b=(lambda x: x): b
a.set_body(Body("run", callable=run))
b.set_body(Body("label", callable=label))
'''
    text = _edited(shell, MACHINE + functions, "rename", "b", "settled")
    assert functions.replace("b.name", "settled.name").replace("b.set_body", "settled.set_body") in text


def test_the_initial_state_keeps_its_comments(shell):
    text = _edited(shell, MACHINE, "set-initial", "b")
    assert text == HEAD + '''
m = StateMachine("M")
b = m.new_state(
    name="b", initial=True,  # ticket (12)
)
a = m.new_state("a")  # where it starts
'''


@BOTH
def test_a_name_gets_other_capitals(shell, source):
    text = _edited(shell, source, "rename", "paid", "Paid")
    assert list(shell.states())[1] == "Paid"
    assert "Order_Cancelled" in _edited(shell, text, "rename", "order_cancelled", "Order_Cancelled")
    assert "a state 'Paid' exists already" in shell.edit("rename", "Paid", "Paid")[2]


@BOTH
def test_setting_a_body_again_leaves_no_gap(shell, source):
    """Three blank lines were added each time."""
    code = "def paid_body(session):\n    session.set('n', {})"
    once = _edited(shell, source, "set-body", "paid", "--code", code.format(1))
    assert "\n\n\n\n" not in once
    assert _edited(shell, once, "set-body", "paid", "--code", code.format(2)) == once.replace("'n', 1", "'n', 2")


@pytest.mark.parametrize("line_end", ["\n", "\r\n"])
def test_code_of_a_windows_file_gets_the_line_ends_of_the_model(shell, line_end):
    shell.path.write_bytes(MACHINE.replace("\n", line_end).encode())
    assert shell.edit("set-body", "a", "--code", "def run(session):\r\n    session.set('a', 1)\r\n")[0] == 0
    written = shell.path.read_bytes()
    assert b"def run(session):" + line_end.encode() + b"    session" in written
    assert written.count(b"\r") == (written.count(b"\n") if line_end == "\r\n" else 0)


def test_the_code_of_a_batch_line_holds_line_breaks_and_the_text_of_one(shell, tmp_path):
    (tmp_path / "ops.txt").write_text(r"set-body a --code 'def run(session):\n    print(" + '"x\\\\n"' + ")'\n",
                                      encoding="utf-8")
    assert 'def run(session):\n    print("x\\n")\n' in _edited(shell, MACHINE, "batch", "ops.txt")


def test_a_function_whose_name_is_taken_calls_itself_by_its_new_name(shell):
    text = _edited(shell, STARTER, "set-body", "shipped", "--code",
                   "def paid_body(session):\n    if session.get('n'):\n        paid_body(session)")
    assert "def paid_body_2(session):\n    if session.get('n'):\n        paid_body_2(session)\n" in text


def test_a_function_is_not_named_like_an_event(shell):
    """besser convert writes both as one variable: the machine it wrote did not load."""
    pytest.importorskip("fastapi")
    _edited(shell, MACHINE + 'a.when_event(Event("tick")).go_to(b)\n', "set-body", "b", "--code",
            "def tick(session): pass")
    shell("convert", "model.py", "-o", "model.json")
    shell("convert", "model.json", "-o", "back.py")
    assert shell.states("back.py") == shell.states()
    assert shell.states()["b"]["body"] == ["code tick_2()"]


@pytest.mark.parametrize("code", ["def run(session, *, days): pass", "def run(session, *more): pass"])
def test_a_function_that_wants_more_than_the_session_is_refused(shell, code):
    shell.path.write_text(MACHINE, encoding="utf-8")
    status, _, err = shell.edit("set-body", "a", "--code", code)
    assert status == 2 and "the function takes one parameter, 'session'" in err


def test_a_condition_without_a_variable_is_not_said_to_be_missing(shell):
    source = MACHINE + 'a.when_condition(Condition("late", source="lambda session, params: True")).go_to(b)\n'
    shell.path.write_text(source, encoding="utf-8")
    assert "the condition 'late' has no variable in model.py" in \
        shell.edit("add-transition", "b", "a", "--condition", "late")[2]


@pytest.mark.parametrize("source", ["", "# My models\n", "# My models"])
def test_a_machine_starts_a_file_without_code(shell, source):
    """In an empty file the machine was written before its import."""
    text = _edited(shell, source, "add-state-machine", "Loan")
    assert text.startswith(f"{source.rstrip()}\nfrom besser" if source else "from besser")
    assert shell.edit("add-state", "lent")[0] == 0


def test_a_machine_without_an_initial_state_is_converted(shell):
    """The JSON is read back for what it lost; that failed, after the file was written."""
    pytest.importorskip("fastapi")
    shell.path.write_text(MACHINE + "a.initial = False\n", encoding="utf-8")
    status, _, err = shell("convert", "model.py", "-o", "model.json")
    assert status == 0 and "cannot read it back" in err
