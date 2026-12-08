"""Method bodies of the Spring entities (#897).

A method's body in the model is Python (CODE) or BAL, which the generator cannot translate: it must never be
pasted into the Java source. A method implemented by a state machine gets a state enum and a transition switch.
Both cases the generator cannot fully translate are reported as warnings.
"""

import logging
from pathlib import Path

import pytest

from besser.BUML.metamodel.state_machine import Body, Condition, CustomCodeAction, Event, StateMachine
from besser.BUML.metamodel.structural import (
    Class, DomainModel, IntegerType, Method, MethodImplementationType, Parameter, Property, StringType,
)
from besser.generators.spring import SpringBackendGenerator
from besser.generators.spring.java_types import java_string_literal

ENTITY_DIR = Path("src", "main", "java", "com", "example", "entity")
PYTHON_BODY = "def total(self):\n    return 42"


def lifecycle() -> StateMachine:
    """Idle -start-> Running -finish-> Done, and Running -fail [too_late]-> Idle; Running has a body."""
    sm = StateMachine("Lifecycle")
    idle = sm.new_state("Idle", initial=True)
    running = sm.new_state("Running")
    done = sm.new_state("Done", final=True)
    running.set_body(Body("on_running", actions=[CustomCodeAction(source="print('running')")]))
    idle.when_event(Event("start")).go_to(running)
    running.when_event(Event("finish")).go_to(done)
    running.when_event(Event("fail")).with_condition(
        Condition("too_late", source="def too_late(session, params):\n    return True")).go_to(idle)
    return sm


def order_model(*methods: Method) -> DomainModel:
    order = Class("Order", {Property("id", IntegerType, is_id=True), Property("ref", StringType)})
    order.methods = set(methods)
    return DomainModel("Shop", types={order})


def generate(model: DomainModel, tmp_path) -> tuple[SpringBackendGenerator, str]:
    generator = SpringBackendGenerator(model, output_dir=str(tmp_path / "project"))
    generator.generate()
    return generator, (tmp_path / "project" / ENTITY_DIR / "Order.java").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# CODE / BAL bodies
# ---------------------------------------------------------------------------

def test_python_body_is_not_pasted_into_java(tmp_path):
    _, java = generate(order_model(Method("total", type=IntegerType, code=PYTHON_BODY)), tmp_path)

    assert "def total" not in java and "return 42" not in java
    assert (
        "    public Integer total() {\n"
        "        // TODO: implement total(): its body in the model is Python code, which is not translated to Java.\n"
        '        throw new UnsupportedOperationException("total() is not implemented: its body in the model is '
        'Python code, which is not translated to Java");\n'
        "    }\n"
    ) in java


def test_a_java_body_is_still_written_as_it_was(tmp_path):
    """A body that is not Python (no ``def`` header) or BAL is Java the user wrote: copied as before 9.0."""
    generator, java = generate(order_model(Method("label", type=StringType, code="return this.ref;")), tmp_path)

    assert "    public String label() {\n        return this.ref;\n    }\n" in java
    assert "UnsupportedOperationException" not in java
    assert not generator.warnings


def test_bal_body_is_named_as_bal(tmp_path):
    method = Method("total", type=IntegerType, code="return 42;", implementation_type=MethodImplementationType.BAL)
    _, java = generate(order_model(method), tmp_path)

    assert "return 42;" not in java
    assert "its body in the model is BESSER Action Language (BAL) code" in java


def test_untranslated_body_is_a_warning_the_user_gets(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="besser.generators.spring"):
        generator, _ = generate(order_model(Method("total", type=IntegerType, code=PYTHON_BODY)), tmp_path)

    expected = ("Order.total(): its body in the model is Python code, which is not translated to Java; "
                "the generated method throws UnsupportedOperationException")
    assert generator.warnings == [expected]
    assert expected in caplog.text
    notes = (tmp_path / "project" / "GENERATION_WARNINGS.md").read_text(encoding="utf-8")
    assert f"- {expected}\n" in notes


def test_a_method_without_a_body_is_unchanged_and_warns_nothing(tmp_path):
    generator, java = generate(order_model(Method("total", type=IntegerType)), tmp_path)

    assert "    public Integer total() {\n        return null;\n    }\n" in java
    assert generator.warnings == []
    assert not (tmp_path / "project" / "GENERATION_WARNINGS.md").exists()


# ---------------------------------------------------------------------------
# State machines
# ---------------------------------------------------------------------------

def test_state_machine_method_gets_a_state_enum_and_a_persisted_state(tmp_path):
    method = Method("advance", parameters=[Parameter("event", StringType)], state_machine=lifecycle())
    _, java = generate(order_model(method), tmp_path)

    assert "    public enum AdvanceState { IDLE, RUNNING, DONE }\n" in java
    assert (
        "    @Enumerated(EnumType.STRING)\n"
        '    @Column(name = "advance_state")\n'
        "    private AdvanceState advanceState = AdvanceState.IDLE;\n"
    ) in java
    assert "    public AdvanceState getAdvanceState() {\n        return this.advanceState;\n    }\n" in java
    assert "import jakarta.persistence.EnumType;\n" in java
    assert "import jakarta.persistence.Enumerated;\n" in java


def test_state_machine_method_switches_on_the_event(tmp_path):
    method = Method("advance", parameters=[Parameter("event", StringType)], state_machine=lifecycle())
    _, java = generate(order_model(method), tmp_path)

    assert (
        "    public void advance(String event) {\n"
        "        switch (this.advanceState) {\n"
        "            case IDLE:\n"
        '                if ("start".equals(event)) {\n'
        "                    // TODO: run the body of state RUNNING; it is Python code in the model, "
        "not translated to Java.\n"
        "                    this.advanceState = AdvanceState.RUNNING;\n"
        "                    break;\n"
        "                }\n"
        '                throw new IllegalStateException("advance(): no transition out of state IDLE for event " '
        "+ event);\n"
        "            case RUNNING:\n"
        '                if ("finish".equals(event)) {\n'
        "                    this.advanceState = AdvanceState.DONE;\n"
        "                    break;\n"
        "                }\n"
        '                if ("fail".equals(event)) {\n'
        "                    // TODO: check the guard too_late; it is Python code in the model, not translated to Java.\n"
        '                    throw new UnsupportedOperationException("advance(): the guard of the transition from '
        'RUNNING to IDLE is not translated to Java");\n'
        "                }\n"
        '                throw new IllegalStateException("advance(): no transition out of state RUNNING for event " '
        "+ event);\n"
        "            case DONE:\n"
        '                throw new IllegalStateException("advance(): no transition out of state DONE for event " '
        "+ event);\n"
        "        }\n"
        "    }\n"
    ) in java


def test_without_an_event_parameter_a_call_takes_the_first_transition(tmp_path):
    _, java = generate(order_model(Method("step", state_machine=lifecycle())), tmp_path)

    assert (
        "            case RUNNING:\n"
        "                this.stepState = StepState.DONE;\n"
        "                break;\n"
        "            case DONE:\n"
        '                throw new IllegalStateException("step(): no transition out of state DONE");\n'
    ) in java
    assert '"fail"' not in java


def test_state_machine_gaps_are_warnings(tmp_path):
    advance = Method("advance", parameters=[Parameter("event", StringType)], state_machine=lifecycle())
    step = Method("step", state_machine=lifecycle())
    generator, _ = generate(order_model(advance, step), tmp_path)

    assert generator.warnings == [
        "Order.advance(): the guard too_late of the transition from Running to Idle is Python code, which is not "
        "translated to Java; that transition throws UnsupportedOperationException",
        "Order.advance(): the body of state Running is Python code, which is not translated to Java; "
        "it is left as a TODO",
        "Order.step(): state Running has 2 transitions, but a call fires the first one that matches it and "
        "step() has no 'event' parameter to choose; the other transitions are left out",
        "Order.step(): the body of state Running is Python code, which is not translated to Java; "
        "it is left as a TODO",
    ]


def test_non_void_state_machine_method_returns_null_with_a_todo(tmp_path):
    _, java = generate(order_model(Method("step", type=StringType, state_machine=lifecycle())), tmp_path)

    assert (
        "        }\n"
        "        // TODO: return a value; the state machine computes none.\n"
        "        return null;\n"
        "    }\n"
    ) in java


def test_state_machine_method_without_its_machine_throws_and_warns(tmp_path):
    method = Method("advance", implementation_type=MethodImplementationType.STATE_MACHINE)
    generator, java = generate(order_model(method), tmp_path)

    assert ('throw new UnsupportedOperationException("advance() is not implemented: its state machine is not '
            'part of the model the project was generated from");') in java
    assert generator.warnings == [
        "Order.advance(): its state machine is not part of the model the project was generated from; "
        "the generated method throws UnsupportedOperationException",
    ]


def test_state_names_become_distinct_constants(tmp_path):
    sm = StateMachine("Clash")
    first = sm.new_state("open", initial=True)
    second = sm.new_state("Open")
    first.when_event(Event("go")).go_to(second)
    _, java = generate(order_model(Method("toggle", state_machine=sm)), tmp_path)

    assert "public enum ToggleState { OPEN, OPEN_2 }" in java


@pytest.mark.parametrize("value, literal", [
    ("start", '"start"'),
    ('say "hi"', r'"say \"hi\""'),
    ("back\\slash", r'"back\\slash"'),
    ("line\nbreak", r'"line\nbreak"'),
    ("bell\x07", r'"bell\007"'),
])
def test_event_names_are_escaped_as_java_strings(value, literal):
    assert java_string_literal(value) == literal


def test_state_field_method_and_getter_are_traced_to_the_method(tmp_path):
    method = Method("advance", parameters=[Parameter("event", StringType)], state_machine=lifecycle(), id="m-1")
    generator, java = generate(order_model(method), tmp_path)
    lines = java.split("\n")

    regions = {region.rule.split("#")[1]: region
               for region in generator.traced_files[(ENTITY_DIR / "Order.java").as_posix()].regions
               if region.element_name == "advance"}
    assert sorted(regions) == ["method", "state", "state_accessor"]
    assert lines[regions["state"].start_line - 1] == "    public enum AdvanceState { IDLE, RUNNING, DONE }"
    assert lines[regions["method"].start_line - 1] == "    public void advance(String event) {"
    assert lines[regions["state_accessor"].start_line - 1] == "    public AdvanceState getAdvanceState() {"


def test_throwing_and_state_machine_methods_are_hidden_from_json(tmp_path):
    """Jackson calls every getter-shaped method of an entity a controller returns: get_total() must not run."""
    getter = Method("get_total", type=IntegerType, code=PYTHON_BODY)
    machine = Method("getNext", type=StringType, state_machine=lifecycle())
    plain = Method("getLabel", type=StringType)
    _, java = generate(order_model(getter, machine, plain), tmp_path)

    assert "import com.fasterxml.jackson.annotation.JsonIgnore;\n" in java
    assert "    @JsonIgnore\n    public Integer get_total() {\n" in java
    assert "    @JsonIgnore\n    public String getNext() {\n" in java
    assert "    }\n\n    public String getLabel() {\n" in java
