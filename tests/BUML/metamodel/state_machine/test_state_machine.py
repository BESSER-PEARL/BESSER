import pytest

from besser.BUML.metamodel.state_machine.state_machine import ConfigProperty, Event, StateMachine


def test_new_state():
    sm1 = StateMachine('sm1')

    with pytest.raises(ValueError) as excinfo:
        # This should not work
        state1 = sm1.new_state('state1', initial=False)
    assert "The first state of a StateMachine must be initial" in str(excinfo.value)

    state1 = sm1.new_state('state1', initial=True)
    state2 = sm1.new_state('state2')
    with pytest.raises(ValueError) as excinfo:
        # This should not work
        sm1.new_state('state2')
    assert "Duplicated state in StateMachine (state2)" in str(excinfo.value)

    with pytest.raises(ValueError) as excinfo:
        # This should not work
        sm1.new_state('state3', initial=True)
    assert "A StateMachine must have exactly 1 initial state" in str(excinfo.value)


def test_add_property():
    sm1 = StateMachine('sm1')
    parameter1 = sm1.add_property(ConfigProperty('section1', 'property1', 1))
    parameter2 = sm1.add_property(ConfigProperty('section1', 'property2', 2))
    with pytest.raises(ValueError) as excinfo:
        # This should not work
        parameter3 = sm1.add_property(ConfigProperty('section1', 'property2', 3))
    assert "Duplicated property in StateMachine (section1, property2)" in str(excinfo.value)


def test_new_property():
    sm1 = StateMachine('sm1')
    parameter1 = sm1.new_property('section1', 'property1', 1)
    parameter2 = sm1.new_property('section1', 'property2', 2)
    with pytest.raises(ValueError) as excinfo:
        # This should not work
        parameter3 = sm1.new_property('section1', 'property2', 3)
    assert "Duplicated property in StateMachine (section1, property2)" in str(excinfo.value)


def test_validate_unreachable_states():
    sm1 = StateMachine('sm1')
    state1 = sm1.new_state('state1', initial=True)
    state2 = sm1.new_state('state2')
    # This should raise a warning
    result = sm1.validate(raise_exception=False)
    assert any(
        "State 'state2' in state machine 'sm1' is unreachable" in w for w in result["warnings"]
    )


def test_validate_final_state_with_transitions():
    sm1 = StateMachine('sm1')
    state1 = sm1.new_state('state1', initial=True)
    state2 = sm1.new_state('state2', final=True)
    event = Event('e1')
    state2.when_event(event).go_to(state1)
    with pytest.raises(ValueError) as excinfo:
        # This should not work
        sm1.validate(raise_exception=True)
    assert "Final state 'state2' in state machine 'sm1' has outgoing transitions, which is not allowed." in str(excinfo.value)


def test_automatic_transition():
    sm1 = StateMachine('sm1')
    state1 = sm1.new_state('state1', initial=True)
    state2 = sm1.new_state('state2')
    state1.go_to(state2)
    assert state1.transitions[0].is_auto() and state1.transitions[0].dest is state2
    with pytest.raises(ValueError) as excinfo:
        # This should not work
        state1.when_event(Event('e1')).go_to(state2)
    assert "cannot contain an auto transition with other transitions" in str(excinfo.value)
