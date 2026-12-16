"""Legacy transition data that development's agent processor read.

``_normalise_agent_transitions`` collapses legacy ``AgentStateTransition``
data to the canonical v4 block, in the order the editor's TS normaliser
(``liftAgentTransitionDataToV4``) uses. These shapes reach the backend from
callers that skip the editor (API clients, stored JSON).
"""

import pytest

from besser.BUML.metamodel.state_machine.agent import FileTypeMatcher, IntentMatcher
from besser.utilities.web_modeling_editor.backend.services.converters import process_agent_diagram


def _agent(transition_data: dict):
    model = {
        "version": "4.0.0", "type": "AgentDiagram",
        "nodes": [
            {"id": "s1", "type": "AgentState", "position": {"x": 0, "y": 0},
             "data": {"name": "A", "initial": True, "bodies": [{"id": "r1", "name": "hi", "replyType": "text"}],
                      "fallbackBodies": []}},
            {"id": "s2", "type": "AgentState", "position": {"x": 300, "y": 0},
             "data": {"name": "B", "bodies": [], "fallbackBodies": []}},
        ],
        "edges": [{"id": "e1", "type": "AgentStateTransition", "source": "s1", "target": "s2",
                   "data": transition_data}],
        "components": {"i1": {"id": "i1", "type": "AgentIntent", "name": "Hello", "bodies": ["b1"]},
                       "b1": {"id": "b1", "type": "AgentIntentBody", "name": "hi", "owner": "i1"}},
    }
    agent = process_agent_diagram({"title": "T", "model": model})
    (transition,) = next(s for s in agent.states if s.name == "A").transitions
    return transition


@pytest.mark.parametrize("data", [
    {"predefinedType": "when_intent_matched", "conditionValue": "Hello"},
    {"transitionType": "predefined", "predefined": {"predefinedType": "when_intent_matched"},
     "conditionValue": "Hello"},
    {"transitionType": "predefined",
     "predefined": {"predefinedType": "when_intent_matched", "conditionValue": "Hello"}},
])
def test_an_intent_named_only_by_condition_value(data):
    (condition,) = _agent(data).conditions
    assert isinstance(condition, IntentMatcher)
    assert condition.intent.name == "Hello"


def test_a_file_type_named_only_by_condition_value():
    (condition,) = _agent({"predefinedType": "when_file_received", "conditionValue": "pdf"}).conditions
    assert isinstance(condition, FileTypeMatcher)
    assert condition.allowed_types == "application/pdf"


@pytest.mark.parametrize("key", ["conditions", "condition"])
def test_custom_conditions_on_the_edge_data(key):
    transition = _agent({"transitionType": "custom", "event": "WildcardEvent",
                         key: ["def c(session):\n    return True"]})
    assert len(transition.conditions) == 1


def test_an_idle_custom_bag_does_not_turn_an_intent_transition_custom():
    """The editor leaves ``custom: {event: "None", condition: []}`` on a predefined transition."""
    (condition,) = _agent({"predefinedType": "when_intent_matched", "intentName": "Hello",
                           "custom": {"event": "None", "condition": []}}).conditions
    assert isinstance(condition, IntentMatcher)
    assert condition.intent.name == "Hello"
