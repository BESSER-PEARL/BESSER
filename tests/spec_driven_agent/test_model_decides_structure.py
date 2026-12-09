"""The model decides the structure; the request decides the behaviour the model lacks.

Rule 3 of the Phase 2 system prompt said "The specification OUTRANKS the
model wherever the two disagree or the model is silent ... anything else",
and the planner said "THE DOMAIN MODEL IS NOT THE SPEC". Together they let
the agent restructure model elements. Run a3985fd5 on experimental (event
registration, qwen4:35b-a3b) recorded ``model_drift``: ``Event.venue`` and
``Participant.organisation`` became text columns and the ``venue`` and
``organisation`` associations were ``not_in_code``. The generated ORM said
"Per the specification, an event's venue is a plain required text field ...
not a link to a Venue record". That contradicts Rule 11, the data contract and
the model-conformance check (prompt audit 2026-12-09, F1).

The behaviour half stays: a spec's initial value, status vocabulary or rule
the model lacks or gets wrong is still implemented in code
(test_derived_enum_initial_state). Adding is allowed; replacing, removing or
weakening a model element is not, and a disagreement is reported so the user
can update the model.

These tests pin prompt text; no generation run was made, so they are not
behavioural evidence.
"""

from besser.BUML.metamodel.structural import (
    BinaryAssociation,
    Class,
    DomainModel,
    Multiplicity,
    Property,
    StringType,
)
from besser.spec_driven_agent.agent.prompt_builder import build_system_prompt
from besser.spec_driven_agent.planning.gap_analyzer import _SYSTEM_PROMPT as PLANNER


def _event_model() -> DomainModel:
    venue = Class(name="Venue")
    venue.attributes = {Property(name="name", type=StringType)}
    event = Class(name="Event")
    event.attributes = {Property(name="title", type=StringType)}
    held_at = Property(name="venue", type=venue, multiplicity=Multiplicity(1, 1))
    hosts = Property(name="events", type=event, multiplicity=Multiplicity(0, "*"))
    return DomainModel(name="Events", types={venue, event},
                       associations={BinaryAssociation(name="venue", ends={held_at, hosts})})


def _flat(text: str) -> str:
    return " ".join(text.split())


def _prompt() -> str:
    return _flat(build_system_prompt(
        _event_model(), None, None, inventory="", max_turns=10,
        instructions="Each event has a venue, written on the poster as plain text."))


def _rule(prompt: str, number: int) -> str:
    start = prompt.index(f"{number}. **")
    return prompt[start:prompt.index(f"{number + 1}. **", start)]


def test_rule3_gives_structure_to_the_model():
    rule = _rule(_prompt(), 3)
    assert "OUTRANKS" not in rule and "anything else" not in rule
    assert "The model decides the structure" in rule
    assert "never replace, remove or weaken a model element" in rule
    assert "an association stays a link to the other record (not a text field)" in rule


def test_rule3_keeps_the_behaviour_the_model_lacks():
    rule = _rule(_prompt(), 3)
    assert "implement what the specification says, in the code" in rule
    assert "initial or default value" in rule and "status vocabulary" in rule


def test_a_disagreement_is_reported_not_acted_on():
    rule = _rule(_prompt(), 3)
    assert "name the model element and the specification text" in rule
    assert "final summary" in rule


def test_rule11_checks_associations_and_optionality():
    rule = _rule(_prompt(), 11)
    assert "associations" in rule and "required/optional" in rule
    assert "the LLM judges" not in rule


def test_the_planner_adds_to_the_model_and_never_weakens_it():
    low = _flat(PLANNER).lower()
    assert "not the spec" not in low
    assert "the user request is the authority" not in low
    assert "never replace or weaken a model element" in low
    # The lossy-model point stays: the planner is still the only step that sees both.
    assert "you are the only step that sees" in low


def test_the_conversion_issues_note_cites_the_behaviour_half():
    model = _event_model()
    model.conversion_issues = [{"expression": "context Event inv: self.title <> ''", "reason": "unsupported"}]
    prompt = _flat(build_system_prompt(model, None, None, inventory="", instructions="x", max_turns=10))
    assert "(Rule 3: the specification decides the behaviour)" in prompt
    assert "the specification decides, not the model" not in prompt
