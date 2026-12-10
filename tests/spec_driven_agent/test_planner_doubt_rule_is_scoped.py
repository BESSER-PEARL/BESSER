"""The planner's tie-break adds work only for things the request names.

The planner system prompt said "drop" a task you cannot tie to the request
and "Never propose one the request did not mention", and also, unscoped,
"When in doubt, emit tasks" and (in a CRITICAL bullet) "do NOT return an
empty array". Faced with both, planners filled the list: a librarian role
and copy logic nobody asked for in library_loans (paper-eval review
2026-12-08, T1/T15/T16), a Statistics view and a duplicate frontend task in
two live edit runs (prompt audit 2026-12-09, F2). Every task is an open
checklist item the coding agent must finish or drop.

What the doubt rule protected stays: an empty list skips the coding pass, so
the prompt keeps "empty only for a plain CRUD app over exactly the model" and
adds a task when it cannot tell whether the scaffold already does something
the request names.

These tests pin prompt text; no planner replay was possible without paid
credits, so they are not behavioural evidence.
"""

from besser.spec_driven_agent.planning.gap_analyzer import _SYSTEM_PROMPT

LOW = " ".join(_SYSTEM_PROMPT.lower().split())


def test_no_unscoped_doubt_rule():
    assert "when in doubt" not in LOW
    assert "do not return an empty array" not in LOW


def test_the_tie_break_is_limited_to_what_the_request_names():
    assert "cannot tell whether the scaffold already does something the request names" in LOW
    assert "add a task for it" in LOW


def test_an_empty_list_stays_reserved_for_a_plain_crud_request():
    assert "empty array only when" in LOW
    assert "plain crud" in LOW
    assert "skips the coding pass" in LOW


def test_the_scope_rules_stay():
    assert "if you can't tie a task to one of those, drop it" in LOW
    assert "never propose one the request did not mention" in LOW
