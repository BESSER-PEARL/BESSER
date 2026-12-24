"""run_command and test_api are the two longest tool schemas, resent on every call.

Token analysis of 2026-12-09 (186 runs): the fixed prefix is 37-44% of loop prompt
tokens, and these two descriptions were 1,656 and 2,264 characters. They were
shortened without dropping a rule: each rule below is checked by a phrase that
carries it. The test_api specification guidance is kept word for word (prompt
audit F8: the description is the one text every path offering the tool carries).
"""
from besser.spec_driven_agent.agent.tools import EXECUTION_TOOLS, VALIDATION_TOOLS

RUN_COMMAND = next(t for t in EXECUTION_TOOLS if t["name"] == "run_command")
TEST_API = next(t for t in VALIDATION_TOOLS if t["name"] == "test_api")

RUN_COMMAND_RULES = (
    "stdout", "stderr", "workspace root", "working_dir", "`cd`", "own command only",
    "export X=1", "source .venv/bin/activate", "carry over", "keeps running", "curl",
    "discarded", "to a file", "120-second", "`timeout`", "everything it started",
    "earlier background processes", "in the background", "restarted", "one-off sandbox",
    "exit_code", "';'", "earlier one failed", "Destructive or exfiltrating", "refused",
    "15k", "full_output_path", "missing_command=true", "failed, not", "git is not installed",
    "not a git repository", "in the order given",
    "dist/, build/ and target/ are not delivered", "to deliverables/",
)
TEST_API_RULES = (
    "isolated copy", "fresh SQLite", "20 requests", "within this call only", "{{n.path}}",
    "{{0.room.id}}", "header values", "expected_fields", "inside lists", "{{2.items.0.id}}",
    "register and log in", "Bearer {{1.access_token}}", "token field the login response really has",
    "Authorization, Accept, Content-Type, Accept-Language, If-Match, If-None-Match, Idempotency-Key",
    "X-API-Key", "cookies", "redacted", "form", "files", "multipart", "2xx", "dotted JSON path",
    "Test happy paths AND invalid input/state transitions from the original specification.",
    "at most 10", "rerun after code changes", "failures block completion", "scenario_id",
    "correction_reason", "whole scenario", "leaves out a request which passed is refused",
    "their own scenario_id",
    "Never weaken the specification to make broken code pass. Derive expected values from the "
    "original specification, not the current implementation.",
    "'list'", "previous version's", "'get'", "last report", "without executing", "'run' (default",
    "replays", "Inspect failed tests before changing either code or expectations.", "'retire'",
    "reported as retired", "No shell or external URLs", "Passing proves only the submitted scenario",
)


def test_run_command_keeps_every_rule_in_fewer_characters():
    text = RUN_COMMAND["description"]
    assert [rule for rule in RUN_COMMAND_RULES if rule not in text] == []
    assert len(text) <= 1_350


def test_test_api_keeps_every_rule_in_fewer_characters():
    text = TEST_API["description"]
    assert [rule for rule in TEST_API_RULES if rule not in text] == []
    assert len(text) <= 2_100
