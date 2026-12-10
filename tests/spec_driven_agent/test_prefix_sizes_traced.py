"""The trace records what the fixed Phase 2 prefix is made of, section by section.

Token analysis of 2026-12-09 and prompt audit F5: the system prompt plus tool
schemas are 37-44% of loop prompt tokens, and on a 60k window 10-20k tokens of
it, but the live split by section (inventory, endpoint/client section,
requirements, models) was never recorded, only estimated on fixtures. A
``prompt_prefix`` event now gives it for every Phase 2 run.
"""
import json

from besser.spec_driven_agent.state.tracing import TRACE_FILENAME
from tests.spec_driven_agent.prompt_budget import breakdown, phase2_request, shelf_fixture


def test_phase2_traces_its_prefix_by_section_and_tool(tmp_path):
    system, tools = phase2_request(shelf_fixture(), tmp_path, tracing=True)
    records = [json.loads(line) for line in (tmp_path / TRACE_FILENAME).read_text(encoding="utf-8").splitlines()]
    events = [r["payload"] for r in records if r["event"] == "prompt_prefix"]

    assert len(events) == 1
    event, expected = events[0], breakdown(system, tools)
    assert event["phase"] == "phase2"
    assert event["system_chars"] == expected["system_chars"] == sum(event["sections"].values())
    assert event["sections"] == expected["sections"]
    assert event["tools_chars"] == expected["tools_chars"]
    assert event["tools"] == expected["tools"]
    assert event["recap_model"] is False
    assert event["prefix_tokens"] > 0
