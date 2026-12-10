"""What the requirements judge writes to the Claude prompt cache, and which verdicts a modify run carries.

Cache. 234 Claude judge and re-judge calls recorded 2026-12-04..07 (the s34 benchmark chains and
the harness-out sweeps) wrote nothing to the cache: they ran before #886, when a one-shot forced call
sent no ``cache_control`` at all (#788 had measured a 47k-token judge prompt written to a cache
nothing read). #886 opted the judge back in with ``cache_messages=True``, which marks the end
of its only message: every judge and re-judge prompt (33-53k tokens) is written at 1.25x again,
and nothing reads it back. A retry goes to the primary model (another cache), the re-judge sends
a focused digest, and a later round's judge sends a changed tree. What the judge and every
re-judge do share, byte for byte and in every run, is the tool definition and the judge's
instructions: that prefix is cached, the message is not.

Carry. A modify run keeps a previous verdict whose files it left byte-identical (``development``
already did; replayed on the 32 edit steps of the s34 CRM chains it kept 16% of 1,472 base verdicts,
and 80% had a cited file or a file they rest on changed). The judge's trace record gave only how
many it judged; it now names the ids it kept.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import anthropic.types as at
import pytest

from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers.llm_client import ClaudeLLMClient
from tests.spec_driven_agent.test_modify_requirement_scope import (
    CUSTOMERS_PY, ORIGINAL, PREVIOUS, _Client, _orchestrator, _seed, _write,
)

SPEC = "Customers can be listed. An order needs a quantity of at least one."
DIGEST = "### backend/routers/customers.py\ndef list_customers():\n    return []\n"
FOCUSED = "### backend/routers/customers.py\ndef list_customers():\n    return []\n\n### backend/main_api.py\n"
REQUIREMENTS = [{"id": 1, "text": "Customers can be listed", "kind": "action"}]
REJECTED = [{"id": 1, "status": "unverified", "evidence": [{"path": "x.py", "line": "y"}],
             "note": "the cited line is not in x.py"}]


def _verdicts_reply():
    block = at.ToolUseBlock(type="tool_use", id="toolu_1", name="submit_verdicts", input={"verdicts": [
        {"id": 1, "status": "implemented", "note": "listed",
         "evidence": [{"path": "backend/routers/customers.py", "line": "def list_customers():"}]}]})
    return SimpleNamespace(stop_reason="tool_use", content=[block], usage=at.Usage(input_tokens=1, output_tokens=1))


def _marked(blocks) -> bool:
    return isinstance(blocks, list) and any(isinstance(b, dict) and "cache_control" in b for b in blocks)


@pytest.mark.parametrize("model", ["claude-haiku-5-5", "claude-sonnet-5-5"])
def test_the_judge_and_its_re_judge_cache_their_shared_prefix_and_not_their_prompt(model, monkeypatch):
    """claude-haiku-5-5 takes a forced tool_choice; claude-sonnet-5-5 400s on one, so its forced
    call is tool_choice auto plus an instruction (_chat_forced_via_auto)."""
    monkeypatch.setenv("BESSER_LLM_PLANNING_MODEL", "primary")  # one model: one cache
    client = ClaudeLLMClient(api_key="sk-ant-test", model=model, max_retries=0)
    client._client = MagicMock()
    client._client.messages.create.side_effect = [_verdicts_reply(), _verdicts_reply()]

    ledger.judge_coverage(REQUIREMENTS, DIGEST, client, original_spec=SPEC)
    ledger.judge_coverage(REQUIREMENTS, FOCUSED, client, original_spec=SPEC, previous_verdicts=REJECTED)

    judge, rejudge = [call.kwargs for call in client._client.messages.create.call_args_list]
    for request in (judge, rejudge):
        assert _marked(request["system"]) and _marked(request["tools"])
        # The prompt is unique to the call: a write there is a 25% surcharge nothing reads back.
        assert not any(_marked(message["content"]) for message in request["messages"])
    # The cached prefix is byte-identical in both, so the re-judge reads what the judge wrote.
    assert judge["tools"] == rejudge["tools"] and judge["system"] == rejudge["system"]


def test_the_judge_prompt_puts_what_every_call_shares_first_and_what_varies_last():
    """The specification and the code first, the citation feedback and the requirements last:
    the providers that cache any prefix (OpenAI, vLLM, Ollama) reuse the judge's on its re-judge."""
    judge = ledger.judge_prompt(REQUIREMENTS, DIGEST, original_spec=SPEC)
    rejudge = ledger.judge_prompt(REQUIREMENTS, FOCUSED, original_spec=SPEC, previous_verdicts=REJECTED)
    shared = ledger.judge_prompt(REQUIREMENTS, "", original_spec=SPEC).split("## Generated code")[0]
    assert judge.startswith(shared) and rejudge.startswith(shared + "## Generated code\n\n" + FOCUSED)
    assert rejudge.index(FOCUSED) < rejudge.index("## Previous citation verification") < rejudge.index(
        "## Requirements")


def test_the_judge_record_names_the_verdicts_it_carried(tmp_path, monkeypatch):
    """The run trace says which verdicts stood without a call, not only how many were judged."""
    refs = ("ra", "rb", "rc")  # the editor's ledger: the previous run implemented R1 and R2, left R3 missing
    _seed(tmp_path, previous=[dict(item, ref=ref) for item, ref in zip(PREVIOUS, refs)])
    client = _Client()
    orch = _orchestrator(tmp_path, client, instructions=ORIGINAL, stated_requirements=[
        {"id": ref, "text": item["text"], "kind": item["kind"]} for item, ref in zip(PREVIOUS, refs)])
    _write(tmp_path, "backend/routers/customers.py", CUSTOMERS_PY + "\n# paged\n")  # this run's edit: R2's file
    events = []
    orch._trace = type("Trace", (), {"write": lambda self, event, **fields: events.append((event, fields))})()

    def judge(requirements, digest, llm_client, **kwargs):
        client.usage.api_calls += 1
        return [{**item, "note": "", "evidence": "", "status": "missing"} for item in requirements]
    monkeypatch.setattr(ledger, "judge_coverage", judge)

    orch._collect_requirement_issues()

    [record] = [fields for event, fields in events if fields.get("purpose") == "requirements_judge"]
    assert record["requirements"] == 1 and record["carried"] == [1, 3]
