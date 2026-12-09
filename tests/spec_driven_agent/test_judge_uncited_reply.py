"""A judgment that answers implemented with no citation at all is a malformed reply, retried once.

Live evidence, ``harness-out/live/b6-clinic.jsonl`` (commit ``a334e38eb``, J6), recorded in
``fixtures/run_b6_uncited_judge/judge_replies.json``: in runs 1 and 3 the judge, served by the planning
model (the cost of each call is claude-haiku-5-5's price for its tokens, one API call), answered
``implemented`` for 16 of 17 requirements with a correct note and no citation the parser read, and run 3's
two focused re-judges did the same (3 and 14 uncited implemented). Every verdict came back with its
``status``, the last field, so no reply was cut. The replies were as long as the cited ones (2171 and
2276 output tokens against 1935-2215 for cited first judgments in b4, b5 and b6), while their notes and
statuses come to about 700: the citations were written under a field the parser does not read. J6 named
that field "citations" in the system prompt's field order and in the status description; the tool calls
it ``evidence``. Run 3 ended with 15 ``requirement unverified`` warnings on an app the scorer accepted.

Two changes: the prompt names the tool's own fields, and a judgment whose implemented answers (two or
more) cite nothing gets the one existing retry, on the primary model. Its verdicts are still checked,
and an uncited implemented is never verified.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers.llm_client import UsageTracker

RECORDED = json.loads((Path(__file__).parent / "fixtures" / "run_b6_uncited_judge" / "judge_replies.json")
                      .read_text(encoding="utf-8"))
RUN_3 = RECORDED["runs"]["3"]
RUN_1 = RECORDED["runs"]["1"]
REQUIREMENTS = [{key: item[key] for key in ("id", "text", "kind", "met_by")} for item in RUN_3["verdicts"]]
JUDGED = [item for item in RUN_3["verdicts"] if item["kind"] != ledger.INSTRUCTION_KIND]


def _uncited(shape: str) -> dict:
    """Run 3's first judgment as parsed: implemented, its note, no citation read (``shape`` says how)."""
    verdicts = []
    for item in JUDGED:
        verdict = {"id": item["id"], "note": item["note"], "status": "implemented"}
        if shape == "empty":
            verdict["evidence"] = []
        elif shape == "other_field":
            verdict["citations"] = [{"path": "backend/routers/appointment.py", "line": "for other in query.all():"}]
        verdicts.append(verdict)
    return {"verdicts": verdicts}


# Run 1's last re-judge, the same model and prompt, cited every answer: the reply the retry should give.
CITED = {"verdicts": [{"id": item["id"], "evidence": item["evidence"], "note": item["note"], "status": "implemented"}
                      for item in RUN_1["verdicts"] if isinstance(item["evidence"], list) and item["evidence"]]}


class _Client:
    """A real provider whose ``chat`` plays back one scripted reply per call ("empty": no tool call)."""

    model = "claude-sonnet-5-5"

    def __init__(self, script):
        self._client = object()
        self.usage = UsageTracker("mock-model")
        self.planning_model = "claude-haiku-5-5"
        self._script = list(script)
        self.calls: list = []

    def chat(self, system, messages, tools, force_tool=None, model_override=None):
        self.calls.append(model_override)
        step = self._script.pop(0)
        if step == "empty":
            return {"stop_reason": "end_turn", "content": [type("T", (), {"type": "text", "text": "no"})()]}
        block = type("B", (), {"type": "tool_use", "name": force_tool, "input": step})()
        return {"stop_reason": "tool_use", "content": [block]}


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(ledger.time, "sleep", lambda seconds: None)


def test_the_recorded_calls_were_complete_uncited_replies_of_the_planning_model():
    planning_price = {"input": 0.1, "output": 0.5}  # claude-haiku-5-5, besser/llm/data/model_catalog.json
    for run in RECORDED["runs"].values():
        first = run["llm_calls"][0]
        assert first["purpose"] == "requirements_judge" and first["api_calls"] == 1
        assert first["citations"] == {"claimed": 16, "verified": 0}
        assert set(first["failures"].values()) == {"no source line is cited"}
        cost = (first["input_tokens"] * planning_price["input"] + first["output_tokens"] * planning_price["output"]) / 1e6
        assert first["cost_usd"] == pytest.approx(cost, abs=1e-6)


def test_the_prompt_names_the_fields_of_the_tool_it_describes():
    item = ledger._SUBMIT_VERDICTS_TOOL["input_schema"]["properties"]["verdicts"]["items"]
    fields = [name for name in item["properties"] if name != "id"]
    [order] = re.findall(r"in the tool's field order: ([^.]*)\.", ledger._JUDGE_SYSTEM_PROMPT)
    named = [part.removeprefix("and ").removeprefix("the ").split()[0] for part in order.split(", ")]
    assert named == fields, "every field the prompt lists is a field of the tool, in its order"
    status = item["properties"]["status"]["description"]
    assert set(re.findall(r"the ([a-z_]+(?:, [a-z_]+)*(?: and [a-z_]+)?) above", status)[0]
               .replace(" and ", ", ").split(", ")) <= set(fields)


@pytest.mark.parametrize("shape", ["absent", "empty", "other_field"])
def test_the_recorded_uncited_judgment_is_retried_once_on_the_primary_model(shape, caplog):
    client = _Client([_uncited(shape), CITED])
    verdicts = ledger.judge_coverage(REQUIREMENTS, "digest", client)
    assert client.calls == ["claude-haiku-5-5", None]
    # A field the tool does not have is named in the log, so the next live reply shows where citations went.
    assert ("verdict fields the tool does not have, not read: citations" in caplog.text) == (shape == "other_field")
    cited = {item["id"]: item["evidence"] for item in verdicts if item["status"] == "implemented"}
    assert cited and all(cited.values())


def test_an_uncited_judgment_the_retry_does_not_improve_is_never_verified(tmp_path):
    client = _Client([_uncited("absent"), _uncited("empty")])
    verdicts = ledger.judge_coverage(REQUIREMENTS, "digest", client)
    assert len(client.calls) == ledger._JUDGE_MAX_ATTEMPTS
    checked = ledger.verify_evidence(verdicts, str(tmp_path))
    judged = [item for item in checked if item["kind"] != ledger.INSTRUCTION_KIND]
    assert {item["status"] for item in judged} == {"unverified"}
    assert all("no source line is cited" in item["note"] for item in judged)


def test_a_retry_that_returns_nothing_keeps_the_uncited_judgment_not_a_judge_failure(tmp_path):
    client = _Client([_uncited("absent"), "empty"])
    verdicts = ledger.judge_coverage(REQUIREMENTS, "digest", client)
    assert verdicts is not None and len(client.calls) == 2
    assert {item["status"] for item in ledger.verify_evidence(verdicts, str(tmp_path))
            if item["kind"] != ledger.INSTRUCTION_KIND} == {"unverified"}


def test_a_judgment_that_cites_or_a_single_uncited_answer_is_not_retried():
    one_uncited = {"verdicts": [*CITED["verdicts"][:-1], {**CITED["verdicts"][-1], "evidence": []}]}
    client = _Client([one_uncited])  # a second call would pop an empty script
    assert ledger.judge_coverage(REQUIREMENTS, "digest", client) is not None
    single = [item for item in REQUIREMENTS if item["id"] == 10]
    client = _Client([{"verdicts": [{"id": 10, "note": "returns before the overlap check", "status": "implemented"}]}])
    assert ledger.judge_coverage(single, "digest", client) is not None
    assert len(client.calls) == 1


def test_the_recorded_rejudge_round_with_three_uncited_answers_is_retried_too():
    # Run 3's first re-judge: 13 unverified and 3 uncited implemented.
    reply = {"verdicts": [{"id": item["id"], "note": item["note"],
                           "status": "implemented" if item["id"] in (2, 3, 4) else "unverified"} for item in JUDGED]}
    client = _Client([reply, CITED])
    ledger.judge_coverage(REQUIREMENTS, "digest", client)
    assert client.calls == ["claude-haiku-5-5", None]


@pytest.mark.parametrize("evidence", [[{"path": "backend/routers/appointment.py", "line": ""}],
                                      [{"path": "backend/routers/appointment.py", "quote": "for other in query.all():"}],
                                      "backend/routers/appointment.py"])
def test_a_judgment_citing_paths_without_a_line_is_uncited_as_the_check_reads_it(evidence, tmp_path):
    # The check reads a citation with no line as none ("no source line is cited"); so does the retry.
    reply = {"verdicts": [{"id": item["id"], "evidence": evidence, "note": item["note"], "status": "implemented"}
                          for item in JUDGED]}
    client = _Client([reply, CITED])
    first = ledger.judge_coverage(REQUIREMENTS, "digest", _Client([reply]))
    assert all("no source line is cited" in item["note"] for item in ledger.verify_evidence(first, str(tmp_path))
               if item["status"] == "unverified" and item["kind"] != ledger.INSTRUCTION_KIND)
    ledger.judge_coverage(REQUIREMENTS, "digest", client)
    assert client.calls == ["claude-haiku-5-5", None]
