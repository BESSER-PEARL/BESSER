"""The trace and the recipe say which model served each turn, why it stopped and how long it took.

Harness audit F10 (9 December 2026): ``turn_end`` carried only the turn number
and cumulative usage, so the audit had to difference counters and could not
tie a slow turn or a cache miss to a model; the 125-280 s each free run lost
to a fallback hop showed only in container logs; and the recipe's
``limits.turns`` said 120 while the loop stops at 480 turns (``_turn_guard``).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import openai

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers import llm_client
from besser.spec_driven_agent.state.tracing import TRACE_FILENAME
from tests.spec_driven_agent.run_transport import ScriptedModel, Step, openai_run_client
from tests.spec_driven_agent.shelf_app import shelf_model

TASK = "Add a GET /book/stats/ endpoint returning the total page count of all books"
MODEL = "MiniMaxAI/MiniMax-M3"


def _drop_task(model: ScriptedModel) -> Step:
    task = next(t["id"] for t in model.orchestrator.executor.task_snapshot() if t["text"] == TASK)
    return Step(calls=[("task_list", {"drop": [{"id": task, "reason": "not needed for this test"}]})])


def test_each_turn_end_names_its_model_stop_and_seconds(tmp_path):
    model = ScriptedModel(str(tmp_path), [_drop_task, Step(text="All checklist items are closed.")], [TASK])
    client, _ = openai_run_client(MODEL, model)
    orchestrator = LLMOrchestrator(
        llm_client=client, domain_model=shelf_model(), output_dir=str(tmp_path), max_turns=20,
        use_streaming=True, on_text=lambda text: None, enable_requirements_ledger=False, auto_fix_issues=False)
    model.orchestrator = orchestrator
    orchestrator.run("Build a REST API for my book shelf, with a stats endpoint for page totals.")

    with open(tmp_path / TRACE_FILENAME, encoding="utf-8") as trace:
        ends = [r["payload"] for r in map(json.loads, trace) if r.get("event") == "turn_end"]
    assert [(e["stop_reason"], e["finish_reason"]) for e in ends[:2]] == [("tool_use", "tool_calls"),
                                                                       ("end_turn", "stop")]
    for end in ends:
        assert end["model"] == MODEL
        assert isinstance(end["seconds"], float) and 0 <= end["seconds"] < 60


def test_a_fallback_hop_records_the_seconds_spent_on_the_model_it_left(monkeypatch):
    """flint's 524 came after about 125 s (run 81093ea); the hop to qwen4 now says so."""
    gateway, local_url = "https://api.commandcode.ai/provider/v1", "http://ollama.example.invalid:11434/v1"
    clock = [0.0]
    monkeypatch.setattr(llm_client, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda s: None))

    def client(**kwargs):
        def create(**call):
            if kwargs["base_url"] == gateway:
                clock[0] += 125.0
                raise openai.APIStatusError("Error code: 524", body=None, response=httpx.Response(
                    524, request=httpx.Request("POST", gateway)))
            delta = SimpleNamespace(content="ok", tool_calls=None)
            return iter([SimpleNamespace(model=call["model"], usage=None, choices=[
                SimpleNamespace(delta=delta, finish_reason="stop")])])
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(llm_client, "openai_client", client)
    provider = llm_client.OpenAIProvider(
        api_key="free", model="recursive/flint-v1.1:free", base_url=gateway, free_route=True,
        server_paid_routes=(gateway,), fallback=[(local_url, "local-token", "qwen4:35b-a3b")])
    provider.chat("sys", [{"role": "user", "content": "hi"}], tools=[])

    assert provider.usage.summary()["model_hops"] == [
        {"model": "qwen4:35b-a3b", "reason": "unavailable", "from_api_call": 1, "seconds": 125.0}]
