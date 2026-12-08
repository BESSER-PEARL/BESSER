"""One LLM call cannot spend past the cost cap (S25).

The cap used to be checked only between calls, so the last call could overshoot
it by its whole output reservation. ``LLMOrchestrator._send_fitted`` now caps
``max_tokens`` to what the dollars left buy after the request's estimated input,
and sends nothing when they buy less than ``MIN_OUTPUT_TOKENS``.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

from besser.spec_driven_agent.agent.compaction import MIN_OUTPUT_TOKENS, _estimate_tokens, estimate_prefix_tokens
from besser.spec_driven_agent.errors import DeadlineReached
from besser.spec_driven_agent.execution.deadline import CostCapReached, fit_max_tokens
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from tests.spec_driven_agent.scripted_rig import ScriptedAgent, run_scripted
from tests.spec_driven_agent.test_scripted_loop_structure import TASKS, _no_app_boot, shelf_script

MODEL = "claude-sonnet-4-6"
SYSTEM = "You customize a generated FastAPI backend. Keep the model's names."
TOOLS = [{"name": "write_file", "description": "Write a file.",
          "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}]
WORDS = ("model", "class", "shelf", "book", "router", "def", "return", "pages", "total", "author",
         "import", "from", "async", "await", "session", "query", "{", "}", "(", ")", "=", ":")


class _FullReplyClient:
    """Bills each request as if its reply used all of its ``max_tokens``; its input is the
    harness's own estimate off by up to 10% either way."""

    def __init__(self, rates: dict[str, float], max_tokens: int, rng: random.Random):
        self.model = MODEL
        self.max_tokens = max_tokens
        self.usage = UsageTracker(MODEL, billed=True)
        self.usage.pricing = rates
        self.rng = rng
        self.sent: list[int] = []
        self.worst_input_error_usd = 0.0

    def send(self, prefix_tokens: int, history: list[dict]) -> dict:
        estimate = prefix_tokens + _estimate_tokens(history)
        billed = int(estimate * self.rng.uniform(0.9, 1.1))
        self.worst_input_error_usd = max(self.worst_input_error_usd,
                                         (billed - estimate) * self.usage.pricing["input"] / 1_000_000)
        self.sent.append(self.max_tokens)
        self.usage.record(SimpleNamespace(input_tokens=billed, output_tokens=self.max_tokens,
                                          cache_creation_input_tokens=0, cache_read_input_tokens=0))
        return {"content": [{"type": "text", "text": "ok"}], "stop_reason": "max_tokens"}


def _orchestrator(client, max_cost_usd) -> LLMOrchestrator:
    orchestrator = LLMOrchestrator.__new__(LLMOrchestrator)
    orchestrator.client = client
    orchestrator.max_cost_usd = max_cost_usd
    return orchestrator


def _words(rng: random.Random, n: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n))


def _drive(client, orchestrator, rng, cost_limit) -> bool:
    """Send until the between-call check stops the loop or a call is not sent; True on the latter."""
    prefix = estimate_prefix_tokens(SYSTEM, TOOLS)
    history = [{"role": "user", "content": _words(rng, rng.randint(50, 4_000))}]
    for _ in range(300):
        if client.usage.estimated_cost >= cost_limit:   # the existing between-call check
            return False
        try:
            response = orchestrator._send_fitted(SYSTEM, TOOLS, prefix, history,
                                                 lambda: client.send(prefix, history),
                                                 cost_limit=cost_limit)
        except CostCapReached:
            return True
        history = history + [{"role": "assistant", "content": response["content"]},
                             {"role": "user", "content": _words(rng, rng.randint(10, 3_000))}]
    raise AssertionError("the loop never stopped")


def test_the_final_cost_never_exceeds_the_cap_by_more_than_one_input_estimate_error():
    for seed in range(120):
        rng = random.Random(seed)
        rates = {"input": rng.choice([0.1, 0.8, 3.0, 15.0]), "output": rng.choice([0.4, 4.0, 15.0, 75.0])}
        rates["cache_write"] = rates["input"] * rng.choice([1.0, 1.25])
        rates["cache_read"] = rates["input"] * 0.1
        client = _FullReplyClient(rates, rng.choice([8_192, 32_768, 64_000]), rng)
        cap = rng.uniform(0.02, 2.0)
        limit = cap * rng.choice([1.0, 0.75])   # the whole cap (repair) or Phase 2's share
        _drive(client, _orchestrator(client, cap), rng, limit)

        spent = client.usage.estimated_cost
        assert spent <= limit + client.worst_input_error_usd + 1e-9, (
            f"seed {seed}: ${spent:.4f} spent on a ${limit:.4f} limit; replies sent with {client.sent}")
        assert all(tokens >= min(MIN_OUTPUT_TOKENS, client.max_tokens) for tokens in client.sent)


def test_no_request_is_sent_when_the_dollars_left_buy_less_than_the_minimum_reply():
    rng = random.Random(7)
    rates = {"input": 3.0, "output": 15.0, "cache_write": 3.75, "cache_read": 0.3}
    client = _FullReplyClient(rates, 32_768, rng)
    # $0.05 buys ~3.3k output tokens at $15/M, before any input.
    orchestrator = _orchestrator(client, 0.05)
    stopped = _drive(client, orchestrator, rng, 0.05)

    assert stopped and client.sent == []
    assert client.max_tokens == 32_768   # the client's own limit is restored


def test_the_stop_ends_a_repair_attempt_as_a_deadline_does():
    """Repair's loop ends its attempt on a ``DeadlineReached`` that is not a cancel, as on its cost check."""
    error = CostCapReached("the $0.05 cost cap buys no reply")
    assert isinstance(error, DeadlineReached) and not error.cancelled


def test_a_zero_priced_route_is_unaffected():
    rng = random.Random(3)
    client = _FullReplyClient(dict.fromkeys(("input", "output", "cache_write", "cache_read"), 0.0), 32_768, rng)
    orchestrator = _orchestrator(client, 0.0001)
    prefix = estimate_prefix_tokens(SYSTEM, TOOLS)
    history = [{"role": "user", "content": _words(rng, 3_000)}]
    for _ in range(5):
        orchestrator._send_fitted(SYSTEM, TOOLS, prefix, history, lambda: client.send(prefix, history),
                                  cost_limit=0.0001)
    assert client.sent == [32_768] * 5


def test_fit_max_tokens():
    assert fit_max_tokens(0.15, 15.0) == 10_000
    assert fit_max_tokens(-1.0, 15.0) == 0
    assert fit_max_tokens(0.15, 0.0) is None   # a free reply: the dollars do not bound it


class _CapBuysNoReplyAgent(ScriptedAgent):
    """After its second Phase 2 request the cap is left with ~$0.03: under Phase 2's share
    check, but less than the input plus a 4,096-token reply cost."""

    def reply(self, kind):
        if kind == "phase2" and self.phase() == "phase2" and len(self.sent["phase2"]) == 2:
            self.orchestrator.max_cost_usd = self.orchestrator.client.usage.estimated_cost + 0.03
        return super().reply(kind)


def test_phase2_stops_on_the_cost_cap_without_sending_a_request_it_cannot_pay_for(tmp_path, monkeypatch):
    _no_app_boot(monkeypatch)
    agent = _CapBuysNoReplyAgent(str(tmp_path), shelf_script(), TASKS)
    orchestrator = run_scripted(tmp_path, agent)

    assert orchestrator._phase2_stop_reason == "cost_cap"
    assert len(agent.sent["phase2"]) == 3   # the third reply was paid for; no fourth was sent
    assert agent.sent["phase3"] == []
    assert orchestrator.client.usage.estimated_cost <= orchestrator.max_cost_usd
