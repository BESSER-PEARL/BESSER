"""Unit tests for structured-429 quota classification and judge telemetry."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from besser.llm import retry
from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers import llm_client
from besser.spec_driven_agent.providers.llm_client import OpenAIProvider, UpstreamLLMError, UsageTracker


class _StatusError(Exception):
    def __init__(self, message: str, *, status_code: int | None = None, response_status: int | None = None):
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code
        if response_status is not None:
            self.response = SimpleNamespace(status_code=response_status)


class TestStructured429QuotaExhausted:
    @pytest.mark.parametrize(
        "message",
        [
            "You've used all free requests for today",
            "Requests for today have been exhausted",
            "Allowance exceeded: 100 requests per day",
            "Daily quota exhausted; quota resets at 00:00Z",
            # Command Code's plan window (run c71d5fbe, 2026-12-08): 11 chain models x 5 attempts.
            "You've reached your 5-hour usage limit for your plan. Your limit resets at "
            "2026-12-08T20:40:13.191Z. Please wait for the window to reset or upgrade your plan to continue.",
        ],
    )
    def test_status_code_429_without_429_in_text_is_quota_exhausted(self, message):
        assert retry.is_quota_exhausted(_StatusError(message, status_code=429)) is True
        assert retry.is_quota_exhausted(_StatusError(message, response_status=429)) is True

    def test_status_code_429_transient_message_is_not_quota_exhausted(self):
        err = _StatusError("Rate limit exceeded, retry shortly", status_code=429)
        assert retry.is_quota_exhausted(err) is False

    def test_non_429_status_with_quota_phrase_without_quota_or_limit_word_is_false(self):
        err = _StatusError("You've used all free requests for today", status_code=503)
        assert retry.is_quota_exhausted(err) is False

    def test_unstructured_error_without_429_quota_or_limit_is_false(self):
        assert retry.is_quota_exhausted(Exception("You've used all free requests for today")) is False

    def test_prepaid_insufficient_credits_remains_quota_exhausted(self):
        assert retry.is_quota_exhausted(_StatusError("insufficient credits", status_code=400)) is True

    def test_openai_provider_fast_fails_on_structured_429(self, monkeypatch):
        provider = OpenAIProvider(
            api_key="sk-test",
            model="meituan/LongCat-2.0:free",
            fallback=("http://127.0.0.1:9/v1", "tok", "qwen3.8:27b"),
        )
        err = _StatusError("You've used all free requests for today", status_code=429)
        calls = []

        class _Completions:
            def create(self, **kwargs):
                calls.append(1)
                raise err

        provider._client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
        sleeps = []
        fallback_reasons = []
        monkeypatch.setattr(llm_client.time, "sleep", lambda s: sleeps.append(s))
        monkeypatch.setattr(
            provider,
            "_activate_fallback",
            lambda e: (fallback_reasons.append(str(e)), False)[1],
        )

        with pytest.raises(UpstreamLLMError):
            provider.chat("sys", [{"role": "user", "content": "hi"}], tools=[])

        assert calls == [1]
        assert sleeps == []
        assert fallback_reasons == ["You've used all free requests for today"]


class _JudgeClient:
    model = "claude-sonnet-5-5"

    def __init__(self, script, planning_model=None):
        self._client = object()
        self.usage = UsageTracker("mock-model")
        self.planning_model = planning_model
        self._script = list(script)
        self.calls = []

    def chat(self, system, messages, tools, force_tool=None, model_override=None):
        self.calls.append(model_override)
        step = self._script.pop(0)
        if step == "empty":
            return {"stop_reason": "end_turn", "content": [SimpleNamespace(type="text", text="no")]}
        if step == "raise":
            raise RuntimeError("simulated judge failure")
        return {
            "stop_reason": "tool_use",
            "content": [SimpleNamespace(type="tool_use", name=force_tool, input=step)],
        }


REQUIREMENTS = [
    {"id": 1, "text": "Room numbers are unique", "kind": "uniqueness"},
    {"id": 2, "text": "Guests never exceed capacity", "kind": "rule"},
]

GOOD_VERDICTS = {
    "verdicts": [
        {"id": 1, "status": "implemented", "evidence": [{"path": "room.py", "line": "unique=True"}]},
        {"id": 2, "status": "missing", "note": "no capacity check"},
    ]
}


class TestJudgeTelemetry:
    @pytest.fixture(autouse=True)
    def _no_sleep(self, monkeypatch):
        monkeypatch.setattr(ledger.time, "sleep", lambda seconds: None)

    def test_primary_judge_records_calls_duration_and_logs_info(self, monkeypatch, caplog):
        ticks = iter([10.0, 11.25])
        monkeypatch.setattr(ledger.time, "monotonic", lambda: next(ticks))
        client = _JudgeClient([GOOD_VERDICTS])

        with caplog.at_level(logging.INFO, logger=ledger.logger.name):
            verdicts = ledger.judge_coverage(REQUIREMENTS, "### room.py\nunique=True", client)

        assert verdicts is not None
        assert [v["status"] for v in verdicts] == ["implemented", "missing"]
        assert ledger.last_judge_calls == 1
        assert ledger.last_rejudge_calls == 0
        assert ledger.last_judge_seconds == pytest.approx(1.25)
        info_lines = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        assert any(
            "judge_calls=1" in msg and "rejudge_calls=0" in msg and "judge_seconds=1.250" in msg
            for msg in info_lines
        )

    def test_retried_judge_counts_all_attempts_and_logs_on_failure(self, monkeypatch, caplog):
        ticks = iter([20.0, 22.5, 30.0, 33.0])
        monkeypatch.setattr(ledger.time, "monotonic", lambda: next(ticks))

        recovering = _JudgeClient(["empty", GOOD_VERDICTS])
        with caplog.at_level(logging.INFO, logger=ledger.logger.name):
            verdicts = ledger.judge_coverage(REQUIREMENTS, "digest", recovering)
        assert verdicts is not None
        assert ledger.last_judge_calls == 2
        assert ledger.last_rejudge_calls == 0
        assert ledger.last_judge_seconds == pytest.approx(2.5)

        caplog.clear()
        failing = _JudgeClient(["raise", "raise"])
        with caplog.at_level(logging.INFO, logger=ledger.logger.name):
            assert ledger.judge_coverage(REQUIREMENTS, "digest", failing) is None
        assert ledger.last_judge_calls == 2
        assert ledger.last_rejudge_calls == 0
        assert ledger.last_judge_seconds == pytest.approx(3.0)
        assert any("judge_calls=2" in r.getMessage() and "judge_seconds=3.000" in r.getMessage()
                   for r in caplog.records if r.levelno == logging.INFO)

    def test_rejudge_sweep_counts_rejudge_calls_separately(self, monkeypatch, caplog):
        ticks = iter([50.0, 50.75])
        monkeypatch.setattr(ledger.time, "monotonic", lambda: next(ticks))
        client = _JudgeClient([GOOD_VERDICTS])
        previous = [{"id": 2, "status": "unverified", "evidence": "", "note": "missing file"}]

        with caplog.at_level(logging.INFO, logger=ledger.logger.name):
            verdicts = ledger.judge_coverage(
                REQUIREMENTS, "digest", client, previous_verdicts=previous,
            )

        assert verdicts is not None
        assert ledger.last_judge_calls == 0
        assert ledger.last_rejudge_calls == 1
        assert ledger.last_judge_seconds == pytest.approx(0.75)
        assert any(
            "judge_calls=0" in r.getMessage() and "rejudge_calls=1" in r.getMessage()
            for r in caplog.records if r.levelno == logging.INFO
        )

    def test_early_returns_reset_stale_telemetry(self, monkeypatch):
        ticks = iter([1.0, 2.0, 3.0, 3.1, 4.0, 4.05])
        monkeypatch.setattr(ledger.time, "monotonic", lambda: next(ticks))

        ledger.judge_coverage(REQUIREMENTS, "digest", _JudgeClient([GOOD_VERDICTS]))
        assert ledger.last_judge_calls == 1

        # Digest omitted -> 0 calls
        assert ledger.judge_coverage(REQUIREMENTS, None, _JudgeClient([])) is None
        assert ledger.last_judge_calls == 0
        assert ledger.last_rejudge_calls == 0
        assert ledger.last_judge_seconds == pytest.approx(0.1)

        # Budget/stop gate blocks attempt -> 0 calls
        assert ledger.judge_coverage(REQUIREMENTS, "digest", _JudgeClient([]), can_call=lambda: False) is None
        assert ledger.last_judge_calls == 0
        assert ledger.last_rejudge_calls == 0
        assert ledger.last_judge_seconds == pytest.approx(0.05)

        # Empty requirements -> resets telemetry
        assert ledger.judge_coverage([], "digest", _JudgeClient([])) is None
        assert ledger.last_judge_calls == 0
        assert ledger.last_rejudge_calls == 0
        assert ledger.last_judge_seconds == 0.0
