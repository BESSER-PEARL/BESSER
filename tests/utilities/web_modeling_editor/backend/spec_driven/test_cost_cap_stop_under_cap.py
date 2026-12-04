"""A Phase 2 ``cost_cap`` stop with the spend still under the cap gets its COST_CAP frame.

Since the pre-call cost fit (S25), the usual ``cost_cap`` stop is the fit refusing the next
request because the dollars left cannot buy its minimum output: the spend stays under the
cap. The runner used to send COST_CAP only when ``final_cost > cap`` and holds back the
INCOMPLETE frame for ``cost_cap``, so such a run streamed no warning at all, and a free-tier
run lost its "free tier usage limit" wording.
"""
from __future__ import annotations

import asyncio

import pytest

from besser.utilities.web_modeling_editor.backend.services.spec_driven import (
    runner as runner_module,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    SmartGenerationRunner,
)
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven.test_done_verdict import (
    _cleanup,
)
from tests.utilities.web_modeling_editor.backend.spec_driven.test_modify_seed import (
    _FakeClient,
    _StubOrchestrator,
    _build_request,
    _collect_frames,
    _parse,
)


class _StoppedBeforeTheCap(_StubOrchestrator):
    """Phase 2 stopped on ``cost_cap`` at $0.95 of its $1 cap: the fit refused the next call."""

    def _finish(self, method: str) -> str:
        out = super()._finish(method)
        self.client.usage.estimated_cost = 0.95
        self._phase2_exited_cleanly = False
        self._phase2_stop_reason = "cost_cap"
        return out


def _events(monkeypatch, billed_to_user: bool) -> list[dict]:
    def _client(**_):
        client = _FakeClient()
        client.usage.billed_to_user = billed_to_user
        return client

    monkeypatch.setattr(runner_module, "LLMOrchestrator", _StoppedBeforeTheCap)
    monkeypatch.setattr(runner_module, "create_llm_client", _client)
    try:
        frames = asyncio.run(_collect_frames(SmartGenerationRunner(_build_request(), runtime=current_runtime())))
        return [_parse(f) for f in frames]
    finally:
        _cleanup()


@pytest.mark.parametrize("billed_to_user", [True, False])
def test_a_cost_cap_stop_under_the_cap_still_warns(monkeypatch, billed_to_user):
    events = _events(monkeypatch, billed_to_user)

    cap = [e for e in events if e.get("code") == "COST_CAP"]
    assert len(cap) == 1, [e.get("code") for e in events if e.get("code")]
    message = cap[0]["message"]
    # The spend did not pass the cap: the warning must not claim it did.
    assert ">" not in message
    if billed_to_user:
        assert "$1" in message and "$0.95" in message
    else:
        assert "$" not in message
        assert "free tier" in message.lower()

    done = [e for e in events if "incompleteReason" in e]
    assert done and done[-1]["incomplete"] is True
    if not billed_to_user:
        # The card shows no cost on the free tier: the reason names its usage limit, not a cost cap.
        reason = (done[-1]["incompleteReason"] or "").lower()
        assert "$" not in reason and "cost cap" not in reason
        assert "free tier" in reason
