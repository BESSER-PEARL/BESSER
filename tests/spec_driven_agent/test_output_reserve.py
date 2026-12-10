"""The reply reservation on a known served window too small for the requested ``max_tokens``.

Evidence (52 free qwen4 runs, 60,000-token served window, December 2026): the reserve was
half of what the prefix left, so a 22,110-token prefix held the history at 18,945 tokens.
The runs compacted 232 times; m05-n1 compacted 5 times in 32 turns and re-read one file 11
times. The largest reply in 2,904 loop turns was 7,470 tokens (p99 3,588). The reserve is
now capped at ``OUTPUT_RESERVE_CEILING``; replayed on the same runs, ~136 compactions.
"""
from __future__ import annotations

import pytest

from besser.spec_driven_agent.agent.compaction import (
    _estimate_tokens,
    fit_output_tokens,
    output_reserve,
)
from besser.spec_driven_agent.pipeline.orchestrator import _history_budget
from tests.spec_driven_agent.scripts.benchmark_shelf import offline_context

QWEN4 = "qwen4:35b-a3b"  # 60,000 served (``_SMALL_CONTEXT_WINDOWS``)
REQUESTED = 32_768
# Largest recorded reply: 7,470 tokens in a loop turn, 8,030 in an earlier audit.
LARGEST_REPLY = 8_030


def test_a_60k_window_with_a_large_prefix_reserves_the_ceiling_not_half():
    with offline_context():
        reserve, history_limit = _history_budget(QWEN4, REQUESTED, 22_110)
    assert reserve == 12_000  # OUTPUT_RESERVE_CEILING
    # Was 18,945 (= (60,000 - 22,110) / 2) for both.
    assert history_limit == 60_000 - 12_000 - 22_110


def test_a_small_prefix_gives_the_history_the_rest_of_the_window():
    with offline_context():
        _, history_limit = _history_budget(QWEN4, REQUESTED, 11_000)
    assert history_limit == 37_000  # was 24,500


def test_a_share_under_the_ceiling_is_still_half():
    """devstral (32,000): half of what a 20,000-token prefix leaves is below the ceiling."""
    with offline_context():
        assert output_reserve("devstral:24b", REQUESTED, 20_000) == 6_000
        assert output_reserve("devstral:24b", REQUESTED, 30_000) == 4_096  # MIN_OUTPUT_TOKENS


@pytest.mark.parametrize("model_id", ["gpt-4o", "claude-haiku-4-5", "claude-sonnet-5", "some-unknown-model"])
def test_a_window_that_holds_the_requested_reply_keeps_it(model_id):
    """128k, 200k, 1M and unknown windows: unchanged."""
    with offline_context():
        assert output_reserve(model_id, REQUESTED, 22_110) == REQUESTED
        assert output_reserve(model_id, 16_384, 40_000) == 16_384


def test_at_the_new_history_limit_the_fit_still_leaves_room_for_the_largest_recorded_reply():
    from tests.spec_driven_agent.test_harness_context import _read_history
    from besser.spec_driven_agent.agent.compaction import estimate_prefix_tokens
    from besser.spec_driven_agent.agent.tools import get_tools_for

    system, tools = "Build the app the request describes. Keep the generated layout.\n" * 1_100, get_tools_for()
    with offline_context():
        prefix = estimate_prefix_tokens(system, tools)
        assert 18_000 < prefix < 26_000, "fixture: a check-run-sized prefix"
        _, history_limit = _history_budget(QWEN4, REQUESTED, prefix)
        history = _read_history(history_limit - 200)
        assert history_limit - 2_000 < _estimate_tokens(history) <= history_limit, "fixture: at the limit"
        assert fit_output_tokens(QWEN4, REQUESTED, system, tools, history) >= LARGEST_REPLY
