"""Adaptive per-model compaction threshold.

Resolution order: measured override -> known hosted windows (family
substring) -> the flat default; a provider catalog window (exact id) may then
lower the result, never raise it. The catalog is the tiers' ``GET /models``;
every test injects it, none fetch.
"""

import contextlib
import importlib
import json
import logging

import pytest

import besser.spec_driven_agent.agent.compaction as c
from besser.spec_driven_agent.agent.compaction import (
    COMPACT_RESERVE_TOKENS,
    COMPACT_TOKEN_THRESHOLD,
    _min_workable_threshold,
    effective_threshold,
    maybe_compact,
)

# Real ids and context_length values from the Command Code catalog.
COMMAND_CODE = {
    "gpt-5.6-luna": 1_050_000,
    "moonshotai/Kimi-K2.7-Code": 256_000,
    "inclusionai/ling-3.0-flash-sante:free": 262_144,
}
RESERVE = 32_768   # the from-scratch / modify output budget
# Tolerance: ~20,000 characters of code at the measured 4.83 chars/token.
ONE_FILE_READ = 4_100


def _install_catalog(monkeypatch, catalog):
    """Inject the catalog fetcher; returns the list of fetch calls made."""
    calls: list = []

    def fetch():
        calls.append(1)
        if isinstance(catalog, Exception):
            raise catalog
        return dict(catalog)

    monkeypatch.setattr(c, "_CATALOG", None)
    monkeypatch.setattr(c, "_CATALOG_LOADED", False)
    monkeypatch.setattr(c, "_fetch_catalog", fetch)
    return calls


@contextlib.contextmanager
def _reloaded_with_env(monkeypatch, **env):
    """Re-import compaction with ``env`` applied, then with it undone.

    The env-derived constants are read at import time, like the rest of the
    module's config. ``undo`` restores the pre-test environment (and every
    other patch) before the second reload, so the module ends up exactly as
    it started whatever the host shell exports.
    """
    for name, value in env.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    importlib.reload(c)
    try:
        yield
    finally:
        monkeypatch.undo()
        importlib.reload(c)


def _expected_adaptive(window: int, reserve: int) -> int:
    return min(c.MAX_COMPACT_THRESHOLD, int((window - reserve) * c._USABLE_WINDOW_FRACTION))


def _bulk(target_tokens: int) -> str:
    """Code-like text whose ESTIMATED size exceeds ``target_tokens``."""
    lines: list[str] = []
    while True:
        i = len(lines)
        lines.append(
            f"    value_{i} = compute_total(items_{i}, offset={i})  "
            f"# step {i} of the pipeline, validated against schema_{i}"
        )
        if i % 256 == 0 and c._estimate_tokens(
            [{"role": "user", "content": "\n".join(lines)}]
        ) > target_tokens:
            return "\n".join(lines)


class TestCatalogLayer:

    def test_an_advertised_window_never_raises_the_threshold(self, monkeypatch):
        """A free model's 256k catalog window lifted its threshold from 80k to ~180k: every turn's
        prompt could more than double, and a recorded 120-turn run would have sent ~68% more
        prompt tokens."""
        _install_catalog(monkeypatch, COMMAND_CODE)
        for model in ("moonshotai/Kimi-K2.7-Code", "inclusionai/ling-3.0-flash-sante:free"):
            assert effective_threshold(model, reserve=RESERVE) == COMPACT_TOKEN_THRESHOLD, model

    def test_a_small_advertised_window_still_lowers_it(self, monkeypatch):
        _install_catalog(monkeypatch, {"vendor/small-model": 96_000})
        assert effective_threshold("vendor/small-model", reserve=RESERVE) == _expected_adaptive(96_000, RESERVE)
        assert _expected_adaptive(96_000, RESERVE) < COMPACT_TOKEN_THRESHOLD

    def test_million_token_window_is_capped_by_the_ceiling(self, monkeypatch):
        _install_catalog(monkeypatch, COMMAND_CODE)
        uncapped = (1_050_000 - RESERVE) * c._USABLE_WINDOW_FRACTION
        assert COMPACT_TOKEN_THRESHOLD < c.MAX_COMPACT_THRESHOLD < uncapped
        assert effective_threshold("gpt-5.6-luna", reserve=RESERVE) == c.MAX_COMPACT_THRESHOLD

    def test_ceiling_is_env_configurable(self, monkeypatch):
        with _reloaded_with_env(monkeypatch, BESSER_LLM_MAX_COMPACT_THRESHOLD="120000"):
            _install_catalog(monkeypatch, COMMAND_CODE)
            assert c.effective_threshold("gpt-5.6-luna", reserve=RESERVE) == 120_000

    def test_measured_override_beats_a_larger_advertised_window(self, monkeypatch):
        """The self-hosted Ollama endpoint advertises 131k and truncates at ~64k (measured, see
        _SMALL_CONTEXT_WINDOWS). A catalog figure must never out-vote that."""
        _install_catalog(monkeypatch, {"qwen3-coder:30b": 1_000_000})
        assert effective_threshold("qwen3-coder:30b", reserve=RESERVE) == 60_000 - RESERVE

    def test_catalog_beats_the_family_table(self, monkeypatch):
        """The served figure outranks a family guess for the same id."""
        _install_catalog(monkeypatch, {"gpt-5.6-luna": 200_000})
        want = _expected_adaptive(200_000, RESERVE)
        assert want < c.MAX_COMPACT_THRESHOLD      # the catalog value, not the family row
        assert effective_threshold("gpt-5.6-luna", reserve=RESERVE) == want

    def test_catalog_failure_falls_through_and_is_not_retried(self, monkeypatch):
        """A dead endpoint costs one attempt per process, then the default."""
        calls = _install_catalog(monkeypatch, RuntimeError("connection refused"))
        for model in ("moonshotai/Kimi-K2.7-Code", "meituan/LongCat-2.0:free", "whatever"):
            assert effective_threshold(model) == COMPACT_TOKEN_THRESHOLD, model
            assert effective_threshold(model, reserve=RESERVE) == COMPACT_TOKEN_THRESHOLD, model
        assert len(calls) == 1

    def test_catalog_is_fetched_once_per_process(self, monkeypatch):
        calls = _install_catalog(monkeypatch, COMMAND_CODE)
        for model in ("gpt-5.6-luna", "moonshotai/Kimi-K2.7-Code", "unknown-model"):
            effective_threshold(model)
            effective_threshold(model, reserve=RESERVE)
        assert len(calls) == 1

    def test_advertised_path_keeps_the_workable_floor_and_warning(self, monkeypatch, caplog):
        _install_catalog(monkeypatch, {"tiny-model": 40_000})
        monkeypatch.setattr(c, "_WARNED_FLOORS", set())
        with caplog.at_level(logging.WARNING, logger="besser.spec_driven_agent.agent.compaction"):
            threshold = effective_threshold("tiny-model", reserve=RESERVE)
        assert threshold == 8_000
        assert threshold < _min_workable_threshold()
        assert "under ~4 whole-file reads" in caplog.text

    def test_fetch_reads_the_free_tier_env_and_parses_context_length(self, monkeypatch):
        """Parses the live GET /models shape; sends the bearer the client uses."""
        monkeypatch.setenv("BESSER_FREE_LLM_BASE_URL", "https://api.commandcode.ai/provider/v1/")
        monkeypatch.setenv("BESSER_FREE_LLM_TOKEN", "cc-secret")
        body = json.dumps({"object": "list", "data": [
            {"id": "gpt-5.6-luna", "object": "model", "created": 1,
             "owned_by": "command-code", "name": "GPT-5.6 Luna",
             "context_length": 1050000},
            {"id": "no-window", "object": "model"},
        ]}).encode()
        seen: dict = {}

        class _Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return body

        def fake_urlopen(request, timeout=None):
            seen["url"] = request.full_url
            seen["auth"] = request.get_header("Authorization")
            seen["timeout"] = timeout
            return _Response()

        monkeypatch.setattr(c.urllib.request, "urlopen", fake_urlopen)
        assert c._fetch_catalog() == {"gpt-5.6-luna": 1_050_000}
        assert seen["url"] == "https://api.commandcode.ai/provider/v1/models"
        assert seen["auth"] == "Bearer cc-secret"
        assert seen["timeout"] is not None and 0 < seen["timeout"] <= 5

    def test_fetch_is_a_noop_without_either_tier(self, monkeypatch):
        monkeypatch.delenv("BESSER_FREE_LLM_BASE_URL", raising=False)
        monkeypatch.delenv("BESSER_SPONSORED_LLM_BASE_URL", raising=False)

        def no_network(*args, **kwargs):
            raise AssertionError("network call attempted")

        monkeypatch.setattr(c.urllib.request, "urlopen", no_network)
        assert c._fetch_catalog() == {}

    def test_fetch_reads_the_sponsored_tier_too(self, monkeypatch):
        """A demo run on the sponsored tier gets real windows as well."""
        monkeypatch.delenv("BESSER_FREE_LLM_BASE_URL", raising=False)
        monkeypatch.setenv("BESSER_SPONSORED_LLM_BASE_URL", "https://api.commandcode.ai/provider/v1")
        monkeypatch.setenv("BESSER_SPONSORED_LLM_TOKEN", "cc-sponsored")
        body = json.dumps({"data": [{"id": "gpt-5.6-terra", "context_length": 1050000}]}).encode()
        seen: dict = {}

        class _Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return body

        def fake_urlopen(request, timeout=None):
            seen["url"] = request.full_url
            seen["auth"] = request.get_header("Authorization")
            return _Response()

        monkeypatch.setattr(c.urllib.request, "urlopen", fake_urlopen)
        assert c._fetch_catalog() == {"gpt-5.6-terra": 1_050_000}
        assert seen["url"] == "https://api.commandcode.ai/provider/v1/models"
        assert seen["auth"] == "Bearer cc-sponsored"

    def test_a_shared_endpoint_is_fetched_once_and_one_dead_endpoint_does_not_fail(self, monkeypatch):
        monkeypatch.setenv("BESSER_FREE_LLM_BASE_URL", "https://api.commandcode.ai/provider/v1")
        monkeypatch.setenv("BESSER_SPONSORED_LLM_BASE_URL", "https://api.commandcode.ai/provider/v1")
        calls: list = []

        class _Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({"data": [{"id": "m", "context_length": 256000}]}).encode()

        def fake_urlopen(request, timeout=None):
            calls.append(request.full_url)
            return _Response()

        monkeypatch.setattr(c.urllib.request, "urlopen", fake_urlopen)
        assert c._fetch_catalog() == {"m": 256_000}
        assert len(calls) == 1

        # Different endpoints, one dead: the live one still answers.
        monkeypatch.setenv("BESSER_SPONSORED_LLM_BASE_URL", "https://dead.example/v1")

        def flaky_urlopen(request, timeout=None):
            if "dead.example" in request.full_url:
                raise OSError("connection refused")
            return _Response()

        monkeypatch.setattr(c.urllib.request, "urlopen", flaky_urlopen)
        assert c._fetch_catalog() == {"m": 256_000}


    def test_fetch_names_besser_as_its_user_agent(self, monkeypatch):
        """A CDN in front of a gateway refuses Python's default urllib agent with a 403."""
        monkeypatch.setenv("BESSER_FREE_LLM_BASE_URL", "https://gateway.example/v1")
        seen: dict = {}

        class _Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"data": []}'

        def fake_urlopen(request, timeout=None):
            seen["agent"] = request.get_header("User-agent")
            return _Response()

        monkeypatch.setattr(c.urllib.request, "urlopen", fake_urlopen)
        c._fetch_catalog()
        assert seen["agent"] and seen["agent"].startswith("BESSER")

class TestKnownWindows:
    """Hosted models whose catalogs do not expose context_length (OpenAI,
    Anthropic, Mistral) resolve through the family table."""

    @pytest.mark.parametrize("model", [
        "claude-sonnet-4-6", "claude-opus-4-8", "claude-fable-5-1",
        "gpt-5.6-terra", "gpt-5.5", "gpt-4.1",
        "mistral-large-latest",
    ])
    def test_hosted_frontier_models_get_well_above_the_flat_default(self, model):
        threshold = effective_threshold(model, reserve=RESERVE)
        assert threshold > COMPACT_TOKEN_THRESHOLD, model
        assert threshold <= c.MAX_COMPACT_THRESHOLD, model

    def test_known_windows_follow_the_usable_fraction_and_ceiling(self):
        windows = {
            "claude-sonnet-4-6": 1_000_000,
            "claude-haiku-4-5": 200_000,
            "gpt-5.6-terra": 1_050_000,
            "gpt-5.4-mini": 400_000,
            "gpt-4o-mini": 128_000,
            "mistral-large-latest": 256_000,
        }
        for model, window in windows.items():
            want = _expected_adaptive(window, RESERVE)
            assert effective_threshold(model, reserve=RESERVE) == want, model

    def test_no_known_model_lands_materially_below_the_flat_default(self):
        """The invariant behind the fraction: adaptive thresholds exist to
        REMOVE compaction, so no row in the family table may hand a model
        materially less than today's flat default - only a measured row may
        clamp below it. gpt-4o (the OpenAI default, 128k) is the binding case:
        it was 31k under an earlier whole-window fraction, which would have
        shipped the read/compact/re-read spiral to the default BYOK path.
        "Materially" is one whole-file read.
        """
        for marker, _window in c._KNOWN_CONTEXT_WINDOWS:
            # A bare marker that ALSO matches a measured row is the documented
            # exception above ("only a measured row may clamp below it"):
            # un-namespaced ids look self-hosted, and the measured window for
            # that box is the more trustworthy figure. The cloud form of such
            # a model is vendor-namespaced and is checked below instead.
            if any(m in marker for m, _ in c._SMALL_CONTEXT_WINDOWS):
                continue
            for reserve in (COMPACT_RESERVE_TOKENS, RESERVE):
                threshold = effective_threshold(marker, reserve=reserve)
                assert threshold >= COMPACT_TOKEN_THRESHOLD - ONE_FILE_READ, (marker, reserve)

    def test_namespaced_form_of_a_measured_family_keeps_its_full_window(self):
        """The exception above must not swallow the cloud case: a vendor-
        namespaced id is served by a provider, not by the self-hosted endpoint."""
        for marker, window in c._KNOWN_CONTEXT_WINDOWS:
            if not any(m in marker for m, _ in c._SMALL_CONTEXT_WINDOWS):
                continue
            namespaced = f"Vendor/{marker}"
            threshold = effective_threshold(namespaced, reserve=COMPACT_RESERVE_TOKENS)
            assert threshold >= COMPACT_TOKEN_THRESHOLD - ONE_FILE_READ, namespaced

    def test_measured_small_mistral_rows_still_win_over_the_family_table(self):
        assert effective_threshold("mistral-small:latest") == 16_000
        assert effective_threshold("mistral-7b-instruct") == 16_000

    @pytest.mark.parametrize("model", ["devstral-latest", "mistral-small-latest", "devstral-small-latest",
                                       "devstral-2512", "devstral-small-2507", "mistral-small-2506",
                                       "labs-devstral-small-2512"])
    def test_mistrals_own_ids_do_not_get_the_self_hosted_window(self, monkeypatch, model):
        """Mistral's API ids matched the rows measured on a self-hosted Ollama (32,000 tokens): a run on
        a Mistral key compacted 3 times in 13 turns and lost the files it had just read."""
        _install_catalog(monkeypatch, COMMAND_CODE)
        assert c.served_window(model) is None
        assert effective_threshold(model) == effective_threshold("mistral-medium-latest") == COMPACT_TOKEN_THRESHOLD

    @pytest.mark.parametrize("model", ["devstral-small:2507", "devstral-small-2507:latest", "mistral-7b-instruct"])
    def test_a_self_hosted_tag_keeps_the_measured_window(self, monkeypatch, model):
        _install_catalog(monkeypatch, COMMAND_CODE)
        assert c.served_window(model) == 32_000

    def test_unknown_model_id_keeps_exactly_todays_default(self, monkeypatch):
        """The BYOK path for anything we cannot place: byte-identical to today."""
        _install_catalog(monkeypatch, COMMAND_CODE)
        for model in ("gpt-5-mini", "llama-3.3-70b", "meituan/LongCat-2.0:free",
                      "some-byok-model", None):
            assert effective_threshold(model) == COMPACT_TOKEN_THRESHOLD, model
            assert effective_threshold(model, reserve=RESERVE) == COMPACT_TOKEN_THRESHOLD, model
            assert effective_threshold(model, threshold=40_000) == 40_000, model


class TestOperatorThreshold:
    """``BESSER_LLM_COMPACT_THRESHOLD`` set = a hard cap on every result;
    unset = the adaptive value stands (up to the ceiling)."""

    def test_when_set_it_caps_every_adaptive_result(self, monkeypatch):
        with _reloaded_with_env(monkeypatch, BESSER_LLM_COMPACT_THRESHOLD="50000"):
            _install_catalog(monkeypatch, COMMAND_CODE)
            assert c.COMPACT_TOKEN_THRESHOLD == 50_000
            for model in ("gpt-5.6-terra", "mistral-large-latest", "claude-haiku-4-5",
                          "moonshotai/Kimi-K2.7-Code", "some-byok-model"):
                assert c.effective_threshold(model, reserve=RESERVE) == 50_000, model
            # A measured row is still clamped below the cap, not raised to it.
            assert c.effective_threshold("devstral:24b") == 16_000

    def test_when_unset_the_adaptive_value_stands(self, monkeypatch):
        with _reloaded_with_env(monkeypatch, BESSER_LLM_COMPACT_THRESHOLD=None):
            _install_catalog(monkeypatch, COMMAND_CODE)
            assert c._OPERATOR_CAP is None
            assert c.effective_threshold("gpt-5.6-terra", reserve=RESERVE) == c.MAX_COMPACT_THRESHOLD
            assert c.effective_threshold("moonshotai/Kimi-K2.7-Code", reserve=RESERVE) == c.COMPACT_TOKEN_THRESHOLD
            assert c.effective_threshold("some-byok-model") == c.COMPACT_TOKEN_THRESHOLD


class TestEndToEnd:

    def test_a_wide_catalog_window_compacts_where_the_default_does(
        self, tmp_path, monkeypatch,
    ):
        """~90k tokens: over the 80k default, under what a 256k window would allow."""
        _install_catalog(monkeypatch, COMMAND_CODE)
        chunk = _bulk(22_000)
        messages = [{"role": "user", "content": "build"}]
        for _ in range(4):
            messages.append({"role": "assistant", "content": [{"type": "text", "text": chunk}]})
            messages.append({"role": "user", "content": "go on"})
        messages.append({"role": "assistant", "content": [{"type": "text", "text": "ok"}]})
        assert c._estimate_tokens(messages) > COMPACT_TOKEN_THRESHOLD

        _, unknown = maybe_compact(
            messages=list(messages), tool_calls_log=[], output_dir=str(tmp_path),
            model="some-byok-model",
        )
        assert unknown is True
        _, wide = maybe_compact(
            messages=list(messages), tool_calls_log=[], output_dir=str(tmp_path),
            model="moonshotai/Kimi-K2.7-Code",
        )
        assert wide is True


def test_stable_instructions_and_tool_schemas_reduce_room_for_history(monkeypatch):
    from besser.spec_driven_agent.agent import compaction as c

    monkeypatch.setattr(c, "_TOKENIZER", None)
    monkeypatch.setattr(c, "_TOKENIZER_LOADED", True)
    system = "x" * 64000
    schemas = [{"name": "inspect_model", "description": "d" * 16000}]
    prefix = c.estimate_prefix_tokens(system, schemas)
    assert 20_000 <= prefix < 20_100
    # The measured server has 32k total, including the requested 8k output.
    limit = c.effective_threshold("devstral:24b", reserve=8000, prefix_tokens=prefix)
    assert limit == 32_000 - 8000 - prefix
    assert limit < 8000 < c.effective_threshold("devstral:24b", reserve=8000)


def test_the_workable_floor_is_four_whole_reads_of_a_source_file(monkeypatch):
    """It was sized on a 20,000-character read cap (16,500 tokens) while read_file
    returned up to 60,000; a no-range read of a source file now returns at most
    WHOLE_READ_MAX_CHARS, and the floor follows that constant."""
    from besser.spec_driven_agent.agent import tool_executor

    assert c._min_workable_threshold() == int(4 * tool_executor.WHOLE_READ_MAX_CHARS / 4.83) == 13_250
    monkeypatch.setattr(tool_executor, "WHOLE_READ_MAX_CHARS", 32_000)
    assert c._min_workable_threshold() == 26_501


def test_the_floor_warning_reads_the_history_budget_beside_the_prefix(caplog, monkeypatch):
    """devstral (32,000): a 16,900-token prefix leaves the history 7,550 tokens, two
    whole reads. The warning looked only at window - reserve (24,450) and stayed silent.
    It is given once per model and budget: the check runs before every loop request."""
    monkeypatch.setattr(c, "_WARNED_FLOORS", set())
    with caplog.at_level(logging.WARNING, logger="besser.spec_driven_agent.agent.compaction"):
        reserve = c.output_reserve("devstral:24b", RESERVE, 16_900)
        assert c.effective_threshold("devstral:24b", reserve=reserve, prefix_tokens=16_900) == 7_550
    assert "under ~4 whole-file reads" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="besser.spec_driven_agent.agent.compaction"):
        c.effective_threshold("devstral:24b", reserve=reserve, prefix_tokens=16_900)
    assert "whole-file reads" not in caplog.text
    # qwen4 (100,000 since Ollama 0.40.21 serves it 131,072) beside a 22,110-token prefix:
    # 61,490 tokens, no warning; at the qwen3 row's 60,000 it is 23,490.
    with caplog.at_level(logging.WARNING, logger="besser.spec_driven_agent.agent.compaction"):
        reserve = c.output_reserve("qwen4:35b-a3b", RESERVE, 22_110)
        assert c.effective_threshold("qwen4:35b-a3b", reserve=reserve, prefix_tokens=22_110) == 61_490
        reserve = c.output_reserve("qwen3-coder:30b", RESERVE, 22_110)
        assert c.effective_threshold("qwen3-coder:30b", reserve=reserve, prefix_tokens=22_110) == 23_490
    assert "whole-file reads" not in caplog.text
