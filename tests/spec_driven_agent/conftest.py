"""Shared fixtures for the LLM harness tests."""

import pytest


@pytest.fixture(autouse=True)
def _no_shell_session_outlives_its_test():
    """A test that ran a shell command without closing its executor would leave
    that run's session (and its processes) up until the idle timeout."""
    yield
    from besser.spec_driven_agent.execution import shell_session
    shell_session._close_all()


@pytest.fixture(autouse=True)
def _no_model_catalog(monkeypatch):
    """Never resolve a context window from the network in tests.

    ``effective_threshold`` consults the keyless tier's model catalog once per
    process. On a host with ``BESSER_FREE_LLM_BASE_URL`` exported that would be
    a real request, and its answer would change every threshold assertion in
    this directory. Pin the cache as already loaded and empty; a test that
    wants a catalog resets ``_CATALOG_LOADED`` and injects ``_fetch_catalog``.
    """
    import besser.spec_driven_agent.agent.compaction as compaction
    monkeypatch.setattr(compaction, "_CATALOG", {}, raising=False)
    monkeypatch.setattr(compaction, "_CATALOG_LOADED", True, raising=False)


@pytest.fixture(autouse=True)
def _no_tokenizer_download(monkeypatch):
    """Never download tiktoken's ``cl100k_base`` vocabulary in tests.

    The first ``_count_tokens`` call fetches it from the network unless it is
    cached in ``TIKTOKEN_CACHE_DIR``, so counts would depend on the host and
    an offline run would stall. Pin the tokenizer as loaded and absent: counts
    use the characters/4 fallback everywhere. A test of the loader itself
    resets ``_TOKENIZER_LOADED`` and stubs ``tiktoken.get_encoding``.
    """
    import besser.spec_driven_agent.agent.compaction as compaction
    monkeypatch.setattr(compaction, "_TOKENIZER", None)
    monkeypatch.setattr(compaction, "_TOKENIZER_LOADED", True)
