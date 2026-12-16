"""The server's own API key is never used for a run that brought none (S07).

``create_llm_client`` reads ``ANTHROPIC_API_KEY`` (and the other three
providers' variables) when it is given no key: documented behaviour for a
Python library run (``configuration.rst``). The web backend must not inherit
it: a paid-route request that reached the runner without a key would
otherwise spend on the server's key. The backend builds its clients with
``env_key_fallback=False``.
"""

import pytest

from besser.spec_driven_agent.errors import InvalidApiKeyError
from besser.spec_driven_agent.providers.llm_client import create_llm_client

# Placeholders only: no client here makes a request.
_ENV_KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "nebius": "NEBIUS_API_KEY",
}
_PLACEHOLDER = "server-env-placeholder-not-a-key"


@pytest.fixture
def server_env_keys(monkeypatch):
    for name in _ENV_KEYS.values():
        monkeypatch.setenv(name, _PLACEHOLDER)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)


@pytest.mark.parametrize("provider", sorted(_ENV_KEYS))
@pytest.mark.parametrize("api_key", [None, ""])
def test_no_env_fallback_refuses_a_missing_key(server_env_keys, provider, api_key):
    with pytest.raises(InvalidApiKeyError, match=provider):
        create_llm_client(provider=provider, api_key=api_key, env_key_fallback=False)


@pytest.mark.parametrize("provider", sorted(_ENV_KEYS))
def test_library_call_without_a_key_still_reads_the_env(server_env_keys, provider):
    client = create_llm_client(provider=provider)
    assert client._client.api_key == _PLACEHOLDER


@pytest.mark.parametrize("provider", sorted(_ENV_KEYS))
def test_a_given_key_is_used_with_the_fallback_off(server_env_keys, provider):
    client = create_llm_client(provider=provider, api_key="request-key-placeholder", env_key_fallback=False)
    assert client._client.api_key == "request-key-placeholder"
