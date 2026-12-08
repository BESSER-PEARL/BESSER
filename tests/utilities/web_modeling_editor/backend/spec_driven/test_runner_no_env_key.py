"""A paid-route run that reaches the runner without a key fails; it never uses the server's key (S07).

The request model already refuses a paid provider without a key, so this is the
second wall: a request built or changed past that validator still must not
make the runner build a client from ``ANTHROPIC_API_KEY`` in the server env.
"""

import asyncio

from besser.utilities.web_modeling_editor.backend.services.spec_driven import (
    runner as runner_module,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    SmartGenerationRunner,
)
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven.test_runner import (
    _FakeOrchestrator,
    _build_request,
    _collect_frames,
    _parse_frame,
)


def test_a_run_without_a_key_does_not_use_the_server_env_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "server-env-placeholder-not-a-key")
    built = []

    class _Recording(_FakeOrchestrator):
        def __init__(self, **kwargs):
            built.append(kwargs["llm_client"])
            super().__init__(**kwargs)

    monkeypatch.setattr(runner_module, "LLMOrchestrator", _Recording)
    request = _build_request(provider="anthropic")
    request.api_key = None  # past the request validator
    runner = SmartGenerationRunner(request, runtime=current_runtime())

    parsed = [_parse_frame(f) for f in asyncio.run(_collect_frames(runner))]

    assert built == [], "the run went ahead on a client built from the server env key"
    codes = [p["code"] for p in parsed if p["event"] == "error"]
    assert "INVALID_KEY" in codes
    assert not [p for p in parsed if p["event"] == "done"]
