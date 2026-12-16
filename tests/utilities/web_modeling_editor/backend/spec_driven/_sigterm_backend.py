"""Serve the real backend with a fake orchestrator, for the scripted SIGTERM test.

Usage: ``python _sigterm_backend.py <port>``, with the repository root on
``PYTHONPATH``. Every run takes one fake turn every 20 ms until it is
cancelled; no LLM is called and no key is read.
"""

from __future__ import annotations

import sys
import time

from besser.utilities.web_modeling_editor.backend import backend
from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module
from tests.utilities.web_modeling_editor.backend.spec_driven.test_runner import _FakeClient, _FakeOrchestrator


class _SpendsUntilCancelled(_FakeOrchestrator):
    """One fake tool turn every 20 ms until the run's cancel signal is set."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.should_continue = kwargs["should_continue"]

    def run(self, instructions: str) -> str:
        while self.should_continue():
            self.on_progress(1, "write_file", "executing")
            time.sleep(0.02)
        return self.output_dir


if __name__ == "__main__":
    runner_module.LLMOrchestrator = _SpendsUntilCancelled
    runner_module.create_llm_client = lambda **_: _FakeClient()
    backend.run(host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
