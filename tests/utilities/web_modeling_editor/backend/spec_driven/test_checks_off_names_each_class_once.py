"""The done event's ``checksOff`` names each class of checks once (step-up plan S16).

S16 added a second ``build`` gap the server sets (compiled sources nothing on the server
compiled) beside the switched-off build check, as ``test_compile_honesty.py`` shows the
orchestrator returning. The editor joins ``checksOff`` into one line, which read
``build, build``. The run record keeps both gaps, each with its reason.
"""

from __future__ import annotations

from besser.spec_driven_agent.validation.issues import _classify_issue, uncompiled_sources
from besser.utilities.web_modeling_editor.backend.services.spec_driven import (
    runner as runner_module,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    SmartGenerationRunner,
)
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven.test_done_verdict import _cleanup, _done_event
from tests.utilities.web_modeling_editor.backend.spec_driven.test_modify_seed import (
    _FakeClient,
    _StubOrchestrator,
    _build_request,
)

_GAPS = [("build", "the build check is off on this server", True),
         ("build", "nothing on this server compiled its Dart code", True)]


def test_two_switched_off_build_gaps_are_one_class_in_checks_off(monkeypatch):
    class BuildOffAndDart(_StubOrchestrator):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._validation_issues = [_classify_issue(uncompiled_sources(
                "Dart", "the build server has no Dart toolchain; 1 file(s) were not compiled"))]

        def verification_gaps(self):
            return list(_GAPS)

    monkeypatch.setattr(runner_module, "LLMOrchestrator", BuildOffAndDart)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
    try:
        done = _done_event(SmartGenerationRunner(_build_request(), runtime=current_runtime()))
        assert done["checksOff"] == ["build"]
        assert done["unverified"] is False and done["notConfirmedCount"] == 1
        run = done["recipe"]["run"]
        assert run["outcome"] == "completed"
        assert [gap["reason"] for gap in run["not_verified"]] == [reason for _, reason, _ in _GAPS]
    finally:
        _cleanup()
