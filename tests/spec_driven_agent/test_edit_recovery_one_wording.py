"""Every voice names the edit-recovery steps the executor applies, in its order.

The executor's ladder (``ToolExecutor._note_edit_outcome``): a refused edit
that returns a ``located_range`` is retried with ``replace_file_lines`` and its
read_id; from the second refused edit on one file, ``rewrite_step`` asks for a
whole-file read and a ``write_file`` back. The prompts named it four ways
(prompt audit 2026-12-09, F4): Rule 2 gave only the top rung, the Phase 3 fix
prompt gave only the middle rung "after repeated failures", and the FastAPI
generator result said "NEVER rewrite these files", which a weak model obeys
over the refusal's own write_file step until the stuck-edit stop ends the phase.
"""

from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.spec_driven_agent.agent.prompt_builder import build_system_prompt
from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator, ValidationIssue
from besser.spec_driven_agent.providers.llm_client import UsageTracker

RUNGS = ("located_range", "replace_file_lines", "two refused edits on one file", "read_file", "write_file")


def _in_order(text: str, words=RUNGS) -> bool:
    at = 0
    for word in words:
        found = text.find(word, at)
        if found < 0:
            return False
        at = found + len(word)
    return True


def _model() -> DomainModel:
    booking = Class(name="Booking")
    booking.attributes = {Property(name="reference", type=StringType)}
    return DomainModel(name="Hotel", types={booking})


def _rule2(design_system: str = "") -> str:
    prompt = build_system_prompt(_model(), None, None, inventory="", instructions="Build it.",
                                 max_turns=10, design_system=design_system)
    start = prompt.index("2. **Pick the right write tool.**")
    return " ".join(prompt[start:prompt.index("\n3. **", start)].replace("`", "").split())


class _Client:
    model = "mock"

    def __init__(self):
        self.usage = UsageTracker("mock")
        self.prompts: list[str] = []

    def chat(self, system, messages, tools, force_tool=None, model_override=None):
        self.prompts.append(messages[0]["content"])
        return {"stop_reason": "end_turn", "content": []}


def _phase3_prompt(tmp_path, monkeypatch) -> str:
    client = _Client()
    orch = LLMOrchestrator(llm_client=client, domain_model=_model(), output_dir=str(tmp_path),
                           enable_tracing=False, enable_checkpointing=False)
    monkeypatch.setattr(orch, "_collect_execution_issues", lambda: [])
    orch._invoke_phase3_fix_loop(
        [ValidationIssue("blocker", "import error: backend/main_api.py: No module named 'routers.x'")],
        is_first_attempt=True)
    return " ".join(client.prompts[0].split())


def test_rule2_names_both_rungs_in_order():
    assert _in_order(_rule2().lower())


def test_phase3_prompt_names_both_rungs_in_order(tmp_path, monkeypatch):
    prompt = _phase3_prompt(tmp_path, monkeypatch)
    assert "After repeated text matching failures" not in prompt
    assert _in_order(prompt.lower())


def test_the_fastapi_generator_result_does_not_forbid_the_rewrite_step():
    guide = ToolExecutor._MODIFICATION_GUIDES["generate_fastapi_backend"]
    assert "NEVER rewrite" not in guide
    assert "modify_file" in guide


def test_one_wording_for_the_ladder(tmp_path, monkeypatch):
    """Rule 2, the Phase 3 prompt and the executor's refusal quote the same text."""
    from besser.spec_driven_agent.agent.tools import EDIT_RECOVERY_LADDER, REWRITE_ACTION

    assert EDIT_RECOVERY_LADDER in _rule2()
    assert EDIT_RECOVERY_LADDER in _phase3_prompt(tmp_path, monkeypatch)
    assert REWRITE_ACTION in EDIT_RECOVERY_LADDER

    executor = ToolExecutor(workspace=str(tmp_path))
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    executor._edit_recovery["app.py"] = 2
    assert REWRITE_ACTION in executor.rewrite_step("app.py")


def test_a_designed_page_keeps_its_exception():
    """The design system forbids write_file over a designed page; Rule 2 says so after the ladder."""
    rule = _rule2(design_system="## Design system\nUse design.css.")
    assert _in_order(rule.lower())
    assert "designed page" in rule and rule.index("designed page") > rule.index("write_file")


def test_a_designed_page_keeps_its_exception_in_phase3(tmp_path, monkeypatch):
    """The Phase 3 prompt carries no design section, so after the ladder it names the
    exception itself; without a design it does not mention one."""
    assert "designed page" not in _phase3_prompt(tmp_path / "plain", monkeypatch)

    src = tmp_path / "designed" / "frontend" / "src"
    src.mkdir(parents=True)
    (src / "design.css").write_text(":root { --ds-accent: #f43f5e; }\n", encoding="utf-8")
    prompt = _phase3_prompt(tmp_path / "designed", monkeypatch)
    assert "A designed page is the exception" in prompt
    from besser.spec_driven_agent.agent.tools import DESIGNED_PAGE_EXCEPTION, EDIT_RECOVERY_LADDER
    assert f"{EDIT_RECOVERY_LADDER} {DESIGNED_PAGE_EXCEPTION}" in prompt
