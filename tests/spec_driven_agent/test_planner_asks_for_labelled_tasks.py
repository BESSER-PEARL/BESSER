"""Every planner prompt asks for labelled tasks, so the scaffold guard can read the label.

The planner's system prompt and ``submit_tasks`` schema ask for
``{"task", "kind"}`` objects, and ``_drop_scaffold_conflicts`` drops a task
labelled removes_scaffold or switches_framework. The user prompt, the last
text the model reads, ended "submit the combined list as a JSON array of
short task strings". A string carries no kind, so on the text-JSON paths
(legacy clients, the repair retry, the plain fallback that free gateways
rejecting a forced tool_choice reach) a "delete the generated frontend" task
came back unlabelled and was kept (prompt audit 2026-12-09, F3).
"""

from types import SimpleNamespace

from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.spec_driven_agent.planning.gap_analyzer import analyze_gaps_via_llm
from besser.spec_driven_agent.providers.llm_client import UsageTracker


def _model() -> DomainModel:
    booking = Class(name="Booking")
    booking.attributes = {Property(name="reference", type=StringType)}
    return DomainModel(name="Hotel", types={booking})


def _text(reply: str) -> dict:
    return {"stop_reason": "end_turn", "content": [SimpleNamespace(type="text", text=reply)]}


class _LegacyClient:
    """A positional ``chat(system, messages, tools)``: the text-only protocol."""

    model = "legacy"

    def __init__(self, reply: str):
        self.usage = UsageTracker("legacy")
        self._client = object()
        self.reply = reply
        self.prompts: list[str] = []

    def chat(self, system, messages, tools):
        self.prompts.append(messages[-1]["content"])
        return _text(self.reply)


class _GatewayClient:
    """Accepts force_tool but answers in prose, then in text JSON on the plain fallback."""

    model = "gateway"
    planning_model = None

    def __init__(self, final_reply: str):
        self.usage = UsageTracker("gateway")
        self._client = object()
        self.final_reply = final_reply
        self.prompts: list[str] = []

    def chat(self, system, messages, tools, force_tool=None, model_override=None):
        self.prompts.append(messages[-1]["content"])
        return _text("I cannot call tools here." if tools else self.final_reply)


def _plan(client):
    return analyze_gaps_via_llm(
        instructions="Build a hotel app where a booking can be cancelled.",
        generator_used="generate_fastapi_backend",
        domain_model=_model(),
        inventory="backend/main_api.py 1.2K\nfrontend/src/App.tsx 3.4K",
        llm_client=client,
    )


_LABELLED = (
    '[{"task": "Delete the generated React frontend", "kind": "removes_scaffold"},'
    ' {"task": "Add a cancel endpoint for Booking", "kind": "change"}]'
)


def test_the_user_prompt_asks_for_task_and_kind_objects_not_strings():
    client = _LegacyClient(_LABELLED)
    _plan(client)
    [prompt] = client.prompts
    assert "task strings" not in prompt
    submit = prompt[prompt.index("Then submit"):]
    assert '{"task", "kind"}' in submit
    assert "removes_scaffold" in submit and "switches_framework" in submit


def test_every_text_path_asks_for_objects():
    """First call, repair retry and plain fallback: none asks for bare strings."""
    client = _GatewayClient(_LABELLED)
    tasks = _plan(client)
    assert len(client.prompts) == 3
    for prompt in client.prompts:
        assert "task strings" not in prompt
        assert '"kind"' in prompt
    assert tasks == ["Add a cancel endpoint for Booking"]


def test_a_labelled_text_reply_drops_the_scaffold_deleting_task():
    tasks = _plan(_LegacyClient(_LABELLED))
    assert tasks == ["Add a cancel endpoint for Booking"]


def test_bare_strings_are_still_accepted():
    """A model that ignores the format still yields a checklist, unlabelled."""
    tasks = _plan(_LegacyClient('["Add a cancel endpoint for Booking"]'))
    assert tasks == ["Add a cancel endpoint for Booking"]


def test_objects_without_a_task_text_are_no_analysis_not_an_empty_plan():
    """[] would skip Phase 2; a reply whose objects carry no task text is no checklist."""
    assert _plan(_LegacyClient('[{"kind": "change"}]')) is None
