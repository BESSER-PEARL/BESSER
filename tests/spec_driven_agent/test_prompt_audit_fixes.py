"""Findings of a prompt audit, each pinned to what the code does.

The prompts serve Sonnet 5, gpt-5.6, Qwen3-Coder and mistral-small alike, so
these fixes remove contradictions and wrong contracts, not guidance a weaker
model relies on.
"""

import fnmatch
from types import SimpleNamespace
from unittest.mock import MagicMock

import anthropic.types as at

from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.spec_driven_agent.agent.prompt_builder import build_system_prompt
from besser.spec_driven_agent.agent.tools import get_tools_for
from besser.spec_driven_agent.planning import gap_analyzer
from besser.spec_driven_agent.providers.llm_client import ClaudeLLMClient

TOOLS = {t["name"]: t for t in get_tools_for(has_domain_model=True, allow_shell=True)}


def _model() -> DomainModel:
    booking = Class(name="Booking")
    booking.attributes = {Property(name="id", type=StringType, is_id=True)}
    return DomainModel(name="Hotel", types={booking})


def _prompt(domain_model):
    return build_system_prompt(domain_model, None, None, inventory="", instructions="Build it.", max_turns=10)


def test_the_gap_prompt_no_longer_asks_for_delete_tasks():
    """The system prompt forbids deleting the scaffold; the user prompt still
    asked for 'explicit delete tasks', which devstral acted on (48177d465)."""
    prompt = gap_analyzer._build_user_prompt("req", "generate_web_app", "{}", "inv").lower()
    assert "delete tasks" not in prompt
    assert "read_file/write_file" not in gap_analyzer._SYSTEM_PROMPT


def test_the_search_glob_contract_matches_the_executor():
    """The executor matches the glob against the bare file name, so the old
    '**/*.ts' example could never match anything."""
    assert fnmatch.fnmatch("app.ts", "**/*.ts") is False
    glob_doc = TOOLS["search_in_files"]["input_schema"]["properties"]["file_glob"]["description"]
    assert "**/" not in glob_doc and "NAME only" in glob_doc
    doc = TOOLS["search_in_files"]["description"]
    for fact in ("case-insensitive", "50 matches", "200 chars", "node_modules"):
        assert fact in doc


def test_run_command_documents_truncation_and_the_skipped_result():
    doc = TOOLS["run_command"]["description"]
    for fact in ("full_output_path", "missing_command=true", "120-second", "refused"):
        assert fact in doc


def test_install_dependencies_is_folded_into_run_command():
    assert "install_dependencies" not in TOOLS
    assert "install" in TOOLS["run_command"]["input_schema"]["properties"]["timeout"]["description"]


def _claude(model="claude-sonnet-5"):
    client = ClaudeLLMClient(api_key="sk-ant-test", model=model)
    client._client = MagicMock()
    client._client.messages.create.return_value = SimpleNamespace(
        stop_reason="end_turn", content=[at.TextBlock(type="text", text="ok")],
        usage=at.Usage(input_tokens=1, output_tokens=1))
    return client


def test_a_forced_tool_call_turns_thinking_off_and_a_free_call_does_not():
    """Bedrock (PIA) takes a forced tool_choice only with thinking disabled."""
    client = _claude()
    tool = {"name": "t", "input_schema": {"type": "object", "properties": {}}}
    client.chat(system="s", messages=[{"role": "user", "content": "x"}], tools=[tool], force_tool="t")
    forced = client._client.messages.create.call_args.kwargs
    assert forced["tool_choice"] == {"type": "tool", "name": "t"}
    assert forced["thinking"] == {"type": "disabled"}
    client.chat(system="s", messages=[{"role": "user", "content": "x"}], tools=[tool])
    assert "thinking" not in client._client.messages.create.call_args.kwargs



def test_a_repeated_error_sends_the_model_to_the_line_before_blaming_the_environment(tmp_path):
    """Prompt audit F10: an incomplete first fix gives the same error line, and the
    fix prompt then told the model to stop editing ("an environment issue. Leave the
    code as is"). It now reads the named file and line first."""
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
    from besser.spec_driven_agent.providers.llm_client import UsageTracker

    class _Client:
        model = "mock-model"
        usage = UsageTracker("mock-model")

        def __init__(self):
            self.prompts: list[str] = []

        def chat(self, system, messages, tools):
            self.prompts.append(messages[0]["content"])
            return {"stop_reason": "end_turn", "content": [SimpleNamespace(type="text", text="Done.")]}

    client = _Client()
    orch = LLMOrchestrator(llm_client=client, domain_model=_model(), output_dir=str(tmp_path))
    error = "Traceback (most recent call last):\n  File \"backend/main_api.py\", line 3\nNameError: name 'x' is not defined"
    orch.fix_error(error)
    orch.fix_error(error)
    first, retry = client.prompts
    assert "previous fix" not in first
    assert "Leave the code as is" not in retry
    assert "Read the file and line the error names" in retry and "Otherwise fix the code there" in retry


def test_rule_8_matches_what_a_read_without_a_range_returns():
    """read_file now returns an outline and the first lines of a large source file read
    without offset and limit; rule 8 said such a read "comes back whole"."""
    from besser.spec_driven_agent.agent.tool_executor import WHOLE_READ_MAX_CHARS

    rule = " ".join(_prompt(_model()).split("8. **Read before modify**", 1)[1].split("9.", 1)[0].split())
    assert WHOLE_READ_MAX_CHARS < 60_000
    assert "except a large source file: an outline with line spans" in rule
