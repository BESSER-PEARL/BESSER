"""The judge's and model sync's instructions state general rules, not one application's case.

Prompt audit of 2026-12-09 (F7, F9): the judge, which audits every app, carried one domain's rule
("Releasing/deactivating an allocation can be implemented by a state change ..."), and model sync's
one example for new classes was "adding authentication implies a User/Account entity with
username/password/role", which teaches a ``role`` the request may never name, against the same
prompt's "Every name must be one the conversation uses ...; never invent one".
"""
import re

from besser.spec_driven_agent.planning import requirements_ledger as ledger
from tests.spec_driven_agent.test_model_sync_operations import _crm
from tests.spec_driven_agent.test_modify_model_sync import _CountingClient, _source_export


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def test_the_judge_reads_the_words_of_the_requirement_and_no_domain_rule():
    prompt = ledger._JUDGE_SYSTEM_PROMPT
    assert not _words(prompt) & {"allocation", "releasing", "deactivating", "availability", "release"}
    assert "Read the requirement's words at their usual meaning" in prompt
    assert "do not infer deletion, loss of history or removed relationships that the words do not state" in prompt


def test_model_sync_asks_for_the_classes_the_conversation_names_and_suggests_none(tmp_path):
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator

    client = _CountingClient([])
    LLMOrchestrator(llm_client=client, domain_model=_crm(), output_dir=str(tmp_path), enable_tracing=False,
                    enable_checkpointing=False, enable_toolchain_validation=False,
                    source_project_export=_source_export())._derive_and_apply_model_deltas("add authentication")

    [prompt] = client.prompts
    assert "- new_classes: genuinely NEW domain entities the conversation names. Do NOT repeat" in prompt
    # Neither the request nor the model says them, so the prompt may not put them in the user's model.
    assert "User/Account" not in prompt
    assert not _words(prompt) & {"username", "password", "role"}
