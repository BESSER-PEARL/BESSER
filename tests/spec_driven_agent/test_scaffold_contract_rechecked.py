"""A scaffold-family ``model contract:`` finding is re-read against the delivered tree at Phase 3 exit.

It predicts that the generator's output does not load. It stays a blocker while that output is
unchanged, is gone once the delivered app started, and is not confirmed when the code was changed
and nothing started it.
"""

from __future__ import annotations

from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.validation.issues import is_not_confirmed
from besser.spec_driven_agent.validation.user_wording import user_sentence


class _Usage:
    estimated_cost = 0.0


class _Client:
    model = "mock-model"

    def __init__(self) -> None:
        self.usage = _Usage()

    def chat(self, system, messages, tools):  # pragma: no cover - never called
        return {"stop_reason": "end_turn", "content": []}


def _root_id_model() -> DomainModel:
    return DomainModel(name="M", types={Class(name="Item", attributes={
        Property(name="id", type=StringType), Property(name="name", type=StringType)})})


def _scaffolded(tmp_path) -> LLMOrchestrator:
    """A Django scaffold of a model whose root class has a non-identifier ``id``."""
    orch = LLMOrchestrator(llm_client=_Client(), domain_model=_root_id_model(), output_dir=str(tmp_path),
                           enable_tracing=False, enable_checkpointing=False)
    models = tmp_path / "app" / "models.py"
    models.parent.mkdir()
    models.write_text("class Item(models.Model):\n    id = models.CharField(max_length=255)\n")
    orch.executor._generator_files.add("app/models.py")
    orch._generator_used = "generate_django"
    orch._collect_model_contract_issues()
    orch._record_scaffold_output()
    return orch


def _fix_the_code(tmp_path) -> None:
    (tmp_path / "app" / "models.py").write_text(
        "class Item(models.Model):\n    id = models.AutoField(primary_key=True)\n")


def _contract(orch: LLMOrchestrator) -> list:
    return [i for i in orch._validation_issues if "model contract" in i.message]


def test_the_finding_stays_a_blocker_while_the_generated_code_is_unchanged(tmp_path):
    orch = _scaffolded(tmp_path)
    orch._settle_open_setup()
    assert [i.severity for i in _contract(orch)] == ["blocker"]


def test_a_changed_tree_nothing_started_turns_the_finding_into_not_confirmed(tmp_path):
    orch = _scaffolded(tmp_path)
    _fix_the_code(tmp_path)
    orch._settle_open_setup()

    [issue] = _contract(orch)
    assert issue.severity == "warning" and is_not_confirmed(issue)
    assert "Item" in issue.message
    assert "not known" in user_sentence(issue.message)


def test_the_finding_is_gone_once_the_delivered_app_started(tmp_path):
    orch = _scaffolded(tmp_path)
    _fix_the_code(tmp_path)
    orch._runtime_probe_facts = (orch._workspace_revision(), [{"boot": "ok", "entities": {}}])
    orch._settle_open_setup()
    assert _contract(orch) == []


def test_a_stack_independent_finding_is_not_re_read(tmp_path):
    upper = Class(name="Order", attributes={Property(name="x", type=StringType)})
    lower = Class(name="order", attributes={Property(name="y", type=StringType)})
    orch = LLMOrchestrator(llm_client=_Client(), domain_model=DomainModel(name="M", types={upper, lower}),
                           output_dir=str(tmp_path), enable_tracing=False, enable_checkpointing=False)
    orch._generator_used = "generate_django"
    orch._collect_model_contract_issues()
    orch._record_scaffold_output()
    orch._runtime_probe_facts = (orch._workspace_revision(), [{"boot": "ok", "entities": {}}])
    orch._settle_open_setup()
    assert [i.severity for i in _contract(orch)] == ["blocker"]
