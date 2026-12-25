"""A resumed modify run must continue as a modify run.

Two defects (review 2026-10-30, B2): ``modify()`` saved its checkpoint with the
constructor's fingerprint, hashed from an empty instruction, so ``resume()``
refused every modify checkpoint as a different project. And the checkpoint
held no modify state, so a resume would have run as a create run: no
edit-first guard, no fix-target gate, no model change, no target switch.
"""

from __future__ import annotations

import json

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, PrimitiveDataType, Property
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning.model_change import model_summary
from besser.spec_driven_agent.planning.target import WEB_APP, Routing, Target
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.state.checkpoint import load_checkpoint

_INSTRUCTIONS = "Creating a Book returns 500 Internal Server Error"


class _NoLLM:
    model = "mock-model"
    max_tokens = 4096

    def __init__(self) -> None:
        self.usage = UsageTracker("mock-model")

    def chat(self, *args, **kwargs):
        raise RuntimeError("no LLM in this test")


def _model(*attributes: str) -> DomainModel:
    book = Class(name="Book")
    book.attributes = {Property(name=a, type=PrimitiveDataType("str")) for a in attributes}
    return DomainModel(name="Library", types={book})


def _orchestrator(tmp_path) -> LLMOrchestrator:
    return LLMOrchestrator(
        llm_client=_NoLLM(),
        domain_model=_model("title", "isbn"),
        output_dir=str(tmp_path),
        enable_tracing=False,
        enable_checkpointing=True,
        enable_toolchain_validation=False,
    )


def _crash_a_modify_run(tmp_path, monkeypatch) -> None:
    (tmp_path / ".besser_recipe.json").write_text(json.dumps({
        "generator_used": "generate_fastapi_backend",
        "output_files": [{"path": "backend/main_api.py", "source": "generator"}],
        "target": {"kind": "backend", "description": "REST API"},
        "model": {"user_model": model_summary(_model("title"))},
        "run": {"app_name": {"name": "Front Desk"}},
        "deleted_files": ["frontend/src/pages/Old.tsx"],
        "architecture": {"components": [{"name": "API", "kind": "service", "technology": "FastAPI",
                                         "responsibility": "Serves the books."}], "connections": []},
    }), encoding="utf-8")
    crashed = _orchestrator(tmp_path)
    # The routing call answers: a switch to a web app, and a failure report on Book.
    monkeypatch.setattr(crashed, "_can_route", lambda: True)
    monkeypatch.setattr(crashed, "_select_generator_structured", lambda prompt, files, modify=False: Routing(
        target=Target(WEB_APP, "web app", True), generator="NONE",
        changes_target=True, is_failure_report=True, reported_entity="Book"))
    monkeypatch.setattr(crashed, "_validate_phase1_output", lambda: [])

    def crash_in_phase2(instructions, extra_issues=None):
        # The request replaced a saved workflow, and the agent retired it.
        crashed._retired_api_scenarios.append(
            {"scenario_id": "old-check-in", "reason": "The request replaces it.", "last_status": "passed"})
        crashed._save_checkpoint_for_turn(1, [{"role": "user", "content": instructions}], instructions)
        raise RuntimeError("worker died")

    monkeypatch.setattr(crashed, "_run_phase2", crash_in_phase2)
    with pytest.raises(RuntimeError, match="worker died"):
        crashed.modify(_INSTRUCTIONS)
    assert crashed._is_fix_run and crashed._previous_target is not None
    assert crashed._model_change is not None and crashed._model_change.changes
    return crashed


# What a run reads from its seed only before Phase 2, where a checkpoint is first saved.
_READ_BEFORE_THE_CHECKPOINT = {"_seed_output_files", "_seed_recorded_issues", "_seed_screen_output"}


def _from_the_seed(orch) -> dict:
    return {name: value for name, value in vars(orch).items()
            if (name.startswith("_seed_") or name == "_retired_api_scenarios")
            and name not in _READ_BEFORE_THE_CHECKPOINT}


def test_a_resumed_modify_run_knows_what_it_knew_of_its_seed(tmp_path, monkeypatch):
    """Every field, so that a new one cannot be left out of the checkpoint: a resumed run that
    forgot a retired workflow reported it as a regression, one that forgot a deleted page had
    the next edit write it again, and one that forgot the seed's target read its own project
    as one no BESSER run built."""
    crashed = _crash_a_modify_run(tmp_path, monkeypatch)
    before = _from_the_seed(crashed)
    assert before["_seed_app_name"] == "Front Desk" and before["_seed_deleted_files"] and before["_seed_target"]
    assert before["_seed_architecture"] and before["_retired_api_scenarios"]

    resumed = _orchestrator(tmp_path)
    seen = {}
    for name in ("_create_snapshot", "_run_phase3_validation", "_save_recipe", "_remove_snapshot"):
        monkeypatch.setattr(resumed, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(resumed, "_fix_target_exercised", lambda: "a check of Book")
    monkeypatch.setattr(resumed, "_run_phase2",
                        lambda instructions, extra_issues=None: seen.update(_from_the_seed(resumed)))
    resumed.resume(_INSTRUCTIONS)

    # A field one of the two never set holds nothing, as an empty one does.
    assert {name: (before.get(name), seen.get(name)) for name in {*before, *seen}
            if (before.get(name) or None) != (seen.get(name) or None)} == {}


def test_a_checkpoint_from_before_these_fields_still_resumes(tmp_path, monkeypatch):
    _crash_a_modify_run(tmp_path, monkeypatch)
    path = tmp_path / ".besser_checkpoint.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    for name in ("seed_app_name", "seed_target", "seed_architecture", "seed_deleted_files", "retired_api_scenarios"):
        del saved["modify"][name]
    path.write_text(json.dumps(saved), encoding="utf-8")

    resumed = _orchestrator(tmp_path)
    for name in ("_run_phase2", "_create_snapshot", "_run_phase3_validation", "_save_recipe", "_remove_snapshot"):
        monkeypatch.setattr(resumed, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(resumed, "_fix_target_exercised", lambda: "a check of Book")
    resumed.resume(_INSTRUCTIONS)

    assert resumed._modify_mode and resumed._seed_deleted_files == set() and resumed._retired_api_scenarios == []


def test_resumed_modify_run_stays_a_modify_run(tmp_path, monkeypatch):
    _crash_a_modify_run(tmp_path, monkeypatch)

    resumed = _orchestrator(tmp_path)
    seen = {}

    def phase2(instructions, extra_issues=None):
        seen.update(modify_mode=resumed._modify_mode, guard=resumed.executor._modify_guard)

    for name, stub in {
        "_run_phase2": phase2,
        "_create_snapshot": lambda: None,
        "_run_phase3_validation": lambda: None,
        "_save_recipe": lambda instructions, elapsed: None,
        "_remove_snapshot": lambda: None,
        "_fix_target_exercised": lambda: "a check of Book",
    }.items():
        monkeypatch.setattr(resumed, name, stub)
    resumed.resume(_INSTRUCTIONS)

    assert seen == {"modify_mode": True, "guard": True}
    assert resumed._seed_generator_used == "generate_fastapi_backend"
    assert "backend/main_api.py" in resumed.executor._generator_files
    assert resumed._is_fix_run and "Book" in resumed._fix_target.entities
    assert resumed._previous_target == Target("backend", "REST API", False)
    change = resumed._model_change
    assert change is not None and change.changes and change.base and change.new
    # The gate a fix run ends on ran on the resumed run too.
    assert resumed._fix_target_resolved is True


def test_create_run_checkpoint_carries_no_modify_state(tmp_path):
    orch = _orchestrator(tmp_path)
    orch._save_checkpoint_for_turn(1, [], "Build a library")
    assert load_checkpoint(str(tmp_path)).modify is None


def test_model_sync_survives_resume(tmp_path, monkeypatch):
    """Review of #705: the classes model sync added (an LLM answer) and the
    updated project export the GitHub push writes were lost on resume."""
    monkeypatch.setattr(_NoLLM, "_client", object(), raising=False)  # a "real" provider
    monkeypatch.setattr(LLMOrchestrator, "_request_model_deltas", lambda self, instructions: {
        "new_classes": [{"name": "User", "attributes": [{"name": "email", "type": "str"}]}],
        "new_attributes": [{"class": "Book", "name": "pages", "type": "int"}], "new_literals": []})
    export = {"diagrams": {"ClassDiagram": [{"id": "c1", "title": "Library", "model": {}}]}}
    monkeypatch.setattr(LLMOrchestrator, "_build_updated_project_export",
                        lambda self, class_json: {"synced": True, "base": self._source_project_export})
    original_init = LLMOrchestrator.__init__

    def with_export(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._source_project_export = export

    monkeypatch.setattr(LLMOrchestrator, "__init__", with_export)
    _crash_a_modify_run(tmp_path, monkeypatch)

    resumed = _orchestrator(tmp_path)
    for name, stub in {
        "_run_phase2": lambda instructions, extra_issues=None: None,
        "_create_snapshot": lambda: None,
        "_run_phase3_validation": lambda: None,
        "_save_recipe": lambda instructions, elapsed: None,
        "_remove_snapshot": lambda: None,
    }.items():
        monkeypatch.setattr(resumed, name, stub)
    resumed.resume(_INSTRUCTIONS)

    assert "User" in {c.name for c in resumed.domain_model.get_classes()}
    assert "pages" in {a.name for a in resumed.domain_model.get_class_by_name("Book").attributes}
    assert resumed._updated_project_export == {"synced": True, "base": export}
