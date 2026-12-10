"""Tests for model-sync during incremental modify on ``LLMOrchestrator``.

When a ``modify()`` instruction implies genuinely-new domain entities
(e.g. "add authentication" → a ``User`` class), the orchestrator's
``_derive_and_apply_model_deltas`` step mutates ``self.domain_model`` in
place and re-serialises an updated project export onto
``self._updated_project_export`` so the GitHub push writes ``buml/`` from
the UPDATED model. These tests pin the contract:

  * (a) PARITY: the from-scratch ``run()`` path NEVER invokes the delta
    step; ``modify()`` does — the step is scoped to modify() only.
  * (b) a mocked LLM returning a new ``User`` class mutates the model,
    ``class_buml_to_json`` reflects it, and the updated export slots it
    into the active ClassDiagram entry.
  * (c) an empty delta leaves the model unchanged and the export None
    (so the push falls back to the request's projectExport).
  * (d) a duplicate / invalid delta is skipped with no crash.

The delta step is gated on a real-looking client (``hasattr(client,
'_client')``, the same gate the generator selector uses), so unit tests
that drive the full ``modify()`` loop with a scripted client stub are
unaffected — that gate is exercised here too.
"""

from __future__ import annotations

import pytest

from besser.BUML.metamodel.structural import (
    Class,
    DomainModel,
    PrimitiveDataType,
    Property,
)
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.class_diagram_converter import (
    class_buml_to_json,
)


# ----------------------------------------------------------------------
# Test doubles
# ----------------------------------------------------------------------


class _Block:
    """Duck-typed content block matching what ``chat()`` returns."""

    def __init__(self, block_type, **kwargs):
        self.type = block_type
        for k, v in kwargs.items():
            setattr(self, k, v)


class _Usage:
    def __init__(self):
        self.estimated_cost = 0.0

    def summary(self) -> dict:
        return {"api_calls": 1, "cost_usd": 0.0}


class _DeltaClient:
    """Mock LLM whose ``chat`` returns a scripted forced-tool response.

    Carries a ``_client`` attribute so the model-sync gate opens, and a
    ``**kwargs`` ``chat`` signature so ``_client_supports_structured_chat``
    returns True (the structured path is taken).
    """

    def __init__(self, new_classes, **other_deltas):
        self._client = object()  # opens the hasattr(_client) gate
        self.model = "test-model"
        self.planning_model = None
        self.usage = _Usage()
        self.max_tokens = 4096
        self._new_classes = new_classes
        self._other_deltas = other_deltas
        self.chat_calls = 0

    def chat(self, **kwargs):
        self.chat_calls += 1
        return {
            "stop_reason": "tool_use",
            "content": [
                _Block(
                    "tool_use",
                    name="derive_model_deltas",
                    id="d1",
                    input={"new_classes": self._new_classes, **self._other_deltas},
                )
            ],
        }


def _make_domain() -> DomainModel:
    string_type = PrimitiveDataType("str")
    book = Class(name="Book")
    book.attributes = {Property(name="title", type=string_type, is_id=True)}
    return DomainModel(name="Library", types={book})


def _source_export() -> dict:
    """Minimal ProjectInput-shaped export with one ClassDiagram entry."""
    return {
        "id": "p1",
        "type": "BesserProject",
        "name": "P",
        "createdAt": "2026-01-01T00:00:00Z",
        "diagrams": {
            "ClassDiagram": [
                {
                    "id": "cd1",
                    "title": "Library",
                    "model": {
                        "version": "4.0.0",
                        "type": "ClassDiagram",
                        "nodes": [],
                        "edges": [],
                    },
                }
            ]
        },
        "currentDiagramIndices": {"ClassDiagram": 0},
    }


def _make_orchestrator(tmp_path, client, source_export=None) -> LLMOrchestrator:
    return LLMOrchestrator(
        llm_client=client,
        domain_model=_make_domain(),
        output_dir=str(tmp_path),
        enable_tracing=False,
        enable_checkpointing=False,
        enable_toolchain_validation=False,
        source_project_export=source_export,
    )


def _class_names(domain_model) -> list[str]:
    return sorted(c.name for c in domain_model.get_classes())


# ----------------------------------------------------------------------
# (a) PARITY — run() never invokes the delta step; modify() does
# ----------------------------------------------------------------------


def test_run_does_not_invoke_model_deltas_but_modify_does(tmp_path, monkeypatch):
    """The load-bearing safety contract: the from-scratch run() path must
    never touch model-sync, while modify() must call it exactly once."""
    calls: list[str] = []

    # ---- run(): every phase neutralised; assert the delta step is never
    # invoked (proves from-scratch generation is untouched). ----
    orch = _make_orchestrator(tmp_path, _DeltaClient([]))
    monkeypatch.setattr(
        orch, "_derive_and_apply_model_deltas",
        lambda instr: calls.append("delta"),
    )
    monkeypatch.setattr(orch, "_run_phase1", lambda instr: None)
    monkeypatch.setattr(orch, "_run_phase0_5_metadata", lambda instr: None)
    monkeypatch.setattr(orch, "_apply_adaptive_budget", lambda: None)
    monkeypatch.setattr(orch, "_validate_phase1_output", lambda: [])
    monkeypatch.setattr(orch, "_run_phase2", lambda instr, extra_issues=None: None)
    monkeypatch.setattr(orch, "_create_snapshot", lambda: None)
    monkeypatch.setattr(orch, "_run_phase3_validation", lambda: None)
    monkeypatch.setattr(orch, "_save_recipe", lambda instr, elapsed: None)
    monkeypatch.setattr(orch, "_remove_snapshot", lambda: None)

    orch.run("build a library API")
    assert calls == []  # run() never syncs the model

    # ---- modify(): assert the delta step IS invoked (once). ----
    orch2 = _make_orchestrator(tmp_path, _DeltaClient([]))
    monkeypatch.setattr(
        orch2, "_derive_and_apply_model_deltas",
        lambda instr: calls.append("delta"),
    )
    monkeypatch.setattr(
        "besser.spec_driven_agent.pipeline.orchestrator.build_inventory",
        lambda *a, **k: "",
    )
    monkeypatch.setattr(orch2, "_seed_generator_files_from_recipe", lambda: None)
    monkeypatch.setattr(orch2, "_validate_phase1_output", lambda: [])
    monkeypatch.setattr(orch2, "_run_phase2", lambda instr, extra_issues=None: None)
    monkeypatch.setattr(orch2, "_create_snapshot", lambda: None)
    monkeypatch.setattr(orch2, "_run_phase3_validation", lambda: None)
    monkeypatch.setattr(orch2, "_save_recipe", lambda instr, elapsed: None)
    monkeypatch.setattr(orch2, "_remove_snapshot", lambda: None)

    orch2.modify("add authentication")
    assert calls == ["delta"]  # modify() synced exactly once


# ----------------------------------------------------------------------
# (b) new class → model + export gain it
# ----------------------------------------------------------------------


def test_new_class_applied_and_slotted_into_export(tmp_path):
    client = _DeltaClient([
        {
            "name": "User",
            "attributes": [
                {"name": "username", "type": "str"},
                {"name": "password", "type": "str"},
                {"name": "role", "type": "str"},
            ],
        }
    ])
    orch = _make_orchestrator(tmp_path, client, source_export=_source_export())

    orch._derive_and_apply_model_deltas("add authentication")

    # Model mutated in place.
    assert "User" in _class_names(orch.domain_model)
    assert client.chat_calls == 1

    # The new User class carries its attributes.
    user = next(c for c in orch.domain_model.get_classes() if c.name == "User")
    assert {a.name for a in user.attributes} == {"username", "password", "role"}

    # class_buml_to_json reflects the new class.
    serialized = class_buml_to_json(orch.domain_model)
    class_element_names = {
        (n.get("data") or {}).get("name")
        for n in serialized["nodes"]
        if n.get("type") == "class"
    }
    assert "User" in class_element_names
    assert "Book" in class_element_names

    # Updated export slots the re-serialised diagram into the active
    # ClassDiagram entry.
    assert orch._updated_project_export is not None
    entry_model = (
        orch._updated_project_export["diagrams"]["ClassDiagram"][0]["model"]
    )
    exported_names = {
        (n.get("data") or {}).get("name")
        for n in entry_model["nodes"]
        if n.get("type") == "class"
    }
    assert "User" in exported_names


def test_domain_model_reference_shared_with_executor(tmp_path):
    """In-place mutation must be visible to the ToolExecutor (same ref)."""
    client = _DeltaClient([{"name": "User", "attributes": []}])
    orch = _make_orchestrator(tmp_path, client, source_export=_source_export())

    assert orch.domain_model is orch.executor.domain_model
    orch._derive_and_apply_model_deltas("add auth")
    # The executor sees the same, mutated object — not a replacement.
    assert orch.domain_model is orch.executor.domain_model
    assert "User" in _class_names(orch.executor.domain_model)


# ----------------------------------------------------------------------
# (c) empty delta → no change, export stays None
# ----------------------------------------------------------------------


def test_empty_delta_leaves_model_and_export_untouched(tmp_path):
    client = _DeltaClient([])
    orch = _make_orchestrator(tmp_path, client, source_export=_source_export())

    orch._derive_and_apply_model_deltas("make the UI responsive")

    assert _class_names(orch.domain_model) == ["Book"]
    assert orch._updated_project_export is None  # push falls back


# ----------------------------------------------------------------------
# (d) duplicate / invalid delta → skipped, no crash
# ----------------------------------------------------------------------


def test_duplicate_and_invalid_deltas_are_skipped(tmp_path):
    client = _DeltaClient([
        {"name": "Book"},           # collides with existing class
        {"name": "has space"},      # invalid name (space)
        {"name": "bad-hyphen"},     # invalid name (hyphen)
        {"name": ""},               # invalid name (empty)
        "not-a-dict",               # malformed entry
    ])
    orch = _make_orchestrator(tmp_path, client, source_export=_source_export())

    orch._derive_and_apply_model_deltas("add a book")  # must not raise

    assert _class_names(orch.domain_model) == ["Book"]  # unchanged
    assert orch._updated_project_export is None  # nothing added


def test_valid_class_added_even_when_mixed_with_a_duplicate(tmp_path):
    """A duplicate alongside a valid new class: skip the dup, add the rest."""
    client = _DeltaClient([
        {"name": "Book"},  # duplicate → skipped
        {"name": "User", "attributes": [{"name": "email", "type": "str"}]},
    ])
    orch = _make_orchestrator(tmp_path, client, source_export=_source_export())

    orch._derive_and_apply_model_deltas("add users")

    assert _class_names(orch.domain_model) == ["Book", "User"]
    assert orch._updated_project_export is not None


# ----------------------------------------------------------------------
# Gate: a test/mock client without ``_client`` is skipped entirely
# ----------------------------------------------------------------------


def test_mock_client_without_underscore_client_is_skipped(tmp_path):
    """A duck-typed client lacking ``_client`` must not be called — this is
    what keeps the existing full-modify() loop tests deterministic."""

    class _NoUnderscoreClient:
        def __init__(self):
            self.model = "m"
            self.planning_model = None

        def chat(self, **kwargs):
            raise AssertionError("model-sync must skip mock clients")

    orch = _make_orchestrator(
        tmp_path, _NoUnderscoreClient(), source_export=_source_export()
    )
    orch._derive_and_apply_model_deltas("add auth")  # must not call chat
    assert orch._updated_project_export is None
    assert _class_names(orch.domain_model) == ["Book"]


def test_no_domain_model_skips_without_error(tmp_path):
    """A GUI/agent-only modify (domain_model is None) is a clean no-op."""
    client = _DeltaClient([{"name": "User"}])

    class _GuiModel:
        modules = []

    orch = LLMOrchestrator(
        llm_client=client,
        gui_model=_GuiModel(),
        primary_kind="gui",
        output_dir=str(tmp_path),
        enable_tracing=False,
        enable_checkpointing=False,
        enable_toolchain_validation=False,
        source_project_export=_source_export(),
    )
    assert orch.domain_model is None
    orch._derive_and_apply_model_deltas("add auth")  # must not raise
    assert orch._updated_project_export is None
    assert client.chat_calls == 0


# ----------------------------------------------------------------------
# (e) the re-serialised class diagram keeps the editor's element ids
# ----------------------------------------------------------------------


def test_model_sync_keeps_existing_element_ids(tmp_path):
    """Adding a class must not re-id the rest of the diagram (issue #659).

    The GUI diagram binds a form to the Book class by its element id; that
    reference must still resolve in the pushed (updated) class diagram.
    """
    from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.class_diagram_processor import (
        process_class_diagram,
    )
    from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.gui_processors.utils import (
        get_element_by_id,
    )

    class_model = {
        "version": "4.0.0",
        "type": "ClassDiagram",
        "nodes": [{
            "id": "cls-book", "type": "class", "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
            "data": {"name": "Book", "methods": [], "attributes": [
                {"id": "attr-title", "name": "title", "visibility": "public", "attributeType": "str"}]},
        }],
        "edges": [],
    }
    export = _source_export()
    export["diagrams"]["ClassDiagram"][0]["model"] = class_model
    export["diagrams"]["GUINoCodeDiagram"] = [{"id": "gui1", "title": "UI", "model": {
        "pages": [{"frames": [{"component": {"components": [
            {"type": "gui-form", "attributes": {"data-source": "cls-book"}}]}}]}]}}]

    orch = LLMOrchestrator(
        llm_client=_DeltaClient([{"name": "User", "attributes": [{"name": "email", "type": "str"}]}]),
        domain_model=process_class_diagram({"title": "Library", "model": class_model}),
        output_dir=str(tmp_path),
        enable_tracing=False,
        enable_checkpointing=False,
        enable_toolchain_validation=False,
        source_project_export=export,
    )
    orch._derive_and_apply_model_deltas("add users")

    updated = orch._updated_project_export["diagrams"]["ClassDiagram"][0]["model"]
    book = next(n for n in updated["nodes"] if n["id"] == "cls-book")
    assert book["data"]["name"] == "Book"
    assert [row["id"] for row in book["data"]["attributes"]] == ["attr-title"]
    gui_ref = orch._updated_project_export["diagrams"]["GUINoCodeDiagram"][0]["model"][
        "pages"][0]["frames"][0]["component"]["components"][0]["attributes"]["data-source"]
    assert get_element_by_id(updated, gui_ref)["name"] == "Book"
    user_ids = [n["id"] for n in updated["nodes"] if n["data"].get("name") == "User"]
    assert len(user_ids) == 1 and user_ids[0] not in ("cls-book", "attr-title")


# ----------------------------------------------------------------------
# (f) the model-sync call fits the planning model's output ceiling (#677)
# ----------------------------------------------------------------------

# Live (2026-10-22): gpt-4o-mini answers a 32768-token request with 400
# "max_tokens is too large: 32768. This model supports at most 16384
# completion tokens"; the same call at 16384 returns the tool call.
_GPT_4O_MINI_MAX_OUTPUT = 16384


def _tool_call_response(new_classes):
    import json
    from unittest.mock import MagicMock

    call = MagicMock()
    call.id = "call_1"
    call.function.name = "derive_model_deltas"
    call.function.arguments = json.dumps({"new_classes": new_classes})
    choice = MagicMock()
    choice.message.content = None
    choice.message.tool_calls = [call]
    choice.finish_reason = "tool_calls"
    response = MagicMock()
    response.usage = None
    response.choices = [choice]
    return response


def _openai_client_like_the_api(monkeypatch, new_classes):
    """An OpenAI client whose endpoint rejects gpt-4o-mini calls above its
    output ceiling, as the live API does. Returns (client, sent requests)."""
    from unittest.mock import MagicMock

    from besser.spec_driven_agent.providers.llm_client import OpenAIProvider

    monkeypatch.setenv("BESSER_LLM_PLANNING_MODEL", "gpt-4o-mini")
    client = OpenAIProvider(api_key="k", model="gpt-4o")
    assert client.planning_model == "gpt-4o-mini"
    sent: list[dict] = []

    def create(**kwargs):
        sent.append(kwargs)
        budget = kwargs.get("max_tokens") or kwargs.get("max_completion_tokens")
        if kwargs["model"] == "gpt-4o-mini" and budget > _GPT_4O_MINI_MAX_OUTPUT:
            raise Exception(
                f"Error code: 400 - max_tokens is too large: {budget}. This model "
                f"supports at most {_GPT_4O_MINI_MAX_OUTPUT} completion tokens")
        return _tool_call_response(new_classes)

    client._client = MagicMock()
    client._client.chat.completions.create.side_effect = create
    return client, sent


def _neutralise_modify_phases(monkeypatch, orch):
    monkeypatch.setattr(
        "besser.spec_driven_agent.pipeline.orchestrator.build_inventory",
        lambda *a, **k: "",
    )
    monkeypatch.setattr(orch, "_seed_generator_files_from_recipe", lambda: None)
    monkeypatch.setattr(orch, "_route_modify_request", lambda: None)
    monkeypatch.setattr(orch, "_validate_phase1_output", lambda: [])
    monkeypatch.setattr(orch, "_run_phase2", lambda instr, extra_issues=None: None)
    monkeypatch.setattr(orch, "_create_snapshot", lambda: None)
    monkeypatch.setattr(orch, "_run_phase3_validation", lambda: None)
    monkeypatch.setattr(orch, "_remove_snapshot", lambda: None)


def test_modify_model_sync_runs_on_an_openai_key(tmp_path, monkeypatch):
    """modify() raises the client to MODIFY_MAX_TOKENS for the agent loop;
    the model-sync call on gpt-4o-mini must still ask for at most 16384."""
    client, sent = _openai_client_like_the_api(
        monkeypatch, [{"name": "User", "attributes": [{"name": "email", "type": "str"}]}])
    orch = _make_orchestrator(tmp_path, client, source_export=_source_export())
    _neutralise_modify_phases(monkeypatch, orch)
    monkeypatch.setattr(orch, "_save_recipe", lambda instr, elapsed: None)

    orch.modify("add user accounts")

    assert client.max_tokens == 32768  # the agent loop keeps the raised ceiling
    sync_calls = [k for k in sent if k["model"] == "gpt-4o-mini"]
    assert [k["max_tokens"] for k in sync_calls] == [_GPT_4O_MINI_MAX_OUTPUT]
    assert "User" in _class_names(orch.domain_model)
    assert orch._updated_project_export is not None


def test_model_sync_failure_is_a_warning_in_the_trace_and_recipe(
        tmp_path, monkeypatch, caplog):
    """A failed model-sync call must not be silent: WARNING log, and the
    reason in the run_start trace event and the saved recipe, as a code and a
    fixed message: quizapplication@b72825e published the provider's raw 400 body."""
    import json
    import logging

    from besser.spec_driven_agent.state.tracing import TRACE_FILENAME

    client, _ = _openai_client_like_the_api(monkeypatch, [])
    client._client.chat.completions.create.side_effect = Exception(
        'Error code: 400 - {"error":{"message":"only `\\"auto\\"` is supported for `tool_choice`",'
        '"type":"invalid_request_error"}}')
    orch = LLMOrchestrator(
        llm_client=client,
        domain_model=_make_domain(),
        output_dir=str(tmp_path),
        enable_tracing=True,
        enable_checkpointing=False,
        enable_toolchain_validation=False,
        source_project_export=_source_export(),
    )
    _neutralise_modify_phases(monkeypatch, orch)

    with caplog.at_level(logging.DEBUG):
        orch.modify("add user accounts")

    warnings = [r for r in caplog.records
                if r.levelno == logging.WARNING and "model-sync" in r.getMessage()]
    assert warnings, "a failed model-sync call must log at WARNING"
    assert _class_names(orch.domain_model) == ["Book"]  # the run went on

    with open(tmp_path / TRACE_FILENAME, encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]
    run_start = next(e for e in events if e["event"] == "run_start")
    assert run_start["payload"]["model_sync_error"] == "request_rejected"

    with open(tmp_path / ".besser_recipe.json", encoding="utf-8") as f:
        recipe = json.load(f)
    assert recipe["model_sync_error_code"] == "request_rejected"
    assert recipe["model_sync_error"] == "The provider rejected the call."
    assert "tool_choice" not in json.dumps(recipe)


def test_model_sync_falls_back_to_the_primary_when_the_key_cannot_reach_the_planning_model(
        tmp_path, monkeypatch, caplog):
    """A BYOK key without access to the planning model (404 model_not_found)
    must not cost the model-sync: retry on the primary, warn once."""
    import logging

    client, sent = _openai_client_like_the_api(monkeypatch, [{"name": "User", "attributes": []}])
    answer = client._client.chat.completions.create.side_effect

    def create(**kwargs):
        if kwargs["model"] == "gpt-4o-mini":
            sent.append(kwargs)
            raise Exception("Error code: 404 - The model `gpt-4o-mini` does not "
                            "exist or you do not have access to it. model_not_found")
        return answer(**kwargs)

    client._client.chat.completions.create.side_effect = create
    orch = _make_orchestrator(tmp_path, client, source_export=_source_export())

    with caplog.at_level(logging.WARNING):
        orch._derive_and_apply_model_deltas("add user accounts")

    assert [k["model"] for k in sent] == ["gpt-4o-mini", "gpt-4o"]
    assert "User" in _class_names(orch.domain_model)
    assert orch._model_sync_error is None
    assert any("retrying on the primary" in r.getMessage() for r in caplog.records
               if r.levelno == logging.WARNING)


_AUTO_ONLY = ('Error code: 400 - {"error":{"message":"only `\\"auto\\"` is supported for `tool_choice`",'
              '"type":"invalid_request_error"}}')


def test_model_sync_asks_again_without_a_forced_tool_when_the_provider_allows_only_auto(
        tmp_path, monkeypatch):
    """quizapplication (7 recipes) and TeachUsingAIVideo (2), free tier, lost every model sync to
    'only "auto" is supported for tool_choice': the call is asked again with tool_choice auto."""
    client, sent = _openai_client_like_the_api(monkeypatch, [{"name": "User", "attributes": []}])
    answer = client._client.chat.completions.create.side_effect

    def create(**kwargs):
        sent.append(kwargs)
        if "tool_choice" in kwargs:
            raise Exception(_AUTO_ONLY)
        return answer(**kwargs)

    client._client.chat.completions.create.side_effect = create
    orch = _make_orchestrator(tmp_path, client, source_export=_source_export())

    orch._derive_and_apply_model_deltas("add user accounts")

    assert "User" in _class_names(orch.domain_model)
    assert orch._model_sync_error is None
    assert orch._model_sync["status"] == "synced"
    assert any("tool_choice" not in k for k in sent)


def test_model_sync_records_how_it_went(tmp_path, monkeypatch):
    """modify_run._derive_and_apply_model_deltas returned silently when it skipped or found
    nothing, and the recipe kept only a failure's code: pockindle's ClassDiagram hash stayed the
    same over 13 commits with nothing saying whether a sync ran."""
    from besser.spec_driven_agent.pipeline.modify_run import MODEL_SYNC_NOT_COVERED

    orch = _make_orchestrator(tmp_path, _DeltaClient([{"name": "User", "attributes": []}]),
                              source_export=_source_export())
    orch._derive_and_apply_model_deltas("add users")
    assert orch._model_sync == {"status": "synced", "reason": None, "added_classes": ["User"],
                                "added_attributes": [], "added_literals": [], "added_enumerations": [],
                                "added_associations": [], "changed_optionality": [],
                                "not_covered": list(MODEL_SYNC_NOT_COVERED)}

    orch = _make_orchestrator(tmp_path, _DeltaClient([]))
    orch._derive_and_apply_model_deltas("make it blue")
    assert (orch._model_sync["status"], orch._model_sync["reason"]) == ("empty", "no_new_elements")

    # A reply whose only proposal was refused is not a reply that proposed nothing (CRM chain i01).
    orch = _make_orchestrator(tmp_path, _DeltaClient([{"name": "Book"}]))
    orch._derive_and_apply_model_deltas("add books")
    assert (orch._model_sync["status"], orch._model_sync["reason"]) == ("empty", "all_left_out")
    assert [entry["element"] for entry in orch._model_sync["left_out"]] == ["Book"]

    class _Scripted:
        model, planning_model = "m", None

        def chat(self, **kwargs):
            raise AssertionError("not called")

    orch = _make_orchestrator(tmp_path, _Scripted())
    orch._derive_and_apply_model_deltas("add auth")
    assert (orch._model_sync["status"], orch._model_sync["reason"]) == ("skipped", "client_unsupported")

    client, _ = _openai_client_like_the_api(monkeypatch, [])
    client._client.chat.completions.create.side_effect = Exception("Error code: 400 - bad request")
    orch = _make_orchestrator(tmp_path, client)
    orch._derive_and_apply_model_deltas("add auth")
    assert orch._model_sync == {"status": "failed", "reason": "llm_error", "added_classes": [],
                                "added_attributes": [], "added_literals": [], "added_enumerations": [],
                                "added_associations": [], "changed_optionality": [],
                                "not_covered": list(MODEL_SYNC_NOT_COVERED), "error_code": "request_rejected"}


def test_model_sync_without_a_class_diagram_is_not_applicable(tmp_path):
    class _GuiModel:
        modules = []

    orch = LLMOrchestrator(
        llm_client=_DeltaClient([]), gui_model=_GuiModel(), primary_kind="gui", output_dir=str(tmp_path),
        enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False)
    orch._derive_and_apply_model_deltas("add auth")
    assert (orch._model_sync["status"], orch._model_sync["reason"]) == ("not_applicable", "no_class_diagram")


def test_the_recipe_records_the_model_sync_of_every_run(tmp_path, monkeypatch):
    """A from-scratch run has no sync to do; a modify run's status reaches its recipe."""
    import json

    orch = _make_orchestrator(tmp_path, _DeltaClient([]))
    orch._save_recipe("build a library", 1.0)
    with open(tmp_path / ".besser_recipe.json", encoding="utf-8") as f:
        assert json.load(f)["model_sync"]["status"] == "not_applicable"

    orch = _make_orchestrator(tmp_path, _DeltaClient([{"name": "User", "attributes": []}]),
                              source_export=_source_export())
    _neutralise_modify_phases(monkeypatch, orch)
    orch.modify("add user accounts")
    with open(tmp_path / ".besser_recipe.json", encoding="utf-8") as f:
        sync = json.load(f)["model_sync"]
    assert (sync["status"], sync["added_classes"]) == ("synced", ["User"])


# ----------------------------------------------------------------------
# (f) the newest message is the change
# ----------------------------------------------------------------------


class _CountingClient(_DeltaClient):
    """Keeps each prompt."""

    def __init__(self, new_classes, **other_deltas):
        super().__init__(new_classes, **other_deltas)
        self.prompts = []

    def chat(self, **kwargs):
        self.prompts.append(kwargs["messages"][-1]["content"])
        return super().chat(**kwargs)


_FOLLOW_UP = (
    "## The user's original request, verbatim\n\nA library app where members borrow books."
    "\n\n## Subsequent user request, verbatim\n\n"
    "This later request takes precedence where it changes earlier requirements.\n\nAdd a login page"
)


def test_model_sync_reads_the_newest_message_as_the_change(tmp_path):
    """Live runs showed the whole hand-off (notes, original request, every earlier
    follow-up) quoted as "this instruction", with nothing saying which part is new."""
    client = _CountingClient([])
    orch = _make_orchestrator(tmp_path, client, source_export=_source_export())

    orch._derive_and_apply_model_deltas(_FOLLOW_UP)

    [prompt] = client.prompts
    change, context = prompt.split("The conversation so far (context only):", 1)
    assert "newest message:\n\n'Add a login page'" in change
    assert "members borrow books" not in change and "members borrow books" in context


def test_a_failed_model_sync_reaches_the_run_summary():
    """The failure was kept only as recipe.model_sync_error: BESSER_GENERATION.md, the summary a
    pushed repo shows, said nothing, so buml/ silently stopped describing the code."""
    from besser.spec_driven_agent.pipeline.modify_run import model_sync_record
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
        build_verification_report,
        run_summary_markdown,
    )

    recipe = {"model_sync": model_sync_record("failed", "llm_error", error_code="request_rejected")}
    summary = "\n".join(run_summary_markdown(recipe, build_verification_report({})))
    assert "- Model sync: failed (The provider rejected the call.)" in summary

    recipe = {"model_sync": model_sync_record("synced", None, {"added_classes": ["User"]})}
    summary = "\n".join(run_summary_markdown(recipe, build_verification_report({})))
    assert "- Model sync: added `User` to the class diagram" in summary


# ----------------------------------------------------------------------
# (g) attributes of existing classes and literals of existing enumerations
# ----------------------------------------------------------------------


def _recommendations_domain() -> DomainModel:
    from besser.BUML.metamodel.structural import Enumeration, EnumerationLiteral

    category = Enumeration(name="Category", literals={EnumerationLiteral(name=n) for n in ("Book", "Film")})
    status = Enumeration(name="Status", literals={EnumerationLiteral(name=n) for n in ("ToTry", "Done")})
    recommendation = Class(name="Recommendation")
    recommendation.attributes = {Property(name="title", type=PrimitiveDataType("str")),
                                 Property(name="category", type=category)}
    return DomainModel(name="Recommendations", types={recommendation, category, status})


def test_model_sync_adds_attributes_and_literals_to_existing_elements(tmp_path):
    """Run 519276c8 (2026-12-02) added a rating and three categories to the code; model sync
    answered only new classes, so it recorded "no_new_classes" and buml/ kept neither."""
    client = _CountingClient(
        [],
        new_attributes=[{"class": "Recommendation", "name": "rating", "type": "int"},
                        {"class": "Recommendation", "name": "mood", "type": "Status"},
                        {"class": "Recommendation", "name": "title", "type": "str"},  # exists
                        {"class": "Ghost", "name": "x", "type": "str"}],              # no such class
        new_literals=[{"enumeration": "Category", "literals": ["Podcast", "Game", "Book"]},
                      {"enumeration": "Recommendation", "literals": ["X"]}])          # not an enumeration
    orch = LLMOrchestrator(
        llm_client=client, domain_model=_recommendations_domain(), output_dir=str(tmp_path),
        enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False,
        source_project_export=_source_export())

    orch._derive_and_apply_model_deltas("Add Podcast and Game categories and a rating from 1 to 5")

    [prompt] = client.prompts
    assert "- class Recommendation: category: Category, title: str" in prompt
    assert "- enumeration Category: Book, Film" in prompt
    recommendation = orch.domain_model.get_class_by_name("Recommendation")
    types = {a.name: a.type.name for a in recommendation.attributes}
    assert types == {"title": "str", "category": "Category", "rating": "int", "mood": "Status"}
    category = orch.domain_model.get_type_by_name("Category")
    assert {lit.name for lit in category.literals} == {"Book", "Film", "Podcast", "Game"}
    assert orch._model_sync["status"] == "synced"
    assert orch._model_sync["added_attributes"] == ["Recommendation.rating", "Recommendation.mood"]
    assert orch._model_sync["added_literals"] == ["Category.Podcast", "Category.Game"]
    assert "attributes_of_existing_classes" not in orch._model_sync["not_covered"]

    # The push writes buml/ from the updated model.
    exported = orch._updated_project_export["diagrams"]["ClassDiagram"][0]["model"]["nodes"]
    rows = {row.get("name") for n in exported for row in (n.get("data") or {}).get("attributes") or []}
    assert {"rating", "Podcast", "Game"} <= rows


def test_model_sync_of_existing_elements_reaches_the_run_summary():
    from besser.spec_driven_agent.pipeline.modify_run import model_sync_record
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
        build_verification_report,
        run_summary_markdown,
    )

    recipe = {"model_sync": model_sync_record("synced", None, {"added_attributes": ["Recommendation.rating"],
                                                              "added_literals": ["Category.Podcast"]})}
    summary = "\n".join(run_summary_markdown(recipe, build_verification_report({})))
    assert "- Model sync: added `Recommendation.rating`, `Category.Podcast` to the class diagram" in summary


def test_model_sync_skips_a_new_attribute_of_a_type_the_model_cannot_hold(tmp_path):
    """Any type but a primitive or an enumeration became a required ``str``: a class (an association,
    which model sync does not cover), ``list[str]`` or ``Optional[str]`` was synced, pushed in buml/
    and regenerated as a string column."""
    domain = _recommendations_domain()
    domain.types = domain.types | {Class(name="Author")}
    client = _CountingClient([], new_attributes=[
        {"class": "Recommendation", "name": "author", "type": "Author"},
        {"class": "Recommendation", "name": "tags", "type": "list[str]"},
        {"class": "Recommendation", "name": "notes", "type": "Optional[str]"},
        {"class": "Recommendation", "name": "price", "type": "Decimal"},
        {"class": "Recommendation", "name": "rating", "type": "Integer"},
        {"class": "Recommendation", "name": "mood", "type": "Status"}])
    orch = LLMOrchestrator(
        llm_client=client, domain_model=domain, output_dir=str(tmp_path),
        enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False,
        source_project_export=_source_export())

    orch._derive_and_apply_model_deltas("Link each recommendation to its author, add tags, a price, a rating")

    recommendation = orch.domain_model.get_class_by_name("Recommendation")
    types = {a.name: a.type.name for a in recommendation.attributes}
    assert types == {"title": "str", "category": "Category", "price": "float", "rating": "int", "mood": "Status"}
    assert orch._model_sync["added_attributes"] == ["Recommendation.price", "Recommendation.rating",
                                                    "Recommendation.mood"]


# ----------------------------------------------------------------------
# (h) a concept the model already holds is not a new class
# ----------------------------------------------------------------------


def _categorised_domain() -> DomainModel:
    """The app of run b1f7be99 (2026-12-02): categories held as an enumeration attribute."""
    from besser.BUML.metamodel.structural import Enumeration, EnumerationLiteral

    category = Enumeration(name="RecommendationCategory",
                           literals={EnumerationLiteral(name=n) for n in ("Book", "Film")})
    recommendation = Class(name="Recommendation")
    recommendation.attributes = {Property(name="title", type=PrimitiveDataType("str")),
                                 Property(name="category", type=category)}
    return DomainModel(name="Recommendations", types={recommendation, category})


def _sync(tmp_path, client, domain) -> LLMOrchestrator:
    orch = LLMOrchestrator(
        llm_client=client, domain_model=domain, output_dir=str(tmp_path),
        enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False,
        source_project_export=_source_export())
    orch._derive_and_apply_model_deltas("Make sure a recommendation can have one of ten categories")
    return orch


def test_model_sync_prompt_shows_which_enumeration_an_attribute_holds(tmp_path):
    """Run b1f7be99 (2026-12-02): asked for "ten categories" of an app whose Recommendation.category
    already held the enumeration RecommendationCategory, model sync added a class Category (id, name)
    and regeneration wrote a category table and router. The prompt listed the attribute without its
    type and never said that a concept the model holds as an attribute or enumeration is not new."""
    client = _CountingClient([])
    _sync(tmp_path, client, _categorised_domain())

    [prompt] = client.prompts
    assert "- class Recommendation: category: RecommendationCategory, title: str" in prompt
    assert "- enumeration RecommendationCategory: Book, Film" in prompt
    assert "a concept it holds as a class, an attribute or an enumeration is NOT new" in prompt
    assert "a fixed set of named values is an enumeration's literals, never a class" in prompt


def test_model_sync_skips_a_new_class_whose_name_differs_from_a_type_only_in_case(tmp_path):
    """The metamodel accepts ``book`` beside ``Book``, but the generated app names tables, routes
    (``/book/``) and router files by the lower-cased name, so the two collide."""
    from besser.BUML.metamodel.structural import Enumeration

    domain = _categorised_domain()
    domain.types = domain.types | {Class(name="Book")}
    client = _CountingClient([{"name": "book"}, {"name": "RECOMMENDATIONCATEGORY"},
                              {"name": "Category", "attributes": [{"name": "name", "type": "str"}]}])
    orch = _sync(tmp_path, client, domain)

    # A legitimate class whose name is only part of an existing type's name is kept: there is no
    # sound rule that tells it from a duplicate (a Role class next to an enumeration UserRole).
    assert _class_names(orch.domain_model) == ["Book", "Category", "Recommendation"]
    assert isinstance(orch.domain_model.get_type_by_name("RecommendationCategory"), Enumeration)
    assert orch._model_sync["added_classes"] == ["Category"]


def test_model_sync_additions_reach_the_done_event():
    """Run b1f7be99's done event had ``modelChanges: []`` although model sync added the class
    Category and regeneration changed 8 files: the editor's "What changed" said "Model · unchanged"."""
    from besser.spec_driven_agent.pipeline.modify_run import model_sync_record
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import run_changes

    recipe = {
        "history": [{"mode": "modify"}],
        "model_change": {"changes": ["class Book added"]},
        "model_sync": model_sync_record("synced", None, {
            "added_classes": ["Category"], "added_attributes": ["Recommendation.rating"],
            "added_literals": ["RecommendationCategory.Podcast", "RecommendationCategory.Game"]}),
    }
    assert run_changes(recipe)["modelChanges"] == [
        "class Book added",
        "class Category added from the request",
        "Recommendation.rating added from the request",
        "enumeration RecommendationCategory: Podcast, Game added from the request",
    ]

    # Not written to the class diagram: the summary reports the failure instead.
    recipe["model_sync"] = model_sync_record("failed", "serialise_failed", {"added_classes": ["Category"]})
    assert run_changes(recipe)["modelChanges"] == ["class Book added"]


# ----------------------------------------------------------------------
# (i) an addition that would break the model's own contract is skipped
# ----------------------------------------------------------------------


def _contract_domain() -> DomainModel:
    """Task (name), Item and its child Ebook (rating), enumeration Status (OPEN, DONE)."""
    from besser.BUML.metamodel.structural import Enumeration, EnumerationLiteral, Generalization

    string_type = PrimitiveDataType("str")
    status = Enumeration(name="Status", literals={EnumerationLiteral(name=n) for n in ("OPEN", "DONE")})
    task = Class(name="Task")
    task.attributes = {Property(name="name", type=string_type)}
    item = Class(name="Item")
    item.attributes = {Property(name="title", type=string_type)}
    ebook = Class(name="Ebook")
    ebook.attributes = {Property(name="rating", type=PrimitiveDataType("int"))}
    return DomainModel(name="Shop", types={task, item, ebook, status},
                       generalizations={Generalization(general=item, specific=ebook)})


@pytest.mark.parametrize("cls, name", [
    ("Task", "Name"),     # differs from Task.name only in case: one table, one column
    ("Item", "rating"),   # a child class already holds it
    ("Ebook", "Title"),   # a parent class holds it, in another case
    ("Task", "class"),    # a Python keyword
    ("Task", "due.date"),  # no identifier
    ("Task", "1st"),      # no identifier
    ("Task", "id"),       # the generated primary key
])
def test_model_sync_skips_an_attribute_that_breaks_the_model_contract(tmp_path, cls, name):
    """Each of these was added: the model then failed its own validation, or the generated
    SQLAlchemy code would not create its tables or parse."""
    orch = LLMOrchestrator(
        llm_client=_DeltaClient([]), domain_model=_contract_domain(), output_dir=str(tmp_path),
        enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False)

    added = orch._apply_model_deltas({"new_attributes": [{"class": cls, "name": name, "type": "str"},
                                                         {"class": cls, "name": "notes", "type": "str"}]})

    assert added["added_attributes"] == [f"{cls}.notes"]
    assert not orch.domain_model.validate(raise_exception=False)["errors"]


@pytest.mark.parametrize("literal", ["Open", "in.progress", "1st", "None"])
def test_model_sync_skips_a_literal_that_breaks_the_model_contract(tmp_path, literal):
    """A literal that is no identifier (or a keyword) stops code generation; one that differs from
    an existing literal only in case duplicates it."""
    orch = LLMOrchestrator(
        llm_client=_DeltaClient([]), domain_model=_contract_domain(), output_dir=str(tmp_path),
        enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False)

    added = orch._apply_model_deltas({"new_literals": [{"enumeration": "Status",
                                                        "literals": [literal, "ARCHIVED"]}]})

    assert added["added_literals"] == ["Status.ARCHIVED"]


# Each name an LLM may write that is no identifier in both Python and TypeScript (S38, P5).
_REFUSED_NAMES = ["routers/evil", "../up", "due.date", "O'Brien", 'say"hi"', "len()", "Café", "delete",
                  "__tablename__", "x" * 64]


@pytest.mark.parametrize("name", _REFUSED_NAMES)
def test_model_sync_refuses_a_name_that_is_no_identifier_before_generation(tmp_path, name):
    """The metamodel accepted a class named ``routers/evil`` or ``O'Brien`` (``NamedElement.name``
    rejects only spaces and hyphens), and the generators write files and code named after it.
    Every name model sync takes from the LLM, for a class, its attributes, a new attribute of an
    existing class or a new literal, is refused before the regeneration that would write it."""
    client = _DeltaClient(
        [{"name": name}, {"name": "Member", "attributes": [{"name": name, "type": "str"},
                                                           {"name": "email", "type": "str"}]}],
        new_attributes=[{"class": "Task", "name": name, "type": "str"},
                        {"class": "Task", "name": "notes", "type": "str"}],
        new_literals=[{"enumeration": "Status", "literals": [name, "ARCHIVED"]}])
    orch = LLMOrchestrator(
        llm_client=client, domain_model=_contract_domain(), output_dir=str(tmp_path),
        enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False,
        source_project_export=_source_export())

    orch._derive_and_apply_model_deltas("Add members, notes on tasks and an archived status")

    assert orch._model_sync["added_classes"] == ["Member"]
    assert {a.name for a in orch.domain_model.get_class_by_name("Member").attributes} == {"email"}
    assert orch._model_sync["added_attributes"] == ["Task.notes"]
    assert orch._model_sync["added_literals"] == ["Status.ARCHIVED"]
    assert name not in {t.name for t in orch.domain_model.types}


# ----------------------------------------------------------------------
# (j) what model sync left out is recorded, and a new class keeps only attributes it can hold
# ----------------------------------------------------------------------


def test_model_sync_records_an_element_it_left_out(tmp_path):
    """CRM chain i01 (s34): the sync answered Deal.priority typed by a new enumeration DealPriority;
    it was refused (a warning in the log), and the recipe said "empty / no_new_elements", the same as
    a reply that proposed nothing."""
    priority = {"class": "Book", "name": "priority", "type": "BookPriority"}
    orch = _make_orchestrator(tmp_path, _DeltaClient([], new_attributes=[priority]))

    orch._derive_and_apply_model_deltas("add a priority")

    assert (orch._model_sync["status"], orch._model_sync["reason"]) == ("empty", "all_left_out")
    assert orch._model_sync["left_out"] == [
        {"element": "Book.priority", "reason": "its type 'BookPriority' is no primitive or enumeration"}]

    # Beside an element it added, a refused one is recorded too.
    pages = {"class": "Book", "name": "pages", "type": "int"}
    orch = _make_orchestrator(tmp_path, _DeltaClient([], new_attributes=[priority, pages]),
                              source_export=_source_export())
    orch._derive_and_apply_model_deltas("add a priority and a page count")

    assert (orch._model_sync["status"], orch._model_sync["added_attributes"]) == ("synced", ["Book.pages"])
    assert [entry["element"] for entry in orch._model_sync["left_out"]] == ["Book.priority"]


def test_new_class_attribute_of_a_type_the_model_cannot_hold_is_left_out(tmp_path):
    """An attribute of a NEW class typed by a class (an association, which model sync does not cover)
    became a required ``str`` column, while the same attribute on an existing class was refused. An
    attribute typed by an existing enumeration keeps that enumeration."""
    client = _DeltaClient([{"name": "Review", "attributes": [
        {"name": "recommendation", "type": "Recommendation"},
        {"name": "mood", "type": "Status"},
        {"name": "stars", "type": "int"}]}])
    orch = LLMOrchestrator(
        llm_client=client, domain_model=_recommendations_domain(), output_dir=str(tmp_path),
        enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False,
        source_project_export=_source_export())

    orch._derive_and_apply_model_deltas("let users review a recommendation")

    review = orch.domain_model.get_class_by_name("Review")
    assert {a.name: a.type.name for a in review.attributes} == {"mood": "Status", "stars": "int"}
    assert orch._model_sync["added_classes"] == ["Review"]
    assert orch._model_sync["left_out"] == [{
        "element": "Review.recommendation",
        "reason": "its type 'Recommendation' is no primitive or enumeration"}]
