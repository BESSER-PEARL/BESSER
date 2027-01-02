"""One model, one verdict: the Python API, the editor's ``/validate-diagram`` and the Spec-Driven Agent's
model contract report the findings of ``DomainModel.validate`` in the same words."""
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram


def _diagram():
    attributes = [
        {"id": "a1", "name": "stock", "attributeType": "int", "visibility": "public", "defaultValue": "many"},
        {"id": "a2", "name": "2nd_title", "attributeType": "str", "visibility": "public"},
    ]
    return {"title": "Shop", "model": {
        "version": "4.0.0", "type": "ClassDiagram", "edges": [],
        "nodes": [{"id": "c1", "type": "class", "position": {"x": 0, "y": 0}, "width": 200, "height": 100,
                   "data": {"name": "Book", "methods": [], "attributes": attributes}}]}}


class _Usage:
    estimated_cost = 0.0


class _Client:
    model = "mock-model"
    usage = _Usage()

    def chat(self, system, messages, tools):  # pragma: no cover - never called
        return {"stop_reason": "end_turn", "content": []}


def test_the_editor_and_the_agent_repeat_what_the_python_api_says(client, tmp_path):
    model = process_class_diagram(_diagram())
    result = model.validate(raise_exception=False)
    assert len(result["errors"]) == 1 and "'2nd_title' of class 'Book' is not a valid identifier" in result["errors"][0]
    assert len(result["warnings"]) == 1 and result["warnings"][0].startswith("Default that is no value of its type")

    answer = client.post("/besser_api/validate-diagram", json=_diagram()).json()
    assert answer["errors"] == result["errors"]
    assert answer["warnings"] == result["warnings"]
    assert [(finding["severity"], finding["elementIds"]) for finding in answer["findings"]] == [
        ("error", ["a2", "c1"]), ("warning", ["a1", "c1"])]

    agent = LLMOrchestrator(llm_client=_Client(), domain_model=model, output_dir=str(tmp_path),
                            enable_tracing=False, enable_checkpointing=False)
    agent._collect_model_contract_issues()
    assert [issue.message for issue in agent._model_contract_issues] == [
        f"model contract: {error}" for error in result["errors"]]
