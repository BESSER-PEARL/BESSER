"""A run's record names the diagrams it read and the generators it ran, with their options.

quizapplication@53f029a holds three class diagrams and one ``buml/domain_model.py``, and nothing
said which diagram fed the run. pockindle@0df41cf names its generator ``generate_fastapi_backend``
in the recipe, ``backend`` in the attribution and ``spec_driven_agent`` in BESSER_GENERATION.md, and
the options the agent called a generator with were only in a tool log cut to 500 characters a value.
"""
import asyncio
import hashlib
import json
import os

from besser.utilities.web_modeling_editor.backend.models.project import ProjectInput
from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_record
from besser.utilities.web_modeling_editor.backend.services.spec_driven.model_assembly import (
    assemble_models_from_project,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import SmartGenerationRunner
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven import test_modify_seed as seed
from tests.utilities.web_modeling_editor.backend.spec_driven import test_run_record as records
from tests.utilities.web_modeling_editor.backend.spec_driven.test_modify_seed import (
    CLASS_DIAGRAM_MODEL,
    _build_request,
    _parse,
)

orchestrator = records.orchestrator
_clean = records._clean


def _sha256(model) -> str:
    text = json.dumps(model, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _three_class_diagrams() -> ProjectInput:
    other = json.loads(json.dumps(CLASS_DIAGRAM_MODEL))
    other["title"] = "older draft"
    return ProjectInput(
        id="quiz", type="BesserProject", name="Quiz", createdAt="2026-11-20T00:00:00Z",
        diagrams={"ClassDiagram": [{"id": "cd-1", "title": "Class Diagram 1", "model": other},
                                   {"id": "cd-2", "title": "Class Diagram 2", "model": other},
                                   {"id": "bc1ee1ee", "title": "Class Diagram 3", "model": CLASS_DIAGRAM_MODEL}]},
        currentDiagramIndices={"ClassDiagram": 2},
    )


def test_the_section_names_the_diagram_the_run_read_with_its_hash():
    assembled = assemble_models_from_project(_three_class_diagrams())

    section = run_record.run_section(run_record.RunFacts(), None, provider="openai", models=[], request_chars=1,
                                     diagrams=assembled.diagrams)

    assert section["input_diagrams"] == [{"diagram_type": "ClassDiagram", "diagram_id": "bc1ee1ee",
                                          "title": "Class Diagram 3", "sha256": _sha256(CLASS_DIAGRAM_MODEL)}]


def test_a_run_records_its_input_diagrams_and_its_generator_by_its_registry_id(orchestrator):
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    frames = asyncio.run(seed._collect_frames(runner))
    recipe = _parse(frames[-1])["recipe"]
    run = recipe["run"]

    assert [(d["diagram_type"], d["diagram_id"]) for d in run["input_diagrams"]] == [("ClassDiagram", "cd1")]
    assert (run["generator"], run["generator_id"]) == ("generate_fastapi_backend", "backend")
    note = open(os.path.join(runner.temp_dir, "BESSER_GENERATION.md"), encoding="utf-8").read()
    assert "base_generator_id: `backend`" in note


def test_the_section_lists_each_generator_call_with_its_options():
    calls = [
        {"turn": 0, "tool": "generate_fastapi_backend", "input": {}, "success": True},
        {"turn": 3, "tool": "write_file", "input": {"path": "a.py"}, "success": True},
        {"turn": 5, "tool": "generate_sql", "input": {"dbms": "postgresql"}, "success": True},
        {"turn": 6, "tool": "generate_sql", "input": {"dbms": "nope"}, "success": False},
    ]
    orchestrator_ = type("O", (), {"tool_calls_log": calls, "_generator_used": "generate_fastapi_backend"})()

    section = run_record.run_section(run_record.RunFacts(), orchestrator_, provider="openai", models=[],
                                     request_chars=1)

    assert section["generators"] == [
        {"tool": "generate_fastapi_backend", "generator_id": "backend", "options": {}, "turn": 0},
        {"tool": "generate_sql", "generator_id": "sql", "options": {"dbms": "postgresql"}, "turn": 5},
    ]


def test_the_section_names_the_app_and_where_its_name_came_from():
    """quizapplication@57f1cea, rectracker@5a070bc: nothing said whether the app was named after the project,
    the class diagram or nothing (New_Project, Class_Diagram_3, Hotel)."""
    def section(project_name, model_name):
        orchestrator_ = type("O", (), {"executor": type("E", (), {"app_name": project_name})(),
                                       "domain_model": type("D", (), {"name": model_name})()})()
        return run_record.run_section(run_record.RunFacts(), orchestrator_, provider="openai", models=[],
                                      request_chars=1)["app_name"]

    assert section("Rec_Tracker", "Hotel") == {"name": "Rec Tracker", "source": "project"}
    assert section("New_Project", "Hotel") == {"name": "Hotel", "source": "model"}
    assert section("New_Project", "Class_Diagram_3") == {"name": "Generated app", "source": "default"}
    assert section(None, None) == {"name": "Generated app", "source": "default"}
