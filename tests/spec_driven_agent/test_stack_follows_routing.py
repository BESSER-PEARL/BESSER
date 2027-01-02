"""The stack a run builds is the routing answer's, and nothing is written for it before the agent.

A minimal manifest used to be planted for some stacks, chosen by keyword: a
Java + Maven request got a Kotlin ``build.gradle.kts``, an actix one a
``Cargo.toml`` with axum, and the planted file made the prompt say "extending a
deterministic scaffold" and "ignore" the stack the user named. The system
prompt's idiom block follows the routing answer too, never the request's words
("rust-proof paint").
"""

import pytest

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning.stack_metadata import idiom_guidance_section
from besser.spec_driven_agent.providers.llm_client import UsageTracker

API = {"target_kind": "backend", "target_description": "REST API", "has_user_interface": False}
WEB = {"target_kind": "web_app", "target_description": "web app", "has_user_interface": True}
RUST_IDIOMS = "Idiomatic conventions for Rust"


class _Selector:
    """A provider whose choose_generator call returns ``answer``."""

    model = "mock-model"
    usage = UsageTracker("mock-model")
    _client = object()
    planning_model = None

    def __init__(self, answer):
        self.answer = answer

    def chat(self, system, messages, tools, force_tool=None, model_override=None):
        return {"content": [{"type": "tool_use", "input": dict(self.answer)}]}


def _routed(tmp_path, model, instructions, answer):
    orch = LLMOrchestrator(llm_client=_Selector(answer), domain_model=model,
                           output_dir=str(tmp_path), enable_tracing=False,
                           enable_checkpointing=False)
    orch._instructions = instructions
    orch._select_generator(instructions)
    return orch


@pytest.mark.parametrize("stack", [
    "Java + Spring Boot (Maven)", "Kotlin + Ktor", "Rust + Actix", "Next.js", "Go",
])
def test_a_stack_no_generator_builds_starts_from_an_empty_workspace(tmp_path, monkeypatch, library_book_author_model, stack):
    instructions = f"Build the library API with {stack}."
    orch = LLMOrchestrator(llm_client=_Selector({**API, "unsupported_stack": stack, "generator": "NONE"}),
                           domain_model=library_book_author_model, output_dir=str(tmp_path),
                           enable_tracing=False, enable_checkpointing=False)
    seen = {}

    class Reached(BaseException):
        pass

    def phase2(text, extra_issues=None):
        seen.update(files=sorted(p.name for p in tmp_path.iterdir()), prompt=orch._build_system_prompt(text))
        raise Reached

    monkeypatch.setattr(orch, "_run_phase2", phase2)
    with pytest.raises(Reached):
        orch.run(instructions)
    assert seen["files"] == []
    assert "No generator produced a scaffold" in seen["prompt"]
    assert "ignore that and use the one that is already generated" not in seen["prompt"]
    assert "Every project must ship the STANDARD project" in seen["prompt"]


# -- the idiom block in the system prompt ------------------------------------

@pytest.mark.parametrize("routed_stack, expected", [
    # A stack BESSER generates: the scaffold is the convention.
    ("", None),
    ("Go", None),
    ("NestJS", "this stack"),
    ("Rust + Axum", "Rust (axum)"),
    ("Spring Boot", "Spring Boot"),
    ("Next.js", "this stack"),
])
def test_idiom_block_follows_the_routing_answer(routed_stack, expected):
    section = idiom_guidance_section(routed_stack)
    if expected is None:
        assert section == ""
    else:
        assert section.startswith(f"## Idiomatic conventions for {expected}\n")


def test_without_a_routing_answer_there_is_no_idiom_block():
    assert idiom_guidance_section(None) == ""


def test_the_run_prompt_carries_no_rust_block_for_rust_proof_paint(tmp_path, library_book_author_model):
    instructions = "A web app for a paint shop selling rust-proof coatings."
    orch = _routed(tmp_path, library_book_author_model, instructions,
                            {**WEB, "unsupported_stack": "", "generator": "generate_fastapi_backend"})
    assert RUST_IDIOMS not in orch._build_system_prompt(instructions)
