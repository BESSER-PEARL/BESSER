"""A web app with designed screens is generated from them, whatever backend words the request has.

The routing answer is stubbed: these pin what the run does with it.
"""
import pytest

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from tests.spec_driven_agent.test_llm_routing import API, WEB, _Client
from tests.spec_driven_agent.test_web_app_tool_app_name import _models

FASTAPI, WEB_APP, DJANGO = "generate_fastapi_backend", "generate_web_app", "generate_django"
REQUEST = "Build a web app for my shelf with a REST API"


def _choose(tmp_path, answer, *, gui=True, **options):
    domain, screens = _models()
    orch = LLMOrchestrator(llm_client=_Client({"unsupported_stack": "", "architecture": "", **answer}),
                           domain_model=domain, gui_model=screens if gui else None, output_dir=str(tmp_path), **options)
    return orch, orch._select_generator(REQUEST)


@pytest.mark.parametrize("answer", [FASTAPI, "NONE", WEB_APP])
def test_designed_screens_are_generated(tmp_path, answer):
    assert _choose(tmp_path, {**WEB, "generator": answer})[1] == WEB_APP


def test_without_screens_the_backend_is_scaffolded(tmp_path):
    assert _choose(tmp_path, {**WEB, "generator": FASTAPI}, gui=False)[1] == FASTAPI


def test_a_backend_target_stays_a_backend(tmp_path):
    assert _choose(tmp_path, {**API, "generator": FASTAPI})[1] == FASTAPI


def test_a_named_django_stays_django(tmp_path):
    assert _choose(tmp_path, {**WEB, "generator": DJANGO})[1] == DJANGO


@pytest.mark.parametrize("answer", [FASTAPI, "NONE"])
def test_a_stack_no_generator_builds_is_written_from_scratch(tmp_path, answer):
    orch, chosen = _choose(tmp_path, {**WEB, "generator": answer, "unsupported_stack": "Vue + Go"})
    assert not chosen and orch._unsupported_stack == "Vue + Go"


@pytest.mark.parametrize("bound", [FASTAPI, None])
def test_an_explicit_choice_of_the_caller_stands(tmp_path, bound):
    _, chosen = _choose(tmp_path, {**WEB, "generator": "NONE"}, target_generator=bound, target_generator_bound=True)
    assert chosen == bound


def test_a_requested_architecture_leaves_the_choice_to_the_answer(tmp_path):
    assert _choose(tmp_path, {**WEB, "generator": FASTAPI, "architecture": "hexagonal"})[1] == FASTAPI


def test_only_a_create_run_is_asked_for_the_architecture(tmp_path):
    orch, _ = _choose(tmp_path, {**WEB, "generator": WEB_APP})
    assert "architecture" in orch.client.calls[0]["tools"][0]["input_schema"]["required"]
    orch._select_generator_structured("a change", [], modify=True)
    assert "architecture" not in orch.client.calls[1]["tools"][0]["input_schema"]["properties"]


def test_the_routing_prompt_says_the_same(tmp_path):
    orch, _ = _choose(tmp_path, {**WEB, "generator": WEB_APP})
    prompt = orch.client.calls[0]["prompt"]
    assert "For a web_app or backend target: 'backend', 'API'" not in prompt
    assert "A web_app target with a domain and a GUI model → generate_web_app" in prompt
