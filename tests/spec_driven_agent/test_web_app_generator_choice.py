"""A web app with designed screens is generated from them, whatever backend words the request has.

The routing answer is stubbed: these pin what the run does with it.
"""
import json
import logging
from types import SimpleNamespace

import pytest

from besser.spec_driven_agent.errors import UnreadableDiagramError
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning.generator_keywords import keyword_generator
from besser.spec_driven_agent.planning.target import Routing
from tests.spec_driven_agent.test_llm_routing import API, NATIVE, WEB, _Client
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


@pytest.mark.parametrize("pattern", ["hexagonal", "MVC"])
def test_a_requested_architecture_leaves_the_choice_to_the_answer(tmp_path, pattern):
    assert _choose(tmp_path, {**WEB, "generator": FASTAPI, "architecture": pattern})[1] == FASTAPI


@pytest.mark.parametrize("filler", ["none", "REST", "client-server", "standard", "no", True])
def test_a_filler_architecture_keeps_the_designed_screens(tmp_path, filler):
    assert _choose(tmp_path, {**WEB, "generator": FASTAPI, "architecture": filler})[1] == WEB_APP


def test_the_architecture_is_chosen_from_a_list(tmp_path):
    orch, _ = _choose(tmp_path, {**WEB, "generator": WEB_APP})
    offered = orch.client.calls[0]["tools"][0]["input_schema"]["properties"]["architecture"]["enum"]
    assert "none" in offered and {"mvc", "hexagonal", "microservices"} <= set(offered)


def test_a_gateway_without_forced_tools_is_told_the_same_choices(tmp_path):
    orch, _ = _choose(tmp_path, {**WEB, "generator": WEB_APP})
    client = orch.client
    client.calls.clear()
    client.chat = lambda system, messages, tools, **_: (
        client.calls.append(messages[0]["content"]) or {"content": [{"type": "text", "text": "no idea"}]})
    orch._select_generator(REQUEST)
    assert "architecture is one of none, mvc" in client.calls[1] and "generator is one of" in client.calls[1]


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


# -- An empty value sent as text names no stack ------------------------------

@pytest.mark.parametrize("empty", ['""', "''", ' "" ', "-", "null", "None", "N/A", "``"])
def test_an_empty_value_sent_as_text_is_empty(empty):
    routing = Routing.from_payload({
        **WEB, "target_description": empty, "generator": FASTAPI, "unsupported_stack": empty,
        "architecture": empty, "reported_entity": empty})
    assert (routing.unsupported_stack, routing.architecture, routing.reported_entity,
            routing.target.description) == ("", "", "", "")


@pytest.mark.parametrize("sent, read", [('"Rust + Axum"', "Rust + Axum"), ("C#", "C#"), (".NET", ".NET"), ("Go", "Go")])
def test_a_named_stack_is_kept(sent, read):
    assert Routing.from_payload({**WEB, "generator": '"NONE"', "unsupported_stack": sent}).unsupported_stack == read
    assert Routing.from_payload({**WEB, "generator": '"NONE"'}).generator == "NONE"


@pytest.mark.parametrize("gui, expected", [(False, FASTAPI), (True, WEB_APP)])
def test_a_quoted_empty_stack_keeps_the_scaffold(tmp_path, gui, expected):
    recorded = {"architecture": '""', "target_kind": "web_app", "target_description": "library management web app",
                "has_user_interface": True, "unsupported_stack": '""', "generator": "generate_fastapi_backend"}
    orch, chosen = _choose(tmp_path, recorded, gui=gui)
    assert chosen == expected and orch._unsupported_stack == ""


def test_an_app_recorded_with_a_quoted_empty_stack_names_none(tmp_path):
    (tmp_path / ".besser_recipe.json").write_text(json.dumps({"target": {"kind": "web_app"}, "routed_stack": '""'}))
    orch, _ = _choose(tmp_path, {**WEB, "generator": FASTAPI}, gui=False)
    orch._seed_generator_files_from_recipe()
    assert orch._unsupported_stack == ""


def test_a_named_stack_wins_over_a_generator_and_the_run_says_so(tmp_path, caplog):
    said = []
    domain, _ = _models()
    orch = LLMOrchestrator(
        llm_client=_Client({**WEB, "generator": FASTAPI, "unsupported_stack": "Go", "architecture": ""}),
        domain_model=domain, output_dir=str(tmp_path), on_phase_details=lambda phase, text: said.append(text))
    with caplog.at_level(logging.WARNING):
        orch._run_phase1(REQUEST)
    assert orch._generator_used is None
    assert "generate_fastapi_backend picked for a Go request" in caplog.text
    assert said == ["No BESSER generator builds a Go project: it is written from scratch"]


# -- An agent is one part of a web app ----------------------------------------

BAF = "generate_baf"


def _agent():
    return SimpleNamespace(name="Helper", intents=[])


def _choose_with_agent(tmp_path, answer, **options):
    return _choose(tmp_path, answer, agent_model=_agent(), **options)[1]


@pytest.mark.parametrize("gui, expected", [(True, WEB_APP), (False, FASTAPI)])
def test_a_web_app_with_a_chatbot_is_not_only_the_chatbot(tmp_path, gui, expected):
    assert _choose_with_agent(tmp_path, {**WEB, "generator": BAF}, gui=gui) == expected


def test_a_requested_chatbot_stays_one(tmp_path):
    bot = {**NATIVE, "target_description": "chatbot", "generator": BAF}
    assert _choose_with_agent(tmp_path, bot) == BAF
    # The user built the project around the agent.
    assert _choose_with_agent(tmp_path, {**WEB, "generator": BAF}, primary_kind="agent") == BAF


@pytest.mark.parametrize("gui, request_text, expected", [
    (True, "a web shop with a chatbot", None), (True, "generate the BAF agent", BAF), (False, "a chatbot", BAF)])
def test_the_keywords_follow_the_same_rule(tmp_path, gui, request_text, expected):
    orch, _ = _choose(tmp_path, {**WEB, "generator": WEB_APP}, gui=gui, agent_model=_agent())
    assert keyword_generator(orch, request_text) == expected


def test_with_the_provider_down_a_shop_with_a_chatbot_is_a_web_app(tmp_path):
    domain, screens = _models()
    orch = LLMOrchestrator(llm_client=_Client({}, fail_first=99), domain_model=domain, gui_model=screens,
                           agent_model=_agent(), output_dir=str(tmp_path))
    assert orch._select_generator("a web shop with a chatbot") == WEB_APP


# -- A GUI that cannot be read ------------------------------------------------

GUI_LOSS = {"diagram_id": "g1", "diagram_type": "GUINoCodeDiagram", "diagnostic": "processor_failed: TypeError"}


@pytest.mark.parametrize("loss, named", [({**GUI_LOSS, "pages": "Home, Contact"}, "Home, Contact"), (GUI_LOSS, "g1")])
def test_a_web_app_whose_screens_cannot_be_read_stops_after_the_routing_call(tmp_path, loss, named):
    domain, _ = _models()
    client = _Client({**WEB, "generator": FASTAPI, "unsupported_stack": "", "architecture": ""})
    orch = LLMOrchestrator(llm_client=client, domain_model=domain, output_dir=str(tmp_path),
                           assembly_issues=[loss], enable_tracing=False, enable_checkpointing=False)
    with pytest.raises(UnreadableDiagramError, match=named):
        orch.run(REQUEST)
    assert len(client.calls) == 1 and not list(tmp_path.iterdir())


@pytest.mark.parametrize("answer, loss, chosen", [
    ({**API, "generator": FASTAPI}, GUI_LOSS, FASTAPI),
    ({**NATIVE, "generator": "NONE"}, GUI_LOSS, None),
    # The GUI was not read for want of a class model, as in an agent project with an untouched GUI.
    ({**WEB, "generator": FASTAPI}, {**GUI_LOSS, "diagnostic": "missing_domain_model"}, FASTAPI),
    ({**WEB, "generator": FASTAPI}, {**GUI_LOSS, "diagram_type": "StateMachineDiagram"}, FASTAPI),
])
def test_other_software_and_other_losses_do_not_stop_the_run(tmp_path, answer, loss, chosen):
    assert _choose(tmp_path, answer, gui=False, assembly_issues=[loss])[1] == chosen
