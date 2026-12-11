"""On a small served window customization's prompt recaps its inventory and endpoint sections.

Evidence: the two check runs of 2026-12-09 on qwen4 (then a 60,000 row) traced a Phase 2
prefix of 23,716 and 18,960 tokens (``prompt_prefix``): inventory 11,421 and 10,849
characters, endpoint section 14,658 and 11,640, ``recap_model`` false. With the reply
reserve that left an 18-24k history, and 52 campaign runs compacted 232 times. A window
that keeps a large history beside the whole prefix (128k and up) gets the prompt unchanged.
"""
from __future__ import annotations

import json
from unittest import mock

import pytest

from besser.spec_driven_agent.agent import prompt_builder
from besser.spec_driven_agent.agent.prompt_builder import build_endpoint_manifest, prompt_sections
from besser.spec_driven_agent.state.tracing import TRACE_FILENAME
from tests.spec_driven_agent import prompt_budget
from tests.spec_driven_agent.scripts.benchmark_shelf import offline_context
from tests.spec_driven_agent.shelf_app import generate_backend


def _request(tmp_path, fixture, model_id: str, tracing: bool = False, name: str = "ws") -> str:
    workspace = tmp_path / name
    workspace.mkdir()
    with offline_context(), mock.patch.object(prompt_budget._CaptureClient, "model", model_id):
        system, _ = prompt_budget.phase2_request(fixture, workspace, tracing=tracing)
    return system


def test_a_60k_window_recaps_inventory_and_routes_and_still_names_every_entity(tmp_path):
    fixture = prompt_budget.conference_fixture()
    system = _request(tmp_path, fixture, "qwen3-coder:30b", tracing=True)
    sections = prompt_sections(system)

    # Whole: 39,614 characters, inventory 6,110 and endpoint section 17,316.
    assert len(system) < 25_000
    assert len(sections["inventory"]) + len(sections["endpoint_manifest"]) < 5_000
    assert prompt_builder.INVENTORY_RECAP_NOTE in system and prompt_builder.ENDPOINT_RECAP_NOTE in system
    for cls in fixture.domain_model.get_classes():
        assert cls.name in sections["inventory"], cls.name
        assert f"  {cls.name.lower()}: " in sections["endpoint_manifest"], cls.name
    # The model, the request, the checklist and the requirements stay whole.
    for task in prompt_budget.GAP_TASKS:
        assert task in system
    for item in prompt_budget.REQUIREMENTS:
        assert item["text"] in system

    records = [json.loads(line) for line in (tmp_path / "ws" / TRACE_FILENAME).read_text().splitlines()]
    event, = [r["payload"] for r in records if r["event"] == "prompt_prefix"]
    assert event["recap_sections"] is True and event["recap_model"] is False


@pytest.mark.parametrize("fixture", ["conference", "shelf_client"])
@pytest.mark.parametrize("model_id", ["gpt-4o", "claude-haiku-4-5", "claude-sonnet-5"])  # 128k, 200k, 1M
def test_a_window_of_128k_and_up_gets_the_prompt_unchanged(tmp_path, fixture, model_id):
    build = prompt_budget.FIXTURES[fixture]
    unknown = _request(tmp_path, build(), "prompt-budget-stub", name="unknown")
    known = _request(tmp_path, build(), model_id, name="known")
    assert known == unknown
    assert "recapped" not in known


def test_the_inventory_recap_keeps_named_files_and_every_appended_note():
    inventory = "\n".join([
        "Generator `generate_web_app` produced 4 files:",
        "  - backend/main_api.py (12,840 bytes): root@250, health@260",
        "  - backend/routers/book.py (9,000 bytes): get_all_book@17, create_book@98",
        "  - backend/routers/author.py (8,000 bytes): get_all_author@17",
        "  - frontend/src/pages/Home.tsx (2,000 bytes): Home@5",
        "  ... and 3 more files",
        "",
        "Entities with full CRUD: Author, Book",
        "",
        "## Model change since the last run",
        "Book gained isbn.",
    ])
    recapped = prompt_builder.recap_inventory(inventory, "Validate the ISBN in backend/routers/book.py and on Home.tsx")
    assert "  - backend/routers/book.py (9,000 bytes): get_all_book@17, create_book@98" in recapped
    assert "  - frontend/src/pages/Home.tsx (2,000 bytes): Home@5" in recapped
    assert "  - backend/routers/ (1 file): author.py" in recapped
    assert "  - backend/ (1 file): main_api.py" in recapped and "root@250" not in recapped
    for kept in ("  ... and 3 more files", "Entities with full CRUD: Author, Book",
                 "## Model change since the last run", "Book gained isbn."):
        assert kept in recapped
    # A name inside a longer one is not a mention.
    assert "main_api.py (12,840" not in prompt_builder.recap_inventory(inventory, "update domain_api.py")


def test_the_route_recap_counts_every_route_and_is_never_longer(tmp_path):
    from tests.spec_driven_agent.shelf_app import shelf_model

    generate_backend(tmp_path, shelf_model(author=True))
    whole = build_endpoint_manifest(str(tmp_path))
    recapped = build_endpoint_manifest(str(tmp_path), recap=True)
    assert len(recapped) <= len(whole)
    # Route lines read "  GET, PUT, DELETE     /book/{book_id}/".
    routes = sum(len(line.split("/", 1)[0].split(",")) for line in whole.splitlines()
                 if line.startswith("  ") and line.split()[0].rstrip(",") in ("GET", "POST", "PUT", "PATCH", "DELETE"))
    counted = sum(int(line.rsplit(": ", 1)[1].split()[0]) for line in recapped.splitlines()
                  if line.startswith("  ") and line.rstrip().endswith(("route", "routes")))
    assert counted == routes


def test_an_operator_compaction_cap_does_not_recap_a_large_window(tmp_path, monkeypatch):
    """BESSER_LLM_COMPACT_THRESHOLD lowers every known window's compaction limit (a cost
    policy). At 30,000 it put gpt-4o under the trigger and recapped its prompt."""
    from besser.spec_driven_agent.agent import compaction

    monkeypatch.setattr(compaction, "_OPERATOR_CAP", 30_000)
    build = prompt_budget.FIXTURES["conference"]
    assert (_request(tmp_path, build(), "gpt-4o", name="capped")
            == _request(tmp_path, build(), "prompt-budget-stub", name="unknown"))


def test_qwen4_at_its_100k_row_gets_the_whole_prompt(tmp_path):
    """At 100,000 the history beside the conference prefix is ~65k, past the 40,000 at
    which the sections are recapped: the prompt is the one an unknown window gets."""
    build = prompt_budget.FIXTURES["conference"]
    assert (_request(tmp_path, build(), "qwen4:35b-a3b", name="qwen4")
            == _request(tmp_path, build(), "prompt-budget-stub", name="unknown"))
