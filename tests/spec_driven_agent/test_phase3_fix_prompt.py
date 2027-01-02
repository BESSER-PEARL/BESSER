"""What one Phase 3 fix round sends, and what it no longer repeats.

Measured on a 10-class model, a round's first message was 6.8k tokens: the
domain model as plain ``json.dumps``, the whole model's mutation manifest for
a single syntax error, and every blocker pasted verbatim.
"""
from __future__ import annotations

import json
import os
from unittest.mock import patch

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.spec_driven_agent.model_serializer import serialize_domain_model, to_prompt_json
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator, ValidationIssue
from tests.spec_driven_agent.run_transport import plain
from tests.spec_driven_agent.scripted_rig import ScriptedAgent, run_scripted
from tests.spec_driven_agent.test_requirement_partial_counterexample import counterexample

SYNTAX = ValidationIssue("blocker", "Syntax error in app/main.py line 1: invalid syntax")


class _Usage:
    estimated_cost = 0.0


class _Block:
    def __init__(self, block_type, **kwargs):
        self.type = block_type
        for key, value in kwargs.items():
            setattr(self, key, value)


class _RecordingClient:
    """Records each request; ends every attempt with prose."""
    model = "mock-model"

    def __init__(self):
        self.usage = _Usage()
        self.calls: list[dict] = []

    def chat(self, system, messages, tools, force_tool=None, model_override=None):
        self.calls.append({"system": system, "messages": list(messages)})
        return {"stop_reason": "end_turn", "content": [_Block("text", text="done")]}


def _build(tmp_path, domain_model=None) -> tuple[LLMOrchestrator, _RecordingClient]:
    os.makedirs(tmp_path / "app", exist_ok=True)
    (tmp_path / "app" / "main.py").write_text("x = 1\n", encoding="utf-8")
    client = _RecordingClient()
    orch = LLMOrchestrator(
        llm_client=client,
        domain_model=domain_model or DomainModel(
            name="Shop", types={Class(name="Café", attributes={Property(name="größe", type=StringType)})}),
        output_dir=str(tmp_path),
        max_cost_usd=10.0,
        enable_tracing=False,
        enable_checkpointing=False,
    )
    return orch, client


def _first_message(call: dict) -> str:
    content = call["messages"][0]["content"]
    return content if isinstance(content, str) else content[0]["text"]


def _whole_prompt(call: dict) -> str:
    return call["system"] + "\n" + _first_message(call)


def test_the_run_constant_sections_are_a_byte_identical_system_prompt(tmp_path):
    """Anthropic caches on block boundaries and OpenAI-compatible providers on
    the byte prefix: the request, model and ledger must not share a block with
    the per-round inventory and blockers, or every round re-writes them."""
    orch, client = _build(tmp_path)
    orch._instructions = "Every Café needs a größe."
    orch._phase2_inspection_handoff = "Phase 2 inspected app/main.py."
    orch._requirements = [{"id": 1, "kind": "rule", "text": "A Café without a größe is rejected."}]

    orch._invoke_phase3_fix_loop([SYNTAX], is_first_attempt=True)
    (tmp_path / "app" / "extra.py").write_text("y = 2\n", encoding="utf-8")
    later = ValidationIssue("blocker", "undefined name: app/extra.py line 1: name 'z' is not defined")
    orch._invoke_phase3_fix_loop([later], is_first_attempt=False)

    first, second = client.calls[0], client.calls[-1]
    assert first["system"] == second["system"]
    for constant in ("Every Café needs a größe.", "Phase 2 inspected app/main.py.",
                     "R1. A Café without a größe is rejected.", "Domain model and conversion losses"):
        assert constant in first["system"]
        assert constant not in _first_message(first)
    assert SYNTAX.message in _first_message(first) and "app/extra.py" in _first_message(second)
    assert "app/extra.py" not in second["system"] and later.message not in second["system"]


def test_the_domain_model_is_embedded_as_compact_readable_json(tmp_path):
    orch, client = _build(tmp_path)
    orch._invoke_phase3_fix_loop([SYNTAX], is_first_attempt=True)

    prompt = _whole_prompt(client.calls[0])
    assert to_prompt_json(serialize_domain_model(orch.domain_model)) in prompt
    assert "Café" in prompt and "größe" in prompt and "\\u00e9" not in prompt


def test_the_blocker_list_is_capped_with_an_honest_remainder(tmp_path):
    from besser.spec_driven_agent.pipeline.phase3_repair import _FIX_PROMPT_MAX_BLOCKERS

    orch, client = _build(tmp_path)
    startup = ValidationIssue("blocker", "missing module: app/main.py line 1: imports 'app.db', which does not exist")
    cascade = [ValidationIssue("blocker", f"tsc [frontend]: src/P{n}.tsx(1,1): error TS2304: Cannot find name 'api'")
               for n in range(100)]
    judged = [ValidationIssue("blocker", f"requirement: R{n} — rule {n} is not implemented") for n in range(5)]
    orch._invoke_phase3_fix_loop(judged + cascade + [startup], is_first_attempt=True)

    message = _first_message(client.calls[0])
    bullets = [line for line in message.splitlines() if line.startswith("- ")]
    assert len(bullets) == _FIX_PROMPT_MAX_BLOCKERS + 1
    assert bullets[0] == f"- {startup.message}", "the cap keeps the repair priority order"
    rest = 106 - _FIX_PROMPT_MAX_BLOCKERS
    assert bullets[-1].startswith(f"- (+{rest} more blockers of these kinds: tsc [frontend] x")
    assert bullets[-1].endswith(", requirement x5; the next validation lists them again)")


@pytest.mark.parametrize("blockers, behavioural", [
    ([SYNTAX], False),
    ([SYNTAX, ValidationIssue("blocker", "tsc [frontend]: src/App.tsx(3,5): error TS2304: Cannot find name 'x'"),
      ValidationIssue("blocker", "ruff: app/main.py:1:1: F821 Undefined name `db`")], False),
    ([SYNTAX, ValidationIssue("blocker", "create contract: app: POST /x/ failed (500)")], True),
    ([ValidationIssue("blocker", "requirement: R1 — A rule is not implemented")], True),
    ([ValidationIssue("blocker", "some future check: a new kind of finding")], True),
])
def test_behaviour_sections_are_sent_only_for_behavioural_blockers(tmp_path, blockers, behavioural):
    orch, client = _build(tmp_path)
    manifest = "Relationship mutation coverage: reverse create, update and unlink paths"
    with patch("besser.spec_driven_agent.pipeline.phase3_repair.build_mutation_manifest",
               return_value=manifest):
        orch._invoke_phase3_fix_loop(blockers, is_first_attempt=True)

    message = _first_message(client.calls[0])
    assert "Current files and symbols" in message
    assert ("## Actual action handlers" in message) is behavioural
    assert (manifest in message) is behavioural


# A partial blocks only with a counterexample that shows the gap (test_requirement_partial_counterexample).
BOOKING_CASE = counterexample("POST /bookings/", "answers 500 Internal Server Error and stores no booking",
                              "answers 201 and stores the booking")


def test_a_requirement_text_is_quoted_once_and_blockers_cite_its_id(tmp_path):
    """Run t14: one rule's 875-char text was pasted 3x per prompt (ledger,
    ``requirement:`` blocker, checklist blocker)."""
    from besser.spec_driven_agent.planning import requirements_ledger
    from besser.spec_driven_agent.validation.issues import _classify_issue

    orch, client = _build(tmp_path)
    long_text = ("Recover model constraint 'positivePages' rejected during conversion. "
                 "Original OCL: context Book inv positivePages: self.pages > 0. " * 4).strip()
    orch._requirements = [{"id": 1, "kind": "rule", "text": long_text},
                          {"id": 2, "kind": "rule", "text": "Guests can book."}]
    verdicts = [{"id": 1, "text": long_text, "kind": "rule", "status": "missing", "note": "no check found"},
                {"id": 2, "text": "Guests can book.", "kind": "rule", "status": "partial", "note": "", **BOOKING_CASE}]
    orch.executor.set_tasks([{"text": long_text, "verify": lambda: False}])
    blockers = [_classify_issue(m) for m in
                requirements_ledger.ledger_issues(verdicts) + orch._collect_task_issues()]
    assert len(blockers) == 3 and all(b.severity == "blocker" for b in blockers)

    orch._invoke_phase3_fix_loop(blockers, is_first_attempt=True)

    call = client.calls[0]
    assert _whole_prompt(call).count(long_text) == 1
    assert f"R1. {long_text}" in call["system"]
    message = _first_message(call)
    assert "- requirement: R1 is not implemented (no check found)" in message
    assert "is not done: R1 (text in the requirements ledger)." in message
    assert ("- requirement partial: R2 — counterexample: POST /bookings/: answers 500 Internal Server Error "
            "and stores no booking; inspect") in message


def test_a_partial_without_a_counterexample_is_not_sent_to_the_fix_prompt():
    """The mirror of R2 above: not confirmed, so never a blocker the fix loop is given."""
    from besser.spec_driven_agent.planning import requirements_ledger
    from besser.spec_driven_agent.validation.issues import _classify_issue

    issue, = requirements_ledger.ledger_issues(
        [{"id": 2, "text": "Guests can book.", "kind": "rule", "status": "partial", "note": ""}])
    assert issue.startswith("requirement unverified: R2") and _classify_issue(issue).severity == "warning"


def test_a_long_blocker_is_cut_with_a_marker_keeping_its_tail(tmp_path):
    from besser.spec_driven_agent.pipeline.phase3_repair import _FIX_PROMPT_BLOCKER_CHARS

    orch, client = _build(tmp_path)
    traceback = ("application startup: app: Traceback (most recent call last):\n"
                 + "  File \"lib.py\", line 1, in f\n" * 120
                 + "NameError: name 'Base' is not defined. Fix site: app/main.py line 1")
    orch._invoke_phase3_fix_loop([ValidationIssue("blocker", traceback)], is_first_attempt=True)

    message = _first_message(client.calls[0])
    start = message.index("- application startup:")
    bullet = message[start:message.index("NameError", start) + 200].split("\n\n")[0]
    assert "chars cut ...]" in bullet
    assert bullet.endswith("NameError: name 'Base' is not defined. Fix site: app/main.py line 1")
    assert len(bullet) < _FIX_PROMPT_BLOCKER_CHARS + 60
    assert "app/main.py (read_id " in message, "the file shown still comes from the full message"


def test_validate_app_cuts_each_finding_as_the_fix_prompt_does(tmp_path, monkeypatch):
    """One api scenario report ran to 2,500 chars, forty of them to the model."""
    from besser.spec_driven_agent.pipeline.phase3_repair import _FIX_PROMPT_BLOCKER_CHARS

    orch, _ = _build(tmp_path)
    report = "api scenario: s failed: " + "x" * 2_500 + " resubmit with correction_reason."
    monkeypatch.setattr(orch, "_collect_execution_issues", lambda: [report] * 45)

    result = orch._validate_app()

    assert len(result["issues"]) == 40 and result["remaining_issue_count"] == 5
    assert all(len(m) < _FIX_PROMPT_BLOCKER_CHARS + 40 for m in result["issues"])
    assert "chars cut ...]" in result["issues"][0]
    assert result["issues"][0].endswith("resubmit with correction_reason.")


def test_a_requirement_blocker_shows_the_files_its_verdict_holds_and_leaves_the_edits_open(tmp_path):
    """The judge cited one file and asked to read another: the attempt gets both sources instead
    of searching for them. They are where the judge looked, not always where the repair goes,
    so they do not narrow the files the attempt may edit."""
    from besser.spec_driven_agent.planning import requirements_ledger
    from besser.spec_driven_agent.validation.issues import _classify_issue

    orch, client = _build(tmp_path)
    for rel, text in {"backend/schemas.py": "class BookingCreate:\n    MARK_SCHEMA = 1\n",
                      "backend/routers/booking.py": "def create():\n    MARK_ROUTE = 1\n",
                      "backend/other.py": "MARK_OTHER = 1\n"}.items():
        os.makedirs(os.path.dirname(tmp_path / rel), exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    orch._requirements = [{"id": 2, "kind": "rule", "text": "Guests can book."}]
    orch._requirement_verdicts = [
        {"id": 2, "text": "Guests can book.", "kind": "rule", "status": "partial", "note": "",
         "evidence": [{"path": "backend/schemas.py", "line": "class BookingCreate:"}],
         "inspection_paths": ["routers/booking.py", "backend/gone.py"], **BOOKING_CASE}]
    blockers = [_classify_issue(m) for m in requirements_ledger.ledger_issues(orch._requirement_verdicts)]
    assert [b.severity for b in blockers] == ["blocker"]
    scopes = []

    with patch.object(orch.executor, "set_edit_scope", side_effect=scopes.append):
        orch._invoke_phase3_fix_loop(blockers, is_first_attempt=True)

    message = _first_message(client.calls[0])
    assert "MARK_SCHEMA" in message and "MARK_ROUTE" in message
    assert "MARK_OTHER" not in message
    assert scopes[0] is None


def test_a_blocker_that_names_its_file_is_not_given_the_files_of_other_verdicts(tmp_path):
    """Only a requirement blocker brings its verdict's files."""
    orch, client = _build(tmp_path)
    (tmp_path / "app" / "other.py").write_text("MARK_OTHER = 1\n", encoding="utf-8")
    orch._requirement_verdicts = [{"id": 2, "text": "Guests can book.", "kind": "rule", "status": "done",
                                   "evidence": [{"path": "app/other.py", "line": "MARK_OTHER = 1"}]}]

    orch._invoke_phase3_fix_loop([SYNTAX], is_first_attempt=True)

    assert "MARK_OTHER" not in _first_message(client.calls[0])


# ---------------------------------------------------------------- the main loop's prompt and tools, from the cache

def test_a_repair_opens_with_the_main_loops_tools_and_system_prompt_byte_for_byte(tmp_path):
    """The provider reads tools, then the system prompt, from its cache only while every byte is the same."""
    router = "backend/routers/stats.py"
    agent = ScriptedAgent(
        str(tmp_path), [("write_file", {"path": router, "content": "def pages():\n    return total\n"})],
        ["Add a stats endpoint that reads the tables of backend/sql_alchemy.py"],
        phase3_calls=[
            ("modify_file", {"path": "README.md", "old_text": "#", "new_text": "##", "replace_all": True}),
            ("modify_file", {"path": router, "old_text": "return total", "new_text": "return 0"})])
    (tmp_path / "README.md").write_text("# Shelf\n", encoding="utf-8")
    orch = run_scripted(tmp_path, agent, max_turns=12)

    loop = [request.kwargs for request in agent.transport.requests
            if "task_list" in [tool["name"] for tool in request.kwargs.get("tools") or []]]
    opening = len(agent.sent["phase2"])
    main, repair = loop[opening - 1], loop[opening]
    assert json.dumps(plain(repair["tools"])) == json.dumps(plain(main["tools"]))
    assert json.dumps(plain(repair["system"])) == json.dumps(plain(main["system"]))

    message = json.dumps(plain(repair["messages"][0]), ensure_ascii=False)
    assert "Act only on the blockers and findings listed in this message" in message
    assert "undefined name 'total'" in message
    assert f"  - {router} (" in message, "a file written since is listed"
    assert "  - backend/sql_alchemy.py (" in json.dumps(plain(repair["system"])), "a task names the file"
    assert "  - backend/sql_alchemy.py (" not in message, "an unchanged file is in the system prompt's list"
    # The prompt lists the other files by name only: their size and symbols are in the message.
    assert "  - backend/main_api.py (" not in json.dumps(plain(repair["system"]))
    assert "  - backend/main_api.py (" in message
    # The limit on files holds as before.
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == "# Shelf\n"
    refused = json.dumps(plain(loop[opening + 1]["messages"]))
    assert "README.md is outside this fix attempt" in refused
    assert "return 0" in (tmp_path / router).read_text(encoding="utf-8"), orch._phase3_exit_reason


def test_a_repair_is_told_which_listed_files_the_main_loop_deleted(tmp_path):
    """The shared system prompt still lists them by name."""
    gone, broken = "backend/routers/book.py", "backend/routers/stats.py"
    agent = ScriptedAgent(
        str(tmp_path), [("delete_file", {"path": gone}),
                        ("write_file", {"path": broken, "content": "def pages():\n    return total\n"})],
        ["Add a stats endpoint"],
        phase3_calls=[("modify_file", {"path": broken, "old_text": "return total", "new_text": "return 0"})])
    run_scripted(tmp_path, agent, max_turns=12)

    repair = next(request.kwargs for request in agent.transport.requests
                  if "this is a repair" in json.dumps(plain(request.kwargs["messages"][0])))
    assert not (tmp_path / gone).exists()
    listed = [line for line in "".join(block["text"] for block in plain(repair["system"])).splitlines()
              if line.startswith("  - backend/routers/ (")]
    assert len(listed) == 1 and "book.py" in listed[0], "the prompt is the main loop's"
    content = plain(repair["messages"][0])["content"]
    message = content if isinstance(content, str) else content[0]["text"]
    section = message.split("## Deleted since the system prompt was written", 1)[1].split("\n\n", 1)[0]
    assert section.splitlines()[1:] == [f"  - {gone}"]


class _CachingUsage(_Usage):
    pricing = {"input": 2.0, "output": 10.0, "cache_write": 2.5, "cache_read": 0.1}


def _after_main_loop(tmp_path, system="MAIN PROMPT"):
    orch, client = _build(tmp_path)
    client.usage = _CachingUsage()
    orch._instructions = "Every Café needs a größe.\nGuests can book."
    orch._requirements = [{"id": 1, "kind": "rule", "text": "A Café without a größe is rejected."}]
    orch._main_loop_prefix = (client.model, system, list(orch.tools))
    return orch, client


def test_what_the_main_loops_prompt_does_not_hold_goes_in_the_repairs_message(tmp_path):
    orch, client = _after_main_loop(tmp_path, "MAIN PROMPT\nEvery Café needs a größe.\nGuests can book.")
    orch._invoke_phase3_fix_loop([SYNTAX], is_first_attempt=True)

    call = client.calls[0]
    assert call["system"].startswith("MAIN PROMPT")
    assert "Guests can book." not in _first_message(call)
    assert "R1. A Café without a größe is rejected." in _first_message(call)
    assert "## Domain model and conversion losses" in _first_message(call)


def test_a_deleted_file_is_named_in_the_shortened_message_too(tmp_path, monkeypatch):
    """That one leaves the file list out, while the system prompt still lists the file. A file that only
    dropped out of a list (``build_inventory`` caps it) is not called deleted."""
    orch, _client = _after_main_loop(tmp_path)
    orch._inventory = "  - app/größe (alt).py (1,234 bytes): load@1\n  - app/main.py (3 bytes)\n  - a note"
    briefs = []
    monkeypatch.setattr(orch, "_maybe_compact",
                        lambda messages, *, brief, **_: briefs.append(brief) or messages)
    monkeypatch.setattr("besser.spec_driven_agent.pipeline.phase3_repair.build_inventory", lambda *_: "")
    orch._invoke_phase3_fix_loop([SYNTAX], is_first_attempt=True)

    section = briefs[0].split("## Deleted since the system prompt was written", 1)[1].split("\n\n", 1)[0]
    assert section.splitlines()[1:] == ["  - app/größe (alt).py"]


def test_files_the_main_loops_prompt_lists_by_name_only_keep_their_line_in_the_message(tmp_path):
    """That prompt lists directories, so an unchanged file's size and symbols are not in it."""
    from besser.spec_driven_agent.agent.prompt_builder import build_inventory, recap_inventory

    orch, client = _build(tmp_path)
    for number in range(40):   # enough that the list of names is the shorter one
        (tmp_path / "app" / f"part_{number}.py").write_text(f"def load_part_{number}():\n    return 1\n", encoding="utf-8")
    inventory = build_inventory(str(tmp_path), orch.domain_model, None)
    assert len(recap_inventory(inventory, "")) < len(inventory)
    for system, sent in ((inventory, False), (recap_inventory(inventory, ""), True)):
        orch, client = _after_main_loop(tmp_path, system)
        orch._inventory = inventory
        orch._invoke_phase3_fix_loop([SYNTAX], is_first_attempt=True)
        assert ("  - app/main.py (" in _first_message(client.calls[0])) is sent
        assert "## Deleted since" not in _first_message(client.calls[0])


@pytest.mark.parametrize("change", ["resumed", "model", "tools", "no cheaper cache", "small window"])
def test_a_repair_the_cache_cannot_serve_keeps_its_own_shorter_prompt(tmp_path, monkeypatch, change):
    from besser.spec_driven_agent.pipeline import phase3_repair

    orch, client = _after_main_loop(tmp_path)
    if change == "resumed":
        orch._main_loop_prefix = None
    elif change == "model":
        client.model = "fallback-model"
    elif change == "tools":
        orch.tools = orch.tools[1:]
    elif change == "no cheaper cache":
        client.usage.pricing = {**_CachingUsage.pricing, "cache_read": 2.0}
    else:
        monkeypatch.setattr(phase3_repair, "served_window", lambda model: 4_000)
    orch._invoke_phase3_fix_loop([SYNTAX], is_first_attempt=True)

    assert client.calls[0]["system"].startswith("You are fixing validation errors")
    assert "## Current files and symbols" in _first_message(client.calls[0])
