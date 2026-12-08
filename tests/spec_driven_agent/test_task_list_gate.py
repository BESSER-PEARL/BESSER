"""Tests for the task_list tool and the end_turn checklist gate.

"Done" means the checklist is closed, not "the model said done": Phase 2
seeds the gap-analysis tasks into the executor's checklist, the LLM
manages them through the ``task_list`` tool, and the end_turn gate sends
the model back to open items (bounded by ``_MAX_TASK_NUDGES``).
"""

import json

from besser.BUML.metamodel.structural import (
    Class,
    DomainModel,
    PrimitiveDataType,
    Property,
)
import besser.spec_driven_agent.pipeline.orchestrator as orchestrator_module
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning.target import WEB_APP, Target
from besser.spec_driven_agent.agent.tool_executor import _ADD_TO_LISTED_NOTE, ToolExecutor
from besser.spec_driven_agent.validation.user_wording import user_sentence


class _Block:
    def __init__(self, block_type, **kwargs):
        self.type = block_type
        for k, v in kwargs.items():
            setattr(self, k, v)


class _Usage:
    def __init__(self):
        self.estimated_cost = 0.0

    def summary(self) -> dict:
        return {"api_calls": 1, "cost_usd": 0.0}


class _ScriptedClient:
    def __init__(self, responses):
        self.model = "test-model"
        self.usage = _Usage()
        self.max_tokens = 4096
        self._responses = list(responses)
        self.chat_calls = 0

    def chat(self, system=None, messages=None, tools=None, **kwargs):
        self.chat_calls += 1
        if self._responses:
            return self._responses.pop(0)
        return {"stop_reason": "end_turn", "content": [_Block("text", text="done")]}


def _end_turn():
    return {"stop_reason": "end_turn", "content": [_Block("text", text="done")]}


def _tool_use(name, tool_id, tool_input):
    return {
        "stop_reason": "tool_use",
        "content": [_Block("tool_use", name=name, id=tool_id, input=tool_input)],
    }


def _make_domain() -> DomainModel:
    string_type = PrimitiveDataType("str")
    book = Class(name="Book")
    book.attributes = {Property(name="title", type=string_type, is_id=True)}
    return DomainModel(name="Library", types={book})


def _make_orch(tmp_path, client) -> LLMOrchestrator:
    return LLMOrchestrator(
        llm_client=client,
        domain_model=_make_domain(),
        output_dir=str(tmp_path),
        enable_tracing=False,
        enable_checkpointing=False,
        enable_toolchain_validation=False,
    )


# ----------------------------------------------------------------------
# Executor checklist CRUD
# ----------------------------------------------------------------------


def test_task_list_tool_crud(tmp_path):
    executor = ToolExecutor(workspace=str(tmp_path))
    executor.set_tasks(["Add auth", "Style the pages", "  "])  # blank dropped

    listing = json.loads(executor.execute("task_list", {"action": "list"}))
    assert listing["open"] == 2
    assert listing["tasks"][0] == {"id": 1, "text": "Add auth", "status": "open"}

    done = json.loads(executor.execute("task_list", {"action": "done", "id": 1}))
    assert done["open_remaining"] == 1
    assert done["open_items"] == [{"id": 2, "label": "Style the pages"}]

    added = json.loads(executor.execute("task_list", {"action": "add", "text": "Wire delete"}))
    assert added == {"status": "added", "id": 3, "open": 2, "note": _ADD_TO_LISTED_NOTE}

    bad = json.loads(executor.execute("task_list", {"action": "done", "id": 99}))
    assert "No task with id 99" in bad["error"]
    assert [t["id"] for t in executor.open_tasks()] == [2, 3]


def test_task_snapshot_restore_preserves_done_state_and_verifier(tmp_path):
    executor = ToolExecutor(workspace=str(tmp_path))
    executor.set_tasks([
        {"text": "Build frontend", "verify": lambda: True},
        "Write README",
    ])
    json.loads(executor.execute("task_list", {"action": "done", "id": 2}))
    snapshot = executor.task_snapshot()

    restored = ToolExecutor(workspace=str(tmp_path))
    verifier = lambda: False
    restored.restore_tasks(
        snapshot,
        verification_tasks=[{"text": "Build frontend", "verify": verifier}],
    )

    assert restored.task_snapshot() == snapshot
    assert restored._tasks[0]["verify"] is verifier
    assert [t["text"] for t in restored.open_tasks()] == ["Build frontend"]

# ----------------------------------------------------------------------
# end_turn gate
# ----------------------------------------------------------------------


def test_end_turn_with_open_tasks_is_nudged_then_released(tmp_path, monkeypatch):
    """A model that end_turns past open items gets 2 nudges, then Phase 2 hands
    off to validation anyway (bounded — no budget loop), never as completed."""
    monkeypatch.setattr(
        orchestrator_module, "analyze_gaps_via_llm",
        lambda **kwargs: ["Add auth", "Style the pages"],
    )
    client = _ScriptedClient([_end_turn(), _end_turn(), _end_turn()])
    orch = _make_orch(tmp_path, client)

    orch._run_phase2("build it", extra_issues=[])

    assert client.chat_calls == 3  # initial end_turn + 2 nudged retries
    assert orch._end_turn_task_nudges == 2
    assert orch._phase2_stop_reason == "validation_required"
    assert orch._phase2_exited_cleanly is False


class _RecordingClient(_ScriptedClient):
    def __init__(self, responses):
        super().__init__(responses)
        self.sent = []

    def chat(self, system=None, messages=None, tools=None, **kwargs):
        self.sent.append(list(messages or []))
        return super().chat(system=system, messages=messages, tools=tools, **kwargs)


def test_empty_end_turn_reply_is_not_replayed_in_the_nudge(tmp_path, monkeypatch):
    """An empty end_turn reply must not go back as an assistant turn: OpenAI
    rejects null content without tool calls (400), ending Phase 2 with
    api_error instead of nudging (issue #739)."""
    monkeypatch.setattr(
        orchestrator_module, "analyze_gaps_via_llm",
        lambda **kwargs: ["Add auth", "Style the pages"],
    )
    client = _RecordingClient([{"stop_reason": "end_turn", "content": []}])
    orch = _make_orch(tmp_path, client)

    orch._run_phase2("build it", extra_issues=[])

    assert orch._end_turn_task_nudges >= 1
    nudge_request = client.sent[1]
    assert not [m for m in nudge_request if m["role"] == "assistant" and not m["content"]]
    assert "still OPEN" in nudge_request[-1]["content"][0]["text"]


def test_end_turn_with_closed_checklist_finishes_immediately(tmp_path, monkeypatch):
    """Marking every item done releases the gate with zero nudges."""
    monkeypatch.setattr(
        orchestrator_module, "analyze_gaps_via_llm",
        lambda **kwargs: ["Add auth", "Style the pages"],
    )
    client = _ScriptedClient([
        _tool_use("write_file", "w1", {"path": "auth.py", "content": "enabled = True\n"}),
        _tool_use("write_file", "w2", {"path": "style.css", "content": "body { color: black; }\n"}),
        _tool_use("task_list", "t1", {"action": "done", "id": 1}),
        _tool_use("task_list", "t2", {"action": "done", "id": 2}),
        _end_turn(),
    ])
    orch = _make_orch(tmp_path, client)

    orch._run_phase2("build it", extra_issues=[])

    assert client.chat_calls == 5
    assert orch._end_turn_task_nudges == 0
    assert orch._phase2_stop_reason == "completed"


def test_no_gap_tasks_means_no_gate(tmp_path, monkeypatch):
    """When gap analysis fails (None), the gate is inert."""
    monkeypatch.setattr(
        orchestrator_module, "analyze_gaps_via_llm", lambda **kwargs: None,
    )
    client = _ScriptedClient([_end_turn()])
    orch = _make_orch(tmp_path, client)

    orch._run_phase2("build it", extra_issues=[])

    assert client.chat_calls == 1
    assert orch._end_turn_task_nudges == 0
    assert orch._phase2_stop_reason == "completed"


# ----------------------------------------------------------------------
# Edit-first guardrail (modify runs)
# ----------------------------------------------------------------------


def _existing_file(tmp_path, name="app.py", lines=30):
    p = tmp_path / name
    p.write_text("\n".join(f"line{i}" for i in range(lines)), encoding="utf-8")
    return p


def test_modify_guard_off_by_default(tmp_path):
    """From-scratch runs keep today's behavior: rewriting a non-generator
    file the model has read is allowed."""
    _existing_file(tmp_path)
    executor = ToolExecutor(workspace=str(tmp_path))
    executor._read_file({"path": "app.py"})
    result = json.loads(executor.execute("write_file", {
        "path": "app.py", "content": "rewritten",
    }))
    assert result["status"] == "written"


def test_modify_guard_blocks_a_lossy_rewrite_of_existing_file(tmp_path):
    _existing_file(tmp_path)
    executor = ToolExecutor(workspace=str(tmp_path))
    executor._read_file({"path": "app.py"})     # seen: it is the MODIFY-run rule that fires
    executor.enable_modify_guard()
    result = json.loads(executor.execute("write_file", {
        "path": "app.py", "content": "rewritten",
    }))
    assert "existed before this run" in result["error"]
    assert "modify_file" in result["error"]
    # File untouched.
    assert (tmp_path / "app.py").read_text(encoding="utf-8").startswith("line0")


def test_modify_guard_allows_new_and_trivial_files(tmp_path):
    _existing_file(tmp_path, name="tiny.py", lines=5)
    executor = ToolExecutor(workspace=str(tmp_path))
    executor._read_file({"path": "tiny.py"})
    executor.enable_modify_guard()
    new = json.loads(executor.execute("write_file", {
        "path": "brand_new.py", "content": "x = 1",
    }))
    assert new["status"] == "written"
    tiny = json.loads(executor.execute("write_file", {
        "path": "tiny.py", "content": "y = 2",
    }))
    assert tiny["status"] == "written"


def test_modify_guard_does_not_unlock_after_two_targeted_edits(tmp_path):
    """Edits are not a read: the rewrite still needs the whole file shown, and its code kept."""
    _existing_file(tmp_path)
    executor = ToolExecutor(workspace=str(tmp_path))
    executor.enable_modify_guard()
    # NB: the fixture writes line0..line29, so a bare "line1" also matches
    # line10-line19 (11 occurrences); the anchors carry their line ending.
    for old, new_text in (("line1\n", "line1_edited\n"),
                          ("line2\n", "line2_edited\n")):
        r = json.loads(executor.execute("modify_file", {
            "path": "app.py", "old_text": old, "new_text": new_text,
        }))
        assert r["status"] == "modified", r
    unread = json.loads(executor.execute("write_file", {
        "path": "app.py", "content": "rewritten = 'from memory'\n",
    }))
    assert "read only part" in unread["error"], unread
    executor._read_file({"path": "app.py"})
    lossy = json.loads(executor.execute("write_file", {
        "path": "app.py", "content": "rewritten = 'from memory'\n",
    }))
    assert "existed before this run" in lossy["error"], lossy


def test_modify_run_enables_the_guard(tmp_path, monkeypatch):
    """modify() flips the executor into edit-first mode."""
    orch = _make_orch(tmp_path, _ScriptedClient([]))
    monkeypatch.setattr(orch, "_validate_phase1_output", lambda: [])
    monkeypatch.setattr(orch, "_run_phase2", lambda instr, extra_issues=None: None)
    monkeypatch.setattr(orch, "_create_snapshot", lambda: None)
    monkeypatch.setattr(orch, "_run_phase3_validation", lambda: None)
    monkeypatch.setattr(orch, "_save_recipe", lambda instr, elapsed: None)
    monkeypatch.setattr(orch, "_remove_snapshot", lambda: None)
    assert orch.executor._modify_guard is False
    orch.modify("add a feature")
    assert orch.executor._modify_guard is True


def test_webapp_ask_without_frontend_seeds_deterministic_task(tmp_path, monkeypatch):
    """Devstral finding: nobody explicitly ORDERS the frontend when the
    scaffold is backend-only. The harness now adds it as a checklist item
    so the end_turn gate enforces it."""
    monkeypatch.setattr(
        orchestrator_module, "analyze_gaps_via_llm", lambda **kwargs: None,
    )
    (tmp_path / "backend").mkdir()
    (tmp_path / "backend" / "main.py").write_text("x = 1\n", encoding="utf-8")
    client = _RecordingClient([_end_turn(), _end_turn(), _end_turn()])
    orch = _make_orch(tmp_path, client)
    orch._instructions = "Build a library management web app"
    orch.target = Target(WEB_APP, "web app", True)

    orch._run_phase2("Build a library management web app", extra_issues=[])

    # Deterministic VERIFIED task seeded -> extended nudge cap (2+2)
    # because a verified task cannot be cheat-marked done. The missing frontend is
    # also a blocker: its first report is free, each unchanged repeat spends a
    # nudge, and it hands off only once the nudges are spent.
    assert orch._end_turn_task_nudges == 4
    assert orch._phase2_stop_reason == "validation_required" and client.chat_calls == 6
    nudges = [sent[-1]["content"][0]["text"] for sent in client.sent[1:]]
    # Only the last nudge warns that the next unchanged end_turn hands off.
    assert ["hands the run to validation" in text for text in nudges] == [False] * 4 + [True]
    tasks = orch.executor._tasks
    assert any("React frontend" in t["text"] for t in tasks)
    # And the cheat-proofing itself: done is refused while no frontend.
    import json as _json
    tid = next(t["id"] for t in tasks if "React frontend" in t["text"])
    refused = _json.loads(orch.executor.execute("task_list", {"action": "done", "id": tid}))
    assert "NOT done" in refused.get("error", "")


def test_backend_ask_seeds_no_deterministic_frontend_task(tmp_path, monkeypatch):
    monkeypatch.setattr(
        orchestrator_module, "analyze_gaps_via_llm", lambda **kwargs: None,
    )
    client = _ScriptedClient([_end_turn()])
    orch = _make_orch(tmp_path, client)
    orch._instructions = "Build an invoicing backend"
    orch._run_phase2("Build an invoicing backend", extra_issues=[])
    assert orch._end_turn_task_nudges == 0
    assert orch.executor._tasks == []


def test_a_never_passing_check_cannot_hold_phase2_open(tmp_path, monkeypatch):
    """Refused closes no longer block the item after three tries: the end-turn
    nudge cap (two more for a checked item) is what ends Phase 2."""
    monkeypatch.setattr(orchestrator_module, "analyze_gaps_via_llm", lambda **kwargs: [])
    monkeypatch.setattr(LLMOrchestrator, "_deterministic_gap_tasks",
                        lambda self: [{"text": "Build the frontend", "verify": lambda: False}])
    turns = []
    for n in range(20):
        turns += [_tool_use("task_list", f"t{n}", {"action": "done", "id": 1}), _end_turn()]
    client = _ScriptedClient(turns)
    orch = _make_orch(tmp_path, client)
    orch._generator_used = "generate_fastapi_backend"

    orch._run_phase2("build it", extra_issues=[])

    cap = orch._MAX_TASK_NUDGES + 2
    assert orch._end_turn_task_nudges == cap
    assert client.chat_calls == 2 * (cap + 1)
    assert orch._phase2_stop_reason == "validation_required"
    assert [t["text"] for t in orch.executor.open_tasks()] == ["Build the frontend"]


def test_changing_blockers_leave_a_checked_item_its_nudges(tmp_path, monkeypatch):
    """A blocker report that changes every turn costs a machine-checked open item
    none of its nudges: they all remain once the blockers are gone."""
    monkeypatch.setattr(orchestrator_module, "analyze_gaps_via_llm", lambda **kwargs: [])
    monkeypatch.setattr(LLMOrchestrator, "_deterministic_gap_tasks",
                        lambda self: [{"text": "Add the order route", "verify": lambda: False}])
    calls = []

    def fake_validate(self):
        # Call 0 is Phase 2's opening findings; calls 1-4 are end_turns that each
        # see a different blocker on a changed tree, later ones see none.
        n = len(calls)
        calls.append(n)
        issues = [f"Syntax error in backend/m{n}.py"] if 1 <= n <= 4 else []
        return {"issues": issues, "blocker_count": len(issues)}

    monkeypatch.setattr(LLMOrchestrator, "_validate_app", fake_validate)
    monkeypatch.setattr(LLMOrchestrator, "_workspace_revision", lambda self: str(len(calls)))
    client = _ScriptedClient([])
    orch = _make_orch(tmp_path, client)

    orch._run_phase2("build it", extra_issues=[])

    cap = orch._MAX_TASK_NUDGES + 2
    assert orch._end_turn_task_nudges == cap
    assert client.chat_calls == 4 + cap + 1
    assert orch._phase2_stop_reason == "validation_required"


# ----------------------------------------------------------------------
# A blocked item is unfinished work
# ----------------------------------------------------------------------


def test_a_blocked_item_holds_the_gate_like_an_open_one_then_hands_off(tmp_path, monkeypatch):
    """Marking an item blocked does not close it: the gate sends the model back to it
    (bounded), and a Phase 2 that ends with it unfinished is a handoff, not completed."""
    monkeypatch.setattr(orchestrator_module, "analyze_gaps_via_llm",
                        lambda **kwargs: ["Add the order screens"])
    client = _RecordingClient([
        _tool_use("task_list", "t1", {"action": "blocked", "id": 1, "reason": "still being written"}),
        _end_turn(), _end_turn(), _end_turn()])
    orch = _make_orch(tmp_path, client)

    orch._run_phase2("build it", extra_issues=[])

    assert orch._end_turn_task_nudges == orch._MAX_TASK_NUDGES
    assert client.chat_calls == 2 + orch._MAX_TASK_NUDGES
    nudge = client.sent[2][-1]["content"][0]["text"]
    assert "Add the order screens" in nudge and "blocked" in nudge
    assert orch._phase2_stop_reason == "validation_required"
    assert [t["id"] for t in orch.executor.blocked_tasks()] == [1]


def test_a_blocked_item_the_model_then_finishes_lets_the_run_complete(tmp_path, monkeypatch):
    monkeypatch.setattr(orchestrator_module, "analyze_gaps_via_llm",
                        lambda **kwargs: ["Add the order screens"])
    client = _ScriptedClient([
        _tool_use("task_list", "t1", {"action": "blocked", "id": 1, "reason": "still being written"}),
        _end_turn(),
        _tool_use("write_file", "w1", {"path": "orders.html", "content": "<h1>Orders</h1>\n"}),
        _tool_use("task_list", "t2", {"action": "done", "id": 1}),
        _end_turn()])
    orch = _make_orch(tmp_path, client)

    orch._run_phase2("build it", extra_issues=[])

    assert orch._end_turn_task_nudges == 1
    assert orch._phase2_stop_reason == "completed"


def _blocked_item(tmp_path, *texts, reason="the file is generated"):
    for rel in ("backend/main.py", "backend/routers/invoice.py"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x = 1\n", encoding="utf-8")
    orch = _make_orch(tmp_path, _ScriptedClient([]))
    orch.executor.set_tasks(list(texts))
    orch.executor.execute("modify_file", {"path": "backend/main.py", "old_text": "x = 1", "new_text": "x = 2"})
    orch.executor.execute("task_list", {"action": "blocked", "id": 1, "reason": reason})
    orch._phase2_stop_reason = "validation_required"
    return orch


def test_a_blocked_item_whose_files_a_later_edit_finished_is_done(tmp_path):
    """The agent blocked an item, then the repair deleted the file it names: the item is done
    and the handoff completes instead of staying not verified."""
    orch = _blocked_item(tmp_path, "Delete backend/routers/invoice.py and its include in backend/main.py")
    orch._collect_task_issues()
    assert orch.executor.blocked_tasks(), "nothing was written since it was blocked"

    assert json.loads(orch.executor.execute("delete_file", {"path": "backend/routers/invoice.py"}))["status"] == "deleted"
    [issue] = orch._collect_task_issues()
    # Its own line, with the agent's reason, not the anonymous count of items closed with no check.
    assert issue.startswith("task unverified: task 1 was not confirmed: Delete backend/routers/invoice.py")
    assert "deleted after the agent recorded the item as blocked (the file is generated)" in issue
    assert user_sentence(issue) == ("A planned change could not be confirmed as done: Delete backend/routers/"
                                    "invoice.py and its include in backend/main.py (a file it names was deleted "
                                    "after the agent recorded it as blocked: the file is generated)")
    assert not orch.executor.blocked_tasks() and not orch.executor.open_tasks()
    [task] = orch.executor.task_snapshot()
    assert task["done"] and task["verification"] == "unverified"  # closed by no check
    orch._complete_repair_if_verified()
    assert orch._phase2_stop_reason == "completed"


def test_a_blocked_item_that_edited_its_file_before_the_block_closes_when_it_is_deleted(tmp_path):
    orch = _blocked_item(tmp_path, "Delete backend/main.py")  # written before the block
    orch.executor.execute("delete_file", {"path": "backend/main.py"})
    orch._collect_task_issues()
    assert not orch.executor.blocked_tasks()
    orch._complete_repair_if_verified()
    assert orch._phase2_stop_reason == "completed"


def test_a_blocked_item_whose_file_another_item_then_edits_stays_blocked(tmp_path):
    """Live-shaped mirror: item 1 is blocked for a reason no edit settles, then item 2's work makes
    the first write to the file both name. That edit is not item 1's work: it stays blocked, its
    reason stays in its line, and the run does not complete."""
    orch = _blocked_item(tmp_path, "Send each invoice by email from backend/routers/invoice.py",
                         "Add a total field to backend/routers/invoice.py",
                         reason="no mail server or SMTP credentials")
    orch.executor.execute("modify_file", {"path": "backend/routers/invoice.py", "old_text": "x = 1",
                                          "new_text": "x = 1\ntotal = 0"})
    orch.executor.execute("task_list", {"done": [2]})

    issues = orch._collect_task_issues()
    assert [task["id"] for task in orch.executor.blocked_tasks()] == [1]
    assert any(issue.startswith("task unverified: task 1 was not confirmed")
               and "The agent recorded it as blocked: no mail server or SMTP credentials." in issue
               for issue in issues)
    orch._complete_repair_if_verified()
    assert orch._phase2_stop_reason == "validation_required"


def test_a_blocked_item_with_a_file_never_written_stays_blocked(tmp_path):
    orch = _blocked_item(tmp_path, "Move the totals from backend/main.py into backend/services/totals.py")
    orch.executor.execute("modify_file", {"path": "backend/main.py", "old_text": "x = 2", "new_text": "x = 3"})
    [issue] = orch._collect_task_issues()
    assert issue.startswith("task unverified: task 1") and "recorded it as blocked" in issue
    orch._complete_repair_if_verified()
    assert orch._phase2_stop_reason == "validation_required"
