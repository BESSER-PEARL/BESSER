"""Phase 3 names each repair inference on the run card before it is sent (S49).

The repair call is non-streaming (``self.client.chat``), so it can wait up to
the SDK read timeout with no frame to the client. Only the first turn of a fix
attempt was announced ("Fix attempt N: fixing ..."); every later turn of the
same attempt went out with the last frame being a tool call's progress event.
The first turn keeps that attempt step as its frame: a second step right after
it would replace the blocker summary on the card before anyone could read it.

Drives the real orchestrator, provider client and executor through the scripted
rig, with one runtime blocker and auto-fix on, and records the ``on_progress``
callbacks and the provider ``chat`` calls in one ordered log.
"""

from __future__ import annotations

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from tests.spec_driven_agent.run_transport import claude_run_client
from tests.spec_driven_agent.scripted_rig import MODEL_ID, REQUEST, ScriptedAgent
from tests.spec_driven_agent.shelf_app import shelf_model
from tests.spec_driven_agent.test_scripted_loop_structure import BOOK_ROUTER, CREATE_500, MAIN, TASKS, shelf_script


def test_a_progress_step_precedes_every_repair_chat(tmp_path, monkeypatch):
    monkeypatch.setattr(LLMOrchestrator, "_runtime_probe_issues", lambda self: [CREATE_500])
    # Five reads at four calls per turn: two tool turns and a closing turn in the first attempt.
    reads = [("read_file", {"path": p}) for p in
             (BOOK_ROUTER, "backend/sql_alchemy.py", "backend/pydantic_classes.py", MAIN, "backend/routers/library.py")]
    agent = ScriptedAgent(str(tmp_path), shelf_script(), TASKS, calls_per_turn=4, phase3_calls=reads)
    client, transport = claude_run_client(MODEL_ID, agent, with_thinking=False)
    agent.transport = transport
    log: list[tuple] = []

    def on_progress(turn, tool, status, detail=None):
        log.append(("progress", tool, status))

    orch = LLMOrchestrator(llm_client=client, domain_model=shelf_model(), output_dir=str(tmp_path), max_turns=12,
                           enable_requirements_ledger=False, use_streaming=False, auto_fix_issues=True,
                           on_progress=on_progress)
    agent.orchestrator = orch
    chat = client.chat

    def recorded_chat(*args, **kwargs):
        names = [tool["name"] for tool in kwargs.get("tools") or []]
        repair = orch.phase3_started_at is not None and agent.classify(names) == "phase2"
        log.append(("chat", "repair" if repair else "other", None))
        return chat(*args, **kwargs)

    client.chat = recorded_chat
    orch.run(REQUEST)

    repair_at = [i for i, entry in enumerate(log) if entry == ("chat", "repair", None)]
    assert len(repair_at) >= 2, f"fixture: expected several repair turns, got {len(repair_at)}"
    last = [[entry for entry in log[:index] if entry[0] == "progress"][-1][1:] for index in repair_at]
    assert all(tool == "__validation_step__" for tool, _ in last), (
        f"last progress event before each repair call: {last}")
    # Turn 1 keeps the attempt's own "fixing N blockers" step as its frame (the editor shows
    # only the latest step); every later turn of the attempt is announced with its number.
    statuses = [status for _, status in last]
    assert statuses[0].startswith("Fix attempt 1: fixing "), statuses
    turn = 0
    for status in statuses:
        turn = 1 if ": fixing " in status else turn + 1
        if turn > 1:
            assert status.endswith(f"waiting for the model's repair reply (fix turn {turn})"), statuses
    waits = [entry for entry in log if entry[0] == "progress" and "repair reply" in (entry[2] or "")]
    assert waits and len(waits) == sum("repair reply" in status for status in statuses), "one step per later fix turn"
    for _, _, status in waits:
        assert str(tmp_path) not in status, "the step names no server path"
