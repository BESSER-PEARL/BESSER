"""Stale file bodies leave the conversation in batches, never the text the model edits from.

Every turn re-sends the whole history. Without eviction, each read result and
each written body stays in it until the compaction threshold (80k tokens or
more), long after a later read or write made it stale. Evicting rewrites the
cached prompt prefix from the first stubbed block on, so it happens in batches:
nothing until the stale bodies are a large share of the history, then all of
them at once. The newest read of lines of a file not edited since is never
stubbed: the model quotes from it and edits with its read_id.
"""

import json

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, PrimitiveDataType, Property
from besser.spec_driven_agent.agent.history_eviction import (
    DEFAULT_STALE_AFTER_TURNS,
    EVICTED_EDIT_BODY,
    evict_superseded_file_bodies,
    eviction_enabled,
    unseen_after_eviction,
)
from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.agent.tools import dumps_for_model
from besser.spec_driven_agent.pipeline import orchestrator as orchestrator_module
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.settings import AgentSettings

BODY = "".join(f"    total_{n} = compute(order_{n})\n" for n in range(400))   # ~13k chars
ALL_AT_ONCE = {"batch_share": 0, "min_batch_chars": 0}


def _read(call_id, path, *, start=1, end=400, offset=None, limit=None, content=BODY):
    args = {"path": path, **({"offset": offset} if offset is not None else {}),
            **({"limit": limit} if limit is not None else {})}
    result = {"content": content, "read_id": f"e:{call_id}", "start_line": start, "end_line": end}
    return ("read_file", call_id, args, result)


def _edit(call_id, path, tool="modify_file", error=None):
    args = {"path": path, "old_text": BODY[:700], "new_text": BODY[:800]} if tool == "modify_file" \
        else {"path": path, "content": BODY}
    return (tool, call_id, args, {"error": error} if error else {"status": "modified", "path": path})


def _history(*turns, idle_turns=0):
    """A conversation: one assistant message per turn, each answered by its tool results."""
    messages = [{"role": "user", "content": "Build the order service."}]
    for turn in turns:
        calls = turn if isinstance(turn, list) else [turn]
        messages.append({"role": "assistant", "content": [
            {"type": "tool_use", "id": call_id, "name": name, "input": args}
            for name, call_id, args, _ in calls]})
        messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call_id, "content": json.dumps(result)}
            for _, call_id, _, result in calls]})
    for n in range(idle_turns):
        messages.append({"role": "assistant", "content": [{"type": "text", "text": f"checking {n}"}]})
        messages.append({"role": "user", "content": [{"type": "text", "text": "go on"}]})
    return messages


def _shown(messages, call_id) -> str:
    return next(json.dumps(block) for message in messages if isinstance(message["content"], list)
                for block in message["content"]
                if call_id in (block.get("id"), block.get("tool_use_id")) and block["type"] == "tool_result")


def _input(messages, call_id) -> dict:
    return next(block["input"] for message in messages if isinstance(message["content"], list)
                for block in message["content"] if block.get("id") == call_id)


# ----------------------------------------------------------------------
# What is stale
# ----------------------------------------------------------------------

def test_the_newest_read_of_a_file_not_edited_since_is_kept_however_old():
    messages = _history(_read("r1", "app/orders.py"), idle_turns=40)
    out, stubbed = evict_superseded_file_bodies(messages, **ALL_AT_ONCE)
    assert (out, stubbed) == (messages, 0)
    assert out is messages


def test_a_read_shown_again_by_a_later_read_is_stubbed_and_the_later_one_kept():
    messages = _history(_read("r1", "app/orders.py"), _read("r2", "app/orders.py"), idle_turns=4)
    out, stubbed = evict_superseded_file_bodies(messages, **ALL_AT_ONCE)
    assert stubbed == 1
    assert BODY[:200] not in _shown(out, "r1") and "elided" in _shown(out, "r1")
    assert json.loads(_shown(out, "r2"))["content"] == json.dumps({
        "content": BODY, "read_id": "e:r2", "start_line": 1, "end_line": 400})


def test_windows_of_a_file_are_kept_until_a_later_read_shows_their_lines():
    first = _read("w1", "app/orders.py", start=1, end=200, offset=0, limit=200, content=BODY[:6000])
    second = _read("w2", "app/orders.py", start=201, end=400, offset=200, limit=200, content=BODY[6000:])
    assert evict_superseded_file_bodies(_history(first, second, idle_turns=20), **ALL_AT_ONCE)[1] == 0

    whole = _history(first, second, _read("w3", "app/orders.py"), idle_turns=4)
    out, stubbed = evict_superseded_file_bodies(whole, **ALL_AT_ONCE)
    assert stubbed == 2 and "compute(order_0)" in _shown(out, "w3")


def test_a_read_of_a_file_edited_since_goes_once_it_is_old():
    young = _history(_read("r1", "app/orders.py"), _edit("e1", "app/orders.py"),
                     idle_turns=DEFAULT_STALE_AFTER_TURNS - 2)
    assert evict_superseded_file_bodies(young, **ALL_AT_ONCE)[1] == 0

    old = _history(_read("r1", "app/orders.py"), _edit("e1", "app/orders.py"),
                   idle_turns=DEFAULT_STALE_AFTER_TURNS)
    out, stubbed = evict_superseded_file_bodies(old, **ALL_AT_ONCE)
    assert stubbed == 2    # the read, and the edit's own body
    assert "elided" in _shown(out, "r1")
    assert _input(out, "e1") == {"path": "app/orders.py", "old_text": EVICTED_EDIT_BODY,
                                 "new_text": EVICTED_EDIT_BODY}


def test_a_read_replaced_by_a_later_write_file_is_stale_at_once():
    messages = _history(_read("r1", "app/orders.py"), _edit("e1", "app/orders.py", tool="write_file"),
                        idle_turns=3)
    out, stubbed = evict_superseded_file_bodies(messages, **ALL_AT_ONCE)
    assert stubbed == 1 and "elided" in _shown(out, "r1")
    assert _input(out, "e1")["content"] == BODY   # the newest text of the file stays


def test_a_refused_edit_is_neither_an_edit_nor_counted():
    messages = _history(_read("r1", "app/orders.py"), _edit("e1", "app/orders.py", error="old_text not found"),
                        idle_turns=DEFAULT_STALE_AFTER_TURNS + 2)
    assert evict_superseded_file_bodies(messages, **ALL_AT_ONCE) == (messages, 0)


def test_the_recent_turns_are_never_touched():
    messages = _history(_read("r1", "app/orders.py"), _read("r2", "app/orders.py"))
    assert evict_superseded_file_bodies(messages, **ALL_AT_ONCE) == (messages, 0)


# ----------------------------------------------------------------------
# Batches: the cached prefix is rewritten once per batch
# ----------------------------------------------------------------------

def _rereads(count, *, idle_turns=4):
    return _history(*(_read(f"r{n}", "app/orders.py") for n in range(count)), idle_turns=idle_turns)


def test_stale_bodies_wait_until_they_are_a_third_of_the_history():
    # One stale read in a history of six reads plus padding: under a third.
    few = _rereads(2) + _history(*(_read(f"o{n}", f"app/other{n}.py") for n in range(4)))[1:]
    assert evict_superseded_file_bodies(few) == (few, 0)

    many = _rereads(6)
    out, stubbed = evict_superseded_file_bodies(many)
    assert stubbed == 5


def test_after_a_batch_the_next_turns_are_left_alone_until_the_next_batch():
    batch, _ = evict_superseded_file_bodies(_rereads(6))
    # Two more turns, one of them a re-read that makes the previous newest read stale.
    later = batch + _history(_read("r6", "app/orders.py"), idle_turns=1)[1:]
    out, stubbed = evict_superseded_file_bodies(later)
    assert (stubbed, out is later) == (0, True), "a second rewrite of the prefix one turn later"


# ----------------------------------------------------------------------
# A placeholder is never written as code
# ----------------------------------------------------------------------

STYLES = ".card {\n  color: teal;\n}\n"


@pytest.mark.parametrize("tool", ["write_file", "modify_file"])
def test_the_evicted_body_placeholder_is_refused_as_file_content(tmp_path, tool):
    (tmp_path / "styles.css").write_text(STYLES, encoding="utf-8")
    executor = ToolExecutor(workspace=str(tmp_path))
    executor.execute_typed("read_file", {"path": "styles.css"})
    args = ({"path": "styles.css", "content": EVICTED_EDIT_BODY} if tool == "write_file"
            else {"path": "styles.css", "old_text": "  color: teal;", "new_text": EVICTED_EDIT_BODY})
    result = executor.execute_typed(tool, args).payload
    assert result.get("rejection_kind") == "placeholder", result
    assert (tmp_path / "styles.css").read_text(encoding="utf-8") == STYLES


# ----------------------------------------------------------------------
# In the loop: opt-in, recorded, and edits keep working
# ----------------------------------------------------------------------

def test_eviction_is_on_by_default_except_on_anthropic(monkeypatch):
    """Replayed on 138 traced runs (2026-12-09), batches from call 20 saved 2.5% of cost net on
    free-tier runs and 6% on OpenAI; 108 Claude runs, none over 40 calls, showed no saving."""
    monkeypatch.delenv("BESSER_LLM_HISTORY_EVICTION", raising=False)
    assert AgentSettings().llm_history_eviction is None
    assert AgentSettings().llm_history_eviction_after_calls == 20
    assert eviction_enabled(None, anthropic_cache=False) is True
    assert eviction_enabled(None, anthropic_cache=True) is False
    for off in ("0", "false", "no"):
        monkeypatch.setenv("BESSER_LLM_HISTORY_EVICTION", off)
        assert AgentSettings().llm_history_eviction is False
        assert eviction_enabled(AgentSettings().llm_history_eviction, anthropic_cache=False) is False
    for on in ("1", "true"):
        monkeypatch.setenv("BESSER_LLM_HISTORY_EVICTION", on)
        assert AgentSettings().llm_history_eviction is True
        assert eviction_enabled(AgentSettings().llm_history_eviction, anthropic_cache=True) is True
    monkeypatch.setenv("BESSER_LLM_HISTORY_EVICTION", "auto")
    assert AgentSettings().llm_history_eviction is None


def _stale_rereads_history():
    """Six re-reads of one file: five stale copies, well over a third of the history."""
    return _rereads(6)


@pytest.mark.parametrize("calls_made, batched", [(0, False), (19, False), (20, True), (45, True)])
def test_batches_start_only_after_the_gate_of_loop_calls(tmp_path, monkeypatch, calls_made, batched):
    """A batch rewrites the cached history; a run shorter than the gate ends before it pays."""
    monkeypatch.setattr(orchestrator_module, "_HISTORY_EVICTION_ENABLED", None)
    orchestrator = _orchestrator(tmp_path)
    orchestrator.total_turns = calls_made + 1     # the call about to be made
    messages = _stale_rereads_history()

    out = orchestrator._maybe_compact(messages)

    assert (getattr(orchestrator, "_eviction_count", 0) == 1) is batched
    assert ("elided" in _shown(out, "r0")) is batched


def test_on_anthropic_the_default_never_evicts(tmp_path, monkeypatch):
    monkeypatch.setattr(orchestrator_module, "_HISTORY_EVICTION_ENABLED", None)
    monkeypatch.setattr(orchestrator_module, "ClaudeLLMClient", _Client)   # the run's client is Claude's
    orchestrator = _orchestrator(tmp_path)
    orchestrator.total_turns = 60
    messages = _stale_rereads_history()

    assert orchestrator._maybe_compact(messages) == messages
    assert getattr(orchestrator, "_eviction_count", 0) == 0

    monkeypatch.setattr(orchestrator_module, "_HISTORY_EVICTION_ENABLED", True)   # set explicitly
    orchestrator._maybe_compact(messages)
    assert orchestrator._eviction_count == 1


# ----------------------------------------------------------------------
# Old check and lookup results
# ----------------------------------------------------------------------

LOG = "\n".join(f"line {n}: building module_{n}" for n in range(80))      # ~2k chars


def _cmd(call_id, command, *, exit_code=0, stdout=LOG, **extra):
    return ("run_command", call_id, {"command": command},
            {"exit_code": exit_code, "stdout": stdout, "stderr": "", "success": exit_code == 0, **extra})


def _api(call_id, scenario, status):
    return ("test_api", call_id, {"scenario_id": scenario, "backend": "backend", "requests": []},
            {"status": status, "responses": [{"index": 0, "failures": [] if status == "passed" else [LOG]}],
             "log": LOG})


def _validate(call_id, verified):
    return ("validate_app", call_id, {}, {"verified": verified, "blocker_count": 0 if verified else 2,
                                          "issues": [LOG]})


def _search(call_id, pattern):
    return ("search_in_files", call_id, {"pattern": pattern, "path": "backend"},
            {"matches": [{"file": "backend/app.py", "line": n, "text": LOG[:40]} for n in range(50)]})


def _listing(call_id):
    return ("list_files", call_id, {"path": "backend"}, {"total": 90, "files": LOG})


def test_old_check_and_lookup_results_are_stubbed_with_how_to_get_them_again():
    messages = _history(
        _cmd("c1", "cd backend && pytest -q"), _cmd("c2", "npm run build"), _cmd("c3", "npm run build"),
        _search("s1", "OrderStatus"), _search("s2", "Customer"), _search("s3", "Invoice"),
        _listing("l1"), _listing("l2"), _listing("l3"),
        _api("a1", "checkout", "passed"), _api("a2", "checkout", "passed"), _api("a3", "checkout", "passed"),
        _validate("v1", True), _validate("v2", True), _validate("v3", True),
        idle_turns=4)

    out, stubbed = evict_superseded_file_bodies(messages, **ALL_AT_ONCE)

    assert stubbed == 5     # the oldest of each kind; the newest two of each stay
    assert "pytest -q" in _shown(out, "c1") and "Run the command again" in _shown(out, "c1")
    assert "Call search_in_files again" in _shown(out, "s1") and "OrderStatus" in _shown(out, "s1")
    assert "Call list_files again" in _shown(out, "l1")
    assert "Call test_api again" in _shown(out, "a1") and "checkout" in _shown(out, "a1")
    assert "Call validate_app again" in _shown(out, "v1")
    for kept in ("c2", "c3", "s2", "s3", "l2", "l3", "a2", "a3", "v2", "v3"):
        assert "omitted to save context" not in _shown(out, kept), kept
    for stub in ("c1", "s1", "l1", "a1", "v1"):
        assert len(_shown(out, stub)) < 600, stub


def test_a_spilled_command_output_stub_names_the_file_holding_all_of_it():
    messages = _history(_cmd("c1", "npm run build", full_output_path=".besser_output/cmd_1.log"),
                        _cmd("c2", "ls"), _cmd("c3", "ls -la"), idle_turns=4)
    out, _ = evict_superseded_file_bodies(messages, **ALL_AT_ONCE)
    assert "Run the command again" in _shown(out, "c1") and ".besser_output/cmd_1.log" in _shown(out, "c1")


def test_the_latest_failure_of_each_scenario_and_command_is_never_stubbed():
    """A newer pass of another scenario does not settle an open failure; a newer run of the
    same scenario or command does."""
    messages = _history(
        _api("a1", "checkout", "failed"), _api("a2", "refund", "failed"),
        _api("a3", "refund", "passed"), _api("a4", "search", "passed"), _api("a5", "search", "passed"),
        _cmd("c1", "npm run build", exit_code=2), _cmd("c2", "pytest -q", exit_code=1),
        _cmd("c3", "pytest  -q"), _cmd("c4", "ls"), _cmd("c5", "ls"),
        idle_turns=4)

    out, _ = evict_superseded_file_bodies(messages, **ALL_AT_ONCE)

    assert "building module_79" in _shown(out, "a1"), "checkout still fails: the model must act on it"
    assert "Call test_api again" in _shown(out, "a2"), "the refund scenario passed since"
    assert "building module_79" in _shown(out, "c1"), "the build still fails"
    assert "Run the command again" in _shown(out, "c2"), "the same tests passed since"


def test_of_two_runs_of_a_command_in_one_turn_the_later_failure_is_kept():
    messages = _history([_cmd("c1", "pytest -q"), _cmd("c2", "pytest -q", exit_code=1)],
                        _cmd("c3", "ls"), _cmd("c4", "ls -la"), idle_turns=4)
    out, _ = evict_superseded_file_bodies(messages, **ALL_AT_ONCE)
    assert "building module_79" in _shown(out, "c2"), "the tests still fail"
    assert "Run the command again" in _shown(out, "c1")


def test_the_newest_validate_app_failure_is_kept_however_old():
    messages = _history(_validate("v1", False), _validate("v2", False), _validate("v3", False),
                        *(_cmd(f"c{n}", f"cat notes_{n}.txt") for n in range(4)), idle_turns=30)
    out, _ = evict_superseded_file_bodies(messages, **ALL_AT_ONCE, keep_observations=0)
    assert "building module_79" in _shown(out, "v3")
    assert "Call validate_app again" in _shown(out, "v1") and "Call validate_app again" in _shown(out, "v2")


def test_old_check_results_ride_along_with_a_batch_but_never_start_one():
    """Each batch rewrites the cached history after its first stub. Replayed on 138 runs, letting
    these small results start batches doubled the rewrites and lowered the net saving."""
    checks = [_cmd(f"c{n}", "npm run build") for n in range(30)]     # ~60k chars, all but two stale
    only_checks = _history(*checks, idle_turns=4)
    assert evict_superseded_file_bodies(only_checks) == (only_checks, 0)

    with_file_batch = _history(*checks, *(_read(f"r{n}", "app/orders.py") for n in range(12)), idle_turns=4)
    out, stubbed = evict_superseded_file_bodies(with_file_batch)
    assert stubbed == 28 + 11
    assert "Run the command again" in _shown(out, "c0")


def test_a_stubbed_search_does_not_make_the_executor_forget_a_file_in_view():
    """unseen_after_eviction feeds forget_full_views: only stubbed reads and edits count."""
    messages = _history(("search_in_files", "s0", {"pattern": "total", "path": "app/orders.py"},
                         {"matches": [{"file": "app/orders.py", "line": n, "text": LOG[:40]} for n in range(50)]}),
                        _search("s1", "x"), _search("s2", "y"), idle_turns=4)
    out, stubbed = evict_superseded_file_bodies(messages, **ALL_AT_ONCE)
    assert stubbed == 1
    assert unseen_after_eviction(messages, out) == set()


class _Client:
    model = "some-byok-model"
    max_tokens = 16_000

    def __init__(self):
        self.usage = UsageTracker("some-byok-model")


def _orchestrator(tmp_path):
    item = Class(name="Order")
    item.attributes = {Property(name="name", type=PrimitiveDataType("str"))}
    return LLMOrchestrator(llm_client=_Client(), domain_model=DomainModel(name="Shop", types={item}),
                           output_dir=str(tmp_path))


def _call(executor, messages, *calls):
    """One turn through the real executor: the model's calls and their results."""
    messages.append({"role": "assistant", "content": [
        {"type": "tool_use", "id": call_id, "name": name, "input": args} for call_id, name, args in calls]})
    messages.append({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": call_id,
         "content": dumps_for_model(executor.execute_typed(name, args).payload)}
        for call_id, name, args in calls]})
    return json.loads(messages[-1]["content"][-1]["content"])


def test_after_a_batch_the_kept_read_id_edits_and_a_stubbed_read_is_read_again_in_full(tmp_path, monkeypatch):
    monkeypatch.setattr(orchestrator_module, "_HISTORY_EVICTION_ENABLED", True)
    monkeypatch.setattr(orchestrator_module, "_HISTORY_EVICTION_AFTER_CALLS", 0)
    (tmp_path / "orders.py").write_text(BODY, encoding="utf-8")
    (tmp_path / "customers.py").write_text(BODY.replace("order", "customer"), encoding="utf-8")
    orchestrator = _orchestrator(tmp_path)
    executor = orchestrator.executor
    messages = [{"role": "user", "content": "Build the order service."}]
    for n in range(5):    # the model reads the same window again and again
        _call(executor, messages, (f"o{n}", "read_file", {"path": "orders.py", "offset": 0, "limit": 300 + n}))
    kept = _call(executor, messages, ("c1", "read_file", {"path": "customers.py"}))
    for n in range(4):
        messages.append({"role": "assistant", "content": [{"type": "text", "text": f"planning {n}"}]})
        messages.append({"role": "user", "content": [{"type": "text", "text": "go on"}]})

    messages = orchestrator._maybe_compact(messages)

    assert all("elided" in _shown(messages, f"o{n}") for n in range(4))
    assert "compute(order_0)" in _shown(messages, "o4") and kept["read_id"] in _shown(messages, "c1")
    # The kept read's read_id still authorizes a range edit.
    edit = executor.execute_typed("replace_file_lines", {
        "path": "customers.py", "read_id": kept["read_id"], "start_line": 1, "end_line": 1,
        "new_text": "    total_0 = compute(customer_0, rounded=True)"}).payload
    assert edit.get("status") == "modified", edit
    # A window whose earlier copies were stubbed comes back in full, not as "unchanged since".
    again = executor.execute_typed("read_file", {"path": "orders.py", "offset": 0, "limit": 304}).payload
    assert again.get("content", "").startswith("1|") and not again.get("unchanged")

    records = [json.loads(line) for line in (tmp_path / ".besser_trace.jsonl").read_text(
        encoding="utf-8").splitlines()]
    [event] = [r["payload"] for r in records if r["event"] == "eviction"]
    assert event["reason"] == "superseded" and event["stubbed"] == 4
    assert event["tokens_after"] < event["tokens_before"]


def _idle(messages, turns):
    for n in range(turns):
        messages.append({"role": "assistant", "content": [{"type": "text", "text": f"checking {n}"}]})
        messages.append({"role": "user", "content": [{"type": "text", "text": "go on"}]})


def test_at_the_compaction_threshold_the_newest_read_of_a_file_not_edited_is_kept(tmp_path, monkeypatch):
    """Over the threshold, eviction stubs what is stale even if young, but not the read the model
    works from: a read five turns old of a file never edited stays verbatim through the
    compaction that follows, as it does with eviction off."""
    monkeypatch.setattr(orchestrator_module, "_HISTORY_EVICTION_ENABLED", True)
    orchestrator = _orchestrator(tmp_path)
    customers = BODY.replace("order", "customer")
    messages = [{"role": "user", "content": "Build the order service."}]
    for n in range(60):    # earlier work, enough to pass the threshold
        messages.append({"role": "assistant", "content": [
            {"type": "text", "text": f"step {n} " + " ".join(f"w{n}q{i}" for i in range(700))}]})
        messages.append({"role": "user", "content": [{"type": "text", "text": "go on"}]})
    messages += _history(_read("r1", "orders.py"), _edit("e1", "orders.py"),
                         _read("c1", "customers.py", content=customers))[1:]
    _idle(messages, 4)

    out = orchestrator._maybe_compact(messages)

    assert "compute(customer_200)" in _shown(out, "c1")
    assert "elided" in _shown(out, "r1"), "a read of a file edited since is stale at the threshold"
    records = [json.loads(line) for line in (tmp_path / ".besser_trace.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert [r["payload"]["reason"] for r in records if r["event"] == "eviction"] == ["threshold"]


def test_a_file_whose_only_copy_was_stubbed_must_be_read_again_before_a_rewrite(tmp_path, monkeypatch):
    """write_file may replace an existing file only after the model has seen all of it. Once a
    batch stubs the last copy the conversation held, it has not: a rewrite would be from memory."""
    monkeypatch.setattr(orchestrator_module, "_HISTORY_EVICTION_ENABLED", True)
    monkeypatch.setattr(orchestrator_module, "_HISTORY_EVICTION_AFTER_CALLS", 0)
    body = "".join(f"def f_{n}(order):\n    return order.total_{n}\n\n" for n in range(500))
    (tmp_path / "orders.py").write_text(body, encoding="utf-8")
    (tmp_path / "customers.py").write_text(body.replace("order", "customer"), encoding="utf-8")
    orchestrator = _orchestrator(tmp_path)
    executor = orchestrator.executor
    messages = [{"role": "user", "content": "Build the order service."}]
    _call(executor, messages, ("r1", "read_file", {"path": "orders.py"}))
    _call(executor, messages, ("e1", "modify_file", {"path": "orders.py", "old_text": "def f_0(order):",
                                                     "new_text": "def f_0(order, *, rounded=False):"}))
    # customers.py: an older copy is stubbed, but a later whole read of it is still shown.
    _call(executor, messages, ("c1", "read_file", {"path": "customers.py"}))
    _call(executor, messages, ("e2", "modify_file", {"path": "customers.py", "old_text": "def f_0(customer):",
                                                     "new_text": "def f_0(customer, *, rounded=False):"}))
    _call(executor, messages, ("c2", "read_file", {"path": "customers.py"}))
    _idle(messages, 9)

    messages = orchestrator._maybe_compact(messages)
    assert "elided" in _shown(messages, "r1") and "elided" in _shown(messages, "c1")

    rewrite = executor.execute_typed("write_file", {"path": "orders.py", "content": "def f_0(order):\n    return 0\n"})
    assert "error" in rewrite.payload and "read_file" in rewrite.payload["error"], rewrite.payload
    assert "return order.total_250" in (tmp_path / "orders.py").read_text(encoding="utf-8")
    shown = executor.execute_typed("write_file", {"path": "customers.py", "content": "def g(customer):\n    return 0\n"})
    assert shown.payload.get("status") == "written", shown.payload


def test_a_rewrite_refused_after_eviction_says_the_whole_file_is_no_longer_shown(tmp_path):
    """The model wrote the file, so it never read part of it: the refusal names the real reason."""
    executor = ToolExecutor(workspace=str(tmp_path))
    assert executor.execute_typed("write_file", {"path": "orders.py", "content": BODY}).payload["status"] == "written"
    executor.forget_full_views(["orders.py"])

    error = executor.execute_typed("write_file", {"path": "orders.py", "content": "x = 1\n"}).payload["error"]

    assert "read only part" not in error
    assert "no longer shows" in error and "read_file" in error


def test_the_reread_rule_holds_whatever_spelling_the_history_used_for_the_path(tmp_path):
    """The history names the file as the model spelled it (``./orders.py``); the executor keys it
    by its workspace path."""
    executor = ToolExecutor(workspace=str(tmp_path))
    assert executor.execute_typed("write_file", {"path": "orders.py", "content": BODY}).payload["status"] == "written"
    executor.forget_full_views(["./orders.py"])

    refused = executor.execute_typed("write_file", {"path": "orders.py", "content": "x = 1\n"}).payload

    assert "no longer shows" in refused.get("error", ""), refused


def test_in_a_whole_run_the_prefix_is_rewritten_only_at_a_recorded_batch(tmp_path, monkeypatch):
    """The real loop on a scripted model that re-reads two scaffold files: batches stub the four
    superseded copies, the requests at those batches are the only ones that are not the previous
    request plus new messages, and an edit quoting the kept read still lands. With read results
    as plain text (smaller bodies) the first batch waits until turn 10 and a second one comes at
    turn 17, when the router's newest read is also stale: the router was edited at turn 15 and
    that read is at least DEFAULT_STALE_AFTER_TURNS turns old. Five stubs in all."""
    from tests.spec_driven_agent.run_transport import plain, without_cache_control
    from tests.spec_driven_agent.scripted_rig import ScriptedAgent, run_scripted

    monkeypatch.setattr(orchestrator_module, "_HISTORY_EVICTION_ENABLED", True)
    monkeypatch.setattr(orchestrator_module, "_HISTORY_EVICTION_AFTER_CALLS", 0)
    monkeypatch.setattr(LLMOrchestrator, "_runtime_probe_issues", lambda self: [])
    router, other = "backend/routers/book.py", "backend/routers/library.py"
    # A re-read of lines a shown read covers is a stub; repeating it right away gets the body
    # again. So four bodies of the router and two of the other file, as before.
    rereads = [("read_file", {"path": router})] * 7
    rereads += [("read_file", {"path": other})] * 3
    edit = ("modify_file", {"path": router, "old_text": "from fastapi import",
                            "new_text": "# Book routes.\nfrom fastapi import"})
    agent = ScriptedAgent(str(tmp_path), [("list_files", {}), *rereads, ("list_files", {}),
                                          ("list_files", {}), ("list_files", {}), edit],
                          ["Add a comment to the book router"])
    run_scripted(tmp_path, agent)

    records = [json.loads(line) for line in (tmp_path / ".besser_trace.jsonl").read_text(
        encoding="utf-8").splitlines()]
    evictions = [r["payload"] for r in records if r["event"] == "eviction"]
    assert {e["reason"] for e in evictions} == {"superseded"} and sum(e["stubbed"] for e in evictions) == 5
    assert len(evictions) < 4, "one prefix rewrite per stale body, not per batch"
    requests = [plain(without_cache_control(kwargs["messages"])) for kwargs in agent.transport.of("phase2")]
    rewritten = [index + 1 for index in range(1, len(requests))
                 if requests[index][:len(requests[index - 1]) - 1] != requests[index - 1][:-1]]
    assert rewritten == [e["turn"] for e in evictions]
    assert "# Book routes." in (tmp_path / router).read_text(encoding="utf-8")
