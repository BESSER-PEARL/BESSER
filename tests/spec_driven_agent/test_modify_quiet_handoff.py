"""A modify run that stops changing the app is reminded, then handed to Phase 3.

Live evidence: an edit run made its asked styling edits, then spent forty more
turns writing its own render-check scripts and running them, never closed a task,
and was cancelled. Each new script and each new command output looked like
progress to the existing rules. The count here moves only on a change to a file of
the app: one there at the start, one a task names, or a new file another delivered
file names. A check script nothing names does not reset it.
"""
import re

from besser.spec_driven_agent.execution.shell_session import ShellResult
from besser.spec_driven_agent.pipeline import orchestrator as module
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UsageTracker

REMINDER = "changed no file of the app"
# The model ends its turn with the tasks still open: the end-turn gate, not the quiet handoff, ends Phase 2.
ENDED_UNFINISHED = "end_turn with unfinished checklist items"
STYLES = "frontend/src/styles.css"
PAGES = [f"frontend/src/pages/{name}.jsx" for name in ("OrderList", "OrderDetail", "CustomerList")]
APP = "frontend/src/App.jsx"
TASKS = [f"Restyle {STYLES} with a card layout.",
         *(f"Apply the card layout to {page}." for page in PAGES),
         "Add frontend/src/theme.css with the shared colors."]


class _Shell:
    """The run's shell: ``printf <text> > path`` writes a file, ``>>`` appends to one."""

    cwd = ""

    def __init__(self, workspace):
        self.workspace = workspace

    def relative_cwd(self):
        return "."

    def stop_processes(self, *args, **kwargs):
        pass

    def run(self, command, **kwargs):
        written = re.match(r"printf (\S+) (>>?) (\S+)", command)
        if written:
            text, mode, path = written.groups()
            with open(self.workspace / path, "a" if mode == ">>" else "w", encoding="utf-8") as handle:
                handle.write(text + "\n")
        return ShellResult(0, f"ran {command}", "", persistent=True)


def _workspace(tmp_path):
    files = {STYLES: "body {}\n", APP: "".join(f"import P{n} from './pages/{p.rsplit('/', 1)[1][:-4]}'\n"
                                                for n, p in enumerate(PAGES)),
             "frontend/package.json": '{"dependencies": {"react": "18"}}'}
    files.update({page: "export default function Page() {\n  return null\n}\n" for page in PAGES})
    files.update({f"frontend/src/notes/n{n}.md": f"note {n}\n" for n in range(30)})
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")


def _run(model, tmp_path, monkeypatch, turns, modify=True):
    """Run Phase 2 on ``turns`` (each a list of (tool, input)); the model ends its turn after them."""
    _workspace(tmp_path)
    seen: dict = {"calls": 0, "messages": []}

    class Client:
        model = "mock-model"
        usage = UsageTracker("mock-model")

        def chat(self, system, messages, tools):
            seen["calls"] += 1
            seen["messages"] = messages
            turn = seen["calls"]
            if turn > len(turns):
                return {"stop_reason": "end_turn", "content": []}
            return {"stop_reason": "tool_use", "content": [
                _Block(name=name, input=args, id=f"t{turn}c{n}") for n, (name, args) in enumerate(turns[turn - 1])]}

    orch = LLMOrchestrator(llm_client=Client(), domain_model=model, output_dir=str(tmp_path), max_turns=60,
                           enable_tracing=False, enable_checkpointing=False, allow_shell_tools=True)
    orch._modify_mode = modify
    orch.executor._shell = _Shell(tmp_path)
    monkeypatch.setattr(module, "analyze_gaps_via_llm", lambda **kw: list(TASKS))
    monkeypatch.setattr(orch, "_deterministic_gap_tasks", lambda: [])
    monkeypatch.setattr(orch, "_modify_opening_issues", lambda issues: issues)
    monkeypatch.setattr(orch, "_validate_app", lambda: {"issues": [], "blocker_count": 0})
    monkeypatch.setattr(orch, "_build_system_prompt", lambda **kw: "Edit the app")
    monkeypatch.setattr(orch, "_maybe_compact", lambda messages, **kwargs: messages)
    orch._run_phase2("Make the pages nicer.")
    return orch, seen["calls"], _reminders(seen["messages"])


def _reminders(messages):
    """``(model turns before it, text)`` of each reminder in the conversation."""
    found, turns = [], 0
    for message in messages:
        turns += message["role"] == "assistant"
        for item in message["content"] if isinstance(message.get("content"), list) else []:
            if isinstance(item, dict) and REMINDER in item.get("text", ""):
                found.append((turns, item["text"]))
    return found


class _Block:
    type = "tool_use"

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _read(path):
    return ("read_file", {"path": path})


def _edit(path, n):
    return ("run_command", {"command": f"printf /*edit{n}*/ >> {path}"})


def _command(n):
    return ("run_command", {"command": f"node check.mjs --case {n}"})


def _edits():
    """Reads, then the asked edits, each to a file there at the start."""
    turns = [[_read(STYLES), _read(APP)], [_read(page) for page in PAGES]]
    turns += [[("modify_file", {"path": STYLES, "old_text": "body {}", "new_text": f"body {{ margin: {n}px }}"})]
              if n == 0 else [_edit(path, n)] for n, path in enumerate([STYLES, *PAGES, APP, *PAGES])]
    return turns


def _testing_tail():
    """After the edits, the shape of the recorded run: a check script of its own, edited and run,
    one-off scripts written from the shell, reads of files it already changed; nothing of the app."""
    tail = [[_command(0)],
            [("write_file", {"path": "frontend/rendercheck.mjs", "content": "import 'jsdom'\n"})],
            [_command(1)],
            [("modify_file", {"path": "frontend/rendercheck.mjs", "old_text": "import 'jsdom'",
                              "new_text": "import 'jsdom' // 2"})]]
    for n in range(2, 40):
        tail.append([("run_command", {"command": f"printf probe{n} > frontend/td{n}.mjs"})] if n % 3 == 0
                    else [_read(PAGES[n % 3])] if n % 3 == 1 else [_command(n)])
    return tail


def test_a_run_that_only_tests_its_finished_edits_is_reminded_then_handed_off(
        simple_library_book_model, tmp_path, monkeypatch):
    turns = _edits() + _testing_tail()
    last_edit_turn = len(_edits())

    orch, calls, reminders = _run(simple_library_book_model, tmp_path, monkeypatch, turns)

    # One call more than 24: the tail's first read of a page is not counted.
    assert calls == last_edit_turn + 25
    assert orch._phase2_stop_reason == "validation_required"
    assert orch._phase2_stop_detail == "edit handoff (no change to the app for 24 tool calls)"
    # Sent once, after the twelfth counted call without a change to the app, before the thirteenth.
    [(turns_before, text)] = reminders
    assert turns_before == last_edit_turn + 13
    assert "The last 12 tool calls" in text and all(page in text for page in PAGES)
    assert "task_list" in text and "validate_app" in text


def test_scratch_writes_do_not_reset_the_count(simple_library_book_model, tmp_path, monkeypatch):
    tail = [[("write_file", {"path": f"frontend/td{n}.mjs", "content": f"// probe {n}\n"})] for n in range(30)]

    orch, calls, reminders = _run(simple_library_book_model, tmp_path, monkeypatch, _edits() + tail)

    assert calls == len(_edits()) + 24 and orch._phase2_stop_detail.startswith("edit handoff")
    assert len(reminders) == 1


def test_a_check_script_with_a_common_name_does_not_reset_the_count(simple_library_book_model, tmp_path,
                                                                    monkeypatch):
    """A file there at the start carries the word ``run`` in prose; ``run.mjs`` is still a scratch script."""
    (tmp_path / "README.md").write_text("To run it, see the docs. Check the logs and test the API.\n")
    tail = [[("write_file", {"path": "frontend/run.mjs", "content": "// 0\n"})]]
    for n in range(1, 40):
        tail.append([("modify_file", {"path": "frontend/run.mjs", "old_text": f"// {max(n - 2, 0)}",
                                      "new_text": f"// {n}"})] if n % 2 else [("run_command", {"command": "node run.mjs"})])

    orch, calls, reminders = _run(simple_library_book_model, tmp_path, monkeypatch, _edits() + tail)

    assert calls == len(_edits()) + 24 and orch._phase2_stop_detail.startswith("edit handoff")
    assert len(reminders) == 1


def test_a_new_file_reached_through_another_new_file_counts_as_a_change(simple_library_book_model, tmp_path,
                                                                        monkeypatch):
    turns = _edits() + [[("modify_file", {"path": APP, "old_text": "import P0",
                                          "new_text": "import Panel from './components/Panel'\nimport P0"})],
                        [("write_file", {"path": "frontend/src/components/Panel.jsx",
                                         "content": "import Row from './Row.jsx'\nexport default Row\n"})]]
    turns += [[_command(n)] for n in range(11)]
    turns.append([("write_file", {"path": "frontend/src/components/Row.jsx", "content": "export default 1\n"})])
    turns += [[_command(100 + n)] for n in range(11)]

    orch, _, reminders = _run(simple_library_book_model, tmp_path, monkeypatch, turns)

    assert not reminders and orch._phase2_stop_detail == ENDED_UNFINISHED


def test_a_run_that_keeps_editing_the_app_is_never_reminded(simple_library_book_model, tmp_path, monkeypatch):
    turns = _edits()
    for n in range(60):
        turns.append([_edit(PAGES[n % 3], 100 + n)] if n % 11 == 10 else [_command(n)])
    turns.append([("write_file", {"path": "frontend/src/theme.css", "content": "a {}\n"})])
    turns += [[_command(200 + n)] for n in range(11)]
    turns.append([_edit(STYLES, 300)])

    orch, calls, reminders = _run(simple_library_book_model, tmp_path, monkeypatch, turns)

    assert not reminders
    assert orch._phase2_stop_detail == ENDED_UNFINISHED and calls > len(turns)


def test_a_new_file_the_app_imports_counts_as_a_change(simple_library_book_model, tmp_path, monkeypatch):
    turns = _edits() + [[_read(APP)], [("modify_file", {"path": APP, "old_text": "import P0",
                                                       "new_text": "import Badge from './components/Badge'\nimport P0"})]]
    turns += [[_command(n)] for n in range(11)]
    turns.append([("write_file", {"path": "frontend/src/components/Badge.jsx", "content": "export default 1\n"})])
    turns += [[_command(100 + n)] for n in range(11)]

    orch, _, reminders = _run(simple_library_book_model, tmp_path, monkeypatch, turns)

    assert not reminders and orch._phase2_stop_detail == ENDED_UNFINISHED


def test_reading_and_diagnosing_before_the_first_edit_is_not_counted(simple_library_book_model, tmp_path,
                                                                     monkeypatch):
    turns = [[_read(f"frontend/src/notes/n{n}.md")] if n % 2 else [_command(n)] for n in range(30)]
    turns.append([_edit(STYLES, 1)])

    orch, _, reminders = _run(simple_library_book_model, tmp_path, monkeypatch, turns)

    assert not reminders and orch._phase2_stop_detail == ENDED_UNFINISHED


def test_an_edit_after_the_reminder_resets_it_and_the_reminder_alone_changes_no_stop_reason(
        simple_library_book_model, tmp_path, monkeypatch):
    stretch = [[_command(n)] for n in range(13)]
    turns = _edits() + stretch + [[_edit(STYLES, 50)]] + [[_command(100 + n)] for n in range(13)]

    orch, _, reminders = _run(simple_library_book_model, tmp_path, monkeypatch, turns)

    assert len(reminders) == 2
    assert orch._phase2_stop_detail == ENDED_UNFINISHED and not orch._phase2_stop_detail.startswith("edit handoff")


def test_a_create_run_is_not_counted(simple_library_book_model, tmp_path, monkeypatch):
    orch, _, reminders = _run(simple_library_book_model, tmp_path, monkeypatch, _edits() + _testing_tail(),
                              modify=False)

    assert not reminders and not orch._phase2_stop_detail.startswith("edit handoff")


def test_only_a_path_reaches_a_new_file(tmp_path):
    files = {"README.md": "Run it, check it, test it: see main_api.py.\n",
             "backend/main_api.py": "from routers import order\nfrom . import billing\n",
             "backend/routers/order.py": "from .pricing import total\nimport services.tax_rules\n",
             "backend/billing.py": "", "backend/routers/pricing.py": "", "backend/services/tax_rules.py": "",
             "backend/services/__init__.py": "", "frontend/index.html": '<script src="./src/main.js"></script>\n',
             "frontend/src/main.js": "import './theme.css'\nimport Card from '@/components/Card'\n",
             "frontend/src/theme.css": "", "frontend/src/components/Card.jsx": "",
             "frontend/run.mjs": "import './check.mjs'\n", "frontend/check.mjs": "", "backend/test.py": ""}
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")

    reached = module.reached_new_files(str(tmp_path), {"README.md", "backend/main_api.py", "frontend/index.html"},
                                       {"backend/routers/order.py"})

    assert reached == {"backend/billing.py", "backend/routers/pricing.py", "backend/services/tax_rules.py",
                       "backend/services/__init__.py", "frontend/src/main.js", "frontend/src/theme.css",
                       "frontend/src/components/Card.jsx"}


def test_first_reads_for_the_next_task_are_not_counted(simple_library_book_model, tmp_path, monkeypatch):
    """After one edit the model reads 24 files it has not read since, eight a turn, then makes the next edit."""
    notes = [f"frontend/src/notes/n{n}.md" for n in range(24)]
    turns = _edits() + [[_read(path) for path in notes[i:i + 8]] for i in (0, 8, 16)] + [[_edit(PAGES[0], 99)]]

    orch, _, reminders = _run(simple_library_book_model, tmp_path, monkeypatch, turns)

    assert "/*edit99*/" in (tmp_path / PAGES[0]).read_text()
    assert not reminders and orch._phase2_stop_detail == ENDED_UNFINISHED


def test_reading_the_same_files_again_is_counted(simple_library_book_model, tmp_path, monkeypatch):
    # Scratch writes between the reads keep the inspection rule, which repeat reads feed, from firing first.
    turns = _edits() + [[_read(PAGES[n % 3])] if n % 2 else
                        [("write_file", {"path": f"frontend/td{n}.mjs", "content": "// probe\n"})] for n in range(60)]

    orch, calls, reminders = _run(simple_library_book_model, tmp_path, monkeypatch, turns)

    # The first read of each of the three pages is not counted; every later one is.
    assert calls == len(_edits()) + 3 + 24 and orch._phase2_stop_detail.startswith("edit handoff")
    assert len(reminders) == 1
