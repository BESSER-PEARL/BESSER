"""A non-web app is checked like a web app, and ships readable.

Live evidence (prod v8.6.1, run 0e794481, gpt-5.6-terra): "a local Windows 11
todo app" produced a Tkinter + SQLite desktop app. Lists, tags and people
could only be added (never edited or deleted), reminders were stored but
never fired, 87 statements were packed onto one line with semicolons, and
two buttons were cut off. Phase 3 reported none of it: the acceptance matrix
that measures a web app's entities does not read a native one.
"""

import json
import os
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from besser.BUML.metamodel.structural import (
    Class, DomainModel, PrimitiveDataType, Property,
)
from besser.spec_driven_agent.agent.prompt_builder import _target_rule
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning import requirements_ledger
from besser.spec_driven_agent.planning.agent_wiring import AGENT_DATA_KIND
from besser.spec_driven_agent.planning.target import Target
from besser.spec_driven_agent.providers.llm_client import UsageTracker

DESKTOP = Target("other", "Windows 11 desktop todo app", True)
CLI = Target("other", "Python CLI", False)
WEB = Target("web_app", "todo web app", True)

# Shape of the shipped run: statements joined with semicolons.
_DENSE = "def toggle(item):\n    done=item['status']!='DONE'; item['status']='DONE' if done else 'TODO'; return item\n"


class _OfflineClient:
    model = "mock-model"
    usage = UsageTracker("mock-model")

    def chat(self, *args, **kwargs):
        raise AssertionError("never called")


def _model():
    def entity(name):
        cls = Class(name=name)
        cls.attributes = {Property(name="id", type=PrimitiveDataType("int"), is_id=True)}
        return cls

    base = entity("Base")
    base.is_abstract = True
    return DomainModel(name="Todos", types={entity("TodoItem"), entity("Tag"), base})


def _orch(tmp_path, target):
    orch = LLMOrchestrator(llm_client=_OfflineClient(), domain_model=_model(), output_dir=str(tmp_path))
    orch._instructions = "a local Windows 11 todo app"
    orch.target = target
    return orch


# -- 1. Each entity of a non-web app is judged, and reported, never blocked --

TAG = "Users can create, view, edit and delete Tag records from the Windows 11 desktop todo app's screens."
TODO = "Users can create, view, edit and delete TodoItem records from the Windows 11 desktop todo app's screens."


def test_every_entity_of_a_desktop_app_is_judged(tmp_path):
    judged = _orch(tmp_path, DESKTOP)._requirements_to_judge()
    assert [(r["kind"], r["text"]) for r in judged] == [("entity_crud", TAG), ("entity_crud", TODO)]


def test_web_and_screenless_targets_get_no_entity_checks(tmp_path):
    # A web app's entities are measured by the acceptance matrix; a CLI has no screens.
    for target in (WEB, CLI, None):
        assert _orch(tmp_path, target)._requirements_to_judge() == []


def test_entity_checks_are_not_planned_as_user_requirements(tmp_path):
    orch = _orch(tmp_path, DESKTOP)
    orch._requirements = []  # the user's request stated nothing testable
    assert orch._requirements_for_validation() == []
    assert "create, view, edit and delete" not in orch._planner_instructions(orch._instructions)


def test_a_missing_entity_path_is_a_warning_not_a_blocker():
    from besser.spec_driven_agent.validation.issues import _classify_issue
    issues = requirements_ledger.ledger_issues([
        {"id": 1, "kind": "entity_crud", "status": "partial", "text": TAG, "note": "tags can only be added"},
        {"id": 2, "kind": "entity_crud", "status": "implemented", "text": TODO},
    ])
    assert issues == [f"entity coverage: {TAG} (partial) (tags can only be added)"]
    assert _classify_issue(issues[0]).severity == "warning"


def test_the_judge_step_reports_entity_gaps_as_warnings(tmp_path, monkeypatch):
    from besser.spec_driven_agent.validation.issues import _classify_issue
    orch = _orch(tmp_path, DESKTOP)
    orch._requirements = []
    seen = []

    def judge(requirements, digest, client, **kwargs):
        seen.extend(r["text"] for r in requirements)
        return [{"id": r["id"], "text": r["text"], "kind": r["kind"], "evidence": "", "note": "",
                 "status": "partial" if "Tag" in r["text"] else "implemented"} for r in requirements]

    monkeypatch.setattr(requirements_ledger, "judge_coverage", judge)
    monkeypatch.setattr(requirements_ledger, "verify_evidence", lambda verdicts, output_dir, *_: verdicts)
    issues = orch._collect_requirement_issues()
    assert seen == [TAG, TODO]
    assert [_classify_issue(i).severity for i in issues] == ["warning"]


# -- 2. LLM-written Python ships formatted -------------------------------------

needs_ruff = pytest.mark.skipif(not shutil.which("ruff"), reason="ruff is not installed")


def _write(tmp_path, rel, text):
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@needs_ruff
def test_llm_written_python_is_formatted_and_still_compiles(tmp_path):
    orch = _orch(tmp_path, DESKTOP)
    app = _write(tmp_path, "todo_app.py", _DENSE)
    orch.tool_calls_log = [{"tool": "write_file", "input": {"path": "todo_app.py"}, "success": True}]
    orch._format_python_output()
    text = app.read_text(encoding="utf-8")
    assert ";" not in text
    compile(text, "todo_app.py", "exec")
    assert not orch._format_notes


@needs_ruff
def test_generator_files_edited_files_and_modify_runs_keep_their_layout(tmp_path):
    orch = _orch(tmp_path, DESKTOP)
    scaffold = _write(tmp_path, "backend/main_api.py", _DENSE)
    orch.executor._generator_files.add("backend/main_api.py")
    orch.tool_calls_log = [{"tool": "write_file", "input": {"path": "backend/main_api.py"}, "success": True}]
    orch._format_python_output()
    assert scaffold.read_text(encoding="utf-8") == _DENSE

    edited = _write(tmp_path, "edited.py", _DENSE)
    orch.tool_calls_log = [{"tool": "modify_file", "input": {"path": "edited.py"}, "success": True}]
    orch._format_python_output()
    assert edited.read_text(encoding="utf-8") == _DENSE

    user_file = _write(tmp_path, "user_code.py", _DENSE)
    orch.tool_calls_log = [{"tool": "write_file", "input": {"path": "user_code.py"}, "success": True}]
    orch._modify_mode = True
    orch._format_python_output()
    assert user_file.read_text(encoding="utf-8") == _DENSE


def test_missing_ruff_is_reported_not_silent(tmp_path, monkeypatch):
    orch = _orch(tmp_path, DESKTOP)
    _write(tmp_path, "todo_app.py", _DENSE)
    orch.tool_calls_log = [{"tool": "write_file", "input": {"path": "todo_app.py"}, "success": True}]
    monkeypatch.setattr(shutil, "which", lambda name: None)
    orch._format_python_output()
    from besser.spec_driven_agent.validation.issues import _classify_issue
    assert [_classify_issue(n).severity for n in orch._format_notes] == ["warning"]
    assert "ruff format did not run" in orch._format_notes[0]


@needs_ruff
def test_a_path_outside_the_workspace_is_never_formatted(tmp_path):
    outside = tmp_path.parent / f"{tmp_path.name}-outside.py"
    outside.write_text(_DENSE, encoding="utf-8")
    try:
        orch = _orch(tmp_path, DESKTOP)
        orch.tool_calls_log = [{"tool": "write_file", "input": {"path": f"../{outside.name}"}, "success": True},
                               {"tool": "write_file", "input": {"path": str(outside)}, "success": True}]
        orch._format_python_output()
        assert outside.read_text(encoding="utf-8") == _DENSE
    finally:
        os.remove(outside)


def test_a_formatter_that_empties_its_file_costs_no_code(tmp_path, monkeypatch):
    """What ruff does on a full disk: it truncates the file, then cannot write it."""
    from besser.spec_driven_agent.validation import toolchain

    app = _write(tmp_path, "app.py", _DENSE)
    app.chmod(0o755)
    monkeypatch.setattr(shutil, "which", lambda name: "ruff")

    def full_disk(argv, *, cwd, **_kwargs):
        open(os.path.join(cwd, "app.py"), "w").close()
        return subprocess.CompletedProcess(argv, 2, "", "error: Failed to write app.py: No space left on device")

    monkeypatch.setattr(toolchain, "run_bounded", full_disk)
    notes = toolchain.format_python_files(str(tmp_path), ["app.py"])
    assert app.read_text(encoding="utf-8") == _DENSE
    assert len(notes) == 1 and "No space left" in notes[0]
    assert app.stat().st_mode & 0o777 == 0o755


# -- 4. The non-web rule -------------------------------------------------------

def test_non_web_rule_asks_for_visible_controls_and_nothing_unrequested():
    rule = _target_rule(DESKTOP)
    assert "visible at the default window size" in rule
    assert "default window size" not in _target_rule(CLI)
    # Installers and data-folder policy are features: built only when asked for.
    assert "PyInstaller" not in rule and "LOCALAPPDATA" not in rule


def test_no_entity_checks_when_a_besser_generator_built_the_base(tmp_path):
    # Live: an agent-only run (generate_baf) got three "entity coverage" warnings.
    orch = _orch(tmp_path, DESKTOP)
    orch._generator_used = "generate_baf"
    assert orch._requirements_to_judge() == []


# -- A class model + an agent model: the agent must use the model's data -------
#
# Live (2026-10-30): "build my task assistant chatbot" on a class model + agent
# model shipped the BAF scaffold alone in 7 seconds; its add_task intent replied
# with canned text. The web and desktop runs wired their chat to the tasks.

def _agent():
    from besser.BUML.metamodel.state_machine.agent import Agent, Intent
    agent = Agent("TaskAssistant")
    for name in ("greet", "add_task", "list_tasks"):
        agent.intents.append(Intent(name=name, training_sentences=[name]))
    agent.new_state(name="idle", initial=True)
    return agent


def _agent_orch(tmp_path, files):
    for rel, text in files.items():
        _write(tmp_path, rel, text)
    return LLMOrchestrator(llm_client=_OfflineClient(), domain_model=_model(), agent_model=_agent(),
                           output_dir=str(tmp_path))


def _agent_task(orch):
    return [t for t in orch._deterministic_gap_tasks()
            if isinstance(t, str) and "Connect the TaskAssistant agent" in t]


def _agent_requirement(orch):
    return [r for r in orch._requirements_to_judge() if r["kind"] == AGENT_DATA_KIND]


def test_a_create_run_with_an_agent_and_a_class_model_gets_the_task(tmp_path):
    # Whatever the scaffold holds: whether the agent uses the data is the judge's
    # call. A name match passed shell bots whose classes were Message or User.
    orch = _agent_orch(tmp_path, {"baf/TaskAssistant.py": "from models import TodoItem\n"})
    assert _agent_task(orch)


def test_a_modify_run_is_judged_but_not_given_the_task_again(tmp_path):
    orch = _agent_orch(tmp_path, {})
    orch._modify_mode = True
    assert not _agent_task(orch)
    assert _agent_requirement(orch)


def test_the_judge_checks_the_agent_on_a_baf_scaffold(tmp_path):
    # The live failure was a generate_baf run, where entity checks are skipped.
    orch = _agent_orch(tmp_path, {})
    orch._generator_used = "generate_baf"
    [requirement] = _agent_requirement(orch)
    assert "TaskAssistant agent" in requirement["text"]
    assert "add_task ('add_task')" in requirement["text"]
    assert "Base, Tag, TodoItem records" in requirement["text"]


def test_no_agent_task_or_requirement_without_an_agent_model(tmp_path):
    orch = _orch(tmp_path, DESKTOP)
    assert not [t for t in orch._deterministic_gap_tasks() if "agent" in str(t).lower()]
    assert not [r for r in orch._requirements_to_judge() if r["kind"] == AGENT_DATA_KIND]


# A class + GUI project can hold an agent diagram that no screen uses. Like the
# editor's own web app generation, the web app includes an agent only when a
# screen uses it, and the checklist does not ask to connect it to the data. The
# agent stays in the run, so a request that targets it (a chatbot, generate_baf)
# still has it.

def _gui(with_agent: bool):
    from besser.BUML.metamodel.gui import GUIModel, Module, Screen, Text
    from besser.BUML.metamodel.gui.dashboard import AgentComponent

    elements = {Text(name="intro", content="Tasks", description="")}
    if with_agent:
        elements.add(AgentComponent(name="chat", agent_name="TaskAssistant"))
    screen = Screen(name="Home", description="", view_elements=elements, is_main_page=True)
    return GUIModel(name="Tasks", package="tasks", versionCode="1", versionName="1",
                    modules={Module(name="Main", screens={screen})}, description="")


def _web_model():
    # _model() has a class named Base, which the SQLAlchemy generator refuses.
    task = Class(name="Task")
    task.attributes = {Property(name="id", type=PrimitiveDataType("int"), is_id=True),
                       Property(name="title", type=PrimitiveDataType("str"))}
    return DomainModel(name="Tasks", types={task})


@pytest.mark.parametrize("screen_uses_agent", [False, True])
def test_the_web_app_ships_the_agent_only_when_a_screen_uses_it(tmp_path, screen_uses_agent):
    from besser.spec_driven_agent.agent.tool_executor import ToolExecutor

    executor = ToolExecutor(workspace=str(tmp_path), domain_model=_web_model(),
                            gui_model=_gui(screen_uses_agent), agent_model=_agent())
    assert executor.execute_typed("generate_web_app", {}).payload["status"] == "ok"
    assert (tmp_path / "web_app" / "agents").is_dir() is screen_uses_agent


# Personalizing the agent's texts is an extra: OpenAI refusing it must not cost the run its web app.

FRENCH = {"presentation": {"agentLanguage": "french"}, "content": {"adaptContentToUserProfile": True},
          "system": {"agentPlatform": "streamlit"}, "userProfileModel": {"name": "p"}}


@pytest.fixture
def openai_calls(monkeypatch):
    """The key of each personalization call; ``answer.check`` may refuse one."""
    from besser.generators.agents import agent_personalization

    calls = []

    def answer(system_prompt, user_prompt, model=None, openai_api_key=None, config=None):
        calls.append(openai_api_key)
        answer.check(len(calls))
        lines = [line for line in user_prompt.splitlines() if line[:1].isdigit()]
        return "\n".join(f"{i}. bonjour {i}" for i, _ in enumerate(lines, 1))

    answer.check = lambda number: None
    monkeypatch.setattr(agent_personalization, "call_openai_chat", answer)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return SimpleNamespace(keys=calls, answer=answer)


def _talking_agent():
    from besser.BUML.metamodel.state_machine.agent import AgentReply
    from besser.BUML.metamodel.state_machine.state_machine import Body
    agent = _agent()
    agent.states[0].set_body(Body("hello", actions=[AgentReply("How can I help?")]))
    return agent


def _personalized_web_app(tmp_path, **kwargs):
    from besser.spec_driven_agent.agent.tool_executor import ToolExecutor

    executor = ToolExecutor(workspace=str(tmp_path), domain_model=_web_model(), gui_model=_gui(True),
                            agent_model=_talking_agent(), agent_config=FRENCH, **kwargs)
    result = executor.execute_typed("generate_web_app", {}).payload
    text = "\n".join(p.read_text("utf-8") for p in sorted((tmp_path / "web_app").rglob("*"))
                     if p.is_file() and p.suffix in (".py", ".json", ".yaml", ".txt", ".js", ".env", ".yml"))
    return result, text, executor


def test_the_runs_own_openai_key_personalizes_the_agent_and_is_not_written(tmp_path, openai_calls):
    result, text, executor = _personalized_web_app(tmp_path, openai_api_key="sk-run")
    assert result["status"] == "ok" and "note" not in result
    assert openai_calls.keys and set(openai_calls.keys) == {"sk-run"}
    assert "bonjour 1" in text and "How can I help?" not in text
    assert "sk-run" not in str(executor.agent_config)
    assert not [p for p in tmp_path.rglob("*") if p.is_file() and b"sk-run" in p.read_bytes()]


def test_without_a_key_the_web_app_ships_the_agent_as_modeled_and_says_so(tmp_path, openai_calls):
    result, text, _ = _personalized_web_app(tmp_path)
    assert result["status"] == "ok", result
    assert openai_calls.keys == []
    assert "How can I help?" in text and "streamlit" in text  # the rest of its config still counts
    assert "personalization" in result["note"] and "OpenAI key" in result["note"]


@pytest.mark.parametrize("refused_call", [1, 2])
def test_a_refused_personalization_leaves_no_half_translated_agent(tmp_path, openai_calls, monkeypatch, refused_call):
    from besser.llm.environment_key import EnvironmentKeyRefused

    def check(number):
        if number >= refused_call:
            raise EnvironmentKeyRefused("AI usage limit reached.")

    openai_calls.answer.check = check
    monkeypatch.setenv("OPENAI_API_KEY", "server")
    result, text, executor = _personalized_web_app(tmp_path)
    assert result["status"] == "ok", result
    assert "How can I help?" in text and "bonjour" not in text
    assert executor.agent_model.intents[0].training_sentences == ["greet"]
    assert "AI usage limit reached." in result["note"]


def test_a_failed_openai_call_is_reported_without_its_text(tmp_path, openai_calls):
    def check(number):
        raise ValueError("Incorrect API key provided: sk-r**un")

    openai_calls.answer.check = check
    result, _, _ = _personalized_web_app(tmp_path, openai_api_key="sk-run")
    assert result["status"] == "ok", result
    assert "personalization" in result["note"] and "sk-r" not in str(result)


def test_an_incomplete_translation_leaves_the_agent_as_modeled(tmp_path, openai_calls, monkeypatch):
    from besser.generators.agents import agent_personalization

    monkeypatch.setattr(agent_personalization, "call_openai_chat", lambda *a, **k: "1. bonjour")
    result, text, _ = _personalized_web_app(tmp_path, openai_api_key="sk-run")
    assert result["status"] == "ok" and "personalization" in result["note"]
    assert "bonjour" not in text


def test_a_failure_that_is_not_the_personalization_still_fails(tmp_path, openai_calls, monkeypatch):
    from besser.generators.web_app import WebAppGenerator

    def fail(self):
        raise ValueError("no pages")

    monkeypatch.setattr(WebAppGenerator, "generate", fail)
    from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
    executor = ToolExecutor(workspace=str(tmp_path), domain_model=_web_model(), gui_model=_gui(True),
                            agent_model=_talking_agent(), agent_config=FRENCH, openai_api_key="sk-run")
    assert "no pages" in str(executor.execute_typed("generate_web_app", {}).payload["error"])
    assert not (tmp_path / "web_app").exists()


def _web_app_orch(tmp_path, generated_with_agent):
    """A run whose web app was generated with or without the agent, on disk."""
    orch = LLMOrchestrator(llm_client=_OfflineClient(), domain_model=_web_model(), agent_model=_agent(),
                           gui_model=_gui(generated_with_agent), output_dir=str(tmp_path),
                           enable_checkpointing=False, enable_tracing=False, enable_import_smoke_check=False,
                           enable_toolchain_validation=False)
    assert json.loads(orch.executor.execute("generate_web_app", {}))["status"] == "ok"
    orch._generator_used = "generate_web_app"
    return orch


def _left_out(issues):
    return [i for i in issues if str(getattr(i, "message", i)).startswith("agent left out:")]


def test_an_agent_left_out_of_the_web_app_is_a_warning_in_the_run_summary(tmp_path):
    from besser.spec_driven_agent.validation.issues import _classify_issue
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import build_verification_report

    [note] = _left_out(_web_app_orch(tmp_path, generated_with_agent=False)._collect_validation_issues())
    assert "TaskAssistant" in note.message
    assert note.severity == "warning" and _classify_issue(note.message).severity == "warning"
    report = build_verification_report({"validation_issues": [{"severity": "warning", "message": note.message}]})
    [item] = report.notVerified
    assert "TaskAssistant" in item.what and "agent component" in item.what


@pytest.mark.parametrize("generated_with_agent,gui_now_uses_agent,reported", [
    (False, False, True), (True, True, False),
    # A modify run edits the GUI model but does not regenerate the web app: the files decide.
    (False, True, True), (True, False, False),
])
def test_the_left_out_agent_notice_follows_the_web_app_on_disk(tmp_path, generated_with_agent, gui_now_uses_agent,
                                                               reported):
    orch = _web_app_orch(tmp_path, generated_with_agent)
    orch.gui_model = _gui(gui_now_uses_agent)
    assert bool(_left_out(orch._agent_left_out_issues())) is reported


def test_the_left_out_agent_notice_covers_a_web_app_generated_by_a_tool_call(tmp_path):
    orch = _web_app_orch(tmp_path, generated_with_agent=False)
    orch._generator_used = "generate_fastapi_backend"
    assert not orch._agent_left_out_issues()
    orch.tool_calls_log.append({"turn": 3, "tool": "generate_web_app", "input": {}, "success": True})
    assert _left_out(orch._agent_left_out_issues())


def _gui_agent_orch(tmp_path, screen_uses_agent, **kwargs):
    return LLMOrchestrator(llm_client=_OfflineClient(), domain_model=_model(), agent_model=_agent(),
                           gui_model=_gui(screen_uses_agent), output_dir=str(tmp_path), **kwargs)


def test_an_agent_no_screen_uses_gets_no_task_and_no_judge_check(tmp_path):
    orch = _gui_agent_orch(tmp_path, screen_uses_agent=False)
    assert not _agent_task(orch)
    assert not _agent_requirement(orch)


def test_an_agent_a_screen_uses_gets_the_task(tmp_path):
    orch = _gui_agent_orch(tmp_path, screen_uses_agent=True)
    assert _agent_task(orch)
    assert _agent_requirement(orch)


def test_a_run_that_targets_the_agent_gets_the_task_next_to_any_gui(tmp_path):
    orch = _gui_agent_orch(tmp_path, screen_uses_agent=False, primary_kind="agent")
    assert _agent_task(orch)
    assert _agent_requirement(orch)


@pytest.mark.parametrize("field", ["_generator_used", "target_generator"])
def test_a_baf_run_next_to_a_gui_gets_the_task(tmp_path, field):
    # A class-primary project asking for "the chatbot": keyword routing picks
    # generate_baf, so the agent is the app even though no screen uses it.
    orch = _gui_agent_orch(tmp_path, screen_uses_agent=False)
    setattr(orch, field, "generate_baf")
    assert _agent_task(orch)
    assert _agent_requirement(orch)


def test_an_agent_that_never_uses_the_data_is_a_blocker():
    from besser.spec_driven_agent.validation.issues import _classify_issue
    verdict = {"id": 4, "text": "The TaskAssistant agent handles ...", "kind": AGENT_DATA_KIND,
               "status": "missing", "note": "add_task only replies 'Task added!'"}
    [issue] = requirements_ledger.ledger_issues([verdict])
    assert _classify_issue(issue).severity == "blocker"


def test_an_import_is_not_evidence_that_the_agent_uses_the_data(tmp_path):
    _write(tmp_path, "bot.py", "from models import TodoItem\n\ndef add(session):\n    TodoItem.create(title=session.message)\n")
    base = {"id": 1, "text": "agent uses data", "kind": AGENT_DATA_KIND, "status": "implemented"}
    cited = lambda line: requirements_ledger.verify_evidence([dict(base, evidence=f"bot.py: {line}")], str(tmp_path))
    assert cited("from models import TodoItem")[0]["status"] == "unverified"
    assert cited("TodoItem.create(title=session.message)")[0]["status"] == "implemented"


def test_a_linked_parent_directory_is_never_formatted(tmp_path):
    # Review: the model writes pkg/x.py, then swaps pkg for a link to outside.
    from besser.spec_driven_agent.validation.toolchain import format_python_files
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x.py").write_text(_DENSE, encoding="utf-8")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    try:
        os.symlink(outside, workspace / "pkg", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")
    assert format_python_files(str(workspace), ["pkg/x.py"]) == []
    assert (outside / "x.py").read_text(encoding="utf-8") == _DENSE


def test_native_ui_markup_reaches_the_judge(tmp_path):
    # Live (2026-10-31, WPF run): MainWindow.xaml held the Delete button, the
    # judge never saw it, and a correct requirement was reported unverified.
    for rel in ("MainWindow.xaml", "Views/Main.axaml", "qml/Main.qml",
                "app/src/main/res/layout/activity_main.xml", "app/src/main/res/layout-land/row.xml",
                "app/src/main/AndroidManifest.xml", "pom.xml"):
        _write(tmp_path, rel, "<Button Content=\"Delete\"/>\n")
    seen = set(requirements_ledger._source_files(str(tmp_path)))
    assert {"MainWindow.xaml", "Views/Main.axaml", "qml/Main.qml",
            "app/src/main/res/layout/activity_main.xml", "app/src/main/res/layout-land/row.xml"} <= seen
    assert "app/src/main/AndroidManifest.xml" not in seen and "pom.xml" not in seen


def test_an_agent_next_to_a_gui_of_another_class_diagram_gets_no_task(tmp_path):
    """quizapplication@57f1cea: the GUI bound to another class diagram is left out of the run; the
    unrelated Library_Agent must not become the app's agent because the run then has no GUI model."""
    orch = LLMOrchestrator(llm_client=_OfflineClient(), domain_model=_model(), agent_model=_agent(),
                           output_dir=str(tmp_path), gui_left_out=True)
    assert not _agent_task(orch)
    assert not _agent_requirement(orch)
    orch.primary_kind = "agent"
    assert _agent_task(orch)
