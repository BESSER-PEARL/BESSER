"""A modify run is shown the runtime runbook only when its work reaches the backend.

The runbook tells the model to boot the server and exercise every entity and
action. On an edit that only restyles the frontend, that procedure is work
nobody asked for: the model booted the backend and wrote its own render-check
scripts instead of finishing. Such a run gets one line pointing to validate_app.
"""
import pytest

from besser.BUML.metamodel.structural import Class, DomainModel
from besser.spec_driven_agent.agent.prompt_builder import RUNBOOK_POINTER, build_system_prompt
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning.model_change import ModelChange
from besser.spec_driven_agent.providers.llm_client import UsageTracker

RUNBOOK = "## Runtime verification"
FRONTEND_TASK = "Restyle frontend/src/pages/OrderList.jsx with the shared card classes."
BACKEND_TASK = "Return the order total from backend/routers/order.py."


class _Client:
    def __init__(self):
        self.usage = UsageTracker("mock-model")

    def chat(self, **kwargs):  # pragma: no cover - no LLM call expected
        raise AssertionError("no LLM call expected")


def _orchestrator(tmp_path, modify=True):
    (tmp_path / "backend").mkdir()
    (tmp_path / "backend" / "main_api.py").write_text("app = None\n", encoding="utf-8")
    (tmp_path / "backend" / "sql_alchemy.py").write_text("", encoding="utf-8")
    (tmp_path / "frontend" / "src" / "pages").mkdir(parents=True)
    (tmp_path / "frontend" / "src" / "pages" / "OrderList.jsx").write_text("export default 1\n", encoding="utf-8")
    orch = LLMOrchestrator(
        llm_client=_Client(),
        domain_model=DomainModel(name="Shop", types={Class(name="Order")}),
        output_dir=str(tmp_path), enable_tracing=False, enable_checkpointing=False,
        enable_toolchain_validation=False, allow_shell_tools=True,
    )
    orch._modify_mode = modify
    return orch


def test_a_frontend_only_edit_gets_one_line_instead_of_the_runbook(tmp_path):
    orch = _orchestrator(tmp_path)

    prompt = orch._build_system_prompt("make the order list nicer", gap_tasks=[FRONTEND_TASK])

    assert RUNBOOK not in prompt
    assert RUNBOOK_POINTER in prompt
    assert not (tmp_path / ".besser_probe.py").exists()


@pytest.mark.parametrize("scope", ["backend task", "fix run", "model change", "model sync",
                                   "carried blocker", "opening blocker", "no checklist"])
def test_backend_work_keeps_the_runbook(tmp_path, scope):
    orch = _orchestrator(tmp_path)
    tasks, issues = [FRONTEND_TASK], []
    if scope == "backend task":
        tasks = [FRONTEND_TASK, {"text": BACKEND_TASK}]
    elif scope == "fix run":
        orch._is_fix_run = True
    elif scope == "model change":
        orch._model_change = ModelChange("small", "full_model", 0.0, (), ("Order.total",),
                                         changes=("Order gains total",))
    elif scope == "model sync":
        orch._model_sync_classes = [{"name": "Invoice"}]
    elif scope == "carried blocker":
        orch._seed_unresolved_issues = ["Unresolved from the previous run: application startup: boom"]
    elif scope == "opening blocker":
        issues = ["application startup: backend/main_api.py fails to import"]
    else:
        tasks = None

    prompt = orch._build_system_prompt("make the order list nicer", scoped_issues=issues, gap_tasks=tasks)

    assert RUNBOOK in prompt and RUNBOOK_POINTER not in prompt
    assert (tmp_path / ".besser_probe.py").exists()


def test_a_create_run_keeps_the_runbook_whatever_its_tasks(tmp_path):
    orch = _orchestrator(tmp_path, modify=False)

    prompt = orch._build_system_prompt("build a shop", gap_tasks=[FRONTEND_TASK])

    assert RUNBOOK in prompt


def test_the_create_prompt_is_byte_identical(tmp_path):
    """The new argument has no effect outside a modify run."""
    (tmp_path / "main_api.py").write_text("app = None\n", encoding="utf-8")
    (tmp_path / "sql_alchemy.py").write_text("", encoding="utf-8")
    common = dict(domain_model=DomainModel(name="Shop", types={Class(name="Order")}), gui_model=None,
                  agent_model=None, inventory="", instructions="build a shop", max_turns=10,
                  allow_shell=True, output_dir=str(tmp_path))

    assert (build_system_prompt(**common)
            == build_system_prompt(**common, runbook_in_scope=False)
            == build_system_prompt(**common, runbook_in_scope=True))
