"""A single-page-app frontend item is not closed by server page templates, and the
harness's own items stay droppable after its check closed them.

A web app routed to a backend stack that names no frontend framework gets the React
item; when the run wrote server-rendered templates instead, those ``.html`` files closed
the React item as verified, and the agent's drop of it was refused as "already closed".
"""

from besser.BUML.metamodel.structural import Class, DomainModel, PrimitiveDataType, Property
from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning.target import WEB_APP, Target
from besser.spec_driven_agent.providers.llm_client import UsageTracker


class _MockClient:
    model = "mock-model"
    usage = UsageTracker("mock-model")

    def chat(self, system, messages, tools):  # pragma: no cover - never called
        raise AssertionError("never called")


def _orch(tmp_path, generator=None):
    book = Class(name="Book", attributes={Property(name="title", type=PrimitiveDataType("str"))})
    orch = LLMOrchestrator(llm_client=_MockClient(), domain_model=DomainModel(name="Library", types={book}),
                           output_dir=str(tmp_path))
    orch.target = Target(WEB_APP, "web app", True)
    orch._routed, orch._unsupported_stack = True, "Flask"
    orch._generator_used = generator
    return orch


def _write(tmp_path, rel, text=""):
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_server_templates_do_not_close_a_single_page_app_item(tmp_path):
    item = _orch(tmp_path)._frontend_checklist_task()
    _write(tmp_path, "templates/book_list.html", "<table></table>")
    assert not item["verify"]()
    _write(tmp_path, "frontend/package.json", "{}")
    assert item["verify"]()


def test_a_django_pages_item_still_closes_on_its_templates(tmp_path):
    item = _orch(tmp_path, generator="generate_django")._frontend_checklist_task()
    _write(tmp_path, "templates/book_list.html", "<table></table>")
    assert item["verify"]()


def test_an_item_the_harness_check_closed_can_still_be_dropped(tmp_path):
    ex = ToolExecutor(workspace=str(tmp_path))
    ex.set_tasks([{"text": "Create the frontend", "verify": lambda: True}, "Add a search box"])
    ex.autoclose_verified_tasks()
    assert ex._tasks[0]["done"]

    res = ex._task_list({"action": "drop", "id": 1, "reason": "the request asks for no JavaScript framework"})

    assert res["status"] == "dropped"
    assert ex._tasks[0]["dropped"] == "the request asks for no JavaScript framework"


def test_an_item_the_agent_closed_is_still_closed(tmp_path):
    ex = ToolExecutor(workspace=str(tmp_path))
    ex.set_tasks(["Add a search box"])
    ex._task_list({"action": "done", "id": 1})
    assert ex._task_list({"action": "drop", "id": 1, "reason": "x"})["error"] == "Task 1 is already closed."
