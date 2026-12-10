"""Source edits made from the shell, and new files nothing uses, are listed in the recipe.

Live evidence: an edit run patched debugging ``console.log`` lines into a page
from the shell, with a Python one-liner, and wrote a render-check script that
imports a package the app does not declare. Neither went through a write tool,
so nothing recorded them and both were delivered. They are listed as advisory,
never as a blocker; lock files and dependency manifests an install changes are not.
"""
import json
import re
from types import SimpleNamespace

from besser.spec_driven_agent.agent.tools import parse_tool_result
from besser.spec_driven_agent.execution.shell_session import ShellResult
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UsageTracker

PAGE = "frontend/src/pages/OrderDetail.jsx"
APP = "frontend/src/App.jsx"
CHECK = "frontend/rendercheck.mjs"
PAGE_TEXT = "export default function OrderDetail() {\n  return null\n}\n"
APP_TEXT = "import OrderDetail from './pages/OrderDetail'\n"
DEBUG_PATCH = "python3 -c \"open('{}','a').write('console.log(1)')\"".format
INSTALL = "npm install dayjs"


class _Shell:
    """The run's shell: ``run`` applies what the command would have done."""

    cwd = ""

    def __init__(self, workspace):
        self.workspace = workspace

    def relative_cwd(self):
        return "."

    def stop_processes(self, *args, **kwargs):
        pass

    def run(self, command, **kwargs):
        patched = re.match(r"python3 -c \"open\('([^']+)'", command)
        if patched:
            with open(self.workspace / patched.group(1), "a", encoding="utf-8") as handle:
                handle.write("console.log(1)\n")
        elif command == INSTALL:
            (self.workspace / "frontend" / "package.json").write_text('{"dependencies": {"dayjs": "1"}}')
            (self.workspace / "frontend" / "package-lock.json").write_text('{"lockfileVersion": 3, "x": 1}')
        elif command.startswith("cp "):
            source, target = command.split()[1:]
            (self.workspace / target).write_bytes((self.workspace / source).read_bytes())
        elif command.startswith("mv "):
            source, target = command.split()[1:]
            (self.workspace / source).rename(self.workspace / target)
        elif command.startswith("rm "):
            (self.workspace / command.split()[1]).unlink()
        return ShellResult(0, "", "", persistent=True)


def _workspace(tmp_path):
    for rel, text in ((PAGE, PAGE_TEXT), (APP, APP_TEXT), ("frontend/package.json", "{}"),
                      ("frontend/package-lock.json", '{"lockfileVersion": 3}')):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")


def _orchestrator(model, tmp_path, modify=True):
    class Client:
        model = "mock-model"
        usage = UsageTracker("mock-model")

        def chat(self, **kwargs):
            raise AssertionError("no LLM call expected")

    _workspace(tmp_path)
    orchestrator = LLMOrchestrator(llm_client=Client(), domain_model=model, output_dir=str(tmp_path),
                                   enable_checkpointing=False, enable_tracing=False, allow_shell_tools=True)
    orchestrator._modify_mode = modify
    orchestrator.executor._shell = _Shell(tmp_path)
    return orchestrator


def _call(orchestrator, name, **arguments):
    block = SimpleNamespace(id=f"call-{len(orchestrator.tool_calls_log)}", name=name, input=arguments)
    result = parse_tool_result(orchestrator._execute_single_tool(block, 0)["content"])
    assert not result.get("error"), result


def _recipe(orchestrator, tmp_path):
    orchestrator._save_recipe("make the order page nicer", 1.0)
    return json.loads((tmp_path / ".besser_recipe.json").read_text(encoding="utf-8"))


def test_a_shell_edit_and_an_unused_new_file_are_listed(simple_library_book_model, tmp_path):
    orchestrator = _orchestrator(simple_library_book_model, tmp_path)
    _call(orchestrator, "write_file", path=CHECK, content="import { JSDOM } from 'jsdom'\n")
    _call(orchestrator, "run_command", command=DEBUG_PATCH(PAGE))
    _call(orchestrator, "run_command", command=INSTALL)

    recipe = _recipe(orchestrator, tmp_path)

    assert recipe["shell_edited_files"] == [PAGE]
    assert recipe["unreferenced_new_files"] == [CHECK]
    assert not [issue for issue in recipe["validation_issues"] if PAGE in issue["message"]]


def test_a_tool_write_after_the_shell_edit_or_a_revert_is_not_listed(simple_library_book_model, tmp_path):
    orchestrator = _orchestrator(simple_library_book_model, tmp_path)
    _call(orchestrator, "run_command", command=f"cp {PAGE} frontend/page.bak")
    _call(orchestrator, "run_command", command=DEBUG_PATCH(PAGE))
    _call(orchestrator, "run_command", command=f"cp frontend/page.bak {PAGE}")
    _call(orchestrator, "run_command", command=DEBUG_PATCH(APP))
    _call(orchestrator, "read_file", path=APP)
    _call(orchestrator, "write_file", path=APP, content=APP_TEXT + "// themed\n")

    recipe = _recipe(orchestrator, tmp_path)

    assert recipe["shell_edited_files"] == []


def test_new_files_that_are_used_or_named_by_a_task_are_not_listed(simple_library_book_model, tmp_path):
    orchestrator = _orchestrator(simple_library_book_model, tmp_path)
    orchestrator.executor.set_tasks(["Add the frontend/src/theme.css stylesheet."])
    _call(orchestrator, "write_file", path="frontend/src/pages/OrderList.jsx", content="export default 1\n")
    _call(orchestrator, "read_file", path=APP)
    _call(orchestrator, "modify_file", path=APP, old_text=APP_TEXT,
          new_text=APP_TEXT + "import OrderList from './pages/OrderList'\n")
    _call(orchestrator, "write_file", path="frontend/src/theme.css", content="body {}\n")

    recipe = _recipe(orchestrator, tmp_path)

    assert recipe["unreferenced_new_files"] == []


def test_a_create_run_lists_no_unused_new_file(simple_library_book_model, tmp_path):
    """Every file of a new app is new, and entry points (a config, a Dockerfile) are named nowhere."""
    orchestrator = _orchestrator(simple_library_book_model, tmp_path, modify=False)
    _call(orchestrator, "write_file", path="frontend/vite.config.js", content="export default {}\n")

    assert _recipe(orchestrator, tmp_path)["unreferenced_new_files"] == []


def test_python_modules_imported_by_a_dotted_path_and_package_files_are_not_listed(simple_library_book_model,
                                                                                     tmp_path):
    (tmp_path / "backend" / "routers").mkdir(parents=True)
    (tmp_path / "backend" / "main_api.py").write_text("from routers import order\n", encoding="utf-8")
    (tmp_path / "backend" / "routers" / "order.py").write_text("router = None\n", encoding="utf-8")
    orchestrator = _orchestrator(simple_library_book_model, tmp_path)
    _call(orchestrator, "write_file", path="backend/routers/pricing.py", content="def total():\n    return 1\n")
    _call(orchestrator, "write_file", path="backend/services/__init__.py", content="")
    _call(orchestrator, "write_file", path="backend/services/tax_rules.py", content="RATE = 1\n")
    _call(orchestrator, "write_file", path="backend/tests/conftest.py", content="import pytest\n")
    _call(orchestrator, "read_file", path="backend/routers/order.py")
    _call(orchestrator, "write_file", path="backend/routers/order.py",
          content="from .pricing import total\nfrom services.tax_rules import RATE\nrouter = None\n")
    _call(orchestrator, "write_file", path="backend/discount_rules.py", content="RATE = 2\n")

    assert _recipe(orchestrator, tmp_path)["unreferenced_new_files"] == ["backend/discount_rules.py"]


def test_files_a_shell_command_created_renamed_or_deleted_are_among_the_changed_files(simple_library_book_model,
                                                                                    tmp_path):
    """A shell rename and a migration a command wrote were missing from the run's changed files."""
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import run_changes

    orchestrator = _orchestrator(simple_library_book_model, tmp_path)
    _call(orchestrator, "run_command", command="mv frontend/src/App.jsx frontend/src/Root.jsx")
    _call(orchestrator, "run_command", command=f"cp {PAGE} frontend/src/pages/Copy.jsx")
    _call(orchestrator, "run_command", command="cp frontend/package.json frontend/scratch.txt")
    _call(orchestrator, "run_command", command="rm frontend/scratch.txt")  # made and removed by commands

    recipe = _recipe(orchestrator, tmp_path)

    moved = [APP, "frontend/src/Root.jsx", "frontend/src/pages/Copy.jsx"]
    assert recipe["shell_added_or_removed_files"] == sorted(moved)
    assert recipe["shell_edited_files"] == []
    assert set(moved) <= set(run_changes(recipe)["changedFiles"])
    assert set(moved) <= set(recipe["history"][-1]["files_touched"])
