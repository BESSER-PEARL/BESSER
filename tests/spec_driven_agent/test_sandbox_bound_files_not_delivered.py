"""A file the agent wrote for its own use inside the run folder is not part of the app.

The run folder is a temporary ``besser_llm_*`` directory removed after the
run. A check script the agent wrote with that absolute path in it (``cd`` into
the run folder, then curl the test server) cannot run anywhere else, yet it
was delivered at the root of the download, exposing the server's directory
layout. A script that is meant to ship refers to its own location instead.
"""
import json

import pytest

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UsageTracker


def _orchestrator(model, workspace):
    class Client:
        model = "mock-model"
        usage = UsageTracker("mock-model")

        def chat(self, **kwargs):
            raise AssertionError("no LLM call expected")

    return LLMOrchestrator(llm_client=Client(), domain_model=model, output_dir=str(workspace),
                           enable_checkpointing=False)


def _written(orchestrator, *paths):
    orchestrator.tool_calls_log = [{"tool": "write_file", "input": {"path": p}, "success": True} for p in paths]


def _recipe(orchestrator, workspace):
    orchestrator._save_recipe("add order export", 1.0)
    return json.loads((workspace / ".besser_recipe.json").read_text(encoding="utf-8"))


def _check_script(workspace):
    return f"#!/bin/sh\ncd {workspace}\ncurl -s http://localhost:41234/order/\n"


def test_a_script_bound_to_the_run_folder_is_not_delivered(simple_library_book_model, tmp_path):
    workspace = tmp_path / "besser_llm_0123abcd_x1"
    workspace.mkdir()
    orchestrator = _orchestrator(simple_library_book_model, workspace)
    (workspace / "check_orders.sh").write_text(_check_script(workspace), encoding="utf-8")
    (workspace / "export.sh").write_text('#!/bin/sh\ncd "$(dirname "$0")"\npython export.py\n', encoding="utf-8")
    _written(orchestrator, "check_orders.sh", "export.sh")

    recipe = _recipe(orchestrator, workspace)

    assert not (workspace / "check_orders.sh").exists()
    assert (workspace / "export.sh").exists()
    assert recipe["scratch_files_removed"] == ["check_orders.sh"]
    assert "check_orders.sh" not in [entry["path"] for entry in recipe["output_files"]]


def test_a_path_to_a_folder_the_caller_chose_stays_valid(simple_library_book_model, tmp_path):
    workspace = tmp_path / "order_app"
    workspace.mkdir()
    orchestrator = _orchestrator(simple_library_book_model, workspace)
    (workspace / "check_orders.sh").write_text(_check_script(workspace), encoding="utf-8")
    _written(orchestrator, "check_orders.sh")

    assert _recipe(orchestrator, workspace)["scratch_files_removed"] == []
    assert (workspace / "check_orders.sh").exists()


def test_only_files_this_run_wrote_are_considered(simple_library_book_model, tmp_path):
    workspace = tmp_path / "besser_llm_0123abcd_x2"
    workspace.mkdir()
    (workspace / "seeded.sh").write_text(_check_script(workspace), encoding="utf-8")
    orchestrator = _orchestrator(simple_library_book_model, workspace)
    (workspace / "generated.cfg").write_text(_check_script(workspace), encoding="utf-8")
    orchestrator.executor._generator_files.add("generated.cfg")
    _written(orchestrator, "seeded.sh")

    assert _recipe(orchestrator, workspace)["scratch_files_removed"] == []
    assert (workspace / "seeded.sh").exists() and (workspace / "generated.cfg").exists()


def _run_folder_with(model, tmp_path, files, generated=()):
    workspace = tmp_path / "besser_llm_0123abcd_x3"
    (workspace / "backend").mkdir(parents=True)
    (workspace / "backend" / "main_api.py").write_text("app = None\n", encoding="utf-8")
    (workspace / "backend" / "sql_alchemy.py").write_text("Base = None\n", encoding="utf-8")
    orchestrator = _orchestrator(model, workspace)
    for rel, text in files.items():
        (workspace / rel).parent.mkdir(parents=True, exist_ok=True)
        (workspace / rel).write_text(text.format(root=workspace), encoding="utf-8")
    orchestrator.executor._generator_files.update(generated)
    _written(orchestrator, *files)
    return workspace, _recipe(orchestrator, workspace)


def test_app_files_naming_the_run_folder_are_kept_and_listed(simple_library_book_model, tmp_path):
    files = {
        "backend/settings.py": 'UPLOAD_DIR = r"{root}/backend/uploads"\n',
        "backend/storage.py": "from settings import UPLOAD_DIR\n",
        "README.md": "# Orders\n\nRun locally:\n\n    cd {root}/backend && uvicorn main_api:app\n",
        "backend/tests/test_orders.py": 'import sys\nsys.path.insert(0, r"{root}/backend")\n',
        "check_orders.sh": "#!/bin/sh\ncd {root}\ncurl -s http://localhost:41234/order/\n",
    }
    workspace, recipe = _run_folder_with(simple_library_book_model, tmp_path, files)

    assert recipe["scratch_files_removed"] == ["check_orders.sh"]
    kept = ["README.md", "backend/settings.py", "backend/tests/test_orders.py"]
    assert all((workspace / rel).exists() for rel in kept)
    assert recipe["temporary_path_files"] == kept


def test_a_helper_script_another_file_refers_to_is_kept(simple_library_book_model, tmp_path):
    files = {
        "seed.sh": "#!/bin/sh\ncd {root}/backend && python seed.py\n",
        "README.md": "Load sample data with ./seed.sh\n",
        "check.py": "import os\nos.chdir(r'{root}')\n",
        "run_checks.py": "import check\n",
    }
    workspace, recipe = _run_folder_with(simple_library_book_model, tmp_path, files)

    assert recipe["scratch_files_removed"] == []
    assert (workspace / "seed.sh").exists() and (workspace / "check.py").exists()
    assert recipe["temporary_path_files"] == ["check.py", "seed.sh"]


@pytest.mark.parametrize("rel,text", [
    pytest.param("app.py", 'from flask import Flask\napp = Flask(__name__)\nDB = "sqlite:///{root}/data.db"\n',
                 id="root-entry-point-of-another-stack"),
    pytest.param("export_orders.py", 'import sqlite3\ncon = sqlite3.connect(r"{root}/backend/app.db")\n',
                 id="root-tool-the-user-asked-for"),
    pytest.param("conftest.py", 'import sys\nsys.path.insert(0, r"{root}/backend")\n', id="root-conftest"),
    pytest.param("scripts/start.sh", "#!/bin/sh\ncd {root}/backend && uvicorn main_api:app\n",
                 id="shell-script-in-a-folder"),
])
def test_python_files_and_scripts_in_folders_are_never_deleted(simple_library_book_model, tmp_path, rel, text):
    workspace, recipe = _run_folder_with(simple_library_book_model, tmp_path, {rel: text})

    assert recipe["scratch_files_removed"] == []
    assert (workspace / rel).exists()
    assert recipe["temporary_path_files"] == [rel]


def test_an_unreferenced_root_check_script_is_removed(simple_library_book_model, tmp_path):
    files = {"verify_workflow.sh": "#!/bin/sh\ncd {root}\ncurl -s http://localhost:41234/\n"}
    workspace, recipe = _run_folder_with(simple_library_book_model, tmp_path, files)

    assert recipe["scratch_files_removed"] == ["verify_workflow.sh"]
    assert not (workspace / "verify_workflow.sh").exists()


def test_python_files_in_folders_are_kept_even_without_a_detected_backend(simple_library_book_model, tmp_path):
    workspace = tmp_path / "besser_llm_0123abcd_x4"
    workspace.mkdir()
    orchestrator = _orchestrator(simple_library_book_model, workspace)
    files = {"server/tests/test_orders.py": f"import sys\nsys.path.insert(0, r'{workspace}/server')\n",
             "scripts/check.py": f"import os\nos.chdir(r'{workspace}')\n"}
    for rel, text in files.items():
        (workspace / rel).parent.mkdir(parents=True, exist_ok=True)
        (workspace / rel).write_text(text, encoding="utf-8")
    _written(orchestrator, *files)

    recipe = _recipe(orchestrator, workspace)

    assert recipe["scratch_files_removed"] == []
    assert recipe["temporary_path_files"] == ["scripts/check.py", "server/tests/test_orders.py"]


# Run 2a886baa (b05-n1) delivered drive_workflow.py and probe_upload.json at the root of the
# download: the script loads .besser_probe.py, which is not delivered, and the JSON was a
# request body fed to the probe (`req POST /uploadeddocument/ @probe_upload.json`).
_DRIVE_WORKFLOW = '''#!/usr/bin/env python3
"""Drive the full quiz workflow against the running backend via _probe_api()."""
import importlib.util
import os


def _load_probe():
    root = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(root, ".besser_probe.py")
    spec = importlib.util.spec_from_file_location("besser_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P = _load_probe()
'''
_BODY = '{"documentType": "JSON", "filename": "quiz.json"}\n'


def _probe_run(model, tmp_path, files, fed=(), seeded=()):
    """``fed``: what probe_input_files read off the run's probe commands (tested below)."""
    workspace = tmp_path / "besser_llm_0123abcd_x5"
    (workspace / "backend").mkdir(parents=True)
    (workspace / "backend" / "main_api.py").write_text("app = None\n", encoding="utf-8")
    for rel, text in seeded:
        (workspace / rel).write_text(text, encoding="utf-8")
    orchestrator = _orchestrator(model, workspace)
    for rel, text in files.items():
        (workspace / rel).parent.mkdir(parents=True, exist_ok=True)
        (workspace / rel).write_text(text, encoding="utf-8")
    orchestrator.executor.probe_inputs = set(fed)
    _written(orchestrator, *files)
    return workspace, _recipe(orchestrator, workspace)


def test_a_script_that_loads_the_probe_and_the_body_fed_to_the_probe_are_not_delivered(
        simple_library_book_model, tmp_path):
    files = {"drive_workflow.py": _DRIVE_WORKFLOW, "probe_upload.json": _BODY}
    workspace, recipe = _probe_run(simple_library_book_model, tmp_path, files,
                                   fed=["probe_upload.json"])

    assert recipe["scratch_files_removed"] == ["drive_workflow.py", "probe_upload.json"]
    assert not (workspace / "drive_workflow.py").exists() and not (workspace / "probe_upload.json").exists()
    assert not {"drive_workflow.py", "probe_upload.json"} & {e["path"] for e in recipe["output_files"]}


def test_a_shell_script_running_the_probe_takes_the_fixture_only_it_names(simple_library_book_model, tmp_path):
    files = {"smoke.sh": "#!/bin/sh\npython .besser_probe.py req POST /book @book_body.json\n",
             "book_body.json": _BODY}
    workspace, recipe = _probe_run(simple_library_book_model, tmp_path, files)

    assert recipe["scratch_files_removed"] == ["smoke.sh", "book_body.json"]
    assert not (workspace / "book_body.json").exists()


@pytest.mark.parametrize("files,fed,kept", [
    pytest.param({"backend/smoke_probe.py": _DRIVE_WORKFLOW}, [], ["backend/smoke_probe.py"],
                 id="not-at-the-root"),
    pytest.param({"drive_workflow.py": _DRIVE_WORKFLOW, "run_all.py": "import drive_workflow\n"}, [],
                 ["drive_workflow.py", "run_all.py"], id="imported-by-another-file"),
    pytest.param({"probe_upload.json": _BODY, "backend/seed.py": "SEED = 'probe_upload.json'\n"},
                 ["probe_upload.json"], ["probe_upload.json"], id="a-body-the-app-reads"),
    pytest.param({"package.json": '{"name": "x"}\n'},
                 ["package.json"], ["package.json"], id="a-manifest"),
    pytest.param({"notes.md": "upload me\n"},
                 ["notes.md"], ["notes.md"], id="not-a-data-file"),
    pytest.param({"body.json": _BODY}, [], ["body.json"], id="fed-to-no-probe-command"),
])
def test_files_bound_to_the_probe_that_may_be_the_apps_are_kept(simple_library_book_model, tmp_path,
                                                                 files, fed, kept):
    workspace, recipe = _probe_run(simple_library_book_model, tmp_path, files, fed)

    assert recipe["scratch_files_removed"] == []
    assert all((workspace / rel).exists() for rel in kept)


def test_a_probe_script_the_run_did_not_write_is_kept(simple_library_book_model, tmp_path):
    workspace, recipe = _probe_run(simple_library_book_model, tmp_path, {},
                                   seeded=[("drive_workflow.py", _DRIVE_WORKFLOW)])

    assert recipe["scratch_files_removed"] == []
    assert (workspace / "drive_workflow.py").exists()


@pytest.mark.parametrize("command,cwd,expected", [
    ("python .besser_probe.py req POST /book @body.json", ".", {"body.json"}),
    ("python .besser_probe.py req POST /book '@body.json'", ".", {"body.json"}),
    # An upload may be the app's own data (a sample file the user asked for): never a body.
    ('python .besser_probe.py req POST /book/upload -F "file=@cover.png" -F "title=x"', ".", set()),
    ("python ../.besser_probe.py req POST /book @fixtures/b.json", "web_app", {"web_app/fixtures/b.json"}),
    ("python .besser_probe.py req POST /book @../../etc/passwd", ".", set()),
    ("curl -d @body.json http://localhost:8000/book", ".", set()),
    ("python .besser_probe.py req GET /book -H 'Authorization: Bearer x@y.z'", ".", set()),
    ("""python .besser_probe.py req POST /users/ '{"handle": "@users.json"}'""", ".", set()),
    ("python .besser_probe.py req POST /a @a.json && curl -d @other.json http://x/", ".", {"a.json"}),
    ("python .besser_probe.py req POST /a 'unclosed @a.json", ".", set()),
])
def test_probe_input_files_reads_bodies_and_uploads_of_probe_commands(command, cwd, expected):
    from besser.spec_driven_agent.agent.runbook import probe_input_files

    assert probe_input_files(command, cwd) == expected


def test_run_command_records_what_a_probe_command_reads(tmp_path):
    from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
    from besser.spec_driven_agent.execution.shell_session import ShellResult

    class Shell:
        cwd = ""

        def relative_cwd(self):
            return "."

        def run(self, command, **kwargs):
            return ShellResult(0, "", "", persistent=True)

    executor = ToolExecutor(str(tmp_path), allow_shell=True)
    executor._shell = Shell()
    for command in ("python .besser_probe.py req POST /uploadeddocument/ @probe_upload.json",
                    "curl -d @other.json http://localhost:8000/x"):
        assert executor._run_command({"command": command}).get("error") is None

    assert executor.probe_inputs == {"probe_upload.json"}


def test_a_script_that_loads_the_probe_by_the_run_folders_path_is_not_delivered(simple_library_book_model,
                                                                                 tmp_path):
    workspace = tmp_path / "besser_llm_0123abcd_x5"
    script = ("import importlib.util\n"
              f"spec = importlib.util.spec_from_file_location('p', r'{workspace}/.besser_probe.py')\n")
    workspace, recipe = _probe_run(simple_library_book_model, tmp_path, {"drive.py": script})

    assert recipe["scratch_files_removed"] == ["drive.py"]
    assert recipe["temporary_path_files"] == []
    assert not (workspace / "drive.py").exists()


# Review of 85400c861 (repro a_probe_bound_removal.py): app files that were sent to the probe, or
# that only mention it, were deleted from the delivered workspace.
_SEED_DEMO = ('"""Seed demo data. During the build it was run against `python .besser_probe.py up`."""\n'
              "import requests\n"
              "for title in ['Dune']:\n"
              "    requests.post('http://localhost:8000/books/', json={'title': title})\n")
_COMPUTED_NAME_LOADER = ("import pathlib\n"
                         "SEED = pathlib.Path(__file__).parent.parent / ('initial_' + 'catalog.json')\n")
_APP_FILES_NEAR_THE_PROBE = [
    pytest.param({"sample_books.csv": "title,author\nDune,Herbert\n"},
                 "python .besser_probe.py req POST /books/import -F file=@sample_books.csv",
                 id="a-sample-file-the-user-asked-for-uploaded-through-the-probe"),
    pytest.param({"seed_demo.py": _SEED_DEMO}, None, id="a-seed-script-whose-docstring-mentions-the-probe"),
    pytest.param({"users.json": "[]\n"}, """python .besser_probe.py req POST /users/ '{"handle": "@users.json"}'""",
                 id="an-at-sign-inside-a-json-body"),
]


@pytest.mark.parametrize("files,command", _APP_FILES_NEAR_THE_PROBE + [
    pytest.param({"initial_catalog.json": "[]\n", "backend/catalog.py": _COMPUTED_NAME_LOADER},
                 "python .besser_probe.py req POST /catalog/ @initial_catalog.json",
                 id="a-fixture-the-backend-loads-by-a-computed-name"),
])
def test_app_files_sent_to_or_mentioning_the_probe_are_delivered(simple_library_book_model, tmp_path,
                                                                files, command):
    from besser.spec_driven_agent.agent.runbook import probe_input_files

    fed = probe_input_files(command, ".") if command else set()
    workspace, recipe = _probe_run(simple_library_book_model, tmp_path, files, fed)

    assert recipe["scratch_files_removed"] == []
    assert all((workspace / rel).exists() for rel in files)


@pytest.mark.parametrize("files,command", _APP_FILES_NEAR_THE_PROBE)
def test_app_files_near_the_probe_are_delivered_beside_a_removed_probe_script(simple_library_book_model,
                                                                             tmp_path, files, command):
    from besser.spec_driven_agent.agent.runbook import probe_input_files

    fed = probe_input_files(command, ".") if command else set()
    workspace, recipe = _probe_run(simple_library_book_model, tmp_path,
                                   {"drive_workflow.py": _DRIVE_WORKFLOW, **files}, fed)

    assert recipe["scratch_files_removed"] == ["drive_workflow.py"]
    assert all((workspace / rel).exists() for rel in files)


def test_the_body_sent_to_the_probe_is_kept_when_no_probe_script_was_written(simple_library_book_model,
                                                                             tmp_path):
    workspace, recipe = _probe_run(simple_library_book_model, tmp_path, {"probe_upload.json": _BODY},
                                   fed=["probe_upload.json"])

    assert recipe["scratch_files_removed"] == []
    assert (workspace / "probe_upload.json").exists()


@pytest.mark.parametrize("rel,text,removed", [
    pytest.param("smoke.py", "import subprocess\nsubprocess.run(['python', '.besser_probe.py', 'up'])\n",
                 ["smoke.py"], id="runs-the-probe-in-a-subprocess"),
    pytest.param("smoke.py", "# uses .besser_probe.py\nimport subprocess\nsubprocess.run(['pytest'])\n",
                 [], id="names-it-in-a-comment"),
    pytest.param("seed.py", "import asyncio\n\n\nasync def main():\n    print('checked with .besser_probe.py')\n\n\n"
                 "asyncio.run(main())\n", [], id="prints-its-name-and-calls-asyncio-run"),
    pytest.param("smoke.py", "def broken(:\n    exec(open('.besser_probe.py').read())\n", [],
                 id="does-not-parse"),
    pytest.param("smoke.sh", "#!/bin/sh\n# built with .besser_probe.py\necho 'see .besser_probe.py'\n", [],
                 id="shell-comment-and-echo"),
    pytest.param("smoke.sh", "#!/bin/sh\npython3 ./.besser_probe.py up\n", ["smoke.sh"],
                 id="shell-runs-it"),
])
def test_a_script_is_removed_only_when_it_runs_the_probe(simple_library_book_model, tmp_path, rel, text, removed):
    workspace, recipe = _probe_run(simple_library_book_model, tmp_path, {rel: text})

    assert recipe["scratch_files_removed"] == removed
    assert (workspace / rel).exists() == (not removed)
