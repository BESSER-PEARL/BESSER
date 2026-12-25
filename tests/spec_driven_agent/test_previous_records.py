"""An edit run starts the edited app on the records that the previous version saved.

"add a due date and a list of overdue loans" ended "completed" with an app that answered 500 to every request on the
loans of the user (25 December 2026): each check of a run starts on an empty database.
"""
import importlib.util
import shutil

import pytest

from besser.BUML.metamodel.structural import Class, DateType, DomainModel, Property, StringType
from besser.generators.backend import BackendGenerator
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.state.api_workflows import save_workflows
from besser.spec_driven_agent.validation.api_probe import probe_api_scenario
from besser.spec_driven_agent.validation.issues import _classify_issue, is_completion_issue, is_not_confirmed
from besser.spec_driven_agent.validation.user_wording import user_sentence
from tests.spec_driven_agent.shelf_app import generate_backend
from tests.spec_driven_agent.test_modify_model_sync import _DeltaClient, _neutralise_modify_phases

pytest.importorskip("alembic")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

ADD_LOAN = [{"method": "POST", "path": "/loan/", "json": {"borrower": "Ana"}, "expected_status": 200},
            {"method": "GET", "path": "/loan/{{0.id}}/", "expected_status": 200}]


def _library(borrower="borrower", **due_date):
    due = {Property("dueDate", DateType, **due_date)} if due_date else set()
    return DomainModel("Library", types={Class("Loan", attributes={Property(borrower, StringType), *due})})


def _app(folder, **change):
    model = _library(**change)
    BackendGenerator(model, output_dir=str(folder / "backend")).generate()
    return model


@pytest.fixture
def edited(tmp_path):
    """A run that edits an app whose workflow, which adds a loan, passed on the version before."""
    orch = LLMOrchestrator(
        llm_client=_DeltaClient([]), domain_model=_app(tmp_path), output_dir=str(tmp_path), enable_tracing=False,
        enable_checkpointing=False, enable_toolchain_validation=False, enable_import_smoke_check=True)
    orch._modify_mode = True
    orch._seed_workflows = [{"scenario_id": "lend", "scenario": {"requests": ADD_LOAN, "backend": None},
                             "status": "passed"}]
    assert orch._replay_on_previous_version() == {}
    assert orch._previous_records["requests"] == [{"method": "GET", "path": "/loan/"}]
    return orch, tmp_path


@pytest.mark.parametrize("edited_by_hand", [False, True])
def test_a_whole_edit_run_checks_the_app_on_the_records_of_the_version_before(tmp_path, monkeypatch, edited_by_hand):
    """The records are saved before the model sync and the regeneration change the app, and used after them."""
    generate_backend(tmp_path, _library())
    save_workflows(str(tmp_path), [{"scenario_id": "lend", "scenario": {"requests": ADD_LOAN, "backend": None},
                                    "status": "passed"}])
    client = _DeltaClient([], new_attributes=[{"class": "Loan", "name": "dueDate", "type": "date"}])
    orch = LLMOrchestrator(
        llm_client=client, domain_model=_library(), output_dir=str(tmp_path), previous_domain_model=_library(),
        enable_tracing=True, enable_checkpointing=False, enable_toolchain_validation=False,
        enable_import_smoke_check=True)
    _neutralise_modify_phases(monkeypatch, orch)
    orch._seed_generator_used, orch._seed_output_files = "generate_fastapi_backend", set()
    if edited_by_hand:
        monkeypatch.setattr(orch, "_run_phase2", lambda *args, **kwargs: _app(tmp_path, is_optional=False))

    orch.modify("Add a due date")

    found = [issue for issue in orch._validation_issues if "the records that its previous version saved" in issue.message]
    assert [issue.severity for issue in found] == (["blocker"] if edited_by_hand else [])
    [report] = [report for (_, name), report in orch._seed_replay_reports.items() if name.startswith("records")]
    if not edited_by_hand:
        assert report["responses"][0]["json"] == [{"id": 1, "borrower": "Ana", "dueDate": None}]


def test_the_edited_app_lists_the_records_of_the_version_before(edited):
    orch, folder = edited
    assert orch._previous_records_issues([]) == []  # the database models are the same
    _app(folder, is_optional=True)

    assert orch._previous_records_issues([]) == []
    [report] = orch._seed_replay_reports.values()
    assert [response["json"] for response in report["responses"]] == [
        [{"id": 1, "borrower": "Ana", "dueDate": None}]]


def test_an_edited_app_that_does_not_start_on_them_is_a_regression(edited):
    orch, folder = edited
    _app(folder, is_optional=False)

    [message] = orch._previous_records_issues([])
    assert message.startswith("regression: the app does not work with the records that its previous version saved: ")
    assert "Loan.dueDate is new and required, and 1 record has no value for it" in message
    assert is_completion_issue(_classify_issue(message)) and _classify_issue(message).severity == "blocker"
    assert user_sentence(message) == "The app does not work with the records that its previous version saved."
    # The user asked for it: the app says so when it starts, and the run in its summary.
    orch._model_sync["without_value"] = ["Loan.dueDate"]
    assert orch._previous_records_issues([]) == []


def test_a_decision_the_app_leaves_to_the_user_is_no_defect(edited):
    """A new name was asked for, and only the user can say that it is one."""
    orch, folder = edited
    _app(folder, borrower="member")

    [message] = orch._previous_records_issues([])
    issue = _classify_issue(message)
    assert issue.severity == "warning" and not is_completion_issue(issue) and not is_not_confirmed(issue)
    assert user_sentence(message).startswith(
        "On a database of the previous version, the app changes nothing and does not start until you decide: Loan.")


def test_an_edited_app_that_fails_on_their_requests_is_a_regression(edited):
    orch, folder = edited
    _app(folder, is_optional=True)
    router = folder / "backend" / "routers" / "loan.py"
    code = router.read_text(encoding="utf-8")
    router.write_text(code.replace("@router.get(\"/loan/\"", "@router.get(\"/loan/old/\"", 1) + (
        "\n\n@router.get(\"/loan/\")\ndef list_with_days_left(database: Session = Depends(get_db)):\n"
        "    return [str(loan.dueDate.year) for loan in database.query(Loan).all()]\n"), encoding="utf-8")

    [message] = orch._previous_records_issues([])
    assert "GET /loan/ answers 500" in message


def test_nothing_is_said_without_alembic(edited, monkeypatch):
    orch, folder = edited
    _app(folder, is_optional=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert orch._previous_records_issues([]) == []


@pytest.mark.parametrize("generated_before_9_1", [False, True])
def test_an_app_that_does_not_change_its_database_is_named(edited, generated_before_9_1):
    """The regeneration keeps an edited database.py, and leaves an app without a stored output as it is."""
    orch, folder = edited
    _app(folder, is_optional=True)
    orch._model_sync_deltas = {"new_attributes": [{"class": "Loan", "name": "dueDate", "type": "date"}]}
    assert "Write no migration" in orch._saved_records_note()
    database = folder / "backend" / "database.py"
    code = database.read_text(encoding="utf-8")
    for line in [line for line in code.splitlines() if "import fit_database" in line]:
        code = code.replace(line, "left_over = lambda metadata: []\n\n\n"
                                  "def fit_database(engine, base):\n    base.metadata.create_all(engine)\n")
    database.write_text(code.replace("database_update", "another module"), encoding="utf-8")
    if generated_before_9_1:
        (folder / "backend" / "database_update.py").unlink()

    assert orch._saved_records_note() == ""
    [message] = orch._previous_records_issues([])
    if generated_before_9_1:
        assert _classify_issue(message).severity == "warning"
        assert user_sentence(message).startswith("The app does not work with a database of its previous version: an ")
    else:
        assert _classify_issue(message).severity == "blocker"
        assert "GET /loan/ answers 500" in message and "let init_db() call its fit_database(engine, Base)." in message


def test_a_probe_starts_on_a_copy_of_the_database(tmp_path):
    _app(tmp_path)
    kept = tmp_path / "kept.db"
    assert probe_api_scenario(str(tmp_path), ADD_LOAN, keep_database=str(kept))["status"] == "passed"
    shutil.copyfile(kept, tmp_path / "before.db")

    for _ in range(2):
        report = probe_api_scenario(str(tmp_path), ADD_LOAN, database=str(kept))
        assert report["responses"][0]["json"]["id"] == 2
    assert kept.read_bytes() == (tmp_path / "before.db").read_bytes()
