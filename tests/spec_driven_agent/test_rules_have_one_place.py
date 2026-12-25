"""The agent and its planner are told where a rule over records belongs, and the checks accept it there.

In two real runs of one app the planner wrote "in routers/booking.py create_booking" for each rule, and the
agent followed: nothing had named the listeners of ``extensions.py``, which every route runs
(``tests/generators/backend/test_rules_in_one_place.py`` proves that they do). In one of the runs both rules
could be got round through the routes of the other class.
"""
import pytest

from besser.generators.backend import BackendGenerator
from besser.spec_driven_agent.agent.prompt_builder import RULES_PLACE, build_inventory
from besser.spec_driven_agent.planning import gap_analyzer
from besser.spec_driven_agent.planning import requirements_ledger as ledger
from tests.spec_driven_agent.shelf_app import shelf_model

LISTENER = """from fastapi import HTTPException
from sqlalchemy import event

from sql_alchemy import Book


@event.listens_for(Book, "before_insert")
@event.listens_for(Book, "before_update")
def no_book_without_a_title(mapper, connection, book):
    if not book.title.strip():
        raise HTTPException(status_code=422, detail="A book needs a title")
"""


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    root = tmp_path_factory.mktemp("app")
    BackendGenerator(shelf_model(), output_dir=str(root / "web_app" / "backend")).generate()
    return root


@pytest.mark.parametrize("generator", ["generate_fastapi_backend", "generate_web_app", None])
def test_the_inventory_names_the_place(app, generator):
    """``None``: an app changed in a later run, whoever wrote it."""
    assert build_inventory(str(app), shelf_model(), generator).startswith(RULES_PLACE)


def test_the_planner_reads_it_however_long_the_inventory(app):
    inventory = build_inventory(str(app), shelf_model(), "generate_web_app") + "  - a.tsx" * 2_000
    prompt = gap_analyzer._build_user_prompt("Books need a title.", "generate_web_app", "{}", inventory)
    assert "inventory truncated" in prompt and RULES_PLACE in prompt


def test_a_backend_without_that_place_is_not_told_of_it(tmp_path):
    (tmp_path / "main_api.py").write_text("app = FastAPI()\n", encoding="utf-8")
    assert "extensions.py" not in build_inventory(str(tmp_path), None, "generate_rest_api")


def test_a_rule_in_that_place_is_shown_to_the_judge_and_its_citation_verifies(app):
    place = app / "web_app" / "backend" / "extensions.py"
    place.write_text(LISTENER, encoding="utf-8")
    rule = {"id": 1, "kind": "rule", "text": "A book without a title is refused."}
    digest, gaps, shown = ledger.build_app_digest_details(str(app))
    assert "web_app/backend/extensions.py" in shown and "no_book_without_a_title" in digest
    [verdict] = ledger.verify_evidence([{**rule, "status": "implemented", "note": "", "evidence": [
        {"path": "web_app/backend/extensions.py",
         "line": 'raise HTTPException(status_code=422, detail="A book needs a title")'}]}], str(app))
    assert verdict["status"] == "implemented", verdict["note"]
