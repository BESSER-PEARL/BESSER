"""The agent and its planner are told where a rule over records belongs, and the checks accept it there.

In two real runs of one app the planner wrote "in routers/booking.py create_booking" for each rule, and the
agent followed: nothing had named the listeners of ``extensions.py``, which every route runs
(``tests/generators/backend/test_rules_in_one_place.py`` proves that they do). In one of the runs both rules
could be got round through the routes of the other class.
"""
import ast
import re
import shutil
from types import SimpleNamespace

import pytest

from besser.BUML.metamodel.structural import Constraint
from besser.generators.backend import BackendGenerator
from besser.spec_driven_agent.agent.prompt_builder import RULES_PLACE, build_inventory, links_skip_listeners
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning import gap_analyzer
from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers.llm_client import UsageTracker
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
    BackendGenerator(shelf_model(pages_rule=True), output_dir=str(root / "web_app" / "backend")).generate()
    return root


@pytest.mark.parametrize("generator", ["generate_fastapi_backend", "generate_web_app", None])
def test_the_inventory_names_the_place(app, generator):
    """``None``: an app changed in a later run, whoever wrote it. After what the code already does, before
    the files."""
    before, place, after = build_inventory(str(app), shelf_model(pages_rule=True), generator).partition(RULES_PLACE)
    assert before.startswith("Already provided by the generated code") and "positivePages" in before
    assert place and "main_api.py" not in before and "main_api.py (" in after


def test_without_an_invariant_the_inventory_opens_with_the_place(app):
    assert build_inventory(str(app), shelf_model(), "generate_fastapi_backend").startswith(RULES_PLACE)


def _older_routers(app, tmp_path):
    """The app as BESSER 9.0.3 wrote it: the key of the linked records only in the bulk statement."""
    old = tmp_path / "app"
    shutil.copytree(app, old)
    router = old / "web_app" / "backend" / "routers" / "library.py"
    text = router.read_text(encoding="utf-8")
    older = re.sub(r"^ +(?:related_\w+|current_\w+\[\w+\])\.library_id = .*\n", "        pass\n", text, flags=re.M)
    older = re.sub(r"^( +for .+:\n) +pass\n", r"\1                pass\n", older, flags=re.M)
    assert older != text
    ast.parse(older)
    router.write_text(older, encoding="utf-8")
    return old


def test_an_app_whose_routers_get_round_that_place_is_not_told_that_every_route_runs_it(app, tmp_path):
    old = _older_routers(app, tmp_path)
    assert links_skip_listeners(str(old), "web_app/backend") and not links_skip_listeners(str(app), "web_app/backend")
    assert "extensions.py" not in build_inventory(str(old), shelf_model(), None)


@pytest.mark.parametrize("older", [False, True])
def test_a_rule_the_generators_left_out_is_placed_where_the_app_runs_it(app, tmp_path, older):
    """The rule reads a link the model lacks, so neither the schemas nor database.py can check it."""
    model = shelf_model()
    [library] = [cls for cls in model.get_classes() if cls.name == "Library"]
    model.constraints = {Constraint(name="enoughPages", context=library, language="OCL", expression=(
        "context Library inv enoughPages: self.loans->collect(pages)->sum() <= 500"))}
    orchestrator = LLMOrchestrator(llm_client=SimpleNamespace(model="mock", usage=UsageTracker("mock")),
                                   domain_model=model, enable_tracing=False, enable_checkpointing=False,
                                   output_dir=str(_older_routers(app, tmp_path) if older else app))
    orchestrator._generator_used = "generate_web_app"
    [task] = orchestrator._unenforced_rule_tasks()
    assert ("in extensions.py, in listeners" in task) is not older
    assert ("endpoints of routers/library.py" in task) is older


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
