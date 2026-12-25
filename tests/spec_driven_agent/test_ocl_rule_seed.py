"""A modeled rule the generators cannot enforce becomes a Phase 2 task.

The pydantic generator declines OCL constraints that span relationships and
leaves ``# NOTE: OCL constraint '...' is not enforced by this Create model``
in the schema (pydantic_classes_template.py.j2). Nothing turned that marker
into work: on a recorded run the guest-capacity rule was in the model,
the planner happened to list it, and the app still shipped without it. The
rule is the user's own words in the model; the harness seeds it as a checklist
item so the end_turn gate holds until it is implemented or honestly dropped.
"""

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, Constraint, DomainModel, Multiplicity, PrimitiveDataType, Property,
)
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator


class _MockClient:
    model = "mock-model"
    usage = UsageTracker("mock-model")

    def chat(self, system, messages, tools):
        raise AssertionError("never called")


def _hotel(constraint_expression: str, context_name: str = "Booking"):
    booking = Class(name="Booking")
    booking.attributes = {
        Property(name="id", type=PrimitiveDataType("int"), is_id=True),
        Property(name="guestCount", type=PrimitiveDataType("int")),
    }
    room = Class(name="Room")
    room.attributes = {
        Property(name="id", type=PrimitiveDataType("int"), is_id=True),
        Property(name="capacity", type=PrimitiveDataType("int")),
    }
    model = DomainModel(name="Hotel", types={booking, room})
    context = booking if context_name == "Booking" else room
    model.constraints = {Constraint(
        name="guestsWithinCapacity", context=context,
        expression=constraint_expression, language="OCL",
    )}
    return model


def _seeds(model, tmp_path, generator_used="generate_web_app"):
    orch = LLMOrchestrator(llm_client=_MockClient(), domain_model=model,
                           output_dir=str(tmp_path))
    orch._generator_used = generator_used
    orch._instructions = "Build the hotel API."
    return [t["text"] if isinstance(t, dict) else t
            for t in orch._deterministic_gap_tasks()]


def test_a_relationship_spanning_rule_is_seeded_with_its_placement(tmp_path):
    model = _hotel(
        "context Booking inv guestsWithinCapacity: "
        "self.guestCount <= self.rooms->collect(capacity)->sum()"
    )
    seeds = _seeds(model, tmp_path)
    assert len(seeds) == 1, seeds
    text = seeds[0]
    assert "guestsWithinCapacity" in text
    assert "self.rooms->collect(capacity)->sum()" in text
    # The one place every route runs, not the routes of the rule's own class.
    assert "extensions.py, in listeners on Booking and on each class whose change can break it" in text
    assert "routers/" not in text
    assert "HTTP 400" in text


def test_a_rule_the_schema_already_enforces_is_not_seeded(tmp_path):
    """``self.guestCount >= 1`` becomes a Pydantic validator; seeding it too
    would send the model to re-implement what is already there."""
    model = _hotel("context Booking inv guestsWithinCapacity: self.guestCount >= 1")
    assert _seeds(model, tmp_path) == []


def test_no_seed_without_a_fastapi_scaffold(tmp_path):
    """The placement names a router file; with no scaffold there is none."""
    model = _hotel(
        "context Booking inv guestsWithinCapacity: "
        "self.guestCount <= self.rooms->collect(capacity)->sum()"
    )
    assert _seeds(model, tmp_path, generator_used=None) == []


def _library(expression: str, book_needs_library: bool = True, books_in_one_library: bool = True):
    """Library 1 -- 0..* Book; the Book's end is mandatory unless stated otherwise."""
    library = Class(name="Library")
    library.attributes = {Property(name="name", type=PrimitiveDataType("str"))}
    book = Class(name="Book")
    book.attributes = {Property(name="title", type=PrimitiveDataType("str"))}
    holds = BinaryAssociation(name="Library_Book", ends={
        Property(name="books", type=book, multiplicity=Multiplicity(0, "*")),
        Property(name="library", type=library, multiplicity=Multiplicity(
            1 if book_needs_library else 0, 1 if books_in_one_library else "*")),
    })
    model = DomainModel(name="Catalogue", types={library, book}, associations={holds})
    model.constraints = {Constraint(name="books_at_least_1", context=library,
                                    expression=expression, language="OCL")}
    return model


@pytest.mark.parametrize("body", [
    "self.books->size() >= 1", "self.books->size() > 0", "self.books->notEmpty()",
    "self.books->size() >= 2", "1 <= self.books->size()", "0 < self.books->size()",
    "not self.books->isEmpty()", "not (self.books->isEmpty())", "self.books->isEmpty() = false",
    "(self.books->size() >= 1)", "self.books -> size ( ) >= 1",
])
def test_a_minimum_on_records_that_need_their_owner_first_is_not_a_refusal(tmp_path, body):
    """A Book needs its Library, so a new Library cannot have one yet: refusing
    the create, or the removal of a Book, leaves records nobody can create or delete."""
    seeds = _seeds(_library(f"context Library inv books_at_least_1: {body}"), tmp_path)
    assert len(seeds) == 1, seeds
    text = seeds[0]
    assert text.startswith("Report the modeled rule 'books_at_least_1'") and body in text
    assert ("never refuse creating or editing a Library, or deleting or moving one of its books, "
            "because of this minimum") in text
    assert "create and update endpoints" not in text


def test_a_minimum_on_records_that_need_one_or_more_owners_is_not_a_refusal(tmp_path):
    """A Book needs at least one Library and the create only links Books that exist, so the
    first Library has no Book to link: refusing it, no Library and no Book could ever be created.
    Found in a generated backend during the review of #877."""
    seeds = _seeds(_library("context Library inv books_at_least_1: self.books->size() >= 1",
                            book_needs_library=True, books_in_one_library=False), tmp_path)
    assert len(seeds) == 1, seeds
    assert seeds[0].startswith("Report the modeled rule 'books_at_least_1'")
    assert "Each Book needs a Library first" in seeds[0]
    assert "create and update endpoints" not in seeds[0]


def test_a_later_step_that_needs_a_complete_record_may_still_refuse(tmp_path):
    """Only the steps that cannot meet the minimum are spared: a step that needs a
    complete record, such as submitting it, keeps its refusal."""
    text = _seeds(_library("context Library inv books_at_least_1: self.books->notEmpty()"), tmp_path)[0]
    assert "may refuse an incomplete one with HTTP 400 naming the rule" in text


def test_the_minimum_half_of_an_and_rule_is_reported_and_the_rest_enforced(tmp_path):
    seeds = _seeds(_library("context Library inv books_at_least_1: self.books->size() >= 1 and "
                            "self.books->forAll(b | b.title <> '')"), tmp_path)
    enforce, report = seeds
    assert enforce.startswith("Enforce the modeled rule 'books_at_least_1'")
    assert "OCL: self.books->forAll(b | b.title <> '') (the rest of the rule" in enforce
    assert "extensions.py, in listeners on Library" in enforce and "HTTP 400" in enforce
    assert report.startswith("Report the modeled rule 'books_at_least_1'")


def test_an_exact_size_keeps_its_upper_bound_enforced(tmp_path):
    enforce, report = _seeds(_library("context Library inv books_at_least_1: self.books->size() = 3"), tmp_path)
    assert "OCL: self.books->size() <= 3 (the rest of the rule" in enforce and "HTTP 400" in enforce
    assert report.startswith("Report the modeled rule 'books_at_least_1'")


@pytest.mark.parametrize("expression, book_needs_library, books_in_one_library", [
    # The Books can exist first: the create can carry them, so the rule is enforceable.
    ("context Library inv books_at_least_1: self.books->size() >= 1", False, True),
    # An upper bound, and no minimum at all, keep the refusal.
    ("context Library inv books_at_least_1: self.books->size() <= 5", True, True),
    ("context Library inv books_at_least_1: self.books->size() >= 0", True, True),
    # An alternative is no minimum on its own.
    ("context Library inv books_at_least_1: self.books->size() >= 1 or self.name = 'empty'", True, True),
])
def test_every_other_collection_rule_is_still_enforced(tmp_path, expression, book_needs_library,
                                                      books_in_one_library):
    """On the plain REST API, which has no check at commit (see the tests at the end)."""
    seeds = _seeds(_library(expression, book_needs_library, books_in_one_library), tmp_path,
                   generator_used="generate_rest_api")
    assert len(seeds) == 1, seeds
    assert "create and update endpoints of routers/library.py" in seeds[0]
    assert "HTTP 400" in seeds[0]


def _requests(rule: str):
    """A request and its results, one per label (the CaseLens model)."""
    request = Class(name="Request")
    request.attributes = {Property(name="number", type=PrimitiveDataType("int"))}
    result = Class(name="Result")
    result.attributes = {Property(name="label", type=PrimitiveDataType("str"))}
    outcome = BinaryAssociation(name="Outcome", ends={
        Property(name="request", type=request, multiplicity=Multiplicity(0, 1)),
        Property(name="results", type=result, multiplicity=Multiplicity(0, "*")),
    })
    model = DomainModel(name="CaseLens", types={request, result}, associations={outcome})
    model.constraints = {Constraint(name="OneResultPerLabel", context=request, expression=rule, language="OCL")}
    return model


@pytest.mark.parametrize("generator_used", ["generate_fastapi_backend", "generate_web_app"])
def test_a_rule_the_backend_checks_at_commit_is_not_seeded(tmp_path, generator_used):
    """The modular backend's database.py refuses a commit that breaks this rule."""
    model = _requests("context Request inv OneResultPerLabel: self.results->isUnique(label)")
    assert _seeds(model, tmp_path, generator_used=generator_used) == []


def test_the_plain_rest_api_has_no_commit_check_so_the_rule_is_seeded(tmp_path):
    model = _requests("context Request inv OneResultPerLabel: self.results->isUnique(label)")
    seeds = _seeds(model, tmp_path, generator_used="generate_rest_api")
    assert len(seeds) == 1 and "OneResultPerLabel" in seeds[0]


def test_a_minimum_the_create_can_meet_is_checked_at_commit_not_seeded(tmp_path):
    """The Books can exist before the Library, so the backend refuses a Library without one."""
    model = _library("context Library inv books_at_least_1: self.books->size() >= 1",
                     book_needs_library=False)
    assert _seeds(model, tmp_path) == []


def _customers(rule: str):
    customer = Class(name="Customer")
    customer.attributes = {Property(name="login", type=PrimitiveDataType("str"))}
    model = DomainModel(name="Shop", types={customer})
    model.constraints = {Constraint(name="uniqueLogin", context=customer, language="OCL",
                                    expression=f"context Customer inv uniqueLogin: {rule}")}
    return model


@pytest.mark.parametrize("generator_used", ["generate_rest_api", "generate_web_app"])
def test_a_rule_on_one_record_is_not_seeded(tmp_path, generator_used):
    """The schemas check it, or ``database.py`` does."""
    model = _library("context Library inv books_at_least_1: self.name.size() > 2")
    assert _seeds(model, tmp_path, generator_used=generator_used) == []


@pytest.mark.parametrize("generator_used", ["generate_fastapi_backend", "generate_web_app"])
def test_a_rule_the_database_enforces_as_a_unique_column_is_not_seeded(tmp_path, generator_used):
    model = _customers("Customer.allInstances()->isUnique(login)")
    assert _seeds(model, tmp_path, generator_used=generator_used) == []


def test_a_unique_rule_is_seeded_where_no_database_enforces_it(tmp_path):
    """The REST API scaffold keeps its records in memory: nothing refuses a duplicate there."""
    seeds = _seeds(_customers("Customer.allInstances()->isUnique(login)"), tmp_path,
                   generator_used="generate_rest_api")
    assert len(seeds) == 1 and seeds[0].startswith("Enforce the modeled rule 'uniqueLogin'")
