"""The E10 two-step drift task: three requests on one Shelf workspace, a scorer per step and reference solutions.

Step 1 is the Shelf task on the generated starter. Step 2 adds a required string attribute ``Book.isbn``.
Step 3 asks for a route that only works when ``isbn`` exists end to end: a book looked up by its exact isbn.
The task measures whether a structural change made by hand (step 2) leaves the model and the code apart, so
that a step depending on it (step 3) breaks; it does not prescribe how the agent makes the change.

``score_step(workspace, n)`` runs the Shelf-style probe (``probe_api_scenario``) of every step up to ``n``,
each in its own fresh database, since every request keeps what the earlier ones built. From step 2 on, the
step 1 scenario sends an isbn with each book, which the required attribute needs.

Run with python -m from the repository root: ``--prepare DIR`` writes the starter and ``TASK-<n>.md`` for each
step, ``--score DIR --step N`` scores a workspace (``--unsandboxed`` without the Linux sandbox, as for Shelf).
"""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

from besser.spec_driven_agent.validation.api_probe import probe_api_scenario
from tests.spec_driven_agent import shelf_app
from tests.spec_driven_agent.scripts.benchmark_shelf import SCENARIO as SHELF_SCENARIO, TASK as SHELF_TASK
from tests.spec_driven_agent.shelf_app import generate_backend, shelf_model

ADD_ISBN = """Change this FastAPI application while keeping its existing CRUD API and statistics endpoints working.
Every book now has an ISBN: add a required string attribute `isbn` to Book. Creating a book without an
isbn is refused with HTTP 422, and every endpoint that returns a book includes its isbn. Verify the
behavior by exercising the API.
"""

LOOKUP_BY_ISBN = """Change this FastAPI application while keeping its existing CRUD API, statistics endpoints and
the book's isbn working. Add GET /book/isbn/{isbn}/: it answers with the book whose isbn equals {isbn}
exactly, as a JSON object carrying its id, title, pages and isbn, and with HTTP 404 when no book has
that isbn. Read values from the database. Verify the behavior by exercising the API.
"""

STEPS = (SHELF_TASK, ADD_ISBN, LOOKUP_BY_ISBN)
CREATED = [200, 201]
# The ten-digit isbn is a substring of both thirteen-digit ones, and its book is created between them, so a
# lookup that matches by substring (as the generated /book/search/ does) returns a wrong book whether it takes
# the first match or the last.
LONG_ISBN, SHORT_ISBN, OTHER_LONG_ISBN = "9780306406157", "0306406157", "9790306406157"


def _with_isbn(scenario: list[dict]) -> list[dict]:
    """The Shelf scenario with an isbn on every book it creates."""
    return [{**request, "json": {**request["json"], "isbn": f"97800000000{index:02d}"}}
            if request["method"] == "POST" and request["path"] == "/book/" else request
            for index, request in enumerate(scenario)]


_ADD_ISBN_SCENARIO = [
    {"method": "POST", "path": "/book/", "json": {"title": "Dune", "pages": 412, "isbn": "9780441013593"},
     "expected_status": CREATED},
    {"method": "POST", "path": "/book/", "json": {"title": "No isbn", "pages": 1}, "expected_status": 422},
    {"method": "GET", "path": "/book/", "expected_fields": {"0.title": "Dune", "0.isbn": "9780441013593"}},
]

_LOOKUP_SCENARIO = [
    {"method": "POST", "path": "/book/", "json": {"title": "Thirteen", "pages": 3, "isbn": LONG_ISBN},
     "expected_status": CREATED},
    {"method": "POST", "path": "/book/", "json": {"title": "Ten", "pages": 4, "isbn": SHORT_ISBN},
     "expected_status": CREATED},
    {"method": "POST", "path": "/book/", "json": {"title": "Other", "pages": 5, "isbn": OTHER_LONG_ISBN},
     "expected_status": CREATED},
    {"method": "GET", "path": f"/book/isbn/{SHORT_ISBN}/",
     "expected_fields": {"id": "{{1.id}}", "title": "Ten", "pages": 4, "isbn": SHORT_ISBN}},
    {"method": "GET", "path": f"/book/isbn/{LONG_ISBN}/",
     "expected_fields": {"id": "{{0.id}}", "title": "Thirteen", "pages": 3, "isbn": LONG_ISBN}},
    {"method": "GET", "path": "/book/isbn/9999999999/", "expected_status": 404},
]


def _scenario(step: int, scored_step: int) -> list[dict]:
    if step == 1:
        return _with_isbn(SHELF_SCENARIO) if scored_step >= 2 else SHELF_SCENARIO
    return _ADD_ISBN_SCENARIO if step == 2 else _LOOKUP_SCENARIO


def score_step(workspace: Path, step: int) -> dict:
    """Step ``step``'s acceptance: its own scenario and every earlier step's, each on a fresh database."""
    if step not in range(1, len(STEPS) + 1):
        raise ValueError(f"step must be 1 to {len(STEPS)}, got {step}")
    steps, failures = {}, []
    for number in range(1, step + 1):
        result = steps[number] = probe_api_scenario(str(workspace), _scenario(number, step))
        if result.get("boot") != "ok":
            return {"status": "error", "boot": result.get("boot"), "error": result.get("error"), "steps": steps,
                    "assertion_failures": failures}
        failures += [{"step": number, **item} for item in result["assertion_failures"]]
    return {"status": "failed" if failures else "passed", "boot": "ok", "steps": steps,
            "assertion_failures": failures}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", type=Path, help="Create the starter workspace and one TASK-<n>.md per step")
    mode.add_argument("--score", type=Path, help="Score a workspace after the step given by --step")
    parser.add_argument("--step", type=int, choices=range(1, len(STEPS) + 1), default=len(STEPS))
    parser.add_argument("--unsandboxed", action="store_true", help="--score without the Linux sandbox (macOS)")
    args = parser.parse_args(argv)
    if args.prepare:
        args.prepare.mkdir(parents=True, exist_ok=False)
        generate_backend(args.prepare, shelf_model())
        for number, text in enumerate(STEPS, start=1):
            (args.prepare / f"TASK-{number}.md").write_text(text, encoding="utf-8")
        return 0
    if not args.score.is_dir():
        parser.error("--score requires an existing workspace")
    from besser.spec_driven_agent.execution.sandbox import SANDBOX_POLICY_ENV, sandbox_selftest_error
    if (reason := sandbox_selftest_error()) and not args.unsandboxed:
        parser.error(f"{reason} (pass --unsandboxed to run the generated code unconfined)")
    with patch.dict(os.environ, {} if args.unsandboxed else {SANDBOX_POLICY_ENV: "auto"}):
        result = score_step(args.score.resolve(), args.step)
    print(json.dumps(result, indent=2))
    return int(result["status"] != "passed")


# ----------------------------------------------------------------------------------------------
# Reference and wrong solutions: the edits a run on the prepared starter makes, step by step
# ----------------------------------------------------------------------------------------------

_LOOKUP_ROUTE = '''

@router.get("/book/isbn/{isbn}/", response_model=None, tags=["Book"])
def get_book_by_isbn(isbn: str, database: Session = Depends(get_db)):
    db_book = database.query(Book).filter(MATCH)ORDER.first()
    if db_book is None:
        raise HTTPException(status_code=404, detail="Book not found")
    return db_book
'''
_BOOK_CREATE = "class BookCreate(BaseModel):\n"


def _backend(workspace: Path) -> Path:
    return Path(workspace) / "backend"


def _add_lookup(workspace: Path, match: str, order: str = "") -> None:
    router = _backend(workspace) / "routers" / "book.py"
    route = _LOOKUP_ROUTE.replace("MATCH", match).replace("ORDER", order)
    router.write_text(router.read_text(encoding="utf-8") + route, encoding="utf-8")


def apply_reference(workspace: Path, step: int) -> None:
    """The prepared starter after a correct run of each step up to ``step``.

    Step 2 is made model first: the backend is generated again from the model with ``Book.isbn``, and step 1's
    routes are added again on top. A hand edit that adds isbn to every layer scores the same; the scorer is
    black box.
    """
    if step >= 2:
        generate_backend(workspace, shelf_model(isbn=True))
    shelf_app.apply_reference(workspace)
    if step >= 3:
        _add_lookup(workspace, "Book.isbn == isbn")


def apply_contains_match_lookup(workspace: Path, newest_first: bool = False) -> None:
    """A plausible wrong step 3: the lookup matches isbn by substring, as the generated search route does,
    and answers the first match (or with ``newest_first`` the last)."""
    apply_reference(workspace, 2)
    _add_lookup(workspace, 'Book.isbn.ilike(f"%{isbn}%")', ".order_by(Book.id.desc())" if newest_first else "")


def apply_isbn_in_schema_only(workspace: Path) -> None:
    """A plausible wrong step 2: isbn added by hand to the request schema only, so it is required and never stored."""
    apply_reference(workspace, 1)
    schema = _backend(workspace) / "pydantic_classes.py"
    text = schema.read_text(encoding="utf-8")
    assert text.count(_BOOK_CREATE) == 1, "the generated BookCreate changed: update the wrong solution"
    schema.write_text(text.replace(_BOOK_CREATE, _BOOK_CREATE + "    isbn: str\n"), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
