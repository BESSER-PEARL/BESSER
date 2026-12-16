"""The Book/Library FastAPI app the #659 regeneration tests generate and change."""
import json
from pathlib import Path

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, Constraint, DomainModel, IntegerType, Method, MethodImplementationType,
    Multiplicity, Property, StringType,
)
from besser.spec_driven_agent.agent.tool_executor import ToolExecutor

GENERATOR = "generate_fastapi_backend"


def shelf_model(isbn=False, author=False, library="Library", library_method=False,
                pages_rule=False) -> DomainModel:
    """Book (+ the library class, named ``library``; None for none) as Phase 1 sees it.

    Book.library is 0..1, so the runtime tests can create a book without a library.
    ``library_method`` gives the library class a method, so the generator also
    writes ``routers/<library>_methods.py``. ``pages_rule`` adds the invariant
    ``self.pages > 0``, which the generator enforces in ``BookCreate``.
    """
    book = Class(name="Book", attributes={Property(name="title", type=StringType),
                                          Property(name="pages", type=IntegerType)})
    if isbn:
        book.attributes = book.attributes | {Property(name="isbn", type=StringType)}
    types, associations = {book}, set()
    if library:
        lib = Class(name=library, attributes={Property(name="name", type=StringType)})
        if library_method:
            opening = Method(name="open", parameters=[], type=None, implementation_type=MethodImplementationType.BAL)
            opening.code = "def open() -> nothing {\n    this.name = this.name\n}"
            lib.add_method(opening)
        types.add(lib)
        associations.add(BinaryAssociation(name="Has", ends={
            Property(name="books", type=book, multiplicity=Multiplicity(0, "*")),
            Property(name="library", type=lib, multiplicity=Multiplicity(0, 1))}))
    if author:
        writer = Class(name="Author", attributes={Property(name="fullName", type=StringType)})
        types.add(writer)
        associations.add(BinaryAssociation(name="Wrote", ends={
            Property(name="works", type=book, multiplicity=Multiplicity(0, "*")),
            Property(name="writer", type=writer, multiplicity=Multiplicity(0, 1))}))
    model = DomainModel(name="Shelf", types=types, associations=associations)
    if pages_rule:
        model.constraints = {Constraint(name="positivePages", context=book, language="OCL",
                                        expression="context Book inv positivePages: self.pages > 0")}
    return model


def generate_backend(workspace, model) -> None:
    """Run the backend generator into ``workspace`` the way Phase 1 does."""
    reply = json.loads(ToolExecutor(str(workspace), domain_model=model).execute(GENERATOR, {}))
    assert not reply.get("error"), reply


# The Shelf comparison task's endpoints (benchmark_shelf.TASK). Declared on the app before the generated
# routers are included, so /book/stats/ is not taken by /book/{book_id}/. SEED is the per-library map's start.
_STATS_ROUTES = '''
def _pages_per_library(database):
    totals = SEED
    for book in database.query(Book).filter(Book.library_id.isnot(None)).all():
        totals[book.library.name] = totals.get(book.library.name, 0) + (book.pages or 0)
    return totals


@app.get("/book/stats/", tags=["Book"])
def book_stats(database: Session = Depends(get_db)) -> dict:
    return {"pages": sum(book.pages or 0 for book in database.query(Book).all())}


@app.get("/shelf/stats/", tags=["Library"])
def shelf_stats(database: Session = Depends(get_db)) -> dict:
    return _pages_per_library(database)


@app.get("/shelf/totals/", tags=["Library"])
def shelf_totals(database: Session = Depends(get_db)) -> dict:
    return _pages_per_library(database)


'''
_ROUTERS_ANCHOR = "app.include_router(library_router.router)\n"


def _add_stats_routes(workspace, seed: str) -> None:
    main = Path(workspace) / "backend" / "main_api.py"
    text = main.read_text(encoding="utf-8")
    assert text.count(_ROUTERS_ANCHOR) == 1, "the generated main_api.py changed: update the reference solution"
    main.write_text(text.replace(_ROUTERS_ANCHOR, _STATS_ROUTES.replace("SEED", seed) + _ROUTERS_ANCHOR),
                    encoding="utf-8")


def apply_reference(workspace) -> None:
    """Edit a prepared Shelf starter so that it satisfies the task: every library listed, empty ones with 0."""
    _add_stats_routes(workspace, "{library.name: 0 for library in database.query(Library).all()}")


def apply_omitting_empty_libraries(workspace) -> None:
    """A plausible wrong solution: the per-library maps are built from books only, so empty libraries are missing."""
    _add_stats_routes(workspace, "{}")
