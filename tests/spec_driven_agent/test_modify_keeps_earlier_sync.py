"""A modify run keeps what an earlier run's model sync added when the user's diagram lacks it.

Live CRM chain (s34, chain 1): the i02 model sync added DealLine and Product, so the stored
generator output and its model had six classes. The i03 request carried the user's own four-class
diagram again (an editor user who did not load the synced model). Regeneration merged the four-class
model plus i03's sync (Contact.fullName) against the six-class store, read DealLine and Product as
deleted, replaced main_api.py, API.md and api_contract.json without them and reported the four
files the agent had edited as conflicts. The run's own model-change check, against the seed
recipe's ``user_model``, saw no deletion at all. The agent restored the routers by hand.

What the user removed is what ``compare_with_base`` reports against ``user_model``: an element of
that model missing from the request is a real deletion and is still honoured.
"""
import json

import pytest

from besser.BUML.metamodel.structural import (
    Class,
    Enumeration,
    EnumerationLiteral,
    Property,
    StringType,
)
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning.model_change import model_summary
from besser.utilities.web_modeling_editor.backend.models.project import ProjectInput
from besser.utilities.web_modeling_editor.backend.services.spec_driven.model_assembly import (
    class_diagram_model,
    generation_class_diagram,
)
from tests.spec_driven_agent.shelf_app import GENERATOR, generate_backend, shelf_model
from tests.spec_driven_agent.test_modify_model_sync import (
    _DeltaClient,
    _neutralise_modify_phases,
    _source_export,
)

pytest.importorskip("pygit2")  # the three-way merge of edited generated files

PRODUCT_ROUTER = "backend/routers/product.py"
HAND_EDIT = "# stock is checked by hand"


def _model(product=False, isbn=False, pages=True, library="Library", genre=None):
    """The shelf model; ``product`` adds the class Product (name, sku), ``genre`` an enumeration
    Genre with those literals held by Book.genre."""
    model = shelf_model(isbn=isbn, library=library)
    book = model.get_class_by_name("Book")
    if not pages:
        book.attributes = {a for a in book.attributes if a.name != "pages"}
    if product:
        model.types = model.types | {Class(name="Product", attributes={
            Property(name="name", type=StringType), Property(name="sku", type=StringType)})}
    if genre:
        enumeration = Enumeration(name="Genre", literals={EnumerationLiteral(name=n) for n in genre})
        model.types = model.types | {enumeration}
        book.add_attribute(Property(name="genre", type=enumeration))
    return model


def _seed(tmp_path, stored, user_model):
    """An app whose stored generator output came from ``stored`` (the user's model plus an earlier
    run's model sync) and whose recipe records ``user_model`` as the model the user sent."""
    app = tmp_path / "app"
    app.mkdir()
    generate_backend(app, stored)
    recipe = {"model": {"classes": sorted(c.name for c in stored.get_classes()),
                        "user_model": model_summary(user_model)}}
    (app / ".besser_recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    return app


def _modify(monkeypatch, app, request_model, stored, sync=()):
    """A modify run on ``app`` whose request carries ``request_model`` and whose model sync adds ``sync``
    (new attributes of existing classes); Phase 2 and Phase 3 do nothing."""
    orch = LLMOrchestrator(
        llm_client=_DeltaClient([], new_attributes=list(sync)), domain_model=request_model,
        output_dir=str(app), enable_tracing=True, enable_checkpointing=False, enable_toolchain_validation=False,
        source_project_export=_source_export(), previous_domain_model=stored)
    _neutralise_modify_phases(monkeypatch, orch)
    orch._seed_generator_used = GENERATOR
    orch._seed_output_files = set()
    orch.modify("Add a city to each library")
    return orch


def _attached_model(orch):
    """The class diagram the runner attaches to the new stored output (``_attach_generator_model``)."""
    project = ProjectInput.model_validate(_source_export())
    return class_diagram_model(generation_class_diagram(project, orch._updated_project_export))


def _text(app, rel):
    return (app / rel).read_text(encoding="utf-8")


def _attributes(model, cls):
    return {a.name for a in model.get_class_by_name(cls).attributes}


_CITY = {"class": "Library", "name": "city", "type": "str"}


def test_regeneration_keeps_a_class_an_earlier_sync_added(tmp_path, monkeypatch):
    stored = _model(product=True)
    app = _seed(tmp_path, stored, user_model=_model())
    (app / PRODUCT_ROUTER).write_text(_text(app, PRODUCT_ROUTER) + HAND_EDIT + "\n", encoding="utf-8")
    sql = _text(app, "backend/sql_alchemy.py")
    assert "class Product(Base):" in sql
    (app / "backend/sql_alchemy.py").write_text(
        sql.replace("class Product(Base):", f"class Product(Base):\n    {HAND_EDIT}", 1), encoding="utf-8")

    orch = _modify(monkeypatch, app, _model(), _model(product=True), sync=[_CITY])

    regeneration = orch._regeneration
    assert [u.path for u in regeneration.to_update] == []
    assert PRODUCT_ROUTER not in regeneration.removed
    assert HAND_EDIT in _text(app, PRODUCT_ROUTER) and HAND_EDIT in _text(app, "backend/sql_alchemy.py")
    assert "city" in _text(app, "backend/sql_alchemy.py")
    assert "app.include_router(product_router.router)" in _text(app, "backend/main_api.py")
    assert "Product" in _text(app, "backend/API.md")
    assert "Product" in _text(app, "backend/api_contract.json")
    # The run's model, its drift check and the model stored for the next run all keep it.
    assert "Product" in {c.name for c in orch.domain_model.get_classes()}
    recipe = json.loads(_text(app, ".besser_recipe.json"))
    assert "Product" not in (recipe["model_drift"].get("classes") or [])
    assert {"Product", "Book", "Library"} <= {c.name for c in _attached_model(orch).get_classes()}
    assert "city" in _attributes(_attached_model(orch), "Library")
    assert recipe["model_sync"]["kept_from_earlier_runs"] == ["Product"]
    # Still the user's own model: the next run compares the user's diagram with this one.
    assert "Product" not in recipe["model"]["user_model"]["classes"]


def test_a_class_the_user_removed_is_still_removed(tmp_path, monkeypatch):
    app = _seed(tmp_path, _model(product=True), user_model=_model())

    orch = _modify(monkeypatch, app, _model(library=None), _model(product=True))

    assert "backend/routers/library.py" in orch._regeneration.removed
    assert "library_router" not in _text(app, "backend/main_api.py")
    assert "app.include_router(product_router.router)" in _text(app, "backend/main_api.py")
    assert {c.name for c in orch.domain_model.get_classes()} == {"Book", "Product"}
    assert {c.name for c in _attached_model(orch).get_classes()} == {"Book", "Product"}


def test_an_attribute_an_earlier_sync_added_is_kept_and_one_the_user_removed_is_not(tmp_path, monkeypatch):
    app = _seed(tmp_path, _model(isbn=True), user_model=_model())

    orch = _modify(monkeypatch, app, _model(pages=False), _model(isbn=True), sync=[_CITY])

    assert [u.path for u in orch._regeneration.to_update] == []
    schemas = _text(app, "backend/pydantic_classes.py")
    assert "isbn: str" in schemas and "pages: int" not in schemas
    assert _attributes(orch.domain_model, "Book") == {"title", "isbn"}
    assert _attributes(_attached_model(orch), "Book") == {"title", "isbn"}
    recipe = json.loads(_text(app, ".besser_recipe.json"))
    assert recipe["model_sync"]["kept_from_earlier_runs"] == ["Book.isbn"]


def test_a_literal_an_earlier_sync_added_is_kept_and_one_the_user_removed_is_not(tmp_path, monkeypatch):
    stored = _model(genre=("FICTION", "POETRY", "ESSAY"))
    app = _seed(tmp_path, stored, user_model=_model(genre=("FICTION", "POETRY")))

    orch = _modify(monkeypatch, app, _model(genre=("FICTION",)), _model(genre=("FICTION", "POETRY", "ESSAY")),
                   sync=[_CITY])

    assert [u.path for u in orch._regeneration.to_update] == []
    contract = _text(app, "backend/api_contract.json")
    assert "ESSAY" in contract and "POETRY" not in contract
    assert {lit.name for lit in orch.domain_model.get_type_by_name("Genre").literals} == {"FICTION", "ESSAY"}
    attached = _attached_model(orch).get_type_by_name("Genre")
    assert {lit.name for lit in attached.literals} == {"FICTION", "ESSAY"}


def test_a_user_who_loaded_the_synced_model_runs_as_before(tmp_path, monkeypatch):
    """Not red before the fix: it pins that a request carrying the synced model keeps nothing."""
    app = _seed(tmp_path, _model(product=True), user_model=_model())

    orch = _modify(monkeypatch, app, _model(product=True), _model(product=True), sync=[_CITY])

    assert [u.path for u in orch._regeneration.to_update] == []
    assert "app.include_router(product_router.router)" in _text(app, "backend/main_api.py")
    recipe = json.loads(_text(app, ".besser_recipe.json"))
    assert "kept_from_earlier_runs" not in recipe["model_sync"]
    assert "Product" in recipe["model"]["user_model"]["classes"]


def test_an_attribute_an_earlier_sync_added_follows_a_class_the_user_renamed(tmp_path, monkeypatch):
    """The user renamed Library to Branch; the city an earlier sync gave Library is kept on Branch."""
    def stored_model():
        model = _model()
        model.get_class_by_name("Library").add_attribute(Property(name="city", type=StringType))
        return model

    app = _seed(tmp_path, stored_model(), user_model=_model())

    orch = _modify(monkeypatch, app, _model(library="Branch"), stored_model())

    assert orch._model_change.class_renames == (("Library", "Branch"),)
    assert _attributes(orch.domain_model, "Branch") == {"name", "city"}
    recipe = json.loads(_text(app, ".besser_recipe.json"))
    assert recipe["model_sync"]["kept_from_earlier_runs"] == ["Branch.city"]


def _with_ids(model, renamed=None):
    """``model`` with editor ids as the editor gives them (``Book``: ``id-Book``, ``Book.title``:
    ``id-Book.title``, ``Genre.FICTION``: ``id-Genre.FICTION``), then each ``renamed`` element
    (``"Product"`` or ``"Book.isbn"``) given its new name: an editor rename keeps the id."""
    for cls in model.get_classes():
        cls.id = f"id-{cls.name}"
        for attribute in cls.attributes:
            attribute.id = f"id-{cls.name}.{attribute.name}"
    for enumeration in model.get_enumerations():
        enumeration.id = f"id-{enumeration.name}"
        for literal in enumeration.literals:
            literal.id = f"id-{enumeration.name}.{literal.name}"
    for old, new in (renamed or {}).items():
        owner, _, attribute = old.partition(".")
        cls = model.get_class_by_name(owner)
        if attribute:
            next(a for a in cls.attributes if a.name == attribute).name = new
        else:
            cls.name = new
    return model


@pytest.mark.parametrize("request_model, expected", [
    # Renamed the synced class: Product would come back beside Item, two tables for one concept.
    (lambda: _with_ids(_model(product=True, isbn=True), renamed={"Product": "Item"}),
     {"Book": {"title", "pages", "isbn"}, "Library": {"name"}, "Item": {"name", "sku"}}),
    # Deleted the synced class Product, kept the synced Book.isbn.
    (lambda: _with_ids(_model(isbn=True)),
     {"Book": {"title", "pages", "isbn"}, "Library": {"name"}}),
    # Renamed the synced attribute: isbn would come back beside code, two columns.
    (lambda: _with_ids(_model(product=True, isbn=True), renamed={"Book.isbn": "code"}),
     {"Book": {"title", "pages", "code"}, "Library": {"name"}, "Product": {"name", "sku"}}),
], ids=["renamed_class", "deleted_class", "renamed_attribute"])
def test_a_user_who_loaded_the_synced_model_and_changed_it_is_honoured(tmp_path, monkeypatch, request_model,
                                                                      expected):
    """The request carries the editor id of an element only an earlier sync added: the user loaded
    the synced model, so what of it the request lacks the user removed or renamed, as before K1."""
    stored = _with_ids(_model(product=True, isbn=True))
    app = _seed(tmp_path, stored, user_model=_with_ids(_model()))

    orch = _modify(monkeypatch, app, request_model(), _with_ids(_model(product=True, isbn=True)))

    assert {c.name: _attributes(orch.domain_model, c.name) for c in orch.domain_model.get_classes()} == expected
    recipe = json.loads(_text(app, ".besser_recipe.json"))
    assert "kept_from_earlier_runs" not in recipe["model_sync"]


def test_a_user_who_never_loaded_the_synced_model_keeps_it_with_editor_ids(tmp_path, monkeypatch):
    """Editor ids on both sides, the user's diagram unchanged: the synced elements are kept."""
    app = _seed(tmp_path, _with_ids(_model(product=True, isbn=True)), user_model=_with_ids(_model()))

    orch = _modify(monkeypatch, app, _with_ids(_model()), _with_ids(_model(product=True, isbn=True)))

    assert {"Product", "Book", "Library"} == {c.name for c in orch.domain_model.get_classes()}
    recipe = json.loads(_text(app, ".besser_recipe.json"))
    assert recipe["model_sync"]["kept_from_earlier_runs"] == ["Product", "Book.isbn"]
    assert "app.include_router(product_router.router)" in _text(app, "backend/main_api.py")


def test_the_kept_elements_survive_a_resume(tmp_path, monkeypatch):
    """A resumed run has no stored model to read them from (regeneration replaced the store)."""
    app = _seed(tmp_path, _model(product=True), user_model=_model())
    orch = _modify(monkeypatch, app, _model(), _model(product=True), sync=[_CITY])
    state = json.loads(json.dumps(orch._modify_checkpoint_state()))

    resumed = LLMOrchestrator(llm_client=_DeltaClient([]), domain_model=_model(), output_dir=str(app),
                              enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False)
    resumed._restore_modify_state(state)

    assert {c.name for c in resumed.domain_model.get_classes()} == {"Book", "Library", "Product"}
    assert "city" in _attributes(resumed.domain_model, "Library")


def test_nothing_is_kept_when_the_user_sends_another_apps_model(tmp_path, monkeypatch):
    """A model unrelated to the stored one (``compare_models``: another app) starts over: an earlier sync's
    class of the old app is not carried into the new one."""
    from besser.BUML.metamodel.structural import DomainModel, IntegerType

    hotel = DomainModel(name="Hotel", types={
        Class(name="Room", attributes={Property(name="number", type=IntegerType),
                                       Property(name="floor", type=IntegerType)}),
        Class(name="Guest", attributes={Property(name="fullName", type=StringType)})})
    app = _seed(tmp_path, _model(product=True), user_model=_model())

    orch = _modify(monkeypatch, app, hotel, _model(product=True))

    assert orch._model_change.verdict == "unrelated"
    assert {c.name for c in orch.domain_model.get_classes()} == {"Room", "Guest"}
    assert "app.include_router(product_router.router)" not in _text(app, "backend/main_api.py")
