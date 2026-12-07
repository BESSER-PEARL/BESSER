"""The model attached to the stored generator output generates the stored files, byte for byte (K3).

Live CRM chain (s34, both chains, steps i03 and i04): the i03 model sync added ``Contact.fullName``.
Regeneration generated ``sql_alchemy.py`` from the run's model, where the new attribute was created
last, and stored it with ``fullName`` after ``phone``. The model stored with that output is the run's
model exported to editor JSON, which listed a class's attributes by name; reloaded, ``fullName`` came
between ``firstName`` and ``jobTitle``, and the generators order attributes by creation. The next
regeneration's check ("the stored generator output differs from what this BESSER generates for its
model") then dropped the store, so edited files were no longer merged on any later regeneration of the
app (24 of the 44 replays of the s35 scan). A literal the sync added to an enumeration loaded from the
editor was not exported at all. The same held for a new class's attributes, for the elements kept from
earlier runs (K1) and across a resume, and for every attribute of a class drawn in another order than
by name.
"""
import json

import pytest

from besser.BUML.metamodel.structural import (
    Class,
    EnumerationLiteral,
    IntegerType,
    Property,
    StringType,
)
from besser.spec_driven_agent.pipeline import regeneration as regeneration_module
from besser.spec_driven_agent.pipeline.constants import _APPLICATION_OUTPUT_DIRS, REGENERABLE_GENERATORS
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.pipeline.regeneration import METHOD_MERGE, regenerate
from besser.spec_driven_agent.planning.model_change import model_summary
from besser.spec_driven_agent.state.generator_output import attach_model, load_generator_output, stored_model
from besser.utilities.web_modeling_editor.backend.models.project import ProjectInput
from besser.utilities.web_modeling_editor.backend.services.spec_driven.model_assembly import (
    class_diagram_model,
    generation_class_diagram,
)
from tests.spec_driven_agent.shelf_app import GENERATOR, generate_backend
from tests.spec_driven_agent.test_modify_model_sync import _DeltaClient, _neutralise_modify_phases

pytest.importorskip("pygit2")  # the three-way merge of edited generated files

OUT_DIR = _APPLICATION_OUTPUT_DIRS[GENERATOR]
HAND_EDIT = "# checked by hand"


def _attribute(attr_id, owner, name, attribute_type="str"):
    return {"id": attr_id, "name": name, "type": "ClassAttribute", "owner": owner, "visibility": "public",
            "attributeType": attribute_type}


def _diagram(isbn=False, genre=("FICTION", "POETRY")) -> dict:
    """The shelf diagram as the editor sends it: Book (title, pages, then ``isbn``, drawn in that order,
    not by name) and Library (name), Book.genre of the enumeration Genre (``genre``, in that order)."""
    book_attributes = [("a-title", "title", "str"), ("a-pages", "pages", "int"), ("a-genre", "genre", "Genre")]
    if isbn:
        book_attributes.append(("a-isbn", "isbn", "str"))
    elements = {
        "c-book": {"id": "c-book", "name": "Book", "type": "Class",
                   "attributes": [a for a, _, _ in book_attributes], "methods": []},
        "c-library": {"id": "c-library", "name": "Library", "type": "Class", "attributes": ["a-name"],
                      "methods": []},
        "a-name": _attribute("a-name", "c-library", "name"),
        "e-genre": {"id": "e-genre", "name": "Genre", "type": "Enumeration",
                    "attributes": [f"l-{name}" for name in genre], "methods": []},
    }
    for attr_id, name, attribute_type in book_attributes:
        elements[attr_id] = _attribute(attr_id, "c-book", name, attribute_type)
    for name in genre:
        elements[f"l-{name}"] = {"id": f"l-{name}", "name": name, "type": "ClassAttribute", "owner": "e-genre"}
    relationships = {"r-has": {
        "id": "r-has", "name": "Has", "type": "ClassBidirectional",
        "source": {"element": "c-library", "role": "library", "multiplicity": "0..1"},
        "target": {"element": "c-book", "role": "books", "multiplicity": "0..*"}}}
    return {"id": "cd1", "title": "Shelf",
            "model": {"type": "ClassDiagram", "elements": elements, "relationships": relationships}}


def _export(diagram: dict) -> dict:
    """The project export of a request carrying ``diagram``."""
    return {"id": "p1", "type": "BesserProject", "name": "Shelf", "createdAt": "2026-01-01T00:00:00Z",
            "diagrams": {"ClassDiagram": [diagram]}, "currentDiagramIndices": {"ClassDiagram": 0}}


def _model(diagram: dict):
    """The domain model of ``diagram``, converted as a run converts its request and the stored model."""
    return class_diagram_model(json.loads(json.dumps(diagram)))


def _seed(tmp_path, stored_diagram: dict, user_diagram: dict):
    """An app Phase 1 generated from ``stored_diagram``, stored with that diagram, whose recipe
    records ``user_diagram`` as the model the user sent."""
    app = tmp_path / "app"
    app.mkdir()
    generate_backend(app, _model(stored_diagram))
    attach_model(str(app), stored_diagram)
    recipe = {"model": {"classes": sorted(c.name for c in _model(stored_diagram).get_classes()),
                        "user_model": model_summary(_model(user_diagram))}}
    (app / ".besser_recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    return app


def _modify(monkeypatch, app, request_diagram: dict, **sync):
    """A modify run on ``app`` as the runner drives it: the request's model and the stored one converted
    from their diagrams, model sync scripted (``sync``), Phase 2 and Phase 3 doing nothing; then the
    runner's packaging step attaches the run's class diagram to the stored output."""
    orch = LLMOrchestrator(
        llm_client=_DeltaClient(sync.pop("new_classes", []), **sync), domain_model=_model(request_diagram),
        output_dir=str(app), enable_tracing=True, enable_checkpointing=False, enable_toolchain_validation=False,
        source_project_export=_export(request_diagram), previous_domain_model=_model(stored_model(str(app))))
    _neutralise_modify_phases(monkeypatch, orch)
    orch._seed_generator_used = GENERATOR
    orch._seed_output_files = set()
    orch.modify("Change the shelf")
    _attach(app, request_diagram, orch._updated_project_export)
    return orch


def _attach(app, request_diagram, updated_export):
    """``SmartGenerationRunner._attach_generator_model``."""
    attach_model(str(app), generation_class_diagram(ProjectInput.model_validate(_export(request_diagram)),
                                                    updated_export))


def _assert_the_attached_model_regenerates_the_store(app):
    stored = load_generator_output(str(app), OUT_DIR)
    assert stored.model is not None and not stored.pending
    expected, error = regeneration_module._generate(GENERATOR, _model(stored.model), OUT_DIR)
    assert not error
    differing = sorted(rel for rel in set(expected) | set(stored.files) if expected.get(rel) != stored.files.get(rel))
    assert differing == []


def _assert_the_next_regeneration_merges(app):
    """A later run (another model change, an edited file) merges against the store, with no warning."""
    sql = app / OUT_DIR / "sql_alchemy.py"
    sql.write_text(sql.read_text(encoding="utf-8") + HAND_EDIT + "\n", encoding="utf-8")
    previous = _model(stored_model(str(app)))
    new_model = _model(stored_model(str(app)))
    new_model.get_class_by_name("Library").add_attribute(Property(name="opened", type=IntegerType))

    result, reason = regenerate(str(app), GENERATOR, new_model, set(), previous_domain_model=previous)

    assert result is not None, reason
    assert (result.method, result.merge_warning) == (METHOD_MERGE, "")
    assert result.to_update == []
    text = sql.read_text(encoding="utf-8")
    assert HAND_EDIT in text and "opened" in text


_SYNC_VARIANTS = {
    # The live case: Contact.fullName came last in the run's model, by name in the stored one.
    "attribute_of_an_existing_class": dict(new_attributes=[{"class": "Library", "name": "city", "type": "str"}]),
    "new_class": dict(new_classes=[{"name": "Product", "attributes": [
        {"name": "sku", "type": "str"}, {"name": "name", "type": "str"}]}]),
    "literal_of_an_existing_enumeration": dict(
        new_literals=[{"enumeration": "Genre", "literals": ["ESSAY", "DRAMA"]}]),
}


@pytest.mark.parametrize("sync", list(_SYNC_VARIANTS.values()), ids=list(_SYNC_VARIANTS))
def test_the_model_stored_after_a_sync_regenerates_the_stored_files(tmp_path, monkeypatch, sync):
    app = _seed(tmp_path, _diagram(), user_diagram=_diagram())

    orch = _modify(monkeypatch, app, _diagram(), **sync)

    assert orch._regeneration is not None and orch._regeneration.method == METHOD_MERGE
    assert orch._model_sync["status"] == "synced"
    _assert_the_attached_model_regenerates_the_store(app)
    _assert_the_next_regeneration_merges(app)


def test_a_literal_the_sync_added_reaches_the_stored_model(tmp_path, monkeypatch):
    """The enumeration came from the editor: its drawn order was kept, without the literal added after."""
    app = _seed(tmp_path, _diagram(), user_diagram=_diagram())

    _modify(monkeypatch, app, _diagram(), **_SYNC_VARIANTS["literal_of_an_existing_enumeration"])

    genre = _model(stored_model(str(app))).get_type_by_name("Genre")
    assert {literal.name for literal in genre.literals} == {"FICTION", "POETRY", "ESSAY", "DRAMA"}


def test_a_literal_removed_since_the_conversion_is_not_exported():
    """The editor's literal order is a snapshot taken at conversion; exporting it as is would bring back
    a literal the model no longer has."""
    from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.class_diagram_converter import (
        class_buml_to_json,
    )

    model = _model(_diagram(genre=("POETRY", "FICTION", "ESSAY")))
    genre = model.get_type_by_name("Genre")
    genre.literals = {literal for literal in genre.literals if literal.name != "FICTION"}
    genre.add_literal(EnumerationLiteral(name="DRAMA"))

    elements = class_buml_to_json(model)["elements"]
    enumeration = next(e for e in elements.values() if e.get("name") == "Genre")
    assert [elements[i]["name"] for i in enumeration["attributes"]] == ["POETRY", "ESSAY", "DRAMA"]


def test_the_model_stored_after_keeping_an_earlier_syncs_attribute_regenerates_the_stored_files(
        tmp_path, monkeypatch):
    """K1: an earlier sync added Book.isbn; the user's diagram, sent again, lacks it, and it is kept. This
    run's sync adds a class whose attributes come by name, so only the kept attribute's place is checked."""
    app = _seed(tmp_path, _diagram(isbn=True), user_diagram=_diagram())

    orch = _modify(monkeypatch, app, _diagram(), new_classes=[{"name": "Product", "attributes": [
        {"name": "name", "type": "str"}, {"name": "sku", "type": "str"}]}])

    assert orch._kept_from_earlier_runs == ["Book.isbn"]
    assert orch._regeneration is not None
    _assert_the_attached_model_regenerates_the_store(app)
    _assert_the_next_regeneration_merges(app)


def _diagram_after_earlier_syncs() -> dict:
    """The shelf diagram plus what earlier syncs added, in the order they added it: Book.zeta then
    Book.alpha, the class Product (sku, then name), the literals ZINE then ATLAS (none by name)."""
    diagram = _diagram(genre=("FICTION", "POETRY", "ZINE", "ATLAS"))
    elements = diagram["model"]["elements"]
    elements["c-book"]["attributes"] += ["a-zeta", "a-alpha"]
    elements["a-zeta"] = _attribute("a-zeta", "c-book", "zeta")
    elements["a-alpha"] = _attribute("a-alpha", "c-book", "alpha")
    elements["c-product"] = {"id": "c-product", "name": "Product", "type": "Class",
                             "attributes": ["p-sku", "p-name"], "methods": []}
    elements["p-sku"] = _attribute("p-sku", "c-product", "sku")
    elements["p-name"] = _attribute("p-name", "c-product", "name")
    return diagram


def test_elements_kept_from_earlier_runs_keep_their_place_in_the_generated_files(tmp_path, monkeypatch):
    """K1 re-adds what earlier syncs added and the user's diagram lacks. Re-added by name, the kept
    attributes, the kept class's attributes and the kept literals moved in sql_alchemy.py,
    pydantic_classes.py and api_contract.json on every such run, though only Library.city changed."""
    stored_diagram = _diagram_after_earlier_syncs()
    app = _seed(tmp_path, stored_diagram, user_diagram=_diagram())

    orch = _modify(monkeypatch, app, _diagram(), **_SYNC_VARIANTS["attribute_of_an_existing_class"])

    assert sorted(orch._kept_from_earlier_runs) == ["Book.alpha", "Book.zeta", "Genre.ATLAS", "Genre.ZINE",
                                                     "Product"]
    expected_model = _model(stored_diagram)
    expected_model.get_class_by_name("Library").add_attribute(Property(name="city", type=StringType))
    expected, error = regeneration_module._generate(GENERATOR, expected_model, OUT_DIR)
    assert not error
    moved = sorted(rel for rel in expected if (app / rel).read_bytes() != expected[rel])
    assert moved == []
    _assert_the_attached_model_regenerates_the_store(app)


def test_the_model_stored_after_a_resumed_run_regenerates_the_stored_files(tmp_path, monkeypatch):
    """The resumed run rebuilds its model from the request and the checkpoint, and attaches its export."""
    app = _seed(tmp_path, _diagram(isbn=True), user_diagram=_diagram())
    orch = _modify(monkeypatch, app, _diagram(), **_SYNC_VARIANTS["attribute_of_an_existing_class"])
    state = json.loads(json.dumps(orch._modify_checkpoint_state()))
    # The resumed run's packaging attaches the model again, to the store the first run wrote.
    data = json.loads((app / ".besser_generator_output.json").read_text(encoding="utf-8"))
    stored_files = load_generator_output(str(app), OUT_DIR).files

    resumed = LLMOrchestrator(llm_client=_DeltaClient([]), domain_model=_model(_diagram()), output_dir=str(app),
                              enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False)
    resumed._restore_modify_state(state)

    assert data["model"] == generation_class_diagram(ProjectInput.model_validate(_export(_diagram())),
                                                     resumed._updated_project_export)
    generated, error = regeneration_module._generate(GENERATOR, resumed.domain_model, OUT_DIR)
    assert not error and generated == stored_files
    _assert_the_attached_model_regenerates_the_store(app)
    _assert_the_next_regeneration_merges(app)


def _synced(model):
    """``model`` changed the way a model sync changes the run's model in place."""
    model.get_class_by_name("Library").add_attribute(Property(name="city", type=StringType))
    product = Class(name="Product")
    product.add_attribute(Property(name="sku", type=StringType))
    product.add_attribute(Property(name="name", type=StringType))
    model.add_type(product)
    model.get_type_by_name("Genre").add_literal(EnumerationLiteral(name="ESSAY"))
    return model


@pytest.mark.parametrize("generator", sorted(REGENERABLE_GENERATORS))
def test_every_regenerable_generator_generates_the_same_from_the_exported_model(generator):
    """What the run generated from its synced model, the exported model generates too."""
    from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.class_diagram_converter import (
        class_buml_to_json,
    )

    synced = _synced(_model(_diagram()))
    exported = _model({**_diagram(), "model": {**class_buml_to_json(synced), "type": "ClassDiagram"}})
    out_dir = _APPLICATION_OUTPUT_DIRS[generator]

    in_run, error = regeneration_module._generate(generator, synced, out_dir)
    assert not error
    assert regeneration_module._generate(generator, exported, out_dir) == (in_run, "")
