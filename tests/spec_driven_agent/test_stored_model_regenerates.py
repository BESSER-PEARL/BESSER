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


def _diagram_v3(isbn=False, genre=("FICTION", "POETRY")) -> dict:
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


def _to_v4(diagram: dict) -> dict:
    """``diagram``, written above in the v3 element/relationship shape, as the editor sends it now (v4)."""
    model = diagram["model"]
    elements = model["elements"]
    nodes = []
    for element in elements.values():
        if element["type"] not in ("Class", "AbstractClass", "Enumeration"):
            continue
        enumeration = element["type"] == "Enumeration"
        rows = []
        for row_id in element.get("attributes", []):
            row = elements[row_id]
            rows.append({"id": row_id, "name": row["name"]} if enumeration else {
                "id": row_id, "name": row["name"], "attributeType": row.get("attributeType", "str"),
                "visibility": row.get("visibility", "public")})
        data = {"name": element["name"], "attributes": rows, "methods": []}
        if enumeration:
            data["stereotype"] = "Enumeration"
        elif element["type"] == "AbstractClass":
            data["stereotype"] = "Abstract"
        nodes.append({"id": element["id"], "type": "class", "position": {"x": 0, "y": 0},
                      "width": 160, "height": 100, "data": data})
    edges = [{"id": rel_id, "type": rel["type"], "source": rel["source"]["element"],
              "target": rel["target"]["element"], "sourceHandle": "Right", "targetHandle": "Left",
              "data": {"name": rel.get("name", ""), "sourceRole": rel["source"]["role"], "sourceMultiplicity": rel["source"]["multiplicity"],
                       "targetRole": rel["target"]["role"], "targetMultiplicity": rel["target"]["multiplicity"],
                       "points": []}}
             for rel_id, rel in model.get("relationships", {}).items()]
    return {**diagram, "model": {"version": "4.0.0", "type": "ClassDiagram", "nodes": nodes, "edges": edges}}


def _diagram(isbn=False, genre=("FICTION", "POETRY")) -> dict:
    """The shelf diagram of ``_diagram_v3`` in the editor's current (v4) format."""
    return _to_v4(_diagram_v3(isbn=isbn, genre=genre))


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
    # M1, the CRM chain's intents: i01, i03, i02 (new class, and between existing classes), i04.
    "new_enumeration_and_an_optional_attribute_typed_by_it": dict(
        new_enumerations=[{"name": "Format", "literals": ["HARDCOVER", "EBOOK"]}],
        new_attributes=[{"class": "Book", "name": "format", "type": "Format", "optional": True}]),
    "derived_attribute": dict(new_attributes=[{"class": "Book", "name": "label", "type": "str", "derived": True}]),
    "association_of_a_new_class": dict(
        new_classes=[{"name": "Review", "attributes": [{"name": "stars", "type": "int"}]}],
        new_associations=[{"ends": [{"class": "Review", "name": "book", "multiplicity": "1"},
                                    {"class": "Book", "name": "reviews", "multiplicity": "0..*"}]}]),
    "association_between_existing_classes": dict(new_associations=[{"ends": [
        {"class": "Library", "name": "featured", "multiplicity": "0..1"},
        {"class": "Book", "name": "featuredIn", "multiplicity": "0..*"}]}]),
    "many_to_many_association": dict(new_associations=[{"ends": [
        {"class": "Book", "name": "shelvedIn", "multiplicity": "0..*"},
        {"class": "Library", "name": "shelved", "multiplicity": "0..*"}]}]),
    "optionality_change": dict(optionality_changes=[{"class": "Book", "name": "pages", "optional": True}]),
}


@pytest.mark.parametrize("sync", list(_SYNC_VARIANTS.values()), ids=list(_SYNC_VARIANTS))
def test_the_model_stored_after_a_sync_regenerates_the_stored_files(tmp_path, monkeypatch, sync):
    app = _seed(tmp_path, _diagram(), user_diagram=_diagram())

    orch = _modify(monkeypatch, app, _diagram(), **sync)

    assert orch._regeneration is not None and orch._regeneration.method == METHOD_MERGE
    assert orch._model_sync["status"] == "synced" and "left_out" not in orch._model_sync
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

    nodes = class_buml_to_json(model)["nodes"]
    enumeration = next(n for n in nodes if n["data"].get("name") == "Genre")
    assert [row["name"] for row in enumeration["data"]["attributes"]] == ["POETRY", "ESSAY", "DRAMA"]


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
    diagram = _diagram_v3(genre=("FICTION", "POETRY", "ZINE", "ATLAS"))
    elements = diagram["model"]["elements"]
    elements["c-book"]["attributes"] += ["a-zeta", "a-alpha"]
    elements["a-zeta"] = _attribute("a-zeta", "c-book", "zeta")
    elements["a-alpha"] = _attribute("a-alpha", "c-book", "alpha")
    elements["c-product"] = {"id": "c-product", "name": "Product", "type": "Class",
                             "attributes": ["p-sku", "p-name"], "methods": []}
    elements["p-sku"] = _attribute("p-sku", "c-product", "sku")
    elements["p-name"] = _attribute("p-name", "c-product", "name")
    return _to_v4(diagram)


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
    expected_model.get_class_by_name("Library").add_attribute(
        Property(name="city", type=StringType, is_optional=True))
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


_WIDER_SYNC = dict(
    new_enumerations=_SYNC_VARIANTS["new_enumeration_and_an_optional_attribute_typed_by_it"]["new_enumerations"],
    new_classes=_SYNC_VARIANTS["association_of_a_new_class"]["new_classes"],
    new_attributes=(_SYNC_VARIANTS["new_enumeration_and_an_optional_attribute_typed_by_it"]["new_attributes"]
                    + _SYNC_VARIANTS["derived_attribute"]["new_attributes"]),
    new_associations=(_SYNC_VARIANTS["association_of_a_new_class"]["new_associations"]
                      + _SYNC_VARIANTS["association_between_existing_classes"]["new_associations"]
                      + _SYNC_VARIANTS["many_to_many_association"]["new_associations"]),
    optionality_changes=_SYNC_VARIANTS["optionality_change"]["optionality_changes"],
)


def _diagram_after_wider_syncs(tmp_path) -> dict:
    """The shelf diagram after an earlier run's sync of every M1 operation, as that run stored it."""
    from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.class_diagram_converter import (
        class_buml_to_json,
    )

    model = _model(_diagram())
    orch = LLMOrchestrator(llm_client=_DeltaClient([]), domain_model=model, output_dir=str(tmp_path),
                           enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False)
    orch._apply_model_deltas(json.loads(json.dumps(_WIDER_SYNC)))
    assert not orch._model_sync_left_out
    return {**_diagram(), "model": {**class_buml_to_json(model), "type": "ClassDiagram"}}


def test_wider_elements_kept_from_earlier_runs_keep_their_place_in_the_generated_files(tmp_path, monkeypatch):
    """K1 for M1: the user's diagram, sent again, lacks an earlier sync's enumeration, the optional and
    derived attributes, the class and its associations, and Book.pages made optional; all are kept, so
    this run's regeneration changes only what this run's sync (Library.city) changes."""
    stored_diagram = _diagram_after_wider_syncs(tmp_path)
    app = _seed(tmp_path, stored_diagram, user_diagram=_diagram())

    orch = _modify(monkeypatch, app, _diagram(), **_SYNC_VARIANTS["attribute_of_an_existing_class"])

    assert sorted(orch._kept_from_earlier_runs) == [
        "Book.format", "Book.label", "Book.pages: optional", "Book_Library", "Format", "Library_Book", "Review",
        "Review_Book"]
    assert orch._regeneration is not None and orch._regeneration.to_update == []
    expected_model = _model(stored_diagram)
    expected_model.get_class_by_name("Library").add_attribute(
        Property(name="city", type=StringType, is_optional=True))
    expected, error = regeneration_module._generate(GENERATOR, expected_model, OUT_DIR)
    assert not error
    moved = sorted(rel for rel in expected if (app / rel).read_bytes() != expected[rel])
    assert moved == []
    _assert_the_attached_model_regenerates_the_store(app)
    _assert_the_next_regeneration_merges(app)


def test_the_model_stored_after_a_resumed_wider_sync_regenerates_the_stored_files(tmp_path, monkeypatch):
    app = _seed(tmp_path, _diagram(), user_diagram=_diagram())
    orch = _modify(monkeypatch, app, _diagram(), **json.loads(json.dumps(_WIDER_SYNC)))
    assert "left_out" not in orch._model_sync
    state = json.loads(json.dumps(orch._modify_checkpoint_state()))
    stored_files = load_generator_output(str(app), OUT_DIR).files

    resumed = LLMOrchestrator(llm_client=_DeltaClient([]), domain_model=_model(_diagram()), output_dir=str(app),
                              enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False)
    resumed._restore_modify_state(state)

    generated, error = regeneration_module._generate(GENERATOR, resumed.domain_model, OUT_DIR)
    assert not error and generated == stored_files
    _assert_the_attached_model_regenerates_the_store(app)
    _assert_the_next_regeneration_merges(app)


def _synced(model, tmp_path):
    """``model`` changed the way a model sync changes the run's model in place."""
    model.get_class_by_name("Library").add_attribute(Property(name="city", type=StringType))
    product = Class(name="Product")
    product.add_attribute(Property(name="sku", type=StringType))
    product.add_attribute(Property(name="name", type=StringType))
    model.add_type(product)
    model.get_type_by_name("Genre").add_literal(EnumerationLiteral(name="ESSAY"))
    # M1: a new enumeration (literals not by name), an optional attribute typed by it, derived attributes,
    # associations (one to many with an end not navigable, many to many) and an attribute made optional.
    orch = LLMOrchestrator(llm_client=_DeltaClient([]), domain_model=model, output_dir=str(tmp_path),
                           enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False)
    orch._apply_model_deltas({
        "new_enumerations": [{"name": "Edition", "literals": ["SECOND", "FIRST"]}],
        "new_attributes": [
            {"class": "Book", "name": "edition", "type": "Edition", "optional": True},
            {"class": "Book", "name": "label", "type": "str", "derived": True},
            {"class": "Product", "name": "rank", "type": "int", "derived": True, "optional": True}],
        "new_associations": [
            {"ends": [{"class": "Product", "name": "book", "multiplicity": "1"},
                      {"class": "Book", "name": "products", "multiplicity": "0..*", "navigable": False}]},
            {"ends": [{"class": "Book", "name": "stockedBy", "multiplicity": "0..*"},
                      {"class": "Library", "name": "stock", "multiplicity": "0..*"}]}],
        "optionality_changes": [{"class": "Book", "name": "pages", "optional": True}]})
    assert not orch._model_sync_left_out
    return model


def test_the_exported_model_keeps_what_the_wider_sync_added(tmp_path):
    """The flags, the associations' ends and the new enumeration's literal order survive the export."""
    from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.class_diagram_converter import (
        class_buml_to_json,
    )
    from besser.utilities.utils import sort_by_timestamp

    synced = _synced(_model(_diagram()), tmp_path)
    exported = _model({**_diagram(), "model": {**class_buml_to_json(synced), "type": "ClassDiagram"}})

    def without_ids(value):
        if isinstance(value, dict):
            return {key: without_ids(item) for key, item in value.items() if key != "id"}
        return value

    assert without_ids(model_summary(exported)) == without_ids(model_summary(synced))
    assert [lit.name for lit in sort_by_timestamp(exported.get_type_by_name("Edition").literals)] == [
        "SECOND", "FIRST"]

    def ends(model):
        return {(a.name, e.name): (e.is_navigable, e.multiplicity.min, e.multiplicity.max)
                for a in model.associations for e in a.ends}

    assert ends(exported) == ends(synced)
    assert len(ends(synced)) == 2 * 3 and ends(synced)[("Product_Book", "products")] == (False, 0, 9999)


@pytest.mark.parametrize("generator", sorted(REGENERABLE_GENERATORS))
def test_every_regenerable_generator_generates_the_same_from_the_exported_model(generator, tmp_path):
    """What the run generated from its synced model, the exported model generates too."""
    from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.class_diagram_converter import (
        class_buml_to_json,
    )

    synced = _synced(_model(_diagram()), tmp_path)
    exported = _model({**_diagram(), "model": {**class_buml_to_json(synced), "type": "ClassDiagram"}})
    out_dir = _APPLICATION_OUTPUT_DIRS[generator]

    in_run, error = regeneration_module._generate(generator, synced, out_dir)
    assert not error
    assert regeneration_module._generate(generator, exported, out_dir) == (in_run, "")


def test_the_agent_is_told_which_elements_the_model_gained_and_that_their_code_is_written(tmp_path, monkeypatch):
    """The regeneration note named files, never elements: on the live CRM chains the agent rewrote by hand
    the foreign keys, Create fields and router lines regeneration had just written for the synced model."""
    app = _seed(tmp_path, _diagram(), user_diagram=_diagram())

    orch = _modify(monkeypatch, app, _diagram(), **json.loads(json.dumps(_WIDER_SYNC)))

    section = orch._inventory.split("## Regenerated files\n", 1)[1]
    synced = section.splitlines()[0]
    assert synced == (
        "Model sync added to the class model from this request: enumeration Format (HARDCOVER, EBOOK); "
        "class Review; Book.format (optional); Book.label (derived); association Review_Book (Review.book [1], "
        "Book.reviews [0..*]); association Library_Book (Library.featured [0..1], Book.featuredIn [0..*]); "
        "association Book_Library (Book.shelvedIn [0..*], Library.shelved [0..*]); Book.pages made optional. "
        "BESSER regenerated their code from the model (database model, API schemas and routes, in the files "
        "below): do not write it again. A derived attribute is left out of the Create schema and stored with "
        "a default; the code that computes its value is yours.")
    assert "BESSER regenerated the generated files nobody had edited" in section
    # Phase 2 opens with the same note.
    assert synced in orch._modify_scoped_issues([])[0]


def test_no_element_is_named_when_regeneration_did_not_run(tmp_path, monkeypatch):
    app = _seed(tmp_path, _diagram(), user_diagram=_diagram())
    orch = LLMOrchestrator(
        llm_client=_DeltaClient([], **_SYNC_VARIANTS["optionality_change"]), domain_model=_model(_diagram()),
        output_dir=str(app), enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False,
        source_project_export=_export(_diagram()))
    _neutralise_modify_phases(monkeypatch, orch)
    orch._seed_generator_used = None  # an app written without a BESSER generator
    orch.modify("Make pages optional")

    assert orch._model_sync["status"] == "synced"
    assert "Model sync added" not in orch._inventory


def test_the_agent_is_not_told_the_code_is_written_where_regeneration_kept_an_edited_file(tmp_path, monkeypatch):
    """Review: an edit next to Library.name kept sql_alchemy.py as it was (the merge conflicted), and the
    note still said the database model was regenerated, "do not write it again", above the regeneration's
    own "apply the model change to them yourself": the agent could leave the column out."""
    app = _seed(tmp_path, _diagram(), user_diagram=_diagram())
    sql = app / OUT_DIR / "sql_alchemy.py"
    text = sql.read_text(encoding="utf-8")
    name = next(line for line in text[text.index("class Library"):].splitlines() if line.strip().startswith("name:"))
    sql.write_text(text.replace(name, name + "  # edited by hand", 1), encoding="utf-8")

    orch = _modify(monkeypatch, app, _diagram(), **_SYNC_VARIANTS["attribute_of_an_existing_class"])

    assert [update.path for update in orch._regeneration.to_update] == [f"{OUT_DIR}/sql_alchemy.py"]
    synced = orch._inventory.split("## Regenerated files\n", 1)[1].splitlines()[0]
    assert synced == (
        "Model sync added to the class model from this request: Library.city (optional). BESSER regenerated their "
        "code from the model (database model, API schemas and routes, in the files below): do not write it again, "
        "except in the edited files below that were kept as they are, where you apply the change yourself.")


def test_the_agent_is_not_told_the_code_is_written_when_regeneration_wrote_no_file(tmp_path):
    from besser.spec_driven_agent.pipeline.regeneration import FileUpdate, Regeneration

    orch = LLMOrchestrator(llm_client=_DeltaClient([]), domain_model=_model(_diagram()), output_dir=str(tmp_path),
                           enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False)
    orch._model_sync = {"status": "synced", "added_classes": ["Library"]}
    orch._regeneration = Regeneration(generator=GENERATOR, to_update=[FileUpdate(path=f"{OUT_DIR}/sql_alchemy.py")])

    assert orch._regeneration_note().splitlines()[0] == (
        "Model sync added to the class model from this request: class Library. BESSER wrote none of their "
        "code: the files below say where you apply the change yourself.")
