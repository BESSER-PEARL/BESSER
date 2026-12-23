"""What the app's ORM code has that the class diagram lacks (``model_drift``).

Run 519276c8 (2026-12-02, an edit run) added ``Recommendation.rating`` and three
``RecommendationCategory`` literals to the code; the delivered ``buml/`` had
neither and nothing said so, so the next regeneration from the model would drop them.
"""
import json

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass,
    BinaryAssociation,
    Class,
    DateType,
    DomainModel,
    Enumeration,
    EnumerationLiteral,
    Generalization,
    IntegerType,
    Multiplicity,
    Property,
    StringType,
)
from besser.generators.sql_alchemy.sql_alchemy_generator import SQLAlchemyGenerator
from besser.spec_driven_agent.validation.model_conformance import model_drift, model_elements_not_in_code

NOTHING = {"classes": [], "attributes": [], "enumerations": [], "literals": [], "associations": [], "optionality": []}
NONE_MISSING = {"classes": [], "attributes": [], "associations": []}


def _recommendations() -> DomainModel:
    category = Enumeration(name="Category", literals={EnumerationLiteral(name=n) for n in ("Book", "Film")})
    recommendation = Class(name="Recommendation")
    recommendation.attributes = {Property(name="title", type=StringType), Property(name="category", type=category)}
    return DomainModel(name="Recommendations", types={recommendation, category})


def _shop() -> DomainModel:
    """Inheritance, an association class, a self association, a modelled key and an enumeration."""
    status = Enumeration(name="Status", literals={EnumerationLiteral(name=n) for n in ("Open", "Closed")})
    party = Class(name="Party")
    party.attributes = {Property(name="code", type=StringType, is_id=True), Property(name="name", type=StringType)}
    customer = Class(name="Customer")
    customer.attributes = {Property(name="points", type=IntegerType)}
    product = Class(name="Product")
    product.attributes = {Property(name="label", type=StringType), Property(name="status", type=status)}
    orders = BinaryAssociation(name="Orders", ends={
        Property(name="buyers", type=customer, multiplicity=Multiplicity(0, "*")),
        Property(name="products", type=product, multiplicity=Multiplicity(0, "*"))})
    line = AssociationClass(name="OrderLine", attributes={Property(name="quantity", type=IntegerType)},
                            association=orders)
    parts = BinaryAssociation(name="Parts", ends={
        Property(name="whole", type=product, multiplicity=Multiplicity(0, 1)),
        Property(name="parts", type=product, multiplicity=Multiplicity(0, "*"))})
    return DomainModel(name="Shop", types={status, party, customer, product, line},
                       associations={orders, parts},
                       generalizations={Generalization(general=party, specific=customer)})


def _deals() -> DomainModel:
    """What model sync now adds (M1): optional and derived attributes (one of an enumeration, which the
    generator makes nullable), a one-to-many, a self and a many-to-many association."""
    stage = Enumeration(name="Stage", literals={EnumerationLiteral(name=n) for n in ("LEAD", "WON")})
    deal = Class(name="Deal")
    deal.attributes = {Property(name="title", type=StringType), Property(name="closeDate", type=DateType),
                       Property(name="note", type=StringType, is_optional=True),
                       Property(name="fullTitle", type=StringType, is_derived=True),
                       Property(name="state", type=stage, is_derived=True)}
    line = Class(name="DealLine")
    line.attributes = {Property(name="quantity", type=IntegerType)}
    tag = Class(name="Tag")
    tag.attributes = {Property(name="label", type=StringType)}
    lines = BinaryAssociation(name="DealLine_Deal", ends={
        Property(name="lineDeal", type=deal, multiplicity=Multiplicity(1, 1)),
        Property(name="lines", type=line, multiplicity=Multiplicity(0, "*"))})
    parent = BinaryAssociation(name="Deal_Deal", ends={
        Property(name="parent", type=deal, multiplicity=Multiplicity(0, 1)),
        Property(name="children", type=deal, multiplicity=Multiplicity(0, "*"))})
    tags = BinaryAssociation(name="Deal_Tag", ends={
        Property(name="tags", type=tag, multiplicity=Multiplicity(0, "*")),
        Property(name="deals", type=deal, multiplicity=Multiplicity(0, "*"))})
    return DomainModel(name="Deals", types={stage, deal, line, tag}, associations={lines, parent, tags})


def _quiz() -> DomainModel:
    """b05-n1's ``Question.metadata`` and a ``registry``: the generator maps them as ``metadata_`` and
    ``registry_`` (SQLAlchemy reserves the names) and keeps the column names."""
    question = Class(name="Question")
    question.attributes = {Property(name="text", type=StringType),
                           Property(name="metadata", type=StringType, is_optional=True),
                           Property(name="registry", type=IntegerType)}
    return DomainModel(name="Quiz", types={question})


def _mail() -> DomainModel:
    """Names Python cannot use: the generator writes ``from_`` and ``in_``, and ``as_`` for the links of ``A``."""
    mail = Class(name="Mail", attributes={Property(name="from", type=StringType)})
    folder = Class(name="Folder", attributes={Property(name="class", type=StringType)})
    holds = BinaryAssociation(name="Holds", ends={
        Property(name="in", type=folder, multiplicity=Multiplicity(0, 1)),
        Property(name="import", type=mail, multiplicity=Multiplicity(0, "*"))})
    marks = BinaryAssociation(name="Marks", ends={
        Property(name="is", type=folder, multiplicity=Multiplicity(0, "*")),
        Property(name="not", type=mail, multiplicity=Multiplicity(0, "*"))})
    link = AssociationClass(name="A", attributes={Property(name="with", type=StringType)}, association=marks)
    return DomainModel(name="Mails", types={mail, folder, link}, associations={holds, marks})


def _generate(model, tmp_path):
    SQLAlchemyGenerator(model, output_dir=str(tmp_path)).generate()
    return tmp_path / "sql_alchemy.py"


@pytest.mark.parametrize("model", [_recommendations, _shop, _deals, _quiz, _mail])
def test_the_generators_own_code_has_no_drift(model, tmp_path):
    _generate(model(), tmp_path)
    assert model_drift(str(tmp_path), model()) == NOTHING


def test_what_the_code_adds_is_drift_by_element(tmp_path):
    orm = _generate(_recommendations(), tmp_path)
    text = orm.read_text(encoding="utf-8")
    # What the edit run's agent wrote: a column, enumeration literals, a class and an enumeration.
    text = text.replace('    Film = "Film"\n', '    Film = "Film"\n    Podcast = "Podcast"\n    Game = "Game"\n')
    text = text.replace('    __tablename__ = "recommendation"\n',
                        '    __tablename__ = "recommendation"\n    rating: Mapped_[int] = mapped_column(Integer_)\n')
    text += ('\nclass Mood(enum.Enum):\n    Happy = "Happy"\n\n'
             'class Note(Base):\n    __tablename__ = "note"\n    id: Mapped_[int] = mapped_column(primary_key=True)\n'
             '    body: Mapped_[str] = mapped_column(Text_())\n')
    orm.write_text(text, encoding="utf-8")

    assert model_drift(str(tmp_path), _recommendations()) == {
        **NOTHING, "classes": ["Note"], "attributes": ["Recommendation.rating"], "enumerations": ["Mood"],
        "literals": ["Category.Game", "Category.Podcast"]}


def test_links_and_optionality_the_code_has_and_the_model_lacks_are_drift(tmp_path):
    """M1, CRM chain i02 and i04: the agent hand-wrote DealLine's link to a product (key column and
    relationship) and made closeDate optional in the ORM; model sync can say both now, and a later
    regeneration from a model without them drops them. The drift check never compared either."""
    orm = _generate(_deals(), tmp_path)
    text = orm.read_text(encoding="utf-8")
    for old, new in (
            ("    closeDate: Mapped_[dt_date] = mapped_column(Date_)",
             "    closeDate: Mapped_[Optional_[dt_date]] = mapped_column(Date_, nullable=True)"),
            ('    note: Mapped_[Optional_[str]] = mapped_column(Text_().with_variant(String_(4000), "oracle"), '
             'nullable=True)',
             '    note: Mapped_[str] = mapped_column(Text_().with_variant(String_(4000), "oracle"))'),
            ('    __tablename__ = "dealline"\n',
             '    __tablename__ = "dealline"\n    product_id: Mapped_[int] = mapped_column(ForeignKey_("product.id"))\n'
             '    product: Mapped_["Product"] = relationship("Product")\n')):
        assert old in text, old
        text = text.replace(old, new)
    text += '\nDeal.watchers: Mapped_[List_["Tag"]] = relationship("Tag")\n'
    orm.write_text(text, encoding="utf-8")

    assert model_drift(str(tmp_path), _deals()) == {
        **NOTHING, "associations": ["Deal.watchers", "DealLine.product"],
        "optionality": ["Deal.closeDate (optional)", "Deal.note (required)"]}


def test_an_app_without_an_orm_file_is_not_compared(tmp_path):
    (tmp_path / "server.js").write_text("// another stack\n", encoding="utf-8")
    assert model_drift(str(tmp_path), _recommendations()) is None
    assert model_elements_not_in_code(str(tmp_path), _recommendations()) is None


@pytest.mark.parametrize("model", [_recommendations, _shop, _deals, _quiz, _mail])
def test_the_generators_own_code_lacks_nothing_of_its_model(model, tmp_path):
    _generate(model(), tmp_path)
    assert model_elements_not_in_code(str(tmp_path), model()) == NONE_MISSING


def test_what_an_edit_removed_from_the_code_is_listed_by_model_element(tmp_path):
    """An edit removed a field and an association from the code; the class diagram kept both and
    nothing said so (renames and removals never reach the model)."""
    orm = _generate(_shop(), tmp_path)
    kept = [line for line in orm.read_text(encoding="utf-8").splitlines(keepends=True)
            if not line.lstrip().startswith(("label:", "Product.whole", "Product.parts", "whole_id"))]
    orm.write_text("".join(kept), encoding="utf-8")

    assert model_elements_not_in_code(str(tmp_path), _shop()) == {
        "classes": [], "attributes": ["Product.label"], "associations": ["Parts"]}


# -- the recipe and BESSER_GENERATION.md ---------------------------------------


def _orchestrator(tmp_path, model):
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
    from besser.spec_driven_agent.providers.llm_client import UsageTracker

    class _Client:
        model = "mock-model"
        usage = UsageTracker("mock-model")

        def chat(self, **kwargs):
            raise AssertionError("no LLM call expected")

    return LLMOrchestrator(llm_client=_Client(), domain_model=model, output_dir=str(tmp_path),
                           enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False)


def _recipe(tmp_path) -> dict:
    with open(tmp_path / ".besser_recipe.json", encoding="utf-8") as f:
        return json.load(f)


def test_the_recipe_records_the_drift_after_model_sync(tmp_path):
    (tmp_path / "backend").mkdir()
    orm = _generate(_recommendations(), tmp_path / "backend")
    orm.write_text(orm.read_text(encoding="utf-8").replace(
        '    Film = "Film"\n', '    Film = "Film"\n    Podcast = "Podcast"\n'), encoding="utf-8")
    orch = _orchestrator(tmp_path, _recommendations())

    orch._save_recipe("add podcasts", 1.0)
    assert _recipe(tmp_path)["model_drift"] == {"status": "found", **NOTHING, "literals": ["Category.Podcast"],
                                                "not_in_code": NONE_MISSING}

    # Model sync added the literal to the run's model: the model describes the code again.
    orch._apply_new_literals([{"enumeration": "Category", "literals": ["Podcast"]}])
    orch._save_recipe("add podcasts", 1.0)
    assert _recipe(tmp_path)["model_drift"] == {"status": "none", **NOTHING, "not_in_code": NONE_MISSING}


def test_the_recipe_says_when_drift_was_not_compared(tmp_path):
    orch = _orchestrator(tmp_path, _recommendations())
    orch._save_recipe("build it", 1.0)
    assert _recipe(tmp_path)["model_drift"] == {"status": "not_checked", "reason": "no_sqlalchemy_models"}


def test_drift_is_a_line_of_the_run_summary():
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
        build_verification_report,
        run_summary_markdown,
    )

    recipe = {"model_drift": {"status": "found", **NOTHING, "attributes": ["Recommendation.rating"],
                              "literals": ["Category.Podcast"]}}
    summary = "\n".join(run_summary_markdown(recipe, build_verification_report({})))
    assert ("- Model drift: the code has `Recommendation.rating`, `Category.Podcast`, which the class "
            "diagram lacks; regenerating from the model would drop them") in summary
    for status in ("none", "not_checked"):
        summary = "\n".join(run_summary_markdown({"model_drift": {"status": status}}, build_verification_report({})))
        assert "Model drift" not in summary


def test_what_the_code_no_longer_has_is_recorded_and_reported(tmp_path):
    (tmp_path / "backend").mkdir()
    orm = _generate(_recommendations(), tmp_path / "backend")
    orm.write_text("".join(line for line in orm.read_text(encoding="utf-8").splitlines(keepends=True)
                           if not line.lstrip().startswith("title:")), encoding="utf-8")
    _orchestrator(tmp_path, _recommendations())._save_recipe("remove the title", 1.0)
    recipe = _recipe(tmp_path)
    assert recipe["model_drift"]["status"] == "found"
    assert recipe["model_drift"]["not_in_code"] == {**NONE_MISSING, "attributes": ["Recommendation.title"]}

    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
        build_verification_report,
        run_summary_markdown,
    )
    report = build_verification_report(recipe)
    [seen] = report.advisory
    assert seen.what == ("The class diagram has Recommendation.title, which the code does not have, so the "
                         "delivered model and the code differ there")
    assert "Model drift: the code has" not in "\n".join(run_summary_markdown(recipe, report))


def test_link_and_optionality_drift_are_lines_of_the_run_summary():
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
        build_verification_report,
        run_summary_markdown,
    )

    recipe = {"model_drift": {"status": "found", **NOTHING, "associations": ["DealLine.product"],
                              "optionality": ["Deal.closeDate (optional)"]}}
    summary = "\n".join(run_summary_markdown(recipe, build_verification_report({})))
    assert ("- Model drift: the code has `DealLine.product`, `Deal.closeDate (optional)`, which the class "
            "diagram lacks; regenerating from the model would drop them") in summary


def test_a_key_column_alone_is_link_drift_and_a_computed_column_is_no_optionality_drift(tmp_path):
    """Review: a hand-written ``<end>_id`` key with no relationship is a link the model lacks too, and a
    required attribute the agent turned into a ``column_property`` (computed) is not called optional."""
    orm = _generate(_deals(), tmp_path)
    text = orm.read_text(encoding="utf-8")
    title = '    title: Mapped_[str] = mapped_column(Text_().with_variant(String_(4000), "oracle"))\n'
    assert title in text
    text = text.replace(title, '    title = column_property(literal_column("\'deal\'"))\n'
                               '    owner_id: Mapped_[int] = mapped_column(ForeignKey_("tag.id"))\n')
    orm.write_text(text, encoding="utf-8")

    assert model_drift(str(tmp_path), _deals()) == {**NOTHING, "associations": ["Deal.owner"]}


def _talks() -> DomainModel:
    """A talk held at a venue (one) by a speaker of an optional company: two links to classes."""
    talk = Class(name="Talk")
    talk.attributes = {Property(name="title", type=StringType)}
    venue = Class(name="Venue")
    venue.attributes = {Property(name="name", type=StringType)}
    speaker = Class(name="Speaker")
    speaker.attributes = {Property(name="name", type=StringType),
                          Property(name="companyName", type=StringType, is_optional=True)}
    company = Class(name="Company")
    company.attributes = {Property(name="name", type=StringType)}
    held_at = BinaryAssociation(name="heldAt", ends={
        Property(name="talks", type=talk, multiplicity=Multiplicity(0, "*")),
        Property(name="venue", type=venue, multiplicity=Multiplicity(1, 1))})
    works_for = BinaryAssociation(name="worksFor", ends={
        Property(name="speakers", type=speaker, multiplicity=Multiplicity(0, "*")),
        Property(name="company", type=company, multiplicity=Multiplicity(0, 1))})
    return DomainModel(name="Talks", types={talk, venue, speaker, company}, associations={held_at, works_for})


def test_a_link_replaced_by_a_same_named_text_column_is_drift_both_ways(tmp_path):
    """Run 4fd8be2d (2026-12-08, a build run): the agent turned Event's link to Venue into a text column
    ``venue`` and Attendee's link to Organisation into a text column ``organisation`` (renamed from
    ``organisationName``), dropping each ``<end>_id`` key and relationship. The column's name is the
    association end's, so the drift check took it for the link: the recipe named only
    Attendee.organisationName, and the two links the code no longer has went unreported."""
    orm = _generate(_talks(), tmp_path)
    text = orm.read_text(encoding="utf-8")
    company_name = ('    companyName: Mapped_[Optional_[str]] = mapped_column(Text_().with_variant(String_(4000), '
                    '"oracle"), nullable=True)\n')
    for old, new in (
            ('    venue_id: Mapped_[int] = mapped_column(ForeignKey_("venue.id"), index=True)\n',
             '    venue: Mapped_[str] = mapped_column(Text_().with_variant(String_(4000), "oracle"))\n'),
            (company_name, company_name.replace("companyName", "company")),
            ('    company_id: Mapped_[int] = mapped_column(ForeignKey_("company.id"), nullable=True, index=True)\n', "")):
        assert old in text, old
        text = text.replace(old, new)
    text = "".join(line for line in text.splitlines(keepends=True)
                   if not line.startswith(("Venue.talks", "Talk.venue", "Company.speakers", "Speaker.company")))
    orm.write_text(text, encoding="utf-8")

    assert model_drift(str(tmp_path), _talks()) == {**NOTHING, "attributes": ["Speaker.company", "Talk.venue"]}
    assert model_elements_not_in_code(str(tmp_path), _talks()) == {
        "classes": [], "attributes": ["Speaker.companyName"], "associations": ["heldAt", "worksFor"]}


def test_the_generators_own_code_for_links_to_classes_has_no_drift(tmp_path):
    _generate(_talks(), tmp_path)
    assert model_drift(str(tmp_path), _talks()) == NOTHING
    assert model_elements_not_in_code(str(tmp_path), _talks()) == NONE_MISSING


def _registrations() -> DomainModel:
    """event_registration c28ae30: the association class Registration (Event - Attendee) with a required
    ``ticketType`` of the enumeration TicketType and an optional ``notes``."""
    from besser.BUML.metamodel.structural import DateTimeType

    ticket = Enumeration(name="TicketType", literals={EnumerationLiteral(name=n) for n in ("STANDARD", "VIP")})
    event, attendee = Class(name="Event"), Class(name="Attendee")
    event.attributes = {Property(name="title", type=StringType)}
    attendee.attributes = {Property(name="name", type=StringType)}
    link = BinaryAssociation(name="attendeeEvent", ends={
        Property(name="attendeeEvent", type=event, multiplicity=Multiplicity(0, "*")),
        Property(name="attendees", type=attendee, multiplicity=Multiplicity(0, "*"))})
    registration = AssociationClass(name="Registration", association=link, attributes={
        Property(name="registrationDate", type=DateTimeType), Property(name="ticketType", type=ticket),
        Property(name="notes", type=StringType, is_optional=True)})
    return DomainModel(name="Events", types={ticket, event, attendee, registration}, associations={link})


def _backend(model, tmp_path):
    from besser.generators.backend import BackendGenerator

    BackendGenerator(model, output_dir=str(tmp_path)).generate()
    return tmp_path / "sql_alchemy.py", tmp_path / "pydantic_classes.py"


def test_the_generators_own_backend_has_no_optionality_drift(tmp_path):
    _backend(_registrations(), tmp_path)
    assert model_drift(str(tmp_path), _registrations()) == NOTHING


@pytest.mark.parametrize("edited", ["column", "schemas"])
def test_a_required_attribute_the_code_defaults_or_makes_optional_is_optionality_drift(tmp_path, edited):
    """event_registration c28ae30 (run c71d5fbe): the model says Registration.ticketType is required, with no
    default; the agent defaulted the column to STANDARD and made the Create and link schemas' field
    Optional, so POST /registration/ took a registration without one. The recipe's optionality list
    stayed empty: the check read only the column's nullability."""
    orm, schemas = _backend(_registrations(), tmp_path)
    if edited == "column":
        text = orm.read_text(encoding="utf-8")
        column = "    ticketType: Mapped_[TicketType] = mapped_column(Enum(TicketType))\n"
        assert column in text
        orm.write_text(text.replace(column, column.replace("))", "), default=TicketType.STANDARD)")),
                       encoding="utf-8")
        expected = ["Registration.ticketType (optional)"]
    else:
        text = schemas.read_text(encoding="utf-8")
        assert text.count("    ticketType: TicketType\n") == 2 and text.count("    notes: Optional[str] = None\n") == 2
        text = text.replace("    ticketType: TicketType\n", "    ticketType: Optional[TicketType] = None\n")
        # And the other way: the optional notes made required in one of them.
        schemas.write_text(text.replace("    notes: Optional[str] = None\n", "    notes: str\n", 1), encoding="utf-8")
        expected = ["Registration.notes (required)", "Registration.ticketType (optional)"]

    assert model_drift(str(tmp_path), _registrations()) == {**NOTHING, "optionality": expected}


def test_a_column_mapped_under_another_name_is_judged_by_its_column_name(tmp_path):
    """Optionality of ``metadata_ = mapped_column("metadata", ...)`` is compared with ``metadata``."""
    orm = _generate(_quiz(), tmp_path)
    orm.write_text(orm.read_text(encoding="utf-8").replace(
        'mapped_column("metadata", Text_().with_variant(String_(4000), "oracle"), nullable=True)',
        'mapped_column("metadata", Text_().with_variant(String_(4000), "oracle"), nullable=False)'), encoding="utf-8")
    assert model_drift(str(tmp_path), _quiz()) == {**NOTHING, "optionality": ["Question.metadata (required)"]}


def test_a_column_named_apart_from_its_attribute_matches_either_name(tmp_path):
    """Hand-written ``title = mapped_column("book_title", ...)``: the model's ``title`` is the attribute."""
    book = Class(name="Book")
    book.attributes = {Property(name="title", type=StringType)}
    model = DomainModel(name="Shelf", types={book})
    orm = _generate(model, tmp_path)
    orm.write_text(orm.read_text(encoding="utf-8").replace(
        "title: Mapped_[str] = mapped_column(", 'title: Mapped_[str] = mapped_column("book_title", '), encoding="utf-8")
    assert 'mapped_column("book_title", ' in orm.read_text(encoding="utf-8")
    assert model_drift(str(tmp_path), model) == NOTHING
    assert model_elements_not_in_code(str(tmp_path), model) == NONE_MISSING
