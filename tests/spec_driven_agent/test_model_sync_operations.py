"""Model sync's wider operations (M1): new enumerations, optional and derived attributes, binary
associations and optionality changes of existing attributes.

Live CRM chains (s34, six chains of an internal benchmark): in 17 of 18 structural requests the agent
hand-wrote into generator-owned files exactly the changes model sync could not express, and those
hand-edits are what later conflicted with regeneration. The four modify intents, as model sync now
answers them (the scripted ``_DeltaClient`` replies below are the ideal answers):

* i01, a priority LOW / MEDIUM / HIGH that a deal may lack: a new enumeration and an optional
  attribute typed by it (live: ``Deal.priority: DealPriority`` refused, no list for enumerations);
* i02, products and deal lines: two new classes and two associations (live: classes only, the
  agent wrote the foreign keys, relationships, Create fields and existence checks by hand);
* i03, a full name the server computes: a derived attribute (live: a plain required ``str``, so the
  regenerated router read ``contact_data.fullName`` and the agent rewrote those lines);
* i04, ``closeDate`` becomes optional: an optionality change (live: no list could say it).
"""
from __future__ import annotations

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation,
    Class,
    DateType,
    DomainModel,
    Enumeration,
    EnumerationLiteral,
    FloatType,
    Multiplicity,
    Property,
    StringType,
)
from besser.spec_driven_agent.pipeline.modify_run import earlier_sync_elements, model_sync_record
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning.model_change import model_summary
from besser.utilities.utils import sort_by_timestamp
from tests.spec_driven_agent.test_modify_model_sync import _CountingClient, _DeltaClient, _source_export


def _crm() -> DomainModel:
    """The benchmark's CRM, cut down: Deal (title, amount, stage, closeDate), Contact (firstName,
    lastName, employer_id), Company (name), the enumeration DealStage and Deal.account -> Company."""
    stage = Enumeration(name="DealStage", literals={EnumerationLiteral(name=n) for n in ("LEAD", "WON")})
    deal = Class(name="Deal")
    for name, attribute_type in (("title", StringType), ("amount", FloatType), ("stage", stage),
                                 ("closeDate", DateType)):
        deal.add_attribute(Property(name=name, type=attribute_type))
    contact = Class(name="Contact")
    for name in ("firstName", "lastName", "employer_id"):
        contact.add_attribute(Property(name=name, type=StringType))
    company = Class(name="Company")
    company.add_attribute(Property(name="code", type=StringType, is_id=True))
    company.add_attribute(Property(name="name", type=StringType))
    deal_with = BinaryAssociation(name="DealWith", ends={
        Property(name="account", type=company, multiplicity=Multiplicity(0, 1)),
        Property(name="deals", type=deal, multiplicity=Multiplicity(0, "*"))})
    return DomainModel(name="CRM", types={stage, deal, contact, company}, associations={deal_with})


def _sync(tmp_path, domain=None, request="change the CRM", **reply) -> LLMOrchestrator:
    orch = LLMOrchestrator(
        llm_client=_DeltaClient(reply.pop("new_classes", []), **reply), domain_model=domain or _crm(),
        output_dir=str(tmp_path), enable_tracing=False, enable_checkpointing=False,
        enable_toolchain_validation=False, source_project_export=_source_export())
    orch._derive_and_apply_model_deltas(request)
    return orch


def _left_out(orch) -> dict[str, str]:
    return {entry["element"]: entry["reason"] for entry in orch._model_sync.get("left_out") or []}


def _exported(orch) -> DomainModel:
    """The updated project export's class diagram, read back as a run reads a request."""
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.model_assembly import (
        class_diagram_model,
    )

    return class_diagram_model(orch._updated_project_export["diagrams"]["ClassDiagram"][0])


def _ends(model, cls: str) -> dict[str, tuple[str, int, int, bool]]:
    """The association ends ``cls`` reaches: name -> (class at the end, min, max, navigable)."""
    return {end.name: (end.type.name, end.multiplicity.min, end.multiplicity.max, end.is_navigable)
            for end in model.get_class_by_name(cls).association_ends()}


def _attribute(model, cls: str, name: str):
    return next(a for a in model.get_class_by_name(cls).attributes if a.name == name)


# -- (1) new enumerations, and attributes typed by them -------------------------------------------


I01 = dict(new_enumerations=[{"name": "DealPriority", "literals": ["LOW", "MEDIUM", "HIGH"]}],
           new_attributes=[{"class": "Deal", "name": "priority", "type": "DealPriority", "optional": True}])


def test_a_new_enumeration_and_an_optional_attribute_typed_by_it(tmp_path):
    """i01: the answer named Deal.priority typed by a new DealPriority, and nothing could add it."""
    orch = _sync(tmp_path, **I01)

    priority = orch.domain_model.get_type_by_name("DealPriority")
    assert isinstance(priority, Enumeration)
    assert [lit.name for lit in sort_by_timestamp(priority.literals)] == ["LOW", "MEDIUM", "HIGH"]
    attribute = _attribute(orch.domain_model, "Deal", "priority")
    assert (attribute.type, attribute.is_optional, attribute.is_derived) == (priority, True, False)
    assert orch._model_sync["status"] == "synced" and "left_out" not in orch._model_sync
    assert orch._model_sync["added_enumerations"] == ["DealPriority"]
    assert orch._model_sync["added_attributes"] == ["Deal.priority"]
    assert "new_enumerations" not in orch._model_sync["not_covered"]

    exported = _exported(orch)
    assert {lit.name for lit in exported.get_type_by_name("DealPriority").literals} == {"LOW", "MEDIUM", "HIGH"}
    assert _attribute(exported, "Deal", "priority").is_optional is True


@pytest.mark.parametrize("enumeration, reason", [
    ({"name": "dealstage", "literals": ["A"]}, "the model already has a type of that name"),
    ({"name": "Deal", "literals": ["A"]}, "the model already has a type of that name"),
    ({"name": "Priority", "literals": []}, "it has no literals"),
    ({"name": "Priority", "literals": "LOW"}, "it has no literals"),
    ({"name": "Priority", "literals": ["LOW", "low"]}, "its literal 'low' repeats another"),
    ({"name": "Priority", "literals": ["LOW", "very high"]}, "its literal 'very high' is not an ASCII identifier"),
    ({"name": "Priority", "literals": ["LOW", "None"]}, "its literal 'None' is a Python keyword"),
])
def test_a_new_enumeration_the_model_cannot_hold_is_left_out_whole(tmp_path, enumeration, reason):
    """Half an enumeration is a wrong set of values, so one bad literal leaves the whole one out."""
    orch = _sync(tmp_path, new_enumerations=[enumeration])

    assert {e.name for e in orch.domain_model.get_enumerations()} == {"DealStage"}
    assert _left_out(orch) == {enumeration["name"]: reason}
    assert (orch._model_sync["status"], orch._model_sync["reason"]) == ("empty", "all_left_out")


def test_an_enumeration_with_a_name_that_is_no_identifier_is_left_out(tmp_path):
    orch = _sync(tmp_path, new_enumerations=[{"name": "Deal Priority", "literals": ["LOW"]}])
    assert _left_out(orch) == {"Deal Priority": "not an ASCII identifier"}


# -- (2) optional and derived attributes ----------------------------------------------------------


I03 = dict(new_attributes=[{"class": "Contact", "name": "fullName", "type": "str", "derived": True}])


def test_a_derived_attribute_is_neither_required_nor_sent_by_clients(tmp_path):
    """i03: fullName was synced as a plain required str; the regenerated Create schema then required
    it and the router read ``contact_data.fullName``, which the agent rewrote by hand."""
    from besser.spec_driven_agent.pipeline import regeneration as regeneration_module

    orch = _sync(tmp_path, **I03)

    attribute = _attribute(orch.domain_model, "Contact", "fullName")
    assert (attribute.is_derived, attribute.is_optional) == (True, False)
    assert orch._model_sync["added_attributes"] == ["Contact.fullName"]
    assert _attribute(_exported(orch), "Contact", "fullName").is_derived is True

    files, error = regeneration_module._generate("generate_fastapi_backend", orch.domain_model, "backend")
    assert not error
    schemas = files["backend/pydantic_classes.py"].decode()
    create = schemas.split("class ContactCreate", 1)[1].split("\nclass ", 1)[0]
    assert "fullName" not in create
    assert "contact_data.fullName" not in files["backend/routers/contact.py"].decode()
    # The column has a default (NOT NULL without one would fail every create); the API returns it.
    assert 'fullName: Mapped_[str] = mapped_column(Text_().with_variant(String_(4000), "oracle"), default="")' in (
        files["backend/sql_alchemy.py"].decode())
    assert "`fullName` str" in files["backend/API.md"].decode()


def test_a_new_class_takes_optional_and_derived_attributes(tmp_path):
    orch = _sync(tmp_path, new_classes=[{"name": "Invoice", "attributes": [
        {"name": "number", "type": "str"},
        {"name": "note", "type": "str", "optional": True},
        {"name": "total", "type": "float", "derived": True}]}])

    invoice = orch.domain_model.get_class_by_name("Invoice")
    assert {a.name: (a.is_optional, a.is_derived) for a in invoice.attributes} == {
        "number": (False, False), "note": (True, False), "total": (False, True)}


@pytest.mark.parametrize("flags", [{"optional": "yes"}, {"derived": 1}, {"optional": None}])
def test_an_attribute_whose_flag_is_no_boolean_is_left_out(tmp_path, flags):
    orch = _sync(tmp_path, new_attributes=[{"class": "Deal", "name": "priority", "type": "str", **flags}],
                 new_classes=[{"name": "Invoice", "attributes": [{"name": "note", "type": "str", **flags},
                                                                 {"name": "number", "type": "str"}]}])

    key = next(iter(flags))
    assert _left_out(orch) == {"Deal.priority": f"its {key} flag is not true or false",
                               "Invoice.note": f"its {key} flag is not true or false"}
    assert {a.name for a in orch.domain_model.get_class_by_name("Invoice").attributes} == {"number"}


# -- (3) binary associations ----------------------------------------------------------------------


I02 = dict(
    new_classes=[{"name": "Product", "attributes": [{"name": "name", "type": "str"}, {"name": "sku", "type": "str"},
                                                    {"name": "unitPrice", "type": "float"}]},
                 {"name": "DealLine", "attributes": [{"name": "quantity", "type": "int"},
                                                     {"name": "unitPrice", "type": "float"}]}],
    new_associations=[
        {"ends": [{"class": "DealLine", "name": "lineDeal", "multiplicity": "1"},
                  {"class": "Deal", "name": "lines", "multiplicity": "0..*"}]},
        {"ends": [{"class": "DealLine", "name": "product", "multiplicity": "1"},
                  {"class": "Product", "name": "productLines", "multiplicity": "0..*"}]}])


def test_associations_of_new_classes(tmp_path):
    """i02: the classes were synced without their links; the agent wrote the foreign keys,
    relationships, Create fields, existence checks and delete guards by hand."""
    orch = _sync(tmp_path, **I02)

    model = orch.domain_model
    assert _ends(model, "DealLine") == {"lineDeal": ("Deal", 1, 1, True), "product": ("Product", 1, 1, True)}
    assert _ends(model, "Deal")["lines"] == ("DealLine", 0, 9999, True)
    assert _ends(model, "Product") == {"productLines": ("DealLine", 0, 9999, True)}
    assert orch._model_sync["added_classes"] == ["DealLine", "Product"]
    assert orch._model_sync["added_associations"] == ["DealLine_Deal", "DealLine_Product"]
    assert "left_out" not in orch._model_sync
    assert not model.validate(raise_exception=False)["errors"]

    exported = _exported(orch)
    assert _ends(exported, "DealLine") == _ends(model, "DealLine")
    assert {a.name for a in exported.associations} == {"DealWith", "DealLine_Deal", "DealLine_Product"}


def test_an_association_between_existing_classes_and_one_not_navigable_back(tmp_path):
    orch = _sync(tmp_path, new_associations=[{"ends": [
        {"class": "Deal", "name": "primaryContact", "multiplicity": "0..1"},
        {"class": "Contact", "name": "primaryDeals", "multiplicity": "0..*", "navigable": False}]}])

    assert _ends(orch.domain_model, "Deal")["primaryContact"] == ("Contact", 0, 1, True)
    assert _ends(orch.domain_model, "Contact")["primaryDeals"] == ("Deal", 0, 9999, False)
    assert orch._model_sync["added_associations"] == ["Deal_Contact"]


def test_an_association_name_already_taken_gets_a_number(tmp_path):
    first = {"ends": [{"class": "Deal", "name": "buyer", "multiplicity": "0..1"},
                      {"class": "Contact", "name": "bought", "multiplicity": "0..*"}]}
    second = {"ends": [{"class": "Deal", "name": "seller", "multiplicity": "0..1"},
                       {"class": "Contact", "name": "sold", "multiplicity": "0..*"}]}
    orch = _sync(tmp_path, new_associations=[first, second])
    assert orch._model_sync["added_associations"] == ["Deal_Contact", "Deal_Contact_1"]


def _end(cls, name, multiplicity="0..1", **more):
    return {"class": cls, "name": name, "multiplicity": multiplicity, **more}


def _asked(cls, name, multiplicity="1", **more):
    """An end the user wants in every record of ``cls``."""
    return _end(cls, name, multiplicity, required_by_user=True, **more)


@pytest.mark.parametrize("ends, reason", [
    ([_end("Ghost", "deal"), _end("Deal", "ghosts", "0..*")], "the model has no class 'Ghost'"),
    ([_end("DealStage", "deal"), _end("Deal", "stages", "0..*")], "the model has no class 'DealStage'"),
    ([_end("Deal", "title"), _end("Contact", "deals", "0..*")],
     "Deal.title: the generated id, the class, a parent or a child already holds that name"),
    ([_end("Contact", "company"), _end("Company", "deals", "0..*")],
     "Company.deals: the generated id, the class, a parent or a child already holds that name"),
    ([_end("Contact", "deal"), _end("Deal", "account", "0..*")],
     "Deal.account: the generated id, the class, a parent or a child already holds that name"),
    ([_end("Contact", "employer"), _end("Company", "staff", "0..*")],
     "Contact.employer: its key column employer_id is an attribute of the class"),
    ([_end("Contact", "id"), _end("Deal", "contacts", "0..*")],
     "Contact.id: the generated id, the class, a parent or a child already holds that name"),
    ([_end("Contact", "partner"), _end("Contact", "Partner", "0..*")], "both ends are named 'partner'"),
    ([_end("Contact", "deal class"), _end("Deal", "contacts", "0..*")], "Contact.deal class: not an ASCII identifier"),
    ([_end("Contact", "deal", "2..1"), _end("Deal", "contacts", "0..*")], "Contact.deal: multiplicity '2..1'"),
    ([_end("Contact", "deal", "0"), _end("Deal", "contacts", "0..*")], "Contact.deal: multiplicity '0'"),
    ([_end("Contact", "deal", "0..0"), _end("Deal", "contacts", "0..*")], "Contact.deal: multiplicity '0..0'"),
    ([_end("Contact", "deal", "many"), _end("Deal", "contacts", "0..*")], "Contact.deal: multiplicity 'many'"),
    ([_end("Contact", "deal", 1), _end("Deal", "contacts", "0..*")], "Contact.deal: multiplicity 1"),
    ([_asked("Contact", "deal", "1"), _asked("Deal", "contacts", "1..*")],
     "both ends are mandatory, so neither record could be created first"),
    ([_end("Contact", "deal", navigable=False), _end("Deal", "contacts", "0..*", navigable=False)],
     "neither end is navigable"),
    ([_end("Contact", "deal", navigable="no"), _end("Deal", "contacts", "0..*")],
     "Contact.deal: its navigable flag is not true or false"),
    # Review: the generated app could create no Contact. A mandatory self link needs a Contact that
    # exists first (Create requires ``mentor``, and no id is found); a mandatory end that is not
    # navigable gets a NOT NULL key column and no Create field (every create fails, 409).
    ([_asked("Contact", "mentor", "1"), _end("Contact", "mentees", "0..*")],
     "a Contact could never be created first: its mandatory links lead back to Contact"),
    ([_asked("Contact", "deal", "1", navigable=False), _end("Deal", "contacts", "0..*")],
     "Contact.deal: a mandatory end must be navigable"),
    ([_asked("Contact", "deals", "1..*", navigable=False), _end("Deal", "contact", "0..1")],
     "Contact.deals: a mandatory end must be navigable"),
    ([_end("Contact", "deal")], "an association has exactly two ends"),
    ([_end("Contact", "deal"), _end("Deal", "contacts"), _end("Company", "x")], "an association has exactly two ends"),
])
def test_an_association_the_generators_cannot_emit_is_left_out(tmp_path, ends, reason):
    orch = _sync(tmp_path, new_associations=[{"ends": ends}])

    assert {a.name for a in orch.domain_model.associations} == {"DealWith"}
    assert all(len(c.associations) == (1 if c.name in ("Deal", "Company") else 0)
               for c in orch.domain_model.get_classes())
    [(element, why)] = _left_out(orch).items()
    assert reason in why, why
    assert not orch.domain_model.validate(raise_exception=False)["errors"]


def test_an_association_closing_a_cycle_of_mandatory_links_is_left_out(tmp_path):
    """Review: each association alone lets one record be created first, the two together do not (a
    Contact needs its Company, the Company its key Contact). The first one added stays."""
    orch = _sync(tmp_path, new_associations=[
        {"ends": [_asked("Contact", "employerCo", "1"), _end("Company", "staff", "0..*")]},
        {"ends": [_asked("Company", "keyContact", "1"), _end("Contact", "keyFor", "0..*")]}])

    assert orch._model_sync["added_associations"] == ["Contact_Company"]
    assert _left_out(orch) == {"Company.keyContact - Contact.keyFor": (
        "a Company could never be created first: its mandatory links lead back to Company")}


def test_mandatory_links_without_a_cycle_are_added(tmp_path):
    """The live i02 shape: a deal line needs its deal and its product, neither needs a line."""
    orch = _sync(tmp_path, new_associations=[
        {"ends": [_asked("Contact", "employerCo", "1"), _end("Company", "staff", "0..*")]},
        {"ends": [_asked("Deal", "owner", "1"), _end("Contact", "owned", "0..*")]},
        {"ends": [_end("Contact", "mentor", "0..1"), _end("Contact", "mentees", "0..*")]}])

    assert orch._model_sync["added_associations"] == ["Contact_Company", "Deal_Contact", "Contact_Contact"]
    assert "left_out" not in orch._model_sync


# -- (4) optionality of an existing attribute -----------------------------------------------------


I04 = dict(optionality_changes=[{"class": "Deal", "name": "closeDate", "optional": True}])


def test_an_existing_attribute_becomes_optional(tmp_path):
    """i04: closeDate became optional; no list could say it, so the agent edited the generated ORM
    column, the Create schema and the API description by hand."""
    orch = _sync(tmp_path, **I04)

    assert _attribute(orch.domain_model, "Deal", "closeDate").is_optional is True
    assert orch._model_sync["status"] == "synced"
    assert orch._model_sync["changed_optionality"] == ["Deal.closeDate: optional"]
    assert _attribute(_exported(orch), "Deal", "closeDate").is_optional is True


def test_an_optional_attribute_becomes_required(tmp_path):
    domain = _crm()
    _attribute(domain, "Contact", "lastName").is_optional = True
    orch = _sync(tmp_path, domain, optionality_changes=[{"class": "Contact", "name": "lastName", "optional": False}])
    assert _attribute(orch.domain_model, "Contact", "lastName").is_optional is False
    assert orch._model_sync["changed_optionality"] == ["Contact.lastName: required"]


@pytest.mark.parametrize("change, reason", [
    ({"class": "Ghost", "name": "x", "optional": True}, "the model has no such class"),
    ({"class": "Deal", "name": "dueDate", "optional": True}, "the class has no such attribute"),
    ({"class": "Deal", "name": "closeDate", "optional": "yes"}, "its optional flag is not true or false"),
    ({"class": "Deal", "name": "title", "optional": False}, "it is required already"),
    ({"class": "Company", "name": "code", "optional": True}, "it is the class's identifier, never optional"),
])
def test_an_optionality_change_that_changes_nothing_or_breaks_the_model_is_left_out(tmp_path, change, reason):
    orch = _sync(tmp_path, optionality_changes=[change])

    assert _left_out(orch) == {f"{change['class']}.{change['name']}": reason}
    assert model_summary(orch.domain_model) == model_summary(_crm())


def test_a_type_change_of_an_existing_attribute_is_left_out(tmp_path):
    """Only optionality: a type change or a rename stays the agent's, recorded as left out."""
    orch = _sync(tmp_path, new_attributes=[{"class": "Deal", "name": "closeDate", "type": "datetime"}])

    assert _attribute(orch.domain_model, "Deal", "closeDate").type.name == "date"
    assert _left_out(orch) == {"Deal.closeDate": "the class already has that attribute; model sync changes "
                                                 "only its optionality, never its type or name"}


# -- the reply, the prompt and the record ---------------------------------------------------------


def test_the_prompt_says_what_each_list_may_hold_and_shows_the_models_links_and_flags(tmp_path):
    domain = _crm()
    _attribute(domain, "Contact", "lastName").is_optional = True
    client = _CountingClient([])
    LLMOrchestrator(llm_client=client, domain_model=domain, output_dir=str(tmp_path), enable_tracing=False,
                    enable_checkpointing=False, enable_toolchain_validation=False,
                    source_project_export=_source_export())._derive_and_apply_model_deltas("add a priority")

    [prompt] = client.prompts
    assert "- class Contact: employer_id: str, firstName: str, lastName: str (optional)" in prompt
    assert "- association DealWith: Deal.account [0..1], Company.deals [0..*]" in prompt
    for key in ("new_enumerations", "new_classes", "new_attributes", "new_literals", "new_associations",
                "optionality_changes"):
        assert f"- {key}:" in prompt
    assert "Every name must be one the conversation uses" in prompt
    assert "never remove or rename" in prompt


def test_the_record_lists_each_operation():
    record = model_sync_record("synced", None, {"added_enumerations": ["DealPriority"],
                                                "added_associations": ["DealLine_Deal"],
                                                "changed_optionality": ["Deal.closeDate: optional"]})
    assert (record["added_enumerations"], record["added_associations"], record["changed_optionality"]) == (
        ["DealPriority"], ["DealLine_Deal"], ["Deal.closeDate: optional"])
    assert set(record["not_covered"]).isdisjoint({"associations", "new_enumerations"})


def test_every_operation_reaches_the_done_event_and_the_run_summary():
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
        build_verification_report,
        run_changes,
        run_summary_markdown,
    )

    recipe = {"history": [{"mode": "modify"}], "model_sync": model_sync_record("synced", None, {
        "added_enumerations": ["DealPriority"], "added_attributes": ["Deal.priority"],
        "added_associations": ["DealLine_Deal"], "changed_optionality": ["Deal.closeDate: optional",
                                                                         "Contact.phone: required"]})}
    assert run_changes(recipe)["modelChanges"] == [
        "enumeration DealPriority added from the request",
        "Deal.priority added from the request",
        "association DealLine_Deal added from the request",
        "Deal.closeDate made optional from the request",
        "Contact.phone made required from the request",
    ]
    summary = "\n".join(run_summary_markdown(recipe, build_verification_report({})))
    assert "- Model sync: added `DealPriority`, `Deal.priority`, `DealLine_Deal` to the class diagram" in summary
    assert "- Model sync: made `Deal.closeDate` optional, `Contact.phone` required in the class diagram" in summary


def test_a_resumed_run_replays_every_operation(tmp_path):
    orch = _sync(tmp_path, **I01, **I02, **I04)
    assert not _left_out(orch)

    resumed = LLMOrchestrator(llm_client=_DeltaClient([]), domain_model=_crm(), output_dir=str(tmp_path),
                              enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False)
    resumed._restore_modify_state({"model_sync_deltas": orch._model_sync_deltas})

    assert model_summary(resumed.domain_model) == model_summary(orch.domain_model)


# -- K1: what an earlier run's sync added stays when the user sends the diagram without it -----------


def _synced_crm(tmp_path) -> DomainModel:
    """The CRM after the four intents' syncs, as the stored generator output's model holds it."""
    model = _crm()
    orch = LLMOrchestrator(llm_client=_DeltaClient([]), domain_model=model, output_dir=str(tmp_path),
                           enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False)
    added = orch._apply_model_deltas({**I01, **I02, **I04,
                                      "new_attributes": I01["new_attributes"] + I03["new_attributes"]})
    assert not orch._model_sync_left_out
    assert all(names for key, names in added.items() if key != "added_literals")
    return model


def test_earlier_runs_enumerations_associations_flags_and_optionality_are_kept(tmp_path):
    stored, request = _synced_crm(tmp_path), _crm()
    kept = earlier_sync_elements(stored, request, model_summary(_crm()))

    orch = LLMOrchestrator(llm_client=_DeltaClient([]), domain_model=request, output_dir=str(tmp_path),
                           enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False)
    orch._apply_model_deltas(kept)

    assert not orch._model_sync_left_out
    assert model_summary(request) == model_summary(stored)
    assert {a.name for a in request.associations} == {a.name for a in stored.associations}


def test_an_optionality_the_user_changed_is_the_users(tmp_path):
    """The user's own diagram had closeDate optional and the request makes it required: that change is
    the user's, so the stored optionality does not come back."""
    stored, request, user = _synced_crm(tmp_path), _crm(), _crm()
    _attribute(user, "Deal", "closeDate").is_optional = True

    kept = earlier_sync_elements(stored, request, model_summary(user))

    assert kept["optionality_changes"] == []


def test_a_request_holding_an_association_only_an_earlier_sync_added_keeps_nothing(tmp_path):
    """The user loaded the synced model (its association carries the id the export gave it)."""
    stored, request = _synced_crm(tmp_path), _crm()
    association = next(a for a in stored.associations if a.name == "DealLine_Deal")
    association.id = "rel-dealline-deal"
    other = Class(name="Note")
    request.add_type(other)
    request.add_association(BinaryAssociation(name="Linked", id="rel-dealline-deal", ends={
        Property(name="note", type=other, multiplicity=Multiplicity(0, 1)),
        Property(name="dealsNoted", type=request.get_class_by_name("Deal"), multiplicity=Multiplicity(0, "*"))}))

    kept = earlier_sync_elements(stored, request, model_summary(_crm()))

    assert not any(kept.values())


# -- review: the guards no test held (each found by a surviving mutant) -----------------------------


def test_a_request_holding_an_enumeration_only_an_earlier_sync_added_keeps_nothing(tmp_path):
    stored, request = _synced_crm(tmp_path), _crm()
    stored.get_type_by_name("DealPriority").id = "enum-priority"
    request.add_type(Enumeration(name="Urgency", id="enum-priority", literals={EnumerationLiteral(name="LOW")}))

    assert not any(earlier_sync_elements(stored, request, model_summary(_crm())).values())


def test_an_enumeration_and_an_association_the_user_deleted_stay_deleted(tmp_path):
    """The user's own DealStage and DealWith, deleted in this request, are not brought back (only what
    an earlier sync added is kept); Deal.stage goes with its enumeration."""
    stored, request = _synced_crm(tmp_path), _crm()
    request.types = {t for t in request.types if t.name != "DealStage"}
    deal = request.get_class_by_name("Deal")
    deal.attributes = {a for a in deal.attributes if a.name != "stage"}
    request.remove_association(next(iter(request.associations)))

    kept = earlier_sync_elements(stored, request, model_summary(_crm()))

    assert [e["name"] for e in kept["new_enumerations"]] == ["DealPriority"]
    assert sorted(a["name"] for a in kept["new_associations"]) == ["DealLine_Deal", "DealLine_Product"]


def test_an_association_the_request_has_is_not_kept_again(tmp_path):
    stored, request = _synced_crm(tmp_path), _synced_crm(tmp_path)

    assert earlier_sync_elements(stored, request, model_summary(_crm()))["new_associations"] == []


def test_a_kept_association_follows_a_class_the_user_renamed(tmp_path):
    stored, request = _synced_crm(tmp_path), _crm()
    request.get_class_by_name("Deal").name = "Opportunity"

    kept = earlier_sync_elements(stored, request, model_summary(_crm()), renames=[("Deal", "Opportunity")])
    orch = LLMOrchestrator(llm_client=_DeltaClient([]), domain_model=request, output_dir=str(tmp_path),
                           enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False)
    orch._apply_model_deltas(kept)

    assert not orch._model_sync_left_out
    assert _ends(request, "Opportunity")["lines"] == ("DealLine", 0, 9999, True)
    assert _ends(request, "DealLine")["lineDeal"] == ("Opportunity", 1, 1, True)


def test_an_association_name_in_the_answer_is_checked_like_any_name(tmp_path):
    """The reply schema has no name, but an answer may carry one: refused or taken, it is left out."""
    ends = [_end("Contact", "deal"), _end("Deal", "contacts", "0..*")]
    orch = _sync(tmp_path, new_associations=[{"name": "deal contacts", "ends": ends},
                                             {"name": "dealwith", "ends": ends}])

    assert {a.name for a in orch.domain_model.associations} == {"DealWith"}
    assert set(_left_out(orch).values()) == {"its name is refused or taken"}


def test_a_star_multiplicity_is_zero_or_more(tmp_path):
    orch = _sync(tmp_path, new_associations=[{"ends": [_end("Contact", "deal", "0..1"),
                                                       _end("Deal", "contacts", "*")]}])
    assert _ends(orch.domain_model, "Deal")["contacts"] == ("Contact", 0, 9999, True)


# -- the records that exist have no value for what is added to their class ---------------------------


def test_an_addition_to_a_class_that_exists_is_optional(tmp_path):
    """"add a due date and a list of overdue loans" was answered with Loan.dueDate and no flag. It became
    required, and the edited app could not read one loan of the database it had."""
    orch = _sync(tmp_path, new_attributes=[{"class": "Deal", "name": "dueDate", "type": "date"},
                                           {"class": "Deal", "name": "note", "type": "str", "optional": False}],
                 new_classes=[{"name": "Branch", "attributes": [{"name": "city", "type": "str"}]}],
                 new_associations=[{"ends": [_end("Deal", "branch", "1"), _end("Branch", "branchDeals", "0..*")]},
                                   {"ends": [_end("Contact", "visits", "1..*"), _end("Branch", "visitors", "1..3")]}])

    model = orch.domain_model
    assert _attribute(model, "Deal", "dueDate").is_optional and _attribute(model, "Deal", "note").is_optional
    assert _ends(model, "Deal")["branch"] == ("Branch", 0, 1, True)
    assert _ends(model, "Contact")["visits"] == ("Branch", 0, 9999, True)
    # A class that is new has no records.
    assert not _attribute(model, "Branch", "city").is_optional
    assert _ends(model, "Branch")["visitors"] == ("Contact", 1, 3, True)
    assert not _left_out(orch) and "without_value" not in orch._model_sync
    # The person is told: their diagram says optional where they may have meant required.
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import run_changes

    names = ["Deal.dueDate", "Deal.note", "Deal.branch", "Contact.visits"]
    assert orch._model_sync["made_optional"] == names
    said = run_changes({"model_sync": orch._model_sync})["modelChanges"]
    assert [line.partition(" is optional, as the records you have hold no value for it")[0] for line in said
            if "make it required in the class diagram" in line] == names


def test_what_the_answer_calls_optional_is_not_said_to_be_made_so(tmp_path):
    orch = _sync(tmp_path, new_attributes=[{"class": "Deal", "name": "dueDate", "type": "date", "optional": True}])
    assert "made_optional" not in orch._model_sync


@pytest.mark.parametrize("wanted", ["true", "True"])
def test_a_true_or_false_sent_as_text_counts(tmp_path, wanted):
    """MiniMax sends booleans as text: what the user wanted in every record became optional, and nobody was told."""
    orch = _sync(tmp_path, new_classes=[{"name": "Branch", "attributes": [
                     {"name": "city", "type": "str", "optional": "false"}]}],
                 new_attributes=[{"class": "Deal", "name": "dueDate", "type": "date", "required_by_user": wanted},
                                 {"class": "Deal", "name": "note", "type": "str", "optional": wanted}],
                 new_associations=[{"ends": [_end("Deal", "branch", "1", required_by_user=wanted),
                                             _end("Branch", "branchDeals", "0..*", navigable=wanted)]}])
    model = orch.domain_model
    assert not _left_out(orch) and "made_optional" not in orch._model_sync
    assert not _attribute(model, "Deal", "dueDate").is_optional and _attribute(model, "Deal", "note").is_optional
    assert not _attribute(model, "Branch", "city").is_optional
    assert _ends(model, "Deal")["branch"] == ("Branch", 1, 1, True)


def test_what_the_user_wants_in_every_record_is_required_and_said(tmp_path):
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import run_changes

    orch = _sync(tmp_path, new_classes=[{"name": "Branch", "attributes": [{"name": "city", "type": "str"}]}],
                 new_attributes=[{"class": "Deal", "name": "dueDate", "type": "date", "required_by_user": True}],
                 new_associations=[{"ends": [_end("Deal", "branch", "1", required_by_user=True),
                                             _end("Branch", "branchDeals", "0..*")]}])

    assert not _attribute(orch.domain_model, "Deal", "dueDate").is_optional
    assert _ends(orch.domain_model, "Deal")["branch"] == ("Branch", 1, 1, True)
    assert orch._model_sync["without_value"] == ["Deal.dueDate", "Deal.branch"]
    assert ("Deal.dueDate is required: the app does not start on saved records without a value for it, until it has a "
            "default value or is optional") in run_changes({"model_sync": orch._model_sync})["modelChanges"]


@pytest.mark.parametrize("required", [False, True])
def test_the_agent_is_told_that_the_app_changes_its_database_itself(tmp_path, required):
    """One run wrote its own migration, another told the user to run a command or delete the database."""
    orch = _sync(tmp_path, new_attributes=[
        {"class": "Deal", "name": "dueDate", "type": "date", "required_by_user": required}])
    assert orch._saved_records_note() == ""  # no generated backend

    (tmp_path / "backend").mkdir()
    for name in ("main_api.py", "sql_alchemy.py", "database_update.py"):
        (tmp_path / "backend" / name).write_text("", encoding="utf-8")
    (tmp_path / "backend" / "database.py").write_text("from database_update import fit_database", encoding="utf-8")
    note = orch._regeneration_note()
    assert "Write no migration, and tell the user neither to run a command nor to delete the database." in note
    assert ("Exception: Deal.dueDate must have a value in every record" in note) is required
