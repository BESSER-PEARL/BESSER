"""Classes and enumeration literals named "..." (the editor's mark for elements hidden from the diagram)."""
import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, Enumeration, EnumerationLiteral, Generalization,
    IntegerType, Multiplicity, PLACEHOLDER_NAME, Property, StringType,
)


def _association(name, first, second):
    return BinaryAssociation(name=name, ends={
        Property(name=f"{name}_first", type=first, multiplicity=Multiplicity(1, 1)),
        Property(name=f"{name}_second", type=second, multiplicity=Multiplicity(0, "*")),
    })


def _model_with_placeholders():
    animal = Class(name="Animal", attributes={Property(name="name", type=StringType)})
    dog = Class(name="Dog")
    hidden_subclasses = [Class(name=PLACEHOLDER_NAME), Class(name=PLACEHOLDER_NAME)]
    kind = Enumeration(name="Kind", literals={EnumerationLiteral(name="WILD"), EnumerationLiteral(name="PET"),
                                              EnumerationLiteral(name=PLACEHOLDER_NAME)})
    owner = Class(name="Owner")
    return DomainModel(
        name="Zoo",
        types={animal, dog, owner, kind, *hidden_subclasses},
        generalizations={Generalization(general=animal, specific=dog),
                         Generalization(general=dog, specific=hidden_subclasses[0]),
                         Generalization(general=animal, specific=hidden_subclasses[1])},
        associations={_association("keeps", owner, animal), _association("hides", owner, hidden_subclasses[0])},
    )


def test_a_placeholder_is_a_named_element_called_dots():
    assert PLACEHOLDER_NAME == "..."
    assert Class(name="...").is_placeholder
    assert EnumerationLiteral(name="...").is_placeholder
    assert not Class(name="Dog").is_placeholder
    assert not Class(name="..._").is_placeholder


def test_several_placeholder_classes_can_share_a_model():
    model = DomainModel(name="M", types={Class(name="..."), Class(name="..."), Class(name="Dog")})
    assert len([cls for cls in model.get_classes() if cls.is_placeholder]) == 2


def test_other_duplicate_type_names_are_still_refused():
    with pytest.raises(ValueError, match="duplicate names: Dog"):
        DomainModel(name="M", types={Class(name="Dog"), Class(name="Dog"), Class(name="...")})
    with pytest.raises(ValueError, match="duplicate names: Dog"):
        DomainModel(name="M", types={Class(name="Dog"), Enumeration(name="Dog"), Class(name="..."), Class(name="...")})


def test_a_model_with_placeholders_validates_without_errors_or_warnings():
    result = _model_with_placeholders().validate(raise_exception=False)

    assert result["errors"] == []
    assert result["success"]
    assert not [w for w in result["warnings"] if "..." in w]


def test_validate_does_not_raise_for_placeholders():
    _model_with_placeholders().validate()


def test_the_enumeration_keeps_its_real_literals_for_validation():
    model = _model_with_placeholders()
    assert not [w for w in model.validate()["warnings"] if "Kind" in w]


def test_an_enumeration_with_only_a_placeholder_literal_is_empty():
    model = DomainModel(name="M", types={Class(name="Dog"), Enumeration(
        name="Kind", literals={EnumerationLiteral(name=PLACEHOLDER_NAME)})})

    result = model.validate(raise_exception=False)

    assert result["errors"] == []
    assert any("Empty enumeration" in w and "Kind" in w for w in result["warnings"])


def test_real_invalid_names_are_still_reported_next_to_placeholders():
    model = _model_with_placeholders()
    model.add_type(Class(name="2nd"))

    errors = model.validate(raise_exception=False)["errors"]

    assert len(errors) == 1
    assert "'2nd'" in errors[0]
    assert model.invalid_identifier_names() == errors


def test_invalid_identifier_names_ignores_placeholders():
    assert _model_with_placeholders().invalid_identifier_names() == []


def test_without_placeholders_returns_the_model_itself_when_there_are_none():
    model = DomainModel(name="M", types={Class(name="Dog")})
    assert not model.has_placeholders()
    assert model.without_placeholders() is model


def test_without_placeholders_returns_a_pruned_copy():
    model = _model_with_placeholders()
    assert model.has_placeholders()

    pruned = model.without_placeholders()

    assert pruned is not model
    assert not pruned.has_placeholders()
    assert {cls.name for cls in pruned.get_classes()} == {"Animal", "Dog", "Owner"}
    assert {literal.name for literal in pruned.get_type_by_name("Kind").literals} == {"WILD", "PET"}
    assert {a.name for a in pruned.associations} == {"keeps"}
    assert len(pruned.generalizations) == 1
    dog = pruned.get_type_by_name("Dog")
    assert [parent.name for parent in dog.parents()] == ["Animal"]
    animal = pruned.get_type_by_name("Animal")
    assert {generalization.specific.name for generalization in animal.generalizations} == {"Dog"}


def test_without_placeholders_leaves_the_model_as_it_was():
    model = _model_with_placeholders()
    types, associations, generalizations = set(model.types), set(model.associations), set(model.generalizations)
    kind = model.get_type_by_name("Kind")
    literals = set(kind.literals)

    model.without_placeholders()

    assert (model.types, model.associations, model.generalizations) == (types, associations, generalizations)
    assert kind.literals == literals
    owner = model.get_type_by_name("Owner")
    assert {a.name for a in owner.associations} == {"keeps", "hides"}


def test_without_placeholders_keeps_element_ids():
    dog = Class(name="Dog", id="cls-dog")
    model = DomainModel(name="M", types={dog, Class(name="...", id="cls-hidden")},
                        generalizations={Generalization(general=dog, specific=Class(name="..."))})

    assert {cls.id for cls in model.without_placeholders().get_classes()} == {"cls-dog"}


def test_a_placeholder_association_class_goes_with_its_association():
    owner, hidden = Class(name="Owner"), Class(name=PLACEHOLDER_NAME)
    link = AssociationClass(name="Link", attributes={Property(name="since", type=IntegerType)},
                            association=_association("links", owner, hidden))
    model = DomainModel(name="M", types={owner, hidden, link}, associations={link.association})

    pruned = model.without_placeholders()

    assert {cls.name for cls in pruned.get_classes()} == {"Owner"}
    assert pruned.associations == set()
    assert pruned.validate(raise_exception=False)["errors"] == []
