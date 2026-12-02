"""Several classes named "..." (hidden elements of the editor's diagram) get a variable each in the code."""
import runpy

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Enumeration, EnumerationLiteral, Generalization, Multiplicity,
    PLACEHOLDER_NAME, Property,
)
from besser.utilities.buml_code_builder.domain_model_builder import domain_model_to_code


def _model() -> DomainModel:
    animal, dog, owner = Class(name="Animal"), Class(name="Dog"), Class(name="Owner")
    hidden = [Class(name=PLACEHOLDER_NAME), Class(name=PLACEHOLDER_NAME), Class(name=PLACEHOLDER_NAME)]
    kind = Enumeration(name="Kind", literals={EnumerationLiteral(name="WILD"), EnumerationLiteral(name="...")})
    return DomainModel(
        name="Zoo",
        types={animal, dog, owner, kind, *hidden},
        generalizations={Generalization(general=animal, specific=dog),
                         Generalization(general=dog, specific=hidden[0]),
                         Generalization(general=animal, specific=hidden[1]),
                         Generalization(general=animal, specific=hidden[2])},
        associations={BinaryAssociation(name="hides", ends={
            Property(name="owner", type=owner, multiplicity=Multiplicity(1, 1)),
            Property(name="hidden", type=hidden[2], multiplicity=Multiplicity(0, "*")),
        })},
    )


def test_each_placeholder_class_is_written_and_read_back(tmp_path):
    path = tmp_path / "zoo.py"
    domain_model_to_code(_model(), str(path))

    loaded = runpy.run_path(str(path))["domain_model"]

    assert sorted(cls.name for cls in loaded.get_classes()) == ["...", "...", "...", "Animal", "Dog", "Owner"]
    assert len(loaded.generalizations) == 4
    assert {literal.name for literal in loaded.get_type_by_name("Kind").literals} == {"WILD", "..."}
    [association] = loaded.associations
    assert sorted(end.type.name for end in association.ends) == ["...", "Owner"]
    assert {(g.specific.name, g.general.name) for g in loaded.generalizations} == {
        ("Dog", "Animal"), ("...", "Dog"), ("...", "Animal")}
    assert sorted(g.general.name for g in loaded.generalizations if g.specific.is_placeholder) == [
        "Animal", "Animal", "Dog"]


def test_a_model_without_placeholders_is_written_as_before(tmp_path):
    model = DomainModel(name="M", types={Class(name="Dog")})
    path = tmp_path / "m.py"
    domain_model_to_code(model, str(path))

    code = path.read_text()

    assert "Dog = Class(name=\"Dog\")" in code
    assert "_1" not in code
