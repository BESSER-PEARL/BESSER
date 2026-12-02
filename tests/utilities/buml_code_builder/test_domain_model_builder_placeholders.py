"""Several classes named "..." (hidden elements of the editor's diagram) get a variable each in the code."""
import datetime
import runpy

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Enumeration, EnumerationLiteral, Generalization, Multiplicity,
    PLACEHOLDER_NAME, Property, StringType,
)
from besser.utilities.buml_code_builder.domain_model_builder import domain_model_to_code
from besser.utilities.web_modeling_editor.backend.services.converters import parse_buml_content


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


def _shape(model: DomainModel):
    return (
        sorted((cls.name, sorted(attr.name for attr in cls.attributes)) for cls in model.get_classes()),
        sorted((enum.name, sorted(literal.name for literal in enum.literals)) for enum in model.get_enumerations()),
        sorted((g.specific.name, g.general.name) for g in model.generalizations),
        sorted(sorted((end.name, end.type.name, end.multiplicity.max) for end in a.ends) for a in model.associations),
    )


def _one_with_generalization():
    animal = Class(name="Animal", attributes={Property(name="name", type=StringType)})
    hidden = Class(name=PLACEHOLDER_NAME)
    return DomainModel(name="Zoo", types={animal, hidden},
                       generalizations={Generalization(general=animal, specific=hidden)})


def _two():
    animal, dog = Class(name="Animal"), Class(name="Dog")
    first, second = Class(name=PLACEHOLDER_NAME), Class(name=PLACEHOLDER_NAME)
    return DomainModel(name="Zoo", types={animal, dog, first, second},
                       generalizations={Generalization(general=animal, specific=first),
                                        Generalization(general=dog, specific=second)})


def _association():
    owner, hidden = Class(name="Owner"), Class(name=PLACEHOLDER_NAME)
    return DomainModel(name="Zoo", types={owner, hidden}, associations={BinaryAssociation(name="hides", ends={
        Property(name="owner", type=owner, multiplicity=Multiplicity(1, 1)),
        Property(name="hidden", type=hidden, multiplicity=Multiplicity(0, "*")),
    })})


def _enumeration():
    kind = Enumeration(name="Kind", literals={EnumerationLiteral(name="WILD"), EnumerationLiteral(name="...")})
    return DomainModel(name="Zoo", types={Class(name="Animal", attributes={Property(name="kind", type=kind)}), kind})


@pytest.mark.parametrize("build", [_one_with_generalization, _two, _association, _enumeration, _model],
                         ids=["generalization", "two", "association", "enumeration", "all"])
def test_the_code_of_a_model_with_placeholders_imports_back(tmp_path, build):
    # The importer refused the variable "____6eae3a" a "..." class had: it starts with "_".
    model = build()
    path = tmp_path / "zoo.py"
    domain_model_to_code(model, str(path))

    loaded = parse_buml_content(path.read_text())

    assert _shape(loaded) == _shape(model)


@pytest.mark.parametrize("name", ["_x", "__x", "@#", "$x", "_"])
def test_a_class_whose_variable_would_start_with_an_underscore_imports_back(tmp_path, name):
    model = DomainModel(name="M", types={Class(name="Dog"), Class(name=name)})
    path = tmp_path / "m.py"
    domain_model_to_code(model, str(path))

    code = path.read_text()
    loaded = parse_buml_content(code)

    assert sorted(cls.name for cls in loaded.get_classes()) == sorted(["Dog", name])
    assert "\n_" not in code


def test_placeholder_variables_are_readable(tmp_path):
    path = tmp_path / "zoo.py"
    domain_model_to_code(_two(), str(path))

    code = path.read_text()

    assert 'placeholder_6eae3a = Class(name="...")' in code
    assert 'placeholder_1_1b0b83 = Class(name="...")' in code


def test_placeholders_with_the_same_timestamp_are_written_the_same_way_every_time(tmp_path):
    # Two "..." classes with one timestamp (from the editor JSON) were ordered by set order, so their
    # variables could swap between two exports of the same model.
    timestamp = datetime.datetime(2026, 1, 1)
    codes = set()
    for attempt in range(20):
        animal, dog = Class(name="Animal"), Class(name="Dog")
        first = Class(name=PLACEHOLDER_NAME, timestamp=timestamp, id="hidden-1")
        second = Class(name=PLACEHOLDER_NAME, timestamp=timestamp, id="hidden-2")
        model = DomainModel(name="Zoo", types={animal, dog, first, second},
                            generalizations={Generalization(general=animal, specific=first),
                                             Generalization(general=dog, specific=second)})
        path = tmp_path / f"zoo{attempt}.py"
        domain_model_to_code(model, str(path))
        codes.add(path.read_text())

    [code] = codes
    assert "Generalization(general=Animal, specific=placeholder_6eae3a" in code
    assert "Generalization(general=Dog, specific=placeholder_1_1b0b83" in code
