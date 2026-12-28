"""A generated project starts whatever the attributes are called: Spring Data stops the start at a finder whose name
it reads as another attribute, and two attributes cannot share a field, a JSON name or a column."""

import re

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DateType, DomainModel, Generalization, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.spring import SpringBackendGenerator


def _class(name, *attributes, **settings):
    return Class(name, attributes={Property("id", IntegerType, is_id=True),
                                   *(Property(attribute, StringType) for attribute in attributes)}, **settings)


@pytest.fixture
def generate(tmp_path):
    """Generates the project of a model. Returns the generator and a function: file name -> its text."""
    def generate_(model):
        generator = SpringBackendGenerator(model, output_dir=str(tmp_path))
        generator.generate()
        return generator, lambda name: next(tmp_path.rglob(name)).read_text(encoding="utf-8")
    return generate_


def _fields(entity):
    return set(re.findall(r"^    public String (\w+);$", entity, re.M))


@pytest.mark.parametrize("name, field", [
    ("web_page", "web_page"), ("aB", "aB"), ("Upper", "Upper"), ("class", "class_"), ("_1st", "_1st"),
    ("checkIn", "checkIn"), ("in", "in"), ("between", "between"), ("isTrue", "isTrue"), ("nameLike", "nameLike"),
    ("brandAndModel", "brandAndModel"), ("orderByDate", "orderByDate"), ("ignoreCase", "ignoreCase"),
])
def test_a_finder_that_spring_misreads_has_a_query(generate, name, field):
    _, read = generate(DomainModel("Shop", types={_class("Thing", name)}))
    repository = read("IThingRepository.java")
    assert re.search(rf'@Query\("select e from #{{#entityName}} e where e\.{field} = \?1"\)\n'
                     rf"    ArrayList<Thing> findAllBy\w+\(String {field}\);", repository)
    assert "import org.springframework.data.jpa.repository.Query;" in repository
    assert "@Query" not in read("IThingService.java") + read("ThingService.java")


@pytest.mark.parametrize("name", [
    "title", "pageCount", "x", "URL", "ISBNCode", "_hidden", "address2", "origin", "brand", "order", "island",
    "is", "like", "not", "before", "after", "contains"])
def test_a_finder_that_spring_reads_has_none(generate, name):
    _, read = generate(DomainModel("Shop", types={_class("Thing", name)}))
    assert "Query" not in read("IThingRepository.java")


def test_the_range_finder_has_a_query_too(generate):
    day = Class("Day", {Property("id", IntegerType, is_id=True), Property("opens_at", DateType)})
    _, read = generate(DomainModel("Shop", types={day}))
    assert ('@Query("select e from #{#entityName} e where e.opens_at between ?1 and ?2")\n'
            "    ArrayList<Day> findAllByOpens_atBetween(LocalDate start, LocalDate end);") in read("IDayRepository.java")


@pytest.mark.parametrize("names, fields", [
    (("hidden", "_hidden"), {"hidden", "hidden2"}),
    (("hidden", "_hidden", "hidden2"), {"hidden", "hidden2", "hidden3"}),
    (("aB", "a_b"), {"aB", "a_b2"}),        # one column
    (("ab", "aB"), {"aB", "ab2"}),          # one JSON name
    (("_id", "name"), {"id2", "name"}),     # the key is id
    (("webpage", "web_page"), {"webpage", "web_page"}),
])
def test_attributes_that_would_share_a_name_get_their_own(generate, names, fields):
    model = DomainModel("Shop", types={_class("Thing", *names)})
    generator, read = generate(model)
    assert _fields(read("Thing.java")) == fields
    renamed = len(fields - set(names))
    assert len(generator.warnings) == renamed
    if renamed:
        assert generator.warnings[0] in read("GENERATION_WARNINGS.md")
    assert {attribute.name for cls in model.get_classes() for attribute in cls.attributes} == {"id", *names}


def test_the_names_of_parents_and_links_are_taken(generate):
    parent, child = _class("Parent", "hidden"), Class("Child", {Property("_hidden", StringType),
                                                                Property("_notes", StringType)})
    note = _class("Note")
    _, read = generate(DomainModel(
        "Shop", types={parent, child, note}, generalizations={Generalization(general=parent, specific=child)},
        associations={BinaryAssociation("Has", {Property("child", child, multiplicity=Multiplicity(1, 1)),
                                                Property("notes", note, multiplicity=Multiplicity(0, "*"))})}))
    assert _fields(read("Parent.java")) == {"hidden"}
    assert _fields(read("Child.java")) == {"hidden2", "notes2"}


def test_an_attribute_defined_again_in_a_subclass_keeps_its_name(generate):
    parent, child = _class("Parent", "name"), Class("Child", {Property("name", StringType)})
    generator, read = generate(DomainModel("Shop", types={parent, child}, generalizations={
        Generalization(general=parent, specific=child)}))
    assert _fields(read("Child.java")) == {"name"}
    assert not generator.warnings
