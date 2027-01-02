"""A class lists the associations and generalizations the model has, whatever way the model is edited.

After ``end.type = Person`` the old class still listed the association and ``Person`` did not, and an
association removed from the model and added again was on neither class. ``validate()`` was satisfied,
and the generated code had no relationship or failed when it was loaded.
"""

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Generalization, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.sql_alchemy import SQLAlchemyGenerator


def _library():
    author, person, book = Class("Author"), Class("Person"), Class("Book", attributes={Property("title", StringType)})
    end = Property("author", author)
    writes = BinaryAssociation("Writes", ends={end, Property("books", book, multiplicity=Multiplicity(0, "*"))})
    model = DomainModel("Library", types={author, person, book}, associations={writes})
    return model, writes, end, author, person, book


def test_an_end_moves_to_its_new_class():
    model, writes, end, author, person, book = _library()

    end.type = person

    assert author.associations == set()
    assert person.associations == {writes} and {e.name for e in person.association_ends()} == {"books"}
    assert book.association_ends() == {end} and end.owner is writes


def test_the_generated_relationship_is_on_the_new_class(tmp_path):
    model, _, end, _, person, _ = _library()
    end.type = person

    SQLAlchemyGenerator(model=model, output_dir=str(tmp_path)).generate()

    source = (tmp_path / "sql_alchemy.py").read_text(encoding="utf-8")
    assert "Person.books" in source and "Author.books" not in source


def test_one_end_of_a_self_association_moves():
    node, leaf = Class("Node"), Class("Leaf")
    parent, child = Property("parent", node), Property("child", node, multiplicity=Multiplicity(0, "*"))
    tree = BinaryAssociation("Tree", ends={parent, child})

    child.type = leaf

    assert node.associations == leaf.associations == {tree}
    assert node.association_ends() == {child} and leaf.association_ends() == {parent}

    parent.type = leaf
    assert node.associations == set() and leaf.association_ends() == {parent, child}


def test_a_move_that_gives_a_class_two_ends_of_one_name_is_refused():
    model, writes, end, author, person, book = _library()
    reads = BinaryAssociation("Reads", ends={Property("reader", person), Property("books", book)})

    with pytest.raises(ValueError, match="'Person' cannot have two association ends with the same name: 'books'"):
        end.type = person

    assert end.type is author and author.associations == {writes} and person.associations == {reads}


def test_an_end_needs_a_class():
    _, writes, end, author, _, _ = _library()

    with pytest.raises(TypeError, match="Expected Class"):
        end.type = IntegerType

    assert end.type is author and author.associations == {writes}


def test_an_association_added_again_is_back_on_its_classes():
    model, writes, _, author, _, book = _library()

    model.remove_association(writes)
    assert author.associations == book.associations == set()
    model.add_association(writes)

    assert author.associations == book.associations == {writes}


def test_a_generalization_added_again_is_back_on_its_classes():
    model, _, _, author, person, _ = _library()
    is_a = Generalization(general=person, specific=author)
    model.add_generalization(is_a)

    model.remove_generalization(is_a)
    assert author.parents() == set()
    model.add_generalization(is_a)

    assert author.parents() == {person} and person.specializations() == {author}


def test_relationships_left_out_of_an_assigned_set_leave_their_classes():
    model, _, _, author, person, book = _library()
    model.generalizations = {Generalization(general=person, specific=author)}

    model.associations = set()
    model.generalizations = set()

    assert author.associations == book.associations == set()
    assert author.parents() == set() and person.specializations() == set()
