"""Objects of the generated Python classes keep both sides of an association consistent."""

import importlib.util

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Generalization, Multiplicity, Property, StringType,
)
from besser.generators.python_classes import PythonGenerator


def _class(name, *attributes):
    return Class(name, attributes={Property(attribute, StringType) for attribute in attributes})


def _association(name, first, second):
    """``first`` and ``second`` are ``(role, class, lower bound, upper bound)``."""
    return BinaryAssociation(name, {Property(role, cls, multiplicity=Multiplicity(low, high))
                                    for role, cls, low, high in (first, second)})


def _generated(tmp_path, types, associations=(), generalizations=()):
    """The module ``PythonGenerator`` writes for the model."""
    model = DomainModel("Model", types=set(types), associations=set(associations),
                        generalizations={Generalization(general=parent, specific=child)
                                         for parent, child in generalizations})
    PythonGenerator(model, output_dir=str(tmp_path)).generate()
    spec = importlib.util.spec_from_file_location("generated_classes", tmp_path / "classes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _user_and_profile(tmp_path, user_low=1, profile_low=0):
    user, profile = _class("User", "name"), _class("Profile", "bio")
    return _generated(tmp_path, [user, profile], [
        _association("Has", ("user", user, user_low, 1), ("profile", profile, profile_low, 1))])


@pytest.mark.parametrize("user_low, profile_low", [(1, 0), (1, 1), (0, 0)])
def test_one_to_one_ends_can_be_linked_from_both_sides(tmp_path, user_low, profile_low):
    """Each setter called the opposite one without a stop: linking two objects raised RecursionError."""
    app = _user_and_profile(tmp_path, user_low, profile_low)
    ana = app.User("ana")
    bio = app.Profile("bio", user=ana)
    assert ana.profile is bio and bio.user is ana

    ben, other = app.User("ben"), app.Profile("other")
    ben.profile = other
    assert other.user is ben


def test_moving_replacing_and_unlinking_a_one_to_one_end(tmp_path):
    """The objects left behind by a move must not keep pointing at the moved one."""
    app = _user_and_profile(tmp_path)
    ana, ben = app.User("ana"), app.User("ben")
    first, second = app.Profile("1", user=ana), app.Profile("2", user=ben)

    first.user = ben
    assert (ana.profile, ben.profile, first.user, second.user) == (None, first, ben, None)
    ben.profile = first  # the same value again
    assert ben.profile is first and first.user is ben
    ben.profile = None
    assert first.user is None


def test_one_to_one_self_association(tmp_path):
    node = _class("Node", "name")
    app = _generated(tmp_path, [node], [_association("Chain", ("previous", node, 0, 1), ("following", node, 0, 1))])
    a = app.Node("a")
    b = app.Node("b", previous=a)
    assert a.following is b and b.previous is a
    c = app.Node("c", following=b)
    assert (a.following, b.previous, c.following) == (None, c, b)


def test_a_collection_keeps_the_elements_that_stay(tmp_path):
    """Replacing a one-to-many collection dropped the elements that were in the old one as well,
    and assigning the same set again raised "Set changed size during iteration"."""
    library, book = _class("Library", "name"), _class("Book", "title")
    app = _generated(tmp_path, [library, book], [
        _association("Holds", ("library", library, 0, 1), ("books", book, 0, "*"))])
    first, second, third = app.Book("1"), app.Book("2"), app.Book("3")
    library = app.Library("L", books={first, second})

    library.books = {first, third}
    assert library.books == {first, third}
    assert (first.library, second.library, third.library) == (library, None, library)
    library.books = library.books
    assert library.books == {first, third} and first.library is library
