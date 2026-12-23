"""Setting an association end again replaces its links on both objects: the old link used to stay on the other object,
so ``a.author`` was still ``x`` after ``x.books = b`` and the object model kept a link nobody had set."""

import random

import pytest

from besser.BUML.metamodel.object import Link, LinkEnd, ObjectModel, removed_links
from besser.BUML.metamodel.structural import BinaryAssociation, Class, DomainModel, Generalization, Multiplicity, Property
from besser.utilities.buml_code_builder.domain_model_builder import domain_model_to_code

OPTIONAL, ONE, MANY = Multiplicity(0, 1), Multiplicity(1, 1), Multiplicity(0, "*")


def _classes(author=OPTIONAL, books=MANY, to_itself=False):
    writer = Class("Writer")
    book = writer if to_itself else Class("Book")
    BinaryAssociation("Wrote", {Property("author", writer, multiplicity=author), Property("books", book, multiplicity=books)})
    return writer, book


def _build(cls, names):
    return [cls(name).build() for name in names]


def _end(obj, name):
    """The names of the objects at the end ``name`` of ``obj``."""
    return sorted(end.object.name_ for end in obj.link_ends() if end.association_end.name == name)


def test_a_new_object_at_a_to_one_end_replaces_the_old_one():
    writer, book = _classes(author=ONE, books=OPTIONAL)
    [x], [a, b] = _build(writer, "x"), _build(book, "ab")
    x.books = a
    x.books = b
    assert (_end(x, "books"), _end(a, "author"), _end(b, "author")) == (["b"], [], ["x"])
    model = ObjectModel("m", {x, a, b})
    assert len(model.links) == 1
    assert len(model.validate(raise_exception=False)["errors"]) == 1  # a has lost its required author


def test_moving_a_book_takes_it_from_its_old_author():
    writer, book = _classes()
    [x, y], [a] = _build(writer, "xy"), _build(book, "a")
    a.author = x
    a.author = y
    assert (_end(x, "books"), _end(y, "books"), a.author) == ([], ["a"], y)
    x.books = {a}  # the same from the other side
    assert (_end(x, "books"), _end(y, "books"), a.author) == (["a"], [], x)


def test_a_new_set_replaces_the_old_one_and_keeps_the_links_in_both():
    writer, book = _classes()
    [x], [a, b, c] = _build(writer, "x"), _build(book, "abc")
    x.books = {a, b}
    [kept] = b.links
    x.books = {b, c}
    assert (_end(x, "books"), _end(a, "author")) == (["b", "c"], [])
    assert b.links == {kept}
    assert len(ObjectModel("m", {x, a, b, c}).links) == 2


def test_a_many_to_many_end_keeps_the_links_of_the_others():
    writer, book = _classes(author=MANY)
    [x, y], [a, b] = _build(writer, "xy"), _build(book, "ab")
    x.books = {a, b}
    y.books = {a}
    x.books = {b}
    assert (_end(a, "author"), _end(b, "author"), _end(y, "books")) == (["y"], ["x"], ["a"])


@pytest.mark.parametrize("nothing", [None, set()])
def test_an_end_is_emptied_on_both_objects(nothing):
    writer, book = _classes()
    [x], [a, b] = _build(writer, "x"), _build(book, "ab")
    x.books = {a, b}
    x.books = nothing
    assert x.links == a.links == b.links == set()
    with pytest.raises(AttributeError):
        a.author  # as for an end that was never set


def test_a_refused_value_changes_nothing():
    writer, book = _classes()
    [x], [a, b] = _build(writer, "x"), _build(book, "ab")
    x.books = a
    for wrong in ("b", {b, "b"}):
        with pytest.raises(TypeError, match="expected Object"):
            x.books = wrong
    assert (_end(x, "books"), _end(b, "author")) == (["a"], [])


def test_the_two_ends_of_a_self_association_are_replaced_apart():
    person, _ = _classes(to_itself=True)
    p, q, c = _build(person, "pqc")
    c.author = p
    p.author = q
    c.author = q
    assert (_end(p, "books"), _end(q, "books"), _end(p, "author")) == ([], ["c", "p"], ["q"])


def test_an_object_linked_to_itself_can_be_linked_to_another():
    person, _ = _classes(to_itself=True)
    p, c = _build(person, "pc")
    p.author = p
    assert _end(p, "author") == ["p"]
    p.author = c
    assert (_end(p, "author"), _end(p, "books"), _end(c, "books")) == (["c"], [], ["p"])


def test_an_inherited_end_is_replaced():
    writer, book = _classes()
    novel = Class("Novel")
    Generalization(book, novel)
    [x, y], [n] = _build(writer, "xy"), _build(novel, "n")
    n.author = x
    n.author = y
    assert (_end(x, "books"), _end(y, "books")) == ([], ["n"])


def test_the_builder_links_every_object_it_is_given():
    writer, book = _classes()
    a, b = _build(book, "ab")
    x = writer("x").link(a, "books").link(b, "books").build()
    assert (_end(x, "books"), _end(a, "author")) == (["a", "b"], ["x"])


def _draw(association, *links):
    """Links as a diagram has them: from the first end to the second, given as ``{end name: object}``."""
    ends = {end.name: end for end in association.ends}
    for link in links:
        Link("l", association, [LinkEnd(name, ends[name], obj) for name, obj in link.items()])


def _exported(tmp_path, association, *objects):
    """The objects by name, after the model was written as Python code and that code was run."""
    path = tmp_path / "model.py"
    domain_model_to_code(DomainModel("D", types={end.type for end in association.ends}, associations={association}),
                         str(path), objectmodel=ObjectModel("O", set(objects)))
    scope = {}
    exec(path.read_text(encoding="utf-8"), scope)
    model = next(value for value in scope.values() if isinstance(value, ObjectModel))
    return {obj.name_: obj for obj in model.objects}


@pytest.mark.parametrize("author", [OPTIONAL, MANY])
def test_exported_code_keeps_links_drawn_from_both_objects(tmp_path, author):
    """Written as one assignment per object and side, the second dropped the link of the first."""
    writer, book = _classes(author=author)
    [x], [a, b] = _build(writer, "x"), _build(book, "ab")
    [association] = writer.associations
    _draw(association, {"author": x, "books": a}, {"books": b, "author": x})
    assert _end(_exported(tmp_path, association, x, a, b)["x"], "books") == ["a", "b"]


def _links(objects):
    """What an object model says of its links: (end, object) at both sides of each, and what ``validate`` reports."""
    model = ObjectModel("m", set(objects))
    return (sorted(sorted((end.association_end.name, end.object.name_) for end in link.connections)
                   for link in model.links),
            sorted(map(str, model.validate(raise_exception=False)["errors"])))


@pytest.mark.parametrize("author, books, pairs", [
    (ONE, MANY, ["xa", "ya"]),  # a book with two authors, who may have one
    (ONE, ONE, ["xa", "xb"]),
    (ONE, ONE, ["xa", "ya"]),
    (ONE, ONE, ["xa", "xb", "ya", "yb"]),  # no end can be set without losing a link
    (MANY, MANY, ["xa", "xa"]),
])
def test_exported_code_keeps_the_links_a_multiplicity_forbids(tmp_path, author, books, pairs):
    """Each assignment took the object from the one before, so a wrong model was exported as a valid one."""
    writer, book = _classes(author=author, books=books)
    objects = {obj.name_: obj for obj in (*_build(writer, "xy"), *_build(book, "ab"))}
    [association] = writer.associations
    _draw(association, *({"author": objects[x], "books": objects[a]} for x, a in pairs))
    before = _links(objects.values())
    assert len(before[0]) == len(pairs)
    assert _links(_exported(tmp_path, association, *objects.values()).values()) == before


@pytest.mark.parametrize("seed", range(40))
def test_exported_code_keeps_the_links_of_any_model(tmp_path, seed):
    """Links drawn at random from either side, valid or not, also in a self association."""
    pick = random.Random(seed)
    multiplicities = [OPTIONAL, ONE, MANY, Multiplicity(0, 2)]
    writer, book = _classes(pick.choice(multiplicities), pick.choice(multiplicities), to_itself=pick.random() < 0.4)
    writers = _build(writer, "xyz")
    books = writers if book is writer else _build(book, "abc")
    [association] = writer.associations
    for _ in range(pick.randint(1, 6)):
        ends = [("author", pick.choice(writers)), ("books", pick.choice(books))]
        _draw(association, dict(pick.sample(ends, 2)))
    objects = {*writers, *books}
    before = _links(objects)
    assert _links(_exported(tmp_path, association, *objects).values()) == before


def test_add_link_keeps_the_other_links():
    writer, book = _classes(author=ONE, books=ONE)
    [x, y], [a, b] = _build(writer, "xy"), _build(book, "ab")
    x.books = a
    x.add_link(b, "books")
    y.add_link(a, "books")
    assert (_end(x, "books"), _end(a, "author")) == (["a", "b"], ["x", "y"])
    with pytest.raises(ValueError, match="'title' not found in class 'Writer'"):
        x.add_link(a, "title")
    with pytest.raises(TypeError, match="expected Object"):
        x.add_link("b", "books")


def test_removed_links_are_collected():
    writer, book = _classes()
    [x, y], [a, b] = _build(writer, "xy"), _build(book, "ab")
    x.books = {a, b}
    with removed_links() as removed:
        x.books = {a, b}
        a.author = y
        x.books = None
    a.author = x
    assert sorted(link.name for link in removed) == ["x_to_a", "x_to_b"]


def test_a_list_is_refused_as_the_type_it_is():
    """It said ``unhashable type: 'list'``."""
    writer, book = _classes()
    [x], [a] = _build(writer, "x"), _build(book, "a")
    with pytest.raises(TypeError, match="'books': expected Object or set of Objects, but received list"):
        x.books = [a]
    with pytest.raises(TypeError, match="'books': expected Object or set of Objects, but received list"):
        writer("y").link([a], "books").build()
    for wrong in (None, {a}):
        with pytest.raises(TypeError, match="'books': expected Object, but received"):
            x.add_link(wrong, "books")
    with pytest.raises(TypeError, match="expected Object"):
        writer("y").link(None, "books").build()
    assert a.links == set()
