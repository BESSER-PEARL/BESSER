"""The routes ``besser info`` lists for each class are those the backend generator writes."""
import re

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, FloatType, Generalization, IntegerType, Method,
    Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from besser.generators.backend.endpoints import class_answers, class_endpoints

ROUTE = re.compile(r'@router\.(get|post|put|patch|delete)\("([^"]+)"')


def _generated(model, tmp_path, **options):
    """Every route of the generated routers."""
    BackendGenerator(model=model, output_dir=str(tmp_path), **options).generate()
    return {
        f"{verb.upper()} {path}"
        for router in (tmp_path / "routers").glob("*.py")
        for verb, path in ROUTE.findall(router.read_text(encoding="utf-8"))
    }


def test_every_listed_route_is_generated(tmp_path):
    book = Class(name="Book", attributes={Property(name="title", type=StringType)}, methods={
        Method(name="archive", code="def archive(self):\n    return 'ok'\n"),
        Method(name="count_all", code="def count_all():\n    return 0\n"),
    })
    model = DomainModel(name="Shelf", types={book})

    listed = class_endpoints(book, model)
    assert set(listed) == _generated(model, tmp_path)
    assert "POST /book/{book_id}/methods/archive/" in listed and "POST /book/methods/count_all/" in listed


def _shapes_model():
    """An association class (one end keyed by a string id), a read-only class, a class without attributes
    and a subclass that only inherits its attributes."""
    cat = Class(name="Cat", attributes={Property(name="code", type=StringType, is_id=True)})
    item = Class(name="Item", attributes={Property(name="label", type=StringType)})
    stock = BinaryAssociation(name="stock", ends={
        Property(name="cats", type=cat, multiplicity=Multiplicity(0, "*")),
        Property(name="items", type=item, multiplicity=Multiplicity(0, "*")),
    })
    listing = AssociationClass(name="Listing", attributes={Property(name="price", type=FloatType)}, association=stock)
    prod = Class(name="Prod", is_read_only=True, attributes={Property(name="n", type=IntegerType)})
    empty = Class(name="Empty")
    child = Class(name="Child")
    return DomainModel(name="Shapes", types={cat, item, listing, prod, empty, child}, associations={stock},
                       generalizations={Generalization(general=item, specific=child)})


def test_routes_follow_association_classes_read_only_classes_and_searchable_attributes(tmp_path):
    model = _shapes_model()
    classes = {cls.name: cls for cls in model.get_classes()}

    listed = {route for cls in classes.values() for route in class_endpoints(cls, model)}
    assert listed == _generated(model, tmp_path)
    assert class_endpoints(classes["Listing"], model) == [
        "POST /listing/", "GET /listing/", "GET /listing/{cats_id}/{items_id:int}/",
        "PUT /listing/{cats_id}/{items_id:int}/", "DELETE /listing/{cats_id}/{items_id:int}/",
        "GET /listing/count/", "GET /listing/paginated/", "GET /listing/search/",
    ]
    assert class_endpoints(classes["Prod"], model) == [
        "POST /prod/", "GET /prod/", "GET /prod/{prod_id}/", "POST /prod/bulk/", "DELETE /prod/bulk/",
        "GET /prod/count/", "GET /prod/paginated/", "GET /prod/search/",
    ]
    assert "GET /empty/search/" not in class_endpoints(classes["Empty"], model)
    assert "GET /child/search/" in class_endpoints(classes["Child"], model)


def _relationships_model():
    """A one-to-many association, a many-to-many one, a self association, a subclass that inherits ends and
    a read-only class at the end of an association."""
    author = Class(name="Author", attributes={Property(name="name", type=StringType)})
    book = Class(name="Book", attributes={Property(name="title", type=StringType)})
    novel = Class(name="Novel")
    tag = Class(name="Tag", attributes={Property(name="label", type=StringType)})
    writes = BinaryAssociation(name="writes", ends={
        Property(name="author", type=author, multiplicity=Multiplicity(1, 1)),
        Property(name="books", type=book, multiplicity=Multiplicity(0, "*")),
    })
    tagging = BinaryAssociation(name="tagging", ends={
        Property(name="books", type=book, multiplicity=Multiplicity(0, "*")),
        Property(name="tags", type=tag, multiplicity=Multiplicity(0, "*")),
    })
    mentoring = BinaryAssociation(name="mentoring", ends={
        Property(name="mentor", type=author, multiplicity=Multiplicity(0, 1)),
        Property(name="mentees", type=author, multiplicity=Multiplicity(0, "*")),
    })
    genre = Class(name="Genre", is_read_only=True, attributes={Property(name="label", type=StringType)})
    classified = BinaryAssociation(name="classified", ends={
        Property(name="genre", type=genre, multiplicity=Multiplicity(0, 1)),
        Property(name="classified_books", type=book, multiplicity=Multiplicity(0, "*")),
    })
    return DomainModel(name="Library", types={author, book, novel, tag, genre},
                       associations={writes, tagging, mentoring, classified},
                       generalizations={Generalization(general=book, specific=novel)})


def test_relationship_routes_are_listed(tmp_path):
    model = _relationships_model()
    classes = {cls.name: cls for cls in model.get_classes()}

    listed = {route for cls in classes.values() for route in class_endpoints(cls, model)}
    assert listed == _generated(model, tmp_path)
    assert "GET /author/{author_id}/books/" in class_endpoints(classes["Author"], model)
    assert "GET /author/{author_id}/mentees/" in class_endpoints(classes["Author"], model)
    book_routes = class_endpoints(classes["Book"], model)
    assert {"GET /book/{book_id}/tags/", "POST /book/{book_id}/tags/{tag_id}/",
            "DELETE /book/{book_id}/tags/{tag_id}/"} <= set(book_routes)
    # The subclass has the ends it inherits.
    assert "GET /novel/{novel_id}/tags/" in class_endpoints(classes["Novel"], model)
    # A read-only class has no relationship routes, as it has no update route.
    assert not [route for route in class_endpoints(classes["Genre"], model) if "classified_books" in route]
    # They come after the routes of the class itself and before its methods.
    assert book_routes.index("GET /book/search/") < book_routes.index("GET /book/{book_id}/tags/")


def test_an_abstract_class_and_one_with_nothing_to_search_list_only_what_is_generated(tmp_path):
    """No route creates an object of an abstract class; a search never filters by a stored secret, a derived
    attribute or one an association end stands for."""
    shape = Class(name="Shape", is_abstract=True, attributes={Property(name="label", type=StringType)},
                  methods={Method(name="area", code="def area(self):\n    return 1\n")})
    circle = Class(name="Circle", attributes={Property(name="radius", type=FloatType)})
    vault = Class(name="Vault", attributes={Property(name="password", type=StringType)})
    total = Class(name="Total", attributes={Property(name="amount", type=IntegerType, is_derived=True)})
    owned = Class(name="Owned", attributes={Property(name="vault", type=StringType)})
    keeps = BinaryAssociation(name="keeps", ends={
        Property(name="vault", type=vault, multiplicity=Multiplicity(0, 1)),
        Property(name="owned", type=owned, multiplicity=Multiplicity(0, "*")),
    })
    model = DomainModel(name="Drawing", types={shape, circle, vault, total, owned}, associations={keeps},
                        generalizations={Generalization(general=shape, specific=circle)})

    listed = {route for cls in model.get_classes() for route in class_endpoints(cls, model)}
    assert listed == _generated(model, tmp_path)
    assert class_endpoints(shape, model) == [
        "GET /shape/", "GET /shape/{shape_id}/", "PUT /shape/{shape_id}/", "DELETE /shape/{shape_id}/",
        "DELETE /shape/bulk/", "GET /shape/count/", "GET /shape/paginated/", "GET /shape/search/",
        "POST /shape/{shape_id}/methods/area/",
    ]


@pytest.mark.parametrize("http_methods", [["GET"], ["POST"], ["PUT"], ["DELETE"], ["GET", "POST"]])
def test_only_the_routes_of_the_http_methods_are_listed(tmp_path, http_methods):
    book = Class(name="Book", attributes={Property(name="title", type=StringType)}, methods={
        Method(name="archive", code="def archive(self):\n    return 'ok'\n")})
    draft = Class(name="Draft", is_abstract=True, attributes={Property(name="title", type=StringType)})
    shelf = DomainModel(name="Shelf", types={book, draft})
    for number, model in enumerate((shelf, _shapes_model(), _relationships_model())):
        listed = {route for cls in model.get_classes() for route in class_endpoints(cls, model, http_methods)}
        assert listed == _generated(model, tmp_path / str(number), http_methods=http_methods)
        # Creating brings no route that deletes records, and deleting brings the one for many
        assert ("DELETE" in http_methods) == any(route.startswith("DELETE") and route.endswith("/bulk/") for route in listed)


def _linked_model():
    """A class with each kind of to-many end (one-to-many, many-to-many to another class, twice to the same class and
    to itself, over an association class) and classes with one or none."""
    person, team, task, tag, plain = (
        Class(name=name, attributes={Property(name="label", type=StringType)})
        for name in ("Person", "Team", "Task", "Tag", "Plain"))

    def link(name, first, second, most=("*", "*")):
        return BinaryAssociation(name=name, ends={
            Property(name=end, type=cls, multiplicity=Multiplicity(0, upper))
            for (end, cls), upper in zip((first, second), most)})

    works = link("works", ("people", person), ("tasks", task))
    return DomainModel(name="Links", types={
        person, team, task, tag, plain,
        AssociationClass(name="Work", attributes={Property(name="hours", type=IntegerType, is_optional=True)},
                         association=works),
    }, associations={
        works, link("leads", ("leads", team), ("leader", person), ("*", 1)),
        link("helps", ("helps", team), ("helpers", person)), link("reviews", ("reviews", team), ("reviewers", person)),
        link("tagging", ("tagged", task), ("tags", tag)), link("friends", ("friends", person), ("friend_of", person)),
    })


@pytest.mark.parametrize("uniform", [True, False])
def test_the_answers_info_names_are_those_the_backend_gives(run_generated_backend, uniform):
    """An agent guessed the keys: a many-to-many end is "<other class>_ids" for one class and "<end>_ids" for another."""
    model = _linked_model()
    said = {cls.name.lower(): class_answers(cls, model, uniform_responses=uniform) for cls in model.get_classes()}

    given = run_generated_backend(model, """
    found = {}
    for name in ("person", "team", "task", "tag", "plain"):
        created = client.post(f"/{name}/", json={"label": "a"}).json()
        found[name] = {"POST": created, "GET": client.get(f"/{name}/1/").json(),
                       "PUT": client.put(f"/{name}/1/", json={"label": "b"}).json(),
                       "list": client.get(f"/{name}/").json()}
    link = {"people": 1, "tasks": 1}
    found["work"] = {"POST": client.post("/work/", json=link).json(), "GET": client.get("/work/1/1/").json(),
                     "PUT": client.put("/work/1/1/", json=link).json(), "list": client.get("/work/").json()}
    found["related"] = client.get("/person/1/helps/").json()
    print(json.dumps(found))
    """, uniform_responses=uniform)

    assert list(given.pop("related")) == ["person_id", "helps_count", "helps"]
    assert 'GET /person/{person_id}/<end>/: {"person_id": id, "<end>_count": int, "<end>": [object, ...]}' \
        in said["person"]
    for name, answers in given.items():
        shape_of = {route: shape for text in said[name] for routes, shape in [text.split(": ", 1)]
                    for route in routes.split(", ")}
        for verb, body in answers.items():
            route = next(route for route in shape_of if (
                route == f"GET /{name}/" if verb == "list" else
                route.startswith(f"{verb} /{name}/") and "<end>" not in route
                and (verb == "POST" or "{" in route)))
            if verb == "list":
                assert shape_of[route] == "[object, ...]" and isinstance(body, list)
            elif shape_of[route] == "the object itself":
                assert name not in body and not [key for key in body if key.endswith("_ids")], (route, body)
            else:
                keys = re.findall(r'"(\w+)": ', shape_of[route])
                assert sorted(keys) == sorted(body) and keys[0] == name, (route, body)
