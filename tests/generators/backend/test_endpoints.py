"""The routes ``besser info`` lists for each class are those the backend generator writes."""
import re

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, FloatType, Generalization, IntegerType, Method,
    MethodImplementationType, Multiplicity, Property, StringType,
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
    """A class with every kind of end: one-to-many, one-to-one, many-to-many to another class, twice to the same class and
    to itself, over an association class (also to itself), with a subclass that inherits them; an association class with a
    relation of its own; and a class without ends, with a method on a record and one on the class."""
    person, team, task, tag, badge, plain = (
        Class(name=name, attributes={Property(name="label", type=StringType)})
        for name in ("Person", "Team", "Task", "Tag", "Badge", "Plain"))
    boss = Class(name="Boss")
    plain.methods = {Method(name="archive", code="def archive(self):\n    return 'ok'\n"),
                     Method(name="count_all", code="def count_all():\n    return 0\n")}

    def link(name, first, second, most=("*", "*")):
        return BinaryAssociation(name=name, ends={
            Property(name=end, type=cls, multiplicity=Multiplicity(0, upper))
            for (end, cls), upper in zip((first, second), most)})

    works, rates = link("works", ("people", person), ("tasks", task)), link("rates", ("raters", person), ("rated", person))
    work, rating = (AssociationClass(name=name, association=association, attributes={
        Property(name="hours", type=IntegerType, is_optional=True)}) for name, association in (("Work", works), ("Rating", rates)))
    return DomainModel(name="Links", types={person, team, task, tag, badge, plain, boss, work, rating}, associations={
        works, rates, link("leads", ("leads", team), ("leader", person), ("*", 1)),
        link("wears", ("badge", badge), ("wearer", person), (1, 1)), link("place", ("jobs", work), ("place", tag), ("*", 1)),
        link("helps", ("helps", team), ("helpers", person)), link("reviews", ("reviews", team), ("reviewers", person)),
        link("tagging", ("tagged", task), ("tags", tag)), link("friends", ("friends", person), ("friend_of", person)),
    }, generalizations={Generalization(general=person, specific=boss)})


# Sends every GET, POST and PUT route of the app a request it accepts, and prints the answers.
CALL_EVERY_ROUTE = """
    import re

    def new(name):
        answer = client.post(f"/{name}/", json={"label": "a"}).json()
        return answer.get(name, answer)["id"]

    def new_link(name):
        body = {"work": lambda: {"people": new("person"), "tasks": new("task")},
                "rating": lambda: {"raters": new("person"), "rated": new("person")}}[name]()
        assert client.post(f"/{name}/", json=body).status_code == 200
        return body

    links, given = {"work": "tasks", "rating": "rated"}, {}
    for path, operations in main_api.app.openapi()["paths"].items():
        owner = path.split("/")[1]
        for verb in sorted({"get", "post", "put"} & set(operations)) if path.count("/") > 1 else ():
            if owner in links:
                sent = new_link(owner)
                url = re.sub(r"{(\\w+)_id}", lambda end: str(sent[end[1]]), path)
                body = {**sent, links[owner]: new("task" if owner == "work" else "person")} if verb == "post" else sent
            else:
                url = re.sub(r"{(?:related_)?(\\w+)_id}", lambda name: str(new(name[1])), path)
                body = [{"label": "b"}] if path.endswith("/bulk/") else {"label": "b"} if path.count("/") < 4 else None
            answer = client.request(verb, url, json=None if verb == "get" else body)
            assert answer.status_code == 200, (verb, path, url, answer.text)
            given[f"{verb.upper()} {path}"] = answer.json()
    print(json.dumps(given))
"""


@pytest.mark.parametrize("uniform", [True, False])
def test_info_names_the_keys_of_every_answer(run_generated_backend, uniform):
    """An agent guessed the keys: a many-to-many end is "<other class>_ids" for one class and "<end>_ids" for another,
    and the attributes of a link come in "<end>_links"."""
    model = _linked_model()
    classes = {cls.name.lower(): cls for cls in model.get_classes()}

    given = run_generated_backend(model, CALL_EVERY_ROUTE, uniform_responses=uniform)

    # No route is left out of the comparison.
    listed = {route.replace(":int}", "}") for cls in classes.values() for route in class_endpoints(cls, model)}
    assert set(given) == {route for route in listed if not route.startswith("DELETE ")}
    for route, body in given.items():
        owner = route.split("/")[1]
        said = {asked: shape for text in class_answers(classes[owner], model, uniform_responses=uniform)
                for routes, shape in [text.split(": ", 1)] for asked in routes.split(", ")}
        if route not in said:  # said for all ends, or all methods, at once
            end = route.split("/")[3] if "/methods/" not in route else ""
            head = route[:route.index(f"/{end}/") + 1] if end else route[:route.index("/methods/") + 9]
            asked = f"{head}<method>/" if not end else f"{head}<end>/" + ("{id}/" if route.startswith("POST") else "")
            said[route] = said[asked].replace("<end>", end)
        shape = said[route]
        if shape == "[object, ...]":
            assert isinstance(body, list), route
        elif shape == "the object itself":
            assert owner not in body and not [key for key in body if key.endswith("_ids")], (route, body)
        else:
            assert re.findall(r'"(\w+)": ', shape) == list(body), (route, shape, body)
    for route in ("GET /person/{person_id}/tasks/", "GET /boss/{boss_id}/rated/", "GET /person/{person_id}/raters/"):
        assert [key for key in given[route] if key.endswith("_links")], route


def test_a_method_without_an_answer_of_its_own_is_not_said_to_have_one(tmp_path):
    """The route of a method without code answers 501, and one in the action language always takes a record."""
    book = Class(name="Book", attributes={Property(name="pages", type=IntegerType)}, methods={Method(name="lend")})
    model = DomainModel(name="Shelf", types={book})
    assert not [text for text in class_answers(book, model) if "/methods/" in text]

    book.methods = {Method(name="grow", code="def grow() -> nothing {\n    this.pages = 1;\n}",
                           implementation_type=MethodImplementationType.BAL)}
    assert "POST /book/{book_id}/methods/grow/" in class_endpoints(book, model)
    assert set(class_endpoints(book, model)) == _generated(model, tmp_path)
    assert [text for text in class_answers(book, model) if text.startswith("POST /book/{book_id}/methods/<method>/: ")]


def test_the_openapi_document_declares_how_a_link_is_refused(run_generated_backend):
    """A 422 of a route has a text as detail, one of FastAPI's validation a list; both fit what the document says."""
    jsonschema = pytest.importorskip("jsonschema")
    book, author = (Class(name=name, attributes={Property(name="label", type=StringType)}) for name in ("Book", "Author"))
    model = DomainModel(name="Shelf", types={book, author}, associations={BinaryAssociation(name="writes", ends={
        Property(name="books", type=book, multiplicity=Multiplicity(0, "*")),
        Property(name="authors", type=author, multiplicity=Multiplicity(1, "*"))})})

    found = run_generated_backend(model, """
    client.post("/author/", json={"label": "a"})
    client.post("/book/", json={"label": "b", "authors": [1]})
    document = client.get("/openapi.json").json()
    answers = []
    for verb, path, url in (("post", "/book/", "/book/"), ("put", "/book/{book_id}/", "/book/1/")):
        for body in ({"label": "b", "authors": []}, {"authors": [1]}, {"label": "b", "authors": [9]}):
            answer = client.request(verb, url, json=body)
            answers.append([verb, path, answer.status_code, answer.json()])
    answer = client.put("/author/9/", json={"label": "a"})
    answers.append(["put", "/author/{author_id}/", answer.status_code, answer.json()])
    print(json.dumps({"document": document, "answers": answers}))
    """)

    paths = found["document"]["paths"]
    assert [status for _, _, status, _ in found["answers"]] == [422, 422, 404, 422, 422, 404, 404]
    assert [type(body["detail"]) for _, _, _, body in found["answers"][:2]] == [str, list]
    for verb, path, status, body in found["answers"]:
        jsonschema.validate(body, paths[path][verb]["responses"][str(status)]["content"]["application/json"]["schema"])
    # A client generated from the document keeps the names it had.
    assert set(found["document"]["components"]["schemas"]) == {
        "AuthorCreate", "BookCreate", "HTTPValidationError", "ValidationError"}
