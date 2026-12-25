"""Every valid model generates a backend that starts, answers its routes and speaks the model's names.

Each test generates a backend from a model with awkward names, boots it in this process and calls every
route of its contract (``generated_app.py``). A model holds many awkward names at once, so the whole gate
takes seconds; ``test_every_identifier_of_the_templates`` reads them from the templates, so a new import or
variable is covered the day it is written.
"""
import builtins
import keyword
import os
import re
import sys

import pytest
from jinja2 import Environment
from sqlalchemy import inspect

import besser.generators
from besser.BUML.metamodel.structural import (
    AnyType, AssociationClass, BinaryAssociation, BooleanType, Class, DateTimeType, DateType, DomainModel,
    Enumeration, EnumerationLiteral, FloatType, Generalization, IntegerType, Method,
    MethodImplementationType, Multiplicity, Parameter, Property, StringType, TimeDeltaType, TimeType,
)
from besser.generators.backend import BackendGenerator
from besser.generators.python_names import UnusableModelError, require_usable_model
from besser.generators.sql_alchemy import SQLAlchemyGenerator
from tests.generators.backend.generated_app import booted, route_failures

MANY, OPTIONAL = Multiplicity(0, "*"), Multiplicity(0, 1)
TYPES = {type_.name: type_ for type_ in (StringType, IntegerType, FloatType, BooleanType, DateType, DateTimeType,
                                         TimeType, TimeDeltaType, AnyType)}
DEFAULTS = {"str": "x", "int": "3", "float": "1.5", "bool": "true", "date": "2024-01-02",
            "datetime": "2024-01-02T03:04:05", "time": "10:00:00", "timedelta": "P1D", "any": "x"}
GENERATORS = os.path.dirname(besser.generators.__file__)
TEMPLATES = ("backend/templates/main_api.py.j2", "backend/templates/router.py.j2",
             "backend/templates/router_methods.py.j2", "backend/templates/bal_stdlib.py.j2",
             "backend/templates/database_update.py.j2",
             "pydantic_classes/templates/pydantic_classes_template.py.j2",
             "sql_alchemy/templates/sql_alchemy_template.py.j2", "sql_alchemy/templates/helpers.py.j2")
CHUNK = 60


def text(name, **options):
    return Property(name, StringType, **options)


def many_to_many(name, first, first_end, second, second_end):
    return BinaryAssociation(name, {Property(first_end, first, multiplicity=MANY),
                                    Property(second_end, second, multiplicity=MANY)})


def to_one(name, one, one_end, many, many_end):
    return BinaryAssociation(name, {Property(one_end, one, multiplicity=OPTIONAL),
                                    Property(many_end, many, multiplicity=MANY)})


def generated(model, folder, **options):
    assert model.validate(raise_exception=False)["errors"] == []
    BackendGenerator(model, output_dir=str(folder), tests=True, **options).generate()
    return folder


def failures(model, folder) -> list[str]:
    return route_failures(generated(model, folder))


# ── the names a model can have ─────────────────────────────────────────────


_NOT_CODE = re.compile(r"""#[^\n]*|\"{3}.*?\"{3}|(?<![\w])f?(?:"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')""", re.DOTALL)


def _template_identifiers() -> list[str]:
    """Every identifier in the code the templates write themselves, and every keyword and builtin."""
    found = {*keyword.kwlist, *keyword.softkwlist, *(name for name in dir(builtins) if name != "_")}
    for template in TEMPLATES:
        with open(os.path.join(GENERATORS, template), encoding="utf-8") as file:
            tokens = list(Environment().lex(file.read()))
        # An expression can be part of a name: such a name is the model's, not the template's.
        code = "".join(value if kind == "data" else {"variable_begin": "0EXPR", "block_begin": " "}.get(kind, "")
                       for _, kind, value in tokens)
        fields = " ".join(field for part in _NOT_CODE.findall(code) if part.startswith("f")
                          for field in re.findall(r"\{([^{}]*)\}", part))
        found.update(re.findall(r"(?<!\w)[^\W\d]\w*", _NOT_CODE.sub("", code) + fields))
    return sorted(name for name in found if "0EXPR" not in name)


def _classes(names):
    """Each class with an enumeration, a to-one and a to-many end, and a method."""
    kind = Enumeration("Zkind", {EnumerationLiteral("NEW"), EnumerationLiteral("USED")})
    writer = Class("Zwriter", attributes={text("zname")})
    classes = [Class(name, attributes={text("zname"), Property("zkind", kind)}, methods={
        Method("zgo", parameters=[Parameter("zother", writer), Parameter("zkind", kind)],
               code="def zgo(self, zother, zkind):\n    return self.zname",
               implementation_type=MethodImplementationType.CODE)}) for name in names]
    links = [to_one if index % 2 else many_to_many for index in range(len(classes))]
    return DomainModel("M", types={writer, kind, *classes}, associations={
        link(f"zlink{index}", writer, "zwriters", cls, f"zback{index}")
        for index, (link, cls) in enumerate(zip(links, classes))})


def _enumerations(names):
    enumerations = [Enumeration(name, {EnumerationLiteral("A"), EnumerationLiteral("None")}) for name in names]
    return DomainModel("M", types={*enumerations, Class("Zbook", attributes={
        Property(f"z{index}", enumeration, is_optional=index % 2 == 1)
        for index, enumeration in enumerate(enumerations)})})


def _literals(names):
    kind = Enumeration("Zkind", {EnumerationLiteral(name) for name in names})
    return DomainModel("M", types={kind, Class("Zbook", attributes={Property("zkind", kind)})})


def _attributes(names):
    """Each attribute, required in one class and optional in the other."""
    return DomainModel("M", types={
        Class("Zrequired", attributes={text(name) for name in names}),
        Class("Zoptional", attributes={text(name, is_optional=True) for name in names})})


def _associations(names):
    first, second = (Class(name, attributes={text("zname")}) for name in ("Zfirst", "Zsecond"))
    return DomainModel("M", types={first, second}, associations={
        many_to_many(name, first, f"za{index}", second, f"zb{index}") for index, name in enumerate(names)})


def _ends(names):
    first, second = (Class(name, attributes={text("zname")}) for name in ("Zfirst", "Zsecond"))
    return DomainModel("M", types={first, second}, associations={
        (many_to_many if index % 2 else to_one)(f"zlink{index}", first, name, second, f"zback{index}")
        for index, name in enumerate(names)})


def _parameters(names):
    methods = {Method(f"z{index}", parameters=[Parameter(name, StringType)], implementation_type=
                      MethodImplementationType.CODE, code=f"def z{index}({receiver}):\n    return 'done'")
               for index, name in enumerate(names) for receiver in ["self" if index % 2 else ""]}
    return DomainModel("M", types={Class("Zbook", attributes={text("zname")}, methods=methods)})


POSITIONS = {position.__name__.strip("_"): position for position in (
    _classes, _enumerations, _literals, _attributes, _associations, _ends, _parameters)}


def _refusal(model):
    try:
        require_usable_model(model)
        SQLAlchemyGenerator(model).validate_model()
    except ValueError as error:
        return str(error)
    return None


def _usable(position, names):
    """``names`` that fit in one model of ``position``: none refused, no two that differ only in case, and no
    end ``x_id`` beside an end ``x``."""
    kept = {name.lower(): name for name in names if not _refusal(POSITIONS[position]([name]))}
    return sorted(name for lower, name in kept.items() if lower.removesuffix("_id") == lower
                  or lower.removesuffix("_id") not in kept)


IDENTIFIERS = _template_identifiers()


@pytest.mark.parametrize("start", range(0, len(IDENTIFIERS), CHUNK))
@pytest.mark.parametrize("position", POSITIONS)
def test_every_identifier_of_the_templates(position, start, tmp_path):
    names = _usable(position, IDENTIFIERS[start:start + CHUNK])
    assert failures(POSITIONS[position](names), tmp_path) == []


def test_what_is_refused_stays_a_short_list():
    """The gate above skips refused names, so refusing more must be a decision: attributes, associations, ends
    and parameters always work, but for an end ``id`` of a class whose key has that name."""
    refused = {position: {name for name in IDENTIFIERS if _refusal(build([name]))}
               for position, build in POSITIONS.items()}
    assert refused["attributes"] == refused["associations"] == refused["parameters"] == set()
    assert refused["ends"] == {"id"}
    assert all(name.startswith("__") for name in refused["literals"])
    ordinary = {name for name in refused["classes"] if name[0].isupper()}
    assert ordinary == {"AbstractConcreteBase", "Base", "DATABASE_URL", "Enum", "False", "None", "True"} | {
        name for name in ordinary if name.endswith("_")}


# ── the reported models ────────────────────────────────────────────────────


def test_classes_whose_lower_case_name_is_a_keyword(tmp_path):
    names = ["Class", "Return", "Pass", "Import", "With", "Global", "From", "Is"]
    assert failures(_classes(names), tmp_path) == []
    routes = (tmp_path / "API.md").read_text(encoding="utf-8")
    for name in names:
        assert (tmp_path / "routers" / f"{name.lower()}_.py").exists()
        assert f"/{name.lower()}/" in routes


def test_an_end_named_keys_stays_out_of_the_record(tmp_path):
    """FastAPI's ``dict(record)`` read ``record.keys``, so every read answered the related record as well."""
    assert failures(_ends(["keys"]), tmp_path) == []


def test_classes_named_like_fastapi(tmp_path):
    names = ["Depends", "FastAPI", "APIRouter", "HTTPException", "JSONResponse"]
    assert failures(_classes(names), tmp_path) == []


@pytest.mark.parametrize("name", ["type", "_type"])
def test_a_class_named_like_the_parameter_that_tells_the_subclasses_apart(name, tmp_path):
    """The parameter hid the class, and the routes by id of the abstract class answered 500."""
    payment = Class("Payment", is_abstract=True, attributes={Property("amount", IntegerType)}, methods={
        Method("double", implementation_type=MethodImplementationType.CODE,
               code="def double(self):\n    return str(self.amount)")})
    card, cash = Class(name), Class("Cash")
    model = DomainModel("Pay", types={payment, card, cash},
                        generalizations={Generalization(payment, card), Generalization(payment, cash)})
    assert failures(model, tmp_path) == []


def test_a_class_named_like_an_import_other_models_need(tmp_path):
    """``_Mapper`` was refused in every model, also in one whose sql_alchemy.py does not import it."""
    assert failures(_classes(["_Mapper"]), tmp_path) == []


def test_every_attribute_type_required_optional_and_with_a_default(tmp_path):
    variants = {"Required": lambda name: {}, "Optional": lambda name: {"is_optional": True},
                "Defaulted": lambda name: {"default_value": DEFAULTS[name]}}
    model = DomainModel("Types", types={
        Class(f"{variant}Values", attributes={Property(f"{name}_value", type_, **options(name))
                                              for name, type_ in TYPES.items()})
        for variant, options in variants.items()})
    assert failures(model, tmp_path) == []


def test_the_api_and_the_database_keep_the_names_of_the_model(tmp_path):
    names = ["database", "from", "model_config", "query", "self", "_draft"]
    mail = Class("Mail", attributes={text(name) for name in names})
    folder = Class("Folder", attributes={text("class")})
    model = DomainModel("M", types={mail, folder}, associations={to_one("holds", folder, "in", mail, "import")})
    assert failures(model, tmp_path / "every_route") == []

    with booted(generated(model, tmp_path / "app")) as (client, _):
        folder_id = client.post("/folder/", json={"class": "inbox"}).json()["folder"]["id"]
        body = {name: f"a {name}" for name in names}
        created = client.post("/mail/", json={**body, "in": folder_id})
        assert created.status_code == 200, created.text
        assert created.json() == {**body, "id": 1, "in_id": folder_id}
        assert client.get("/mail/").json() == [created.json()]
        assert client.get("/mail/search/", params={"query": "a query"}).json() == [created.json()]
        missing = client.post("/mail/", json={**body, "from": None})
        assert missing.status_code == 422 and "from_" not in missing.text
        columns = [column["name"] for column in inspect(sys.modules["sql_alchemy"].engine).get_columns("mail")]
        assert sorted(columns) == sorted([*names, "id", "in_id"])


# ── combinations the names above do not reach ──────────────────────────────


@pytest.mark.parametrize("name", ["Sale", "A", "I", "Depends", "Class"])
def test_association_class(name, tmp_path):
    """The records of class ``A`` would be the attribute ``as`` of the classes it links."""
    kind = Enumeration("Kind", {EnumerationLiteral("NEW")})
    book, shop = (Class(cls, attributes={text("title")}) for cls in ("Book", "Shop"))
    link = AssociationClass(name, attributes={Property("price", FloatType), Property("kind", kind), text("from")},
                            association=many_to_many("sells", book, "in", shop, "shops"))
    assert failures(DomainModel("M", types={kind, book, shop, link}, associations={link.association}),
                    tmp_path) == []


def test_inherited_members_and_an_abstract_class(tmp_path):
    item = Class("Object", is_abstract=True, attributes={text("from"), Property("date", DateType, is_optional=True)})
    book = Class("Return", attributes={text("self"), Property("until", DateType, is_optional=True)})
    shop = Class("Type", attributes={text("title")})
    model = DomainModel("M", types={item, book, shop}, generalizations={Generalization(item, book)},
                        associations={to_one("lists", shop, "global", item, "is")})
    assert failures(model, tmp_path) == []


@pytest.mark.parametrize("code", [
    "def show(self): return self.from",
    "def show(\n    self,\n):\n    return self.from",
])
def test_method_reads_a_renamed_attribute(code, tmp_path):
    method = Method("show", code=code, implementation_type=MethodImplementationType.CODE)
    model = DomainModel("M", types={Class("Mail", attributes={text("from")}, methods={method})})
    assert failures(model, tmp_path) == []


def test_attribute_that_repeats_a_foreign_key(tmp_path, caplog):
    """``owner_id`` beside an end ``owner`` is the column the association makes already."""
    owner = Class("Owner", attributes={text("name")})
    book = Class("Book", attributes={text("title"), Property("owner_id", IntegerType)})
    model = DomainModel("M", types={owner, book}, associations={to_one("owns", owner, "owner", book, "books")})
    assert failures(model, tmp_path) == []
    assert "Attribute 'Book.owner_id' is left out" in caplog.text
    assert "owner_id" in {attribute.name for attribute in book.attributes}


def _family(general="Item", specific="Book", abstract=False, general_has=(), specific_has=(), associations=()):
    """A class and its subclass; ``associations`` get both."""
    parent = Class(general, is_abstract=abstract, attributes={text("title"), *general_has})
    child = Class(specific, attributes={text("subtitle"), *specific_has})
    return DomainModel("M", types={parent, child}, generalizations={Generalization(parent, child)},
                       associations={build(parent, child) for build in associations})


def _descendants(edges):
    """Classes with the generalizations ``edges``, each written "general specific"."""
    classes = {name: Class(name, attributes={text(f"t{name.lower()}")}) for edge in edges for name in edge.split()}
    return DomainModel("M", types=set(classes.values()), generalizations={
        Generalization(*(classes[name] for name in edge.split())) for edge in edges})


def _contains(general, specific, parent=OPTIONAL, children=MANY):
    """The composite pattern: a folder contains items and is one."""
    return BinaryAssociation("contains", {Property("parent", specific, multiplicity=parent),
                                          Property("children", general, multiplicity=children)})


def _knows(first, second):
    person = Class("Person", attributes={text("name")})
    return DomainModel("M", types={person}, associations={BinaryAssociation("knows", {
        Property("knower", person, multiplicity=first), Property("known", person, multiplicity=second)})})


@pytest.mark.parametrize("model", [
    DomainModel("M", types={Enumeration("Status", set()), Class("Book", attributes={text("title")})}),
    DomainModel("M", types={Class("Book", attributes={text("ID"), text("title")})}),
    _family(specific_has=[text("ID")]),
    _family(abstract=True, specific_has=[text("type")]),
    _family(abstract=True, general_has=[text("Type")], specific_has=[text("type_")]),
    _descendants(["A B", "B C", "A C"]),
    _family(associations=[_contains]),
    _family(associations=[_contains], abstract=True),
    _family(associations=[lambda item, folder: _contains(item, folder, MANY, MANY)]),
    _family(associations=[lambda item, folder: _contains(item, folder, MANY, OPTIONAL)]),
    _family(associations=[lambda item, folder: _contains(item, folder, OPTIONAL, OPTIONAL)]),
    _knows(MANY, MANY), _knows(OPTIONAL, MANY), _knows(OPTIONAL, OPTIONAL),
], ids=["empty enumeration", "ID", "ID of a subclass", "type below an abstract class", "Type of an abstract class",
        "repeated generalization", "composite", "abstract composite", "composite many-to-many",
        "subclass refers to its parent", "composite one-to-one", "self many-to-many", "self one-to-many",
        "self one-to-one"])
def test_ordinary_shapes(model, tmp_path):
    assert failures(model, tmp_path) == []


def test_a_folder_contains_items_and_is_one(tmp_path):
    folder = generated(_family("Item", "Folder", associations=[_contains]), tmp_path)
    with booted(folder) as (client, _):
        ids = [client.post("/folder/", json={"title": title, "subtitle": "s", **links}).json()["folder"]["id"]
               for title, links in (("root", {}), ("inner", {"parent": 1}), ("outer", {"children": [1]}))]
        parents = {record["id"]: record["parent_id"] for record in client.get("/folder/").json()}
        assert ids == [1, 2, 3] and parents == {1: 3, 2: 1, 3: None}


# ── refusals ───────────────────────────────────────────────────────────────


def _two_ends(first_name, second_name):
    first, second = Class("Book", attributes={text("title")}), Class("Owner", attributes={text("name")})
    return DomainModel("M", types={first, second}, associations={
        to_one("owns", second, first_name, first, "books"),
        to_one("sold", second, second_name, first, "sales")})


@pytest.mark.parametrize("model, message", [
    (DomainModel("M", types={Class(name, attributes={text("name")}) for name in ("Order", "order")}),
     "Classes 'Order' and 'order' differ only in case.*Rename one of them"),
    (DomainModel("M", types={Class(name, attributes={text("name")}) for name in ("Book", "BookCreate")}),
     "Rename 'BookCreate'"),
    (DomainModel("M", types={Class("class", attributes={text("name")})}), "Class 'class' is a Python keyword. Rename"),
    (DomainModel("M", types={Class("Book", attributes={text("Name"), text("name")})}),
     "Attributes 'Name' and 'name' of class 'Book' differ only in case.*Rename one of them"),
    (_literals(["mro"]), "Literal 'mro' of enumeration 'Zkind'.*Rename it"),
    (_two_ends("owner", "id"), "Association end 'id'.*Rename it"),
    (_two_ends("owner", "owner_id"), "Association end 'owner_id'.*Rename one of them"),
    (_descendants(["A B", "A C", "B D", "C D"]), "Class 'D' specializes 'B' and 'C'.*Keep one generalization"),
    (_family(specific_has=[text("id")]), "Attribute 'id' of class 'Book'.*Rename it"),
    (_family(specific_has=[text("type_spec")]), "Attribute 'type_spec' of class 'Book'.*Rename it"),
    (_family(abstract=True, general_has=[text("Name")], specific_has=[text("name")]),
     "Attributes 'Name' and 'name' of class 'Book' differ only in case"),
], ids=["case-only classes", "schema name", "keyword class", "case-only attributes", "literal", "end id",
        "end and foreign key", "two parents", "id of a subclass", "type_spec", "case-only inherited attributes"])
def test_refused_before_anything_is_written(model, message, tmp_path):
    with pytest.raises(UnusableModelError, match=message):
        BackendGenerator(model, output_dir=str(tmp_path / "out")).generate()
    assert not (tmp_path / "out").exists()
