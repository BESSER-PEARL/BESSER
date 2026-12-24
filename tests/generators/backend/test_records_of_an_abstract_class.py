"""The routes of an abstract class whose records are in the tables of its subclasses.

    Payment (abstract)  <|-- Card  <|-- GoldCard
                        <|-- Cash

Card and Cash number their records themselves. GET, PUT and DELETE /payment/1/ silently took the Card when there was
also a Cash 1, and once Card was itself specialized every list of payments answered 500. The records now carry their
class, and an id several of them have needs it: 409, never a wrong record.
"""
import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, Generalization, IntegerType, Method, MethodImplementationType, Multiplicity,
    Parameter, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from tests.generators.backend.generated_app import route_failures


def _method(name, code, parameters=()):
    return Method(name, parameters=list(parameters), implementation_type=MethodImplementationType.CODE, code=code)


def _payments(own_id: bool = False, gold: bool = True) -> DomainModel:
    payment = Class("Payment", is_abstract=True, attributes={Property("amount", IntegerType)}, methods={
        _method("double", "def double(self):\n    self.amount = self.amount * 2\n    return self.amount")})
    if own_id:
        payment.add_attribute(Property("ref", StringType, is_id=True))
    card, cash = Class("Card", attributes={Property("network", StringType)}), Class("Cash")
    shop = Class("Shop", attributes={Property("name", StringType)}, methods={
        _method("read", "def read(self, payment):\n    return payment and payment.amount",
                [Parameter("payment", payment)])})
    types, generalizations = {payment, card, cash, shop}, {Generalization(payment, card), Generalization(payment, cash)}
    if gold:
        gold_card = Class("GoldCard", attributes={Property("tier", StringType)})
        types.add(gold_card)
        generalizations.add(Generalization(card, gold_card))
    return DomainModel("Pay", types=types, generalizations=generalizations)


SEED = """
    def call(method, url, **options):
        response = client.request(method, url, **options)
        return response.json() if response.status_code == 200 else response.status_code

    def create(name, **values):
        record = call("POST", f"/{name}/", json=values)
        return record.get(name, record)["id"]

    card, cash = create("card", amount=1, network="v"), create("cash", amount=2)
    create("cash", amount=3)
    amounts = lambda path: [record["amount"] for record in call("GET", path)]
    assert card == cash == 1
"""


@pytest.mark.parametrize("path", ["", "count/", "paginated/", "search/?amount=1"])
def test_the_first_request_can_be_for_an_abstract_class(path, run_generated_backend):
    """Its mapping waited for a query of another class: every such request answered 500 until one came."""
    answer = run_generated_backend(_payments(), f"""
    response = client.get("/payment/{path}")
    print(json.dumps([response.status_code, response.json()]))
    """)

    assert answer[0] == 200, answer
    assert answer[1] in ([], {"count": 0}, {"total": 0, "skip": 0, "limit": 100, "data": []})


@pytest.mark.parametrize("gold", [False, True])
def test_an_ambiguous_id_is_refused_until_the_class_is_named(gold, run_generated_backend):
    answers = run_generated_backend(_payments(gold=gold), SEED + """
    shop = call("POST", "/shop/", json={"name": "s"})["id"]
    read = lambda payment: client.post(f"/shop/{shop}/methods/read/", json={"params": {"payment": payment}})
    ambiguous = [call("GET", "/payment/1/"), call("PUT", "/payment/1/", json={"amount": 9}),
                 call("DELETE", "/payment/1/"), call("DELETE", "/payment/bulk/", json=[2, 1]),
                 call("POST", "/payment/1/methods/double/"), read(1).status_code]
    untouched = amounts("/card/") + amounts("/cash/")
    detail = client.get("/payment/1/").json()["detail"]
    named = {
        "get": call("GET", "/payment/1/?type=cash"),
        "put": call("PUT", "/payment/1/?type=cash", json={"amount": 20}),
        "method": call("POST", "/payment/1/methods/double/?type=card")["result"],
        "parameter": read({"id": 1, "type": "cash"}).json()["result"],
        "unknown": call("GET", "/payment/1/?type=coin"),
        "delete": call("DELETE", "/payment/1/?type=cash"),
    }
    print(json.dumps({"ambiguous": ambiguous, "untouched": untouched, "detail": detail, "named": named,
                      "alone": [call("GET", "/payment/1/")["payment"]["type"], call("GET", "/payment/3/")],
                      "after": [amounts("/card/"), amounts("/cash/")],
                      "bulk": call("DELETE", "/payment/bulk/?type=cash", json=[1, 2])}))
    """)

    assert answers["ambiguous"] == [409] * 6
    assert answers["untouched"] == [1, 2, 3]
    assert answers["detail"] == "Several Payment records have the id 1: say which one with type=card or type=cash"
    named = answers["named"]
    assert named["get"] == {"payment": {"id": 1, "amount": 2, "type": "cash"}}
    assert (named["put"]["amount"], named["put"]["type"]) == (20, "cash")
    assert (named["method"], named["parameter"], named["unknown"]) == ("2", "20", 404)
    assert named["delete"] == {"id": 1, "amount": 20, "type": "cash"}
    assert answers["alone"] == ["card", 404]
    assert answers["after"] == [[2], [3]]
    assert (answers["bulk"]["deleted_count"], answers["bulk"]["not_found"]) == (1, [1])


@pytest.mark.parametrize("options", [{}, {"uniform_responses": True}, {"nested_creations": True}])
def test_the_lists_hold_each_record_once_with_its_class(options, run_generated_backend):
    """A gold card has what a card has; its ``tier`` is in the answers of /goldcard/, as below any other parent."""
    answers = run_generated_backend(_payments(), SEED + """
    gold = create("goldcard", amount=4, network="m", tier="t")
    kinds = lambda records: sorted([record["type"], record["id"], record["amount"]] for record in records)
    print(json.dumps({"list": kinds(call("GET", "/payment/")), "search": kinds(call("GET", "/payment/search/")),
                      "found": kinds(call("GET", "/payment/search/?amount=4")),
                      "page": kinds(call("GET", "/payment/paginated/")["data"]),
                      "count": call("GET", "/payment/count/")["count"],
                      "as_gold": call("GET", f"/payment/{gold}/?type=goldcard")["payment"]["type"],
                      "as_card": call("GET", f"/payment/{gold}/?type=card")["payment"]["type"],
                      "keys": sorted(call("GET", "/payment/search/?amount=4")[0]),
                      "detailed": ["type" in record.get("payment", record) for record in
                                   call("GET", "/payment/paginated/?detailed=true")["data"]],
                      "cards": len(call("GET", "/card/"))}))
    """, **options)

    everything = [["card", 1, 1], ["cash", 1, 2], ["cash", 2, 3], ["goldcard", 2, 4]]
    assert answers == {"list": everything, "search": everything, "found": everything[3:], "page": everything, "count": 4,
                       "as_gold": "goldcard", "as_card": "goldcard", "cards": 2, "detailed": [True] * 4,
                       "keys": ["amount", "id", "network", "type", "type_spec"]}


def test_an_identifier_the_abstract_class_declares_is_not_given_twice(run_generated_backend):
    """Card "a" and Cash "a" were both stored, and DELETE /payment/a/ deleted the card."""
    answers = run_generated_backend(_payments(own_id=True), """
        from sql_alchemy import Cash
        from database import SessionLocal

        post = lambda path, **values: client.post(path, json={"amount": 1, "network": "v", "tier": "t", **values})
        answers = [post("/card/", ref="a").status_code, post("/cash/", ref="a").status_code,
                   post("/goldcard/", ref="a").status_code, post("/goldcard/", ref="g").status_code,
                   post("/cash/", ref="g").status_code, post("/cash/", ref="b").status_code]
        bulk = client.post("/cash/bulk/", json=[{"ref": "z", "amount": 1}, {"ref": "a", "amount": 1}])
        with SessionLocal() as session:  # a database that holds the same identifier twice already
            session.add(Cash(ref="a", amount=2))
            session.commit()
        print(json.dumps({"answers": answers, "bulk": [bulk.status_code, bulk.json()["detail"]["errors"][0]["index"]],
                          "delete": client.delete("/payment/a/").status_code,
                          "named": client.delete("/payment/a/?type=cash").json()["amount"],
                          "left": sorted(record["ref"] for record in client.get("/payment/").json())}))
    """)

    assert answers == {"answers": [200, 409, 409, 200, 409, 200], "bulk": [400, 1], "delete": 409, "named": 2,
                       "left": ["a", "b", "g"]}


@pytest.mark.parametrize("own_id", [False, True])
def test_every_route_answers_what_the_contract_says(own_id, tmp_path):
    BackendGenerator(_payments(own_id=own_id), output_dir=str(tmp_path), tests=True).generate()

    assert route_failures(tmp_path) == []


def test_a_method_body_keeps_the_builtins_of_python(run_generated_backend):
    """``type(self)`` was a 500: ``type`` was the parameter that names the class. So was ``filter()``, below, the join
    table of an association with that name."""
    model = _payments()
    payment, shop = (next(cls for cls in model.get_classes() if cls.name == name) for name in ("Payment", "Shop"))
    payment.methods = payment.methods | {_method(
        "kind", "def kind(self):\n    return type(self).__name__ + str(*filter(None, [0, self.amount]))")}
    gift = Class("Gift")
    model.types = model.types | {gift}
    model.associations = {BinaryAssociation("filter", ends={
        Property("shops", shop, multiplicity=Multiplicity(0, "*")),
        Property("gifts", gift, multiplicity=Multiplicity(0, "*"))})}

    assert run_generated_backend(model, SEED + """
    print(json.dumps([call("POST", "/payment/2/methods/kind/")["result"],
                      call("POST", "/payment/1/methods/kind/?type=card")["result"],
                      call("POST", "/payment/1/methods/kind/")]))
""") == ["Cash3", "Card1", 409]


def _two_kinds_of_parents() -> DomainModel:
    """An abstract class without a table beside a parent with one, twice."""
    audited = Class("Audited", is_abstract=True, attributes={Property("author", StringType)})
    person, vehicle = (Class(name, attributes={Property("name", StringType)}) for name in ("Person", "Vehicle"))
    employee, truck, note = Class("Employee"), Class("Truck"), Class("Note")
    return DomainModel("Audit", types={audited, person, vehicle, employee, truck, note}, generalizations={
        Generalization(audited, employee), Generalization(person, employee), Generalization(audited, truck),
        Generalization(vehicle, truck), Generalization(audited, note)})


def test_a_class_can_also_extend_one_with_a_table(run_generated_backend):
    """The list answered 500, and DELETE /audited/{id}/ left the row of the other parent behind."""
    answers = run_generated_backend(_two_kinds_of_parents(), """
        for path in ("employee", "truck", "note"):
            client.post(f"/{path}/", json={"author": path, "name": "n"})
        listed = sorted([record["type"], record["id"], record["author"]] for record in client.get("/audited/").json())
        print(json.dumps({"listed": listed, "ambiguous": client.delete("/audited/1/").status_code,
                          "deleted": client.delete("/audited/1/?type=employee").json(),
                          "left": [len(client.get(f"/{path}/").json()) for path in ("person", "employee", "truck")]}))
    """)

    assert answers["listed"] == [["employee", 1, "employee"], ["note", 1, "note"], ["truck", 1, "truck"]]
    assert answers["ambiguous"] == 409
    assert (answers["deleted"]["name"], answers["deleted"]["type"]) == ("n", "employee")
    assert answers["left"] == [0, 0, 1]


def test_an_association_class_below_it_is_not_asked_for_an_id(run_generated_backend):
    """Its records have the keys of the two objects they link, so every route by id answered 500."""
    audited = Class("Audited", is_abstract=True, attributes={Property("author", StringType)})
    note, student, course = (Class(name, attributes={Property("label", StringType)})
                             for name in ("Note", "Student", "Course"))
    enrols = BinaryAssociation("enrols", ends={
        Property("students", student, multiplicity=Multiplicity(0, "*")),
        Property("courses", course, multiplicity=Multiplicity(0, "*"))})
    enrolment = AssociationClass("Enrolment", attributes={Property("grade", StringType)}, association=enrols)
    model = DomainModel("School", types={audited, note, student, course, enrolment}, associations={enrols},
                        generalizations={Generalization(audited, note), Generalization(audited, enrolment)})

    answers = run_generated_backend(model, """
    client.post("/note/", json={"label": "n", "author": "me"})
    responses = [client.get("/audited/1/"), client.put("/audited/1/", json={"author": "you"}),
                 client.delete("/audited/1/?type=note")]
    print(json.dumps([[response.status_code for response in responses], client.get("/note/").json()]))
""")

    assert answers == [[200, 200, 200], []]
