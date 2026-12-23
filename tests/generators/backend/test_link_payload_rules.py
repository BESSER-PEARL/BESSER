"""The attributes sent with an association-class link obey the class's rules, value ranges and defaults.

``<AssocClass>LinkCreate`` was a reduced copy of ``<AssocClass>Create``: no validators and no defaults. The create,
update and link routes stored a quantity the model forbids, and refused a link that left out one with a default.
"""
from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, Constraint, DomainModel, Enumeration, EnumerationLiteral, IntegerType,
    Multiplicity, Property, StringType,
)

_SCRIPT = """
for _ in range(4):
    client.post("/product/", json={"name": "p"})
order = client.post("/order/", json={"n": 1}).json()["order"]["id"]


def answer(response):
    return [response.status_code, response.json().get("detail")]


def refusals(link):
    return [answer(client.post("/order/", json={"n": 2, "products": [{"target": 1, **link}]})),
            answer(client.put(f"/order/{order}/", json={"n": 2, "products": [{"target": 1, **link}]})),
            answer(client.post(f"/order/{order}/products/1/", json=link))]


refused = {"range": refusals({"qty": -5}), "rule": refusals({"qty": 2, "code": "a-1"}),
           "pair": refusals({"qty": 3, "packed": 4})}
stored = len(client.get("/line/").json())
linked = [client.post(f"/order/{order}/products/2/", json={"target": 99, "code": "A"}).status_code,
          client.put("/product/3/", json={"name": "p", "orders": [{"target": order}]}).status_code]
print(json.dumps({
    "refused": refused, "stored": stored, "linked": linked,
    "lines": sorted([line["products_id"], line["qty"], line["code"], line["packed"], line["state"]]
                    for line in client.get("/line/").json())}))
"""


def _order_model():
    state = Enumeration("State", {EnumerationLiteral("OPEN"), EnumerationLiteral("DONE")})
    order = Class("Order", attributes={Property("n", IntegerType)})
    product = Class("Product", attributes={Property("name", StringType)})
    sold = BinaryAssociation("sold", {Property("orders", order, multiplicity=Multiplicity(0, "*")),
                                      Property("products", product, multiplicity=Multiplicity(0, "*"))})
    line = AssociationClass("Line", {
        Property("qty", IntegerType, default_value="1", min_value=1, max_value=9),
        Property("code", StringType, is_optional=True),
        Property("packed", IntegerType, is_optional=True),
        Property("state", state, default_value="OPEN")}, sold)
    model = DomainModel("Shop", types={state, order, product, line}, associations={sold})
    model.constraints = {
        Constraint("code_form", line, "context Line inv code_form: self.code.matches('[A-Z]+')", "OCL"),
        Constraint("packed_part", line, "context Line inv packed_part: self.packed <= self.qty", "OCL")}
    return model


def test_a_link_obeys_the_rules_and_defaults_of_its_association_class(run_generated_backend):
    seen = run_generated_backend(_order_model(), _SCRIPT)
    for kind, answers in seen["refused"].items():
        assert [status for status, _ in answers] == [422, 422, 422], (kind, answers)
    assert seen["refused"]["range"][2][1].startswith("qty: ")
    assert seen["stored"] == 0
    assert seen["linked"] == [200, 200]
    assert seen["lines"] == [[2, 1, "A", None, "OPEN"], [3, 1, None, None, "OPEN"]]
