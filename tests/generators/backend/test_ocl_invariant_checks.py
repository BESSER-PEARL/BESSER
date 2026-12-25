"""OCL invariants that navigate associations, enforced by the generated backend.

The Pydantic schemas cannot check a rule that needs other rows, so the backend
used to leave a TODO for such a rule and nothing enforced it. The rules here
come from the CaseLens model (a classification request, its labels, and one
result per label), where both were shipped as TODOs:

    context Result inv LabelBelongsToRequest:
        self.request->isEmpty() or self.request.labels->includes(self.label)
    context Request inv OneResultPerLabel:
        self.results->isUnique(label)
"""
import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, Constraint, DomainModel, Generalization, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.backend.ocl_invariants import collect_invariants

LABEL_BELONGS = ("context Result inv LabelBelongsToRequest: "
                 "self.request->isEmpty() or self.request.labels->includes(self.label)")
ONE_PER_LABEL = "context Request inv OneResultPerLabel: self.results->isUnique(label)"


def _caselens_model(*extra: tuple) -> DomainModel:
    request = Class(name="Request", attributes={Property(name="number", type=IntegerType)})
    label = Class(name="Label", attributes={Property(name="name", type=StringType)})
    result = Class(name="Result", attributes={Property(name="score", type=IntegerType)})
    associations = {
        BinaryAssociation(name="Labelling", ends={
            Property(name="labels", type=label, multiplicity=Multiplicity(0, "*")),
            Property(name="requests", type=request, multiplicity=Multiplicity(0, "*")),
        }),
        BinaryAssociation(name="Outcome", ends={
            Property(name="request", type=request, multiplicity=Multiplicity(0, 1)),
            Property(name="results", type=result, multiplicity=Multiplicity(0, "*")),
        }),
        BinaryAssociation(name="Labelled", ends={
            Property(name="label", type=label, multiplicity=Multiplicity(1, 1)),
            Property(name="label_results", type=result, multiplicity=Multiplicity(0, "*")),
        }),
    }
    classes = {c.name: c for c in (request, label, result)}
    constraints = {
        Constraint(name=text.split(" inv ")[1].split(":")[0], context=classes[text.split()[1]],
                   expression=text, language="OCL")
        for text in (LABEL_BELONGS, ONE_PER_LABEL) + extra
    }
    return DomainModel(name="CaseLens", types=set(classes.values()), associations=associations,
                       constraints=constraints)


def _order_model(rule: str, orders_per_item=1) -> DomainModel:
    """An order whose items each need an order: no item can exist before the first order."""
    order = Class(name="Order", attributes={Property(name="code", type=StringType)})
    item = Class(name="Item", attributes={Property(name="qty", type=IntegerType)})
    BinaryAssociation(name="Lines", ends={
        Property(name="order", type=order, multiplicity=Multiplicity(1, orders_per_item)),
        Property(name="items", type=item, multiplicity=Multiplicity(0, "*")),
    })
    context = {"Order": order, "Item": item}[rule.split()[1]]
    constraint = Constraint(name="Rule", context=context, expression=rule, language="OCL")
    return DomainModel(name="Shop", types={order, item}, associations=set(order.associations),
                       constraints={constraint})


def _translated(model) -> dict:
    return {inv["name"]: inv["python"] for inv in collect_invariants(model)}


def test_the_caselens_rules_are_translated():
    assert set(_translated(_caselens_model())) == {"LabelBelongsToRequest", "OneResultPerLabel"}


@pytest.mark.parametrize("rule", [
    # A minimum on records that need the order first: no order could ever be created.
    "context Order inv Rule: self.items->notEmpty()",
    "context Order inv Rule: self.items->size() >= 1",
    "context Order inv Rule: not self.items->isEmpty()",
    "context Order inv Rule: self.items->isEmpty() = false",
    "context Order inv Rule: self.items->isEmpty() implies self.code = 'draft'",
    # Outside the translated subset.
    "context Order inv Rule: Order.allInstances()->size() < 100",
    # The same minimum, written with an iterator.
    "context Order inv Rule: self.items->exists(i | i.qty > 0)",
    "context Order inv Rule: self.items->collect(qty)->sum() > 100",
])
def test_a_rule_outside_the_subset_is_left_to_the_todo(rule):
    assert _translated(_order_model(rule)) == {}


def test_a_minimum_on_items_that_need_one_of_several_orders_is_left_to_the_todo():
    """Review of #877: each item needs at least one order, so the first order could never be created."""
    assert _translated(_order_model("context Order inv Rule: self.items->size() >= 1", orders_per_item="*")) == {}


def test_the_size_of_a_string_is_its_length():
    """Review of #877: ``size()`` of a string was checked as a collection of one."""
    python = _translated(_order_model("context Item inv Rule: self.order.code.size() = 3"))["Rule"]
    assert python == "(len(_val(_nav(_nav(obj, 'order'), 'code'))) == 3)"


def test_uniqueness_by_an_end_with_several_records_is_left_to_the_todo():
    """Review of #877: a key with several values per record has no single value to compare."""
    model = _caselens_model("context Label inv ByLabels: self.requests->isUnique(labels)")
    assert "ByLabels" not in _translated(model)


@pytest.mark.parametrize("rule", [
    "self.items->isUnique(qty)", "self.items->forAll(i | i.qty > 0)", "self.items->collect(qty)->sum() < 100",
    "self.items->size() <= 10",
])
def test_a_rule_that_holds_on_empty_parts_is_translated(rule):
    assert set(_translated(_order_model(f"context Order inv Rule: {rule}"))) == {"Rule"}


def test_the_schema_no_longer_hands_the_rules_over_as_todos(tmp_path):
    from besser.generators.backend import BackendGenerator
    BackendGenerator(model=_caselens_model(), output_dir=str(tmp_path)).generate()
    schemas = (tmp_path / "pydantic_classes.py").read_text(encoding="utf-8")
    assert "TODO: OCL constraint" not in schemas
    assert "OCL constraint 'OneResultPerLabel' is enforced when a change is committed (database.py)" in schemas


CLIENT = """
    def create(path, body):
        response = client.post(path, json=body)
        return response.status_code, response.json()

    a = create("/label/", {"name": "a"})[1]["label"]["id"]
    b = create("/label/", {"name": "b"})[1]["label"]["id"]
    c = create("/label/", {"name": "c"})[1]["label"]["id"]
    request = create("/request/", {"number": 1, "labels": [a, b]})[1]["request"]["id"]
    results = {
        "inside": create("/result/", {"score": 1, "request": request, "label": a}),
        "outside": create("/result/", {"score": 1, "request": request, "label": c}),
        "second_for_label": create("/result/", {"score": 1, "request": request, "label": a}),
        "no_request": create("/result/", {"score": 1, "label": c}),
    }
    # Removing label a from the request would leave its result outside the request.
    shrink = client.put(f"/request/{request}/", json={"number": 1, "labels": [b]})
    after_shrink = client.get(f"/request/{request}/").json()["label_ids"]
    keep =client.put(f"/request/{request}/", json={"number": 2, "labels": [a, b, c]})
    print(json.dumps({
        "status": {name: status for name, (status, _) in results.items()},
        "detail": {name: body.get("detail") for name, (_, body) in results.items()},
        "shrink": [shrink.status_code, shrink.json().get("detail")],
        "keep": keep.status_code,
        "results": len(client.get("/result/").json()),
        "labels_after_shrink": sorted(after_shrink),
        "labels": [a, b],
    }))
"""


@pytest.fixture(scope="module")
def outcome(tmp_path_factory):
    import json
    import subprocess
    import sys
    import textwrap
    from besser.generators.backend import BackendGenerator
    from tests.generators.backend.conftest import _PREAMBLE

    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    out = tmp_path_factory.mktemp("ocl_invariants")
    BackendGenerator(model=_caselens_model(), output_dir=str(out)).generate()
    run = subprocess.run([sys.executable, "-c", _PREAMBLE + textwrap.dedent(CLIENT)], cwd=str(out),
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout.strip().splitlines()[-1])


def test_a_result_for_a_label_of_its_request_is_created(outcome):
    assert outcome["status"]["inside"] == 200
    assert outcome["status"]["no_request"] == 200


def test_a_result_for_a_label_outside_its_request_is_refused(outcome):
    assert outcome["status"]["outside"] == 422
    assert "LabelBelongsToRequest" in outcome["detail"]["outside"]


def test_a_second_result_for_the_same_label_is_refused(outcome):
    assert outcome["status"]["second_for_label"] == 422
    assert "OneResultPerLabel" in outcome["detail"]["second_for_label"]


def test_a_change_on_the_other_side_is_checked_too(outcome):
    assert outcome["shrink"][0] == 422
    assert "LabelBelongsToRequest" in outcome["shrink"][1]
    assert outcome["keep"] == 200


def test_a_refused_change_leaves_nothing_behind(outcome):
    assert outcome["results"] == 2
    assert outcome["labels_after_shrink"] == sorted(outcome["labels"])


COST_CLIENT = """
    from sqlalchemy import event
    import database

    statements = {"n": 0}
    event.listen(database.SessionLocal.kw["bind"], "before_cursor_execute",
                 lambda *args: statements.__setitem__("n", statements["n"] + 1))

    def count(call):
        statements["n"] = 0
        status = call().status_code
        return status, statements["n"]

    a = client.post("/label/", json={"name": "a"}).json()["label"]["id"]
    sizes = {}
    for total in (3, 30):
        while len(client.get("/request/").json()) < total:
            n = len(client.get("/request/").json()) + 1
            request = client.post("/request/", json={"number": n, "labels": [a]}).json()["request"]["id"]
            client.post("/result/", json={"score": 1, "request": request, "label": a})
        sizes[total] = {
            "rename": count(lambda: client.put(f"/label/{a}/", json={"name": f"a{total}"})),
            "create": count(lambda: client.post("/result/", json={"score": 1, "label": a})),
        }
    print(json.dumps(sizes))
"""


def test_the_check_costs_the_same_however_many_records_are_linked(tmp_path):
    """Review of #877: renaming a label linked to 400 requests ran 808 statements, one per record and link.

    The extra rule compares with the number of a request a result may not have: with none, the rule
    does not apply (``not`` must not turn the undefined comparison into a refusal).
    """
    import json
    import subprocess
    import sys
    import textwrap
    from besser.generators.backend import BackendGenerator
    from tests.generators.backend.conftest import _PREAMBLE

    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    model = _caselens_model("context Result inv WithinNumber: not (self.score > self.request.number)")
    BackendGenerator(model=model, output_dir=str(tmp_path)).generate()
    run = subprocess.run([sys.executable, "-c", _PREAMBLE + textwrap.dedent(COST_CLIENT)], cwd=str(tmp_path),
                         capture_output=True, text=True, timeout=180)
    assert run.returncode == 0, run.stderr
    sizes = json.loads(run.stdout.strip().splitlines()[-1])
    assert sizes["3"]["rename"][0] == sizes["30"]["rename"][0] == 200
    assert sizes["3"]["create"][0] == sizes["30"]["create"][0] == 200
    assert sizes["30"]["rename"][1] == sizes["3"]["rename"][1]
    assert sizes["30"]["create"][1] == sizes["3"]["create"][1]


def test_pydantic_schemas_on_their_own_keep_the_todo(tmp_path):
    """Review of #877: without the backend's database.py nothing checks the rule, whatever ``backend`` says."""
    from besser.generators.pydantic_classes import PydanticGenerator
    PydanticGenerator(model=_caselens_model(), backend=True, output_dir=str(tmp_path)).generate()
    schemas = (tmp_path / "pydantic_classes.py").read_text(encoding="utf-8")
    assert "TODO: OCL constraint 'OneResultPerLabel'" in schemas


UNIQUE_CLIENT = """
    statuses = [client.post("/customer/", json=body).status_code for body in (
        {"login": "ann", "nickname": "a"},
        {"login": "bob", "nickname": "a"},
        {"login": "ann", "nickname": "b"},
    )]
    print(json.dumps({"statuses": statuses, "count": len(client.get("/customer/").json())}))
"""


def test_a_unique_invariant_refuses_a_duplicate_value_with_409(run_generated_backend, tmp_path):
    customer = Class(name="Customer", attributes={Property(name="login", type=StringType),
                                                  Property(name="nickname", type=StringType)})
    model = DomainModel(name="Shop", types={customer}, constraints={Constraint(
        name="uniqueLogin", context=customer, language="OCL",
        expression="context Customer inv uniqueLogin: Customer.allInstances()->isUnique(login)")})

    outcome = run_generated_backend(model, UNIQUE_CLIENT)
    assert outcome == {"statuses": [200, 200, 409], "count": 2}
    schemas = (tmp_path / "pydantic_classes.py").read_text(encoding="utf-8")
    assert "TODO: OCL constraint" not in schemas
    assert "OCL constraint 'uniqueLogin' is enforced by a unique column (sql_alchemy.py)" in schemas


NEGATIVE_CLIENT = """
    def order(code):
        return client.post("/order/", json={"code": code}).json()["order"]["id"]

    responses = [client.post("/item/", json={"qty": qty, "order": order(code)})
                 for qty, code in ((-4, "a"), (-5, "b"), (3, "draft"))]
    print(json.dumps([[r.status_code, "inv Rule" in r.text] for r in responses]))
"""


def test_a_negative_number_in_a_rule_checked_at_commit_is_enforced(run_generated_backend):
    """The check for unexpected nodes refused the minus sign, so no backend was generated at all."""
    rule = "context Item inv Rule: self.qty > -5 and self.order.code <> 'draft'"

    outcome = run_generated_backend(_order_model(rule), NEGATIVE_CLIENT)
    assert outcome == [[200, False], [422, True], [422, True]]


@pytest.mark.parametrize("body, python", [
    ("self.labels->notEmpty() implies self.number > -1.5", "-1.5)"),
    ("self.labels->size() > -1", "-1)"),
])
def test_a_negative_number_is_translated(body, python):
    """As above, for a real number and for the size of a collection."""
    translated = _translated(_caselens_model(f"context Request inv Negative: {body}"))
    assert python in translated["Negative"]


def _family_model(rule: str) -> DomainModel:
    """A child with one parent; both have an age, only the parent a quota."""
    parent = Class(name="Parent", attributes={Property(name="age", type=IntegerType),
                                              Property(name="quota", type=IntegerType)})
    child = Class(name="Child", attributes={Property(name="age", type=IntegerType)})
    family = BinaryAssociation(name="Family", ends={
        Property(name="parent", type=parent, multiplicity=Multiplicity(1, 1)),
        Property(name="children", type=child, multiplicity=Multiplicity(0, "*")),
    })
    constraint = Constraint(name="Rule", context=child, expression=f"context Child inv Rule: {rule}", language="OCL")
    return DomainModel(name="Family", types={parent, child}, associations={family}, constraints={constraint})


@pytest.mark.parametrize("rule", [
    "self.parent.age >= 18",
    "18 <= self.parent.age",
    "self.parent.quota >= 18",
    "self.parent.age >= 18 and self.parent.age < 90",
    "self.parent.age >= 18 and self.age < 90",
])
def test_a_rule_on_an_attribute_of_a_related_record_is_checked_on_that_record(rule, run_generated_backend):
    """``self.parent.age >= 18`` became a validator of the child's own age: a child of 5 was refused and a
    parent of 3 accepted. With an attribute only the parent has, main_api did not import; with two
    comparisons the validator read ``.age`` of the parent's id and every POST answered 500."""
    seen = run_generated_backend(_family_model(rule), """
        adult = client.post("/parent/", json={"age": 40, "quota": 40}).json()["parent"]["id"]
        minor = client.post("/parent/", json={"age": 3, "quota": 3}).json()["parent"]["id"]
        print(json.dumps([client.post("/child/", json={"age": age, "parent": parent}).status_code
                          for age, parent in ((5, adult), (20, minor))]))
    """)
    assert seen == [200, 422]


def test_a_computation_on_a_related_record_is_checked_on_that_record(run_generated_backend):
    """``self.parent.age + 1 > 5`` was a validator of ``parent`` reading ``.age`` of an id: POST answered 500."""
    seen = run_generated_backend(_family_model("self.parent.age + 1 > 5"), """
        parents = [client.post("/parent/", json={"age": age, "quota": 1}).json()["parent"]["id"] for age in (40, 4)]
        print(json.dumps([client.post("/child/", json={"age": 5, "parent": parent}).status_code
                          for parent in parents]))
    """)
    assert seen == [200, 422]


def _team_model(context, rule):
    """People, some of them employees, in teams: a many-to-many association and a subclass."""
    person = Class("Person", {Property("name", StringType), Property("age", IntegerType)})
    employee, team = Class("Employee", {Property("salary", IntegerType)}), Class("Team", {Property("name", StringType)})
    many = Multiplicity(0, "*")
    classes = {cls.name: cls for cls in (person, employee, team)}
    return DomainModel(
        "Org", types=set(classes.values()), generalizations={Generalization(person, employee)},
        associations={BinaryAssociation("member_of", {Property("teams", team, multiplicity=many),
                                                      Property("members", person, multiplicity=many)})},
        constraints={Constraint("Rule", classes[context], f"context {context} inv Rule: {rule}", "OCL")})


@pytest.mark.parametrize("rule", [
    "self.members->collect(m | m.age)->first() * 2 > 60",
    "(if self.members->isEmpty() then null else self.members.age->max() endif) * 2 > 60",
    "(if self.members->isEmpty() then null else self.members.age->max() * 2 endif) > 60",
])
def test_an_operation_on_an_element_that_is_not_there_leaves_the_rule_undefined(rule, run_generated_backend):
    answers = run_generated_backend(_team_model("Team", rule), """
young, old = (client.post("/person/", json={"name": "P", "age": age}).json()["person"]["id"] for age in (20, 40))
print(json.dumps([client.post("/team/", json={"name": "T", "members": members}).status_code
                  for members in ([], [old], [young])]))
""")
    assert answers == [200, 200, 422]


def test_a_link_taken_away_from_the_other_side_is_checked(run_generated_backend):
    model = _team_model("Team", "self.members->exists(m | m.age > 30) or self.members->isEmpty()")
    answers = run_generated_backend(model, """
young, old = (client.post("/person/", json={"name": "P", "age": age}).json()["person"]["id"] for age in (20, 40))
team = client.post("/team/", json={"name": "T", "members": [young, old]}).json()["team"]["id"]
answers = [client.put(f"/person/{old}/", json={"name": "P", "age": 40, "teams": []}),
           client.delete(f"/person/{old}/teams/{team}/"),
           client.put(f"/person/{young}/", json={"name": "P", "age": 20, "teams": []}),
           client.put(f"/person/{old}/", json={"name": "P", "age": 40, "teams": []})]
print(json.dumps([answer.status_code for answer in answers]))
""")
    assert answers == [422, 422, 200, 200]


def test_a_rule_of_a_subclass_holds_for_a_change_through_its_parent(run_generated_backend):
    answers = run_generated_backend(_team_model("Employee", "self.age >= 18 and self.salary >= 0"), """
employee = client.post("/employee/", json={"name": "E", "age": 30, "salary": 1}).json()["employee"]["id"]
answers = [client.put(f"/person/{employee}/", json={"name": "E", "age": 17}),
           client.put(f"/person/{employee}/", json={"name": "E", "age": 19}),
           client.post("/employee/", json={"name": "F", "age": 17, "salary": 1}),
           client.post("/person/", json={"name": "G", "age": 17})]
print(json.dumps([answer.status_code for answer in answers]))
""")
    assert answers == [422, 200, 422, 200]
