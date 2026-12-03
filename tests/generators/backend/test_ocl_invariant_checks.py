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
    BinaryAssociation, Class, Constraint, DomainModel, IntegerType, Multiplicity, Property, StringType,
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


def _order_model(rule: str) -> DomainModel:
    """An order whose items each need their order: an item cannot exist before it."""
    order = Class(name="Order", attributes={Property(name="code", type=StringType)})
    item = Class(name="Item", attributes={Property(name="qty", type=IntegerType)})
    BinaryAssociation(name="Lines", ends={
        Property(name="order", type=order, multiplicity=Multiplicity(1, 1)),
        Property(name="items", type=item, multiplicity=Multiplicity(0, "*")),
    })
    constraint = Constraint(name="Rule", context=order, expression=rule, language="OCL")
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
    "context Order inv Rule: self.items->forAll(i | i.qty > 0)",
    "context Order inv Rule: self.items->collect(qty)->sum() < 100",
])
def test_a_rule_outside_the_subset_is_left_to_the_todo(rule):
    assert _translated(_order_model(rule)) == {}


def test_a_rule_that_holds_on_empty_parts_is_translated():
    assert set(_translated(_order_model("context Order inv Rule: self.items->isUnique(qty)"))) == {"Rule"}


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
