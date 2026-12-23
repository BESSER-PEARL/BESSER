"""A modelled method that refuses with a ValueError answers 400 with its message in ``detail``.

The method routes turned each exception into a 500, so a business rule (``raise ValueError("balance
must be zero")``) read as a server failure. Left to the app's ValueError handler, it answered 400 but
with "Invalid input data provided" in ``detail``, the only text the generated MethodButton shows.
"""
from besser.BUML.metamodel.structural import Class, DomainModel, FloatType, Method, Property

_SCRIPT = """
account = client.post("/account/", json={"balance": 5}).json()
own, all_ = f"/account/{account['id']}/methods/", "/account/methods/"
print(json.dumps({name: [r.status_code, r.json()["message"], r.json()["detail"]] for name, r in {
    "close": client.post(own + "close/", json={}),
    "crash": client.post(own + "crash/", json={}),
    "audit": client.post(all_ + "audit/", json={}),
}.items()}))
"""


def test_a_value_error_of_a_method_body_is_a_refusal_and_any_other_exception_a_failure(run_generated_backend):
    account = Class("Account", attributes={Property("balance", FloatType)}, methods={
        Method("close", code="def close(self):\n    raise ValueError('balance must be zero')\n"),
        Method("crash", code="def crash(self):\n    raise KeyError('rate')\n"),
        Method("audit", code="def audit(database):\n    raise ValueError('nothing to audit')\n")})
    served = run_generated_backend(DomainModel("Bank", types={account}), _SCRIPT)
    assert served["close"] == [400, "balance must be zero", "balance must be zero"]
    assert served["audit"] == [400, "nothing to audit", "nothing to audit"]
    assert served["crash"][0] == 500
