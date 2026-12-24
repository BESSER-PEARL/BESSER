"""Models whose methods are written in BAL, and calls to them on a generated backend."""
from besser.BUML.metamodel.structural import (
    BooleanType, FloatType, IntegerType, Method, MethodImplementationType, StringType,
)

_BAL_NAMES = {None: "nothing", BooleanType: "bool", FloatType: "float", IntegerType: "int", StringType: "str"}


def add_bal_method(owner, name, returns, body, parameters=()):
    """Give ``owner`` the method ``name`` with this BAL ``body``."""
    signature = ", ".join(f"{parameter.name}: {parameter.type.name}" for parameter in parameters)
    owner.add_method(Method(
        name, parameters=list(parameters), type=returns, implementation_type=MethodImplementationType.BAL,
        code="def %s(%s) -> %s {\n%s\n}" % (name, signature, _BAL_NAMES.get(returns) or returns.name, body)))


def create(client, path, **values):
    """The id of a record made through the API."""
    answer = client.post(f"/{path}/", json=values)
    assert answer.status_code == 200, answer.text
    record = answer.json()
    return record.get(path, record)["id"]


def call(client, path, record_id, method, **params):
    """What the method answers, as text."""
    answer = client.post(f"/{path}/{record_id}/methods/{method}/", json={"params": params})
    assert answer.status_code == 200, answer.text
    return answer.json()["result"]
