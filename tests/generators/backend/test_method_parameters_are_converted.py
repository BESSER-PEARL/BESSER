"""A number or a yes/no parameter of a method arrives as that type, as a field of a create request does.

The route passed on whatever JSON held: ``"3"`` for an ``int`` answered 500 (or "33" for ``n * 2``), and the
text ``"false"`` counted as true.
"""
import pytest

from besser.BUML.metamodel.structural import (
    BooleanType, Class, DomainModel, FloatType, IntegerType, Method, MethodImplementationType, Parameter, Property,
    StringType,
)
from besser.generators.backend import BackendGenerator
from tests.generators.backend.bal_app import call, create
from tests.generators.backend.generated_app import booted

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

METHODS = {
    "double": (Parameter(name="n", type=IntegerType), "def double(self, n):\n    return n * 2\n"),
    "raise_by": (Parameter(name="rate", type=FloatType), "def raise_by(self, rate):\n    return rate + 0.5\n"),
    "switch": (Parameter(name="on", type=BooleanType), "def switch(self, on):\n    return 'on' if on else 'off'\n"),
    "label": (Parameter(name="text", type=StringType), "def label(self, text):\n    return f'<{text}>'\n"),
    "step": (Parameter(name="n", type=IntegerType, default_value=4), "def step(self, n):\n    return n + 1\n"),
    # A parameter named like the type the route converts to.
    "after": (Parameter(name="int", type=IntegerType), "def after(self, int):\n    return int + 1\n"),
    "add_one": (Parameter(name="float", type=FloatType), "def add_one(self, float):\n    return float + 1\n"),
    "answer": (Parameter(name="bool", type=BooleanType),
               "def answer(self, bool):\n    return 'yes' if bool else 'no'\n"),
}


@pytest.fixture(scope="module")
def desk(tmp_path_factory):
    folder = tmp_path_factory.mktemp("desk")
    ticket = Class(name="Ticket", attributes={Property(name="title", type=StringType)})
    for name, (parameter, code) in METHODS.items():
        ticket.add_method(Method(name, parameters=[parameter], code=code,
                                 implementation_type=MethodImplementationType.CODE))
    # The name of a type on a text, beside a number that is converted to that type.
    ticket.add_method(Method("tag", parameters=[Parameter(name="int", type=StringType),
                                                Parameter(name="n", type=IntegerType)],
                             code="def tag(self, int, n):\n    return f'{int}{n + 1}'\n",
                             implementation_type=MethodImplementationType.CODE))
    BackendGenerator(DomainModel(name="Desk", types={ticket}), output_dir=str(folder), tests=True).generate()
    return folder


@pytest.mark.parametrize("method, params, result", [
    ("double", {"n": "3"}, "6"), ("double", {"n": 3}, "6"), ("raise_by", {"rate": "1.5"}, "2.0"),
    ("switch", {"on": "false"}, "off"), ("switch", {"on": True}, "on"), ("label", {"text": "a"}, "<a>"),
    ("step", {}, "5"), ("step", {"n": "1"}, "2"),
    ("after", {"int": "2"}, "3"), ("add_one", {"float": 2.5}, "3.5"), ("answer", {"bool": "false"}, "no"),
    ("tag", {"int": "a", "n": "1"}, "a2"),
])
def test_a_value_is_converted_to_the_type_of_its_parameter(desk, method, params, result):
    with booted(desk) as (client, _):
        ticket = create(client, "ticket", title="Printer")
        assert call(client, "ticket", ticket, method, **params) == result


@pytest.mark.parametrize("method, params, name", [
    ("double", {"n": "three"}, "n"), ("double", {"n": 3.5}, "n"), ("raise_by", {"rate": "fast"}, "rate"),
    ("switch", {"on": "maybe"}, "on"), ("add_one", {"float": "fast"}, "float"),
])
def test_a_value_of_another_type_is_refused_with_the_name_of_the_parameter(desk, method, params, name):
    with booted(desk) as (client, _):
        ticket = create(client, "ticket", title="Printer")
        answer = client.post(f"/ticket/{ticket}/methods/{method}/", json={"params": params})
    assert answer.status_code == 422 and answer.json()["detail"].startswith(f"{name} must be "), answer.text
