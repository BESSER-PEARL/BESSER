"""Each method button posts to a route the generated backend serves.

Every button got ``/<class>/{<class>_id}/methods/<name>/``. A method without ``self`` is served at
``/<class>/methods/<name>/``, so its button posted to ``/product/%7Bproduct_id%7D/methods/...`` and
always showed "Not Found".
"""
import re

import pytest

from besser.BUML.metamodel.gui import Button, ButtonActionType, ButtonType, GUIModel, Module, Screen
from besser.BUML.metamodel.nn import NN, LinearLayer
from besser.BUML.metamodel.structural import (
    AnyType, Class, DomainModel, FloatType, Method, MethodImplementationType, Parameter, Property, StringType,
)
from besser.generators.web_app import WebAppGenerator
from tests.generators.react.conftest import jsx_tag


def _methods():
    network = NN(name="Scorer")
    network.add_layer(LinearLayer(name="l1", actv_func=None, in_features=1, out_features=1))
    return {
        "restock": Method(name="restock", implementation_type=MethodImplementationType.CODE,
                          code="def restock(\n    self,\n):\n    return 1\n"),
        "count_products": Method(name="count_products", implementation_type=MethodImplementationType.CODE,
                                 code="def count_products():\n    return database.query(Product).count()\n"),
        "publish": Method(name="publish"),
        "rename": Method(name="rename", implementation_type=MethodImplementationType.BAL, type=None,
                         code='def rename() -> nothing {\n    this.title = "x";\n}'),
        "score": Method(name="score", parameters=[Parameter(name="height", type=FloatType)], type=AnyType,
                        implementation_type=MethodImplementationType.NEURAL_NETWORK, neural_network=network),
    }


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    methods = _methods()
    product = Class(name="Product", attributes={Property(name="title", type=StringType)},
                    methods=set(methods.values()))
    # is_instance_method and a source table are what the editor stores for every one of them
    buttons = {
        Button(name=name, label=f"Run {name}", description="", buttonType=ButtonType.RaisedButton,
               actionType=ButtonActionType.RunMethod, method_btn=method, is_instance_method=True,
               instance_source="products")
        for name, method in methods.items()
    }
    screen = Screen(name="Home", description="", is_main_page=True, view_elements=buttons)
    gui = GUIModel(name="GUI", package="", versionCode="1", versionName="1.0", description="",
                   modules={Module(name="M", screens={screen})})
    out = tmp_path_factory.mktemp("app")
    WebAppGenerator(model=DomainModel(name="Shop", types={product}), gui_model=gui, output_dir=str(out)).generate()
    page = (out / "frontend" / "src" / "pages" / "Home.tsx").read_text(encoding="utf-8")
    routes = (out / "backend" / "routers" / "product_methods.py").read_text(encoding="utf-8")
    return ({name: jsx_tag(page, "MethodButton", f'label="Run {name}"') for name in methods},
            set(re.findall(r'@router\.post\("([^"]+)"', routes)))


@pytest.mark.parametrize("name, class_level", [
    ("restock", False), ("publish", False), ("rename", False), ("count_products", True), ("score", True),
])
def test_a_button_calls_the_route_of_its_method(app, name, class_level):
    buttons, routes = app
    endpoint = re.search(r'endpoint="([^"]+)"', buttons[name]).group(1)

    assert endpoint in routes
    assert endpoint == ("/product/methods/" if class_level else "/product/{product_id}/methods/") + f"{name}/"
    # A class-level method needs no selected row.
    assert f"isInstanceMethod={{{'false' if class_level else 'true'}}}" in buttons[name]
