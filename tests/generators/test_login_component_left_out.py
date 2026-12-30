"""Generators that cannot show a login component leave it out, and say so."""
import pytest

from besser.BUML.metamodel.gui import GUIModel, Module, Screen, Text
from besser.BUML.metamodel.gui.dashboard import LoginComponent
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.generators.django import DjangoGenerator
from besser.generators.flutter import FlutterGenerator


@pytest.mark.parametrize("generator", ["django", "flutter"])
@pytest.mark.parametrize("login", [True, False])
def test_the_component_is_left_out_and_named(tmp_path, caplog, generator, login):
    if generator == "django":
        pytest.importorskip("django")
    model = DomainModel(name="Shop", types={Class(name="Item", attributes={Property(name="name", type=StringType)})})
    components = {Text(name="hello", content="Hello")} | ({LoginComponent("login", ["google"])} if login else set())
    home = Screen("Home", "Home", components, is_main_page=True)
    gui_model = GUIModel("Shop", "shop", "1", "1", {Module("main", {home})}, "")
    if generator == "django":
        DjangoGenerator(model, project_name="site_", app_name="shop", gui_model=gui_model, output_dir=str(tmp_path)).generate()
    else:
        FlutterGenerator(model, gui_model, home, output_dir=str(tmp_path)).generate()
    assert any(tmp_path.iterdir())
    assert ("leaves out the login component" in caplog.text) is login
