"""The generated ``forms.py`` names a widget only for the types that have one of their own."""

import ast

from besser.BUML.metamodel.gui import DataList, DataSourceElement, GUIModel, Module, Screen
from besser.BUML.metamodel.structural import (
    BooleanType, Class, DateTimeType, DomainModel, Generalization, Property, StringType, TimeDeltaType, TimeType,
)
from besser.generators.django import DjangoGenerator


def test_types_without_a_widget_leave_the_choice_to_django(tmp_path):
    """A listed ``time`` or ``datetime`` attribute, or an inherited ``bool``, was written as
    ``'start': forms.`` with nothing after the dot: ``forms.py`` was a SyntaxError."""
    base = Class("Base", attributes={Property("active", BooleanType), Property("created", DateTimeType)})
    fields = [Property("title", StringType), Property("start", TimeType), Property("length", TimeDeltaType),
              Property("open", BooleanType)]
    slot = Class("Slot", attributes=set(fields))
    model = DomainModel("Agenda", types={base, slot}, generalizations={Generalization(general=base, specific=slot)})
    slots = DataList("Slots", description="", list_sources={DataSourceElement("Source", slot, fields=fields)})
    sizes = {"description": "", "x_dpi": "", "y_dpi": "", "screen_size": "Small"}
    home = Screen("Home", view_elements=set(), is_main_page=True, **sizes)
    gui = GUIModel("app", package="", versionCode="1", versionName="1", description="", screenCompatibility=False,
                   modules={Module("main", screens={home, Screen("SlotScreen", view_elements={slots}, **sizes)})})
    generator = DjangoGenerator(model, project_name="site", app_name="agenda", gui_model=gui, output_dir=str(tmp_path))
    (tmp_path / "site" / "agenda").mkdir(parents=True)
    generator.generate_models()
    generator.generate_forms(generator.one_to_one, generator.many_to_many, generator.fkeys)

    source = (tmp_path / "site" / "agenda" / "forms.py").read_text(encoding="utf-8")
    widgets = next(node.value for node in ast.walk(ast.parse(source))
                   if isinstance(node, ast.Assign) and node.targets[0].id == "widgets")
    assert {key.value: value.func.attr for key, value in zip(widgets.keys, widgets.values)} == {
        "title": "TextInput", "open": "CheckboxInput"}
