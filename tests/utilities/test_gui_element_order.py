"""The elements of a screen written in Python come out as they were written.

Without a ``display_order`` they were sorted by name (the title under the button), and the fields of a
form in the order of a set. An element that has a ``display_order`` keeps it.
"""
import tempfile

import pytest

from besser.BUML.metamodel.gui import Form, GUIModel, InputField, InputFieldType, Module, Screen, Text
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.generators.react.react import ReactGenerator
from besser.utilities.buml_code_builder.gui_model_builder import gui_model_to_code
from besser.utilities.gui_forms import elements_in_order, form_inputs
from besser.utilities.utils import display_order_key, sort_screens
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json import gui_diagram_converter

WRITTEN = ["Welcome", "Intro", "BookTable", "AddButton"]
FIELDS = ["zip", "street", "city", "mail"]


def _texts(orders=None):
    return [Text(name=name, content=f"text of {name}", **({"display_order": orders[i]} if orders else {}))
            for i, name in enumerate(WRITTEN)]


def _fields():
    return [InputField(name=name, description=name, field_type=InputFieldType.Text) for name in FIELDS]


def _gui(screen):
    return GUIModel("App", package="p", versionCode="1", versionName="1", description="d",
                    modules={Module("Main", {screen})})


def test_elements_without_a_display_order_keep_the_order_they_were_written_in():
    assert [text.name for text in sorted(set(_texts()), key=display_order_key)] == WRITTEN


def test_a_display_order_still_decides():
    texts = _texts(orders=[3, 2, 1, 0])
    assert [text.name for text in sorted(set(texts), key=display_order_key)] == WRITTEN[::-1]
    late = Text(name="Aaa", content="no order: after those that have one")
    assert [text.name for text in sorted({late, *texts}, key=display_order_key)] == [*WRITTEN[::-1], "Aaa"]


def test_the_generated_page_shows_the_elements_as_written():
    screen = Screen("Home", "home", set(_texts()), is_main_page=True)
    domain = DomainModel("Library", types={Class("Book", {Property("title", StringType)})})
    generator = ReactGenerator(domain, _gui(screen), output_dir=tempfile.mkdtemp(prefix="besser_test_"))
    [page] = generator._serialize_gui_model()[0]["pages"]
    assert [component["name"] for component in page["components"]] == [f"text of {name}" for name in WRITTEN]


def test_the_python_export_and_the_editor_import_keep_the_order(tmp_path):
    screen = Screen("Home", "home", set(_texts()), is_main_page=True)
    assert [element.name for element in gui_diagram_converter._sorted_elements(screen.view_elements)] == WRITTEN
    gui_model_to_code(_gui(screen), str(tmp_path / "gui.py"))
    code = (tmp_path / "gui.py").read_text(encoding="utf-8")
    assert sorted(WRITTEN, key=lambda name: code.index(f'content="text of {name}"')) == WRITTEN


@pytest.mark.parametrize("in_content", [False, True], ids=["inputFields only", "inputs also its content"])
def test_the_fields_of_a_form_keep_the_order_they_were_written_in(in_content):
    fields = _fields()
    form = Form(name="address", description="", inputFields=set(fields))
    if in_content:
        form.view_elements = set(fields)
        assert [field.name for field in elements_in_order(form.view_elements)] == FIELDS
    assert [field.name for field in form_inputs(form)] == FIELDS


def test_the_main_page_stays_first_when_it_is_written_second():
    other = Screen("Alpha", "", set())
    main = Screen("Zmain", "", set(), is_main_page=True)
    assert [screen.name for screen in sort_screens({other, main})] == ["Zmain", "Alpha"]


def test_a_module_has_a_creation_time_and_its_visibility():
    module = Module("Main", set(), visibility="private")
    assert module.visibility == "private" and display_order_key(module)[2] == module.timestamp
    assert module.timestamp != "private"
