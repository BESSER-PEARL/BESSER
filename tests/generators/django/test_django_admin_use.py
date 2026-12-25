"""What a person does with a generated project: start it, correct a record in the admin, call a method of the class."""

import pytest

from besser.BUML.metamodel.gui import GUIModel, Module, Screen
from besser.BUML.metamodel.structural import (
    Class, DomainModel, Generalization, IntegerType, Method, Parameter, Property, StringType,
)
from besser.generators.django import DjangoGenerator

pytest.importorskip("django")

_SIZES = {"description": "", "x_dpi": "", "y_dpi": "", "screen_size": "Small"}


def _shop():
    return DomainModel("Shop", types={Class("Item", attributes={Property("name", StringType)})})


def test_screens_without_a_list_get_no_pages(tmp_path):
    """The one page of the project had the name of the first screen and nothing else."""
    home = Screen("Home", view_elements=set(), is_main_page=True, **_SIZES)
    gui = GUIModel("app", package="", versionCode="1", versionName="1", description="", screenCompatibility=False,
                   modules={Module("main", screens={home})})
    DjangoGenerator(_shop(), project_name="site_", app_name="shop", output_dir=str(tmp_path), gui_model=gui).generate()
    assert not (tmp_path / "site_" / "shop" / "templates").exists()


def test_the_key_of_a_record_cannot_be_changed(run_site):
    """Another ISBN was accepted, and saved a second book beside the first."""
    book = Class("Book", attributes={Property("isbn", StringType, is_id=True), Property("title", StringType)})
    comic = Class("Comic", attributes={Property("artist", StringType)})
    model = DomainModel("Shop", types={book, comic}, generalizations={Generalization(general=book, specific=comic)})
    assert run_site(model, """
added = [post("book/add/", isbn="1", title="Dun"), post("comic/add/", isbn="2", title="Maus", artist="A")]
changed = [post("book/1/change/", isbn="9", title="Dune"), post("comic/2/change/", isbn="9", title="Maus", artist="B")]
print(json.dumps([added, changed, sorted(Book.objects.values_list("isbn", "title")), Comic.objects.get().artist]))
""") == [[302, 302], [302, 302], [["1", "Dune"], ["2", "Maus"]], "B"]


def test_a_method_called_from_the_admin(run_site):
    """What it changed was lost under the message "Successfully executed", and what it returned was not shown. A method
    with a required parameter was offered, and could only fail."""
    size = Parameter("size", IntegerType)
    item = Class("Item", attributes={Property("name", StringType), Property("stock", IntegerType)}, methods={
        Method("clear", code="def clear(self):\n    self.stock = 0"),
        Method("total", code="def total(self):\n    return self.stock * 2"),
        Method("retire", code="def retire(self):\n    self.delete()"),
        Method("refuse", code="def refuse(self):\n    self.stock = 7\n    self.save()\n    raise ValueError('no')"),
        Method("add_stock", parameters=[size], code="def add_stock(self, size):\n    self.stock += size"),
        Method("grow", parameters=[Parameter("by", IntegerType, default_value=1)],
               code="def grow(self, by=1):\n    self.stock += by")})
    model = DomainModel("Shop", types={item})
    assert run_site(model, """
from django.contrib import admin
def act(name, *items):
    said = messages("item/", action=f"item_{name}_action", _selected_action=[item.pk for item in items])
    return [said, sorted(Item.objects.values_list("name", "stock"))]

pen, cup = (Item.objects.create(name=name, stock=4) for name in ("pen", "cup"))
seen = [act("grow", pen), act("clear", cup), act("refuse", pen), act("retire", pen)]
print(json.dumps([act("total", cup)[0], seen,
                  sorted(action.__name__ for action in admin.site._registry[Item].actions)]))
""") == [["Successfully executed total() on 1 item(s). cup: 0"], [
        [["Successfully executed grow() on 1 item(s)"], [["cup", 4], ["pen", 5]]],
        [["Successfully executed clear() on 1 item(s)"], [["cup", 0], ["pen", 5]]],
        [["Error executing refuse on pen: no"], [["cup", 0], ["pen", 5]]],
        [["Successfully executed retire() on 1 item(s)"], [["cup", 0]]]],
        [f"item_{name}_action" for name in ("clear", "grow", "refuse", "retire", "total")]]
