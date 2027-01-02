"""What a person does with a generated project: start it, correct a record in the admin, call a method of the class."""

import re

import pytest

from besser.BUML.metamodel.gui import DataBinding, DataList, GUIModel, Module, Screen
from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Generalization, IntegerType, Method, Multiplicity, Parameter, Property,
    StringType,
)
from besser.generators.django import DjangoGenerator

pytest.importorskip("django")

_SIZES = {"description": "", "x_dpi": "", "y_dpi": "", "screen_size": "Small"}


def _shop():
    return DomainModel("Shop", types={Class("Item", attributes={Property("name", StringType)})})


@pytest.mark.parametrize("screen", [None, "empty", "card list"])
def test_the_first_page_leads_to_the_admin(run_site, tmp_path, screen):
    """It was the welcome page of Django, or for a GUI model without a list, or with the card list of the editor, a page
    with only the name of its first screen: these templates make pages for the data sources of a list only."""
    shop = _shop()
    cards = DataList(name="CardList", data_binding=DataBinding(domain_concept=shop.get_class_by_name("Item")))
    home = Screen("Home", view_elements={cards} if screen == "card list" else set(), is_main_page=True, **_SIZES)
    gui = GUIModel("app", package="", versionCode="1", versionName="1", description="", screenCompatibility=False,
                   modules={Module("main", screens={home})}) if screen else None
    assert run_site(shop, """
first = client.get("/")
print(json.dumps([first.status_code, first.headers["Location"], client.get(first.headers["Location"]).status_code]))
""", gui_model=gui) == [302, "/admin/", 200]
    assert not (tmp_path / "site_" / "shop" / "templates").exists()


@pytest.mark.parametrize("containerization", [False, True])
def test_the_readme_says_how_to_start(tmp_path, containerization):
    """The commands were in the documentation of BESSER only, and ``migrate`` alone made no tables."""
    DjangoGenerator(_shop(), project_name="site_", app_name="shop", output_dir=str(tmp_path),
                    containerization=containerization).generate()
    readme = (tmp_path / "site_" / "README.md").read_text(encoding="utf-8")
    assert "shop/models.py" in readme and "{" not in readme
    commands = re.findall(r"^python manage\.py (\w+)", readme, re.MULTILINE)
    assert commands == ([] if containerization else ["makemigrations", "migrate", "createsuperuser", "runserver"])
    compose = tmp_path / "site_" / "docker-compose.yml"
    assert compose.exists() == ("docker compose up" in readme) == containerization
    if containerization:
        required = set(re.findall(r"\$\{(\w+):\?", compose.read_text(encoding="utf-8")))
        assert required and required <= set(re.findall(r"export (\w+)=", readme))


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


def test_a_method_called_from_the_admin_that_writes_records_itself(run_site):
    """The copy that was read before the call was saved after it: an addition in the database was made twice or undone,
    the total of a parent was reset by its own turn, and a deleted record came back."""
    codes = {
        "add": "self.stock = models.F('stock') + 1\n    self.save()",
        "add_unsaved": "self.stock = models.F('stock') + 1",
        "add_by_query": "type(self).objects.filter(pk=self.pk).update(stock=models.F('stock') + 1)",
        "add_to_parent": "if self.parent:\n        self.parent.stock += self.stock\n        self.parent.save()",
        "merge": "type(self).objects.filter(name=self.name).exclude(pk=self.pk).delete()",
        "duplicate": "self.pk = None\n    self.save()"}
    item = Class("Item", attributes={Property("name", StringType), Property("stock", IntegerType)},
                 methods={Method(name, code=f"def {name}(self):\n    {code}") for name, code in codes.items()})
    tree = BinaryAssociation("tree", ends={Property("parent", item, multiplicity=Multiplicity(0, 1)),
                                           Property("children", item, multiplicity=Multiplicity(0, "*"))})
    assert run_site(DomainModel("Shop", types={item}, associations={tree}), """
def act(name, *stocks):
    Item.objects.all().delete()
    for record, stock in stocks:
        parent = Item.objects.filter(name="top").first() if record == "child" else None
        Item.objects.create(name=record, stock=stock, parent=parent)
    said = messages("item/", action=f"item_{name}_action", _selected_action=[item.pk for item in Item.objects.all()])
    return [said[0].split(" on ")[1], sorted(Item.objects.values_list("name", "stock"))]

print(json.dumps([act("add", ("a", 4)), act("add_unsaved", ("a", 4)), act("add_by_query", ("a", 4)),
                  act("add_to_parent", ("top", 0), ("child", 5), ("child", 5)),
                  act("merge", ("a", 1), ("a", 1), ("b", 1)), act("duplicate", ("a", 4))]))
""") == [["1 item(s)", [["a", 5]]], ["1 item(s)", [["a", 5]]], ["1 item(s)", [["a", 5]]],
         ["3 item(s)", [["child", 5], ["child", 5], ["top", 10]]], ["2 item(s)", [["a", 1], ["b", 1]]],
         ["1 item(s)", [["a", 4], ["a", 4]]]]


def test_a_method_changes_nothing_for_somebody_who_may_only_look(run_site):
    """The admin offered every method to a staff account with only the permission to view."""
    item = Class("Item", attributes={Property("name", StringType), Property("stock", IntegerType)},
                 methods={Method("clear", code="def clear(self):\n    self.stock = 0")})
    assert run_site(DomainModel("Shop", types={item}), """
from django.contrib.auth.models import Permission
pen = Item.objects.create(name="pen", stock=4)
seen = []
for allowed in (["view_item"], ["view_item", "change_item"]):
    staff = get_user_model().objects.create_user(f"staff{len(allowed)}", is_staff=True)
    staff.user_permissions.set(Permission.objects.filter(codename__in=allowed))
    client.force_login(staff)
    messages("item/", action="item_clear_action", _selected_action=[pen.pk])
    seen.append([client.get("/admin/shop/item/").status_code, Item.objects.get().stock])
print(json.dumps(seen))
""") == [[200, 4], [200, 0]]


def test_the_checks_of_the_foreign_keys_run_before_a_column_becomes_a_list(run_site):
    """PostgreSQL refuses to change a table with checks that wait: the upgrade of a class with a link stopped there."""
    item = Class("Item", attributes={Property("sizes", IntegerType, multiplicity=Multiplicity(0, "*"))})
    assert run_site(DomainModel("Shop", types={item}), """
from django.db import connection, models as fields
from django.db.migrations.state import ModelState, ProjectState
from shop.models import _ValueToList

class Recorded:
    vendor, alias = "postgresql", connection.alias
    def check_constraints(self):
        steps.append("check")

class Editor:
    connection = Recorded()
    def alter_field(self, *change):
        steps.append("alter")
        editor.alter_field(*change)

steps, before = [], ProjectState()
before.add_model(ModelState("shop", "Old", [("id", fields.AutoField(primary_key=True)), ("sizes", fields.IntegerField())]))
change = _ValueToList("old", "sizes", Item._meta.get_field("sizes").clone())
after = before.clone()
change.state_forwards("shop", after)
with connection.schema_editor() as editor:
    editor.create_model(before.apps.get_model("shop", "Old"))
before.apps.get_model("shop", "Old").objects.create(sizes=5)
with connection.schema_editor() as editor:
    change.database_forwards("shop", Editor(), before, after)
print(json.dumps([steps, after.apps.get_model("shop", "Old").objects.get().sizes]))
""") == [["alter", "check", "alter"], [5]]
