"""What a person does in the admin of a generated project: correct a record, call a method of the class."""

from besser.BUML.metamodel.structural import (
    Class, DomainModel, IntegerType, Method, Parameter, Property, StringType,
)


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
