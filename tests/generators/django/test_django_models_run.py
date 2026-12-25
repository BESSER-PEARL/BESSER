"""The generated ``models.py`` is loaded, migrated and used by Django itself."""

import json
import subprocess
import sys

import pytest

from besser.BUML.metamodel.structural import (
    AnyType, BooleanType, Class, DateTimeType, DateType, DomainModel, Enumeration, EnumerationLiteral, FloatType,
    IntegerType, Method, Multiplicity, Parameter, Property, StringType, TimeDeltaType, TimeType,
)
from besser.generators.default_literals import InvalidDefaultValueError
from besser.generators.django import DjangoGenerator

pytest.importorskip("django")

# Loads the generated app with an in-memory database, then runs the test's own lines.
_RUNNER = """
import json, sys
import django
from django.conf import settings
from django.core.management import call_command

settings.configure(INSTALLED_APPS=["django.contrib.contenttypes", "django.contrib.auth", "shop"], USE_TZ=False,
                   DATABASES={"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": ":memory:"}})
django.setup()
call_command("check", stdout=sys.stderr)
call_command("makemigrations", "shop", stdout=sys.stderr)
call_command("migrate", stdout=sys.stderr)
from django.core.exceptions import ValidationError
from django.forms.models import modelform_factory
from shop.models import *

def errors(instance):
    try:
        instance.full_clean()
    except ValidationError as error:
        return error.message_dict
    return {}
"""


def _run(tmp_path, model, code):
    """The JSON ``code`` prints, run with every name of the generated ``models.py``."""
    generator = DjangoGenerator(model, project_name="site", app_name="shop", output_dir=str(tmp_path))
    app = tmp_path / "site" / "shop"
    app.mkdir(parents=True)
    (app / "__init__.py").touch()
    generator.generate_models()
    done = subprocess.run([sys.executable, "-c", _RUNNER + code], cwd=app.parent, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout)


def _model(*attributes, types=()):
    return DomainModel("Shop", types={Class("Item", attributes=set(attributes)), *types})


def test_optional_attributes_can_be_left_out(tmp_path):
    """Every field was generated as required: the admin refused an item without its optional note or date."""
    model = _model(
        Property("title", StringType), Property("note", StringType, is_optional=True),
        Property("due", DateType, multiplicity=Multiplicity(0, 1)), Property("sku", StringType, is_external_id=True))
    result = _run(tmp_path, model, """
form = modelform_factory(Item, fields="__all__")({"title": "t", "sku": "s"})
saved = form.save() if form.is_valid() else None
print(json.dumps([errors(Item(title="t", sku="s2")), sorted(errors(Item())), form.errors, saved and saved.note]))
""")
    assert result == [{}, ["sku", "title"], {}, None]


def test_attribute_defaults_are_the_field_defaults(tmp_path):
    """The defaults of the model were left out: a new item had ``None`` in each of these fields."""
    status = Enumeration("Status", {EnumerationLiteral("OPEN"), EnumerationLiteral("DONE")})
    model = _model(
        Property("title", StringType, default_value='it\'s "new"'), Property("stock", IntegerType, default_value=0),
        Property("price", FloatType, default_value="9.99"), Property("done", BooleanType, default_value="false"),
        Property("status", status, default_value="OPEN"), Property("day", DateType, default_value="2024-01-31"),
        # The field named like the module must not hide it from the default of the next one.
        Property("datetime", DateTimeType, default_value="2024-01-31T08:30"),
        Property("starts", TimeType, default_value="08:30:15"),
        Property("length", TimeDeltaType, default_value="1 day, 2:00:00"),
        Property("empty", IntegerType, default_value="", is_optional=True), types=[status])
    result = _run(tmp_path, model, """
item = Item()
problems = errors(item)
item.save()
item.refresh_from_db()
print(json.dumps([problems, {field.name: str(getattr(item, field.name)) for field in Item._meta.fields}]))
""")
    assert result == [{}, {
        "id": "1", "title": 'it\'s "new"', "stock": "0", "price": "9.99", "done": "False", "status": "OPEN",
        "day": "2024-01-31", "datetime": "2024-01-31 08:30:00", "starts": "08:30:15", "length": "1 day, 2:00:00",
        "empty": "None"}]


@pytest.mark.parametrize("attribute_type, value", [
    (DateType, "31/01/2024"), (TimeType, "noon"), (TimeDeltaType, "a while"), (IntegerType, "__import__('os')")])
def test_a_default_that_is_no_value_of_its_type_is_refused(tmp_path, attribute_type, value):
    with pytest.raises(InvalidDefaultValueError, match="Item.due"):
        _run(tmp_path, _model(Property("due", attribute_type, default_value=value)), "")


def test_an_attribute_with_several_values_has_its_default(tmp_path):
    """The field held one value, so the default was left out."""
    many = Multiplicity(0, "*")
    status = Enumeration("Status", {EnumerationLiteral("OPEN"), EnumerationLiteral("DONE")})
    model = _model(
        Property("scores", IntegerType, multiplicity=many, default_value=[1, 2]),
        Property("sizes", FloatType, multiplicity=many, default_value="1, 2"),
        Property("tags", StringType, multiplicity=many, default_value=["a", "b"]),
        Property("days", DateType, multiplicity=many, default_value=["2024-01-31"]),
        Property("states", status, multiplicity=many, default_value=["OPEN"]),
        Property("stock", IntegerType, default_value=3), types=[status])
    result = _run(tmp_path, model, """
print(json.dumps({field.name: field.get_default() for field in Item._meta.fields if field.name != "id"}, default=str))
""")
    assert result == {"scores": [1, 2], "sizes": [1.0, 2.0], "tags": ["a", "b"], "days": ["2024-01-31"],
                      "states": ["OPEN"], "stock": 3}


def test_an_attribute_may_be_called_list(tmp_path):
    """The default of the other list was the field, not the type."""
    many = Multiplicity(0, "*")
    model = _model(Property("list", StringType, multiplicity=many), Property("tags", StringType, multiplicity=many))
    assert _run(tmp_path, model, """
item = Item()
print(json.dumps([item.list, item.tags]))
""") == [[], []]


def test_every_primitive_type_is_stored(tmp_path):
    """``time``, ``timedelta`` and ``any`` were written as ``name = None``: the table had no column for them."""
    primitives = [StringType, IntegerType, FloatType, BooleanType, DateType, DateTimeType, TimeType, TimeDeltaType,
                  AnyType]
    model = _model(*(Property(f"a_{primitive.name}", primitive) for primitive in primitives))
    result = _run(tmp_path, model, """
print(json.dumps({field.name: type(field).__name__ for field in Item._meta.fields if field.name != "id"}))
""")
    assert result == {
        "a_str": "CharField", "a_int": "IntegerField", "a_float": "FloatField", "a_bool": "BooleanField",
        "a_date": "DateField", "a_datetime": "DateTimeField", "a_time": "TimeField", "a_timedelta": "DurationField",
        "a_any": "JSONField"}


def test_an_attribute_typed_by_a_class_is_refused(tmp_path):
    """It was written as ``address = None`` and lost without a message."""
    address = Class("Address")
    with pytest.raises(ValueError, match="Item.address.*draw an association"):
        _run(tmp_path, _model(Property("address", address), types=[address]), "")


def test_method_signatures_may_use_dates_and_later_classes(tmp_path):
    """The annotations were evaluated while the class was built: ``due_on(self, start: date)`` stopped every
    ``manage.py`` command with NameError, as ``date`` was not imported."""
    author = Class("Author", attributes={Property("name", StringType)})
    book = Class("Book", attributes={Property("title", StringType), Property("date", DateType, is_optional=True)})
    book.methods = {
        Method("due_on", parameters=[Parameter("start", DateType), Parameter("within", TimeDeltaType),
                                     Parameter("day", DateType, default_value="2024-01-31")], type=DateType)}
    author.methods = {Method("best", type=book), Method("co_author", parameters=[Parameter("other", author)])}
    result = _run(tmp_path, DomainModel("Shop", types={author, book}), """
from typing import get_type_hints
import datetime
hints = get_type_hints(Book.due_on)
print(json.dumps([hints["start"] is datetime.date, hints["within"] is datetime.timedelta,
                  get_type_hints(Author.best)["return"] is Book]))
""")
    assert result == [True, True, True]
