"""Runs the generated Django app and answers one JSON request per line (see ``apps/django.py``).

A record is made and changed with a form on all fields, the way the generated pages and the admin do it.
"""

import json
import sys

import django
from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import IntegrityError, connection, models
from django.db.models.deletion import ProtectedError
from django.forms.models import modelform_factory

sys.path.insert(0, sys.argv[1])
settings.configure(INSTALLED_APPS=["django.contrib.contenttypes", "django.contrib.auth", "shop"], USE_TZ=False,
                   DATABASES={"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": ":memory:"}})
django.setup()

from django.apps import apps  # noqa: E402
from django.core.management import call_command  # noqa: E402

call_command("check", stdout=sys.stderr)
call_command("migrate", run_syncdb=True, verbosity=0, stdout=sys.stderr)


class Refused(Exception):
    pass


def class_of(name):
    return apps.get_model("shop", name)


def fetch(record):
    return class_of(record["cls"]).objects.get(pk=record["key"])


def as_record(instance):
    return {"cls": type(instance).__name__, "key": instance.pk}


def saved(cls, values, instance=None):
    values = {name: [one["key"] for one in value] if value and isinstance(value, list) and isinstance(value[0], dict)
              else value["key"] if isinstance(value, dict) else value for name, value in values.items()}
    form_class = modelform_factory(class_of(cls), fields="__all__")
    blank = form_class(instance=instance)
    # What a page sends: each field as it is shown, unless someone changed it.
    data = {name: field.prepare_value(value) for name, field in blank.fields.items()
            if (value := blank.get_initial_for_field(field, name)) is not None}
    form = form_class({**data, **{name: value for name, value in values.items() if value is not None}},
                      instance=instance)
    unknown = [name for name, value in values.items() if name not in form.fields and value not in (None, [])]
    reverse = {field.get_accessor_name() for field in class_of(cls)._meta.get_fields()
               if field.auto_created and not field.concrete}
    if not form.is_valid():
        raise Refused(form.errors.as_text())
    record = form.save()
    for name in unknown:  # the form of the other class has the field of this link
        if name not in reverse:
            raise Refused(f"no field {name}")
        relation = class_of(cls)._meta.get_field(name)
        if isinstance(values[name], list):
            getattr(record, name).set(relation.related_model.objects.filter(pk__in=values[name]))
        else:
            other = relation.related_model.objects.get(pk=values[name])
            setattr(other, relation.field.name, record)
            other.save()
    return record


def make(cls, values):
    return as_record(saved(cls, values))


def change(record, values):
    saved(record["cls"], values, fetch(record))


def get(record, name):
    try:
        value = getattr(fetch(record), name)
    except models.ObjectDoesNotExist:  # a one-to-one end with nothing on the other side
        return None
    if isinstance(value, models.Manager):
        return [as_record(one) for one in value.order_by("pk")]
    return as_record(value) if isinstance(value, models.Model) else value


def delete(record):
    fetch(record).delete()


def exists(record):
    return class_of(record["cls"]).objects.filter(pk=record["key"]).exists()


def all_(cls):
    return [as_record(one) for one in class_of(cls).objects.order_by("pk")]


def offers(cls, name):
    return hasattr(class_of(cls), name)


def call(record, method, arguments):
    return getattr(fetch(record), method)(**arguments)


def shows_publicly(record, name):
    return name in saved_fields(record["cls"])


def saved_fields(cls):
    return modelform_factory(class_of(cls), fields="__all__").base_fields


VERBS = {"make": make, "change": change, "get": get, "delete": delete, "exists": exists, "all": all_,
         "offers": offers, "call": call, "shows_publicly": shows_publicly}
print("ready", flush=True)
for line in sys.stdin:
    verb, arguments = json.loads(line)
    try:
        answer = {"value": VERBS[verb](*arguments)}
    except (Refused, ValidationError, IntegrityError, ProtectedError, TypeError) as error:
        answer = {"refused": f"{type(error).__name__}: {error}"}
    except Exception as error:  # noqa: BLE001 - told to the test, which fails
        answer = {"error": f"{type(error).__name__}: {error}"}
    if connection.needs_rollback:
        connection.set_rollback(False)
    print(json.dumps(answer, default=str), flush=True)
