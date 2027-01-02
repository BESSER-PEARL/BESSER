"""The generated project of a small club: its admin, a field named like a keyword, and how it starts on a server."""

import importlib.util
import json
import os
import re
import subprocess
import sys

import pytest

from besser.BUML.metamodel.gui import DataList, DataSourceElement, GUIModel, Module, Screen
from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, BooleanType, Class, Constraint, DateType, DomainModel, Enumeration,
    EnumerationLiteral, Generalization, IntegerType, Method, Multiplicity, Property, StringType, TimeType,
)
from besser.generators.django import DjangoGenerator
from besser.utilities.subprocess_env import safe_subprocess_env

pytest.importorskip("django")

# The settings of the project without the two packages the test environment does not have, on a database in memory.
_SETTINGS = """
from clubsite.settings import *
INSTALLED_APPS = [app for app in INSTALLED_APPS if app != "jazzmin"]
MIDDLEWARE = [name for name in MIDDLEWARE if not name.startswith("whitenoise")]
DATABASES = {"default": {"ENGINE": "django.db.backends.sqlite3", "NAME": ":memory:"}}
"""
_SHELL = """
import json, sys
import django
from django.conf import settings
from django.core.management import call_command
django.setup()
settings.MIGRATION_MODULES = {"club": None}
call_command("migrate", run_syncdb=True, verbosity=0)
import datetime
from django.contrib import admin
from django.contrib.auth.models import User
from django.test import Client
from django.test.utils import setup_test_environment
from club.models import *
setup_test_environment()

def new(model, **values):
    return model.objects.create(**values)

day = datetime.date(2026, 12, 24)
client = Client()
client.force_login(User.objects.create_superuser("root"))
"""


def _many():
    return Multiplicity(0, "*")


def _club(*types, attributes=(), methods=(), constraints=()):
    """``Person`` is abstract, ``Registration`` links events and members, and an event has a ``from``."""
    level = Enumeration("Level", {EnumerationLiteral("JUNIOR"), EnumerationLiteral("SENIOR")})
    person = Class("Person", is_abstract=True, methods=set(methods), attributes={
        Property("born", DateType, is_optional=True), Property("name", StringType), Property("email", StringType)})
    member = Class("Member", attributes={Property("joined", DateType), Property("active", BooleanType),
                                         Property("level", level)})
    coach = Class("Coach", attributes={Property("licence", StringType)})
    event = Class("Event", attributes={Property("day", DateType), Property("title", StringType),
                                       Property("from", TimeType), *attributes})
    trains = BinaryAssociation("trains", ends={Property("coach", coach, multiplicity=Multiplicity(1, 1)),
                                               Property("trained", event, multiplicity=_many())})
    invites = BinaryAssociation("invites", ends={Property("guest", person, multiplicity=Multiplicity(0, 1)),
                                                 Property("invited_to", event, multiplicity=_many())})
    joins = BinaryAssociation("joins", ends={Property("participant", member, multiplicity=_many()),
                                             Property("event", event, multiplicity=_many())})
    registration = AssociationClass("Registration", attributes={Property("paid", BooleanType)}, association=joins)
    model = DomainModel("Club", types={level, person, member, coach, event, registration, *types},
                        associations={trains, invites, joins},
                        generalizations={Generalization(general=person, specific=member),
                                         Generalization(general=person, specific=coach)})
    model.constraints = {Constraint(name, event, expression, "OCL") for name, expression in constraints}
    return model


def _generate(folder, model=None, **options):
    DjangoGenerator(model or _club(), project_name="clubsite", app_name="club", output_dir=str(folder),
                    **options).generate()
    project = folder / "clubsite"
    (project / "test_settings.py").write_text(_SETTINGS, encoding="utf-8")
    return project


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    return _generate(tmp_path_factory.mktemp("club"))


@pytest.fixture(scope="module")
def container_project(tmp_path_factory):
    return _generate(tmp_path_factory.mktemp("club_container"), containerization=True)


def _python(project, *arguments, fails=False, **env):
    done = subprocess.run([sys.executable, *arguments], cwd=project, capture_output=True, text=True, timeout=120,
                          env={**safe_subprocess_env(), "DJANGO_SETTINGS_MODULE": "test_settings", **env})
    assert fails or done.returncode == 0, done.stdout + done.stderr[-3000:]
    return done


def _shell(project, code):
    """The JSON that ``code`` prints, run with the tables made and a superuser signed in to ``client``."""
    return json.loads(_python(project, "-c", _SHELL + code).stdout)


def _settings(project, names, **env):
    code = f"import json; from clubsite import settings; print(json.dumps([getattr(settings, n) for n in {names!r}]))"
    return json.loads(_python(project, "-c", code, **env).stdout)


# ── the admin ─────────────────────────────────────────────────────────────


def test_django_accepts_the_project(project):
    assert "no issues" in _python(project, "manage.py", "check").stdout
    _python(project, "manage.py", "makemigrations", "club")
    try:
        assert "No changes" in _python(project, "manage.py", "makemigrations", "--check", "--dry-run").stdout
    finally:
        for file in (project / "club" / "migrations").glob("0*.py"):
            file.unlink()


def test_records_show_their_name(project):
    """A member was shown as the date it joined, its first own attribute."""
    assert _shell(project, """
member = new(Member, name="Ann", email="a@x.org", joined=day, active=True, level="JUNIOR")
coach = new(Coach, name="Cleo", email="c@x.org", licence="B")
event = new(Event, title="Gala", day=day, from_field=datetime.time(9), coach=coach)
print(json.dumps([str(member), str(coach), str(event)]))
""") == ["Ann", "Cleo", "Gala"]


def test_the_label_is_the_external_id_then_a_known_name_then_the_first_attribute(tmp_path):
    types = {
        Class("Ticket", attributes={Property("number", StringType, is_external_id=True), Property("name", StringType)}),
        Class("Mail", attributes={Property("sent", DateType), Property("email", StringType),
                                  Property("title", StringType)}),
        Class("Score", attributes={Property("points", IntegerType)})}
    ticket = next(cls for cls in types if cls.name == "Ticket")
    day_ticket = Class("DayTicket", attributes={Property("day", DateType)})
    model = DomainModel("Labels", types={*types, day_ticket},
                        generalizations={Generalization(general=ticket, specific=day_ticket)})
    DjangoGenerator(model, project_name="site", app_name="labels", output_dir=str(tmp_path)).generate_models()
    source = (tmp_path / "site" / "labels" / "models.py").read_text(encoding="utf-8")
    labels = dict(re.findall(r"class (\w+)\(models.Model\):.*?return str\(self\.(\w+)\)", source, re.DOTALL))
    assert labels == {"Ticket": "number", "Mail": "title", "Score": "points"}
    assert "__str__" not in source.split("class DayTicket(Ticket)")[1].split("\nclass ")[0]  # it is that of Ticket


def test_the_admin_has_lists_to_search_and_filter(project):
    registered = _shell(project, """
print(json.dumps({model.__name__: [[*options.list_display], [*options.search_fields], [*options.list_filter],
                                   [*options.autocomplete_fields], options.list_per_page,
                                   [[inline.model.__name__, inline.fk_name] for inline in options.inlines]]
                  for model, options in admin.site._registry.items() if model._meta.app_label == "club"}))
""")
    assert "Person" not in registered  # abstract: a person is a member or a coach
    assert registered["Member"][0][0] == "name"  # the column that links to the record
    assert {name: [*map(sorted, options[:4]), *options[4:]] for name, options in registered.items()} == {
        "Member": [["active", "born", "email", "joined", "level", "name"], ["email", "name"],
                   ["active", "born", "joined", "level"], [], 50, [["Registration", "participant"]]],
        "Coach": [["born", "email", "licence", "name"], ["email", "licence", "name"], ["born"], [], 50, []],
        # No search for the guest: its class, Person, has no admin of its own.
        "Event": [["day", "from_field", "title"], ["title"], ["day"], ["coach"], 50, [["Registration", "event"]]],
        "Registration": [["paid"], [], ["paid"], ["event", "participant"], 50, []]}


def test_the_admin_pages_work(project):
    assert _shell(project, """
ann, bob = (new(Member, name=name, email="m@x.org", joined=day, active=True, level="JUNIOR") for name in ("Ann", "Bob"))
event = new(Event, title="Gala", day=day, from_field=datetime.time(9),
            coach=new(Coach, name="Cleo", email="c@x.org", licence="B"))
found = client.get("/admin/club/member/?q=ann")
filtered = client.get("/admin/club/member/?active__exact=1&level__exact=SENIOR")
page = f"/admin/club/event/{event.pk}/change/"
form = client.get(page)
saved = client.post(page, {
    "title": "Gala", "day": "2026-12-24", "from_field": "10:30", "coach": event.coach.pk,
    "registrations-TOTAL_FORMS": 1, "registrations-INITIAL_FORMS": 0,
    "registrations-0-participant": ann.pk, "registrations-0-event": event.pk, "registrations-0-paid": "on"})
event.refresh_from_db()
print(json.dumps([
    found.status_code, [str(row) for row in found.context["cl"].result_list], filtered.context["cl"].result_count,
    form.status_code, "From:" in form.content.decode(), saved.status_code, str(event.from_field),
    [[str(row.participant), row.paid] for row in event.registrations.all()],
    client.get(f"/admin/club/member/{ann.pk}/change/").status_code,
    client.get("/admin/club/registration/add/").status_code]))
""") == [200, ["Ann"], 0, 200, True, 302, "10:30:00", [["Ann", True]], 200, 200]


def test_a_class_linked_to_itself_and_names_the_admin_uses(tmp_path):
    """Two keys to one class need ``fk_name``, and ``EventAdmin`` may be a class of the model. A linked class passes
    the inline on to its children, and an abstract one its actions."""
    club = Class("Course", attributes={Property("title", StringType)})
    needs = BinaryAssociation("needs", ends={Property("prerequisite", club, multiplicity=_many()),
                                             Property("unlocks", club, multiplicity=_many())})
    requirement = AssociationClass("Requirement", attributes={Property("strict", BooleanType)}, association=needs)
    evening = Class("Evening", attributes={Property("hour", IntegerType)})
    model = _club(club, requirement, evening, Class("EventAdmin"), Class("EventRegistrationsInline"),
                  methods=[Method("greet", code="def greet(self):\n    self.email = 'greeted'\n    self.save()")])
    model.associations = {*model.associations, needs}
    model.generalizations = {*model.generalizations, Generalization(general=club, specific=evening)}
    project = _generate(tmp_path, model)
    assert "no issues" in _python(project, "manage.py", "check").stdout
    assert _shell(project, """
ann = new(Member, name="Ann", email="", joined=day, active=True, level="JUNIOR")
client.post("/admin/club/member/", {"action": "person_greet_action", "_selected_action": [ann.pk]})
ann.refresh_from_db()
inlines = {model.__name__: sorted(inline.fk_name for inline in options.inlines)
           for model, options in admin.site._registry.items()}
print(json.dumps([ann.email, inlines["Course"], inlines["Evening"], inlines["Event"], "EventAdmin" in inlines]))
""") == ["greeted", ["prerequisite", "unlocks"], ["prerequisite", "unlocks"], ["event"], True]


# ── an attribute named like a keyword ─────────────────────────────────────


def test_a_keyword_attribute_keeps_its_column_and_label(project):
    compile((project / "club" / "models.py").read_text(encoding="utf-8"), "models.py", "exec")
    assert _shell(project, """
field = Event._meta.get_field("from_field")
print(json.dumps([field.column, field.verbose_name]))
""") == ["from", "from"]


def test_everything_that_reads_a_keyword_attribute_follows(tmp_path):
    """``from_field`` is taken, ``None`` is part of the external id, ``class`` is inherited and read by a method, and
    ``lambda`` is in a rule."""
    model = _club(attributes=[Property("from_field", StringType), Property("None", StringType, is_external_id=True),
                              Property("lambda", IntegerType, is_external_id=True)],
                  constraints=[("late", "context Event inv late: self.lambda > 3")])
    person = model.get_class_by_name("Person")
    person.attributes = {*person.attributes, Property("class", StringType)}
    model.get_class_by_name("Member").methods = {
        Method("loud", code="def loud(self):\n    return self.class.upper()")}
    project = _generate(tmp_path, model)
    assert "no issues" in _python(project, "manage.py", "check").stdout
    result = _shell(project, """
from django.core.exceptions import ValidationError
member = new(Member, name="Ann", email="", joined=day, active=True, level="JUNIOR", class_field="b")
event = Event(title="Gala", day=day, from_field="Rome", from_field_2=datetime.time(9), None_field="N", lambda_field=2)
try:
    event.clean()
except ValidationError as error:
    refused = sorted(error.message_dict)
columns = {field.name: field.column for field in Event._meta.fields if field.name.startswith(("from", "None", "la"))}
print(json.dumps([columns, refused, str(event), member.loud(), Event._meta.constraints[0].fields,
                  "class_field" in admin.site._registry[Member].search_fields]))
""")
    label, key = result.pop(2), result.pop(3)
    assert result == [{"from_field": "from_field", "from_field_2": "from", "None_field": "None", "lambda_field": "lambda"},
                      ["lambda_field"], "B", True]
    assert sorted(label.split(" - ")) == ["2", "N"]
    assert sorted(key) == ["None_field", "lambda_field"]


def test_the_form_pages_show_a_keyword_attribute(tmp_path):
    model = _club()
    event = model.get_class_by_name("Event")
    events = DataList("Events", description="", list_sources={
        DataSourceElement("Source", event, fields=set(event.attributes))})
    sizes = {"description": "", "x_dpi": "", "y_dpi": "", "screen_size": "Small"}
    home = Screen("Home", view_elements=set(), is_main_page=True, **sizes)
    gui = GUIModel("app", package="", versionCode="1", versionName="1", description="", screenCompatibility=False,
                   modules={Module("main", screens={home, Screen("EventScreen", view_elements={events}, **sizes)})})
    project = _generate(tmp_path, model, gui_model=gui)
    assert _shell(project, """
from club.forms import EventForm
print(json.dumps(["from_field" in EventForm().fields, EventForm().fields["from_field"].label]))
""") == [True, "From"]
    for page in ("event_form.html", "event_list.html"):
        assert "{{ form.from_field }}" in (project / "club" / "templates" / page).read_text(encoding="utf-8")
    assert {attribute.name for attribute in event.attributes} == {"day", "title", "from"}  # the user's model


# ── starting on a server ──────────────────────────────────────────────────


def test_the_settings_come_from_the_environment(project):
    names = ["DEBUG", "ALLOWED_HOSTS", "SECRET_KEY"]
    debug, hosts, key = _settings(project, names)
    assert (debug, hosts) == (True, [])
    assert key.startswith("django-insecure-")
    assert _settings(project, names, DJANGO_DEBUG="0", DJANGO_ALLOWED_HOSTS="club.org, www.club.org",
                     DJANGO_SECRET_KEY="k" * 60) == [False, ["club.org", "www.club.org"], "k" * 60]
    # Compose passes a variable that is not set as an empty text.
    assert _settings(project, names, DJANGO_DEBUG="false", DJANGO_ALLOWED_HOSTS="", DJANGO_SECRET_KEY="") == [
        False, [], key]


def test_the_server_check_has_nothing_to_say_about_debug_and_the_key(project):
    # Django 6.1 counts the email settings of its own startproject as an error here.
    findings = _python(project, "manage.py", "check", "--deploy", fails=True, DJANGO_DEBUG="0",
                       DJANGO_SECRET_KEY="0aZ-9bY_8cX.7dW+6eV=5fU" * 3).stderr
    assert "security.W004" in findings  # the check ran
    assert "security.W009" not in findings and "security.W018" not in findings


def test_whitenoise_is_needed_without_debug_only(project):
    """It serves the style sheets of the admin. A project on a developer's machine starts without it."""
    middleware = "whitenoise.middleware.WhiteNoiseMiddleware"
    assert _settings(project, ["MIDDLEWARE"], DJANGO_DEBUG="0")[0][1] == middleware
    installed = importlib.util.find_spec("whitenoise") is not None
    assert (middleware in _settings(project, ["MIDDLEWARE"])[0]) == installed


def test_the_start_script_has_no_default_password(container_project):
    script = (container_project / "entrypoint.sh").read_text(encoding="utf-8")
    assert "PASSWORD=admin" not in script and "runserver" not in script
    if os.name != "nt":
        subprocess.run(["sh", "-n", "entrypoint.sh"], cwd=container_project, check=True, timeout=30)


def test_the_compose_file_asks_for_its_secrets(container_project):
    yaml = pytest.importorskip("yaml")
    services = yaml.safe_load((container_project / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    variables = {name: dict(line.split("=", 1) for line in service["environment"])
                 for name, service in services.items()}
    password = "${POSTGRES_PASSWORD:?set POSTGRES_PASSWORD}"
    assert variables["db"]["POSTGRES_PASSWORD"] == variables["web"]["POSTGRES_PASSWORD"] == password
    assert variables["web"]["DJANGO_SECRET_KEY"] == "${DJANGO_SECRET_KEY:?set DJANGO_SECRET_KEY}"
    # Without debug mode Django answers 400 to a host that is not listed.
    assert variables["web"]["DJANGO_ALLOWED_HOSTS"] == "${DJANGO_ALLOWED_HOSTS:-localhost,127.0.0.1}"
    assert "DJANGO_DEBUG=0" in (container_project / "Dockerfile").read_text(encoding="utf-8")


def test_the_image_leaves_out_the_database_and_the_secrets(container_project):
    """The database of a started project is in ``data/db``. ``docker-compose up --build`` copied it into the image, or
    stopped on Linux, where the folder belongs to another user: "error from sender: ... permission denied"."""
    ignored = (container_project / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert {"data/", ".env"} <= set(ignored)
    assert "- ./data/db:/var/lib/postgresql\n" in (container_project / "docker-compose.yml").read_text(encoding="utf-8")


def test_generating_again_keeps_the_key(tmp_path):
    """The key is found by its exact line, which the override further down must not hide."""
    settings = tmp_path / "clubsite" / "clubsite" / "settings.py"

    def key_lines():
        lines = settings.read_text(encoding="utf-8").splitlines()
        return [line for line in lines if line.startswith("SECRET_KEY = ")]

    generator = {"project_name": "clubsite", "app_name": "club", "output_dir": str(tmp_path)}
    DjangoGenerator(_club(), **generator).regenerate()
    first = key_lines()
    assert len(first) == 2 and first[0].startswith("SECRET_KEY = 'django-insecure-")
    DjangoGenerator(_club(), **generator).regenerate()
    assert key_lines() == first
    # An override right below the key was a conflict in every project of an earlier version.
    assert f"{first[0]}\n\n" in settings.read_text(encoding="utf-8")
