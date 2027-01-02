"""Opening a GitHub repo BESSER did not create: its stack, and a model read from its code."""

import asyncio
import os
import textwrap

import httpx
import pytest
from httpx._transports.asgi import ASGITransport

from besser.BUML.metamodel.structural import (
    Class, DomainModel, Enumeration, EnumerationLiteral, FloatType, Property, StringType,
)
from besser.generators.django import DjangoGenerator
from besser.generators.pydantic_classes import PydanticGenerator
from besser.generators.registry import get_generator
from besser.generators.sql_alchemy import SQLAlchemyGenerator
from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.routers import spec_driven_router
from besser.utilities.web_modeling_editor.backend.services.spec_driven import github_sync
from besser.utilities.web_modeling_editor.backend.services.reverse_engineering import analyze_repository
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import run_changes
from besser.utilities.web_modeling_editor.backend.settings import get_settings

SQLALCHEMY_MODELS = '''
from typing import Optional
from sqlalchemy import Column, Date, ForeignKey, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

class Base(DeclarativeBase):
    pass

class Room(Base):
    __tablename__ = "rooms"
    id = Column(Integer, primary_key=True)
    name = Column(String(80), nullable=False)
    capacity = Column(Integer)

class Booking(Base):
    __tablename__ = "bookings"
    id: Mapped[int] = mapped_column(primary_key=True)
    day: Mapped[Optional[Date]] = mapped_column(Date)
    room_id: Mapped[int] = mapped_column(ForeignKey("rooms.id"))
    room = relationship("Room")
'''

DJANGO_MODELS = '''
from django.db import models

class Category(models.Model):
    title = models.CharField(max_length=40)

class Product(models.Model):
    name = models.CharField(max_length=80)
    price = models.DecimalField(max_digits=6, decimal_places=2)
    category = models.ForeignKey(Category, on_delete=models.CASCADE)
    tags = models.ManyToManyField("Tag", blank=True)

class Tag(models.Model):
    label = models.CharField(max_length=20)
'''


def _repo(root, files):
    for path, content in files.items():
        target = os.path.join(root, *path.split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(textwrap.dedent(content))
    return str(root)


def _attrs(model, name):
    cls = next(c for c in model.get_classes() if c.name == name)
    return {a.name: (a.type.name, a.is_id, a.multiplicity.min) for a in cls.attributes}


def _ends(model):
    return sorted(
        sorted(f"{e.name}->{e.type.name}[{e.multiplicity.min}..{e.multiplicity.max}]" for e in a.ends)
        for a in model.associations
    )


def test_sqlalchemy_models_become_classes_and_foreign_keys_associations(tmp_path):
    root = _repo(tmp_path, {
        "app/main.py": "from fastapi import FastAPI\napp = FastAPI()\n",
        "app/models.py": SQLALCHEMY_MODELS,
        # API schemas restate the ORM; the ORM wins.
        "app/schemas.py": "from pydantic import BaseModel\nclass RoomOut(BaseModel):\n    id: int\n",
        "web/package.json": '{"dependencies": {"react": "18.3.1"}}',
    })

    analysis, model = analyze_repository(root)

    assert analysis.stack == ["FastAPI", "React"]
    assert analysis.model_source == "SQLAlchemy models"
    assert analysis.entities == ["Booking", "Room"]
    assert _attrs(model, "Room") == {"name": ("str", False, 1), "capacity": ("int", False, 0)}
    assert _attrs(model, "Booking") == {"day": ("date", False, 0)}
    assert _ends(model) == [["bookings->Booking[0..9999]", "room->Room[1..1]"]]


def test_django_models_with_foreign_keys_and_many_to_many(tmp_path):
    analysis, model = analyze_repository(_repo(tmp_path, {"manage.py": "", "shop/models.py": DJANGO_MODELS}))

    assert analysis.stack == ["Django"] and analysis.model_source == "Django models"
    assert _attrs(model, "Product") == {"name": ("str", False, 1), "price": ("float", False, 1)}
    assert _ends(model) == [
        ["category->Category[1..1]", "products->Product[0..9999]"],
        ["product_set->Product[0..9999]", "tags->Tag[0..9999]"],
    ]


def test_a_repo_without_data_classes_reports_its_stack_and_no_model(tmp_path):
    analysis, model = analyze_repository(_repo(tmp_path, {"web/package.json": '{"dependencies": {"vue": "3"}}'}))

    assert model is None
    assert analysis.stack == ["Vue"] and analysis.entities == []


def test_code_is_read_never_run(tmp_path):
    marker = tmp_path / "ran.txt"
    _repo(tmp_path, {"models.py": f"open({str(marker)!r}, 'w').write('x')\nfrom pydantic import BaseModel\n"
                                  "class Item(BaseModel):\n    name: str\n"})

    _analysis, model = analyze_repository(str(tmp_path))

    assert not marker.exists()
    assert [c.name for c in model.get_classes()] == ["Item"]


class _ImportGitHub:
    def __init__(self, files):
        self.files = files

    async def get_branches(self, owner, repo_name, per_page=100):
        return ["main"]

    async def get_default_branch(self, owner, repo_name):
        return "main"

    async def get_branch_head(self, owner, repo_name, branch):
        return "b" * 40

    async def download_repo_tarball(self, owner, repo, ref, dest_dir=None):
        return _repo(dest_dir, self.files)


def test_importing_a_non_besser_repo_proposes_a_model_the_editor_can_load(monkeypatch, tmp_path):
    monkeypatch.setattr(get_settings(), "llm_run_workspace_root", str(tmp_path))
    fake = _ImportGitHub({"app/main.py": "from fastapi import FastAPI\napp = FastAPI()\n", "app/models.py": SQLALCHEMY_MODELS})
    monkeypatch.setattr(github_sync, "create_github_service", lambda token: fake)
    monkeypatch.setattr(spec_driven_router, "get_user_token", lambda _sessions, sid: "token")

    async def post():
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            return await client.post("/besser_api/spec-driven/import-github-run",
                                     json={"owner": "me", "repo": "rooms"}, headers={"X-GitHub-Session": "s"})
    r = asyncio.run(post())

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["has_model"] is False and body["run_id"]  # the code is still the next run's base
    assert body["analysis"]["entities"] == ["Booking", "Room"]
    diagram = body["proposed_diagram"]
    assert diagram["diagramType"] == "ClassDiagram" and diagram["model"]["type"] == "ClassDiagram"
    names = {n["data"]["name"] for n in diagram["model"]["nodes"] if n["type"] == "class"}
    assert names == {"Booking", "Room"}


def test_a_finished_run_says_what_it_changed():
    recipe = {
        "history": [{"mode": "create"}, {"mode": "modify"}],
        "tool_calls": [
            {"tool": "modify_file", "input": {"path": "web_app/backend/main_api.py"}},
            {"tool": "write_file", "input": {"path": "web_app/frontend/src/Rooms.tsx"}},
            {"tool": "modify_file", "input": {"path": "web_app/backend/main_api.py"}},
            {"tool": "read_file", "input": {"path": "README.md"}},
            {"tool": "delete_file", "input": {"path": "old.py"}},
        ],
        "model_change": {"changes": ["class Room attribute capacity: int added"]},
    }

    assert run_changes(recipe) == {
        "mode": "modify",
        "changedFiles": ["old.py", "web_app/backend/main_api.py", "web_app/frontend/src/Rooms.tsx"],
        "changedFileCount": 3,
        "modelChanges": ["class Room attribute capacity: int added"],
        "leftToAgent": [],
    }


def test_the_files_left_to_the_agent_reach_the_card():
    recipe = {
        "history": [{"mode": "modify"}],
        "left_to_agent": [{"path": "web_app/backend/routers/book.py", "reason": "edits_conflict"},
                          {"path": 7, "reason": "edits_conflict"}, "web_app/backend/API.md"],
    }

    assert run_changes(recipe)["leftToAgent"] == [
        {"path": "web_app/backend/routers/book.py", "reason": "edits_conflict"}]


def test_a_finished_run_counts_only_the_files_it_changed():
    # Distinct files of successful calls, plus what the model change regeneration wrote.
    recipe = {
        "history": [{"mode": "modify"}],
        "tool_calls": [
            {"tool": "modify_file", "input": {"path": "app/main.py"}, "success": True},
            {"tool": "replace_file_lines", "input": {"path": "app/main.py"}, "success": True},
            {"tool": "modify_file", "input": {"path": "app/models.py"}, "success": False, "status": "rejected"},
            {"tool": "write_file", "input": {"path": "app/extra.py"}, "success": False, "status": "error"},
        ],
        "regenerated_files": ["app/models.py", "app/schemas.py"],
    }

    changes = run_changes(recipe)
    assert changes["changedFiles"] == ["app/main.py", "app/models.py", "app/schemas.py"]
    assert changes["changedFileCount"] == 3


def test_the_files_a_shell_command_changed_are_changes_of_the_run():
    """A repair edited routers through shell scripts after the agent's last message; the done event
    listed only the files the edit tools wrote."""
    recipe = {"history": [{"mode": "modify"}],
              "tool_calls": [{"tool": "modify_file", "input": {"path": "app/main.py"}, "success": True}],
              "shell_edited_files": ["app/security.py", "app/main.py"]}

    assert run_changes(recipe)["changedFiles"] == ["app/main.py", "app/security.py"]


def test_a_run_whose_changes_all_come_from_the_regeneration_counts_them():
    recipe = {"history": [{"mode": "modify"}], "tool_calls": [], "regenerated_files": ["app/models.py"]}
    assert run_changes(recipe)["changedFileCount"] == 1


GENERATED = os.path.join(os.path.dirname(__file__), "fixtures", "besser_generated_sql_alchemy.py.txt")


def test_a_besser_generated_backend_reads_back_with_its_types_enums_and_relationships(tmp_path):
    """BESSER's own generator writes aliased names (Mapped_, Integer_, ForeignKey_, dt_datetime).

    Read live from github.com/ArmenSl/taskflow-besser: every attribute came back
    as str and no foreign key became an association.
    """
    with open(GENERATED, encoding="utf-8") as fh:
        root = _repo(tmp_path, {"backend/sql_alchemy.py": fh.read()})
    _analysis, model = analyze_repository(root)

    item = _attrs(model, "TodoItem")
    assert "id" not in item  # the generated code has its own
    assert item["isArchived"][0] == "bool"
    assert item["dueDate"][:3:2] == ("date", 0)
    assert item["completedAt"][0] == "datetime"
    assert item["status"][0] == "TodoStatus" and item["priority"][0] == "Priority"
    assert "todolist_id" not in item
    assert {e.name for e in model.get_enumerations()} == {"TodoStatus", "Priority"}
    assert {lit.name for lit in next(e for e in model.get_enumerations() if e.name == "Priority").literals} == {
        "LOW", "MEDIUM", "HIGH", "URGENT"}

    ends = _ends(model)
    # Role names are the code's own relationship names.
    assert ["items->TodoItem[0..9999]", "todolist->TodoList[1..1]"] in ends
    assert ["user->User[0..1]", "userComment->Comment[0..9999]"] in ends
    # The ``tags`` secondary table is a many-to-many association.
    assert ["tags->Tag[0..9999]", "todoitem->TodoItem[0..9999]"] in ends


def test_django_models_extending_the_repos_own_abstract_base_are_read(tmp_path):
    """github.com/gothinkster/django-realworld-example-app: every model extends ``TimestampedModel``.

    Read live, the proposal was that abstract base alone, with no Article, Comment or User.
    """
    root = _repo(tmp_path, {
        "manage.py": "",
        "conduit/apps/core/models.py": '''
            from django.db import models

            class TimestampedModel(models.Model):
                created_at = models.DateTimeField(auto_now_add=True)

                class Meta:
                    abstract = True
            ''',
        "conduit/apps/articles/models.py": '''
            from django.db import models
            from conduit.apps.core.models import TimestampedModel

            class Article(TimestampedModel):
                title = models.CharField(max_length=255)
                author = models.ForeignKey('profiles.Profile', on_delete=models.CASCADE, related_name='articles')
                tags = models.ManyToManyField('articles.Tag', related_name='articles')

            class Tag(TimestampedModel):
                tag = models.CharField(max_length=255)
            ''',
        "conduit/apps/profiles/models.py": '''
            from django.db import models
            from conduit.apps.core.models import TimestampedModel

            class Profile(TimestampedModel):
                user = models.OneToOneField('authentication.User', on_delete=models.CASCADE)
                bio = models.TextField(blank=True)
                follows = models.ManyToManyField('self', related_name='followed_by', symmetrical=False)
            ''',
        "conduit/apps/authentication/models.py": '''
            from django.contrib.auth.models import AbstractBaseUser, PermissionsMixin
            from django.db import models
            from conduit.apps.core.models import TimestampedModel

            class User(AbstractBaseUser, PermissionsMixin, TimestampedModel):
                email = models.EmailField(unique=True)
            ''',
    })

    analysis, model = analyze_repository(root)

    assert analysis.entities == ["Article", "Profile", "Tag", "User"]
    assert _attrs(model, "Article") == {"title": ("str", False, 1), "created_at": ("datetime", False, 1)}
    # AbstractBaseUser declares the password the RealWorld spec asks for.
    assert _attrs(model, "User")["password"][0] == "str"
    ends = _ends(model)
    assert ["articles->Article[0..9999]", "author->Profile[1..1]"] in ends
    assert ["articles->Article[0..9999]", "tags->Tag[0..9999]"] in ends
    assert ["followed_by->Profile[0..9999]", "follows->Profile[0..9999]"] in ends
    assert ["profile->Profile[0..1]", "user->User[1..1]"] in ends


def test_flask_sqlalchemy_types_mixins_column_helpers_and_self_many_to_many(tmp_path):
    """github.com/gothinkster/flask-realworld-example-app (the cookiecutter-flask layout).

    Read live, every type came back as str (``db.String(80)``), ``reference_col`` foreign
    keys were lost with five of six relations, and the ``SurrogatePK`` mixin became a class.
    """
    root = _repo(tmp_path, {
        "conduit/database.py": '''
            from .extensions import db

            Column = db.Column
            Model = db.Model

            class SurrogatePK(object):
                id = db.Column(db.Integer, primary_key=True)

            def reference_col(tablename, nullable=False, pk_name='id', **kwargs):
                return db.Column(db.ForeignKey('{0}.{1}'.format(tablename, pk_name)), nullable=nullable, **kwargs)
            ''',
        "conduit/user/models.py": '''
            from conduit.database import Column, Model, SurrogatePK, db

            class User(SurrogatePK, Model):
                __tablename__ = 'users'
                username = Column(db.String(80), unique=True, nullable=False)
                created_at = Column(db.DateTime, nullable=False)
            ''',
        "conduit/profile/models.py": '''
            from conduit.database import Model, SurrogatePK, db, reference_col, relationship

            followers_assoc = db.Table("followers_assoc",
                                       db.Column("follower", db.Integer, db.ForeignKey("userprofile.user_id")),
                                       db.Column("followed_by", db.Integer, db.ForeignKey("userprofile.user_id")))

            class UserProfile(Model, SurrogatePK):
                __tablename__ = 'userprofile'
                user_id = reference_col('users', nullable=False)
                user = relationship('User', backref=db.backref('profile', uselist=False))
                follows = relationship('UserProfile', secondary=followers_assoc, backref='followed_by')
            ''',
        "conduit/articles/models.py": '''
            from conduit.database import Column, Model, SurrogatePK, db, reference_col, relationship

            class Comment(Model, SurrogatePK):
                __tablename__ = 'comment'
                body = Column(db.Text)
                author_id = reference_col('userprofile', nullable=False)
                author = relationship('UserProfile', backref=db.backref('comments'))
            ''',
    })

    analysis, model = analyze_repository(root)

    assert analysis.entities == ["Comment", "User", "UserProfile"]
    assert _attrs(model, "User") == {
        "username": ("str", False, 1), "created_at": ("datetime", False, 1)}
    ends = _ends(model)
    assert ["profile->UserProfile[0..9999]", "user->User[1..1]"] in ends
    assert ["author->UserProfile[1..1]", "comments->Comment[0..9999]"] in ends
    assert ["followed_by->UserProfile[0..9999]", "follows->UserProfile[0..9999]"] in ends


def test_pydantic_models_extending_the_repos_own_base_model_are_read(tmp_path):
    """github.com/nsidnev/fastapi-realworld-example-app: domain models extend ``RWModel(BaseModel)``."""
    root = _repo(tmp_path, {
        "app/models/domain/rwmodel.py": "from pydantic import BaseModel\nclass RWModel(BaseModel):\n    pass\n",
        "app/models/domain/users.py": "from app.models.domain.rwmodel import RWModel\n"
                                      "class User(RWModel):\n    username: str\n",
    })

    analysis, _model = analyze_repository(root)

    assert analysis.entities == ["User"]


def test_sqlalchemy_joined_inheritance_is_a_generalization(tmp_path):
    """BESSER's SQLAlchemy generator writes ``Author(Person)`` with a key joining the two tables and a
    ``type_spec`` discriminator; the round-trip benchmark read no generalization and an
    ``Author -> Person`` association instead. A self link's two ends came back as ``authors``."""
    root = _repo(tmp_path, {"backend/sql_alchemy.py": '''
        from sqlalchemy import ForeignKey, String
        from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

        class Base(DeclarativeBase):
            pass

        class Person(Base):
            __tablename__ = "person"
            id: Mapped[int] = mapped_column(primary_key=True)
            name: Mapped[str] = mapped_column(String(100))
            type_spec: Mapped[str] = mapped_column(String(50))
            __mapper_args__ = {"polymorphic_identity": "person", "polymorphic_on": "type_spec"}

        class Author(Person):
            __tablename__ = "author"
            id: Mapped[int] = mapped_column(ForeignKey("person.id"), primary_key=True)
            email: Mapped[str] = mapped_column(String(100))
            mentor_id: Mapped[int] = mapped_column(ForeignKey("author.id"), nullable=True)
            __mapper_args__ = {"polymorphic_identity": "author"}

        Author.mentees: Mapped[list["Author"]] = relationship(
            "Author", back_populates="mentor", foreign_keys=[Author.mentor_id])
        Author.mentor: Mapped["Author"] = relationship(
            "Author", back_populates="mentees", uselist=False, foreign_keys=[Author.mentor_id],
            remote_side=[Author.id])
        '''})

    _analysis, model = analyze_repository(root)

    assert {(g.specific.name, g.general.name) for g in model.generalizations} == {("Author", "Person")}
    assert _attrs(model, "Person") == {"name": ("str", False, 1)}
    assert _attrs(model, "Author") == {"email": ("str", False, 1)}
    assert _ends(model) == [["mentees->Author[0..9999]", "mentor->Author[0..1]"]]


def test_django_multi_table_inheritance_and_text_choices(tmp_path):
    """BESSER's Django generator writes ``class Genre(models.TextChoices)`` and
    ``CharField(choices=Genre.choices)``: the enum and the generalization were both lost."""
    root = _repo(tmp_path, {"library/models.py": '''
        from django.db import models

        class Genre(models.TextChoices):
            FICTION = 'FICTION', 'FICTION'
            SCIENCE = 'SCIENCE', 'SCIENCE'

        class Person(models.Model):
            name = models.CharField(max_length=255)

        class Author(Person):
            email = models.CharField(max_length=255)

        class Book(models.Model):
            class Format(models.IntegerChoices):
                PAPER = 1
                EBOOK = 2

            genre = models.CharField(max_length=255, choices=Genre.choices)
            format = models.IntegerField(choices=Format.choices)
        '''})

    _analysis, model = analyze_repository(root)

    assert {(g.specific.name, g.general.name) for g in model.generalizations} == {("Author", "Person")}
    assert {e.name: {lit.name for lit in e.literals} for e in model.get_enumerations()} == {
        "Genre": {"FICTION", "SCIENCE"}, "Format": {"PAPER", "EBOOK"}}
    assert _attrs(model, "Book") == {"genre": ("Genre", False, 1), "format": ("Format", False, 1)}


def test_a_subclass_does_not_repeat_the_fields_it_inherits(tmp_path):
    """Pydantic subclasses restate parent fields (``UserInDB(User)``); B-UML inherits them."""
    root = _repo(tmp_path, {"app/models.py": '''
        from typing import Optional
        from pydantic import BaseModel

        class User(BaseModel):
            username: str
            email: str

        class UserInDB(User):
            email: Optional[str]
            hashed_password: str
        '''})

    _analysis, model = analyze_repository(root)

    assert {(g.specific.name, g.general.name) for g in model.generalizations} == {("UserInDB", "User")}
    assert set(_attrs(model, "UserInDB")) == {"hashed_password"}


def test_pydantic_links_declared_on_both_sides_and_key_lists_are_one_association_each(tmp_path):
    """BESSER's Pydantic generator writes each end on its class, and a many-to-many as a list of ids."""
    root = _repo(tmp_path, {"app/models.py": '''
        from typing import List, Optional
        from pydantic import BaseModel

        class Library(BaseModel):
            name: str
            books: Optional[List["Book"]] = None  # 1:N Relationship (optional)

        class Book(BaseModel):
            title: str
            authors: List[int]  # N:M Relationship
            library: "Library"  # N:1 Relationship

        class Author(BaseModel):
            email: str
            mentees: Optional[List["Author"]] = None
            mentor: Optional["Author"] = None
            books: Optional[List[int]] = None
        '''})

    _analysis, model = analyze_repository(root)

    assert _ends(model) == [
        ["authors->Author[0..9999]", "books->Book[0..9999]"],
        ["books->Book[0..9999]", "library->Library[1..1]"],
        ["mentees->Author[0..9999]", "mentor->Author[0..1]"],
    ]
    assert set(_attrs(model, "Book")) == {"title"}
    assert set(_attrs(model, "Author")) == {"email"}


def test_two_links_between_the_same_classes_are_two_associations(tmp_path):
    """Two association tables between the same classes share a default name; the second link was dropped."""
    root = _repo(tmp_path, {
        "app/models.py": '''
            from sqlalchemy import Column, ForeignKey, Integer, String, Table
            from sqlalchemy.orm import DeclarativeBase, relationship

            class Base(DeclarativeBase):
                pass

            likes = Table("likes", Base.metadata,
                          Column("user_id", ForeignKey("users.id")), Column("article_id", ForeignKey("articles.id")))
            bookmarks = Table("bookmarks", Base.metadata,
                              Column("user_id", ForeignKey("users.id")), Column("article_id", ForeignKey("articles.id")))

            class User(Base):
                __tablename__ = "users"
                id = Column(Integer, primary_key=True)
                name = Column(String(80))
                liked = relationship("Article", secondary=likes, backref="liked_by")
                saved = relationship("Article", secondary=bookmarks, backref="saved_by")

            class Article(Base):
                __tablename__ = "articles"
                id = Column(Integer, primary_key=True)
                title = Column(String(80))
            ''',
    })

    _, model = analyze_repository(root)

    ends = _ends(model)
    assert ["liked->Article[0..9999]", "liked_by->User[0..9999]"] in ends
    assert ["saved->Article[0..9999]", "saved_by->User[0..9999]"] in ends
    assert len({a.name for a in model.associations}) == len(model.associations) == 2


def test_sqlalchemy_typed_columns_without_mapped_column_are_read(tmp_path):
    """Found on production: a FastAPI repo lost 8 of its 21 fields. In SQLAlchemy 2.0 a bare
    ``year: Mapped[int]`` is a column, but a class with any ``mapped_column`` kept only those."""
    root = _repo(tmp_path, {"fleet/models.py": '''
        from datetime import date
        from typing import Optional
        from sqlalchemy import ForeignKey, String
        from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

        class Base(DeclarativeBase):
            pass

        class Vehicle(Base):
            __tablename__ = "vehicle"
            id: Mapped[int] = mapped_column(primary_key=True)
            model: Mapped[str] = mapped_column(String(80))
            year: Mapped[int]
            retired_on: Mapped[Optional[date]]

        class ServiceRecord(Base):
            __tablename__ = "service_record"
            id: Mapped[int] = mapped_column(primary_key=True)
            cost_eur: Mapped[float]
            vehicle_id: Mapped[int] = mapped_column(ForeignKey("vehicle.id"))
            vehicle: Mapped["Vehicle"] = relationship()
        '''})

    _analysis, model = analyze_repository(root)

    assert _attrs(model, "Vehicle") == {"model": ("str", False, 1),
                                        "year": ("int", False, 1), "retired_on": ("date", False, 0)}
    assert _attrs(model, "ServiceRecord") == {"cost_eur": ("float", False, 1)}


def test_a_composite_primary_key_becomes_external_ids(tmp_path):
    """A class has one id: a second one is refused, which would make the whole import fail."""
    root = _repo(tmp_path, {"sensors/models.py": '''
        from sqlalchemy import DateTime, Float, String
        from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

        class Base(DeclarativeBase):
            pass

        class Reading(Base):
            __tablename__ = "reading"
            sensor_id: Mapped[str] = mapped_column(String(40), primary_key=True)
            taken_at: Mapped[DateTime] = mapped_column(DateTime, primary_key=True)
            value: Mapped[float] = mapped_column(Float)
        '''})

    _analysis, model = analyze_repository(root)

    reading = next(c for c in model.get_classes() if c.name == "Reading")
    assert {a.name: (a.is_id, a.is_external_id) for a in reading.attributes} == {
        "sensor_id": (False, True), "taken_at": (False, True), "value": (False, False)}
    assert model.validate(raise_exception=False)["errors"] == []


def test_the_stack_is_listed_in_the_same_order_on_every_filesystem(tmp_path, monkeypatch):
    """CI on Linux listed ``web/`` before ``app/`` and read the stack as React, FastAPI:
    os.walk returns folders in the filesystem's order, which only Windows sorts."""
    from besser.utilities.web_modeling_editor.backend.services.reverse_engineering import code_reverse

    real_walk = os.walk

    def unsorted_walk(top, *args, **kwargs):
        for current, dirs, files in real_walk(top, *args, **kwargs):
            dirs.reverse()
            files.reverse()
            yield current, dirs, files

    monkeypatch.setattr(code_reverse.os, "walk", unsorted_walk)
    root = _repo(tmp_path, {
        "app/main.py": "from fastapi import FastAPI\napp = FastAPI()\n",
        "web/package.json": '{"dependencies": {"react": "18.3.1"}}',
    })

    assert code_reverse._detect_stack(root) == ["FastAPI", "React"]


def test_edits_a_rollback_discarded_are_not_counted():
    recipe = {
        "history": [{"mode": "modify"}],
        "tool_calls": [
            {"tool": "modify_file", "input": {"path": "app/main.py"}, "success": True},
            {"tool": "write_file", "input": {"path": "app/extra.py"}, "success": True, "rolled_back": True},
        ],
    }
    assert run_changes(recipe)["changedFiles"] == ["app/main.py"]


def _lengths(tmp_path, source):
    _, model = analyze_repository(_repo(tmp_path, {"app/models.py": textwrap.dedent(source)}))
    return {attribute.name: attribute.max_length for cls in model.get_classes() for attribute in cls.attributes}


def test_sqlalchemy_text_lengths_are_kept(tmp_path):
    assert _lengths(tmp_path, '''
        class Book(db.Model):
            __tablename__ = "books"
            isbn = Column(String(255), primary_key=True)
            shelfmark = Column(String(255), unique=True)
            title = Column(String(80), nullable=False)
            note = Column(db.String(length=300))
            code: Mapped[str] = mapped_column(String(255))
            body: Mapped[str] = mapped_column(Text().with_variant(String(4000), "oracle"))
            long: Mapped[str] = mapped_column(String(9000).with_variant(Text(), "mysql").with_variant(Text(), "mssql"))
            free = Column(String)
            price = Column(Numeric(10, 2))
    ''') == {"isbn": None, "shelfmark": None, "title": 80, "note": 300, "code": 255, "body": None, "long": 9000,
             "free": None, "price": None}


def test_django_text_lengths_are_kept_but_not_the_default_of_a_text_without_one(tmp_path):
    assert _lengths(tmp_path, '''
        from django.db import models

        class Genre(models.TextChoices):
            NOVEL = "NOVEL"

        class Book(models.Model):
            title = models.CharField(max_length=80)
            contact = models.EmailField("Contact", max_length=120)
            name = models.CharField(max_length=255)
            body = models.TextField(max_length=500)
            genre = models.CharField(max_length=20, choices=Genre.choices)
            cover = models.ImageField(max_length=90)
    ''') == {"title": 80, "contact": 120, "name": None, "body": None, "genre": None, "cover": None}


def test_pydantic_text_lengths_are_kept(tmp_path):
    assert _lengths(tmp_path, '''
        from typing import Annotated, List, Optional
        from pydantic import BaseModel, Field, constr

        class Book(BaseModel):
            title: str = Field(..., min_length=1, max_length=80)
            code: constr(max_length=12)
            note: Optional[constr(strip_whitespace=True, max_length=300)] = None
            label: Optional[Annotated[str, Field(max_length=7)]] = None
            name: Annotated[str, Field(max_length=255)]
            tags: List[str] = Field(max_length=5)
            words: List[constr(max_length=9)]
            free: str = Field(default="x")
            quoted: "constr(max_length=30)"
            inside: "Optional[Annotated[str, Field(max_length=40)]]" = None
    ''') == {"title": 80, "code": 12, "note": 300, "label": 7, "name": 255, "tags": None, "words": 9, "free": None,
             "quoted": 30, "inside": 40}


@pytest.mark.parametrize("generator, options, kept", [
    ("sqlalchemy", {}, {"isbn": None, "title": 80, "note": None, "code": 255, "long": 9000}),
    ("pydantic", {}, {"isbn": None, "title": 80, "note": None, "code": 255, "long": 9000}),
    # A CharField needs a length: 255 stands for none, and generating again writes it again.
    ("django", {"project_name": "shop", "app_name": "books"},
     {"isbn": None, "title": 80, "note": None, "code": None, "long": 9000}),
])
def test_the_code_besser_generates_gives_the_lengths_back(tmp_path, generator, options, kept):
    genre = Enumeration(name="Genre", literals={EnumerationLiteral(name="NOVEL")})
    book = Class(name="Book", attributes={
        Property(name="isbn", type=StringType, is_id=True), Property(name="note", type=StringType),
        Property(name="title", type=StringType, max_length=80, is_optional=True),
        Property(name="code", type=StringType, max_length=255),
        Property(name="long", type=StringType, max_length=9000), Property(name="genre", type=genre)})
    model = DomainModel(name="Library", types={book, genre})
    get_generator(generator).load_class()(model, output_dir=str(tmp_path), **options).generate()

    _, read = analyze_repository(str(tmp_path))

    lengths = {attribute.name: attribute.max_length for attribute in read.get_class_by_name("Book").attributes}
    assert lengths == {**kept, "genre": None}


def _imported(tmp_path, source):
    return analyze_repository(_repo(tmp_path, {"app/models.py": textwrap.dedent(source)}))


def test_a_key_the_server_assigns_is_left_out_and_a_natural_key_is_kept(tmp_path):
    """Before: ``id`` was an attribute of the model, so the generated API asked the client for it (422)."""
    analysis, model = _imported(tmp_path, '''
        class Agent(Base):
            __tablename__ = "agent"
            id: Mapped[int] = mapped_column(primary_key=True)
            name: Mapped[str]

        class Room(Base):
            __tablename__ = "room"
            room_id = Column(Integer, primary_key=True)
            name = Column(String(80))

        class Seat(Base):
            __tablename__ = "seat"
            number = Column(Integer, Identity(), primary_key=True)
            name = Column(String(80))

        class Session(Base):
            __tablename__ = "session"
            token = Column(Uuid, primary_key=True, default=uuid.uuid4)
            name = Column(String(80))

        class Doc(Base):
            __tablename__ = "doc"
            id = Column(Uuid, primary_key=True, default=uuid.uuid4)

        class Token(Base):
            __tablename__ = "token"
            id: Mapped[str] = mapped_column(primary_key=True)

        class Stored(Base):
            __tablename__ = "stored"
            id: Mapped[str] = mapped_column(String(255), primary_key=True, default=_new_str_id)

        class Country(Base):
            __tablename__ = "country"
            code = Column(String(2), primary_key=True)

        class Season(Base):
            __tablename__ = "season"
            year = Column(Integer, primary_key=True)

        class Import(Base):
            __tablename__ = "import"
            legacy_id = Column(Integer, primary_key=True, autoincrement=False)

        class Line(Base):
            __tablename__ = "line"
            room_id = Column(Integer, ForeignKey("room.room_id"), primary_key=True)
            line_id = Column(Integer, primary_key=True)
    ''')

    keys = {c.name: [(a.name, a.is_id, a.is_external_id) for a in c.attributes if a.name != "name"]
            for c in model.get_classes()}
    assert keys == {
        "Agent": [], "Room": [], "Seat": [], "Session": [], "Doc": [],
        "Token": [("id", True, False)], "Stored": [("id", True, False)], "Country": [("code", True, False)],
        "Season": [("year", True, False)], "Import": [("legacy_id", True, False)], "Line": [("line_id", False, True)]}
    assert analysis.left_out == ["keys the server assigns were left out, the generated code has its own 'id': "
                                 "Room.room_id, Seat.number, Session.token, Doc.id"]


def test_django_keys(tmp_path):
    _, model = _imported(tmp_path, '''
        class Agent(models.Model):
            id = models.BigAutoField(primary_key=True)
            name = models.CharField(max_length=80)

        class Season(models.Model):
            year = models.IntegerField(primary_key=True)

        class Room(models.Model):
            name = models.CharField(max_length=80)
    ''')
    assert _attrs(model, "Agent") == _attrs(model, "Room") == {"name": ("str", False, 1)}
    assert _attrs(model, "Season") == {"year": ("int", True, 1)}


def test_defaults_and_unique_columns_are_kept(tmp_path):
    analysis, model = _imported(tmp_path, '''
        class Priority(enum.Enum):
            LOW = "LOW"

        class Ticket(Base):
            __tablename__ = "ticket"
            __table_args__ = (UniqueConstraint("code"),)
            priority = Column(Enum(Priority), default=Priority.LOW)
            stored = Column(Enum(Priority), server_default="LOW")
            hours = Column(Numeric(6, 2), default=0)
            open = Column(Boolean, server_default=text("true"))
            count = Column(Integer, server_default="3")
            region = Column(String(9), server_default="EU")
            quoted = Column(String(9), server_default=text("'EU'"))
            code = Column(String(9), default="A")
            email = Column(String(9), unique=True)
            nothing = Column(String(9), default=None)
            created_at = Column(DateTime, server_default=func.now())
            due = Column(DateTime, default=next_week)
            slug = Column(String(9), default=lambda: "x")
            label = Column(String(9), server_default=text("lower('A')"))
    ''')

    ticket = model.get_class_by_name("Ticket")
    assert {a.name: a.default_value for a in ticket.attributes if a.default_value is not None} == {
        "priority": "LOW", "stored": "LOW", "hours": 0.0, "open": True, "count": 3, "region": "EU", "quoted": "EU",
        "code": "A"}
    assert sorted(c.expression for c in model.constraints) == [
        "context Ticket inv Ticket_code_unique: Ticket.allInstances()->isUnique(code)",
        "context Ticket inv Ticket_email_unique: Ticket.allInstances()->isUnique(email)"]
    assert model.validate(raise_exception=False)["errors"] == []
    assert analysis.left_out == ["defaults that are computed, not a value, were left out: Ticket.due, Ticket.slug, "
                                 "Ticket.label"]


def test_a_django_field_the_model_has_no_type_or_check_for_is_named(tmp_path):
    analysis, model = _imported(tmp_path, '''
        class Pet(models.Model):
            age = models.PositiveSmallIntegerField(default=0, validators=[MaxValueValidator(60)])
            chip = models.PositiveBigIntegerField()
            name = models.CharField(max_length=40)
            notes = models.TextField()
            email = models.EmailField()
            weight = models.DecimalField(max_digits=5, decimal_places=2)
            tags = models.JSONField()
            vet = models.ForeignKey("auth.User", null=True, on_delete=models.SET_NULL)
    ''')
    pet = {a.name: a.type.name for a in model.get_class_by_name("Pet").attributes}
    assert pet["age"] == pet["chip"] == "int"
    assert sorted(analysis.left_out) == [
        "types the model does not have became text: Pet.tags (JSONField), Pet.vet (ForeignKey)",
        "validators, formats and numbers of decimals were left out: Pet.age, Pet.email"]


def test_the_defaults_of_django_and_pydantic_are_kept(tmp_path):
    _, model = _imported(tmp_path, '''
        class Ticket(models.Model):
            hours = models.IntegerField(default=2)
            open = models.BooleanField(default=True)
            created_at = models.DateTimeField(auto_now_add=True)
    ''')
    assert {a.name: a.default_value for a in model.get_class_by_name("Ticket").attributes} == {
        "hours": 2, "open": True, "created_at": None}
    analysis, model = _imported(tmp_path, '''
        class Ticket(BaseModel):
            title: str
            hours: int = 2
            rate: float = Field(1.5, ge=0)
            region: str = Field(default="EU")
            note: str | None = None
            size: int = Field(...)
            words: str = Field(default_factory=make)
    ''')
    assert {a.name: a.default_value for a in model.get_class_by_name("Ticket").attributes} == {
        "title": None, "hours": 2, "rate": 1.5, "region": "EU", "note": None, "size": None, "words": None}
    assert analysis.left_out == ["defaults that are computed, not a value, were left out: Ticket.words"]


def test_a_default_without_a_finite_value_is_named_and_does_not_stop_the_import(tmp_path):
    analysis, model = _imported(tmp_path, '''
        class Ticket(BaseModel):
            limit: float = 1e999
            floor: float = -1e999
            price: float = Decimal("Infinity")
            share: float = Decimal("NaN")
            rate: float = 1.5
    ''')
    assert {a.name: a.default_value for a in model.get_class_by_name("Ticket").attributes} == {
        "limit": None, "floor": None, "price": None, "share": None, "rate": 1.5}
    assert analysis.left_out == ["defaults that are computed, not a value, were left out: "
                                 "Ticket.limit, Ticket.floor, Ticket.price, Ticket.share"]


@pytest.mark.parametrize("annotation, many", [
    ('"list[Leaf]"', True), ('"List[Leaf]"', True), ('"Optional[list[Leaf]]"', True), ('Optional["list[Leaf]"]', True),
    ('"list[Leaf] | None"', True), ('list["Leaf"] | None', True), ('list["Leaf"]', True), ('"typing.List[Leaf]"', True),
    ('Sequence[Leaf] | None', True), ('"Leaf | None"', False), ('Optional["Leaf"]', False), ('"Leaf"', False),
])
def test_a_list_type_is_read_as_many_wherever_its_quotes_are(tmp_path, annotation, many):
    """Before: a list in quotes was one required object, and one followed by ``| None`` a text."""
    _, model = _imported(tmp_path, f'''
        @dataclass
        class Tree:
            name: str
            leaves: {annotation}

        @dataclass
        class Leaf:
            size: int
    ''')
    ends = [end for association in model.associations for end in association.ends if end.name == "leaves"]
    assert [(end.type.name, end.multiplicity.max > 1) for end in ends] == [("Leaf", many)]
    assert [a.name for a in model.get_class_by_name("Tree").attributes] == ["name"]


def test_relationships_name_both_ends_and_a_whole_owns_its_parts(tmp_path):
    """Before: ``reports`` was read as ``agents``, as neither relationship names its key or, in 2.0 style, its class."""
    analysis, model = _imported(tmp_path, '''
        class Agent(Base):
            __tablename__ = "agent"
            manager_id: Mapped[int | None] = mapped_column(ForeignKey("agent.id"))
            boss: Mapped["Agent | None"] = relationship(remote_side=[id], back_populates="reports")
            reports: Mapped[list["Agent"]] = relationship(back_populates="boss")
            handled: Mapped[list["Ticket"]] = relationship(back_populates="assignee")
            badge: Mapped["Badge"] = relationship(back_populates="holder")

        class Ticket(Base):
            __tablename__ = "ticket"
            agent_id: Mapped[int] = mapped_column(ForeignKey("agent.id", ondelete="CASCADE"))
            assignee: Mapped[Agent] = relationship(back_populates="handled")
            comments: Mapped[list["Comment"]] = relationship(back_populates="ticket", cascade="all, delete-orphan")

        class Comment(Base):
            __tablename__ = "comment"
            ticket_id: Mapped[int] = mapped_column(ForeignKey("ticket.id", ondelete="CASCADE"))
            ticket: Mapped[Ticket] = relationship(back_populates="comments")

        class Badge(Base):
            __tablename__ = "badge"
            agent_id: Mapped[int] = mapped_column(ForeignKey("agent.id"), unique=True)
            holder: Mapped[Agent] = relationship(back_populates="badge")
    ''')

    assert sorted(_ends(model)) == sorted(sorted(ends) for ends in (
        ["boss->Agent[0..1]", "reports->Agent[0..9999]"], ["assignee->Agent[1..1]", "handled->Ticket[0..9999]"],
        ["comments->Comment[0..9999]", "ticket->Ticket[1..1]"], ["badge->Badge[0..1]", "holder->Agent[1..1]"]))
    assert [end.name for a in model.associations for end in a.ends if end.is_composite] == ["ticket"]
    assert analysis.left_out == ["deletes that cascade to other objects were left out: Ticket.agent_id"]


def test_what_the_model_has_no_place_for_is_named(tmp_path):
    """Before: the import dropped all of it without a word."""
    analysis, _ = _imported(tmp_path, '''
        class Priority(enum.Enum):
            LOW = "low"

        class Ticket(Base):
            __tablename__ = "tickets"
            __table_args__ = (CheckConstraint("hours >= 0", name="ck"), UniqueConstraint("hours", "region"))
            hours = Column(Integer)
            region = Column(String(9))

            def __repr__(self):
                return ""

            @property
            def days(self):
                return self.hours / 24

        @app.post("/tickets")
        async def create():
            return {}

        @app.route("/old")
        def old():
            return {}
    ''')
    assert analysis.left_out == [
        "unique constraints over several columns were left out: Ticket (hours, region)",
        "check constraints were left out: Ticket (hours >= 0)",
        "properties and methods were left out: Ticket.days",
        "the values of enumeration literals were left out: Priority.LOW",
        "routes were left out: POST /tickets, /old",
        "table names were left out: the generated code makes a new database"]

    analysis, model = _imported(tmp_path, '''
        class Room(models.Model):
            name = models.CharField(max_length=9)
            floor = models.IntegerField()
            owner = models.ForeignKey("Owner", on_delete=models.CASCADE)

            class Meta:
                unique_together = (("name", "floor"),)
                constraints = [models.UniqueConstraint(fields=["name"], name="u"),
                               models.CheckConstraint(check=models.Q(floor__gte=0), name="floor_ok")]

        class Owner(models.Model):
            name = models.CharField(max_length=9)
    ''')
    assert [c.name for c in model.constraints] == ["Room_name_unique"]
    assert analysis.left_out == [
        "unique constraints over several columns were left out: Room (name, floor)",
        "check constraints were left out: Room (floor_ok)",
        "deletes that cascade to other objects were left out: Room.owner"]


def _digits(tmp_path, source):
    analysis, model = analyze_repository(_repo(tmp_path, {"app/models.py": textwrap.dedent(source)}))
    return analysis.left_out, {attribute.name: (attribute.precision, attribute.scale)
                               for cls in model.get_classes() for attribute in cls.attributes}


def test_the_digits_of_sqlalchemy_numbers_are_kept(tmp_path):
    """They were dropped without a word."""
    left_out, digits = _digits(tmp_path, '''
        class Book(Base):
            id = Column(Integer, primary_key=True)
            price = Column(Numeric(10, 2))
            rate: Mapped[Decimal] = mapped_column(DECIMAL(precision=8, scale=3))
            whole = Column(db.Numeric(5))
            plain = Column(Numeric)
            single = Column(Float(24))
            named = Column(Numeric(PRECISION, 2))
    ''')
    assert digits == {"price": (10, 2), "rate": (8, 3), "whole": (5, 0), "plain": (None, None), "single": (None, None),
                      "named": (None, None)}
    assert left_out == ["validators, formats and numbers of decimals were left out: Book.named"]


def test_a_default_with_more_digits_than_its_attribute_is_named(tmp_path):
    left_out, digits = _digits(tmp_path, '''
        class Book(Base):
            id = Column(Integer, primary_key=True)
            price = Column(Numeric(4, 2), default=100.5)
            fee = Column(Numeric(4, 2), default=10.5)
    ''')
    assert digits == {"price": (4, 2), "fee": (4, 2)}
    assert left_out == ["defaults with more digits than their attribute were left out: Book.price (100.5)"]


def test_the_digits_of_pydantic_numbers_are_kept(tmp_path):
    left_out, digits = _digits(tmp_path, '''
        class Book(BaseModel):
            price: Decimal = Field(max_digits=10, decimal_places=2)
            total: Decimal = Field(max_digits=10)
            pages: int = Field(ge=1)
    ''')
    assert digits == {"price": (10, 2), "total": (None, None), "pages": (None, None)}
    assert left_out == ["validators, formats and numbers of decimals were left out: Book.total"]


@pytest.mark.parametrize("generator", [SQLAlchemyGenerator, PydanticGenerator, DjangoGenerator])
def test_the_digits_of_the_code_besser_writes_come_back(tmp_path, generator):
    """A Django field with digits was not read at all."""
    if generator is DjangoGenerator:
        pytest.importorskip("django")
    book = Class("Book", attributes={Property("title", StringType), Property("price", FloatType, precision=10, scale=2),
                                     Property("whole", FloatType, precision=5), Property("plain", FloatType)})
    names = {"project_name": "site_", "app_name": "shop"} if generator is DjangoGenerator else {}
    generator(DomainModel("Shop", types={book}), output_dir=str(tmp_path), **names).generate()

    analysis, model = analyze_repository(str(tmp_path))

    [cls] = [cls for cls in model.get_classes() if cls.name == "Book"]
    assert {a.name: (a.type.name, a.precision, a.scale) for a in cls.attributes} == {
        "title": ("str", None, None), "price": ("float", 10, 2), "whole": ("float", 5, 0), "plain": ("float", None, None)}
    assert not any("decimals" in message for message in analysis.left_out)
