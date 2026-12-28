"""An attribute with several values (``tags: str [0..*]``) was a column for one."""

import importlib.util
import sys
from contextlib import contextmanager
from datetime import timedelta

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from besser.BUML.metamodel.structural import (
    BooleanType, Class, DomainModel, IntegerType, Multiplicity, Property, StringType, TimeDeltaType,
)
from besser.generators.sql_alchemy import SQLAlchemyGenerator

MANY = Multiplicity(0, "*")


@contextmanager
def opened(tmp_path, *attributes):
    """The module generated for a class ``Post`` with these attributes, and a session on its empty database."""
    post = Class("Post", attributes={Property("title", StringType), *attributes})
    SQLAlchemyGenerator(DomainModel("Blog", types={post}), output_dir=str(tmp_path)).generate()
    spec = importlib.util.spec_from_file_location("many_values_module", tmp_path / "sql_alchemy.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    engine = create_engine("sqlite://")
    module.Base.metadata.create_all(engine)
    with Session(engine) as session:
        yield module, session
    del sys.modules[spec.name]


@pytest.fixture
def blog(tmp_path):
    with opened(tmp_path, Property("tags", StringType, multiplicity=MANY),
                Property("sizes", IntegerType, multiplicity=MANY, default_value=[1, 2])) as module_and_session:
        yield module_and_session


def test_a_change_inside_the_list_is_saved(blog):
    module, session = blog
    post = module.Post(title="a", tags=["new"])
    session.add(post)
    session.commit()
    post.tags.append("red")
    session.commit()
    session.expire_all()
    assert (post.tags, post.sizes) == (["new", "red"], [1, 2])


@pytest.mark.parametrize("sizes", ["INTEGER", "TEXT"])
def test_what_an_earlier_version_saved_is_read_as_a_list(blog, sizes):
    """Its column was one of numbers, which a person may have changed to text."""
    module, session = blog
    session.execute(text("DROP TABLE post"))
    session.execute(text(f"CREATE TABLE post (id INTEGER PRIMARY KEY, title TEXT, tags TEXT, sizes {sizes})"))
    session.execute(text("INSERT INTO post (title, tags, sizes) VALUES ('old', '12', '7'), ('none', NULL, NULL)"))
    old, none = session.query(module.Post).order_by(module.Post.id)
    assert (old.tags, old.sizes, none.tags) == (["12"], [7], [])


def test_a_model_without_such_an_attribute_has_no_column_type_for_it(tmp_path):
    post = Class("Post", attributes={Property("title", StringType)})
    SQLAlchemyGenerator(DomainModel("Blog", types={post}), output_dir=str(tmp_path)).generate()
    assert "_Several" not in (tmp_path / "sql_alchemy.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("saved, read", [
    ("1970-01-01 00:01:00.000000", timedelta(minutes=1)),
    ("1969-12-31 23:00:00.000000", timedelta(hours=-1)),
    ("01:30:00.5", timedelta(hours=1, minutes=30, seconds=0.5)),
    ("-1 days +23:59:00", timedelta(minutes=-1)),
    ("-01:00:00", timedelta(hours=-1)),
    ("3 days", timedelta(days=3)),
])
def test_a_duration_saved_before_is_read(tmp_path, saved, read):
    with opened(tmp_path, Property("lengths", TimeDeltaType, multiplicity=MANY)) as (module, session):
        session.execute(text("INSERT INTO post (title, lengths) VALUES ('old', :saved)"), {"saved": saved})
        session.add(module.Post(title="new", lengths=[read]))
        assert [post.lengths for post in session.query(module.Post)] == [[read], [read]]


def test_a_truth_value_saved_before_is_read(tmp_path):
    with opened(tmp_path, Property("flags", BooleanType, multiplicity=MANY)) as (module, session):
        session.execute(text("DROP TABLE post"))
        session.execute(text("CREATE TABLE post (id INTEGER PRIMARY KEY, title TEXT, flags BOOLEAN)"))
        session.execute(text("INSERT INTO post (title, flags) VALUES ('yes', 1), ('no', 0)"))
        flags = [post.flags for post in session.query(module.Post).order_by(module.Post.id)]
        assert flags == [[True], [False]] and flags[0][0] is True


def test_an_attribute_may_be_called_list(tmp_path):
    with opened(tmp_path, Property("list", StringType, multiplicity=MANY),
                Property("tags", StringType, multiplicity=MANY)) as (module, session):
        session.add(module.Post(title="a"))
        session.commit()
        post = session.query(module.Post).one()
        assert (post.list, post.tags) == ([], [])
