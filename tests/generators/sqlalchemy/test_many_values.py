"""An attribute with several values (``tags: str [0..*]``) was a column for one."""

import importlib.util
import sys

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Multiplicity, Property, StringType
from besser.generators.sql_alchemy import SQLAlchemyGenerator


@pytest.fixture
def blog(tmp_path):
    many = Multiplicity(0, "*")
    post = Class("Post", attributes={Property("title", StringType), Property("tags", StringType, multiplicity=many),
                                     Property("sizes", IntegerType, multiplicity=many, default_value=[1, 2])})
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
