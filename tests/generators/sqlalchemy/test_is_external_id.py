"""Tests that `is_id` / `is_external_id` flow through the SQLAlchemy generator.

Covers the `is_id` work merged via PR #486 and the `is_external_id` work
added on top (issues #230, #225, and #108's UNIQUE-attribute ask).

We import the generated module and verify the schema via
``sqlalchemy.inspect`` — cheaper and more reliable than regexing strings.
"""

import importlib.util
import os
import sys

import pytest
from sqlalchemy import create_engine, inspect

from besser.BUML.metamodel.structural import (
    Class, DomainModel, IntegerType, Property, StringType,
)
from besser.generators.sql_alchemy import SQLAlchemyGenerator


def _import_generated(model: DomainModel, tmpdir, module_name: str, **generate_kwargs):
    """Render the generator and import the file directly — importing the
    generated module must be side-effect free (table creation is gated behind
    ``if __name__ == "__main__":``), so nothing touches disk."""
    output_dir = tmpdir.mkdir(module_name)
    SQLAlchemyGenerator(model=model, output_dir=str(output_dir)).generate(dbms="sqlite", **generate_kwargs)
    path = os.path.join(str(output_dir), "sql_alchemy.py")

    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _shop_model_with_isbn_external_id() -> DomainModel:
    """Book class with surrogate PK + `isbn` as external id + `title` plain."""
    book = Class(name="Book")
    book.attributes = {
        Property(name="id", type=IntegerType, is_id=True),
        Property(name="isbn", type=StringType, is_external_id=True),
        Property(name="title", type=StringType),
    }
    model = DomainModel(name="Shop")
    model.add_type(book)
    return model


def test_external_id_becomes_unique_column(tmpdir):
    """An `is_external_id` attribute must map to a column with a UNIQUE
    constraint while the `is_id` attribute remains the primary key."""
    model = _shop_model_with_isbn_external_id()
    module = _import_generated(model, tmpdir, "external_id_module")

    engine = create_engine("sqlite:///:memory:")
    module.Base.metadata.create_all(engine)

    insp = inspect(engine)
    columns = {c["name"]: c for c in insp.get_columns("book")}

    # Primary key is 'id', not 'isbn'
    pk = insp.get_pk_constraint("book")
    assert pk["constrained_columns"] == ["id"]

    # 'isbn' carries a UNIQUE constraint, 'title' does not.
    unique_columns = {
        col
        for uq in insp.get_unique_constraints("book")
        for col in uq["column_names"]
    }
    assert "isbn" in unique_columns
    assert "title" not in unique_columns
    assert "id" not in unique_columns  # PK already implies uniqueness

    # Non-PK, non-external-id columns are still nullable=False by default
    # (they're not optional in the model).
    assert columns["title"]["nullable"] is False


def test_external_id_engine_round_trip(tmpdir):
    """Beyond schema introspection, the generated classes must actually work:
    inserting two rows with the same external id must raise IntegrityError."""
    model = _shop_model_with_isbn_external_id()
    module = _import_generated(model, tmpdir, "external_id_integrity_module")

    engine = create_engine("sqlite:///:memory:")
    module.Base.metadata.create_all(engine)

    from sqlalchemy.exc import IntegrityError
    from sqlalchemy.orm import Session

    with Session(engine) as session:
        session.add(module.Book(id=1, isbn="978-1", title="First"))
        session.add(module.Book(id=2, isbn="978-2", title="Second"))
        session.commit()

    # Second session: reuse ISBN — must violate UNIQUE
    with Session(engine) as session:
        session.add(module.Book(id=3, isbn="978-1", title="Duplicate"))
        with pytest.raises(IntegrityError):
            session.commit()


def test_non_default_is_id_attribute_becomes_primary_key(tmpdir):
    """Regression for PR #486: marking a non-`id`-named attribute as
    `is_id=True` must make it the primary key — not the auto-surrogate."""
    book = Class(name="Book")
    book.attributes = {
        Property(name="isbn", type=StringType, is_id=True),
        Property(name="title", type=StringType),
    }
    model = DomainModel(name="Shop")
    model.add_type(book)

    module = _import_generated(model, tmpdir, "is_id_as_pk_module")

    engine = create_engine("sqlite:///:memory:")
    module.Base.metadata.create_all(engine)

    pk = inspect(engine).get_pk_constraint("book")
    assert pk["constrained_columns"] == ["isbn"]


# ---------------------------------------------------------------------------
# Several external ids form ONE key: unique as a combination, not each alone.
# ---------------------------------------------------------------------------

def _generate_code(model: DomainModel, tmpdir, name: str, **kwargs) -> str:
    output_dir = tmpdir.mkdir(name)
    SQLAlchemyGenerator(model=model, output_dir=str(output_dir)).generate(dbms="sqlite", **kwargs)
    with open(os.path.join(str(output_dir), "sql_alchemy.py"), encoding="utf-8") as f:
        return f.read()


def _edition_model() -> DomainModel:
    """Edition identified by its title together with its year."""
    edition = Class(name="Edition")
    edition.attributes = {
        Property(name="year", type=IntegerType, is_external_id=True),
        Property(name="title", type=StringType, is_external_id=True),
        Property(name="pages", type=IntegerType),
    }
    model = DomainModel(name="Shop")
    model.add_type(edition)
    return model


def _unique_sets(engine, table: str) -> set:
    insp = inspect(engine)
    return {tuple(uq["column_names"]) for uq in insp.get_unique_constraints(table)}


def test_two_external_ids_form_one_composite_unique_key(tmpdir):
    code = _generate_code(_edition_model(), tmpdir, "composite_code")
    assert '__table_args__ = (\n        _UniqueConstraint("title", "year", name="uq_edition_title_year"),\n    )' in code
    assert "title: Mapped_[str] = mapped_column(String_(255))" in code
    assert "year: Mapped_[int] = mapped_column(Integer_)" in code
    assert "unique=True" not in code


def test_composite_external_id_allows_shared_values_and_refuses_the_same_pair(tmpdir):
    from sqlalchemy.exc import IntegrityError
    from sqlalchemy.orm import Session

    module = _import_generated(_edition_model(), tmpdir, "composite_external_id_module")
    engine = create_engine("sqlite:///:memory:")
    module.Base.metadata.create_all(engine)
    assert _unique_sets(engine, "edition") == {("title", "year")}

    with Session(engine) as session:
        session.add_all([
            module.Edition(title="Atlas", year=2020, pages=1),
            module.Edition(title="Botany", year=2020, pages=1),
            module.Edition(title="Atlas", year=2021, pages=1),
        ])
        session.commit()
    with Session(engine) as session:
        session.add(module.Edition(title="Atlas", year=2020, pages=2))
        with pytest.raises(IntegrityError):
            session.commit()


def test_single_external_id_keeps_its_unique_column(tmpdir):
    code = _generate_code(_shop_model_with_isbn_external_id(), tmpdir, "single_code")
    assert "isbn: Mapped_[str] = mapped_column(String_(255), unique=True)" in code
    assert "__table_args__" not in code


def test_primary_key_is_left_out_of_the_external_id_key(tmpdir):
    """A primary key that is also an external id is unique already: the key is the other external ids."""
    edition = Class(name="Edition")
    edition.attributes = {
        Property(name="code", type=StringType, is_id=True, is_external_id=True),
        Property(name="year", type=IntegerType, is_external_id=True),
    }
    model = DomainModel(name="Shop")
    model.add_type(edition)
    code = _generate_code(model, tmpdir, "pk_in_key")
    assert "year: Mapped_[int] = mapped_column(Integer_, unique=True)" in code
    assert "__table_args__" not in code

    edition.add_attribute(Property(name="title", type=StringType, is_external_id=True))
    code = _generate_code(model, tmpdir, "pk_in_composite_key")
    assert '_UniqueConstraint("title", "year", name="uq_edition_title_year"),' in code
    assert "unique=True" not in code


def test_composite_external_id_joins_check_constraints_in_one_table_args(tmpdir):
    from besser.BUML.metamodel.structural import Constraint

    model = _edition_model()
    edition = model.get_class_by_name("Edition")
    model.constraints = {Constraint(name="positivePages", context=edition,
                                    expression="context Edition inv: self.pages > 0", language="OCL")}
    code = _generate_code(model, tmpdir, "with_checks", ocl_check_constraints=True)
    assert code.count("__table_args__") == 1
    assert '_UniqueConstraint("title", "year", name="uq_edition_title_year"),' in code
    assert 'name="ck_edition_positivepages"' in code

    module = _import_generated(model, tmpdir, "composite_with_checks_module", ocl_check_constraints=True)
    constraint_types = {type(c).__name__ for c in module.Base.metadata.tables["edition"].constraints}
    assert {"UniqueConstraint", "CheckConstraint"} <= constraint_types


def test_composite_external_id_on_association_class_keeps_the_endpoint_pair(tmpdir):
    from besser.BUML.metamodel.structural import AssociationClass, BinaryAssociation, Multiplicity

    book = Class(name="Book", attributes={Property(name="pages", type=IntegerType)})
    reader = Class(name="Reader", attributes={Property(name="nickname", type=StringType)})
    reads = BinaryAssociation(name="reads", ends={
        Property(name="book", type=book, multiplicity=Multiplicity(0, "*")),
        Property(name="reader", type=reader, multiplicity=Multiplicity(0, "*")),
    })
    loan = AssociationClass(name="Loan", association=reads, attributes={
        Property(name="code", type=StringType, is_id=True),
        Property(name="branch", type=StringType, is_external_id=True),
        Property(name="number", type=IntegerType, is_external_id=True),
    })
    model = DomainModel(name="Lib", types={book, reader, loan}, associations={reads})
    code = _generate_code(model, tmpdir, "assoc_class")
    assert code.count("__table_args__") == 1
    assert '_UniqueConstraint("book_id", "reader_id"),' in code
    assert '_UniqueConstraint("branch", "number", name="uq_loan_branch_number"),' in code

    module = _import_generated(model, tmpdir, "composite_assoc_class_module")
    engine = create_engine("sqlite:///:memory:")
    module.Base.metadata.create_all(engine)
    assert _unique_sets(engine, "loan") == {("book_id", "reader_id"), ("branch", "number")}


def test_parent_and_child_external_ids_are_each_their_own_key(tmpdir):
    """Inherited external ids are the parent's key; the child's own are its key, unique in its table."""
    from sqlalchemy.exc import IntegrityError
    from sqlalchemy.orm import Session
    from besser.BUML.metamodel.structural import Generalization

    vehicle = Class(name="Vehicle", attributes={Property(name="code", type=StringType, is_external_id=True)})
    car = Class(name="Car", attributes={Property(name="vin", type=StringType, is_external_id=True)})
    model = DomainModel(name="Fleet", types={vehicle, car},
                        generalizations={Generalization(general=vehicle, specific=car)})
    code = _generate_code(model, tmpdir, "joined")
    assert "code: Mapped_[str] = mapped_column(String_(255), unique=True)" in code
    assert "vin: Mapped_[str] = mapped_column(String_(255), unique=True)" in code

    module = _import_generated(model, tmpdir, "joined_external_id_module")
    engine = create_engine("sqlite:///:memory:")
    module.Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add_all([module.Car(code="A", vin="V1"), module.Car(code="B", vin="V1")])
        with pytest.raises(IntegrityError):
            session.commit()


def test_each_level_of_a_hierarchy_keeps_its_own_key(tmpdir):
    from besser.BUML.metamodel.structural import Generalization

    group = Class(name="Group", attributes={Property(name="code", type=StringType, is_external_id=True)})
    part = Class(name="Part", attributes={Property(name="name", type=StringType, is_external_id=True)})
    unit = Class(name="Unit", attributes={Property(name="serial", type=StringType, is_external_id=True),
                                          Property(name="batch", type=IntegerType, is_external_id=True)})
    model = DomainModel(name="Stock", types={group, part, unit}, generalizations={
        Generalization(general=group, specific=part), Generalization(general=part, specific=unit)})
    module = _import_generated(model, tmpdir, "three_level_external_id_module")
    engine = create_engine("sqlite:///:memory:")
    module.Base.metadata.create_all(engine)
    assert _unique_sets(engine, "group") == {("code",)}
    assert _unique_sets(engine, "part") == {("name",)}
    assert _unique_sets(engine, "unit") == {("batch", "serial")}


def test_composite_external_id_of_a_tableless_parent_is_enforced_in_each_child_table(tmpdir):
    """An abstract root without associations maps as AbstractConcreteBase: its
    columns are copied into each child's table, and so is its key, next to the child's own."""
    from besser.BUML.metamodel.structural import Generalization

    item = Class(name="Item", is_abstract=True, attributes={
        Property(name="code", type=StringType, is_external_id=True),
        Property(name="year", type=IntegerType, is_external_id=True),
    })
    book = Class(name="Book", attributes={Property(name="pages", type=IntegerType)})
    disc = Class(name="Disc", attributes={Property(name="minutes", type=IntegerType, is_external_id=True)})
    model = DomainModel(name="Shop", types={item, book, disc}, generalizations={
        Generalization(general=item, specific=book), Generalization(general=item, specific=disc)})
    code = _generate_code(model, tmpdir, "concrete")
    assert '_UniqueConstraint("code", "year", name="uq_book_code_year"),' in code
    assert '_UniqueConstraint("code", "year", name="uq_disc_code_year"),' in code
    assert "minutes: Mapped_[int] = mapped_column(Integer_, unique=True)" in code

    module = _import_generated(model, tmpdir, "concrete_external_id_module")
    engine = create_engine("sqlite:///:memory:")
    module.Base.metadata.create_all(engine)
    assert _unique_sets(engine, "book") == {("code", "year")}
    assert _unique_sets(engine, "disc") == {("code", "year"), ("minutes",)}


def _book_keyed_by_title_and_author(author_end_max) -> DomainModel:
    """Book(title, author) as external ids, where ``author`` is also an association end."""
    from besser.BUML.metamodel.structural import BinaryAssociation, Multiplicity

    author = Class(name="Author", attributes={Property(name="name", type=StringType)})
    book = Class(name="Book", attributes={Property(name="title", type=StringType, is_external_id=True),
                                          Property(name="author", type=StringType, is_external_id=True)})
    wrote = BinaryAssociation(name="wrote", ends={
        Property(name="author", type=author, multiplicity=Multiplicity(1, author_end_max)),
        Property(name="books", type=book, multiplicity=Multiplicity(0, "*"))})
    return DomainModel(name="Lib", types={author, book}, associations={wrote})


def test_external_id_named_like_a_to_one_end_is_its_foreign_key_in_the_key(tmpdir):
    from sqlalchemy.exc import IntegrityError
    from sqlalchemy.orm import Session

    model = _book_keyed_by_title_and_author(1)
    code = _generate_code(model, tmpdir, "fk_member")
    assert '_UniqueConstraint("author_id", "title", name="uq_book_author_id_title"),' in code
    assert "unique=True" not in code

    module = _import_generated(model, tmpdir, "fk_member_module")
    engine = create_engine("sqlite:///:memory:")
    module.Base.metadata.create_all(engine)
    with Session(engine) as session:
        first, second = module.Author(name="x"), module.Author(name="y")
        session.add_all([module.Book(title="T", author=first), module.Book(title="T", author=second)])
        session.commit()
        session.add(module.Book(title="T", author=first))
        with pytest.raises(IntegrityError):
            session.commit()


def test_key_whose_member_has_no_column_is_not_shrunk(tmpdir):
    """``author`` is a to-many end here: the key cannot be enforced, and enforcing
    ``title`` alone would refuse records the key allows."""
    code = _generate_code(_book_keyed_by_title_and_author("*"), tmpdir, "no_column_member")
    assert "unique=True" not in code
    assert "_UniqueConstraint(" not in code.split("# Tables definition\n", 1)[1]


def test_composite_constraint_names_are_capped_and_never_collide(tmpdir):
    classes = {
        Class(name="A_b", attributes={Property(name="c", type=StringType, is_external_id=True),
                                      Property(name="d", type=StringType, is_external_id=True)}),
        Class(name="A", attributes={Property(name="b_c", type=StringType, is_external_id=True),
                                    Property(name="d", type=StringType, is_external_id=True)}),
        Class(name="AVeryLongClassNameForTesting", attributes={
            Property(name="firstIdentifyingAttribute", type=StringType, is_external_id=True),
            Property(name="secondIdentifyingAttribute", type=StringType, is_external_id=True)}),
    }
    module = _import_generated(DomainModel(name="Names", types=classes), tmpdir, "names_module")
    names = [c.name for table in module.Base.metadata.tables.values()
             for c in table.constraints if type(c).__name__ == "UniqueConstraint"]
    assert len(names) == 3 and len(set(names)) == 3
    assert all(len(name) <= 30 for name in names)


# ---------------------------------------------------------------------------
# An attribute unique on its own besides the key: <Class>.allInstances()->isUnique(<attribute>)
# ---------------------------------------------------------------------------

def _unique_rule(cls: Class, body: str, name: str = "uniqueRule"):
    from besser.BUML.metamodel.structural import Constraint
    return Constraint(name=name, context=cls, expression=f"context {cls.name} inv {name}: {body}", language="OCL")


def _customer_model(*rules: str) -> DomainModel:
    """Customer keyed by region and number together, with a login and a nickname of its own."""
    customer = Class(name="Customer", attributes={
        Property(name="region", type=StringType, is_external_id=True),
        Property(name="number", type=IntegerType, is_external_id=True),
        Property(name="login", type=StringType),
        Property(name="nickname", type=StringType),
    })
    model = DomainModel(name="Shop", types={customer})
    model.constraints = {_unique_rule(customer, body, f"rule{index}") for index, body in enumerate(rules)}
    return model


def test_unique_invariant_makes_its_attribute_a_unique_column(tmpdir):
    from sqlalchemy.exc import IntegrityError
    from sqlalchemy.orm import Session

    model = _customer_model("Customer.allInstances()->isUnique(login)")
    code = _generate_code(model, tmpdir, "unique_rule_code")
    assert "login: Mapped_[str] = mapped_column(String_(255), unique=True)" in code
    assert "nickname: Mapped_[str] = mapped_column(Text_()" in code
    assert '_UniqueConstraint("number", "region", name="uq_customer_number_region"),' in code

    module = _import_generated(model, tmpdir, "unique_rule_module")
    engine = create_engine("sqlite:///:memory:")
    module.Base.metadata.create_all(engine)
    assert _unique_sets(engine, "customer") == {("login",), ("number", "region")}
    with Session(engine) as session:
        session.add_all([module.Customer(region="N", number=1, login="ann", nickname="x"),
                         module.Customer(region="N", number=2, login="bob", nickname="x")])
        session.commit()
        session.add(module.Customer(region="S", number=9, login="ann", nickname="y"))
        with pytest.raises(IntegrityError):
            session.commit()


def test_unique_invariant_on_an_attribute_already_unique_adds_nothing(tmpdir):
    book = Class(name="Book", attributes={
        Property(name="code", type=StringType, is_id=True),
        Property(name="isbn", type=StringType, is_external_id=True),
    })
    model = DomainModel(name="Shop", types={book})
    model.constraints = {_unique_rule(book, "Book.allInstances()->isUnique(isbn)", "byIsbn"),
                         _unique_rule(book, "Book.allInstances()->isUnique(code)", "byCode")}
    module = _import_generated(model, tmpdir, "unique_rule_already_unique_module")
    engine = create_engine("sqlite:///:memory:")
    module.Base.metadata.create_all(engine)
    assert _unique_sets(engine, "book") == {("isbn",)}
    assert inspect(engine).get_pk_constraint("book")["constrained_columns"] == ["code"]


@pytest.mark.parametrize("body", [
    "Customer.allInstances()->isUnique(login) and Customer.allInstances()->isUnique(nickname)",
    "self.allInstances()->isUnique(login)",
    "Customer.allInstances()->size() < 100",
])
def test_other_rules_add_no_unique_column(tmpdir, body):
    code = _generate_code(_customer_model(body), tmpdir, "other_rule")
    assert "unique=True" not in code


def test_unique_invariant_lives_on_the_table_that_holds_the_column(tmpdir):
    """Joined inheritance: the parent's rule constrains the parent table; a child's rule on an
    inherited attribute would constrain only some rows of that table, so it is not enforced."""
    from besser.BUML.metamodel.structural import Generalization

    vehicle = Class(name="Vehicle", attributes={Property(name="plate", type=StringType),
                                                Property(name="color", type=StringType)})
    car = Class(name="Car", attributes={Property(name="vin", type=StringType)})
    model = DomainModel(name="Fleet", types={vehicle, car},
                        generalizations={Generalization(general=vehicle, specific=car)})
    model.constraints = {_unique_rule(vehicle, "Vehicle.allInstances()->isUnique(plate)", "byPlate"),
                         _unique_rule(car, "Car.allInstances()->isUnique(vin)", "byVin"),
                         _unique_rule(car, "Car.allInstances()->isUnique(color)", "byColor")}
    module = _import_generated(model, tmpdir, "unique_rule_joined_module")
    engine = create_engine("sqlite:///:memory:")
    module.Base.metadata.create_all(engine)
    assert _unique_sets(engine, "vehicle") == {("plate",)}
    assert _unique_sets(engine, "car") == {("vin",)}


def test_unique_invariant_of_a_tableless_parent_is_not_enforced(tmpdir):
    """Its instances are spread over its children's tables: a unique column in each would
    still allow the same value in two of them."""
    from besser.BUML.metamodel.structural import Generalization

    item = Class(name="Item", is_abstract=True, attributes={Property(name="code", type=StringType)})
    book = Class(name="Book", attributes={Property(name="pages", type=IntegerType)})
    model = DomainModel(name="Shop", types={item, book},
                        generalizations={Generalization(general=item, specific=book)})
    model.constraints = {_unique_rule(item, "Item.allInstances()->isUnique(code)")}
    assert "unique=True" not in _generate_code(model, tmpdir, "unique_rule_tableless")


def test_models_without_unique_invariants_generate_the_same_code(tmpdir):
    """The unique invariants are read whatever ``ocl_check_constraints`` says; other rules change nothing."""
    plain = _generate_code(_customer_model(), tmpdir, "no_rule")
    other = _generate_code(_customer_model("Customer.allInstances()->size() < 100"), tmpdir, "size_rule")
    assert plain == other
