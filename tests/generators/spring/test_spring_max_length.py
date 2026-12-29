"""A str attribute with a max_length becomes ``@Column(length = n)`` on the JPA entity."""

from pathlib import Path

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, FloatType, IntegerType, Multiplicity, Property,
    StringType,
)
from besser.generators.spring import SpringBackendGenerator


def _entity(tmp_path, model) -> str:
    SpringBackendGenerator(model, output_dir=str(tmp_path)).generate()
    found = list(Path(tmp_path).rglob("Customer.java"))
    assert found, "Customer.java was not generated"
    return found[0].read_text(encoding="utf-8")


def test_max_length_is_written_on_the_column(tmp_path):
    customer = Class(name="Customer", attributes={
        Property(name="id", type=IntegerType, is_id=True),
        Property(name="name", type=StringType, max_length=50),
        Property(name="note", type=StringType),
    })
    code = _entity(tmp_path, DomainModel(name="Shop", types={customer}))
    assert '@Column(name = "name", length = 50, nullable = false)' in code
    assert '@Column(name = "note", nullable = false)' in code
    assert "length" not in code.split('name = "note"')[1].split("\n")[0]


def _controller_test(tmp_path, model, class_name) -> str:
    SpringBackendGenerator(model, output_dir=str(tmp_path)).generate()
    return next(Path(tmp_path).rglob(f"{class_name}ControllerTests.java")).read_text(encoding="utf-8")


@pytest.mark.parametrize("max_length, sample, updated", [
    (1, "s", "u"), (5, "sampl", "updat"), (6, "sample", "update"), (7, "sample", "updated"),
    (None, "sample", "updated"),
])
def test_the_generated_test_writes_texts_that_fit(tmp_path, max_length, sample, updated):
    """``room: str(5)`` was set to "sample", so the project's own test failed."""
    booking = Class("Booking", {Property("id", IntegerType, is_id=True),
                                Property("room", StringType, max_length=max_length)})
    java = _controller_test(tmp_path, DomainModel("Hotel", types={booking}), "Booking")

    assert f'entity.setRoom("{sample}");' in java
    assert f'changed.setRoom("{updated}");' in java
    assert f'assertEquals("{updated}", read(stored).getRoom());' in java


@pytest.mark.parametrize("max_length, cut", [(6, ".substring(0, 6)"), (36, ""), (None, "")])
def test_the_key_of_a_linked_object_fits(tmp_path, max_length, cut):
    """A key ``code: str(6)`` got a UUID of 36 characters."""
    room = Class("Room", {Property("code", StringType, is_id=True, max_length=max_length)})
    guest = Class("Guest", {Property("id", IntegerType, is_id=True)})
    ends = {Property("rooms", room, multiplicity=Multiplicity(0, "*")),
            Property("guests", guest, multiplicity=Multiplicity(0, "*"))}
    stays = BinaryAssociation("stays", ends)
    stay = AssociationClass("Stay", {Property("id", IntegerType, is_id=True)}, stays)
    java = _controller_test(tmp_path, DomainModel("Hotel", types={room, guest, stay}, associations={stays}), "Stay")

    assert f"entity.setCode(java.util.UUID.randomUUID().toString(){cut});" in java


def test_precision_and_scale_are_written_on_the_column(tmp_path):
    """A float with a precision is a DECIMAL(p, s) column; the Java type stays Double."""
    customer = Class(name="Customer", attributes={
        Property(name="id", type=IntegerType, is_id=True),
        Property(name="balance", type=FloatType, precision=10, scale=2),
        Property(name="count", type=FloatType, precision=4),
        Property(name="ratio", type=FloatType),
    })
    code = _entity(tmp_path, DomainModel(name="Shop", types={customer}))
    assert '@Column(name = "balance", columnDefinition = "DECIMAL(10, 2)", nullable = false)' in code
    assert '@Column(name = "count", columnDefinition = "DECIMAL(4, 0)", nullable = false)' in code
    assert '@Column(name = "ratio", nullable = false)' in code
    assert "Double balance;" in code


@pytest.mark.parametrize("precision, scale, sample", [
    (10, 2, "1.5"), (2, 0, "1.0"), (3, 3, "0.5"), (None, None, "1.5"),
])
def test_the_generated_test_writes_floats_that_fit(tmp_path, precision, scale, sample):
    booking = Class("Booking", {Property("id", IntegerType, is_id=True),
                                Property("price", FloatType, precision=precision, scale=scale)})
    java = _controller_test(tmp_path, DomainModel("Hotel", types={booking}), "Booking")
    assert f"entity.setPrice({sample});" in java
