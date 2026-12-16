"""A str attribute with a max_length becomes ``@Column(length = n)`` on the JPA entity."""

from pathlib import Path

from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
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
