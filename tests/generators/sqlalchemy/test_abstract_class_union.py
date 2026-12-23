"""An abstract class without a table is read as the union of its direct subclasses' tables.

    Shape (abstract)  <|-- Circle
                      <|-- Polygon  <|-- Square

SQLAlchemy added the table of Square too, so its row was counted twice, and loading one raised "No such
polymorphic_identity" or a missing ``color``: Polygon was not mapped as a concrete subclass once it had one itself.
"""
import json
import subprocess
import sys

from besser.BUML.metamodel.structural import Class, DomainModel, Generalization, IntegerType, Property, StringType
from besser.generators.sql_alchemy import SQLAlchemyGenerator

_READ = """
import json
import sql_alchemy as s
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import Session
engine = create_engine("sqlite://")
s.Base.metadata.create_all(engine)
with Session(engine) as session:
    session.add_all([s.Circle(color="a"), s.Polygon(color="b", sides=3), s.Square(color="c", sides=4, width=1)])
    session.commit()
with Session(engine) as session:
    shapes = session.query(s.Shape)
    print(json.dumps({
        "shapes": sorted([shape.color, type(shape).__name__] for shape in shapes),
        "count": shapes.count(),
        "tables": str(inspect(s.Shape).local_table.select()).count("UNION ALL") + 1,
        "polygons": sorted(polygon.color for polygon in session.query(s.Polygon)),
        "width": shapes.filter(s.Shape.color == "c").one().width}))
"""


def test_a_subclass_that_is_specialized_itself(tmp_path):
    """Overrides the private ``ConcreteBase._create_polymorphic_union``: when an upgrade of SQLAlchemy renames it,
    ``tables`` is 3 again."""
    shape = Class("Shape", is_abstract=True, attributes={Property("color", StringType)})
    circle, polygon = Class("Circle"), Class("Polygon", attributes={Property("sides", IntegerType)})
    square = Class("Square", attributes={Property("width", IntegerType)})
    model = DomainModel("Shapes", types={shape, circle, polygon, square}, generalizations={
        Generalization(shape, circle), Generalization(shape, polygon), Generalization(polygon, square)})

    SQLAlchemyGenerator(model, output_dir=str(tmp_path)).generate()
    run = subprocess.run([sys.executable, "-c", _READ], cwd=tmp_path, capture_output=True, text=True, timeout=120)

    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout.splitlines()[-1]) == {
        "shapes": [["a", "Circle"], ["b", "Polygon"], ["c", "Square"]], "count": 3, "tables": 2,
        "polygons": ["b", "c"], "width": 1}


def test_a_class_can_be_called_like_the_import_of_the_union(tmp_path):
    """Defined above the abstract class, it hid SQLAlchemy's Mapper and the module could not be imported."""
    mapper = Class("_Mapper", attributes={Property("label", StringType)})
    audited = Class("Audited", is_abstract=True, attributes={Property("author", StringType)})
    person, employee = Class("Person"), Class("Employee")
    model = DomainModel("Names", types={mapper, audited, person, employee}, generalizations={
        Generalization(audited, employee), Generalization(person, employee)})

    SQLAlchemyGenerator(model, output_dir=str(tmp_path)).generate()
    run = subprocess.run([sys.executable, "-c", """
import sql_alchemy as s
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
engine = create_engine("sqlite://")
s.Base.metadata.create_all(engine)
with Session(engine) as session:
    session.add_all([s.Employee(author="a"), s._Mapper(label="m")])
    session.commit()
    print([record.author for record in session.query(s.Audited)])
"""], cwd=tmp_path, capture_output=True, text=True, timeout=120)

    assert run.stdout.splitlines()[-1:] == ["['a']"], run.stderr
