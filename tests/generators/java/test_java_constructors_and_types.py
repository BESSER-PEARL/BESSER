"""Subclass constructors and the types of attributes and methods compile, whatever the hierarchy."""

import subprocess

import pytest

from besser.BUML.metamodel.structural import (
    AnyType, BooleanType, Class, DateTimeType, DateType, DomainModel, FloatType, Generalization, IntegerType, Method,
    Parameter, Property, StringType, TimeDeltaType, TimeType,
)
from besser.generators.java_classes import JavaGenerator
from besser.generators.python_names import UnusableModelError


def _chain(*levels):
    """A model of classes that extend each other, from ``(name, attributes)`` pairs, root first."""
    classes = [Class(name, attributes=set(attributes)) for name, attributes in levels]
    return DomainModel("Chain", types=set(classes), generalizations={
        Generalization(general=parent, specific=child) for parent, child in zip(classes, classes[1:])})


def _sources(tmp_path, model):
    JavaGenerator(model, output_dir=str(tmp_path)).generate()
    return {path.stem: path.read_text(encoding="utf-8") for path in tmp_path.glob("*.java")}


def _compile(javac, folder):
    result = subprocess.run([javac, *map(str, folder.glob("*.java"))], capture_output=True, text=True, cwd=str(folder))
    assert result.returncode == 0, result.stderr


NAME, BREED, AGE = Property("name", StringType), Property("breed", StringType), Property("age", IntegerType)
BORN = Property("born", DateType)

HIERARCHIES = {
    # The subclass passed only its direct parent's own attributes, not what that parent's constructor takes.
    "three levels": ([("Animal", [NAME, BORN]), ("Dog", [BREED]), ("Puppy", [AGE])],
                     "public Puppy (int age, String breed, String name, LocalDate born)", "super(breed, name, born);"),
    # "super(" was never closed when the parent had no attributes.
    "empty root": ([("Animal", []), ("Dog", [BREED])], "public Dog (String breed)", "super();"),
    "empty middle": ([("Animal", [NAME]), ("Mammal", []), ("Dog", [BREED])],
                     "public Dog (String breed, String name)", "super(name);"),
    # A parent named by one letter was left out.
    "one letter": ([("A", [NAME]), ("B", [AGE])], "public B (int age, String name)", "super(name);"),
}


@pytest.mark.parametrize("levels, signature, call", HIERARCHIES.values(), ids=HIERARCHIES)
def test_a_subclass_calls_the_constructor_its_parent_has(tmp_path, levels, signature, call):
    """These hierarchies produced files that do not compile."""
    model = _chain(*levels)
    source = _sources(tmp_path, model)[levels[-1][0]]
    assert signature in source and call in source


@pytest.mark.parametrize("levels, signature, call", HIERARCHIES.values(), ids=HIERARCHIES)
def test_hierarchies_compile(tmp_path, javac, levels, signature, call):
    _sources(tmp_path, _chain(*levels))
    _compile(javac, tmp_path)


def _task():
    primitives = [StringType, IntegerType, FloatType, BooleanType, AnyType, TimeDeltaType]
    task = Class("Task", attributes={Property(f"a_{primitive.name}", primitive) for primitive in primitives})
    task.methods = {Method("due", type=DateType), Method("starts", type=TimeType),
                    Method("move", parameters=[Parameter("to", DateTimeType), Parameter("by", TimeDeltaType)])}
    return DomainModel("Plan", types={task})


def test_every_type_a_class_uses_is_a_java_type_and_imported(tmp_path):
    """``timedelta`` and ``any`` were written as they are, and only the types of attributes were imported:
    a method that returns a date failed with "cannot find symbol class LocalDate"."""
    source = _sources(tmp_path, _task())["Task"]
    assert "private Duration a_timedelta;" in source and "private Object a_any;" in source
    for name in ("LocalDate", "LocalDateTime", "LocalTime", "Duration"):
        assert source.count(f"import java.time.{name};") == 1


def test_every_type_compiles(tmp_path, javac):
    _sources(tmp_path, _task())
    _compile(javac, tmp_path)


def test_an_abstract_class_is_abstract(tmp_path):
    animal, dog = Class("Animal", is_abstract=True), Class("Dog")
    model = DomainModel("Zoo", types={animal, dog}, generalizations={Generalization(general=animal, specific=dog)})
    sources = _sources(tmp_path, model)
    assert "public abstract class Animal" in sources["Animal"] and "public class Dog extends Animal" in sources["Dog"]


def test_a_class_with_two_parents_is_refused(tmp_path):
    """``extends Flyer, Swimmer`` was written, which does not compile."""
    flyer, swimmer, duck = Class("Flyer"), Class("Swimmer"), Class("Duck")
    model = DomainModel("Birds", types={flyer, swimmer, duck}, generalizations={
        Generalization(general=flyer, specific=duck), Generalization(general=swimmer, specific=duck)})
    with pytest.raises(UnusableModelError, match="Class 'Duck' specializes 'Flyer' and 'Swimmer'"):
        JavaGenerator(model, output_dir=str(tmp_path)).generate()
