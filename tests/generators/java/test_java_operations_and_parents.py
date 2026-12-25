"""An operation that is an accessor is written once, and a class with two parents is refused."""

import subprocess

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, FloatType, Generalization, IntegerType, Method, Multiplicity, Parameter,
    Property, StringType,
)
from besser.generators.java_classes import JavaGenerator
from besser.generators.python_names import UnusableModelError


def _account():
    task = Class("Task")
    account = Class("Account", {Property("name", StringType), Property("balance", FloatType)}, methods={
        Method("getName", type=StringType), Method("setName", parameters=[Parameter("value", StringType)]),
        Method("setBalance", parameters=[Parameter("text", StringType)]),
        Method("addTask", parameters=[Parameter("title", StringType), Parameter("hours", IntegerType)])})
    return DomainModel("Work", types={task, account}, associations={BinaryAssociation("Does", {
        Property("account", account, multiplicity=Multiplicity(1, 1)),
        Property("tasks", task, multiplicity=Multiplicity(0, "*"))})})


def test_an_operation_that_is_an_accessor_is_written_once(tmp_path):
    """One of the same name with other parameters is a method of its own."""
    JavaGenerator(_account(), output_dir=str(tmp_path)).generate()
    code = (tmp_path / "Account.java").read_text(encoding="utf-8")
    assert code.count("getName(") == code.count("setName(") == 1
    assert "public void setBalance(String text)" in code and "public void setBalance(float balance)" in code
    assert "public void addTask(String title, int hours)" in code and "public void addTask(Task task)" in code


def test_the_accessors_compile(tmp_path, javac):
    JavaGenerator(_account(), output_dir=str(tmp_path)).generate()
    done = subprocess.run([javac, "-d", str(tmp_path / "classes"), *map(str, tmp_path.glob("*.java"))],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr


def test_two_parents_are_refused(tmp_path):
    runner, swimmer, athlete = Class("Runner"), Class("Swimmer"), Class("Athlete")
    model = DomainModel("Sport", types={runner, swimmer, athlete}, generalizations={
        Generalization(general=runner, specific=athlete), Generalization(general=swimmer, specific=athlete)})
    with pytest.raises(UnusableModelError, match="Class 'Athlete' specializes 'Runner' and 'Swimmer'"):
        JavaGenerator(model, output_dir=str(tmp_path)).generate()
    assert not list(tmp_path.iterdir())
