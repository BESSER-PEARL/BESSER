"""Classes called like a Java library type compile."""

import subprocess

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DateType, DomainModel, Enumeration, EnumerationLiteral, Multiplicity, Property,
    StringType, TimeDeltaType,
)
from besser.generators.java_classes import JavaGenerator


def _generate(tmp_path, types, associations):
    JavaGenerator(DomainModel("Shop", types=set(types), associations=set(associations)),
                  output_dir=str(tmp_path)).generate()
    return {path.stem: path.read_text(encoding="utf-8") for path in tmp_path.glob("*.java")}


def _compile(javac, tmp_path):
    done = subprocess.run([javac, "-d", str(tmp_path / "classes"), *map(str, tmp_path.glob("*.java"))],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr


def _list_of(first, second):
    """``first`` 1 -- * ``second``, both ways."""
    return BinaryAssociation(f"{first.name}_{second.name}", {
        Property(first.name.lower(), first, multiplicity=Multiplicity(1, 1)),
        Property(f"{second.name.lower()}s", second, multiplicity=Multiplicity(0, "*"))})


def _library_names():
    task = Class("Task", {Property("name", StringType), Property("lasts", TimeDeltaType), Property("due", DateType)})
    duration = Enumeration("Duration", {EnumerationLiteral("SHORT"), EnumerationLiteral("LONG")})
    task.attributes |= {Property("size", duration)}
    listing, bid, todo, array = Class("Listing"), Class("Bid"), Class("List"), Class("ArrayList")
    return [task, duration, listing, bid, todo, array], [
        _list_of(listing, bid), _list_of(todo, task), _list_of(array, todo)]


def test_a_class_called_like_a_collection(tmp_path):
    """``Listing`` was taken for a ``List``: its bids got ``addn(n n)``."""
    code = _generate(tmp_path, *_library_names())
    assert "private Listing listing;" in code["Bid"] and "public void setListing(Listing listing)" in code["Bid"]
    assert "private java.util.List<Task> tasks;" in code["List"]
    assert "new java.util.ArrayList<>()" in code["List"]
    assert "private java.time.Duration lasts;" in code["Task"] and "private Duration size;" in code["Task"]
    assert "import java.time.LocalDate;" in code["Task"]


def test_they_compile(tmp_path, javac):
    _generate(tmp_path, *_library_names())
    _compile(javac, tmp_path)
