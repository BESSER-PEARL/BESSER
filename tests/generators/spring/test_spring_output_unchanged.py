"""A model without behaviour-bearing methods generates the same project files as before #897/#898.

``snapshots/spring_project_sha256.json`` holds the sha256 of every file the generator wrote for
:func:`baseline_model` before the state-machine methods (#897) and the controller tests (#898) were added.
Each of those files must keep its bytes; the only files allowed beside them are the generated controller
tests. To refresh the snapshot after an intended change, from the repository root:
``PYTHONPATH=. python tests/generators/spring/test_spring_output_unchanged.py``.
"""

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

from besser.BUML.metamodel.structural import (
    BinaryAssociation, BooleanType, Class, DateTimeType, DateType, DomainModel, Enumeration, EnumerationLiteral,
    FloatType, Generalization, IntegerType, Method, Multiplicity, Parameter, Property, StringType, TimeDeltaType,
    TimeType,
)
from besser.generators.spring import SpringBackendGenerator

SNAPSHOT = Path(__file__).parent / "snapshots" / "spring_project_sha256.json"
TEST_SOURCES = "src/test/java/com/example/library/"


def baseline_model() -> DomainModel:
    """Every feature the generator maps, and methods with no body (implementation type NONE)."""
    genre = Enumeration("Genre", {EnumerationLiteral("NOVEL"), EnumerationLiteral("ESSAY")})
    person = Class("Person", is_abstract=True)
    person.attributes = {Property("id", IntegerType, is_id=True), Property("name", StringType)}
    author = Class("Author")
    author.attributes = {Property("email", StringType, is_optional=True), Property("born", DateType),
                         Property("nicknames", StringType, multiplicity=Multiplicity(0, "*"))}
    author.methods = {Method("describe", type=StringType),
                      Method("rename", parameters=[Parameter("newName", StringType)])}
    library = Class("Library")
    library.attributes = {Property("name", StringType), Property("opensAt", TimeType),
                          Property("open", BooleanType, default_value=True)}
    book = Class("Book")
    book.attributes = {Property("isbn", StringType, is_id=True), Property("title", StringType),
                       Property("pages", IntegerType, default_value=100), Property("price", FloatType),
                       Property("genre", genre, default_value="NOVEL"), Property("added", DateTimeType),
                       Property("loan", TimeDeltaType, is_optional=True)}
    holds = BinaryAssociation("Holds", {Property("library", library, multiplicity=Multiplicity(1, 1)),
                                        Property("books", book, multiplicity=Multiplicity(0, "*"))})
    wrote = BinaryAssociation("Wrote", {Property("authors", author, multiplicity=Multiplicity(1, "*")),
                                        Property("works", book, multiplicity=Multiplicity(0, "*"))})
    return DomainModel("Library", types={genre, person, author, library, book}, associations={holds, wrote},
                       generalizations={Generalization(general=person, specific=author)})


#: Copied byte for byte from the generator's resources, so its bytes follow the checkout's line endings.
RAW_COPIES = {".mvn/wrapper/maven-wrapper.properties"}


def project_hashes(project_dir: Path) -> dict[str, str]:
    hashes = {}
    for root, _, names in os.walk(project_dir):
        for name in names:
            path = Path(root, name)
            relative = path.relative_to(project_dir).as_posix()
            if relative not in RAW_COPIES:
                hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(sorted(hashes.items()))


def generate(output_dir: Path) -> dict[str, str]:
    SpringBackendGenerator(baseline_model(), output_dir=str(output_dir), app_name="Library",
                           package_name="com.example.library").generate()
    return project_hashes(output_dir)


def test_existing_files_keep_their_bytes(tmp_path):
    expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    generated = generate(tmp_path / "project")

    changed = {path for path, digest in expected.items() if generated.get(path) != digest}
    assert not changed, f"files whose bytes changed: {sorted(changed)}"


def test_the_only_new_files_are_the_controller_tests(tmp_path):
    expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    generated = generate(tmp_path / "project")

    added = sorted(set(generated) - set(expected))
    assert added == [f"{TEST_SOURCES}controller/{name}ControllerTests.java" for name in ("Author", "Book", "Library")]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="besser_") as folder:
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(json.dumps(generate(Path(folder)), indent=1) + "\n", encoding="utf-8")
    sys.stdout.write(f"wrote {SNAPSHOT}\n")
