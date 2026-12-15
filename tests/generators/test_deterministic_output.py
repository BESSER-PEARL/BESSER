"""Generated code must be byte-for-byte identical across runs.

Attributes, literals and association ends live in sets whose iteration order
depends on object addresses and string hashes, so templates that loop over
them unsorted emitted ``__str__`` fields, Pydantic/SQLAlchemy columns, enum
literals and router parameters in a different order on every run -- noisy
diffs on every regeneration and a pushed repo that churns for no reason.
Each run below is a fresh interpreter with a different ``PYTHONHASHSEED``.
"""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

GENERATE = textwrap.dedent('''
    import itertools, os, sys
    from datetime import datetime, timedelta
    from besser.BUML.metamodel.structural import (
        AssociationClass, BinaryAssociation, BooleanType, Class, DateType,
        DomainModel, Enumeration, EnumerationLiteral, FloatType, Generalization,
        IntegerType, Method, Multiplicity, Property, StringType,
    )
    from besser.generators.backend import BackendGenerator
    from besser.generators.django import DjangoGenerator
    from besser.generators.java_classes import JavaGenerator
    from besser.generators.pydantic_classes import PydanticGenerator
    from besser.generators.python_classes import PythonGenerator
    from besser.generators.rest_api import RESTAPIGenerator
    from besser.generators.sql_alchemy import SQLAlchemyGenerator

    out = sys.argv[1]
    # Explicit, distinct timestamps: templates that order by timestamp
    # (declaration order) are then well-defined, so any difference between
    # runs comes from iterating a set.
    _tick = itertools.count()
    def ts():
        if os.environ.get("DEFAULT_TIMESTAMPS"):
            return None  # the metamodel's own creation-order stamps
        return datetime(2026, 1, 1) + timedelta(milliseconds=next(_tick))
    def attrs(*spec):
        return {Property(name=n, type=t, timestamp=ts()) for n, t in spec}
    def end(name, cls, lo, hi):
        return Property(name=name, type=cls, multiplicity=Multiplicity(lo, hi), timestamp=ts())
    def methods(*names):
        return {Method(name=n, timestamp=ts()) for n in names}
    status = Enumeration(name="Status", timestamp=ts(), literals={
        EnumerationLiteral(name=n, timestamp=ts())
        for n in ("OPEN", "CLOSED", "PENDING", "ARCHIVED", "DRAFT")})
    person = Class(name="Person", timestamp=ts(), attributes=attrs(
        ("first_name", StringType), ("last_name", StringType), ("email", StringType),
        ("age", IntegerType), ("height", FloatType), ("active", BooleanType)),
        methods=methods("__str__", "get_email", "is_active"))
    member = Class(name="Member", timestamp=ts(), attributes=attrs(
        ("joined", DateType), ("level", IntegerType), ("nickname", StringType),
        ("notes", StringType)), methods=methods("__str__"))
    book = Class(name="Book", timestamp=ts(), attributes=attrs(
        ("title", StringType), ("isbn", StringType), ("pages", IntegerType),
        ("price", FloatType), ("summary", StringType))
        | {Property(name="status", type=status, timestamp=ts())},
        methods=methods("__str__"))
    library = Class(name="Library", timestamp=ts(), attributes=attrs(
        ("name", StringType), ("city", StringType), ("street", StringType), ("zip", StringType)))
    holds = BinaryAssociation(name="holds", timestamp=ts(), ends={
        end("library", library, 1, 1), end("books", book, 0, "*")})
    visits = BinaryAssociation(name="visits", timestamp=ts(), ends={
        end("libraries", library, 0, "*"), end("members", member, 0, "*")})
    loan_assoc = BinaryAssociation(name="Loan_assoc", timestamp=ts(), ends={
        end("borrowers", member, 0, "*"), end("loans", book, 0, "*")})
    loan = AssociationClass(name="Loan", timestamp=ts(), attributes=attrs(
        ("start", DateType), ("due", DateType), ("renewals", IntegerType), ("fee", FloatType)),
        association=loan_assoc)
    # Self associations: both ends have the same type, so a template that picks
    # "the other end" by list position depends on set order.
    manages = BinaryAssociation(name="manages", timestamp=ts(), ends={
        end("manager", person, 0, 1), end("reports", person, 0, "*")})
    friends = BinaryAssociation(name="friends", timestamp=ts(), ends={
        end("friends_of", member, 0, "*"), end("friends_with", member, 0, "*")})
    model = DomainModel(name="Lib", types={person, member, book, library, loan, status},
                        associations={holds, visits, loan_assoc, manages, friends},
                        generalizations={Generalization(general=person, specific=member, timestamp=ts())})

    PythonGenerator(model, output_dir=os.path.join(out, "python")).generate()
    PydanticGenerator(model, backend=True, output_dir=os.path.join(out, "pydantic")).generate()
    SQLAlchemyGenerator(model, output_dir=os.path.join(out, "sqla")).generate()
    BackendGenerator(model, output_dir=os.path.join(out, "backend")).generate()
    RESTAPIGenerator(model, output_dir=os.path.join(out, "rest")).generate()
    RESTAPIGenerator(model, backend=True, output_dir=os.path.join(out, "rest_backend")).generate()
    JavaGenerator(model, output_dir=os.path.join(out, "java")).generate()
    django = DjangoGenerator(model, project_name="proj", app_name="app",
                             output_dir=os.path.join(out, "django"))
    os.makedirs(django._app_dir(), exist_ok=True)
    django.generate_models()
''')

SEEDS = ("0", "1", "2", "3")


def _generate(out: Path, seed: str, default_timestamps: bool = False) -> dict[str, bytes]:
    repo = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPATH": str(repo), "DEFAULT_TIMESTAMPS": "1" if default_timestamps else ""}
    subprocess.run([sys.executable, "-c", GENERATE, str(out)], env=env, check=True,
                   cwd=repo, capture_output=True)
    return {
        str(p.relative_to(out)): p.read_bytes()
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.suffix in {".py", ".txt", ".java"}
    }


pytestmark = [pytest.mark.integration, pytest.mark.slow]


@pytest.fixture(scope="module")
def explicit_reference(tmp_path_factory):
    """The same read-only output serves the comparison, field order and syntax checks."""
    return _generate(tmp_path_factory.mktemp("explicit"), SEEDS[0])


def _compare_seeds(tmp_path, reference, *, default_timestamps):
    produced = {Path(name).parts[0] for name, content in reference.items() if content}
    assert produced == {"python", "pydantic", "sqla", "backend", "rest", "rest_backend", "java", "django"}
    for seed in SEEDS[1:]:
        files = _generate(tmp_path / seed, seed, default_timestamps)
        assert files.keys() == reference.keys()
        differing = [name for name in reference if files[name] != reference[name]]
        assert not differing, f"PYTHONHASHSEED={seed} changed: {differing}"


def test_explicit_timestamps_are_stable_across_hash_seeds(tmp_path, explicit_reference):
    _compare_seeds(tmp_path, explicit_reference, default_timestamps=False)


def test_default_timestamps_are_stable_across_hash_seeds(tmp_path):
    reference = _generate(tmp_path / SEEDS[0], SEEDS[0], default_timestamps=True)
    _compare_seeds(tmp_path, reference, default_timestamps=True)


def test_str_lists_fields_sorted_by_name(explicit_reference):
    files = explicit_reference
    python = files[os.path.join("python", "classes.py")].decode()
    assert ('return f"Person(active={self.active}, age={self.age}, email={self.email}, '
            'first_name={self.first_name}, height={self.height}, last_name={self.last_name})"'
            in python)
    # Inherited attributes are listed, in Python and Django alike.
    assert 'return f"Member(active={self.active}, age={self.age}, email={self.email}' in python
    django = files[os.path.join("django", "proj", "app", "models.py")].decode()
    assert 'return f"Member(active={self.active}, age={self.age}, email={self.email}' in django


def test_generated_python_classes_compile(explicit_reference):
    # An inherited to-one end had no default after defaulted parameters, so a
    # subclass's __init__ was a SyntaxError ("non-default argument follows
    # default argument").
    source = explicit_reference[os.path.join("python", "classes.py")]
    compile(source, "classes.py", "exec")
