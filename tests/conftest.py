"""
Shared test fixtures for the BESSER test suite.

This module provides commonly used domain model fixtures that are
duplicated across many test files. Using centralized fixtures avoids
copy-paste and ensures consistent test data.

Fixtures defined here are automatically available to all tests under
the ``tests/`` directory without explicit imports.
"""

import os
import warnings

import pytest

# One thread per process for torch and BLAS, in this process and in the ones
# the tests start. Their default is one thread per core: the models here are
# too small to gain from that, and under `pytest -n auto` every worker would
# start that many, several times more threads than cores.
os.environ.setdefault("OMP_NUM_THREADS", "1")

from besser.BUML.metamodel.structural import (  # noqa: E402
    Class, DomainModel, Property, BinaryAssociation, Multiplicity,
    Enumeration, EnumerationLiteral,
    StringType, IntegerType, FloatType, BooleanType, DateType,
)


def pytest_configure(config):
    """Keep the shell tests runnable where no namespace sandbox can start.

    Here, in the root conftest, so that it holds for every part of the suite: the generator tests
    that run the Spec-Driven Agent's probes need it as much as ``tests/spec_driven_agent``, and a
    conftest below ``tests/`` is not loaded when its directory is not collected (CI's second half
    runs ``tests --ignore=tests/spec_driven_agent``).

    ``run_command`` fails closed when the sandbox is mandatory and bubblewrap
    cannot run — no package, or a kernel/container that forbids unprivileged
    user namespaces. That is the right production behaviour and the wrong one
    for a developer box, where it would turn every pre-existing shell test red
    for a reason that has nothing to do with the test. ``test_shell_sandbox``
    sets the policy explicitly and is unaffected either way.
    """
    from besser.spec_driven_agent.execution import sandbox

    if os.environ.get(sandbox.SANDBOX_POLICY_ENV):
        return
    if not sandbox.sandbox_supported_platform():
        return
    problem = sandbox.sandbox_selftest_error()
    if problem:
        os.environ[sandbox.SANDBOX_POLICY_ENV] = "off"
        warnings.warn(
            "No shell sandbox on this host "
            f"({problem}); running the shell tests unconfined.",
            stacklevel=1,
        )


# ---------------------------------------------------------------------------
# Library / Book / Author domain model (the most commonly duplicated fixture)
# ---------------------------------------------------------------------------

def library_book_author():
    """A Library-Book-Author domain model with two associations.

    This is the canonical "library" model used across many generator tests
    (SQL, JSON Schema, RDF, SQLAlchemy, etc.).

    Structure:
        Library  (name: str, address: str)
        Book     (title: str, pages: int, release: date)
        Author   (name: str, email: str)

        Library 1 ---has--- 0..* Book       (locatedIn / has)
        Author  1..* ---writtenBy--- 0..* Book  (writtenBy / publishes)
    """
    # Classes
    library = Class(name="Library")
    book = Class(name="Book")
    author = Class(name="Author")

    # Library attributes
    library_name = Property(name="name", type=StringType)
    library_address = Property(name="address", type=StringType)
    library.attributes = {library_name, library_address}

    # Book attributes
    book_title = Property(name="title", type=StringType)
    book_pages = Property(name="pages", type=IntegerType)
    book_release = Property(name="release", type=DateType)
    book.attributes = {book_title, book_pages, book_release}

    # Author attributes
    author_name = Property(name="name", type=StringType)
    author_email = Property(name="email", type=StringType)
    author.attributes = {author_name, author_email}

    # Library-Book association
    located_in = Property(name="locatedIn", type=library, multiplicity=Multiplicity(1, 1))
    has = Property(name="has", type=book, multiplicity=Multiplicity(0, "*"))
    lib_book_assoc = BinaryAssociation(name="lib_book_assoc", ends={located_in, has})

    # Book-Author association
    written_by = Property(name="writtenBy", type=author, multiplicity=Multiplicity(1, "*"))
    publishes = Property(name="publishes", type=book, multiplicity=Multiplicity(0, "*"))
    book_author_assoc = BinaryAssociation(name="book_author", ends={written_by, publishes})

    model = DomainModel(
        name="Library_Model",
        types={library, book, author},
        associations={lib_book_assoc, book_author_assoc},
    )
    return model


@pytest.fixture
def library_book_author_model():
    """See :func:`library_book_author`."""
    return library_book_author()


# ---------------------------------------------------------------------------
# Employee self-association model
# ---------------------------------------------------------------------------

@pytest.fixture
def employee_self_assoc_model():
    """An Employee model with a self-referential manages/subordinates association.

    This is the most common self-association test model, duplicated in
    java, pydantic, rest_api, and django test files.

    Structure:
        Employee (name: str)

        Employee 0..1 ---manager--- 0..* ---subordinates--- Employee
    """
    employee = Class(name="Employee")

    emp_name = Property(name="name", type=StringType)
    employee.attributes = {emp_name}

    manages = BinaryAssociation(
        name="Manages",
        ends={
            Property(name="manager", type=employee, multiplicity=Multiplicity(0, 1)),
            Property(name="subordinates", type=employee, multiplicity=Multiplicity(0, "*")),
        },
    )

    model = DomainModel(
        name="Employee_Model",
        types={employee},
        associations={manages},
        generalizations={},
    )
    return model


# ---------------------------------------------------------------------------
# Simple Library-Book model (no Author, minimal attributes)
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_library_book_model():
    """A minimal Library-Book model without Author.

    Used in pydantic self-assoc and rest_api self-assoc tests as the
    "normal association" counterpart to the self-association models.

    Structure:
        Library (name: str)
        Book    (title: str, pages: int)

        Library 1 ---Has--- 0..* Book
    """
    library = Class(name="Library")
    book = Class(name="Book")

    lib_name = Property(name="name", type=StringType)
    library.attributes = {lib_name}

    book_title = Property(name="title", type=StringType)
    book_pages = Property(name="pages", type=IntegerType)
    book.attributes = {book_title, book_pages}

    has = BinaryAssociation(
        name="Has",
        ends={
            Property(name="books", type=book, multiplicity=Multiplicity(0, "*")),
            Property(name="library", type=library, multiplicity=Multiplicity(1, 1)),
        },
    )

    model = DomainModel(
        name="Library_Model",
        types={library, book},
        associations={has},
        generalizations={},
    )
    return model


# ---------------------------------------------------------------------------
# Player / Team fixtures (used in OCL-related tests)
# ---------------------------------------------------------------------------

@pytest.fixture
def player_class():
    """A Player class with typical attributes for OCL constraint testing."""
    return Class(name="Player", attributes={
        Property(name="age", type=IntegerType),
        Property(name="name", type=StringType),
        Property(name="salary", type=FloatType),
        Property(name="active", type=BooleanType),
        Property(name="jerseyNumber", type=IntegerType),
    })


@pytest.fixture
def team_class():
    """A Team class for OCL constraint testing."""
    return Class(name="Team", attributes={
        Property(name="name", type=StringType),
        Property(name="city", type=StringType),
    })


@pytest.fixture
def player_team_domain_model(player_class, team_class):
    """A domain model containing Player and Team classes.

    This is the base fixture used in ``test_ocl_utils.py`` and
    ``test_ocl_pydantic_integration.py``.
    """
    return DomainModel(
        name="TestModel",
        types={player_class, team_class},
    )


# ---------------------------------------------------------------------------
# Scaling: whether work grows linearly with its input, without a wall-clock bound
# ---------------------------------------------------------------------------

# time(4n) / time(n) is about 4 for linear work and 16 for quadratic work. Under xdist on a busy
# host the larger input misses the caches more and linear work measured up to 9, so the bound is
# 10 (doubling, 2 against 4, could not be told apart at all). A ratio, not a duration, so a slow
# host does not fail the test either.
SCALING_FACTOR = 4
LINEAR_SCALING_MAX_RATIO = 10.0
# The smaller input is grown until its work takes this long: a few milliseconds are mostly noise.
SCALING_MIN_SECONDS = 0.05


@pytest.fixture
def assert_scales_linearly():
    """``check(make, n)``: assert time(4n) / time(n) of the work ``make(size)`` returns is at most
    ``LINEAR_SCALING_MAX_RATIO``.

    ``make(size)`` builds the input (not timed) and returns a no-argument callable doing the
    work (timed); ``n`` is doubled until that work takes ``SCALING_MIN_SECONDS``. Each size keeps its best of ``repeats`` runs, so a slow run does not count;
    the garbage collector is off while timing (as in ``timeit``), since a collection costs what
    the whole process holds, not what the work does.
    """
    import gc
    import time

    def timed(make, size):
        work = make(size)
        gc.collect()
        gc.disable()
        try:
            started = time.perf_counter()
            work()
            return time.perf_counter() - started
        finally:
            gc.enable()

    def check(make, n, repeats=5):
        while timed(make, n) < SCALING_MIN_SECONDS:
            n *= 2
        # The two sizes alternate, so a burst of load on a shared host slows both alike.
        small, large = float("inf"), float("inf")
        for _ in range(repeats):
            small = min(small, timed(make, n))
            large = min(large, timed(make, SCALING_FACTOR * n))
        assert large / small <= LINEAR_SCALING_MAX_RATIO, (
            f"{SCALING_FACTOR}x the input ({n}) took {large / small:.1f}x as long ({small:.3f}s -> {large:.3f}s): "
            "not linear")

    return check
