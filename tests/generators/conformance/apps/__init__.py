"""The generators under test, by their id in ``besser.generators.registry``. A new generator is one entry."""

from tests.generators.conformance.apps.backend import BackendApp
from tests.generators.conformance.apps.django import DjangoApp
from tests.generators.conformance.apps.json_schema import JSONSchemaApp
from tests.generators.conformance.apps.pydantic_classes import PydanticApp
from tests.generators.conformance.apps.python_classes import PythonApp
from tests.generators.conformance.apps.sql import SQLApp
from tests.generators.conformance.apps.sql_alchemy import SQLAlchemyApp

APPS = {
    "python": PythonApp,
    "pydantic": PydanticApp,
    "sqlalchemy": SQLAlchemyApp,
    "sql": SQLApp,
    "backend": BackendApp,
    "django": DjangoApp,
    "jsonschema": JSONSchemaApp,
}
