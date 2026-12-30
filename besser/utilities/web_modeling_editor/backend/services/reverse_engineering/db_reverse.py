"""Recover a B-UML domain model from a database or a ``.sql`` dump, for the web editor.

The recovery itself is :func:`besser.BUML.notations.db_to_buml.db_to_buml`. This module adds what
a server needs: a live connection is refused unless ``BESSER_DB_IMPORT_ALLOW_LIVE`` is on (a
connection URL on a shared host is an SSRF vector, like ``BESSER_LLM_ALLOW_CUSTOM_BASE_URL``), and
only a network database URL is accepted, never a file path, ``sqlite:`` URL or ``env:`` name, which
would read the server's own files or secrets.
"""

__all__ = ["db_to_domain_model", "recover", "import_outputs", "regenerated_schema"]

import logging
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Tuple

from besser.BUML.metamodel.structural import DomainModel
from besser.BUML.notations.db_to_buml import RecoveryResult, db_to_buml
from besser.BUML.notations.db_to_buml.extractors.ddl import read_ddl
from besser.BUML.notations.db_to_buml.snapshot import SchemaSnapshot
from besser.generators.sql import SQLGenerator
from besser.utilities.secret_redaction import sanitize_config
from besser.utilities.web_modeling_editor.backend.constants.constants import TEMP_DIR_PREFIX
from besser.utilities.web_modeling_editor.backend.models.db_import import DbImportRequest
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.trace_converter import (
    trace_buml_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError
from besser.utilities.web_modeling_editor.backend.settings import get_settings

logger = logging.getLogger(__name__)


def _check_live_url(url: str) -> None:
    scheme = url.split("://", 1)[0].lower() if "://" in url else ""
    if not scheme or scheme.startswith("sqlite"):
        raise ConversionError("A live import needs the URL of a database server, such as "
                              "mysql+pymysql://user:password@host:3306/database.")


def recover(request: DbImportRequest) -> RecoveryResult:
    """The recovery of the source: its model, trace, deviations and the schema it was read from."""
    source = request.source.get_secret_value()
    if request.kind == "live":
        if not get_settings().db_import_allow_live:
            raise ConversionError("Importing from a live database is off on this server "
                                     "(set BESSER_DB_IMPORT_ALLOW_LIVE=true); upload a .sql dump instead.")
        _check_live_url(source)
    try:
        return db_to_buml(source, kind=request.kind, model_name=request.modelName,
                          dialect=request.dialect, name=request.name)
    except ValueError as exc:  # unreadable source, unknown dialect, a driver that is not installed
        raise ConversionError(str(sanitize_config(str(exc)))) from exc
    except Exception as exc:  # a connection failure: its text may carry the URL, so only the type is shown
        logger.warning("Database import failed: %s", type(exc).__name__)
        raise ConversionError(f"Could not read the database ({type(exc).__name__}). "
                              "Check the URL, the credentials and that the server is reachable.") from exc


def import_outputs(result: RecoveryResult) -> Tuple[DomainModel, List[Dict[str, Any]], Dict[str, Any]]:
    """The model of a recovery, its deviations (each a ``warnings`` entry of the response) and the trace file JSON."""
    warnings = [{"code": deviation.kind, "message": deviation.detail, "object": deviation.source.object,
                 "line": deviation.source.line, "elementId": deviation.element_id,
                 "limit": deviation.limit} for deviation in result.deviations]
    return result.model, warnings, trace_buml_to_json(result.trace)


def db_to_domain_model(request: DbImportRequest) -> Tuple[DomainModel, List[Dict[str, Any]], Dict[str, Any]]:
    """The recovered model, its deviations (each a ``warnings`` entry of the response) and the trace file JSON."""
    return import_outputs(recover(request))


def regenerated_schema(model: DomainModel) -> SchemaSnapshot:
    """The SQLite schema the SQL generator writes for ``model``, read back (what a migration is computed between)."""
    with tempfile.TemporaryDirectory(prefix=f"{TEMP_DIR_PREFIX}{uuid.uuid4().hex}_") as scratch:
        SQLGenerator(model, scratch, sql_dialect="sqlite").generate()
        text = next(Path(scratch).glob("*.sql")).read_text(encoding="utf-8")
    return read_ddl(text, dialect="sqlite", name="generated.sql")
