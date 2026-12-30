"""Reverse engineering endpoints: a model recovered from a database or a ``.sql`` dump."""

import asyncio
from datetime import datetime, timezone

from fastapi import APIRouter

from besser.utilities.web_modeling_editor.backend.constants.constants import API_VERSION
from besser.utilities.web_modeling_editor.backend.models.db_import import DbImportRequest, DbImportResponse
from besser.utilities.web_modeling_editor.backend.routers.error_handler import handle_endpoint_errors
from besser.utilities.web_modeling_editor.backend.services.converters import class_buml_to_json
from besser.utilities.web_modeling_editor.backend.services.reverse_engineering.db_reverse import (
    import_outputs, recover,
)

router = APIRouter(prefix="/besser_api/reverse", tags=["reverse engineering"])


@router.post("/db-to-domain-model", response_model=DbImportResponse)
@handle_endpoint_errors("db_to_domain_model_endpoint")
async def db_to_domain_model_endpoint(request: DbImportRequest):
    """
    Recovers a class diagram from the schema of a live database (``kind=live``, only when the server
    allows it) or of a ``.sql`` dump (``kind=ddl``). Each thing the model cannot hold (a length, an
    index, a check, a view, ...) is a ``warnings`` entry: what is not listed is identical to the source.
    ``trace`` links each database item to the model element recovered from it.
    """
    result = await asyncio.to_thread(recover, request)
    domain_model, warnings, trace = import_outputs(result)
    diagram_type = "ClassDiagram"
    class_diagram = {**class_buml_to_json(domain_model), "type": diagram_type}
    return {
        "title": domain_model.name,
        "model": class_diagram,
        "diagramType": diagram_type,
        "exportedAt": datetime.now(timezone.utc).isoformat(),
        "version": API_VERSION,
        "warnings": warnings,
        "trace": trace,
    }
