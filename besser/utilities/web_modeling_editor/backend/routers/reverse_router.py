"""Reverse engineering endpoints: a model recovered from a database or a ``.sql`` dump."""

import asyncio
from datetime import datetime, timezone

from fastapi import APIRouter

from besser.utilities.web_modeling_editor.backend.constants.constants import API_VERSION
from besser.utilities.web_modeling_editor.backend.models.db_import import (
    ApplicationViewRequest, ApplicationViewResponse, DbImportRequest, DbImportResponse, DbRecoveryResyncRequest,
    DbResyncRequest, DbResyncResponse,
)
from besser.utilities.web_modeling_editor.backend.routers.error_handler import handle_endpoint_errors
from besser.utilities.web_modeling_editor.backend.services.converters import class_buml_to_json
from besser.utilities.web_modeling_editor.backend.services.reverse_engineering.db_resync import (
    merge_recovery, resync_class_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.reverse_engineering.db_reverse import (
    import_outputs, recover,
)
from besser.utilities.web_modeling_editor.backend.services.reverse_engineering.db_views import (
    application_diagram, import_views,
)

router = APIRouter(prefix="/besser_api/reverse", tags=["reverse engineering"])


@router.post("/db-to-domain-model", response_model=DbImportResponse)
@handle_endpoint_errors("db_to_domain_model_endpoint")
async def db_to_domain_model_endpoint(request: DbImportRequest):
    """
    Recovers a class diagram from the schema of a live database (``kind=live``, only when the server
    allows it) or of a ``.sql`` dump (``kind=ddl``). Each thing the model cannot hold (a length, an
    index, a check, a view, ...) is a ``warnings`` entry: what is not listed is identical to the source.
    ``trace`` links each database item to the model element recovered from it. ``pipelineDiagram`` (View A) shows
    what each part of the pipeline carries of this schema, proved by a round trip, and ``componentDiagram``
    (View B) the database as imported.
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
        **import_views(result, request),
    }


@router.post("/resync", response_model=DbResyncResponse)
@handle_endpoint_errors("db_resync_endpoint")
async def db_resync_endpoint(request: DbResyncRequest):
    """
    Reads the source again and merges what changed into the class diagram being edited. ``base`` is the diagram
    the last import left, ``ours`` the one in the editor. ``changes`` lists what changed in the source by element id;
    ``conflicts`` lists elements both sides changed differently (the user's version is kept). When nothing changed
    in the source, ``ours`` is returned as is.
    """
    merged, warnings, trace, changes, conflicts, unchanged, origins, migration, recovery, components = (
        await asyncio.to_thread(resync_class_diagram, request))
    return _resync_response(request.modelName, merged, warnings, trace, changes, conflicts, unchanged, origins,
                            migration, recovery, components)


@router.post("/resync-recovery", response_model=DbResyncResponse)
@handle_endpoint_errors("db_resync_recovery_endpoint")
async def db_resync_recovery_endpoint(request: DbRecoveryResyncRequest):
    """
    The re-sync of ``/resync`` for a source that was already read, such as the ``.sql`` file of a repository the
    import of the repo read: ``theirs`` is that recovery, with its ``warnings`` and ``trace``, and is merged into
    ``ours`` against ``base`` the same way. The response is the one of ``/resync``.
    """
    title = request.modelName or ""
    theirs = {**request.theirs, "type": "ClassDiagram"}
    merged, changes, conflicts, unchanged, origins, migration = await asyncio.to_thread(
        merge_recovery, request.base, request.ours, theirs, title)
    return _resync_response(title, merged, request.warnings, request.trace, changes, conflicts, unchanged, origins,
                            migration, theirs)


def _resync_response(title, merged, warnings, trace, changes, conflicts, unchanged, origins, migration, recovery,
                     components=None):
    """The body both re-sync endpoints answer with; ``components`` are the two views of a source that was read."""
    names = {c["elementId"]: c["name"] for c in changes}
    diagram_type = "ClassDiagram"
    return {
        "title": title or "",
        "model": {**merged, "type": diagram_type},
        "diagramType": diagram_type,
        "exportedAt": datetime.now(timezone.utc).isoformat(),
        "version": API_VERSION,
        "warnings": warnings,
        "trace": trace,
        "changes": changes,
        "conflicts": [{"elementId": key, "name": names.get(key)} for key in conflicts],
        "unchanged": unchanged,
        "origins": origins,
        "migration": migration.script(),
        "recovery": {**recovery, "type": diagram_type},
        **(components or {}),
    }


@router.post("/application-view", response_model=ApplicationViewResponse)
@handle_endpoint_errors("db_application_view_endpoint")
async def db_application_view_endpoint(request: ApplicationViewRequest):
    """
    View B (the application) after generation: the frontend and backend parts each generator that ran added, the
    database with its ``schema`` and ``engine`` interfaces, and a ``trace`` dependency from each part to the class
    model. When the import's pipeline diagram is sent, ``comparison`` lists the planned outputs that did not run
    and the generators that ran without being planned.
    """
    return await asyncio.to_thread(application_diagram, request)
