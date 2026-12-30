"""
Conversion Router

Handles all conversion, export, and import endpoints for the BESSER web modeling editor backend.
"""

import asyncio
import logging
import os
import tempfile
import uuid
import zipfile
import json

import requests
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, File, UploadFile, Body, Form
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

# Backend response models
from besser.utilities.web_modeling_editor.backend.models.responses import (
    DiagramExportResponse,
    ProjectExportResponse,
)

# BESSER image-to-UML and BUML utilities
from besser.utilities.image_to_buml import image_to_buml
from besser.utilities.secret_redaction import sanitize_config

# Custom exception types translated to HTTP codes by @handle_endpoint_errors.
from besser.utilities.web_modeling_editor.backend.services.exceptions import (
    ConversionError,
)

# BESSER utilities
from besser.utilities.buml_code_builder.domain_model_builder import domain_model_to_code
from besser.utilities.buml_code_builder.agent_model_builder import agent_model_to_code
from besser.utilities.buml_code_builder.state_machine_builder import state_machine_to_code
from besser.utilities.buml_code_builder.nn_model_builder import nn_model_to_code
from besser.utilities.buml_code_builder.bpmn_model_builder import bpmn_model_to_code
from besser.utilities.buml_code_builder.kg_model_builder import kg_model_to_code
from besser.utilities.buml_code_builder.component_model_builder import component_model_to_code
from besser.utilities.buml_code_builder.deployment_model_builder import deployment_model_to_code

# Backend models
from besser.utilities.web_modeling_editor.backend.models import (
    DiagramInput,
    ProjectInput,
    SdmxImportRequest,
    SdmxProvidersResponse,
)

from besser.utilities.web_modeling_editor.backend.constants.user_buml_model import (
    domain_model as user_reference_domain_model,
)

# Backend services - Converters
from besser.utilities.web_modeling_editor.backend.services.converters import (
    # JSON to BUML converters
    process_class_diagram,
    process_bpmn_diagram,
    process_state_machine,
    process_agent_diagram,
    annotate_agent_with_a2a,
    process_object_diagram,
    process_nn_diagram,
    process_component_diagram,
    process_deployment_diagram,
    json_to_buml_project,
    process_trace,
    # BUML to JSON converters
    class_buml_to_json,
    parse_buml_content,
    agent_buml_to_json,
    project_to_json,
    PROJECT_CONSTRUCTOR,
    SINGLE_DIAGRAM_TYPES,
    detect_diagram_type,
    model_constructors,
    single_diagram_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.converters.element_ids import adopt_element_ids
from besser.utilities.web_modeling_editor.backend.services.converters.layout_adoption import adopt_existing_layout

# Backend services - Other services
from besser.utilities.web_modeling_editor.backend.services.utils.agent_generation_utils import (
    extract_openai_api_key,
)
from besser.utilities.web_modeling_editor.backend.services.utils.user_profile_utils import (
    generate_user_profile_document,
    reinject_hidden_containers,
)
from besser.utilities.web_modeling_editor.backend.services.reverse_engineering import (
    MAX_TEXT_SIZE,
    TEXT_EXTENSIONS,
    csv_to_domain_model,
    custom_urls_allowed,
    sdmx_providers,
    sdmx_to_domain_model,
    text_to_class_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.svg_postprocess import (
    fit_svg_viewbox_to_content,
)
from besser.utilities.web_modeling_editor.backend.services.kg.payloads import parse_kg_diagram
from besser.utilities.web_modeling_editor.backend.services.traceability import (
    import_project_trace,
    project_code_with_trace,
)

# Backend configuration
from besser.utilities.web_modeling_editor.backend.config import (
    get_generator_info,
)

# Backend constants
from besser.utilities.web_modeling_editor.backend.constants.constants import (
    API_VERSION,
    TEMP_DIR_PREFIX,
    AGENT_TEMP_DIR_PREFIX,
    CSV_TEMP_DIR_PREFIX,
    OUTPUT_DIR_NAME,
    BPMN_DIAGRAM_TYPES,
    BPMN_DIAGRAM_TYPE,
    BPMN_PROJECT_DIAGRAM_KEY,
    DEPLOYMENT_DIAGRAM_TYPE,
    KG_DIAGRAM_TYPE,
    MAX_CSV_SIZE,
    MAX_IMAGE_SIZE,
    MAX_BUML_SIZE,
    ALLOWED_SPREADSHEET_EXTENSIONS,
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_BUML_EXTENSIONS,
    EXPORT_WARNING_HEADER,
)
from besser.utilities.web_modeling_editor.backend.dependencies import SdmxImportSlotsDep, SettingsDep, TextImportSlotsDep
from besser.utilities.web_modeling_editor.backend.settings import BackendSettings

# Upload validation and async file I/O, shared with kg_router
from besser.utilities.web_modeling_editor.backend.services.utils.upload_validation import (
    read_file_async,
    validate_file_content,
    validate_upload,
    write_file_async,
)

# Centralized error handling
from besser.utilities.web_modeling_editor.backend.routers.error_handler import (
    handle_endpoint_errors,
)
from besser.utilities.web_modeling_editor.backend.services.validators.legacy_format import (
    ensure_not_legacy_payload,
)

logger = logging.getLogger(__name__)


# What a workbook within MAX_CSV_SIZE may unpack to: its XML, which bounds the cells it holds, the
# empty cells read before a far cell (up to 16,384 a row, not in the XML), and the CSV written.
_MAX_XLSX_XML_SIZE = 20 * MAX_CSV_SIZE
_MAX_XLSX_EMPTY_CELLS = 20_000_000
_MAX_XLSX_CSV_SIZE = 10 * MAX_CSV_SIZE


def _xlsx_bytes_to_csv_file(xlsx_bytes: bytes, csv_path: str) -> None:
    """Convert the first worksheet of an XLSX workbook to a UTF-8 CSV file.

    The first row that is not blank is the header. Blank rows and columns are left out; a value in a
    column without a header is an error that names the cell.

    Lazy-imports openpyxl so the rest of the backend stays importable if the
    optional dependency is missing.
    """
    import csv as _csv
    import io

    try:
        from openpyxl import load_workbook
        from openpyxl.utils import get_column_letter
    except ImportError as exc:
        raise HTTPException(
            status_code=500,
            detail="XLSX support requires the 'openpyxl' package. Install it with `pip install openpyxl`.",
        ) from exc

    name = f"{Path(csv_path).stem}.xlsx"
    too_large = HTTPException(
        status_code=400,
        detail=f"{name} is too large to import. Split it into smaller files.",
    )
    try:
        with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as archive:
            if sum(info.file_size for info in archive.infolist()) > _MAX_XLSX_XML_SIZE:
                raise too_large
        workbook = load_workbook(io.BytesIO(xlsx_bytes), read_only=True, data_only=True)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read XLSX file: {exc}",
        ) from exc

    try:
        worksheet = workbook.active
        if worksheet is None:
            raise HTTPException(status_code=400, detail="XLSX file contains no worksheets.")

        # Rows end at their last cell, not at the width the file declares.
        worksheet.reset_dimensions()
        columns: list[int] = []
        empty_cells = csv_size = 0
        with open(csv_path, "w", encoding="utf-8", newline="") as fh:
            writer = _csv.writer(fh)
            for row_number, row in enumerate(worksheet.iter_rows(values_only=True), start=1):
                filled = [index for index, cell in enumerate(row) if cell is not None and str(cell).strip()]
                empty_cells += max(len(row), 1) - len(filled)
                if empty_cells > _MAX_XLSX_EMPTY_CELLS:
                    raise HTTPException(
                        status_code=400,
                        detail=f"The worksheet in {name} is too large to import. If it looks small, delete the content "
                               "far to the right of or below the table.",
                    )
                if not filled:
                    continue
                if not columns:
                    columns, with_header, header_row = filled, set(filled), row_number
                stray = next((index for index in filled if index not in with_header), None)
                if stray is not None:
                    letter = get_column_letter(stray + 1)
                    raise HTTPException(
                        status_code=400,
                        detail=f"Cell {letter}{row_number} of {name} has a value, but column {letter} has no header "
                               f"in row {header_row}. Add a header or delete the cell.",
                    )
                values = ["" if index >= len(row) or row[index] is None else row[index] for index in columns]
                csv_size += sum(len(str(value)) + 1 for value in values)
                if csv_size > _MAX_XLSX_CSV_SIZE:
                    raise too_large
                writer.writerow(values)
    finally:
        workbook.close()

    if not columns:
        raise HTTPException(status_code=400, detail="XLSX worksheet is empty.")


async def _read_json_file(path: str) -> dict:
    """Read and parse a JSON file without blocking the event loop."""
    def _do_read():
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return await asyncio.to_thread(_do_read)


router = APIRouter(prefix="/besser_api", tags=["conversion"])


@router.post("/export-project-as-buml")
@handle_endpoint_errors("export_project_as_buml")
async def export_project_as_buml(settings: SettingsDep, input_data: ProjectInput = Body(...)):
    """The project as a B-UML file, with its trace when that keeps it importable.

    When the trace is left out (``project_code_with_trace``), the ``X-BESSER-Warning`` header says so.
    """
    def export() -> tuple[str, str | None]:
        buml_project = json_to_buml_project(input_data)
        errors = buml_project._cross_diagram_errors["errors"]
        if errors:
            raise ConversionError("Cannot export project: " + "; ".join(errors))
        trace = process_trace(input_data.trace) if input_data.trace is not None else None
        return project_code_with_trace(buml_project, trace, settings.buml_emit_ids)

    # Converting a project and its trace is CPU work: off the event loop.
    file_content, warning = await asyncio.to_thread(export)
    headers = {"Content-Disposition": 'attachment; filename="project.py"'}
    if warning:
        headers[EXPORT_WARNING_HEADER] = warning
    return Response(content=file_content, media_type="text/plain", headers=headers)


@router.post("/export-buml")
@handle_endpoint_errors("export_buml")
async def export_buml(input_data: DiagramInput, settings: SettingsDep):
    # Keep conversion, code generation and temporary file cleanup in one worker.
    return await run_in_threadpool(_export_buml, input_data, settings)


def _export_buml(input_data: DiagramInput, settings: SettingsDep):
    # Create unique temporary directory for this request
    with tempfile.TemporaryDirectory(prefix=f"{TEMP_DIR_PREFIX}{uuid.uuid4().hex}_") as temp_dir:
        json_data = input_data.model_dump()
        elements_data = input_data.model
        if elements_data.get("type") == "StateMachineDiagram":
            state_machine = process_state_machine(json_data)
            output_file_path = os.path.join(temp_dir, "state_machine.py")
            state_machine_to_code(model=state_machine, file_path=output_file_path)
            file_content = Path(output_file_path).read_bytes()
            return Response(
                content=file_content,
                media_type="text/plain",
                headers={
                    "Content-Disposition": 'attachment; filename="state_machine.py"'
                },
            )

        elif elements_data.get("type") == "ClassDiagram":
            buml_model = process_class_diagram(json_data)
            output_file_path = os.path.join(temp_dir, "domain_model.py")
            domain_model_to_code(model=buml_model, file_path=output_file_path, emit_ids=settings.buml_emit_ids)
            file_content = Path(output_file_path).read_bytes()
            return Response(
                content=file_content,
                media_type="text/plain",
                headers={"Content-Disposition": 'attachment; filename="domain_model.py"'},
            )

        elif elements_data.get("type") == "ObjectDiagram":
            # Build the reference class diagram model from referenceDiagramData
            reference_data = input_data.referenceDiagramData or elements_data.get("referenceDiagramData", {})
            if not reference_data:
                raise ValueError("Object diagram requires reference class diagram data")

            reference_json = {"title": "Reference Classes", "model": reference_data}
            buml_model = process_class_diagram(reference_json)

            # Process the object diagram with the domain model
            object_model = process_object_diagram(json_data, buml_model)

            # Generate a single file with both domain model and object model
            output_file_path = os.path.join(temp_dir, "complete_model.py")
            domain_model_to_code(
                model=buml_model, file_path=output_file_path, objectmodel=object_model, emit_ids=settings.buml_emit_ids,
            )
            file_content = Path(output_file_path).read_bytes()
            return Response(
                content=file_content,
                media_type="text/plain",
                headers={"Content-Disposition": 'attachment; filename="complete_model.py"'},
            )

        elif elements_data.get("type") == "UserDiagram":
            user_objects = process_object_diagram(reinject_hidden_containers(json_data), user_reference_domain_model)
            output_file_path = os.path.join(temp_dir, "user_model.py")
            # The variable names of a project export, which its import reads as a user diagram.
            domain_model_to_code(
                model=user_reference_domain_model, file_path=output_file_path, objectmodel=user_objects,
                model_var_name="user_model", metadata_var_name="user_metadata",
                object_model_var_name="user_object_model", emit_ids=settings.buml_emit_ids,
            )
            file_content = Path(output_file_path).read_bytes()
            return Response(
                content=file_content,
                media_type="text/plain",
                headers={"Content-Disposition": 'attachment; filename="user_model.py"'},
            )

        elif elements_data.get("type") == "AgentDiagram":
            # An export keeps a transition the agent could not run, with a logged warning, and the texts as written.
            agent_model = process_agent_diagram(json_data, warnings=[], translate=False)
            annotate_agent_with_a2a(agent_model, json_data)
            output_file_path = os.path.join(temp_dir, "agent_buml.py")
            agent_model_to_code(agent_model, output_file_path)
            file_content = Path(output_file_path).read_bytes()
            return Response(
                content=file_content,
                media_type="text/plain",
                headers={
                    "Content-Disposition": 'attachment; filename="agent_buml.py"'
                },
            )

        elif elements_data.get("type") in BPMN_DIAGRAM_TYPES:
            try:
                bpmn_model = process_bpmn_diagram(json_data)
            except (KeyError, TypeError, AttributeError) as exc:
                raise ConversionError(f"Malformed BPMN diagram payload: {exc}") from exc
            output_file_path = os.path.join(temp_dir, "bpmn_model.py")
            bpmn_model_to_code(model=bpmn_model, file_path=output_file_path)
            file_content = Path(output_file_path).read_bytes()
            return Response(
                content=file_content,
                media_type="text/plain",
                headers={"Content-Disposition": 'attachment; filename="bpmn_model.py"'},
            )

        elif elements_data.get("type") == "NNDiagram":
            try:
                nn_model = process_nn_diagram(json_data)
            except (KeyError, TypeError, AttributeError) as exc:
                # Malformed NN payload (dangling element IDs, wrong types on
                # attribute values, non-dict elements). Surface as a 400 via
                # the decorator instead of leaking as a 500.
                raise ConversionError(f"Malformed NN diagram payload: {exc}") from exc
            # ValueError from process_nn_diagram is mapped to 400 by
            # @handle_endpoint_errors — no explicit re-raise needed.
            output_file_path = os.path.join(temp_dir, "nn_model.py")
            nn_model_to_code(model=nn_model, file_path=output_file_path)
            file_content = Path(output_file_path).read_bytes()
            return Response(
                content=file_content,
                media_type="text/plain",
                headers={"Content-Disposition": 'attachment; filename="nn_model.py"'},
            )

        elif elements_data.get("type") == KG_DIAGRAM_TYPE:
            kg_model = parse_kg_diagram(json_data)
            output_file_path = os.path.join(temp_dir, "knowledge_graph.py")
            # ``model_var_name`` must stay "kg_model": ``project_to_json``'s
            # SECTION_CONFIG keys on that name, so any other value makes the
            # emitted section unreadable on the way back in.
            kg_model_to_code(model=kg_model, file_path=output_file_path, model_var_name="kg_model")
            file_content = Path(output_file_path).read_bytes()
            return Response(
                content=file_content,
                media_type="text/plain",
                headers={"Content-Disposition": 'attachment; filename="knowledge_graph.py"'},
            )

        elif elements_data.get("type") == "ComponentDiagram":
            try:
                component_model = process_component_diagram(json_data)
            except (KeyError, TypeError, AttributeError) as exc:
                raise ConversionError(
                    f"Malformed Component diagram payload: {exc}"
                ) from exc
            output_file_path = os.path.join(temp_dir, "component_model.py")
            component_model_to_code(
                model=component_model, file_path=output_file_path,
            )
            file_content = Path(output_file_path).read_bytes()
            return Response(
                content=file_content,
                media_type="text/plain",
                headers={
                    "Content-Disposition": 'attachment; filename="component_model.py"',
                },
            )

        elif elements_data.get("type") == DEPLOYMENT_DIAGRAM_TYPE:
            try:
                deployment_model = process_deployment_diagram(json_data)
            except (KeyError, TypeError, AttributeError) as exc:
                raise ConversionError(
                    f"Malformed Deployment diagram payload: {exc}"
                ) from exc
            output_file_path = os.path.join(temp_dir, "deployment_model.py")
            deployment_model_to_code(
                model=deployment_model, file_path=output_file_path,
            )
            file_content = Path(output_file_path).read_bytes()
            return Response(
                content=file_content,
                media_type="text/plain",
                headers={
                    "Content-Disposition": 'attachment; filename="deployment_model.py"',
                },
            )

        else:
            raise ValueError(
                f"Unsupported or missing diagram type: {elements_data.get('type')}"
            )


def _import_repair_warnings(
    repairs: list[str], unread: list[str] | None = None, trace_warnings: list[str] = (),
) -> list[dict] | None:
    """What the import changed, could not read or left out in a BUML file, in the response's warning shape."""
    return (
        [{"code": "buml-import-repaired", "message": message} for message in repairs]
        + [{"code": "buml-import-partial", "message": message} for message in unread or []]
        + [{"code": "trace-not-imported", "message": message} for message in trace_warnings]
    ) or None


@router.post("/get-project-json-model", response_model=ProjectExportResponse)
@handle_endpoint_errors("get_project_json_model")
async def get_project_json_model(buml_file: UploadFile = File(...)):
    content = await buml_file.read()
    validate_upload(buml_file, max_size=MAX_BUML_SIZE, allowed_extensions=ALLOWED_BUML_EXTENSIONS, content=content)
    validate_file_content(content, buml_file.filename or "")
    buml_content = content.decode("utf-8")

    def convert():
        repairs: list[str] = []
        parsed_project = project_to_json(buml_content, repairs)
        trace, trace_warnings = import_project_trace(buml_content, parsed_project)
        return parsed_project, trace, _import_repair_warnings(repairs, trace_warnings=trace_warnings)

    # Loading a project and its trace is CPU work: off the event loop.
    parsed_project, trace, warnings = await asyncio.to_thread(convert)
    return {
        "project": parsed_project,
        "exportedAt": datetime.now(timezone.utc).isoformat(),
        "version": API_VERSION,
        "trace": trace,
        "warnings": warnings,
    }

@router.post("/get-json-model", response_model=DiagramExportResponse)
@handle_endpoint_errors("get_single_json_model")
async def get_single_json_model(buml_file: UploadFile = File(...), existing_model: str = Form(None)):
    """
    Convert a BUML Python file to JSON format for single diagram import.
    This endpoint handles both full project files and single diagram files.

    When `existing_model` is provided (as a stringified v4 diagram JSON of the
    diagram the file updates), the imported diagram is laid out like it:
    matched elements keep their id, position and size, new ones are placed
    next to a neighbour. `warnings` then reports what was kept, added and not
    in the file. Class, Agent and State Machine diagrams only.
    """
    content = await buml_file.read()
    validate_upload(buml_file, max_size=MAX_BUML_SIZE, allowed_extensions=ALLOWED_BUML_EXTENSIONS, content=content)
    validate_file_content(content, buml_file.filename or "")
    buml_content = content.decode("utf-8")

    safe_filename = os.path.basename(buml_file.filename) if buml_file.filename else ""
    title = safe_filename.rsplit('.', 1)[0] if safe_filename else "Imported Diagram"
    # Loading a model is CPU work: off the event loop.
    return await asyncio.to_thread(_import_single_diagram, buml_content, title, existing_model)


def _import_single_diagram(buml_content: str, title: str, existing_model: str | None) -> dict:
    """The ``/get-json-model`` response for a B-UML file: its model, or a project's active diagram."""
    repairs: list[str] = []
    unread: list[str] = []
    is_project = PROJECT_CONSTRUCTOR in model_constructors(buml_content)
    diagram_type = None if is_project else detect_diagram_type(buml_content)
    model = None
    try:
        if is_project:
            diagram_type, entry = _active_project_diagram(project_to_json(buml_content, repairs))
            if entry is not None:
                title = entry.get("title") or title
                model = entry["model"]
        elif diagram_type:
            logger.info("Detected %s, parsing...", diagram_type)
            diagram_type, model = single_diagram_to_json(buml_content, diagram_type, repairs, unread)
            if diagram_type == "ObjectDiagram":
                unread.append("The file also holds the class diagram of these objects. "
                              "Import it as a project to get both diagrams.")
    except ConversionError:
        raise  # It names the problem itself.
    except Exception as error:
        logger.error("Parsing the B-UML file as %s failed: %s", diagram_type or "a project", error)
        raise ValueError(f"Could not import the BUML file: {error}") from error

    if model is None:
        raise ValueError(
            "Could not parse BUML file. The file format was not recognized as a valid BUML diagram or project. "
            f"Supported formats: {', '.join(SINGLE_DIAGRAM_TYPES)}, or Project."
        )

    model = {**model, "type": diagram_type}
    warnings = _import_repair_warnings(repairs, unread) or []
    if existing_model is not None:
        model, layout_warnings = adopt_existing_layout(existing_model, model, diagram_type)
        warnings.extend(layout_warnings)

    # Return the diagram in the format expected by the frontend
    return {
        "title": title,
        "model": model,
        "diagramType": diagram_type,
        "exportedAt": datetime.now(timezone.utc).isoformat(),
        "version": API_VERSION,
        "warnings": warnings or None,
    }


def _active_project_diagram(project: dict) -> tuple[str | None, dict | None]:
    """``(model type, entry)`` of the diagram a one-diagram import takes from a project.

    The active diagram when it has content, else the first type that has one.
    """
    diagrams = project.get("diagrams") or {}
    indices = project.get("currentDiagramIndices") or {}
    priority = [
        project.get("currentDiagramType"),
        "ClassDiagram", "ObjectDiagram", "StateMachineDiagram", "AgentDiagram", "GUINoCodeDiagram", "NNDiagram",
        "QuantumCircuitDiagram", BPMN_PROJECT_DIAGRAM_KEY, KG_DIAGRAM_TYPE, "ComponentDiagram",
        DEPLOYMENT_DIAGRAM_TYPE, "UserDiagram",
    ]
    for diagram_type in priority:
        entries = diagrams.get(diagram_type) or []
        if not entries:
            continue
        index = indices.get(diagram_type, 0)
        entry = entries[index if isinstance(index, int) and 0 <= index < len(entries) else 0]
        model = entry.get("model") or {}
        # GUI models hold pages and quantum circuits cols; the others nodes and edges.
        if any(model.get(key) for key in ("nodes", "edges", "pages", "cols")):
            # The project bucket key is "BPMN"; the model type on the wire is "BPMNDiagram".
            return (BPMN_DIAGRAM_TYPE if diagram_type == BPMN_PROJECT_DIAGRAM_KEY else diagram_type), entry
    return None, None

@router.post("/get-svg")
@handle_endpoint_errors("get_svg")
async def get_svg(buml_file: UploadFile = File(...)):
    """
    Convert a B-UML class-diagram file to an auto-laid-out SVG image.

    Pipeline: parse the B-UML to a DomainModel, convert it to the editor JSON
    model, then delegate rendering to the WME Node server (headless editor),
    which runs ELK auto-layout and exports SVG. The Node server base URL is read
    from the WME_NODE_SERVER_URL env var (default http://localhost:8080).
    """
    content = await buml_file.read()
    validate_upload(buml_file, max_size=MAX_BUML_SIZE, allowed_extensions=ALLOWED_BUML_EXTENSIONS, content=content)
    validate_file_content(content, buml_file.filename or "")
    buml_content = content.decode("utf-8")

    domain_model = parse_buml_content(buml_content)
    if not domain_model or len(domain_model.types) == 0:
        raise HTTPException(status_code=400, detail="No class/enumeration types found in the B-UML model")

    diagram_json = class_buml_to_json(domain_model)

    node_server_url = BackendSettings().wme_node_server_url.rstrip("/")
    try:
        render_response = await asyncio.to_thread(
            requests.post,
            f"{node_server_url}/api/svg",
            json={"model": diagram_json, "autoLayout": True},
            timeout=30,
        )
        render_response.raise_for_status()
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"SVG render service unavailable: {exc}") from exc

    svg = render_response.json().get("svg")
    if not svg:
        raise HTTPException(status_code=502, detail="SVG render service returned no SVG content")

    # Safety net: the renderer sizes the canvas to node/edge geometry but omits
    # association-end labels, so self-referential associations clip on the left.
    # Expand the viewport to fit all content before returning.
    svg = fit_svg_viewbox_to_content(svg)

    return Response(
        content=svg,
        media_type="image/svg+xml",
        headers={"Content-Disposition": 'inline; filename="diagram.svg"'},
    )

@router.post("/csv-to-domain-model", response_model=DiagramExportResponse)
@handle_endpoint_errors("csv_to_domain_model_endpoint")
async def csv_to_domain_model_endpoint(files: list[UploadFile] = File(...)):
    """
    Accepts one or more CSV or XLSX files and returns a B-UML domain model as JSON.
    XLSX files are converted to CSV (first worksheet) before reverse engineering.
    """
    file_paths = []
    with tempfile.TemporaryDirectory(prefix=CSV_TEMP_DIR_PREFIX) as temp_dir:
        # Save uploaded files to temp dir
        for file in files:
            file_content = await file.read()
            validate_upload(
                file,
                max_size=MAX_CSV_SIZE,
                allowed_extensions=ALLOWED_SPREADSHEET_EXTENSIONS,
                content=file_content,
            )
            validate_file_content(file_content, file.filename or "")
            safe_filename = os.path.basename(file.filename)
            _, ext = os.path.splitext(safe_filename)
            ext = ext.lower()

            if ext == ".xlsx":
                csv_name = os.path.splitext(safe_filename)[0] + ".csv"
                file_path = os.path.join(temp_dir, csv_name)
                await run_in_threadpool(_xlsx_bytes_to_csv_file, file_content, file_path)
            else:
                file_path = os.path.join(temp_dir, safe_filename)
                await write_file_async(file_path, file_content)
            file_paths.append(file_path)

        return await run_in_threadpool(_convert_spreadsheets, file_paths)


def _convert_spreadsheets(file_paths: list[str]) -> dict:
    """Parse and serialize while the request's temporary directory is still live."""
    domain_model = csv_to_domain_model(file_paths, model_name="ClassDiagram")
    if not domain_model or not getattr(domain_model, "types", None):
        raise ValueError("No types found in domain model")

    return {
        "title": "ClassDiagram",
        "model": {**class_buml_to_json(domain_model), "type": "ClassDiagram"},
        "diagramType": "ClassDiagram",
        "exportedAt": datetime.now(timezone.utc).isoformat(),
        "version": API_VERSION,
    }


@router.post("/text-to-domain-model", response_model=DiagramExportResponse)
@handle_endpoint_errors("text_to_domain_model_endpoint")
async def text_to_domain_model_endpoint(slots: TextImportSlotsDep, file: UploadFile = File(...)):
    """
    Reads a SQL script (``CREATE TABLE``), a PlantUML class diagram or a draw.io class diagram, and returns its B-UML
    domain model as JSON, in the same shape as ``/csv-to-domain-model``. The extension of the file says the format; of
    a ``.txt`` file, its content does. ``warnings`` names what the class diagram does not hold.
    """
    content = await file.read(MAX_TEXT_SIZE + 1)
    validate_upload(file, max_size=MAX_TEXT_SIZE, allowed_extensions=TEXT_EXTENSIONS, content=content)
    filename = os.path.basename(file.filename or "")
    model, left_out = await run_in_threadpool(text_to_class_diagram, content, filename, slots)
    return {
        "title": os.path.splitext(filename)[0],
        "model": model,
        "diagramType": "ClassDiagram",
        "exportedAt": datetime.now(timezone.utc).isoformat(),
        "version": API_VERSION,
        "warnings": [{"code": "left-out", "message": message} for message in left_out] or None,
    }


@router.get("/sdmx-providers", response_model=SdmxProvidersResponse)
@handle_endpoint_errors("get_sdmx_providers")
async def get_sdmx_providers():
    """The preset SDMX providers the "From Data" import offers, and whether custom URLs are accepted."""
    return {"providers": sdmx_providers(), "customUrlAllowed": custom_urls_allowed()}


@router.post("/sdmx-to-domain-model", response_model=DiagramExportResponse)
@handle_endpoint_errors("sdmx_to_domain_model_endpoint")
async def sdmx_to_domain_model_endpoint(request: SdmxImportRequest, slots: SdmxImportSlotsDep):
    """
    Reads the structure of an SDMX dataflow (a preset provider or an https SDMX 2.1 API) and returns
    its B-UML domain model as JSON, in the same shape as ``/csv-to-domain-model``.
    """
    domain_model = await asyncio.to_thread(
        sdmx_to_domain_model,
        request.dataflow,
        provider=request.provider,
        base_url=request.baseUrl,
        agency=request.agency,
        version=request.version,
        model_name=request.modelName,
        slots=slots,
    )

    diagram_type = "ClassDiagram"
    diagram_json = class_buml_to_json(domain_model)
    return {
        "title": domain_model.name,
        "model": {**diagram_json, "type": diagram_type},
        "diagramType": diagram_type,
        "exportedAt": datetime.now(timezone.utc).isoformat(),
        "version": API_VERSION,
    }


@router.post("/get-json-model-from-image", response_model=DiagramExportResponse)
@handle_endpoint_errors("get_json_model_from_image")
async def get_json_model_from_image(
    image_file: UploadFile = File(...),
    api_key: str = Form(...),
    existing_model: str = Form(None),
):
    """
    Accepts a PNG or JPEG image and an OpenAI API key, uses BESSER's imagetouml feature to transform the image into a BUML class diagram, then converts the BUML to JSON and returns the JSON object.

    When `existing_model` is provided (as a stringified diagram JSON of an existing
    ClassDiagram), the image is merged into that model — same-name classes are
    preserved, new ones are added — and the merged diagram is returned.
    """
    # Save uploaded image to a temp folder
    image_content = await image_file.read()
    validate_upload(image_file, max_size=MAX_IMAGE_SIZE, allowed_extensions=ALLOWED_IMAGE_EXTENSIONS, content=image_content)
    validate_file_content(image_content, image_file.filename or "")

    existing_domain_model = None
    if existing_model:
        try:
            existing_json = json.loads(existing_model)
            ensure_not_legacy_payload(existing_json, "ClassDiagram", "existing_model")
            if existing_json.get("model", {}).get("nodes") or existing_json.get("nodes"):
                payload = existing_json if "model" in existing_json else {"title": "Existing", "model": existing_json}
                existing_domain_model = process_class_diagram(payload)
        except (json.JSONDecodeError, ValueError):
            existing_domain_model = None

    with tempfile.TemporaryDirectory(prefix=f"{TEMP_DIR_PREFIX}{uuid.uuid4().hex}_") as temp_dir:
        safe_filename = os.path.basename(image_file.filename)
        image_path = os.path.join(temp_dir, safe_filename)
        await write_file_async(image_path, image_content)

        # Create a folder for the image as expected by mockup_to_buml
        image_folder = os.path.join(temp_dir, "images")
        os.makedirs(image_folder, exist_ok=True)
        os.rename(image_path, os.path.join(image_folder, safe_filename))

        # Use image_to_buml to generate DomainModel from image and API key
        # Find the image file path
        image_files = [f for f in os.listdir(image_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if not image_files:
            raise HTTPException(status_code=400, detail="No valid image file found.")
        image_path = os.path.join(image_folder, image_files[0])

        messages: list[str] = []
        domain_model = await asyncio.to_thread(
            image_to_buml,
            image_path=image_path,
            openai_token=api_key,
            existing_model=existing_domain_model,
            messages=messages,
        )
        if existing_domain_model is not None:
            # The merge rebuilds the model; keep the ids of the elements that were there.
            adopt_element_ids(domain_model, existing_domain_model)
        diagram_json = class_buml_to_json(domain_model)

        diagram_title = diagram_json.get("title", "Imported Class Diagram")
        diagram_type = "ClassDiagram"
        return {
            "title": diagram_title,
            "model": {**diagram_json, "type": diagram_type},
            "diagramType": diagram_type,
            "exportedAt": datetime.now(timezone.utc).isoformat(),
            "version": API_VERSION,
            "warnings": [{"code": "image-import", "message": message} for message in messages] or None,
        }

@router.post("/transform-agent-model-json")
@handle_endpoint_errors("transform_agent_model_json")
async def transform_agent_model_json(input_data: DiagramInput):
    """Transform an agent JSON model using the generator and return personalized_agent_model as JSON."""
    with tempfile.TemporaryDirectory(prefix=f"{AGENT_TEMP_DIR_PREFIX}{uuid.uuid4().hex}_") as temp_dir:
        json_data = input_data.model_dump()
        raw_config = json_data.get("config") if isinstance(json_data.get("config"), dict) else None
        fallback_config = input_data.config if isinstance(input_data.config, dict) else None
        base_config = raw_config if raw_config is not None else fallback_config
        if base_config is None:
            raise HTTPException(status_code=400, detail="Config is required for transformation")

        logger.debug("[Agent transform] config: %s", json.dumps(sanitize_config(base_config), indent=2, default=str))
        config = deepcopy(base_config)
        user_profile_payload = config.get("userProfileModel") if isinstance(config, dict) else None
        ensure_not_legacy_payload(user_profile_payload, "UserDiagram", "config.userProfileModel")
        if isinstance(user_profile_payload, dict):
            config["userProfileModel"] = generate_user_profile_document(user_profile_payload)
        elif isinstance(config, dict) and "userProfileModel" in config:
            config.pop("userProfileModel", None)

        json_data["config"] = config
        # Convert to BUML model
        # The generator takes the in-memory model. Serializing it to Python and
        # importing that would run the user's code actions and tool code here.
        # A conversion keeps a transition the agent could not run, with a logged warning.
        agent_model = process_agent_diagram(json_data, warnings=[])

        generator_info = get_generator_info("agent")
        generator_class = generator_info.generator_class
        # Imported here: the generator is registered in this backend's generator config.
        from besser.generators.agents.baf_generator import GenerationMode

        generation_output_dir = os.path.join(temp_dir, OUTPUT_DIR_NAME)
        generator_instance = generator_class(
            agent_model,
            config=config,
            openai_api_key=extract_openai_api_key(config),
            output_dir=generation_output_dir,
            # Only the personalized model is returned: skip rendering the agent code.
            generation_mode=GenerationMode.PERSONALIZED_ONLY,
        )
        await asyncio.to_thread(generator_instance.generate)

        # Some generator implementations still emit files in temp_dir directly.
        candidate_paths = [
            os.path.join(generation_output_dir, "personalized_agent_model.json"),
            os.path.join(temp_dir, "personalized_agent_model.json"),
        ]
        personalized_json_path = next((path for path in candidate_paths if os.path.isfile(path)), None)

        if personalized_json_path:
            personalized_json = await _read_json_file(personalized_json_path)
        else:
            # Fallback: serialize the personalized in-memory model and convert it to JSON.
            try:
                personalized_agent_file = os.path.join(temp_dir, "personalized_agent_model.py")
                agent_model_to_code(generator_instance.model, personalized_agent_file)

                personalized_buml = await read_file_async(personalized_agent_file, "r", encoding="utf-8")
                personalized_json = agent_buml_to_json(personalized_buml)
            except Exception as conversion_error:
                logger.exception("Failed to build fallback personalized agent JSON")
                raise ConversionError(
                    "personalized_agent_model.json not found after generation "
                    f"and fallback conversion failed: {conversion_error}"
                ) from conversion_error

        return {
            "model": personalized_json,
            "diagramType": "AgentDiagram",
            "exportedAt": datetime.now(timezone.utc).isoformat(),
            "version": API_VERSION,
        }


