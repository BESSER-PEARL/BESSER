"""
Validation Router

Handles all diagram validation endpoints for the BESSER web modeling editor backend.
"""

import asyncio
import logging
import re

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

# Backend models
from besser.utilities.web_modeling_editor.backend.models import (
    DiagramInput,
)
from besser.utilities.web_modeling_editor.backend.models.responses import (
    ConstraintSimplificationResponse,
    IncrementalPreanalysisResponse,
    ValidationResponse,
)

from besser.BUML.metamodel.structural import ValidationIssue
from besser.generators.action_language.RESTGenerator import method_issues

# Backend services - Converters
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram,
    process_bpmn_diagram,
    process_state_machine,
    process_agent_diagram,
    process_object_diagram,
    process_nn_diagram,
    process_component_diagram,
    process_deployment_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.converters.element_ids import is_valid_element_id
from besser.utilities.web_modeling_editor.backend.constants.constants import (
    BPMN_DIAGRAM_TYPES,
    DEPLOYMENT_DIAGRAM_TYPE,
    KG_DIAGRAM_TYPE,
)
from besser.utilities.web_modeling_editor.backend.services.kg.payloads import parse_kg_diagram
from besser.utilities.web_modeling_editor.backend.services.kg.validation import (
    validate_knowledge_graph,
)
from besser.utilities.web_modeling_editor.backend.constants.user_buml_model import (
    domain_model as user_reference_domain_model,
)

# Backend services - Validators
from besser.utilities.web_modeling_editor.backend.services.validators.ocl_checker import (
    OCL_CHECK_FAILED_MESSAGE,
    check_ocl_constraint,
    contract_warnings,
)
from besser.utilities.web_modeling_editor.backend.services.validators.alloy.semantic_consistency import (
    check_semantic_consistency,
    generate_object_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.ocl.constraint_simplification import (
    constraint_simplification,
)
from besser.utilities.web_modeling_editor.backend.services.ocl.incremental_preanalysis import (
    incremental_preanalysis,
)

# Centralized error handling
from besser.utilities.web_modeling_editor.backend.dependencies import (
    KgConsistencySlotsDep,
    SemanticCheckSlotsDep,
    SettingsDep,
)
from besser.utilities.web_modeling_editor.backend.routers.error_handler import (
    handle_endpoint_errors,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import (
    ConversionError,
)
from besser.utilities.web_modeling_editor.backend.services.utils.user_profile_utils import (
    reinject_hidden_containers,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/besser_api", tags=["validation"])

OCL_SYNTAX_ONLY_WARNING = (
    "OCL invariants were checked for syntax only; evaluation is disabled on this server "
    "(BESSER_ENABLE_OCL_EVALUATION)."
)


def _unnamed_users(model: dict) -> tuple[list[str], list[str]]:
    """Return unnamed User node ids and those needing a ``name`` attribute row."""
    unnamed, missing = [], []
    for node in model.get("nodes") or []:
        data = node.get("data") if isinstance(node, dict) else None
        if not isinstance(data, dict) or node.get("type") != "UserModelName" or data.get("className") != "User":
            continue
        name_rows = []
        for row in data.get("attributes") or []:
            if not isinstance(row, dict):
                continue
            # A row has a bare name with its value in ``value``, or a legacy "name = value" name.
            parts = re.split(r"<=|>=|==|=|<|>", str(row.get("name") or ""), maxsplit=1)
            if parts[0].strip() == "name":
                value = parts[1] if len(parts) > 1 else row.get("value", row.get("defaultValue"))
                name_rows.append(str(value or "").strip())
        if not name_rows or not any(name_rows):
            unnamed.append(node.get("id"))
            if not name_rows:
                missing.append(node.get("id"))
    return unnamed, missing


def _diagram_element_ids(model: dict) -> set[str]:
    """The ids of the diagram's nodes, edges and node rows (attributes, methods, OCL rows, ...)."""
    ids = set()
    items = [item for key in ("nodes", "edges") if isinstance(model.get(key), list) for item in model[key]]
    for item in items:
        if not isinstance(item, dict):
            continue
        ids.add(item.get("id"))
        data = item.get("data")
        for rows in (data.values() if isinstance(data, dict) else ()):
            if isinstance(rows, list):
                ids.update(row.get("id") for row in rows if isinstance(row, dict))
    return {i for i in ids if is_valid_element_id(i)}


def _findings(result: dict, diagram_ids: set[str]) -> list[dict]:
    """One finding per message of the result's lists, pointing at the elements of the diagram it names."""
    findings = []
    for key, severity in (("errors", "error"), ("invalid_constraints", "error"),
                          ("warnings", "warning"), ("valid_constraints", "info")):
        for message in result.get(key) or []:
            element_ids = [i for i in getattr(message, "element_ids", ()) if i in diagram_ids]
            findings.append({"message": str(message), "severity": severity, "elementIds": element_ids})
    return findings


def _about(error: Exception) -> list[ValidationIssue]:
    """The lines of a conversion error, each pointing at the elements the error is about."""
    return [ValidationIssue(line, *getattr(error, "element_ids", ())) for line in str(error).splitlines()]


@router.post("/validate-diagram", response_model=ValidationResponse)
@handle_endpoint_errors("validate_diagram")
async def validate_diagram(input_data: DiagramInput, kg_slots: KgConsistencySlotsDep, settings: SettingsDep):
    """
    Validate diagram by converting to BUML and running metamodel validation.

    This is the unified validation endpoint that:
    1. Converts JSON to BUML (construction validation)
    2. Calls .validate() method on the model for structured metamodel validation
    3. For ClassDiagram/ObjectDiagram/UserDiagram: runs OCL constraint checks if conversion succeeded
    4. Returns unified validation results with errors, warnings, and OCL results; ``findings``
       repeats each message with the ids of the diagram elements it is about

    ``contract_warnings`` repeats, with a code, the warnings the Spec-Driven Agent turns
    into blockers. ``failure`` is set when a check could not run to the end.
    """
    result = await _validation_result(input_data, kg_slots, settings)
    result["findings"] = _findings(result, _diagram_element_ids(input_data.model or {}))
    return result


async def _validation_result(input_data: DiagramInput, kg_slots, settings) -> dict:
    """The validation response of ``validate_diagram`` without its ``findings``."""
    diagram_type = input_data.model.get("type") if input_data.model else None
    validation_errors = []
    validation_warnings = []
    failure = None
    missing_user_name_fields = []
    if diagram_type == "UserDiagram":
        # A warning, not an error: profiles saved before User.name existed, and those the
        # modeling agent builds, have none. The editor adds the missing rows.
        unnamed, missing_user_name_fields = _unnamed_users(input_data.model)
        if unnamed:
            validation_warnings.append(ValidationIssue(
                "One or more User profiles have no name. Enter a name for each User profile.", *unnamed
            ))
    buml_model = None
    object_model = None

    # Step 1: Convert to BUML (construction validation)
    try:
        if diagram_type == "ClassDiagram":
            json_data = {
                "title": input_data.title,
                "model": input_data.model
            }
            buml_model = process_class_diagram(json_data)

            # Run structured metamodel validation
            validation_result = buml_model.validate(raise_exception=False)
            validation_errors.extend(validation_result.get("errors", []))
            validation_warnings.extend(validation_result.get("warnings", []))
            if not validation_errors:
                validation_warnings.extend(method_issues(buml_model))

        elif diagram_type == "ObjectDiagram":
            reference_data = input_data.model.get("referenceDiagramData", {})
            if not reference_data:
                return {
                    "isValid": False,
                    "errors": ["Object diagram requires reference class diagram data"],
                    "warnings": [],
                    "message": "\u274c Validation failed"
                }

            # Process the reference class diagram first. v4 models always
            # carry ``title``; migrated ones may leave it empty.
            reference_title = reference_data.get("title")
            if not (reference_title or "").strip():
                reference_title = "Reference Classes"
            reference_json = {
                "title": reference_title,
                "model": {
                    "nodes": reference_data.get("nodes", []),
                    "edges": reference_data.get("edges", []),
                }
            }
            buml_model = process_class_diagram(reference_json)

            # Validate the domain model first
            domain_validation = buml_model.validate(raise_exception=False)
            validation_errors.extend(domain_validation.get("errors", []))
            validation_warnings.extend(domain_validation.get("warnings", []))

            # If domain model is valid, process and validate object model
            if domain_validation.get("success", False):
                object_model = process_object_diagram(input_data.model_dump(), buml_model)
                object_validation = object_model.validate(raise_exception=False)
                validation_errors.extend(object_validation.get("errors", []))
                validation_warnings.extend(object_validation.get("warnings", []))

        elif diagram_type == "UserDiagram":
            buml_model = user_reference_domain_model
            domain_validation = buml_model.validate(raise_exception=False)
            validation_errors.extend(domain_validation.get("errors", []))
            # The reference model is BESSER's, not the user's: its warnings are not theirs to fix,
            # and the editor asks before generating from a model with warnings.

            if domain_validation.get("success", False):
                preprocessed = reinject_hidden_containers(input_data.model_dump())
                object_model = process_object_diagram(preprocessed, buml_model)
                object_validation = object_model.validate(raise_exception=False)
                validation_errors.extend(object_validation.get("errors", []))
                validation_warnings.extend(object_validation.get("warnings", []))

        elif diagram_type == "StateMachineDiagram":
            state_machine = process_state_machine(input_data.model_dump())

            # StateMachine does not inherit DomainModel.validate(), so
            # perform basic structural validation here.
            if not state_machine.states:
                validation_errors.append("State machine has no states.")
            else:
                has_initial = any(s.initial for s in state_machine.states)
                if not has_initial:
                    validation_errors.append("State machine has no initial state.")

                # Check for duplicate state names
                state_names = [s.name for s in state_machine.states]
                seen = set()
                for sn in state_names:
                    if sn in seen:
                        validation_errors.append(f"Duplicate state name: '{sn}'.")
                    seen.add(sn)

                validation_errors.extend(state_machine.auto_transition_problems())

        elif diagram_type == "AgentDiagram":
            try:
                # process_agent_diagram validates at build time; the returned
                # model is unused here — we only care whether validation raised.
                process_agent_diagram(input_data.model_dump())
            except ValueError as e:
                validation_errors.extend(str(e).splitlines())

        elif diagram_type == KG_DIAGRAM_TYPE:
            kg = parse_kg_diagram(input_data.model_dump())
            # The preflight and the OWL/SHACL consistency check, as in the
            # editor's Refine KG modal (see services/kg/validation.py).
            kg_errors, kg_warnings, failure = await validate_knowledge_graph(kg, kg_slots)
            validation_errors.extend(kg_errors)
            validation_warnings.extend(kg_warnings)

        elif diagram_type == "GUINoCodeDiagram":
            return {
                "isValid": True,
                "message": "\u2705 GUI diagram is valid",
                "errors": [],
                "warnings": []
            }

        elif diagram_type == "NNDiagram":
            try:
                nn_model = process_nn_diagram(input_data.model_dump())
            except ValueError as e:
                validation_errors.extend(str(e).splitlines())
            else:
                if nn_model is not None:
                    nn_validation = nn_model.validate(raise_exception=False)
                    validation_errors.extend(nn_validation["errors"])
                    validation_warnings.extend(nn_validation["warnings"])

        elif diagram_type in BPMN_DIAGRAM_TYPES:
            try:
                bpmn_model = process_bpmn_diagram(input_data.model_dump())
            except (ConversionError, ValueError) as e:
                validation_errors.extend(str(e).splitlines())
            else:
                bpmn_validation = bpmn_model.validate(raise_exception=False)
                validation_errors.extend(bpmn_validation.get("errors", []))
                validation_warnings.extend(bpmn_validation.get("warnings", []))

        elif diagram_type == "QuantumCircuitDiagram":
            return {
                "isValid": True,
                "message": "\u2705 Quantum Circuit diagram is valid",
                "errors": [],
                "warnings": []
            }

        elif diagram_type in ("ComponentDiagram", DEPLOYMENT_DIAGRAM_TYPE):
            # Conversion and construction errors are collected by the handlers below.
            processor = (process_component_diagram if diagram_type == "ComponentDiagram"
                         else process_deployment_diagram)
            result = processor(input_data.model_dump()).validate(raise_exception=False)
            validation_errors.extend(result["errors"])
            validation_warnings.extend(result["warnings"])

        else:
            return {
                "isValid": False,
                "errors": [f"Unsupported diagram type: {diagram_type}"],
                "warnings": [],
                "message": "\u274c Validation failed"
            }

    except ConversionError as e:
        # Structured conversion errors (e.g. malformed multiplicity strings).
        # These are expected user-input problems, not server bugs.
        logger.warning("Conversion error during validation: %s", e)
        validation_errors.extend(_about(e))
    except ValueError as e:
        # Construction validation errors (from BUML creation setters)
        logger.warning("Construction validation error: %s", e)
        validation_errors.extend(_about(e))
    except Exception:
        # A bug, not a problem with the diagram: the message describes our
        # internals and helps nobody drawing a diagram. Traceback to the log, one
        # sentence to the caller - as the OCL check below already does.
        logger.exception("Unexpected error during diagram conversion/validation")
        validation_errors.append("An unexpected error occurred during validation.")
        failure = "internal_error"

    # Step 2: If BUML model created successfully AND it's a diagram with OCL support
    ocl_results = None
    if buml_model and diagram_type in ["ClassDiagram", "ObjectDiagram", "UserDiagram"] and len(validation_errors) == 0:
        try:
            if diagram_type in ["ObjectDiagram", "UserDiagram"] and object_model:
                # Off by default: the evaluator runs Python built from the diagram's values.
                evaluate = settings.ocl_evaluation_enabled
                ocl_results = check_ocl_constraint(buml_model, object_model, evaluate=evaluate)
                # A user diagram's invariants are BESSER's reference model's, not the
                # user's (see Step 1); their entries in valid_constraints say it.
                if not evaluate and diagram_type == "ObjectDiagram" and buml_model.constraints:
                    validation_warnings.append(OCL_SYNTAX_ONLY_WARNING)
            else:
                ocl_results = check_ocl_constraint(buml_model)
            if ocl_results.get("message") == OCL_CHECK_FAILED_MESSAGE:
                failure = "internal_error"

            # Add OCL warnings if present
            if hasattr(buml_model, "ocl_warnings") and buml_model.ocl_warnings:
                validation_warnings.extend(buml_model.ocl_warnings)
            # Constraints that parse but cannot be evaluated on the object diagram
            validation_warnings.extend(ocl_results.get("warnings", []))

        except Exception:
            logger.exception("Unexpected error during OCL constraint check")
            validation_warnings.append("OCL constraint check encountered an unexpected error.")
            failure = "internal_error"

    # Step 3: Build unified response
    is_valid = len(validation_errors) == 0
    response = {
        "isValid": is_valid,
        "errors": validation_errors,
        "warnings": validation_warnings,
        "message": "\u2705 Diagram is valid" if is_valid else "\u274c Validation failed",
        "contract_warnings": contract_warnings(validation_warnings),
        "failure": failure,
    }
    if missing_user_name_fields:
        response["missing_user_name_fields"] = missing_user_name_fields

    # Add OCL-specific results if available
    if ocl_results:
        response["valid_constraints"] = ocl_results.get("valid_constraints", [])
        response["invalid_constraints"] = ocl_results.get("invalid_constraints", [])
        if ocl_results.get("message"):
            response["ocl_message"] = ocl_results["message"]

    return response


@router.post("/ocl/incremental-preanalysis", response_model=IncrementalPreanalysisResponse)
@handle_endpoint_errors("incremental_preanalysis")
async def ocl_incremental_preanalysis(input_data: DiagramInput):
    """Compute the structural events that may violate each invariant.

    Class diagrams only. The computation runs when the editor asks for it.
    Parsing and validation are unchanged.
    """
    return await asyncio.to_thread(incremental_preanalysis, {
        "id": input_data.id,
        "title": input_data.title,
        "model": input_data.model,
    })


@router.post("/ocl/constraint-simplification", response_model=ConstraintSimplificationResponse)
@handle_endpoint_errors("constraint_simplification")
async def ocl_constraint_simplification(input_data: DiagramInput):
    """Rewrite each invariant into chapter-3 normal form.

    Class diagrams only. The editor asks for it from Generate → Constraints
    → Constraint simplification. An unchanged expression is left as it is
    and gets no comment.
    """
    return await asyncio.to_thread(constraint_simplification, {
        "id": input_data.id,
        "title": input_data.title,
        "model": input_data.model,
    })


@router.post("/check-ocl", response_model=ValidationResponse)
@handle_endpoint_errors("check_ocl")
async def check_ocl(input_data: DiagramInput, kg_slots: KgConsistencySlotsDep, settings: SettingsDep):
    """
    Deprecated: Use /validate-diagram instead.
    This endpoint is kept for backwards compatibility and redirects to the new unified validation.
    """
    logger.warning("/check-ocl is deprecated. Use /validate-diagram instead.")
    return await validate_diagram(input_data, kg_slots, settings)


# Headers of the Server-Sent Events streams: no caching, and no buffering by proxies such as nginx
_SSE_HEADERS = {"Cache-Control": "no-cache, no-transform", "Connection": "keep-alive", "X-Accel-Buffering": "no"}


@router.post("/semantic-consistency-check", response_class=StreamingResponse)
@handle_endpoint_errors("semantic_consistency_check")
async def semantic_consistency_check(input_data: DiagramInput, slots: SemanticCheckSlotsDep) -> StreamingResponse:
    """Searches for an instance of a class diagram and its OCL invariants with the Alloy Analyzer.

    The search tries increasingly larger scopes (objects per class) and streams its progress as
    Server-Sent Events. A search that finds nothing says in its ``message`` what it searched and
    why it stopped: "No instance within N objects per class, integers in [a, b], ...", "Timed out
    searching within ..." or "Too large to search within ...". While the Alloy Analyzer runs, SSE
    comment lines are sent as heartbeats. Answers 503, without a stream, while
    ``BESSER_ALLOY_MAX_CONCURRENT_CHECKS`` checks are running.
    """
    return StreamingResponse(
        check_semantic_consistency(input_data, slots=slots), media_type="text/event-stream", headers=_SSE_HEADERS
    )


@router.post("/generate-object-diagram", response_class=StreamingResponse)
@handle_endpoint_errors("generate_object_diagram")
async def generate_object_diagram_endpoint(
    input_data: DiagramInput, slots: SemanticCheckSlotsDep
) -> StreamingResponse:
    """Generates an object diagram of a class diagram that satisfies its OCL invariants.

    Searches as ``/semantic-consistency-check`` does; the event of the instance found carries it
    as an object diagram, in ``object_model``.
    """
    return StreamingResponse(
        generate_object_diagram(input_data, slots=slots), media_type="text/event-stream", headers=_SSE_HEADERS
    )
