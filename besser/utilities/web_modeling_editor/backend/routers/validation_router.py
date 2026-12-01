"""
Validation Router

Handles all diagram validation endpoints for the BESSER web modeling editor backend.
"""

import logging
import re

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

# Backend models
from besser.utilities.web_modeling_editor.backend.models import (
    DiagramInput,
)
from besser.utilities.web_modeling_editor.backend.models.responses import (
    ValidationResponse,
)

# Backend services - Converters
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram,
    process_state_machine,
    process_agent_diagram,
    process_object_diagram,
    process_nn_diagram,
    process_component_diagram,
    process_deployment_diagram,
    process_bpmn_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.kg.payloads import parse_kg_diagram
from besser.utilities.web_modeling_editor.backend.services.kg.validation import (
    validate_knowledge_graph,
)
from besser.utilities.web_modeling_editor.backend.constants.user_buml_model import (
    domain_model as user_reference_domain_model,
)
from besser.utilities.web_modeling_editor.backend.constants.constants import (
    BPMN_DIAGRAM_TYPE,
    DEPLOYMENT_DIAGRAM_TYPE,
    KG_DIAGRAM_TYPE,
)

# Backend services - Validators
from besser.utilities.web_modeling_editor.backend.services.validators import (
    check_ocl_constraint,
)
from besser.utilities.web_modeling_editor.backend.services.validators.alloy.semantic_consistency import (
    check_semantic_consistency,
    generate_object_diagram,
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


def _user_name_attribute_errors(model: dict) -> list:
    """Errors for user-diagram elements whose ``name`` attribute contains whitespace."""
    elements = (model or {}).get("elements") or {}
    errors = []
    for element in elements.values():
        if not isinstance(element, dict):
            continue
        for attr_id in element.get("attributes") or []:
            attr = elements.get(attr_id)
            label = attr.get("name") if isinstance(attr, dict) else None
            if not isinstance(label, str) or "==" not in label:
                continue
            attr_name, value = (part.strip() for part in label.split("==", 1))
            if attr_name == "name" and any(ch.isspace() for ch in value):
                errors.append(
                    f"The name attribute of element '{element.get('name', '?')}' should not contain "
                    f"spaces (found '{value}'). Use underscores or camel case instead."
                )
    return errors


def _unnamed_users(model: dict) -> tuple[list[str], list[str]]:
    """Return unnamed User ids and those needing a name attribute row."""
    elements = model.get("elements") or {}
    unnamed, missing = [], []
    for element_id, user in elements.items():
        if not isinstance(user, dict) or user.get("type") != "UserModelName" or user.get("className") != "User":
            continue
        name_rows = []
        for attr_id in user.get("attributes") or []:
            attr = elements.get(attr_id)
            if not isinstance(attr, dict) or attr.get("type") != "UserModelAttribute":
                continue
            parts = re.split(r"<=|>=|==|=|<|>", str(attr.get("name") or ""), maxsplit=1)
            if parts[0].strip() == "name":
                name_rows.append(parts[1].strip() if len(parts) > 1 else "")
        if not name_rows or not any(name_rows):
            unnamed.append(element_id)
            if not name_rows:
                missing.append(element_id)
    return unnamed, missing


@router.post("/validate-diagram", response_model=ValidationResponse)
@handle_endpoint_errors("validate_diagram")
async def validate_diagram(input_data: DiagramInput, kg_slots: KgConsistencySlotsDep, settings: SettingsDep):
    """
    Validate diagram by converting to BUML and running metamodel validation.

    This is the unified validation endpoint that:
    1. Converts JSON to BUML (construction validation)
    2. Calls .validate() method on the model for structured metamodel validation
    3. For ClassDiagram/ObjectDiagram/UserDiagram: runs OCL constraint checks if conversion succeeded
    4. Returns unified validation results with errors, warnings, and OCL results
    """
    diagram_type = input_data.model.get("type") if input_data.model else None
    if diagram_type == "UserDiagram":
        unnamed, missing_fields = _unnamed_users(input_data.model)
        if unnamed:
            return {
                "isValid": False,
                "errors": ["One or more User profiles have no name. Enter a name for each User profile."],
                "message": "Validation failed: User profiles need names.",
                "missing_user_name_fields": missing_fields,
            }
    validation_errors = []
    validation_warnings = []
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

        elif diagram_type == "ObjectDiagram":
            reference_data = input_data.model.get("referenceDiagramData", {})
            if not reference_data:
                return {
                    "isValid": False,
                    "errors": ["Object diagram requires reference class diagram data"],
                    "warnings": [],
                    "message": "\u274c Validation failed"
                }

            # Process the reference class diagram first
            reference_json = {
                "title": reference_data.get("title", "Reference Classes"),
                "model": {
                    "elements": reference_data.get("elements", {}),
                    "relationships": reference_data.get("relationships", {})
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

            # The `name` attribute is used to build identifiers, so it cannot contain
            # spaces. Report it per element instead of the cryptic generated-name
            # error the BUML conversion would raise.
            name_errors = _user_name_attribute_errors(input_data.model)
            validation_errors.extend(name_errors)

            if domain_validation.get("success", False) and not name_errors:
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
            kg_errors, kg_warnings = await validate_knowledge_graph(kg, kg_slots)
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

        elif diagram_type == BPMN_DIAGRAM_TYPE:
            try:
                bpmn_model = process_bpmn_diagram(input_data.model_dump())
            except (ConversionError, ValueError) as e:
                validation_errors.extend(str(e).splitlines())
            else:
                bpmn_validation = bpmn_model.validate(raise_exception=False)
                validation_errors.extend(bpmn_validation["errors"])
                validation_warnings.extend(bpmn_validation["warnings"])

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
        validation_errors.extend(str(e).splitlines())
    except ValueError as e:
        # Construction validation errors (from BUML creation setters)
        logger.warning("Construction validation error: %s", e)
        validation_errors.extend(str(e).splitlines())
    except Exception:
        # A bug, not a problem with the diagram: the message describes our
        # internals and helps nobody drawing a diagram. Traceback to the log, one
        # sentence to the caller - as the OCL check below already does.
        logger.exception("Unexpected error during diagram conversion/validation")
        validation_errors.append("An unexpected error occurred during validation.")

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

            # Add OCL warnings if present
            if hasattr(buml_model, "ocl_warnings") and buml_model.ocl_warnings:
                validation_warnings.extend(buml_model.ocl_warnings)
            # Constraints that parse but cannot be evaluated on the object diagram
            validation_warnings.extend(ocl_results.get("warnings", []))

        except Exception:
            logger.exception("Unexpected error during OCL constraint check")
            validation_warnings.append("OCL constraint check encountered an unexpected error.")

    # Step 3: Build unified response
    is_valid = len(validation_errors) == 0
    response = {
        "isValid": is_valid,
        "errors": validation_errors,
        "warnings": validation_warnings,
        "message": "\u2705 Diagram is valid" if is_valid else "\u274c Validation failed"
    }

    # Add OCL-specific results if available
    if ocl_results:
        response["valid_constraints"] = ocl_results.get("valid_constraints", [])
        response["invalid_constraints"] = ocl_results.get("invalid_constraints", [])
        if ocl_results.get("message"):
            response["ocl_message"] = ocl_results["message"]

    return response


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
