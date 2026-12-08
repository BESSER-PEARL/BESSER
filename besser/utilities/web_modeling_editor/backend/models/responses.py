"""Standardized API response models."""
from datetime import UTC, datetime
from typing import Any, Literal, NotRequired

from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import TypedDict


class ResponseModel(BaseModel):
    """Base of the API's response models.

    Every field is sent, defaults included (no ``exclude_none``), so the OpenAPI
    schema marks them all as required. Not for a model that is also part of a
    request body: its schema would split into ``-Input`` / ``-Output``.
    """
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)


# What ``GitHubService.commit_tree`` reports for a commit it made.
CommitStatus = Literal["pushed", "merged", "conflict"]


# typing_extensions' TypedDict: pydantic needs it below Python 3.12.
class DeploymentUrls(TypedDict):
    """Links for a deployed repo; the live and dashboard ones only on a redeploy."""
    github: str
    render: str
    live_frontend: NotRequired[str]  # web app
    live_backend: NotRequired[str]  # web app
    live_chatbot: NotRequired[str]  # chatbot
    render_dashboard: NotRequired[str]


# Not a ResponseModel: under its schema setting pydantic would list the
# NotRequired links of DeploymentUrls as required. Every field is required instead.
class DeployToGitHubResponse(BaseModel):
    """Response model for GitHub deployment."""
    success: bool
    repo_url: str
    repo_name: str
    owner: str
    deployment_urls: DeploymentUrls
    files_uploaded: int
    message: str
    # True on the very first deploy to a repo (no previous ``render.yaml`` found),
    # False on every subsequent deploy. The frontend uses this to pick the right
    # "next action" button — create-blueprint vs. open-live-site.
    is_first_deploy: bool
    # Deployment flavor: ``webapp`` (Class+GUI) or ``chatbot`` (Agent-only).
    deployment_type: Literal["webapp", "chatbot"]


class DiagramExportResponse(ResponseModel):
    """Response for diagram export/conversion endpoints."""
    title: str
    model: dict[str, Any]
    diagramType: str
    exportedAt: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    version: str = "1.0.0"
    warnings: list[dict[str, Any]] | None = None


class ProjectExportResponse(ResponseModel):
    """Response for project export/conversion endpoints."""
    project: dict[str, Any]
    exportedAt: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    version: str = "1.0.0"
    # The project trace (trace file JSON) when the B-UML file has a TRACEABILITY section.
    trace: dict[str, Any] | None = None
    warnings: list[dict[str, Any]] | None = None


# The codes of ``ocl_checker.MODEL_CONTRACT_WARNING_CODES``.
ContractWarningCode = Literal[
    "mandatory_creation_cycle", "class_names_differ_in_case", "attribute_names_differ_in_case",
]
# Why a validation could not run to the end: a time-bounded check ran out of time, every
# check slot was taken, a checker is not installed, or the server hit an error of its own.
ValidationFailure = Literal["timeout", "busy", "unavailable", "internal_error"]


class ContractWarning(ResponseModel):
    """A warning the Spec-Driven Agent turns into a blocker that no code edit can repair."""
    code: ContractWarningCode
    # The same text as its entry in ``ValidationResponse.warnings``.
    message: str


class ValidationFinding(ResponseModel):
    """One message of a validation response, with the diagram elements it is about."""
    message: str
    # ``errors`` and ``invalid_constraints`` are errors, ``warnings`` warnings, ``valid_constraints`` info.
    severity: Literal["error", "warning", "info"]
    # Ids of nodes, edges or node rows (attributes, methods, ...) of the submitted diagram, most specific
    # first; empty when the check does not know the element or it is not on that diagram.
    elementIds: list[str]


class ValidationResponse(ResponseModel):
    """Response for validation endpoints."""
    isValid: bool
    errors: list[str] = []
    warnings: list[str] = []
    message: str = ""
    valid_constraints: list[str] = []
    invalid_constraints: list[str] = []
    ocl_message: str = ""
    missing_user_name_fields: list[str] = []
    # The ``warnings`` that make any generated CRUD app unusable, with a stable code.
    contract_warnings: list[ContractWarning] = []
    # Set when a check could not run to the end: the result is incomplete, so a client
    # must not read it as a full check nor repair the diagram on its account.
    failure: ValidationFailure | None = None
    # Every message of ``errors``, ``invalid_constraints``, ``warnings`` and ``valid_constraints``, in that order.
    findings: list[ValidationFinding] = []


class SemanticCheckEvent(BaseModel):
    """An event of the semantic check streams (``/semantic-consistency-check``, ``/generate-object-diagram``).
    The last one has ``done``; as in :class:`ValidationResponse`, ``isValid`` says whether an instance was
    found, and ``message`` what was searched and, when nothing was found, why."""
    done: bool = False
    message: str
    isValid: bool = False
    errors: list[str] = []
    warnings: list[str] = []
    # The instance found, as an object diagram (``/generate-object-diagram`` only)
    object_model: dict[str, Any] | None = None


class ApiInfoResponse(ResponseModel):
    """Response for the API root endpoint."""
    message: str
    version: str
    besser_version: str
    besser_build: str | None = None
    supported_generators: list[str]
    endpoints: dict[str, str]


class FeedbackResponse(ResponseModel):
    """Response for feedback submission."""
    status: Literal["success"]
    message: str


class SimulationSessionResponse(ResponseModel):
    """Response for creating a live agent simulation session."""
    sessionId: str
    eventList: list[str]


class SimulationValidationResponse(ResponseModel):
    """Response for validating that an agent can be simulated."""
    valid: bool
    agentCode: str
    eventList: list[str]
    errors: list[str]


class SimulationSessionFile(ResponseModel):
    """One file produced inside a simulation session's workspace."""
    path: str
    content: str


class SimulationSessionFilesResponse(ResponseModel):
    """Files and directories produced inside a simulation session's workspace."""
    files: list[SimulationSessionFile]
    directories: list[str] = Field(default_factory=list)


class SimulationSessionStopResponse(ResponseModel):
    """Response for stopping a simulation session."""
    ok: bool


class SimulationLimitsResponse(ResponseModel):
    """Resource limits and quota settings that apply to a simulation session."""
    memoryMb: int | None = None
    cpuCores: float | None = None
    diskMb: int | None = None
    sessionLifetimeSeconds: int | None = None
    editorQuotaEnabled: bool = False


class AppHostDeployResponse(ResponseModel):
    """A test-link deploy the app host accepted; the editor keeps ``name`` and ``key`` with the project."""
    name: str
    key: str
    url: str
    status: Literal["deploying"]
    lifetime_hours: int
    # What may not work behind the test link; the app is deployed anyway. Only a run's app has any.
    warnings: list[str] = Field(default_factory=list)


class AppHostStatusResponse(ResponseModel):
    """A test app's state on the app host; ``not_found`` once it expired or was removed."""
    name: str
    status: Literal["deploying", "ready", "failed", "not_found"]
    url: str | None = None
    # Unix times (seconds) of the app host's removal and of the deploy; set when ready.
    expires: int | None = None
    deployed_at: int | None = None
    # Why the deploy failed (the app host cuts it to 500 characters).
    error: str | None = None


# ---------------------------------------------------------------------------
# Knowledge Graph (KG) endpoints
#
# These pin the wire shape the editor already consumes, field for field, so
# the frontend contract is declared in one place and visible in /openapi.json.
# All fields are camelCase, like the rest of the API; the Python dataclasses
# behind them (e.g. ``ConsistencyIssue``) stay snake_case and are mapped
# explicitly in ``services/kg/payloads.py``.
# ---------------------------------------------------------------------------


# KGActionResponse and KGIssueResponse are also part of the KGResolutionInput
# request body, so they stay plain BaseModels (see ResponseModel).
class KGActionResponse(BaseModel):
    """A pre-filled action attached to a preflight issue."""
    key: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    label: str = ""


class KGIssueResponse(BaseModel):
    """One KG element with no clean 1-to-1 B-UML mapping."""
    id: str
    code: str
    description: str
    affectedNodeIds: list[str] = Field(default_factory=list)
    affectedEdgeIds: list[str] = Field(default_factory=list)
    recommendedAction: KGActionResponse | None = None
    skipAction: KGActionResponse | None = None


class KGPreflightReportResponse(ResponseModel):
    """Response of ``/kg/preflight``, ``/kg/llm-clean`` and
    ``/kg/classify-orphans``."""
    kgSignature: str
    diagramType: str
    issueCount: int
    issues: list[KGIssueResponse] = Field(default_factory=list)


class KGConsistencyIssueResponse(ResponseModel):
    """One OWL/SHACL finding."""
    id: str
    code: str
    # The severities of ``check_kg_consistency`` (its ``_SEVERITY_MAP``).
    severity: Literal["info", "warning", "violation"]
    message: str
    affectedNodeIds: list[str] = Field(default_factory=list)
    affectedEdgeIds: list[str] = Field(default_factory=list)
    constraintNodeId: str | None = None
    specKind: str | None = None
    pathIri: str | None = None
    constraintLabel: str | None = None


class KGSeverityCountsResponse(ResponseModel):
    """How many issues of each severity a consistency report holds."""
    info: int
    warning: int
    violation: int


class KGConsistencyReportResponse(ResponseModel):
    """Response of ``/kg/consistency``."""
    issues: list[KGConsistencyIssueResponse] = Field(default_factory=list)
    issueCount: int
    severityCounts: KGSeverityCountsResponse
    kgSignature: str
    # The ``inference`` of ``check_kg_consistency``.
    inferenceUsed: Literal["rdfs", "owlrl"]
    exportedAt: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    version: str = "1.0.0"


class KGConfigResponse(ResponseModel):
    """Response of ``GET /kg/config``: server-owned limits the KG editor must respect."""
    llmRequestTimeoutSeconds: int = Field(
        description="Overall server deadline, in seconds, for one KG LLM request.",
    )
    maxOrphanClassifyNodes: int = Field(
        description="Most node ids one /kg/classify-orphans request may carry.",
    )


class KGPendingOrphanClassification(ResponseModel):
    """Orphan nodes the user deferred to the per-node LLM classifier."""
    nodeIds: list[str]
    kgSignature: str


class KGRefinementResponse(ResponseModel):
    """Response of ``/kg/apply-refinement``: the cleaned KG plus its new signature."""
    title: str
    model: dict[str, Any]
    diagramType: str
    kgSignature: str
    pendingOrphanClassification: KGPendingOrphanClassification | None = None
    exportedAt: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    version: str = "1.0.0"


class GitHubFileContentResponse(ResponseModel):
    """Response of ``GET /github/file``: a repository file read with the user's GitHub sign-in."""
    path: str = Field(description="The file's path in the repository.")
    ref: str = Field(description="The branch, tag or commit the file was read at.")
    content: str = Field(description="The file's text.")
