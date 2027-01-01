"""Standardized API response models."""
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import NotRequired, TypedDict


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
    # The outcome of the push, as ``SaveProjectResponse`` reports a save. On a
    # ``conflict`` the deploy is on ``conflict_branch`` and ``success`` is False.
    status: CommitStatus
    branch: str
    conflict_branch: Optional[str]
    commit_sha: str
    # The commit holding exactly this deploy: the base of the next one, sent in
    # ``deploy_config.deploy_commit_shas``. Differs from ``commit_sha`` after a merge.
    own_commit_sha: str
    warnings: List[str]
    # On a ``conflict``: what the repository's model has and the deployed one does not,
    # when nothing says the user removed it. Merging the deploy's branch removes it.
    missing_elements: List[str]


class DiagramExportResponse(ResponseModel):
    """Response for diagram export/conversion endpoints."""
    title: str
    model: Dict[str, Any]
    diagramType: str
    exportedAt: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    version: str = "1.0.0"
    warnings: Optional[List[Dict[str, Any]]] = None


class ProjectExportResponse(ResponseModel):
    """Response for project export/conversion endpoints."""
    project: Dict[str, Any]
    exportedAt: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    version: str = "1.0.0"
    # The project trace (trace file JSON) when the B-UML file has a TRACEABILITY section.
    trace: Optional[Dict[str, Any]] = None
    warnings: Optional[List[Dict[str, Any]]] = None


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
    elementIds: List[str]


class ValidationResponse(ResponseModel):
    """Response for validation endpoints."""
    isValid: bool
    errors: List[str] = []
    warnings: List[str] = []
    message: str = ""
    valid_constraints: List[str] = []
    invalid_constraints: List[str] = []
    ocl_message: str = ""
    missing_user_name_fields: List[str] = []
    # The ``warnings`` that make any generated CRUD app unusable, with a stable code.
    contract_warnings: List[ContractWarning] = []
    # Set when a check could not run to the end: the result is incomplete, so a client
    # must not read it as a full check nor repair the diagram on its account.
    failure: Optional[ValidationFailure] = None
    # Every message of ``errors``, ``invalid_constraints``, ``warnings`` and ``valid_constraints``, in that order.
    findings: List[ValidationFinding] = []


class SemanticCheckEvent(BaseModel):
    """An event of the semantic check streams (``/semantic-consistency-check``, ``/generate-object-diagram``).
    The last one has ``done``; as in :class:`ValidationResponse`, ``isValid`` says whether an instance was
    found, and ``message`` what was searched and, when nothing was found, why."""
    done: bool = False
    message: str
    isValid: bool = False
    errors: List[str] = []
    warnings: List[str] = []
    # The instance found, as an object diagram (``/generate-object-diagram`` only)
    object_model: Optional[Dict[str, Any]] = None


class OptionChoice(ResponseModel):
    """One allowed value of a generator option."""
    value: str
    label: str


class GeneratorOptionInfo(ResponseModel):
    """One option of a generator, as ``besser/generators/registry.py`` declares it."""
    name: str  # its key in the ``config`` of a generation request
    label: str
    description: str
    type: Literal["boolean", "integer", "string", "array"]
    choices: List[OptionChoice]  # the allowed values (of an array: of its items); empty = any
    suggestions: List[str]  # values to propose for a text that can be any other one
    # ``list[str | int]``, not ``List[Union[...]]``: typing caches the latter without regard to the order of
    # the union, so the OpenAPI schema would depend on what was imported before.
    default: Union[bool, int, str, list[str | int], None]
    names: Optional[Literal["class"]]  # "class": the value is the name of a class of the model
    optional: bool  # an empty value switches the option off
    needs: Optional[str]  # what the model must hold for the option to have an effect
    alone: List[str]  # those of the choices that stand by themselves: with one, no other can be chosen
    more: bool  # rarely needed: the dialog folds it under the others


class GeneratorOptions(ResponseModel):
    """A generator and what can be chosen for it."""
    id: str
    label: str
    options: List[GeneratorOptionInfo]


class GeneratorOptionsResponse(ResponseModel):
    """Response model of ``GET /generators``."""
    generators: List[GeneratorOptions]


class ApiInfoResponse(ResponseModel):
    """Response for the API root endpoint."""
    message: str
    version: str
    besser_version: str
    besser_build: Optional[str] = None
    supported_generators: List[str]
    endpoints: Dict[str, str]


class FeedbackResponse(ResponseModel):
    """Response for feedback submission."""
    status: Literal["success"]
    message: str


class SimulationSessionResponse(ResponseModel):
    """Response for creating a live agent simulation session."""
    sessionId: str
    eventList: List[str]


class SimulationValidationResponse(ResponseModel):
    """Response for validating that an agent can be simulated."""
    valid: bool
    agentCode: str
    eventList: List[str]
    errors: List[str]


class SimulationSessionFile(ResponseModel):
    """One file produced inside a simulation session's workspace."""
    path: str
    content: str


class SimulationSessionFilesResponse(ResponseModel):
    """Files and directories produced inside a simulation session's workspace."""
    files: List[SimulationSessionFile]
    directories: List[str] = Field(default_factory=list)


class SimulationSessionStopResponse(ResponseModel):
    """Response for stopping a simulation session."""
    ok: bool


class SimulationLimitsResponse(ResponseModel):
    """Resource limits and quota settings that apply to a simulation session."""
    memoryMb: Optional[int] = None
    cpuCores: Optional[float] = None
    diskMb: Optional[int] = None
    sessionLifetimeSeconds: Optional[int] = None
    editorQuotaEnabled: bool = False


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
    parameters: Dict[str, Any] = Field(default_factory=dict)
    label: str = ""


class KGIssueResponse(BaseModel):
    """One KG element with no clean 1-to-1 B-UML mapping."""
    id: str
    code: str
    description: str
    affectedNodeIds: List[str] = Field(default_factory=list)
    affectedEdgeIds: List[str] = Field(default_factory=list)
    recommendedAction: Optional[KGActionResponse] = None
    skipAction: Optional[KGActionResponse] = None


class KGPreflightReportResponse(ResponseModel):
    """Response of ``/kg/preflight``, ``/kg/llm-clean`` and
    ``/kg/classify-orphans``."""
    kgSignature: str
    diagramType: str
    issueCount: int
    issues: List[KGIssueResponse] = Field(default_factory=list)


class KGConsistencyIssueResponse(ResponseModel):
    """One OWL/SHACL finding."""
    id: str
    code: str
    # The severities of ``check_kg_consistency`` (its ``_SEVERITY_MAP``).
    severity: Literal["info", "warning", "violation"]
    message: str
    affectedNodeIds: List[str] = Field(default_factory=list)
    affectedEdgeIds: List[str] = Field(default_factory=list)
    constraintNodeId: Optional[str] = None
    specKind: Optional[str] = None
    pathIri: Optional[str] = None
    constraintLabel: Optional[str] = None


class KGSeverityCountsResponse(ResponseModel):
    """How many issues of each severity a consistency report holds."""
    info: int
    warning: int
    violation: int


class KGConsistencyReportResponse(ResponseModel):
    """Response of ``/kg/consistency``."""
    issues: List[KGConsistencyIssueResponse] = Field(default_factory=list)
    issueCount: int
    severityCounts: KGSeverityCountsResponse
    kgSignature: str
    # The ``inference`` of ``check_kg_consistency``.
    inferenceUsed: Literal["rdfs", "owlrl"]
    exportedAt: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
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
    nodeIds: List[str]
    kgSignature: str


class KGRefinementResponse(ResponseModel):
    """Response of ``/kg/apply-refinement``: the cleaned KG plus its new signature."""
    title: str
    model: Dict[str, Any]
    diagramType: str
    kgSignature: str
    pendingOrphanClassification: Optional[KGPendingOrphanClassification] = None
    exportedAt: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    version: str = "1.0.0"


class GitHubFileContentResponse(ResponseModel):
    """Response of ``GET /github/file``: a repository file read with the user's GitHub sign-in."""
    path: str = Field(description="The file's path in the repository.")
    ref: str = Field(description="The branch, tag or commit the file was read at.")
    content: str = Field(description="The file's text.")
