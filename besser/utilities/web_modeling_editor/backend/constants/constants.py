from besser.BUML.metamodel.uml_component import AgentCategory, AgenticEdgeKind
from besser.BUML.metamodel.uml_component import Locality as ComponentLocality
from besser.BUML.metamodel.uml_deployment import NodeKind
from besser.llm import DEFAULT_OPENAI_MODEL
from besser.BUML.notations.kg_to_buml.consistency import DEFAULT_CONSISTENCY_TIMEOUT_SECONDS
from besser.generators.spring.spring_backend_generator import (
    DEFAULT_JAVA_VERSION as _SPRING_DEFAULT_JAVA_VERSION,
    DEFAULT_SPRING_APP_NAME as _SPRING_DEFAULT_APP_NAME,
    DEFAULT_SPRING_BOOT_VERSION as _SPRING_DEFAULT_BOOT_VERSION,
    DEFAULT_SPRING_PACKAGE_NAME as _SPRING_DEFAULT_PACKAGE_NAME,
)

# API Configuration
API_VERSION = "1.0.0"

# Temp directory prefixes
TEMP_DIR_PREFIX = "besser_"
AGENT_TEMP_DIR_PREFIX = "besser_agent_"
SMART_PUSH_TEMP_DIR_PREFIX = "besser_smart_push_"
CSV_TEMP_DIR_PREFIX = "besser_csv_"
LLM_TEMP_DIR_PREFIX = "besser_llm_"
USER_PROFILE_TEMP_DIR_PREFIX = "besser_user_profile_"
# Every prefix above; services/cleanup.py removes stale temp dirs that match one.
TEMP_DIR_PREFIXES = (
    TEMP_DIR_PREFIX,
    AGENT_TEMP_DIR_PREFIX,
    SMART_PUSH_TEMP_DIR_PREFIX,
    CSV_TEMP_DIR_PREFIX,
    LLM_TEMP_DIR_PREFIX,
    USER_PROFILE_TEMP_DIR_PREFIX,
)

# Upload size ceilings and accepted extensions, per upload kind (see
# ``services/utils/upload_validation.py``).
MAX_CSV_SIZE = 5 * 1024 * 1024       # 5 MB
MAX_IMAGE_SIZE = 10 * 1024 * 1024    # 10 MB
MAX_BUML_SIZE = 2 * 1024 * 1024      # 2 MB
# OWL/RDF ontology (``/kg/import-owl``).
MAX_OWL_SIZE = 5 * 1024 * 1024       # 5 MB
# Raw knowledge graph sent whole to the LLM (``/get-json-model-from-kg``).
MAX_KG_SIZE = 2 * 1024 * 1024        # 2 MB

ALLOWED_SPREADSHEET_EXTENSIONS = frozenset({".csv", ".xlsx"})
ALLOWED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg"})
ALLOWED_BUML_EXTENSIONS = frozenset({".py"})
ALLOWED_KG_EXTENSIONS = frozenset({".ttl", ".rdf", ".json"})
# Every RDF serialisation the OWL importer reads; the content of each is
# checked by ``validate_file_content``.
ALLOWED_OWL_EXTENSIONS = frozenset({".owl", ".ttl", ".rdf", ".xml", ".nt", ".n3"})
# The subset of the above that rdflib parses as RDF/XML (``guess_format`` ->
# ``"xml"``), i.e. the uploads that go through an XML parser.
RDF_XML_EXTENSIONS = frozenset({".owl", ".rdf", ".xml"})

# ---------------------------------------------------------------------
# Knowledge Graph (KG) endpoints
# ---------------------------------------------------------------------
# Model the Refine-KG LLM endpoints use when the request names none. The
# frontend never sends one, so in production this *is* the model. It follows
# the shared OpenAI default rather than restating it.
DEFAULT_KG_LLM_MODEL = DEFAULT_OPENAI_MODEL

# Seconds one consistency check (``/kg/consistency``, and the KG branch of
# ``/validate-diagram``) may spend before its pyshacl child process is killed
# (a user-authored sh:pattern can backtrack forever). The library's default.
KG_CONSISTENCY_TIMEOUT_SECONDS = DEFAULT_CONSISTENCY_TIMEOUT_SECONDS

# Consistency checks allowed to run at once in this process. Each one is a
# Python child process holding pyshacl + owlrl and up to the timeout above of
# CPU; a request beyond the cap is refused (HTTP 429), not queued.
KG_CONSISTENCY_MAX_CONCURRENT = 4

# Overall server deadline, in seconds, for one KG LLM request
# (``/kg/llm-clean``, ``/kg/classify-orphans``, ``/get-json-model-from-kg``),
# however many model calls it makes. Each call is given what is left of it as its
# own timeout. Published to the editor by ``GET /kg/config``.
KG_LLM_REQUEST_TIMEOUT_SECONDS = 120

# Largest number of orphan nodes one ``/kg/classify-orphans`` call may
# carry. The classifier sends one model call per ``MAX_ORPHAN_BATCH`` (40) nodes,
# sequentially, so this is two calls: what fits in the request deadline above
# with room to spare. The editor splits longer lists into several requests
# (it reads this value from ``GET /kg/config``).
MAX_ORPHAN_CLASSIFY_NODES = 80

# Deploy-time configuration (the BESSER_LLM_* caps and flags, SDMX limits,
# agent simulation) is in ``backend/settings.py``.

# Output defaults
OUTPUT_DIR_NAME = "output"
AGENT_MODEL_FILENAME = "agent_model.py"
AGENT_OUTPUT_FILENAME = "agent_output.zip"

# Generator defaults
# Not "standard": SQLGenerator passes this straight through as
# SQLAlchemyGenerator's `dbms`, so every /generate-output for `sql` without an
# explicit config.dialect raised "Invalid DBMS".
DEFAULT_SQL_DIALECT = "sqlite"
DEFAULT_DBMS = "sqlite"
DEFAULT_JSONSCHEMA_MODE = "regular"
DEFAULT_QISKIT_BACKEND = "aer_simulator"
DEFAULT_QISKIT_SHOTS = 1024
DEFAULT_DJANGO_PROJECT_NAME = "myproject"
DEFAULT_DJANGO_APP_NAME = "myapp"
DEFAULT_SUPABASE_USER_ROOT = "User"
# Owned by the generator (generators must not depend on the web backend), and
# re-exported here so the API layer has a single place to read them from.
DEFAULT_SPRING_BOOT_VERSION = _SPRING_DEFAULT_BOOT_VERSION
DEFAULT_JAVA_VERSION = _SPRING_DEFAULT_JAVA_VERSION
DEFAULT_SPRING_APP_NAME = _SPRING_DEFAULT_APP_NAME
DEFAULT_SPRING_PACKAGE_NAME = _SPRING_DEFAULT_PACKAGE_NAME
# Only the web editor wraps the generated sources in a named project folder.
DEFAULT_SPRING_PROJECT_NAME = "springproject"

# CORS defaults
DEFAULT_CORS_ORIGINS = [
    "https://editor.besser-pearl.org",
    "http://localhost:5173",
    "http://localhost:3000",
    "http://localhost:8080",
    # Browsers treat 127.0.0.1 as a different origin from localhost.
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:8080",
]

VALID_PRIMITIVE_TYPES = {
    "str": "str",
    "string": "str",
    "int": "int",
    "integer": "int",
    "float": "float",
    "double": "float",
    "bool": "bool",
    "boolean": "bool",
    "date": "date",
    "datetime": "datetime",
    "time": "time",
    "timedelta": "timedelta",
    "any": "any"
}

VISIBILITY_MAP = {
    "+": "public",
    "-": "private",
    "#": "protected",
    "~": "package"
}

RELATIONSHIP_TYPES = {
    "bidirectional": "ClassBidirectional",
    "unidirectional": "ClassUnidirectional",
    "composition": "ClassComposition",
    "aggregation": "ClassAggregation",
    "inheritance": "ClassInheritance"
}

# ---------------------------------------------------------------------------
# BPMN — WME ↔ B-UML BPMN metamodel constants
# Single source of truth for the BPMN converter pair (json_to_buml /
# buml_to_json). Diagram-type discriminator: "BPMNDiagram" (uniform with
# "ClassDiagram", "StateMachineDiagram", …) — the value of
# ``UMLDiagramType.BPMN`` in ``packages/library/lib/types/DiagramType.ts``.
# ---------------------------------------------------------------------------
BPMN_DIAGRAM_TYPE = "BPMNDiagram"
# Both spellings accepted on read: "BPMN" was the canonical v4 value for a while
# (and is the project-envelope key, ``project.diagrams.BPMN``).
BPMN_DIAGRAM_TYPES = ("BPMNDiagram", "BPMN")
# Key of the BPMN bucket in the project envelope (``project.diagrams.BPMN``,
# ``SupportedDiagramType`` in the webapp) — NOT the model ``type`` above.
BPMN_PROJECT_DIAGRAM_KEY = "BPMN"

# UML Deployment diagram type (the Docker Compose generator's input).
DEPLOYMENT_DIAGRAM_TYPE = "DeploymentDiagram"

# v4 required-interface edge types per diagram. The socket variants differ only
# in how much of the socket is drawn; all read as InterfaceRequired, and the
# converters keep the drawn variant in the relationship layout.
COMPONENT_REQUIRED_INTERFACE_EDGE_TYPES = frozenset({
    "ComponentRequiredInterface",
    "ComponentRequiredQuarterInterface",
    "ComponentRequiredThreeQuarterInterface",
})
DEPLOYMENT_REQUIRED_INTERFACE_EDGE_TYPES = frozenset({
    "DeploymentRequiredInterface",
    "DeploymentRequiredQuarterInterface",
    "DeploymentRequiredThreeQuarterInterface",
})

# Knowledge Graph diagram type (the KG editor's model, see ``routers/kg_router.py``).
KG_DIAGRAM_TYPE = "KnowledgeGraphDiagram"

# ---------------------------------------------------------------------------
# UML Component / Deployment stereotype tokens
# Lower-cased stereotype tokens the converters map to typed metamodel slots;
# every other token is kept verbatim in the element's free-form `stereotypes`.
# ---------------------------------------------------------------------------

# Stereotype tokens that promote a bare Component to a subclass. `llm`/`db`/`rag`
# are Tool subclasses -- see uml_component/agentic.py.
COMPONENT_SUBTYPE_TOKENS = {
    "skill": "Skill",
    "tool": "Tool",
    "llm": "LLM",
    "db": "Database",
    "rag": "RAG",
}

# Locality tokens (shared Component/Deployment side).
LOCALITY_TOKENS = frozenset(locality.value for locality in ComponentLocality)

# AgentCategory tokens (Component side), including agents with unspecified roles.
AGENT_CATEGORY_TOKENS = frozenset(category.value for category in AgentCategory)

# AgenticEdgeKind tokens (Component side, on ComponentDependency edges).
AGENTIC_EDGE_KIND_TOKENS = frozenset(kind.value for kind in AgenticEdgeKind)

# NodeKind tokens (Deployment side) -> NodeKind. GENERIC is the default kind and
# has no token of its own: a literal «node» stereotype is kept as free text.
NODE_KIND_TOKENS = {
    kind.value.lower(): kind for kind in NodeKind if kind is not NodeKind.GENERIC
}


# ---------------------------------------------------------------------------
# Agent simulator (live agent testing, /besser_api/simulation/*)
# ---------------------------------------------------------------------------
# Header carrying the secret shared with the simulator (AGENT_SIMULATOR_API_TOKEN).
AGENT_SIMULATOR_TOKEN_HEADER = "X-Agent-Simulator-Token"

# The simulator kills sessions after this long by default; the backend's
# session-ownership map forgets them after the same delay.
DEFAULT_AGENT_SIMULATOR_SESSION_LIFETIME_SECONDS = 900

# Fallback config.yaml when the BAF generator does not emit one.
AGENT_SIMULATOR_FALLBACK_WS_PORT = 7700

# Timeouts (seconds) for calls to the simulator service.
AGENT_SIMULATOR_CREATE_TIMEOUT_SECONDS = 30
AGENT_SIMULATOR_FILES_TIMEOUT_SECONDS = 10
AGENT_SIMULATOR_DELETE_TIMEOUT_SECONDS = 5
AGENT_SIMULATOR_WS_OPEN_TIMEOUT_SECONDS = 15

# Frontend -> backend WebSocket: the first frame must be
# {"type": "auth", "githubSession": "..."} within this many seconds.
AGENT_SIMULATOR_WS_AUTH_TIMEOUT_SECONDS = 10

# ---------------------------------------------------------------------------
# Test links on the app host (/besser_api/app-host/*)
# ---------------------------------------------------------------------------
# Header carrying an app's key; a header keeps it out of URLs and access logs.
APP_HOST_KEY_HEADER = "X-App-Key"

# Deploys per client address per hour: each one generates an app and holds the
# app host's single build slot for about a minute.
APP_HOST_DEPLOYS_PER_HOUR = 10
# Client addresses the deploy limiter tracks at once (bounds its memory).
APP_HOST_RATE_LIMIT_MAX_KEYS = 10000

# Timeouts (seconds) for calls to the app host. An upload is about 1 MB and
# answered at once; the build runs after the answer.
APP_HOST_UPLOAD_TIMEOUT_SECONDS = 60
APP_HOST_TIMEOUT_SECONDS = 10

# The app host's own limits on an upload (host/runner.py in the app host repository),
# checked here first so a run it would refuse is neither copied nor packed.
APP_HOST_MAX_UPLOAD_BYTES = 20 * 1024 * 1024
APP_HOST_MAX_UNPACKED_BYTES = 60 * 1024 * 1024
APP_HOST_MAX_FILES = 5000  # files and folders: the app host counts both

# Largest request body the backend accepts (RequestSizeLimitMiddleware); an endpoint's own
# upload cap cannot be above it.
MAX_REQUEST_SIZE = 50 * 1024 * 1024  # 50MB

# WebSocket close codes sent to the frontend.
WS_CLOSE_BAD_REQUEST = 4400
WS_CLOSE_UNAUTHORIZED = 4401
WS_CLOSE_NOT_FOUND = 4404
WS_CLOSE_RATE_LIMITED = 4429

# Traceability
# Version of the trace file format (the `trace` of a project export); bump it with a
# migration in the frontend's trace store when the shape changes, and in
# `json_to_buml/trace_processor.py`, which reads every version listed in its migrations.
TRACE_SCHEMA_VERSION = 6  # 6: code revisions; 5: requirement artifacts; 4: operations read and write artifacts
# A generated file up to this size is kept in the trace so the trace view can
# show its lines; above it only its hash is. The editor keeps traces in IndexedDB, with the
# newest 5 runs per generator, so a run stores at most this much per file.
TRACE_MAX_STORED_CONTENT_BYTES = 1_000_000
# The file contents one run's trace keeps in all, traced generation or Spec-Driven run: the trace
# ships next to the run's ZIP (a Spec-Driven `done` event, kept by the durable run store) and the
# editor keeps it in IndexedDB; the files after it keep only their hash.
TRACE_MAX_TOTAL_CONTENT_BYTES = 4_000_000
# Most actors, tools, artifacts, operations or trace links a trace read from JSON may hold, each:
# what a request (MAX_REQUEST_SIZE) holds of a real trace, about 200 bytes per element. A trace
# past it is refused with a 400 before anything is built.
TRACE_MAX_ELEMENTS = 250_000
# Response header of a download that was changed to stay usable (a B-UML project export whose
# trace was left out): its value says what and why. Exposed to the browser (backend.py CORS).
EXPORT_WARNING_HEADER = "X-BESSER-Warning"
# First words of the comment a B-UML project file starts with when its trace was left out
# (the file with it would be over MAX_BUML_SIZE); its import reports it.
TRACE_LEFT_OUT_NOTE = "# BESSER: trace left out:"
# Longest actor name accepted on a traced generation (the project owner field).
TRACE_MAX_ACTOR_NAME_LENGTH = 200
# Actor recorded when the project has no owner.
TRACE_ANONYMOUS_ACTOR = "anonymous"
