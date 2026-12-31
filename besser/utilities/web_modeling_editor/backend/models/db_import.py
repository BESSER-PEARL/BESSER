"""Request and response of the database import (``POST /reverse/db-to-domain-model``), of the re-sync
(``POST /reverse/resync``) and of the application view (``POST /reverse/application-view``).

``source`` is a ``SecretStr``: a connection URL carries a password, so Pydantic never renders it.
"""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, SecretStr

from besser.utilities.web_modeling_editor.backend.models.responses import DiagramExportResponse

MAX_GENERATORS = 40
MAX_EXTERNAL = 20
MAX_SKIPPED_CONSTRUCTS = 100_000  # a bound on the count of views, triggers or procedures a request may state
# The entities a part of the application covers before it splits by foreign-key cluster (``components.SPLIT_THRESHOLD``).
DEFAULT_CLUSTER_SPLIT = 8
ComponentDetail = Literal["overview", "expanded"]


class DbImportRequest(BaseModel):
    """Import a class diagram from the schema of a database or of a ``.sql`` dump."""
    kind: Literal["live", "ddl"] = Field(
        description="live: connect to a database (source is its URL); ddl: read a .sql dump (source is its text)")
    source: SecretStr = Field(..., description="A database URL such as mysql+pymysql://user:pw@host/db, or the SQL text")
    dialect: Literal["mysql", "sqlite", "postgresql"] = Field("mysql", description="Dialect of a dump (kind=ddl)")
    name: str = Field("dump.sql", max_length=200, description="Name of the dump, kept in the trace (kind=ddl)")
    modelName: Optional[str] = Field(None, max_length=100)
    generators: List[str] = Field(
        default_factory=list, max_length=MAX_GENERATORS,
        description="Ids of the generators the user means to run; the pipeline diagram plans an output for each")
    componentDetail: ComponentDetail = Field(
        "overview", description="overview: deployable units and one level of parts; expanded: big parts and the "
                                "database split by foreign-key cluster")
    clusterSplit: int = Field(
        DEFAULT_CLUSTER_SPLIT, ge=2, le=1000, description="A part covering more entities than this splits by "
                                                          "foreign-key cluster when the diagram is expanded")


class DbImportResponse(DiagramExportResponse):
    """The recovered class diagram, its deviations (``warnings``) and the trace of the recovery."""
    trace: Dict[str, Any] = Field(
        description="Trace file (the frontend's TraceFile): one ModelExtraction from the database items to the "
                    "recovered elements. A fragment: the editor merges it into the project's trace.")
    pipelineDiagram: Optional[Dict[str, Any]] = Field(
        None, description="View A, how BESSER processes the source: source, importer, class model and the generators "
                          "of the SQL path, each with its status (compatible / requires update / untested / "
                          "not reached / includes others), and a planned output for each generator in ``generators``. "
                          "Absent from a re-sync of a source that was already read.")
    componentDiagram: Optional[Dict[str, Any]] = Field(
        None, description="View B, the application: at import the database alone (``imported``). Ids follow the "
                          "elements, so a re-sync matches them. It grows through ``/reverse/application-view``.")


class DbResyncRequest(DbImportRequest):
    """Read the source again and merge what changed into the model the user has been editing."""
    base: Dict[str, Any] = Field(..., description="The class diagram model (``model`` of the response) as the last "
                                                  "import or re-sync left it")
    ours: Dict[str, Any] = Field(..., description="The class diagram model as it is now in the editor")


class DbRecoveryResyncRequest(BaseModel):
    """Merge a recovery that was already read (a repository's ``.sql`` file, read when the repo was imported) into the
    model the user has been editing: a re-sync that needs no source text."""
    base: Dict[str, Any] = Field(..., description="The class diagram model as the last import or re-sync left it")
    ours: Dict[str, Any] = Field(..., description="The class diagram model as it is now in the editor")
    theirs: Dict[str, Any] = Field(..., description="The class diagram model recovered from the source just now")
    warnings: List[Dict[str, Any]] = Field(default_factory=list, description="The features not covered yet of that read")
    trace: Dict[str, Any] = Field(default_factory=dict, description="The trace file of that read")
    modelName: Optional[str] = Field(None, max_length=100)


class ResyncConflict(BaseModel):
    """An element both the source and the user changed differently; the user's version is kept."""
    elementId: str
    name: Optional[str] = None


class ResyncChange(BaseModel):
    """One change of the source since the last import, by element id."""
    kind: str
    elementId: str
    name: str
    ownerId: Optional[str] = None
    detail: str = ""


class DbResyncResponse(DbImportResponse):
    """The merged class diagram, what changed in the source, and what needs a decision."""
    changes: List[ResyncChange] = Field(..., description="What changed in the source since the last import")
    conflicts: List[ResyncConflict] = Field(..., description="Elements changed on both sides; the user's is kept")
    unchanged: bool = Field(description="The source gave the same model as at the last import")
    origins: Dict[str, str] = Field(..., description="Per element id: ``source`` (as the last import made it) or "
                                                     "``manual`` (added or edited in the editor since)")
    recovery: Dict[str, Any] = Field(..., description="The source as just read: what the next re-sync takes as ``base``")
    migration: str = Field("", description="SQLite statements that bring a database generated from the last import's "
                                           "diagram to the merged one (comments for what needs a table rebuild)")


class ApplicationViewRequest(BaseModel):
    """View B after generation: the parts each generator that ran added to the application."""
    diagram: Dict[str, Any] = Field(..., description="The class diagram the generators ran on")
    title: str = Field("Model", max_length=100)
    dialect: Literal["mysql", "sqlite", "postgresql"] = Field("mysql", description="Dialect of the imported database")
    vendorFeatures: List[str] = Field(default_factory=list, max_length=20,
                                      description="Features of the imported schema (the importer's engine interface)")
    source: Literal["sql_file", "live_db"] = Field("sql_file", description="What the database was imported from")
    lostFeatures: List[str] = Field(default_factory=list, max_length=20,
                                    description="Features read from the source and dropped on the way (``DEFAULT x5``), "
                                                "from the import's pipeline diagram")
    transformedFeatures: List[str] = Field(default_factory=list, max_length=20,
                                           description="Features read and changed on the way (``TYPE x5``)")
    views: int = Field(0, ge=0, le=MAX_SKIPPED_CONSTRUCTS, description="Views of the source (a class model cannot say)")
    triggers: int = Field(0, ge=0, le=MAX_SKIPPED_CONSTRUCTS, description="Triggers of the source")
    procedures: int = Field(0, ge=0, le=MAX_SKIPPED_CONSTRUCTS, description="Procedures of the source")
    generated: List[str] = Field(..., max_length=MAX_GENERATORS, description="Ids of the generators that ran, oldest first: the newest writes a part")
    external: List[str] = Field(default_factory=list, max_length=MAX_EXTERNAL,
                                description="Names of external consumers of the REST API, declared by the user")
    pipelineDiagram: Optional[Dict[str, Any]] = Field(
        None, description="View A as the import returned it; its planned outputs are compared with what ran")
    componentDetail: ComponentDetail = "overview"
    clusterSplit: int = Field(DEFAULT_CLUSTER_SPLIT, ge=2, le=1000)


class PlannedVsActualResult(BaseModel):
    """The generators View A planned against those View B holds, by generator class."""
    planned: List[str]
    actual: List[str]
    missing: List[str] = Field(description="Planned and not in the application")
    extra: List[str] = Field(description="In the application and not planned")
    ok: bool


class ApplicationViewResponse(BaseModel):
    """View B and, when View A was sent, the comparison."""
    componentDiagram: Dict[str, Any]
    comparison: Optional[PlannedVsActualResult] = None
