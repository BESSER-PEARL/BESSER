"""Request and response of the database import (``POST /reverse/db-to-domain-model``) and of the re-sync
(``POST /reverse/resync``).

``source`` is a ``SecretStr``: a connection URL carries a password, so Pydantic never renders it.
"""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, SecretStr

from besser.utilities.web_modeling_editor.backend.models.responses import DiagramExportResponse


class DbImportRequest(BaseModel):
    """Import a class diagram from the schema of a database or of a ``.sql`` dump."""
    kind: Literal["live", "ddl"] = Field(
        description="live: connect to a database (source is its URL); ddl: read a .sql dump (source is its text)")
    source: SecretStr = Field(..., description="A database URL such as mysql+pymysql://user:pw@host/db, or the SQL text")
    dialect: Literal["mysql", "sqlite", "postgresql"] = Field("mysql", description="Dialect of a dump (kind=ddl)")
    name: str = Field("dump.sql", max_length=200, description="Name of the dump, kept in the trace (kind=ddl)")
    modelName: Optional[str] = Field(None, max_length=100)


class DbImportResponse(DiagramExportResponse):
    """The recovered class diagram, its deviations (``warnings``) and the trace of the recovery."""
    trace: Dict[str, Any] = Field(
        description="Trace file (the frontend's TraceFile): one ModelExtraction from the database items to the "
                    "recovered elements. A fragment: the editor merges it into the project's trace.")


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
