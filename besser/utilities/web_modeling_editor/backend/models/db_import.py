"""Request and response of the database import (``POST /reverse/db-to-domain-model``).

``source`` is a ``SecretStr``: a connection URL carries a password, so Pydantic never renders it.
"""

from typing import Any, Dict, Literal, Optional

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
