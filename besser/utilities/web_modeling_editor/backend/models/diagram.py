from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, model_validator


class DjangoConfig(BaseModel):
    project_name: str
    app_name: str
    containerization: bool = False

class SQLConfig(BaseModel):
    dialect: Literal["sqlite", "postgresql", "mysql", "mssql", "mariadb"] = "sqlite"

class SQLAlchemyConfig(BaseModel):
    dbms: Literal["sqlite", "postgresql", "mysql", "mssql", "mariadb"] = "sqlite"


class DiagramInput(BaseModel):
    id: str | None = None
    title: str
    model: dict[str, Any]
    lastUpdate: datetime | None = None
    generator: str | None = None
    config: dict | None = None
    configYaml: str | None = None
    referenceDiagramData: dict[str, Any] | None = None
    references: dict[str, str] | None = None  # Per-diagram cross-references by ID (e.g. {"ClassDiagram": "uuid-..."})

    @model_validator(mode="after")
    def reject_legacy_v3_model(self) -> "DiagramInput":
        """Reject a UML model saved in the legacy v3 editor format.

        Raises ``LegacyDiagramFormatError`` (a ``ConversionError``) rather
        than ``ValueError`` on purpose: pydantic lets non-``ValueError``
        exceptions propagate, so the app-level ``ConversionError`` handler
        answers HTTP 400 with this message instead of a generic 422. It also
        fires for diagrams nested in a ``ProjectInput``.
        """
        # Lazy import: importing the services package at module load would
        # cycle back here (services.deployment -> routers -> models).
        from besser.utilities.web_modeling_editor.backend.services.validators.legacy_format import (
            ensure_diagram_not_legacy,
        )
        ensure_diagram_not_legacy(self.model, title=self.title, reference=self.referenceDiagramData)
        return self


class FeedbackSubmission(BaseModel):
    """Model for user feedback submissions."""
    satisfaction: Literal["happy", "neutral", "sad"]
    category: str = ""
    feedback: str
    email: str | None = None
    timestamp: str
    user_agent: str
