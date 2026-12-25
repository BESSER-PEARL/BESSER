"""Custom exception hierarchy for BESSER web modeling editor."""


class BesserError(Exception):
    """Base exception for all BESSER errors."""
    pass


class ConversionError(BesserError):
    """Raised when diagram conversion fails.

    ``element_ids`` are the editor ids of the diagram elements the error is about, most specific first.
    ``issues`` holds the problems of an error with several, a line of the message each (``ValidationIssue``,
    with ids of its own); it is empty for an error with one.
    """

    issues: tuple = ()

    def __init__(self, message: str = "", element_ids=()):
        super().__init__(message)
        self.element_ids = tuple(element_ids)

    @classmethod
    def of(cls, issues) -> "ConversionError":
        """One error for all ``issues``."""
        error = cls("\n".join(issues), element_ids=issues[0].element_ids)
        error.issues = tuple(issues)
        return error


class ValidationError(BesserError):
    """Raised when diagram validation fails."""
    pass


class GovernanceDslValidationError(ValidationError):
    """Raised when a gateway's Governance DSL is syntactically or semantically invalid."""
    pass


class UpstreamError(BesserError):
    """Raised when an external service the backend calls on the user's behalf fails.

    ``status_code`` is the HTTP status the endpoint answers with: 401 (it does not know the
    user), 404 (the resource does not exist there), 413 (its answer is too large),
    422 (it would publish what cannot be kept there), 500 (it
    accepted the request but did not carry it out), 502 (it failed), 503 (this server is busy)
    or 504 (it took too long).
    """

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


class GenerationError(BesserError):
    """Raised when code generation fails."""
    pass


class ConfigurationError(BesserError):
    """Raised when configuration is invalid."""
    pass


class CodeValidationError(ValidationError):
    """Raised when a CustomCodeAction fails structural or semantic validation.

    Subclasses :class:`ValidationError` so ``@handle_endpoint_errors`` and the
    app-level exception handlers map it to HTTP 400 with its message, like any
    other user-input validation failure.
    """
    pass


class LegacyDiagramFormatError(ConversionError):
    """Raised when a UML diagram arrives in the legacy v3 editor format.

    The converters read only the v4 ``{nodes, edges}`` shape; a v3
    ``{elements, relationships}`` payload would otherwise convert to an empty
    model. Subclasses :class:`ConversionError`, so it maps to HTTP 400.
    """
    pass
