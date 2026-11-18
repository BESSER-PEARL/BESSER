"""
Middleware package for the BESSER web modeling editor backend.

Provides observability middleware including structured request logging
and performance timing, and the desktop sidecar's local-token check.
"""

from besser.utilities.web_modeling_editor.backend.middleware.local_token import (
    LOCAL_TOKEN_HEADER,
    LocalTokenMiddleware,
)
from besser.utilities.web_modeling_editor.backend.middleware.request_logging import (
    setup_middleware,
)

__all__ = ["LOCAL_TOKEN_HEADER", "LocalTokenMiddleware", "setup_middleware"]
