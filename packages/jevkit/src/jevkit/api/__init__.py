"""Local REST API (SPECS.md §22).

Served by ``http.server`` on purpose. The API is a single-process, localhost,
synchronous decision endpoint; a ASGI stack would add a dependency, a version
matrix and an attack surface to a product whose selling point is that nothing
unnecessary is installed. FastAPI remains an optional extra for teams that want
to mount the engine in their own app (``jevkit[api]``); it is not on the path a
customer takes to a running service.

What the surface guarantees, because SPECS.md §10 asks for 100% schema validity
including failures:

* every response body - success or error - is a versioned, validated contract
  (:class:`jevkit_contracts.response.DecisionResponse`,
  :class:`jevkit_contracts.errors.ErrorResponse`);
* limits are enforced before parsing where possible (body size, batch size) and
  typed afterwards, never silently truncated;
* loopback is the default binding, and binding anywhere else requires an API key
  at construction time rather than a warning in a log;
* serialisation is deterministic (sorted keys, fixed rounding) so a response can
  be hashed and compared between deployments.
"""

from __future__ import annotations

from .app import ApiResult, DecisionApi
from .config import ApiConfig, ApiConfigError
from .metrics import MetricsRegistry
from .server import RunningServer, build_server, serve

__all__ = [
    "ApiConfig",
    "ApiConfigError",
    "ApiResult",
    "DecisionApi",
    "MetricsRegistry",
    "RunningServer",
    "build_server",
    "serve",
]
