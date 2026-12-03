"""Jevkit: local training, knowledge compilation and deployment.

The Jevkit Python SDK (SPECS.md §23).

```python
from jevkit import DecisionEngine

engine = DecisionEngine.from_bundle("./dist")
response = engine.decide_text("my card was declined", ["FRAUD", "PAYMENTS"])
print(response.decision, response.confidence)
```

This package is a *shape*, not a second implementation. Everything it exports is
the same code the CLI and the HTTP API run: `DecisionEngine` is the engine that
serves requests, `DecisionApi` is the object the socket layer wraps, and the
contracts are the ones on the wire. There is no SDK-only path through the model,
because an SDK that computes something different from the deployment is a way to
ship two products and call them one.

Two wrappers are included because callers keep writing them badly:

* `BatchDecisionEngine` groups requests so the encoder is invoked once per group
  rather than once per request;
* `AsyncDecisionEngine` runs the synchronous engine in a thread pool. It makes an
  async codebase able to call the engine; it does **not** make inference
  concurrent, because the engine holds a lock around state that must stay
  consistent. That distinction is in the docs because the alternative is a caller
  who assumes throughput they do not have.
"""

from __future__ import annotations

__version__ = "0.1.0"

from jevkit_contracts.decision import DecisionRequest, DecisionType
from jevkit_contracts.errors import ErrorCode, ErrorResponse
from jevkit_contracts.response import DecisionResponse

from .api.app import DecisionApi
from .api.config import ApiConfig
from .calibration.calibrator import Calibration
from .export.bundle import load_bundle, verify_bundle
from .inference.engine import DecisionEngine

from .client import AsyncDecisionEngine, BatchDecisionEngine

__all__ = [
    "ApiConfig",
    "AsyncDecisionEngine",
    "BatchDecisionEngine",
    "Calibration",
    "DecisionApi",
    "DecisionEngine",
    "DecisionRequest",
    "DecisionResponse",
    "DecisionType",
    "ErrorCode",
    "ErrorResponse",
    "__version__",
    "load_bundle",
    "verify_bundle",
]
