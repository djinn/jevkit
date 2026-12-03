"""Model adapters: the only way a model gets into a benchmark run.

Built-in choices are the baselines and the HTTP adapter. A third party plugging in
a model of its own uses ``python:package.module:Factory`` - named explicitly rather
than discovered through entry points, so a report always says exactly which code
produced the numbers.
"""

from __future__ import annotations

import importlib
from typing import Any

from .base import AdapterError, ModelAdapter, Prediction, TrainableAdapter, validate_predictions
from .baselines import CentroidAdapter, KeywordAdapter, MajorityAdapter
from .http import HttpAdapter

__all__ = [
    "AdapterError",
    "BUILTIN_ADAPTERS",
    "CentroidAdapter",
    "HttpAdapter",
    "KeywordAdapter",
    "MajorityAdapter",
    "ModelAdapter",
    "Prediction",
    "TrainableAdapter",
    "build_adapter",
    "validate_predictions",
]

BUILTIN_ADAPTERS = ("majority", "keyword", "tfidf-centroid", "local-jev", "http")

_ALIASES = {
    "majority": "majority",
    "keyword": "keyword",
    "tfidf-centroid": "tfidf-centroid",
    "local-jev": "local-jev",
    "http": "http",
    "remote": "http",
}


def build_adapter(
    spec: str,
    *,
    endpoint: str | None = None,
    api_key: str | None = None,
    batch_size: int = 1,
    timeout: float = 30.0,
) -> ModelAdapter:
    """Construct an adapter from a command-line spec.

    ``python:pkg.module:factory`` calls ``factory(**kwargs)`` with the same
    keyword arguments, so a custom adapter can accept ``endpoint`` if it needs one.
    """

    if spec.startswith("python:"):
        target = spec[len("python:") :]
        module_name, _, attribute = target.partition(":")
        if not module_name or not attribute:
            raise AdapterError(
                f"{spec!r} is not a valid python adapter spec; use python:module:factory"
            )
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise AdapterError(f"cannot import adapter module {module_name!r}: {exc}") from exc
        factory: Any = getattr(module, attribute, None)
        if factory is None:
            raise AdapterError(f"{module_name!r} has no attribute {attribute!r}")
        adapter = factory(
            endpoint=endpoint, api_key=api_key, batch_size=batch_size, timeout=timeout
        )
        return _check(adapter, spec)

    resolved = _ALIASES.get(spec)
    if resolved is None:
        raise AdapterError(
            f"unknown model {spec!r}; built-in adapters are {', '.join(BUILTIN_ADAPTERS)}, "
            "or use python:module:factory"
        )

    if resolved == "majority":
        return MajorityAdapter()
    if resolved == "keyword":
        return KeywordAdapter()
    if resolved == "tfidf-centroid":
        return CentroidAdapter()
    # local-jev and http both speak the decision contract over HTTP
    if not endpoint:
        raise AdapterError(
            f"{spec!r} needs --endpoint (for 'jevkit serve', the printed local URL)"
        )
    return HttpAdapter(
        base_url=endpoint,
        api_key=api_key,
        timeout=timeout,
        batch_size=batch_size,
        name="local-jev" if resolved == "local-jev" else "remote-http",
    )


def _check(adapter: Any, spec: str) -> ModelAdapter:
    if not isinstance(adapter, ModelAdapter):
        raise AdapterError(
            f"{spec!r} produced {type(adapter).__name__}, which does not implement the "
            "adapter contract (name, version, describe, predict)"
        )
    return adapter
