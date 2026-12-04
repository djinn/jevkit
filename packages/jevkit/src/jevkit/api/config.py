"""API configuration and the limits it enforces.

The defaults are chosen so that ``jevkit serve`` on a laptop needs no flags and
cannot be exposed to a network by accident: loopback host, a body limit small
enough to stop a memory-exhaustion attempt, a batch ceiling low enough to keep
one request from monopolising the process, and a concurrency cap that matches
what a single-machine deployment can actually serve.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

__all__ = ["ApiConfig", "ApiConfigError", "LOOPBACK_HOSTS", "is_loopback"]

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "0.0.0.0"})
"""``0.0.0.0`` is in this set for the *auth* rule only: it binds every interface,
so it always needs a key - see :meth:`ApiConfig.__post_init__`."""


class ApiConfigError(ValueError):
    """The API cannot start with this configuration."""


def is_loopback(host: str) -> bool:
    return host in {"127.0.0.1", "::1", "localhost"}


@dataclass(frozen=True, slots=True)
class ApiConfig:
    host: str = "127.0.0.1"
    port: int = 8080
    api_key: str | None = field(default=None, repr=False)
    max_body_bytes: int = 262_144
    max_batch_size: int = 32
    max_concurrent_requests: int = 16
    request_timeout_seconds: float = 30.0
    max_sessions: int = 1_000
    knowledge_directory: str | None = None
    training_directory: str | None = None
    sessions_path: str = ":memory:"
    enabled_endpoints: tuple[str, ...] | None = None
    systemone: bool = False
    """Serve ``POST /v1/systemone`` and answer ``GET /v1/models`` in the SystemOne shape.

    Off by default: it is a second wire contract for the same engine, and a
    deployment that only ever speaks Jevkit's own contract should not advertise
    an endpoint it does not answer for. Turning it on also changes what
    ``GET /v1/models`` returns, which is why it is a start-up decision rather
    than something a request can ask for.
    """

    def __post_init__(self) -> None:
        if not 0 <= self.port <= 65535:
            # 0 means "let the OS pick a free port", which is what tests and
            # `jevkit serve --port 0` use; the bound port is reported at startup.
            raise ApiConfigError(f"port must be in 0..65535 (0 = any free port), got {self.port}")
        if self.max_body_bytes < 1024:
            raise ApiConfigError("max_body_bytes below 1 KiB would reject real requests")
        if self.max_batch_size < 1:
            raise ApiConfigError("max_batch_size must be at least 1")
        if self.max_concurrent_requests < 1:
            raise ApiConfigError("max_concurrent_requests must be at least 1")
        if self.request_timeout_seconds <= 0:
            raise ApiConfigError("request_timeout_seconds must be positive")
        if self.max_sessions < 1:
            raise ApiConfigError("max_sessions must be at least 1")
        if not self.host:
            raise ApiConfigError("host must be a non-empty string")
        if self.api_key is not None and len(self.api_key) < 16:
            # A short bearer token is worse than none: it looks like protection.
            raise ApiConfigError("api_key must be at least 16 characters")
        if not is_loopback(self.host) and self.api_key is None:
            raise ApiConfigError(
                f"refusing to bind {self.host} without an API key: a decision endpoint on a "
                "network interface is not a local-only service. Pass --api-key or set "
                "JEVKIT_API_KEY, or bind 127.0.0.1."
            )

    @property
    def requires_auth(self) -> bool:
        return self.api_key is not None

    @classmethod
    def from_env(cls, **overrides: object) -> "ApiConfig":
        """Configuration from the environment, with explicit arguments winning."""

        env: dict[str, object] = {}
        key = os.environ.get("JEVKIT_API_KEY")
        if key:
            env["api_key"] = key
        host = os.environ.get("JEVKIT_HOST")
        if host:
            env["host"] = host
        port = os.environ.get("JEVKIT_PORT")
        if port:
            try:
                env["port"] = int(port)
            except ValueError as exc:
                raise ApiConfigError(f"JEVKIT_PORT is not an integer: {port!r}") from exc
        env.update({name: value for name, value in overrides.items() if value is not None})
        return cls(**env)  # type: ignore[arg-type]

    def describe(self) -> dict[str, object]:
        """A configuration summary that is safe to print or return over HTTP."""

        return {
            "host": self.host,
            "port": self.port,
            "auth": "bearer token required" if self.requires_auth else "disabled (loopback only)",
            "max_body_bytes": self.max_body_bytes,
            "max_batch_size": self.max_batch_size,
            "max_concurrent_requests": self.max_concurrent_requests,
            "max_sessions": self.max_sessions,
            "sessions": "persistent" if self.sessions_path != ":memory:" else "in memory",
            "knowledge_directory": self.knowledge_directory,
            "training_directory": self.training_directory,
            "systemone": "enabled" if self.systemone else "disabled",
        }
