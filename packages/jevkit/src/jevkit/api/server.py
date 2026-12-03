"""The socket layer: ``http.server`` plus limits, timeouts and no surprises.

This module deliberately contains no decision logic. It reads a request, applies
the transport-level limits that must be enforced before a body is parsed, calls
:meth:`jevkit.api.app.DecisionApi.handle`, and writes the result.

Choices worth recording:

* ``ThreadingHTTPServer`` with ``daemon_threads`` so a stuck request cannot hold
  the process open; concurrency is capped by a semaphore and an over-limit request
  is refused with a typed 429 instead of queueing behind an unbounded backlog.
* request bodies are read only after the Content-Length limit is checked, so a
  claimed 10 GB body costs nothing.
* ``log_message`` is routed through ``logging`` at debug level: the default
  handler writes to stderr with no timestamp and no request id, which is unusable
  in a container log.
* the server reports the URL it actually bound, because ``port=0`` is how a test
  (or an operator avoiding a conflict) asks for "any free port".
"""

from __future__ import annotations

import json
import logging
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from jevkit_contracts.errors import ErrorCode

from .app import ApiError, ApiResult, DecisionApi
from .config import ApiConfig, ApiConfigError

__all__ = ["build_server", "serve", "RunningServer", "JevHTTPServer"]

LOGGER = logging.getLogger("jevkit.api.server")


class JevHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], api: DecisionApi) -> None:
        self.api = api
        self.config: ApiConfig = api.config
        self.slots = threading.BoundedSemaphore(self.config.max_concurrent_requests)
        super().__init__(address, _Handler)

    def handle_error(self, request: Any, client_address: Any) -> None:  # pragma: no cover
        LOGGER.exception("connection error from %s", client_address)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "jevkit/0.1"
    sys_version = ""

    @property
    def _api(self) -> DecisionApi:
        return self.server.api  # type: ignore[attr-defined]

    @property
    def _config(self) -> ApiConfig:
        return self.server.config  # type: ignore[attr-defined]

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def do_DELETE(self) -> None:  # noqa: N802
        self._dispatch("DELETE")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._dispatch("OPTIONS")

    def do_PUT(self) -> None:  # noqa: N802
        self._dispatch("PUT")

    def do_PATCH(self) -> None:  # noqa: N802
        self._dispatch("PATCH")

    def do_HEAD(self) -> None:  # noqa: N802
        """HEAD is answered with the GET headers and no body (monitoring probes)."""

        result = self._api.handle(
            "GET", self.path, b"", {key: value for key, value in self.headers.items()}
        )
        self._write(result, include_body=False)

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        LOGGER.debug("%s - %s", self.address_string(), fmt % args)

    # -- internals -------------------------------------------------------
    def _dispatch(self, method: str) -> None:
        try:
            length = self._content_length()
        except ValueError as exc:
            self._write(ApiError(ErrorCode.INVALID_REQUEST, str(exc)).to_result())
            return
        if length > self._config.max_body_bytes:
            self._api.metrics.record_rejection("body_too_large")
            # Answer and close without reading the body: a client that announced
            # a 10 GB body has not sent it yet, and reading ahead to "be polite"
            # is exactly the memory exhaustion the limit exists to prevent.
            self.close_connection = True
            refused = ApiError(
                ErrorCode.PAYLOAD_TOO_LARGE,
                f"Content-Length {length} exceeds the limit of "
                f"{self._config.max_body_bytes} bytes",
            ).to_result()
            self._write(
                ApiResult(
                    status=refused.status,
                    payload=refused.payload,
                    headers=refused.headers + (("Connection", "close"),),
                )
            )
            return

        body = self.rfile.read(length) if length else b""
        if not self.server.slots.acquire(  # type: ignore[attr-defined]
            blocking=False
        ):
            self._api.metrics.record_rejection("concurrency_limit")
            result = ApiError(
                ErrorCode.RATE_LIMITED,
                f"the server is serving {self._config.max_concurrent_requests} requests and "
                "will not queue more",
            ).to_result()
        else:
            try:
                result = self._api.handle(
                    method, self.path, body, {key: value for key, value in self.headers.items()}
                )
            finally:
                self.server.slots.release()  # type: ignore[attr-defined]
        self._write(result)

    def _content_length(self) -> int:
        raw = self.headers.get("Content-Length")
        if raw is None:
            if self.headers.get("Transfer-Encoding"):
                # Chunked bodies are not implemented; refusing is better than
                # reading an unbounded stream we cannot size-check.
                raise ValueError(
                    "chunked request bodies are not supported; send Content-Length"
                )
            return 0
        try:
            length = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError("Content-Length must be an integer") from exc
        if length < 0:
            raise ValueError("Content-Length must not be negative")
        return length

    def _write(self, result: ApiResult, *, include_body: bool = True) -> None:
        body = b"" if result.status == 204 else result.body()
        self.send_response(result.status)
        self.send_header("Content-Type", result.content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        for name, value in result.headers:
            self.send_header(name, value)
        self.end_headers()
        if body and include_body:
            self.wfile.write(body)


def build_server(api: DecisionApi, config: ApiConfig | None = None) -> JevHTTPServer:
    resolved = config or api.config
    if resolved is not api.config:
        api.config = resolved
    try:
        return JevHTTPServer((resolved.host, resolved.port), api)
    except OSError as exc:
        raise ApiConfigError(
            f"cannot bind {resolved.host}:{resolved.port}: {exc}"
        ) from exc


class RunningServer:
    """A server in a background thread, for tests and for ``jevkit serve``."""

    def __init__(self, api: DecisionApi, config: ApiConfig | None = None) -> None:
        self.server = build_server(api, config)
        self._thread = threading.Thread(
            target=self.server.serve_forever, name="jevkit-api", daemon=True
        )

    def __enter__(self) -> "RunningServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    def start(self) -> "RunningServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        if self._thread.is_alive():
            self._thread.join(timeout=self.server.config.request_timeout_seconds)

    @property
    def address(self) -> tuple[str, int]:
        host, port = self.server.server_address[:2]
        return str(host), int(port)

    @property
    def url(self) -> str:
        host, port = self.address
        display = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
        return f"http://{display}:{port}"

    def wait_until_ready(self, timeout: float = 5.0) -> None:
        """Poll the listening socket rather than sleeping for a guessed interval."""

        deadline = time.monotonic() + timeout
        host, port = self.address
        while time.monotonic() < deadline:
            try:
                with socket.create_connection((host, port), timeout=0.2):
                    return
            except OSError:
                time.sleep(0.01)
        raise TimeoutError(f"the API did not start listening on {host}:{port}")


def serve(api: DecisionApi, config: ApiConfig | None = None) -> int:
    """Run until interrupted. Returns a process exit code."""

    running = RunningServer(api, config)
    resolved = running.server.config
    print(
        json.dumps(
            {
                "event": "listening",
                "url": running.url,
                "model_version": api.engine.model_version,
                "auth": "bearer" if resolved.requires_auth else "none (loopback)",
                "limits": resolved.describe(),
            },
            sort_keys=True,
        )
    )
    try:
        running.server.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover - interactive
        print('{"event": "stopping"}')
    finally:
        running.server.server_close()
    return 0
