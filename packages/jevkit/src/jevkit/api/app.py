"""Request routing, validation and typed errors for the local API.

``DecisionApi.handle`` is a pure function of (method, target, headers, body) that
returns a status plus a payload. The socket layer in :mod:`jevkit.api.server`
does nothing but move bytes, which means every validation path - auth, limits,
schema errors, unknown routes - is testable without opening a port.

Decisions that shaped this file:

* **Health is unauthenticated, everything else is not.** A liveness probe has to
  work before a credential is available; it returns a model version and a status
  word and nothing a customer would mind leaking to the host.
* **Errors are contract objects, not strings.** Every failure is an
  :class:`jevkit_contracts.errors.ErrorResponse` so a client can branch on ``code``
  and an operator can grep ``http_status``. Validation failures list every issue.
* **Knowledge updates activate compiled versions.** There is no endpoint for
  hand-authoring a fact: a fact with no document behind it has no provenance, and
  provenance is the reason compiled knowledge is auditable. Compile first, then
  activate.
"""

from __future__ import annotations

import hmac
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import parse_qs, urlsplit

from jevkit_contracts.decision import DecisionRequest
from jevkit_contracts.errors import ErrorCode, ErrorResponse
from jevkit_contracts.validation import (
    Issue,
    SchemaError,
    raise_if_issues,
    reject_unknown_keys,
)

from ..compat.systemone import (
    SYSTEMONE_PATH,
    SystemOneError,
    answer_systemone,
    model_document,
)
from ..compiler.artifact import KnowledgeError, KnowledgeStore
from ..context.session import SessionRegistry, WindowConfig
from ..export.bundle import build_encoder, load_bundle
from ..inference.cache import CandidateCache
from ..inference.engine import DecisionEngine, EngineError
from .config import ApiConfig, ApiConfigError
from .metrics import MetricsRegistry

__all__ = ["ApiError", "ApiResult", "DecisionApi", "ROUTES"]

LOGGER = logging.getLogger("jevkit.api")
JSON_CONTENT_TYPE = "application/json; charset=utf-8"

ROUTES: tuple[tuple[str, str], ...] = (
    ("POST", "/v1/decide"),
    ("POST", "/v1/decide/batch"),
    ("POST", "/v1/sessions"),
    ("POST", "/v1/sessions/{session_id}/events"),
    ("GET", "/v1/sessions/{session_id}/state"),
    ("DELETE", "/v1/sessions/{session_id}"),
    ("POST", "/v1/knowledge/update"),
    ("GET", "/v1/models"),
    ("POST", SYSTEMONE_PATH),
    ("GET", "/v1/health"),
    ("GET", "/v1/metrics"),
)
"""The §22 surface, plus the opt-in SystemOne route (JEV-029).

``POST /v1/systemone`` is only reachable when ``ApiConfig.systemone`` is set: a
deployment that did not ask for compatibility answers 404 there, because an
endpoint that answers "this deployment cannot do that" to every request is a
worse answer than one that is not there.
"""


@dataclass(frozen=True, slots=True)
class ApiResult:
    status: int
    payload: Mapping[str, Any] | None = None
    text: str | None = None
    content_type: str = JSON_CONTENT_TYPE
    headers: tuple[tuple[str, str], ...] = ()

    def body(self) -> bytes:
        if self.text is not None:
            return self.text.encode("utf-8")
        return json.dumps(
            self.payload or {}, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")


class ApiError(Exception):
    """A request was refused for a reason the client can act on."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        status: int | None = None,
        issues: Sequence[Any] = (),
        headers: tuple[tuple[str, str], ...] = (),
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self._status = status
        self.issues = tuple(issues)
        self.headers = headers
        self.request_id = request_id

    def to_result(self) -> ApiResult:
        error = ErrorResponse(
            code=self.code,
            message=self.message,
            request_id=self.request_id,
            issues=self.issues,
        )
        return ApiResult(
            status=self._status or error.http_status,
            payload=error.to_dict(),
            headers=self.headers,
        )


def _schema_failure(exc: SchemaError, *, prefix: str = "") -> ApiError:
    message = "request failed schema validation"
    if prefix:
        message = f"{prefix}: {message}"
    return ApiError(
        ErrorCode.SCHEMA_VALIDATION_FAILED, message, issues=tuple(exc.issues)
    )


@dataclass(frozen=True, slots=True)
class _Route:
    method: str
    template: str
    handler: str

    @property
    def segments(self) -> tuple[str, ...]:
        return tuple(part for part in self.template.strip("/").split("/") if part)

    def match(self, segments: Sequence[str]) -> dict[str, str] | None:
        expected = self.segments
        if len(segments) != len(expected):
            return None
        params: dict[str, str] = {}
        for pattern, actual in zip(expected, segments, strict=True):
            if pattern.startswith("{") and pattern.endswith("}"):
                if not actual:
                    return None
                params[pattern[1:-1]] = actual
                continue
            if pattern != actual:
                return None
        return params


_ROUTES: tuple[_Route, ...] = tuple(
    _Route(method, template, "_" + template.strip("/").replace("/", "_").replace("{", "").replace("}", ""))
    for method, template in ROUTES
)


@dataclass
class DecisionApi:
    engine: DecisionEngine
    config: ApiConfig = field(default_factory=ApiConfig)
    metrics: MetricsRegistry = field(default_factory=MetricsRegistry)
    sessions: SessionRegistry = field(init=False)
    knowledge: KnowledgeStore | None = field(default=None)
    known_labels: tuple[str, ...] = ()
    release_date: str = ""
    started_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if self.config.systemone:
            missing = []
            if not self.known_labels:
                missing.append("the labels it was trained on (decision_schema.json)")
            if not self.release_date:
                missing.append("its release date (model_manifest.json created_at)")
            if missing:
                raise ApiConfigError(
                    "SystemOne compatibility needs " + " and ".join(missing) + ": without them "
                    "every question would be refused for reasons the client cannot act on, "
                    "which is worse than not starting. Serve a bundle directory rather than a "
                    "bare engine."
                )
        window = WindowConfig(persist=self.config.sessions_path != ":memory:")
        self.sessions = SessionRegistry(
            path=self.config.sessions_path,
            config=window,
        )
        if self.knowledge is None and self.config.knowledge_directory:
            self.knowledge = KnowledgeStore(self.config.knowledge_directory)

    # -- construction ----------------------------------------------------
    @classmethod
    def from_bundle(
        cls,
        directory: str,
        *,
        config: ApiConfig | None = None,
        verify: bool = True,
        checkpoint: str | None = None,
    ) -> "DecisionApi":
        """Load a bundle and the compiled knowledge that belongs with it.

        The knowledge provider has to share the engine's encoder, so the bundle is
        opened here rather than through ``DecisionEngine.from_bundle``.
        """

        resolved = config or ApiConfig()
        contents = load_bundle(directory, verify=verify)
        encoder = build_encoder(directory, contents.manifest, checkpoint=checkpoint)
        engine = DecisionEngine(
            head=contents.head,
            encoder=encoder,
            calibration=contents.calibration,
            model_version=contents.model_version,
            knowledge_version=contents.knowledge_version,
            knowledge=_knowledge_provider(resolved, encoder),
            # The API is where the same closed label set is scored over and
            # over, so this is where 77 candidate encodings per request turn
            # into 77 encodings per deployment.
            candidate_cache=CandidateCache(encoder),
        )
        return cls(
            engine=engine,
            config=resolved,
            known_labels=contents.known_labels,
            release_date=contents.release_date,
        )

    # -- the entry point -------------------------------------------------
    def handle(
        self,
        method: str,
        target: str,
        body: bytes = b"",
        headers: Mapping[str, str] | None = None,
    ) -> ApiResult:
        started = time.perf_counter()
        headers = {key.lower(): value for key, value in (headers or {}).items()}
        split = urlsplit(target)
        segments = tuple(part for part in split.path.strip("/").split("/") if part)
        query = parse_qs(split.query)
        endpoint = "unknown"
        try:
            route, params = self._route(method, segments)
            endpoint = route.template
            if endpoint != "/v1/health":
                self._authorise(headers)
            if len(body) > self.config.max_body_bytes:
                self.metrics.record_rejection("body_too_large")
                raise ApiError(
                    ErrorCode.PAYLOAD_TOO_LARGE,
                    f"request body is {len(body)} bytes; the limit is "
                    f"{self.config.max_body_bytes}",
                )
            handler: Callable[..., ApiResult] = getattr(self, route.handler)
            result = handler(params, body, query)
        except ApiError as exc:
            result = exc.to_result()
        except SchemaError as exc:
            result = _schema_failure(exc).to_result()
        except EngineError as exc:
            LOGGER.exception("engine failure")
            result = ApiError(
                ErrorCode.ENGINE_NOT_READY, f"the decision engine failed: {exc}"
            ).to_result()
        except KnowledgeError as exc:
            result = ApiError(
                ErrorCode.KNOWLEDGE_VERSION_UNKNOWN, str(exc)
            ).to_result()
        except SystemOneError as exc:
            # The handler maps these itself; this is the backstop for a request
            # that reaches the contract through some path not written yet.
            result = _systemone_error(exc)
        except Exception:
            # Never leak an internal message: it can contain request content.
            LOGGER.exception("unhandled API failure on %s %s", method, split.path)
            result = ApiError(
                ErrorCode.INTERNAL_ERROR, "internal error; the request was not the cause"
            ).to_result()
        self.metrics.record(endpoint, result.status, time.perf_counter() - started)
        return result

    # -- routing and auth ------------------------------------------------
    def _route(self, method: str, segments: Sequence[str]) -> tuple[_Route, dict[str, str]]:
        allowed: list[str] = []
        for route in _ROUTES:
            if route.template == SYSTEMONE_PATH and not self.config.systemone:
                continue
            params = route.match(segments)
            if params is None:
                continue
            if route.method != method:
                allowed.append(route.method)
                continue
            return route, params
        if allowed:
            allow_header = (("Allow", ", ".join(sorted({*allowed, "OPTIONS"}))),)
            if method == "OPTIONS":
                return (
                    _Route("OPTIONS", "/".join(segments), "_options"),
                    {},
                )
            raise ApiError(
                ErrorCode.METHOD_NOT_ALLOWED,
                f"{method} is not allowed on this endpoint",
                headers=allow_header,
            )
        raise ApiError(ErrorCode.NOT_FOUND, f"no endpoint at /{'/'.join(segments)}")

    def _authorise(self, headers: Mapping[str, str]) -> None:
        expected = self.config.api_key
        if expected is None:
            return
        raw = headers.get("authorization", "")
        scheme, _, token = raw.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise ApiError(
                ErrorCode.UNAUTHORIZED,
                "this endpoint requires an Authorization: Bearer <token> header",
                headers=(("WWW-Authenticate", "Bearer"),),
            )
        if not hmac.compare_digest(token.strip(), expected):
            raise ApiError(
                ErrorCode.UNAUTHORIZED,
                "the supplied token is not valid",
                headers=(("WWW-Authenticate", "Bearer"),),
            )

    def routes(self) -> list[str]:
        """The routes this deployment answers, as ``METHOD /path`` strings."""

        return [
            f"{method} {template}"
            for method, template in ROUTES
            if template != SYSTEMONE_PATH or self.config.systemone
        ]

    def _options(self, params: dict[str, str], body: bytes, query: Mapping[str, Any]) -> ApiResult:
        return ApiResult(status=204, payload=None, headers=(("Allow", "GET, POST, DELETE"),))

    # -- handlers --------------------------------------------------------
    def _v1_decide(self, params: dict[str, str], body: bytes, query: Mapping[str, Any]) -> ApiResult:
        request = DecisionRequest.from_dict(self._json_object(body))
        return self._decision(request)

    def _v1_decide_batch(
        self, params: dict[str, str], body: bytes, query: Mapping[str, Any]
    ) -> ApiResult:
        payload = self._json_object(body)
        issues: list[Any] = []
        reject_unknown_keys(payload, {"requests"}, "", issues)
        raise_if_issues(issues)
        requests = payload.get("requests")
        if not isinstance(requests, list):
            raise ApiError(
                ErrorCode.SCHEMA_VALIDATION_FAILED,
                "requests must be a list of decision requests",
                issues=(Issue("requests", "expected a list"),),
            )
        if not requests:
            raise ApiError(ErrorCode.INVALID_REQUEST, "requests must not be empty")
        if len(requests) > self.config.max_batch_size:
            self.metrics.record_rejection("batch_too_large")
            raise ApiError(
                ErrorCode.PAYLOAD_TOO_LARGE,
                f"batch of {len(requests)} exceeds the limit of {self.config.max_batch_size}",
            )
        parsed: list[DecisionRequest] = []
        for index, item in enumerate(requests):
            if not isinstance(item, Mapping):
                raise ApiError(
                    ErrorCode.SCHEMA_VALIDATION_FAILED,
                    f"requests[{index}] must be an object",
                )
            try:
                parsed.append(DecisionRequest.from_dict(item))
            except SchemaError as exc:
                raise _schema_failure(exc, prefix=f"requests[{index}]") from exc

        responses = self.engine.decide_batch(parsed)
        return ApiResult(
            status=200,
            payload={
                "responses": [response.to_dict() for response in responses],
                "count": len(responses),
                "model_version": self.engine.model_version,
            },
            headers=(("X-Model-Version", self.engine.model_version),),
        )

    def _v1_sessions(
        self, params: dict[str, str], body: bytes, query: Mapping[str, Any]
    ) -> ApiResult:
        payload = self._json_object(body, allow_empty=True)
        issues: list[Any] = []
        reject_unknown_keys(payload, {"session_id", "required_facts"}, "", issues)
        raise_if_issues(issues)
        session_id = payload.get("session_id")
        if session_id is not None and not isinstance(session_id, str):
            raise ApiError(
                ErrorCode.SCHEMA_VALIDATION_FAILED,
                "session_id must be a string",
                issues=(Issue("session_id", "expected a string"),),
            )
        required = payload.get("required_facts") or []
        if not isinstance(required, list) or not all(isinstance(item, str) for item in required):
            raise ApiError(
                ErrorCode.SCHEMA_VALIDATION_FAILED,
                "required_facts must be a list of strings",
                issues=(Issue("required_facts", "expected a list of strings"),),
            )
        if len(self.sessions.list_sessions()) >= self.config.max_sessions:
            self.metrics.record_rejection("session_limit")
            raise ApiError(
                ErrorCode.RATE_LIMITED,
                f"session limit of {self.config.max_sessions} reached; delete a session first",
            )
        session = self.sessions.create(
            session_id, required_facts=tuple(required) if required else None
        )
        return ApiResult(
            status=201,
            payload={"session_id": session.session_id, "state": session.state()},
        )

    def _v1_sessions_session_id_events(
        self, params: dict[str, str], body: bytes, query: Mapping[str, Any]
    ) -> ApiResult:
        payload = self._json_object(body)
        issues: list[Any] = []
        reject_unknown_keys(
            payload, {"text", "source_id", "source_version", "authority", "window_tokens"}, "", issues
        )
        raise_if_issues(issues)
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ApiError(
                ErrorCode.SCHEMA_VALIDATION_FAILED,
                "request failed schema validation",
                issues=(Issue("text", "must be a non-empty string"),),
            )
        session = self._session(params["session_id"])
        update = session.append(
            text,
            source_id=str(payload.get("source_id") or "api"),
            source_version=_int(payload.get("source_version"), "source_version", 0),
            authority=_int(payload.get("authority"), "authority", 0),
            window_tokens=_optional_int(payload.get("window_tokens"), "window_tokens"),
        )
        return ApiResult(status=200, payload=update.to_dict())

    def _v1_sessions_session_id_state(
        self, params: dict[str, str], body: bytes, query: Mapping[str, Any]
    ) -> ApiResult:
        session = self._session(params["session_id"])
        return ApiResult(status=200, payload=session.state())

    def _v1_sessions_session_id(
        self, params: dict[str, str], body: bytes, query: Mapping[str, Any]
    ) -> ApiResult:
        session_id = params["session_id"]
        self._session(session_id)
        deleted = self.sessions.delete(session_id)
        return ApiResult(status=200, payload={"deleted": deleted, "session_id": session_id})

    def _v1_knowledge_update(
        self, params: dict[str, str], body: bytes, query: Mapping[str, Any]
    ) -> ApiResult:
        if self.knowledge is None:
            raise ApiError(
                ErrorCode.FORBIDDEN,
                "the compiled-knowledge store is not configured for this deployment; start the "
                "server with a knowledge directory to enable updates",
            )
        payload = self._json_object(body)
        if "facts" in payload:
            # Refusing explicitly: a fact typed by hand has no document behind it,
            # and provenance is the entire reason compiled knowledge is auditable.
            raise ApiError(
                ErrorCode.FORBIDDEN,
                "this endpoint activates compiled knowledge versions; hand-authored facts are "
                "not accepted because they have no document provenance. Run "
                "'jevkit knowledge compile' and activate the version it publishes.",
                issues=(Issue("facts", "not accepted; compile the source documents"),),
            )
        issues: list[Any] = []
        reject_unknown_keys(payload, {"action", "version"}, "", issues)
        raise_if_issues(issues)
        action = payload.get("action")
        if action not in {"activate", "rollback", "status"}:
            raise ApiError(
                ErrorCode.INVALID_REQUEST,
                "action must be one of activate, rollback, status",
                issues=(Issue("action", "expected activate, rollback or status"),),
            )
        version = _optional_int(payload.get("version"), "version")
        if action == "status":
            return ApiResult(
                status=200,
                payload={
                    "active_version": self.knowledge.active_version(),
                    "versions": self.knowledge.versions(),
                },
            )
        if action == "activate":
            if version is None:
                raise ApiError(
                    ErrorCode.SCHEMA_VALIDATION_FAILED, "activate needs a version"
                )
            resolved = self.knowledge.activate(version)
        else:
            resolved = self.knowledge.rollback(version)
        artifact = self.knowledge.active()
        if getattr(self.engine, "knowledge", None) is not None:
            self.engine.knowledge.artifact = artifact  # type: ignore[union-attr]
            self.engine.knowledge_version = resolved
        return ApiResult(
            status=200,
            payload={
                "action": action,
                "active_version": resolved,
                "facts": artifact.manifest.get("facts", {}),
                "requires_restart_for_full_effect": bool(
                    getattr(self.engine, "knowledge", None) is None
                ),
            },
        )

    def _v1_models(self, params: dict[str, str], body: bytes, query: Mapping[str, Any]) -> ApiResult:
        payload = self.describe_model()
        if self.config.systemone:
            # The SystemOne model list is a different document with the same path:
            # a client written against Jev asks this endpoint what it may pass as
            # ``model``, so in compatibility mode it gets that list. The Jevkit
            # description stays in the same body under the keys it already has,
            # because dropping it would take the limitations with it.
            payload["models"] = self.systemone_models()["models"]
        return ApiResult(status=200, payload=payload)

    def systemone_models(self) -> dict[str, Any]:
        """The ``GET /v1/models`` document a Jev or Clef client expects."""

        labels = ", ".join(self.known_labels)
        description = (
            f"Jevkit deployment of a trained text classifier ({labels}); answers come from the "
            "bundle's decision head over those labels, not from Jev or Clef. Only choice, score "
            "and noul questions about those labels are answered; box questions and image assets "
            "are refused."
        )
        return model_document(
            self.engine.model_version,
            description=description,
            release_date=self.release_date,
        )

    def _v1_systemone(
        self, params: dict[str, str], body: bytes, query: Mapping[str, Any]
    ) -> ApiResult:
        try:
            payload = _systemone_body(body)
        except SystemOneError as exc:
            return _systemone_error(exc)
        try:
            document = answer_systemone(
                self.engine, payload, known_labels=self.known_labels
            )
        except SystemOneError as exc:
            return _systemone_error(exc)
        return ApiResult(
            status=200,
            payload=document,
            headers=(("X-Model-Version", self.engine.model_version),),
        )

    def describe_model(self) -> dict[str, Any]:
        """What this deployment is, including what it is not."""

        head = self.engine.head
        return {
            "model_version": self.engine.model_version,
            "knowledge_version": self.engine.knowledge_version,
            "encoder": self.engine.encoder.describe(),
            "head": {
                "mode": head.mode,
                "parameters": head.n_parameters,
                "trained_examples": head.trained_examples,
                "version": head.version,
                "quantization": dict(head.quantization) if head.quantization else None,
            },
            "calibration": self.engine.calibration.to_dict(),
            "limitations": _limitations(self.engine),
        }

    def _v1_health(self, params: dict[str, str], body: bytes, query: Mapping[str, Any]) -> ApiResult:
        return ApiResult(
            status=200,
            payload={
                "status": "ok",
                "model_version": self.engine.model_version,
                "uptime_seconds": round(time.time() - self.started_at, 3),
                "sessions": len(self.sessions.list_sessions()),
                "knowledge_version": self.engine.knowledge_version,
                "engine": self.engine.stats.to_dict(),
            },
        )

    def _v1_metrics(self, params: dict[str, str], body: bytes, query: Mapping[str, Any]) -> ApiResult:
        return ApiResult(
            status=200,
            text=self.metrics.render(
                engine=self.engine,
                training_directory=self.config.training_directory,
                extra={
                    "sessions_active": float(len(self.sessions.list_sessions())),
                },
            ),
            content_type="text/plain; version=0.0.4; charset=utf-8",
        )

    # -- helpers ---------------------------------------------------------
    def _decision(self, request: DecisionRequest) -> ApiResult:
        response = self.engine.decide(request)
        return ApiResult(
            status=200,
            payload=response.to_dict(),
            headers=(("X-Model-Version", response.model_version),),
        )

    def _session(self, session_id: str) -> Any:
        if session_id not in self.sessions.list_sessions():
            if self.config.sessions_path == ":memory:":
                raise ApiError(
                    ErrorCode.SESSION_NOT_FOUND,
                    f"no session {session_id!r}; create it with POST /v1/sessions first",
                )
            # Persistence is enabled, so a restart is not a loss: reattach.
            return self.sessions.restore(session_id)
        return self.sessions.get(session_id)

    def _json_object(self, body: bytes, *, allow_empty: bool = False) -> dict[str, Any]:
        if not body.strip():
            if allow_empty:
                return {}
            raise ApiError(ErrorCode.INVALID_REQUEST, "request body is empty; expected JSON")
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeDecodeError) as exc:
            raise ApiError(
                ErrorCode.INVALID_REQUEST, f"request body is not valid JSON: {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise ApiError(
                ErrorCode.INVALID_REQUEST,
                f"request body must be a JSON object, got {type(payload).__name__}",
            )
        return payload


def _systemone_body(body: bytes) -> Any:
    """Decode a ``/v1/systemone`` body, reporting the contract's own 400s.

    The rules are the ones the protocol states - UTF-8 without a byte order mark,
    finite numbers, JSON - and they are enforced here rather than by
    ``json.loads`` defaults, which accept ``NaN`` and ``Infinity`` because Python
    invented them for its own floats. A Jev client sending one would get a
    response its own validator rejects, so it is refused on the way in.
    """

    if not body.strip():
        raise SystemOneError(
            400, "request body is empty; expected JSON with model, state and questions"
        )
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SystemOneError(400, f"request body is not UTF-8: {exc}") from exc
    if text.startswith("\ufeff"):
        raise SystemOneError(
            400,
            "request body starts with a byte order mark; the contract asks for UTF-8 without "
            "one",
        )
    try:
        return json.loads(text, parse_constant=_reject_constant)
    except RecursionError as exc:
        # Deeper than the parser will follow: the depth check in the contract
        # module cannot run on a document that never became one.
        raise SystemOneError(
            400,
            "request body nests too deeply to parse; the contract allows 64 levels of objects "
            "and arrays",
        ) from exc
    except ValueError as exc:
        raise SystemOneError(400, f"request body is not valid JSON: {exc}") from exc


def _reject_constant(value: str) -> Any:
    raise ValueError(f"{value} is not a finite number, which JSON does not have either")


def _systemone_error(exc: SystemOneError) -> ApiResult:
    """The contract's error body: ``{"detail": ...}``, whatever the status."""

    return ApiResult(status=exc.status, payload={"detail": exc.detail})


def _int(value: Any, field_name: str, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ApiError(
            ErrorCode.SCHEMA_VALIDATION_FAILED,
            f"{field_name} must be an integer",
            issues=(Issue(field_name, "expected an integer"),),
        )
    return value


def _optional_int(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    return _int(value, field_name, 0)


def _limitations(engine: DecisionEngine) -> list[str]:
    notes: list[str] = []
    if engine.encoder.name != "ultrabert-150m":
        notes.append(
            "encoder is the reference hashing encoder, not UltraBERT; quality figures from this "
            "deployment are not comparable to published Jevkit results"
        )
    if not engine.calibration.fitted:
        notes.append("calibration was not fitted; confidence is raw model output")
    if engine.calibration.abstention_threshold <= 0.0:
        notes.append("abstention is disabled for this model")
    if engine.head.quantization:
        notes.append(
            "head weights are stored at int8 and dequantised on load: the weights are approximate "
            "and inference is not faster, because this build has no int8 kernel"
        )
    if engine.knowledge is None:
        notes.append("no compiled knowledge is attached; decisions are model-only")
    else:
        gate = getattr(engine.knowledge, "gate", None)
        if gate is not None and all(scale == 0.0 for scale in gate.scales.values()):
            notes.append(
                "the knowledge gate is unfitted (all scales zero): compiled knowledge is cited "
                "but does not change any score"
            )
    return notes


def _knowledge_provider(config: ApiConfig, encoder: Any) -> Any:
    if not config.knowledge_directory:
        return None
    store = KnowledgeStore(config.knowledge_directory)
    version = store.active_version()
    if version is None:
        LOGGER.warning(
            "knowledge directory %s has no active artefact; serving model-only decisions",
            config.knowledge_directory,
        )
        return None
    from ..compiler.fusion.provider import CompiledKnowledgeProvider

    # The gate defaults to zero scale: compiled knowledge supplies cited evidence
    # and a version, and changes no score until a gate is fitted on validation
    # data. Attaching it is not the same as trusting it. A gate fitted for a
    # different artifact version comes back unfitted, because per-label scales
    # describe one table and mean nothing against another.
    stored = store.gate()
    return CompiledKnowledgeProvider(artifact=store.active(), encoder=encoder, gate=stored.gate)
