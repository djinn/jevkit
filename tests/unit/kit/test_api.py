"""The REST surface, exercised through ``DecisionApi.handle`` (no sockets)."""

from __future__ import annotations

import json

import pytest

from jevkit.api import ApiConfig, ApiConfigError, DecisionApi
from jevkit.api.app import ROUTES

LABELS = ["FRAUD", "PAYMENTS", "GENERAL_SUPPORT"]


@pytest.fixture(scope="module")
def api(bundle_directory) -> DecisionApi:
    return DecisionApi.from_bundle(bundle_directory)


def _body(**kwargs) -> bytes:
    return json.dumps(kwargs).encode("utf-8")


def _decode(result) -> dict:
    return json.loads(result.body())


# -- configuration --------------------------------------------------------
def test_loopback_defaults_are_safe():
    config = ApiConfig()
    assert config.host == "127.0.0.1"
    assert config.requires_auth is False
    assert config.max_batch_size >= 1
    described = config.describe()
    assert described["auth"] == "disabled (loopback only)"


def test_binding_a_network_interface_requires_a_key():
    with pytest.raises(ApiConfigError, match="without an API key"):
        ApiConfig(host="0.0.0.0")
    with pytest.raises(ApiConfigError, match="without an API key"):
        ApiConfig(host="192.168.1.10")
    assert ApiConfig(host="0.0.0.0", api_key="a-sufficiently-long-key").requires_auth


def test_short_api_keys_are_refused_because_they_look_like_security():
    with pytest.raises(ApiConfigError, match="at least 16"):
        ApiConfig(api_key="short")


def test_config_validation_names_the_problem():
    for kwargs, needle in [
        ({"port": 70000}, "port must be"),
        ({"max_body_bytes": 10}, "max_body_bytes"),
        ({"max_batch_size": 0}, "max_batch_size"),
        ({"max_concurrent_requests": 0}, "max_concurrent_requests"),
        ({"request_timeout_seconds": 0}, "request_timeout_seconds"),
        ({"max_sessions": 0}, "max_sessions"),
        ({"host": ""}, "host must be"),
    ]:
        with pytest.raises(ApiConfigError) as excinfo:
            ApiConfig(**kwargs)
        assert needle in str(excinfo.value)


def test_api_key_is_not_in_the_representation():
    config = ApiConfig(api_key="a-sufficiently-long-key")
    assert "a-sufficiently-long-key" not in repr(config)
    assert "a-sufficiently-long-key" not in json.dumps(config.describe())


def test_config_from_env_with_explicit_arguments_winning(monkeypatch):
    monkeypatch.setenv("JEVKIT_API_KEY", "environment-key-value")
    monkeypatch.setenv("JEVKIT_PORT", "9099")
    config = ApiConfig.from_env()
    assert config.port == 9099
    assert config.api_key == "environment-key-value"
    assert ApiConfig.from_env(port=9100).port == 9100
    monkeypatch.setenv("JEVKIT_PORT", "not-a-port")
    with pytest.raises(ApiConfigError, match="JEVKIT_PORT"):
        ApiConfig.from_env()


# -- contract -------------------------------------------------------------
def test_every_route_in_the_specification_exists():
    assert {f"{method} {template}" for method, template in ROUTES} == {
        "POST /v1/decide",
        "POST /v1/decide/batch",
        "POST /v1/sessions",
        "POST /v1/sessions/{session_id}/events",
        "GET /v1/sessions/{session_id}/state",
        "DELETE /v1/sessions/{session_id}",
        "POST /v1/knowledge/update",
        "GET /v1/models",
        "POST /v1/systemone",
        "GET /v1/health",
        "GET /v1/metrics",
    }


def test_the_systemone_route_is_not_reachable_unless_it_was_asked_for(api):
    assert api.handle("POST", "/v1/systemone", b'{"model": "x", "state": "y"}').status == 404
    assert "POST /v1/systemone" not in api.routes()
    assert "POST /v1/decide" in api.routes()


def test_decide_returns_the_structured_contract(api):
    result = api.handle("POST", "/v1/decide", _body(question="my card was stolen", choices=LABELS))
    assert result.status == 200
    payload = _decode(result)
    assert payload["decision"] in LABELS
    assert set(payload["probabilities"]) == set(LABELS)
    assert 0.0 <= payload["confidence"] <= 1.0
    assert payload["schema_version"] == "1.0"
    assert dict(result.headers)["X-Model-Version"] == payload["model_version"]
    # deterministic serialisation: identical requests produce identical bytes
    again = api.handle(
        "POST", "/v1/decide", _body(question="my card was stolen", choices=LABELS)
    )
    assert json.loads(again.body())["probabilities"] == payload["probabilities"]


def test_decide_reports_validation_issues_rather_than_a_400(api):
    result = api.handle("POST", "/v1/decide", _body(question="x", choices=["ONLY_ONE"]))
    assert result.status == 422
    payload = _decode(result)
    assert payload["error"]["code"] == "SCHEMA_VALIDATION_FAILED"
    assert payload["error"]["issues"][0]["field"] == "choices"
    assert payload["error"]["http_status"] == 422


def test_unknown_request_fields_are_refused(api):
    result = api.handle(
        "POST",
        "/v1/decide",
        _body(question="x", choices=LABELS, temperature=0.5),
    )
    assert result.status == 422
    issues = _decode(result)["error"]["issues"]
    assert any(issue["field"] == "temperature" for issue in issues)


@pytest.mark.parametrize(
    ("body", "status", "needle"),
    [
        (b"", 400, "empty"),
        (b"{not json", 400, "not valid JSON"),
        (b'"a string"', 400, "must be a JSON object"),
        (b"[]", 400, "must be a JSON object"),
    ],
)
def test_body_problems_are_typed(api, body, status, needle):
    result = api.handle("POST", "/v1/decide", body)
    assert result.status == status
    payload = _decode(result)
    assert payload["error"]["code"] == "INVALID_REQUEST"
    assert needle in payload["error"]["message"]


def test_body_over_the_limit_is_refused_before_parsing(api):
    oversized = b'{"question": "' + b"x" * (api.config.max_body_bytes + 1) + b'"}'
    result = api.handle("POST", "/v1/decide", oversized)
    assert result.status == 413
    assert _decode(result)["error"]["code"] == "PAYLOAD_TOO_LARGE"
    assert api.metrics.snapshot()["rejections"]["body_too_large"] >= 1


def test_unknown_route_and_wrong_method(api):
    missing = api.handle("GET", "/v1/nothing")
    assert missing.status == 404
    assert _decode(missing)["error"]["code"] == "NOT_FOUND"

    wrong = api.handle("GET", "/v1/decide")
    assert wrong.status == 405
    assert dict(wrong.headers)["Allow"] == "OPTIONS, POST"

    options = api.handle("OPTIONS", "/v1/decide")
    assert options.status == 204


def test_batch_endpoint_handles_limits_and_indexed_errors(api):
    ok = api.handle(
        "POST",
        "/v1/decide/batch",
        _body(
            requests=[
                {"question": "my card was stolen", "choices": LABELS},
                {"question": "reset my password", "choices": LABELS},
            ]
        ),
    )
    assert ok.status == 200
    payload = _decode(ok)
    assert payload["count"] == 2
    assert len(payload["responses"]) == 2

    too_many = api.handle(
        "POST",
        "/v1/decide/batch",
        _body(requests=[{"question": "x", "choices": LABELS}] * (api.config.max_batch_size + 1)),
    )
    assert too_many.status == 413

    empty = api.handle("POST", "/v1/decide/batch", _body(requests=[]))
    assert empty.status == 400

    indexed = api.handle(
        "POST",
        "/v1/decide/batch",
        _body(
            requests=[
                {"question": "fine", "choices": LABELS},
                {"question": "nope", "choices": ["ONE"]},
            ]
        ),
    )
    assert indexed.status == 422
    assert _decode(indexed)["error"]["message"].startswith("requests[1]")

    unknown_key = api.handle("POST", "/v1/decide/batch", b'{"inputs": []}')
    assert unknown_key.status == 422


# -- auth -----------------------------------------------------------------
def test_auth_is_enforced_when_a_key_is_configured(bundle_directory):
    api = DecisionApi.from_bundle(
        bundle_directory, config=ApiConfig(api_key="a-sufficiently-long-key")
    )
    request = _body(question="my card was stolen", choices=LABELS)

    anonymous = api.handle("POST", "/v1/decide", request)
    assert anonymous.status == 401
    assert dict(anonymous.headers)["WWW-Authenticate"] == "Bearer"
    assert "Bearer" in _decode(anonymous)["error"]["message"]

    wrong_scheme = api.handle(
        "POST", "/v1/decide", request, {"Authorization": "Basic abc"}
    )
    assert wrong_scheme.status == 401

    wrong_token = api.handle(
        "POST", "/v1/decide", request, {"Authorization": "Bearer not-the-key-at-all"}
    )
    assert wrong_token.status == 401
    assert _decode(wrong_token)["error"]["message"] == "the supplied token is not valid"

    allowed = api.handle(
        "POST", "/v1/decide", request, {"Authorization": "Bearer a-sufficiently-long-key"}
    )
    assert allowed.status == 200

    # a liveness probe must work before a credential is available
    assert api.handle("GET", "/v1/health").status == 200
    assert api.handle("GET", "/v1/models").status == 401


# -- sessions -------------------------------------------------------------
def test_session_lifecycle(api):
    created = api.handle("POST", "/v1/sessions", b'{"session_id": "s-unit"}')
    assert created.status == 201
    assert _decode(created)["session_id"] == "s-unit"

    event = api.handle(
        "POST",
        "/v1/sessions/s-unit/events",
        _body(
            text="The claim amount is AUD 4,500 and the policy expired on 2026-01-02.",
            source_id="claim-form",
            authority=5,
        ),
    )
    assert event.status == 200
    update = _decode(event)
    subjects = {fact["subject"] for fact in update["facts_added"]}
    assert "claim_amount" in subjects
    assert all(fact["source_id"] == "claim-form" for fact in update["facts_added"])

    state = api.handle("GET", "/v1/sessions/s-unit/state")
    assert state.status == 200
    assert _decode(state)["facts"]

    deleted = api.handle("DELETE", "/v1/sessions/s-unit")
    assert deleted.status == 200
    assert _decode(deleted)["deleted"] is True

    gone = api.handle("GET", "/v1/sessions/s-unit/state")
    assert gone.status == 404
    assert _decode(gone)["error"]["code"] == "SESSION_NOT_FOUND"


def test_session_events_require_text(api):
    api.handle("POST", "/v1/sessions", b'{"session_id": "s-empty"}')
    result = api.handle("POST", "/v1/sessions/s-empty/events", b'{"text": "   "}')
    assert result.status == 422
    assert _decode(result)["error"]["issues"][0]["field"] == "text"
    unknown = api.handle(
        "POST", "/v1/sessions/s-empty/events", b'{"text": "x", "window": 4}'
    )
    assert unknown.status == 422
    api.handle("DELETE", "/v1/sessions/s-empty")


def test_session_events_carry_correction_semantics(api):
    api.handle("POST", "/v1/sessions", b'{"session_id": "s-correct"}')
    first = api.handle(
        "POST",
        "/v1/sessions/s-correct/events",
        _body(text="The claim amount is AUD 4,500.", source_id="form", authority=1),
    )
    assert first.status == 200
    second = api.handle(
        "POST",
        "/v1/sessions/s-correct/events",
        _body(text="The claim amount is AUD 6,000.", source_id="assessor", authority=3),
    )
    update = _decode(second)
    assert update["corrections"]
    # a higher-authority source replaces the previous value; the store records why
    assert update["corrections"][0]["reason"] == "authority"
    state = _decode(api.handle("GET", "/v1/sessions/s-correct/state"))
    amounts = [
        fact["value"]["amount"] for fact in state["facts"] if fact["subject"] == "claim_amount"
    ]
    assert amounts == ["6000.00"]
    api.handle("DELETE", "/v1/sessions/s-correct")


def test_session_limit_is_a_typed_refusal(bundle_directory):
    api = DecisionApi.from_bundle(bundle_directory, config=ApiConfig(max_sessions=1))
    assert api.handle("POST", "/v1/sessions", b"{}").status == 201
    refused = api.handle("POST", "/v1/sessions", b"{}")
    assert refused.status == 429
    assert _decode(refused)["error"]["code"] == "RATE_LIMITED"


def test_persistent_sessions_survive_a_new_process(bundle_directory, tmp_path):
    path = str(tmp_path / "sessions.db")
    config = ApiConfig(sessions_path=path)
    first = DecisionApi.from_bundle(bundle_directory, config=config)
    first.handle("POST", "/v1/sessions", b'{"session_id": "s-restart"}')
    first.handle(
        "POST",
        "/v1/sessions/s-restart/events",
        _body(text="The claim amount is AUD 4,500.", source_id="form"),
    )
    second = DecisionApi.from_bundle(bundle_directory, config=config)
    state = second.handle("GET", "/v1/sessions/s-restart/state")
    assert state.status == 200
    assert any(
        fact["subject"] == "claim_amount" for fact in _decode(state)["facts"]
    )


# -- knowledge ------------------------------------------------------------
def test_knowledge_updates_are_refused_without_a_store(api):
    result = api.handle("POST", "/v1/knowledge/update", b'{"action": "status"}')
    assert result.status == 403
    assert "compiled-knowledge store is not configured" in _decode(result)["error"]["message"]


def test_knowledge_updates_activate_compiled_versions(bundle_directory, tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    api = DecisionApi.from_bundle(
        bundle_directory, config=ApiConfig(knowledge_directory=str(knowledge))
    )
    status = api.handle("POST", "/v1/knowledge/update", b'{"action": "status"}')
    assert status.status == 200
    assert _decode(status)["active_version"] is None
    assert _decode(status)["versions"] == []

    unknown = api.handle(
        "POST", "/v1/knowledge/update", b'{"action": "activate", "version": 999}'
    )
    assert unknown.status == 409
    assert _decode(unknown)["error"]["code"] == "KNOWLEDGE_VERSION_UNKNOWN"

    bad_action = api.handle("POST", "/v1/knowledge/update", b'{"action": "write"}')
    assert bad_action.status == 400


def test_no_hand_authored_facts_are_accepted(bundle_directory, tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    api = DecisionApi.from_bundle(
        bundle_directory, config=ApiConfig(knowledge_directory=str(knowledge))
    )
    result = api.handle(
        "POST",
        "/v1/knowledge/update",
        _body(action="add_facts", facts=[{"subject": "claim_limit", "value": 1000}]),
    )
    assert result.status == 403
    payload = _decode(result)
    assert payload["error"]["issues"][0]["field"] == "facts"
    assert "provenance" in payload["error"]["message"]
    assert "jevkit knowledge compile" in payload["error"]["message"]


# -- metadata -------------------------------------------------------------
def test_models_reports_what_this_deployment_is_not(api):
    result = api.handle("GET", "/v1/models")
    assert result.status == 200
    payload = _decode(result)
    assert payload["model_version"].startswith("jevkit-1.0-")
    assert payload["head"]["mode"] == "single_label"
    assert payload["calibration"]["fitted"] is True
    limitations = " ".join(payload["limitations"])
    assert "not UltraBERT" in limitations


def test_health_is_small_and_does_not_leak_the_configuration(api):
    payload = _decode(api.handle("GET", "/v1/health"))
    assert payload["status"] == "ok"
    assert payload["model_version"].startswith("jevkit-1.0-")
    assert "calibration" not in payload
    assert "encoder" not in payload


def test_metrics_are_prometheus_text_without_invented_quantiles(api):
    api.handle("GET", "/v1/health")
    result = api.handle("GET", "/v1/metrics")
    assert result.status == 200
    assert result.content_type.startswith("text/plain")
    text = result.text or ""
    assert 'jevkit_http_requests_total{endpoint="/v1/health",status="2xx"}' in text
    assert "jevkit_decisions_total" in text
    assert "jevkit_sessions_active" in text
    # a summary cannot produce quantiles; claiming them would be a lie
    assert "quantile=" not in text


def test_metrics_snapshot_is_json_serialisable(api):
    api.handle("GET", "/v1/models")
    snapshot = api.metrics.snapshot(engine=api.engine)
    json.dumps(snapshot)
    assert snapshot["request_duration_seconds"]["count"] >= 1
    assert "engine" in snapshot


# -- failure handling -----------------------------------------------------
def test_an_unexpected_failure_does_not_leak_internals(api, monkeypatch):
    def explode(request):
        raise RuntimeError("secret internal detail: /etc/passwd")

    monkeypatch.setattr(api.engine, "decide", explode)
    result = api.handle("POST", "/v1/decide", _body(question="x", choices=LABELS))
    assert result.status == 500
    message = _decode(result)["error"]["message"]
    assert "secret internal detail" not in message
    assert _decode(result)["error"]["code"] == "INTERNAL_ERROR"
