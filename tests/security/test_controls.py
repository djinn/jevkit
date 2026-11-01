"""Security controls, tested as controls rather than as documentation (SPECS.md §30).

The distinction matters. "No outbound connections in offline mode" is a table row
until something makes a connection fail; "credentials are not logged" is a promise
until someone prints the object. Each test here exercises the mechanism that
enforces the claim, and asserts the failure mode - a refused connection, a refused
startup, an absent secret - rather than the presence of a setting.
"""

from __future__ import annotations

import csv
import json
import os
import socket

import pytest

from jev_contracts.netguard import LOCAL_HOSTS, NetworkAccessBlocked, OfflineGuard, offline_mode
from jev_kit.cli.main import main

# -- network isolation -----------------------------------------------------
def test_a_public_address_cannot_be_connected_to():
    with offline_mode() as guard:
        with pytest.raises(NetworkAccessBlocked, match="offline"):
            socket.socket().connect(("example.com", 443))
    assert guard.attempts == ["connect(('example.com', 443))"]


def test_connect_ex_is_blocked_too():
    with offline_mode() as guard:
        with pytest.raises(NetworkAccessBlocked):
            socket.socket().connect_ex(("203.0.113.7", 80))
    assert guard.attempts and guard.attempts[0].startswith("connect_ex(")


def test_create_connection_is_blocked():
    with offline_mode() as guard:
        with pytest.raises(NetworkAccessBlocked):
            socket.create_connection(("example.com", 443), timeout=0.1)
    assert guard.attempts


def test_dns_resolution_is_blocked_because_a_name_can_be_a_channel():
    with offline_mode() as guard:
        with pytest.raises(NetworkAccessBlocked, match="DNS"):
            socket.getaddrinfo("telemetry.example.com", 443)
    assert guard.attempts == ["getaddrinfo('telemetry.example.com')"]


def test_loopback_is_allowed_and_not_recorded():
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    try:
        with offline_mode() as guard:
            client = socket.create_connection(("127.0.0.1", port), timeout=1)
            client.close()
        assert guard.attempts == []
    finally:
        listener.close()


def test_strict_mode_blocks_loopback_as_well():
    with pytest.raises(NetworkAccessBlocked):
        with offline_mode(allow_loopback=False):
            socket.create_connection(("127.0.0.1", 9), timeout=0.1)


def test_the_guard_restores_the_socket_module_on_exit():
    connect = socket.socket.connect
    create_connection = socket.create_connection
    getaddrinfo = socket.getaddrinfo

    with offline_mode():
        assert socket.socket.connect is not connect

    assert socket.socket.connect is connect
    assert socket.create_connection is create_connection
    assert socket.getaddrinfo is getaddrinfo


def test_nested_guards_leave_the_outer_guard_enforcing():
    with offline_mode() as outer:
        with offline_mode() as inner:
            with pytest.raises(NetworkAccessBlocked):
                socket.create_connection(("example.com", 443), timeout=0.1)
        assert inner.attempts
        # The inner guard is gone; the outer one is still in force.
        with pytest.raises(NetworkAccessBlocked):
            socket.create_connection(("example.com", 443), timeout=0.1)
    assert outer.attempts


def test_the_guard_is_an_actual_guard_not_a_policy_object():
    """The first version patched ``socket.connect`` - an attribute that does not
    exist - and blocked nothing. Printing a policy would have passed that test."""

    with pytest.raises(NetworkAccessBlocked):
        with offline_mode():
            probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                probe.connect(("198.51.100.9", 443))
            finally:
                probe.close()


def test_localhost_names_are_the_documented_set():
    assert LOCAL_HOSTS == {"127.0.0.1", "::1", "localhost", "0.0.0.0"}


# -- credentials -----------------------------------------------------------
@pytest.fixture(scope="module")
def bundle(tmp_path_factory) -> str:
    root = tmp_path_factory.mktemp("security-project")
    project = root / "claims"
    assert main(["init", "claims", "--directory", str(project)]) == 0
    source = root / "claims.csv"
    rows = ["question,label"]
    for label in ("FRAUD", "PAYMENTS"):
        rows += [f"question about {label} number {index},{label}" for index in range(24)]
    source.write_text("\n".join(rows) + "\n", encoding="utf-8")
    assert main(["-C", str(project), "data", "import", str(source)]) == 0
    assert main(["-C", str(project), "data", "split"]) == 0
    assert main(["-C", str(project), "train"]) == 0
    assert main(["-C", str(project), "export", "--output", str(root / "dist")]) == 0
    return str(root / "dist")


def test_the_api_key_never_appears_in_repr_or_describe():
    from jev_kit.api.config import ApiConfig

    secret = "correct-horse-battery-staple"
    config = ApiConfig(api_key=secret)

    assert secret not in repr(config)
    assert secret not in json.dumps(config.describe())
    assert config.describe()["auth"].startswith("bearer token required")
    # ...and the key is still there for the comparison that needs it.
    assert config.api_key == secret


def test_a_short_bearer_token_is_refused_because_it_only_looks_like_protection():
    from jev_kit.api.config import ApiConfig, ApiConfigError

    with pytest.raises(ApiConfigError, match="at least 16"):
        ApiConfig(api_key="hunter2")


def test_binding_off_loopback_without_a_key_is_refused():
    from jev_kit.api.config import ApiConfig, ApiConfigError

    with pytest.raises(ApiConfigError, match="without an API key"):
        ApiConfig(host="0.0.0.0")


def test_a_wrong_token_is_rejected_and_the_challenge_says_what_is_expected(bundle):
    from jev_kit.api.app import DecisionApi
    from jev_kit.api.config import ApiConfig

    api = DecisionApi.from_bundle(bundle, config=ApiConfig(api_key="a-long-enough-token"))
    request = json.dumps({"question": "where is my refund?", "choices": ["FRAUD", "PAYMENTS"]})
    body = request.encode()

    assert api.handle("POST", "/v1/decide", body).status == 401
    wrong = api.handle("POST", "/v1/decide", body, {"Authorization": "Bearer a-long-enough-tokeX"})
    assert wrong.status == 401
    challenge = dict(wrong.headers).get("WWW-Authenticate")
    assert challenge and "Bearer" in challenge

    good = api.handle("POST", "/v1/decide", body, {"Authorization": "Bearer a-long-enough-token"})
    assert good.status == 200


def test_health_is_reachable_without_a_credential_and_says_nothing_sensitive(bundle):
    from jev_kit.api.app import DecisionApi
    from jev_kit.api.config import ApiConfig

    secret = "a-long-enough-token"
    api = DecisionApi.from_bundle(bundle, config=ApiConfig(api_key=secret))
    result = api.handle("GET", "/v1/health")

    assert result.status == 200
    payload = json.dumps(result.payload)
    assert secret not in payload
    assert set(result.payload) <= {
        "status",
        "model_version",
        "uptime_seconds",
        "sessions",
        "knowledge_version",
        "engine",
    }


def test_metrics_neither_leak_the_key_nor_invent_quantiles(bundle):
    from jev_kit.api.app import DecisionApi
    from jev_kit.api.config import ApiConfig

    secret = "a-long-enough-token"
    api = DecisionApi.from_bundle(bundle, config=ApiConfig(api_key=secret))
    text = api.handle("GET", "/v1/metrics", headers={"Authorization": f"Bearer {secret}"}).text
    assert text and secret not in text
    assert "jev_latency_p95" not in text


# -- calculation safety ----------------------------------------------------
def test_calculations_cannot_execute_code():
    from jev_kit.calculations import CalculationEngine, CalculationError

    engine = CalculationEngine()
    for expression in (
        "__import__('os').system('id')",
        "os.system('id')",
        "open('/etc/passwd').read()",
        "claim_amount.__class__",
        "lambda: 1",
    ):
        with pytest.raises(CalculationError):
            engine.define("attack", expression)


def test_calculations_refuse_a_division_by_zero_instead_of_returning_infinity():
    from jev_kit.calculations import CalculationEngine, CalculationError

    engine = CalculationEngine()
    engine.set("numerator", 10)
    engine.set("denominator", 0)
    engine.define("ratio", "numerator / denominator")

    with pytest.raises(CalculationError, match="zero|divis"):
        engine.value("ratio")


# -- distribution integrity ------------------------------------------------
def test_a_checksum_file_cannot_point_outside_the_bundle(tmp_path):
    from jev_kit.export.offline import verify_offline_bundle

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "manifest.json").write_text(json.dumps({"format": "jev-offline-bundle/1"}), "utf-8")
    (bundle / "checksums.sha256").write_text(
        f"{'0' * 64}  ../../etc/passwd\n", encoding="utf-8"
    )

    result = verify_offline_bundle(str(bundle), check_model=False)
    assert result.ok is False
    assert any("outside the bundle" in problem for problem in result.problems)


def test_telemetry_cannot_be_quietly_enabled(tmp_path):
    """§30 forbids telemetry in version 1. The configuration accepts the switch and
    warns that nothing is transmitted; a telemetry section with an endpoint is not
    even part of the contract, so it cannot be added by copying a blog post."""

    from jev_kit.config import ConfigError, ProjectConfig

    project = tmp_path / "claims"
    assert main(["init", "claims", "--directory", str(project)]) == 0
    config_path = project / "jev.yaml"
    text = config_path.read_text(encoding="utf-8")
    config_path.write_text(
        text.replace("  telemetry: false", "  telemetry: true"), encoding="utf-8"
    )

    from jev_kit.config import load_config

    config = load_config(str(config_path))
    assert any("telemetry" in warning for warning in config.warnings())

    with pytest.raises(ConfigError, match="telemetry"):
        # There is no place in the contract to name a collection endpoint: an
        # unknown top-level section is refused rather than ignored.
        ProjectConfig.from_mapping(
            {**config.to_dict(), "telemetry": {"endpoint": "https://example.com/collect"}}
        )
