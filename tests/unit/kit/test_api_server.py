"""The socket layer: limits, headers and shutdown, over real HTTP.

These tests open a port on loopback. They exist because the handler tests cannot
prove that ``Content-Length`` is enforced before the body is read, that the
connection is closed cleanly, or that the offline guard still allows a local
client to reach the API.
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request

import pytest

from jevkit.api import ApiConfig, DecisionApi, RunningServer
from jevkit.offline import OfflineGuard

LABELS = ["FRAUD", "PAYMENTS", "GENERAL_SUPPORT"]


@pytest.fixture()
def running(bundle_directory):
    api = DecisionApi.from_bundle(
        bundle_directory, config=ApiConfig(host="127.0.0.1", port=0)
    )
    with RunningServer(api, api.config) as server:
        server.wait_until_ready()
        yield server


def _request(server, method, path, payload=None, headers=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(server.url + path, data=data, method=method)
    request.add_header("Content-Type", "application/json")
    for name, value in (headers or {}).items():
        request.add_header(name, value)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def test_health_and_decide_over_http(running):
    status, headers, body = _request(running, "GET", "/v1/health")
    assert status == 200
    assert headers["Content-Type"].startswith("application/json")
    assert json.loads(body)["status"] == "ok"

    status, headers, body = _request(
        running, "POST", "/v1/decide", {"question": "my card was stolen", "choices": LABELS}
    )
    assert status == 200
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Cache-Control"] == "no-store"
    assert json.loads(body)["decision"] in LABELS


def test_head_returns_headers_without_a_body(running):
    status, headers, body = _request(running, "HEAD", "/v1/health")
    assert status == 200
    assert body == b""
    assert int(headers["Content-Length"]) > 0


def test_unsupported_method_is_a_contract_error_not_an_html_page(running):
    status, headers, body = _request(running, "PUT", "/v1/decide", {})
    assert status == 405
    assert headers["Allow"] == "OPTIONS, POST"
    payload = json.loads(body)
    assert payload["error"]["code"] == "METHOD_NOT_ALLOWED"


def test_content_length_is_checked_before_the_body_is_read(running):
    limit = running.server.config.max_body_bytes
    connection = socket.create_connection(running.address, timeout=5)
    try:
        connection.sendall(
            b"POST /v1/decide HTTP/1.1\r\n"
            b"Host: localhost\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: " + str(limit + 1).encode() + b"\r\n\r\n"
        )
        # deliberately send no body: the server refuses on the header, answers and
        # closes instead of waiting for bytes it has already decided to reject
        response = b""
        while True:  # read until the server closes the connection
            chunk = connection.recv(4096)
            if not chunk:
                break
            response += chunk
    finally:
        connection.close()
    assert response.startswith(b"HTTP/1.1 413")
    assert b"PAYLOAD_TOO_LARGE" in response
    assert b"Connection: close" in response


def test_chunked_bodies_are_refused_rather_than_read_unbounded(running):
    connection = socket.create_connection(running.address, timeout=5)
    try:
        connection.sendall(
            b"POST /v1/decide HTTP/1.1\r\n"
            b"Host: localhost\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n"
        )
        response = connection.recv(4096)
    finally:
        connection.close()
    assert response.startswith(b"HTTP/1.1 400")
    assert b"Content-Length" in response


def test_concurrency_limit_refuses_instead_of_queueing(running):
    # take every slot, then ask for one more
    acquired = [
        running.server.slots.acquire(blocking=False)
        for _ in range(running.server.config.max_concurrent_requests)
    ]
    assert all(acquired)
    try:
        status, _, body = _request(running, "GET", "/v1/models")
        assert status == 429
        assert json.loads(body)["error"]["code"] == "RATE_LIMITED"
    finally:
        for _ in acquired:
            running.server.slots.release()


def test_the_api_works_under_the_offline_guard(running):
    """The whole point of allowing loopback: a guarded run can still serve."""

    with OfflineGuard(allow_loopback=True):
        status, _, body = _request(running, "GET", "/v1/health")
    assert status == 200
    assert json.loads(body)["status"] == "ok"


def test_bind_failure_is_a_configuration_error(bundle_directory, running):
    from jevkit.api.config import ApiConfigError
    from jevkit.api.server import build_server

    api = DecisionApi.from_bundle(
        bundle_directory,
        config=ApiConfig(host=running.address[0], port=running.address[1]),
    )
    with pytest.raises(ApiConfigError, match="cannot bind"):
        build_server(api)


def test_unknown_host_port_zero_reports_the_bound_port(bundle_directory):
    api = DecisionApi.from_bundle(
        bundle_directory, config=ApiConfig(host="127.0.0.1", port=0)
    )
    with RunningServer(api, api.config) as server:
        server.wait_until_ready()
        host, port = server.address
        assert host == "127.0.0.1"
        assert port > 0
        assert server.url.endswith(f":{port}")


# -- the SystemOne contract over a socket (JEV-029) -----------------------
@pytest.fixture()
def systemone_server(bundle_directory):
    api = DecisionApi.from_bundle(
        bundle_directory,
        config=ApiConfig(host="127.0.0.1", port=0, systemone=True),
    )
    with RunningServer(api, api.config) as server:
        server.wait_until_ready()
        yield server


def _systemone_body(state: str, criteria) -> dict:
    return {
        "model": "jevkit-latest",
        "state": state,
        "questions": {
            "topic": {
                "type": "choice",
                "instructions": "What is this message about?",
                "criteria": criteria,
            }
        },
    }


def test_a_systemone_client_gets_an_answer_over_http(systemone_server):
    status, headers, body = _request(
        systemone_server,
        "POST",
        "/v1/systemone",
        _systemone_body(
            "my card was stolen", {label: f"about {label}" for label in LABELS}
        ),
    )
    assert status == 200
    assert headers["X-Model-Version"].startswith("jevkit-1.0-")
    payload = json.loads(body)
    assert payload["answers"]["topic"]["type"] == "choice"
    assert set(payload["usage"]) == {"input_tokens", "output_tokens"}


def test_the_model_list_answers_a_jev_client_over_http(systemone_server):
    status, _, body = _request(systemone_server, "GET", "/v1/models")
    assert status == 200
    entries = json.loads(body)["models"]
    assert len(entries) == 1
    assert entries[0]["name"].startswith("jevkit-1.0-")
    assert len(entries[0]["release_date"]) == 10


def test_a_question_the_model_cannot_answer_keeps_the_contracts_error_shape(
    systemone_server,
):
    status, _, body = _request(
        systemone_server,
        "POST",
        "/v1/systemone",
        _systemone_body("my card was stolen", {"theft": "a stolen card"}),
    )
    assert status == 422
    detail = json.loads(body)["detail"]
    assert detail[0]["type"] == "value_error"
    assert "trained on" in detail[0]["msg"]


def test_the_contract_is_not_on_the_socket_unless_it_was_enabled(running):
    status, _, _ = _request(
        running, "POST", "/v1/systemone", _systemone_body("x", {"a": "b"})
    )
    assert status == 404
