from __future__ import annotations

import socket

import pytest

from jev_kit.offline import NetworkAccessBlocked, OfflineGuard, offline_mode


def test_socket_connect_is_blocked_and_recorded() -> None:
    with offline_mode() as guard:
        with pytest.raises(NetworkAccessBlocked, match="offline"):
            socket.socket().connect(("example.com", 80))
    assert guard.attempts
    assert "example.com" in guard.attempts[0]


def test_dns_lookup_is_blocked() -> None:
    with offline_mode() as guard:
        with pytest.raises(NetworkAccessBlocked, match="DNS"):
            socket.getaddrinfo("huggingface.co", 443)
    assert any("getaddrinfo" in attempt for attempt in guard.attempts)


def test_create_connection_is_blocked() -> None:
    with pytest.raises(NetworkAccessBlocked):
        with offline_mode():
            socket.create_connection(("example.com", 443))


def test_sockets_work_again_after_the_guard_exits() -> None:
    original = socket.create_connection
    with offline_mode():
        assert socket.create_connection is not original
    assert socket.create_connection is original
    # a local listening socket still works, which is how the API and the
    # acceptance harness talk to each other while the guard is active for egress
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    server.close()


def test_guard_can_be_used_directly() -> None:
    guard = OfflineGuard()
    with guard:
        with pytest.raises(NetworkAccessBlocked):
            socket.socket().connect_ex(("example.com", 80))
    assert guard.attempts == ["connect_ex(('example.com', 80))"]


def test_loopback_is_allowed_so_the_local_api_works() -> None:
    with offline_mode() as guard:
        address = socket.getaddrinfo("127.0.0.1", 8080)
        assert address
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        client = socket.socket()
        client.connect(("127.0.0.1", port))
        connection, _ = server.accept()
        connection.close()
        client.close()
        server.close()
    assert guard.attempts == []
