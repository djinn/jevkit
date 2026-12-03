"""Offline enforcement shared by Jevkit Bench and Jevkit.

SPECS.md §30 requires zero outbound connections in offline mode, and §36 makes "no
outbound network connections observed" a release-gate item. A policy that lives
only in documentation is not a control, so this module makes the process unable to
connect while the guard is active and records any attempt.

It lives in ``jevkit-contracts`` because both products need it and neither should
depend on the other: the benchmark has to prove an offline run while it measures a
kit deployment, and the kit has to prove it while it serves one. One
implementation means one set of tests.

It is not a sandbox: code that opens a socket through a C extension without going
via the ``socket`` module is out of scope. That is exactly why the certified
deployment story is a container with no network interface, with this guard as the
in-process second line.

The first version of this file patched ``socket.connect`` - an attribute that does
not exist - and silently allowed every real connection. The tests that caught it
are the ones beside this module.
"""

from __future__ import annotations

import socket
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

LOCAL_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "0.0.0.0"})


class NetworkAccessBlocked(RuntimeError):
    """Raised when code attempts to leave the machine during an offline run."""


class OfflineGuard:
    """Context manager that blocks outbound sockets and records attempts.

    Loopback is allowed: the local API, the acceptance harness and the benchmark
    runner all talk to each other over 127.0.0.1, and blocking that would make the
    offline product unusable.
    """

    def __init__(self, *, allow_loopback: bool = True) -> None:
        self.attempts: list[str] = []
        self.allow_loopback = allow_loopback
        self._saved: dict[tuple[Any, str], Any] = {}

    def __enter__(self) -> OfflineGuard:
        guard = self
        original_connect = getattr(socket.socket, "connect")
        original_connect_ex = getattr(socket.socket, "connect_ex")
        original_create_connection = getattr(socket, "create_connection", None)

        def blocked_connect(sock: Any, address: Any, *rest: Any, **kwargs: Any) -> None:
            if guard.allow_loopback and _is_loopback(address):
                return original_connect(sock, address, *rest, **kwargs)
            guard._record("connect", address)
            raise NetworkAccessBlocked(
                "outbound network access is blocked: this run is offline (SPECS.md §30). "
                f"Attempted {address!r}."
            )

        def blocked_connect_ex(sock: Any, address: Any, *rest: Any, **kwargs: Any) -> int:
            if guard.allow_loopback and _is_loopback(address):
                return original_connect_ex(sock, address, *rest, **kwargs)  # type: ignore[no-any-return]
            guard._record("connect_ex", address)
            raise NetworkAccessBlocked(
                f"outbound network access is blocked; attempted {address!r}"
            )

        def blocked_create_connection(address: Any, *rest: Any, **kwargs: Any) -> Any:
            if guard.allow_loopback and _is_loopback(address) and original_create_connection:
                return original_create_connection(address, *rest, **kwargs)
            guard._record("create_connection", address)
            raise NetworkAccessBlocked(
                f"outbound network access is blocked; attempted {address!r}"
            )

        def blocked_getaddrinfo(host: Any, *rest: Any, **kwargs: Any) -> Any:
            if guard.allow_loopback and str(host) in LOCAL_HOSTS:
                return guard._original_getaddrinfo(host, *rest, **kwargs)
            guard._record("getaddrinfo", host)
            raise NetworkAccessBlocked(f"DNS resolution is blocked; attempted {host!r}")

        # connect/connect_ex live on the socket class, not on the module: patching
        # socket.connect would leave every real connection untouched
        self._patch(socket.socket, "connect", blocked_connect)
        self._patch(socket.socket, "connect_ex", blocked_connect_ex)
        self._patch(socket, "create_connection", blocked_create_connection)
        self._original_getaddrinfo = getattr(socket, "getaddrinfo", None)
        self._patch(socket, "getaddrinfo", blocked_getaddrinfo)
        return self

    def __exit__(self, *exc_info: object) -> None:
        for (owner, name), original in self._saved.items():
            setattr(owner, name, original)
        self._saved.clear()

    def _patch(self, owner: Any, name: str, replacement: Any) -> None:
        if not hasattr(owner, name):
            return
        self._saved[(owner, name)] = getattr(owner, name)
        setattr(owner, name, replacement)

    def _record(self, kind: str, target: Any) -> None:
        if self.allow_loopback and _is_loopback(target):
            return
        self.attempts.append(f"{kind}({target!r})")


def _is_loopback(target: Any) -> bool:
    if isinstance(target, tuple) and target:
        host = target[0]
    else:
        host = target
    return str(host) in LOCAL_HOSTS


@contextmanager
def offline_mode(*, allow_loopback: bool = True) -> Iterator[OfflineGuard]:
    guard = OfflineGuard(allow_loopback=allow_loopback)
    with guard:
        yield guard


__all__ = ["LOCAL_HOSTS", "NetworkAccessBlocked", "OfflineGuard", "offline_mode"]
