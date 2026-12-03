"""Offline enforcement, imported from :mod:`jevkit_contracts.netguard`.

Kept as a module in Kit because ``jevkit.offline`` is what the CLI, the acceptance
harness and the API docs refer to; the implementation is shared with Jevkit Bench so
the benchmark and the product cannot disagree about what "offline" means.
"""

from __future__ import annotations

from jevkit_contracts.netguard import (
    LOCAL_HOSTS,
    NetworkAccessBlocked,
    OfflineGuard,
    offline_mode,
)

__all__ = ["LOCAL_HOSTS", "NetworkAccessBlocked", "OfflineGuard", "offline_mode"]
