"""Operational performance metrics (SPECS.md §9.2).

Latency percentiles, throughput, memory, footprint and a cost model. Energy per
decision is *not* measured here: there is no portable, unprivileged way to read
it, and inventing a number would be worse than reporting ``None``.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any


class MetricError(ValueError):
    """Raised when a metric cannot be computed from the available evidence."""


def percentile(values: Sequence[float], quantile: float) -> float:
    """Linear-interpolation percentile (the definition latency dashboards use)."""

    if not values:
        raise MetricError("percentile is undefined for an empty series")
    if not 0.0 <= quantile <= 1.0:
        raise MetricError("quantile must be between 0 and 1")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


@dataclass(frozen=True, slots=True)
class LatencySummary:
    count: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    max_ms: float
    throughput_per_second: float

    @classmethod
    def from_samples(cls, samples_ms: Sequence[float], *, wall_seconds: float | None = None) -> LatencySummary:
        if not samples_ms:
            raise MetricError("latency summary is undefined for an empty series")
        total_seconds = wall_seconds if wall_seconds is not None else sum(samples_ms) / 1000.0
        return cls(
            count=len(samples_ms),
            p50_ms=round(percentile(samples_ms, 0.50), 3),
            p95_ms=round(percentile(samples_ms, 0.95), 3),
            p99_ms=round(percentile(samples_ms, 0.99), 3),
            mean_ms=round(sum(samples_ms) / len(samples_ms), 3),
            max_ms=round(max(samples_ms), 3),
            throughput_per_second=round(len(samples_ms) / total_seconds, 3) if total_seconds else 0.0,
        )

    def to_dict(self) -> dict[str, float | int]:
        return {
            "count": self.count,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "mean_ms": self.mean_ms,
            "max_ms": self.max_ms,
            "throughput_per_second": self.throughput_per_second,
        }


def time_calls(call: Callable[[], Any], repeats: int = 1) -> list[float]:
    """Time ``call`` ``repeats`` times, returning per-call milliseconds."""

    if repeats < 1:
        raise MetricError("repeats must be >= 1")
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        call()
        samples.append((time.perf_counter() - started) * 1000.0)
    return samples


def peak_rss_mb() -> float:
    """Peak resident set size of this process, in MiB."""

    try:
        import resource
    except ImportError:  # pragma: no cover - non-POSIX
        return 0.0
    # ru_maxrss is KiB on Linux and bytes on macOS.
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024 if _is_linux() else 1024 * 1024
    return round(value / divisor, 2)


def directory_footprint_mb(path: str) -> float:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:  # pragma: no cover - race with a deleted file
                continue
    return round(total / (1024 * 1024), 3)


@dataclass(frozen=True, slots=True)
class CostModel:
    """Cost per million decisions from *the customer's own* assumptions.

    SPECS.md §38 asks for a comparison against external API pricing using local
    infrastructure assumptions, not vendor list prices baked into the code.
    """

    monthly_decisions: int
    api_price_per_1k_usd: float
    local_decisions_per_second: float
    local_hourly_cost_usd: float
    utilisation: float = 0.5

    def validate(self) -> None:
        if self.monthly_decisions <= 0:
            raise MetricError("monthly_decisions must be positive")
        if not 0 < self.utilisation <= 1:
            raise MetricError("utilisation must be in (0, 1]")
        if self.local_decisions_per_second <= 0:
            raise MetricError("local_decisions_per_second must be positive")

    @property
    def api_monthly_usd(self) -> float:
        self.validate()
        return round(self.monthly_decisions / 1000 * self.api_price_per_1k_usd, 2)

    @property
    def local_monthly_usd(self) -> float:
        self.validate()
        seconds = self.monthly_decisions / self.local_decisions_per_second / self.utilisation
        return round(seconds / 3600 * self.local_hourly_cost_usd, 2)

    @property
    def monthly_difference_usd(self) -> float:
        return round(self.api_monthly_usd - self.local_monthly_usd, 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "monthly_decisions": self.monthly_decisions,
            "api_price_per_1k_usd": self.api_price_per_1k_usd,
            "local_decisions_per_second": self.local_decisions_per_second,
            "local_hourly_cost_usd": self.local_hourly_cost_usd,
            "utilisation": self.utilisation,
            "api_monthly_usd": self.api_monthly_usd,
            "local_monthly_usd": self.local_monthly_usd,
            "monthly_difference_usd": self.monthly_difference_usd,
            "energy_joules_per_decision": None,
            "excludes": [
                "training",
                "engineering",
                "storage",
                "minimum server uptime",
                "maintenance",
            ],
        }


@dataclass(frozen=True, slots=True)
class OperationalReport:
    latency: LatencySummary
    peak_ram_mb: float
    model_footprint_mb: float
    knowledge_footprint_mb: float
    cost: CostModel | None = None
    hardware: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "latency": self.latency.to_dict(),
            "peak_ram_mb": self.peak_ram_mb,
            "model_footprint_mb": self.model_footprint_mb,
            "knowledge_footprint_mb": self.knowledge_footprint_mb,
            "hardware": dict(self.hardware),
        }
        if self.cost is not None:
            payload["cost"] = self.cost.to_dict()
        return payload


def _is_linux() -> bool:
    return os.uname().sysname == "Linux" if hasattr(os, "uname") else False


__all__ = [
    "CostModel",
    "LatencySummary",
    "MetricError",
    "OperationalReport",
    "directory_footprint_mb",
    "peak_rss_mb",
    "percentile",
    "time_calls",
]
