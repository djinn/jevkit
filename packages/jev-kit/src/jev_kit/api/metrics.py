"""Operational metrics for the local API (``GET /v1/metrics``).

Exposed in Prometheus text format because that is what an operator's scraper
already understands, and because a JSON representation would need a schema of its
own. Two rules:

* nothing here is estimated. Latency is reported as a sum, a count and a maximum
  of what was actually measured; no quantiles are invented from a summary.
* labels are drawn from a fixed set (endpoint template, status class), never from
  the request. A label that can be attacker-controlled turns a metrics endpoint
  into a memory leak.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from ..inference.engine import DecisionEngine

__all__ = ["MetricsRegistry"]


@dataclass
class MetricsRegistry:
    started_at: float = field(default_factory=time.time)
    requests: Counter[tuple[str, str]] = field(default_factory=Counter)
    duration_total: float = 0.0
    duration_max: float = 0.0
    duration_count: int = 0
    rejections: Counter[str] = field(default_factory=Counter)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, endpoint: str, status: int, seconds: float) -> None:
        bucket = _status_class(status)
        with self._lock:
            self.requests[(endpoint, bucket)] += 1
            self.duration_total += seconds
            self.duration_count += 1
            self.duration_max = max(self.duration_max, seconds)

    def record_rejection(self, reason: str) -> None:
        with self._lock:
            self.rejections[reason] += 1

    @property
    def uptime_seconds(self) -> float:
        return round(time.time() - self.started_at, 3)

    def snapshot(self, *, engine: "DecisionEngine | None" = None) -> dict[str, Any]:
        with self._lock:
            requests = dict(sorted(self.requests.items()))
            mean = self.duration_total / self.duration_count if self.duration_count else 0.0
            payload: dict[str, Any] = {
                "uptime_seconds": self.uptime_seconds,
                "requests": [
                    {"endpoint": endpoint, "status": status, "count": count}
                    for (endpoint, status), count in requests.items()
                ],
                "request_duration_seconds": {
                    "count": self.duration_count,
                    "mean": round(mean, 6),
                    "max": round(self.duration_max, 6),
                },
                "rejections": dict(sorted(self.rejections.items())),
            }
        if engine is not None:
            payload["engine"] = engine.stats.to_dict()
        return payload

    def render(self, *, engine: "DecisionEngine | None" = None, extra: dict[str, float] | None = None) -> str:
        lines: list[str] = [
            "# HELP jev_uptime_seconds Seconds since the process started serving",
            "# TYPE jev_uptime_seconds gauge",
            f"jev_uptime_seconds {self.uptime_seconds}",
            "# HELP jev_http_requests_total Requests by endpoint template and status class",
            "# TYPE jev_http_requests_total counter",
        ]
        with self._lock:
            requests = dict(sorted(self.requests.items()))
            total, count, maximum = self.duration_total, self.duration_count, self.duration_max
            rejections = dict(sorted(self.rejections.items()))
        for (endpoint, status), value in requests.items():
            lines.append(
                f'jev_http_requests_total{{endpoint="{endpoint}",status="{status}"}} {value}'
            )
        lines.extend(
            [
                "# HELP jev_http_request_duration_seconds_sum Total time spent serving requests",
                "# TYPE jev_http_request_duration_seconds_sum counter",
                f"jev_http_request_duration_seconds_sum {round(total, 6)}",
                "# HELP jev_http_request_duration_seconds_count Requests timed",
                "# TYPE jev_http_request_duration_seconds_count counter",
                f"jev_http_request_duration_seconds_count {count}",
                "# HELP jev_http_request_duration_seconds_max Slowest request observed",
                "# TYPE jev_http_request_duration_seconds_max gauge",
                f"jev_http_request_duration_seconds_max {round(maximum, 6)}",
            ]
        )
        lines.extend(
            [
                "# HELP jev_http_rejections_total Requests refused before dispatch",
                "# TYPE jev_http_rejections_total counter",
            ]
        )
        for reason, value in rejections.items():
            lines.append(f'jev_http_rejections_total{{reason="{reason}"}} {value}')
        if engine is not None:
            stats = engine.stats.to_dict()
            lines.extend(
                [
                    "# HELP jev_decisions_total Decisions returned, including abstentions",
                    "# TYPE jev_decisions_total counter",
                    f"jev_decisions_total {stats['decisions']}",
                    "# HELP jev_abstentions_total Decisions that abstained",
                    "# TYPE jev_abstentions_total counter",
                    f"jev_abstentions_total {stats['abstentions']}",
                    "# HELP jev_engine_failures_total Decisions that raised",
                    "# TYPE jev_engine_failures_total counter",
                    f"jev_engine_failures_total {stats['failures']}",
                ]
            )
        for name, value in sorted((extra or {}).items()):
            lines.append(f"jev_{name} {value}")
        return "\n".join(lines) + "\n"


def _status_class(status: int) -> str:
    return f"{status // 100}xx"
