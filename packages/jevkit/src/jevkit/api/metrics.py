"""Operational metrics for the local API (``GET /v1/metrics``).

Exposed in Prometheus text format because that is what an operator's scraper
already understands, and because a JSON representation would need a schema of its
own. Three rules:

* nothing here is estimated. Latency is a sum, a count, a maximum and a bounded
  histogram of what was actually measured; no quantiles are invented from a
  summary.
* labels are drawn from a fixed or model-defined set (endpoint template, status
  class, the model's own label space, the version string of the bundle that is
  loaded), never from the request text. A label that can be attacker-controlled
  turns a metrics endpoint into a memory leak.
* a signal that is not measured is absent, not zero. A zero reads as a
  measurement that found nothing; a missing line reads as a signal this
  deployment does not produce.

SPECS.md §32 asks for request volume, error rates, latency distributions,
abstention rates, class distribution, confidence drift, knowledge lookup
failures, memory utilisation, training progress and model-version distribution.
Each is present below, and each says in its ``HELP`` line what it is a
measurement *of*.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..inference.engine import ABSTAINED_CLASS

if TYPE_CHECKING:  # pragma: no cover - import only for annotations
    from ..inference.engine import DecisionEngine

__all__ = [
    "LATENCY_BUCKETS",
    "MetricsRegistry",
    "read_memory",
    "read_training",
]

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
"""Histogram edges in seconds.

A summary (sum/count/max) cannot produce a distribution, and inventing quantiles
from one is a lie. Counting each measured request into fixed buckets is the
honest alternative: every number below is a count of real observations, and the
edges are chosen to straddle what a reference encoder on a laptop actually
returns - tens of milliseconds - with headroom either side.
"""

ERROR_STATUS_CLASSES = ("4xx", "5xx")


@dataclass
class MetricsRegistry:
    started_at: float = field(default_factory=time.time)
    requests: Counter[tuple[str, str]] = field(default_factory=Counter)
    duration_total: float = 0.0
    duration_max: float = 0.0
    duration_count: int = 0
    duration_buckets: list[int] = field(
        default_factory=lambda: [0] * len(LATENCY_BUCKETS), repr=False
    )
    rejections: Counter[str] = field(default_factory=Counter)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, endpoint: str, status: int, seconds: float) -> None:
        bucket = _status_class(status)
        index = _bucket_index(seconds)
        with self._lock:
            self.requests[(endpoint, bucket)] += 1
            self.duration_total += seconds
            self.duration_count += 1
            self.duration_max = max(self.duration_max, seconds)
            if index is not None:
                # A request slower than the last edge is not counted into it: it
                # is counted in the ``+Inf`` bucket only, which is the count of
                # everything measured.
                self.duration_buckets[index] += 1

    def record_rejection(self, reason: str) -> None:
        with self._lock:
            self.rejections[reason] += 1

    @property
    def uptime_seconds(self) -> float:
        return round(time.time() - self.started_at, 3)

    def snapshot(
        self,
        *,
        engine: "DecisionEngine | None" = None,
        training_directory: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            requests = dict(sorted(self.requests.items()))
            mean = self.duration_total / self.duration_count if self.duration_count else 0.0
            bucket_counts = list(self.duration_buckets)
            total = self.duration_total
            count = self.duration_count
            maximum = self.duration_max
            rejections = dict(sorted(self.rejections.items()))
        errors = {
            status: value
            for (_, status), value in requests.items()
            if status in ERROR_STATUS_CLASSES
        }
        payload: dict[str, Any] = {
            "uptime_seconds": self.uptime_seconds,
            "requests": [
                {"endpoint": endpoint, "status": status, "count": value}
                for (endpoint, status), value in requests.items()
            ],
            "errors": {
                "counts": errors,
                "total": sum(errors.values()),
                "ratio": _ratio(sum(errors.values()), count_requests(requests)),
            },
            "request_duration_seconds": {
                "count": count,
                "mean": round(mean, 6),
                "max": round(maximum, 6),
                "buckets": [
                    {"le": edge, "count": value}
                    for edge, value in zip(
                        LATENCY_BUCKETS, _cumulative(bucket_counts), strict=True
                    )
                ]
                + [{"le": None, "count": count}],
            },
            "rejections": rejections,
            "memory": read_memory(),
            "training": read_training(training_directory),
            "contains_request_text": False,
        }
        if engine is not None:
            payload["engine"] = engine.stats.to_dict()
        return payload

    def render(
        self,
        *,
        engine: "DecisionEngine | None" = None,
        extra: dict[str, float] | None = None,
        training_directory: str | None = None,
    ) -> str:
        lines: list[str] = [
            "# HELP jevkit_uptime_seconds Seconds since the process started serving",
            "# TYPE jevkit_uptime_seconds gauge",
            f"jevkit_uptime_seconds {self.uptime_seconds}",
            "# HELP jevkit_http_requests_total Requests by endpoint template and status class",
            "# TYPE jevkit_http_requests_total counter",
        ]
        with self._lock:
            requests = dict(sorted(self.requests.items()))
            total, count, maximum = self.duration_total, self.duration_count, self.duration_max
            bucket_counts = list(self.duration_buckets)
            rejections = dict(sorted(self.rejections.items()))
        for (endpoint, status), value in requests.items():
            lines.append(
                f'jevkit_http_requests_total{{endpoint="{_escape(endpoint)}",'
                f'status="{status}"}} {value}'
            )

        served = count_requests(requests)
        errors = {
            status: value
            for (_, status), value in requests.items()
            if status in ERROR_STATUS_CLASSES
        }
        lines.extend(
            [
                "# HELP jevkit_http_errors_total Responses with a 4xx or 5xx status",
                "# TYPE jevkit_http_errors_total counter",
            ]
        )
        for status in ERROR_STATUS_CLASSES:
            lines.append(f'jevkit_http_errors_total{{status="{status}"}} {errors.get(status, 0)}')
        error_ratio = _ratio(sum(errors.values()), served)
        lines.extend(_gauge(
            "jevkit_http_error_ratio",
            "Share of served requests that returned 4xx or 5xx, over the life of "
            "the process (not a rate over a window)",
            error_ratio,
        ))
        lines.extend(
            [
                "# HELP jevkit_http_request_duration_seconds_sum Total time spent serving requests",
                "# TYPE jevkit_http_request_duration_seconds_sum counter",
                f"jevkit_http_request_duration_seconds_sum {round(total, 6)}",
                "# HELP jevkit_http_request_duration_seconds_count Requests timed",
                "# TYPE jevkit_http_request_duration_seconds_count counter",
                f"jevkit_http_request_duration_seconds_count {count}",
                "# HELP jevkit_http_request_duration_seconds_max Slowest request observed",
                "# TYPE jevkit_http_request_duration_seconds_max gauge",
                f"jevkit_http_request_duration_seconds_max {round(maximum, 6)}",
                "# HELP jevkit_http_request_duration_seconds Cumulative histogram of measured "
                "request durations",
                "# TYPE jevkit_http_request_duration_seconds histogram",
            ]
        )
        for edge, value in zip(LATENCY_BUCKETS, _cumulative(bucket_counts), strict=True):
            lines.append(
                f'jevkit_http_request_duration_seconds_bucket{{le="{edge}"}} {value}'
            )
        lines.append(f'jevkit_http_request_duration_seconds_bucket{{le="+Inf"}} {count}')

        lines.extend(
            [
                "# HELP jevkit_http_rejections_total Requests refused before dispatch",
                "# TYPE jevkit_http_rejections_total counter",
            ]
        )
        for reason, value in rejections.items():
            lines.append(f'jevkit_http_rejections_total{{reason="{_escape(reason)}"}} {value}')

        if engine is not None:
            lines.extend(_engine_lines(engine))
        lines.extend(_memory_lines())
        lines.extend(_training_lines(training_directory))
        for name, value in sorted((extra or {}).items()):
            lines.append(f"jevkit_{name} {value}")
        return "\n".join(lines) + "\n"


def _engine_lines(engine: "DecisionEngine") -> list[str]:
    stats = engine.stats
    summary = stats.to_dict()
    confidence = summary["confidence"]
    lines = [
        "# HELP jevkit_decisions_total Decisions returned, including abstentions",
        "# TYPE jevkit_decisions_total counter",
        f"jevkit_decisions_total {stats.decisions}",
        "# HELP jevkit_abstentions_total Decisions that abstained",
        "# TYPE jevkit_abstentions_total counter",
        f"jevkit_abstentions_total {stats.abstentions}",
        "# HELP jevkit_engine_failures_total Decisions that raised",
        "# TYPE jevkit_engine_failures_total counter",
        f"jevkit_engine_failures_total {stats.failures}",
    ]
    lines.extend(_gauge(
        "jevkit_abstention_ratio",
        "Share of decisions the model declined to make, over the life of the process",
        _ratio(stats.abstentions, stats.decisions),
    ))
    lines.extend(
        [
            "# HELP jevkit_decisions_by_class_total Decisions by the class they returned; "
            f"{ABSTAINED_CLASS} counts decisions that abstained, so the shares still sum to 1",
            "# TYPE jevkit_decisions_by_class_total counter",
        ]
    )
    for label, value in sorted(stats.classes.items()):
        lines.append(f'jevkit_decisions_by_class_total{{class="{_escape(label)}"}} {value}')
    lines.extend(
        [
            "# HELP jevkit_model_version_total Decisions by the bundle version that answered them",
            "# TYPE jevkit_model_version_total counter",
        ]
    )
    for version, value in sorted(stats.versions.items()):
        lines.append(f'jevkit_model_version_total{{version="{_escape(version)}"}} {value}')
    lines.extend(
        [
            "# HELP jevkit_decision_confidence_mean Mean confidence of returned decisions",
            "# TYPE jevkit_decision_confidence_mean gauge",
        ]
    )
    if confidence["mean"] is not None:
        lines.append(f"jevkit_decision_confidence_mean {confidence['mean']}")
    # Drift is a comparison of two windows, so it exists only once both are full.
    if confidence["drift"] is not None:
        lines.extend(
            [
                "# HELP jevkit_decision_confidence_drift Mean confidence of the most recent "
                f"{confidence['window']} decisions minus the {confidence['window']} before them",
                "# TYPE jevkit_decision_confidence_drift gauge",
                f"jevkit_decision_confidence_drift {confidence['drift']}",
            ]
        )
    lines.extend(
        [
            "# HELP jevkit_knowledge_lookups_total Knowledge-hook invocations, including failures",
            "# TYPE jevkit_knowledge_lookups_total counter",
            f"jevkit_knowledge_lookups_total {stats.knowledge_lookups}",
            "# HELP jevkit_knowledge_lookup_failures_total Knowledge lookups that raised",
            "# TYPE jevkit_knowledge_lookup_failures_total counter",
            f"jevkit_knowledge_lookup_failures_total {stats.knowledge_failures}",
        ]
    )
    return lines


def _memory_lines() -> list[str]:
    memory = read_memory()
    lines = [
        "# HELP jevkit_process_resident_memory_bytes Resident memory of this process, as the "
        "operating system reports it; not a cgroup limit",
        "# TYPE jevkit_process_resident_memory_bytes gauge",
    ]
    if memory["resident_bytes"] is not None:
        lines.append(f"jevkit_process_resident_memory_bytes {memory['resident_bytes']}")
    lines.extend(
        [
            "# HELP jevkit_process_memory_total_bytes Physical memory the host reports",
            "# TYPE jevkit_process_memory_total_bytes gauge",
        ]
    )
    if memory["total_bytes"]:
        lines.append(f"jevkit_process_memory_total_bytes {memory['total_bytes']}")
    lines.extend(_gauge(
        "jevkit_process_memory_utilization_ratio",
        "Resident memory as a share of host physical memory",
        memory["utilization"],
    ))
    return lines


def _training_lines(directory: str | None) -> list[str]:
    training = read_training(directory)
    if not training["available"]:
        # No line at all: a zero would claim training is stalled, and this
        # process has not been told where training writes.
        return []
    lines = []
    if training["progress"] is not None:
        progress = training["progress"]
        lines.extend(_gauge(
            "jevkit_training_progress_ratio",
            "Epochs completed by the last training run recorded on disk, over its total",
            progress["ratio"],
        ))
        lines.extend(_gauge(
            "jevkit_training_progress_age_seconds",
            "Seconds since the last training run last recorded progress; a large value "
            "means the run finished or died, not that it is still working",
            progress["age_seconds"],
        ))
        lines.extend(_gauge(
            "jevkit_training_complete",
            "1 when the last recorded training run finished, 0 when it stopped or is running",
            1.0 if progress["complete"] else 0.0,
        ))
    return lines


def read_memory() -> dict[str, Any]:
    """Resident memory of this process, with the source of the number.

    ``/proc/self/statm`` gives the current resident set on Linux. Elsewhere (or
    if ``/proc`` is not mounted) the standard library offers only
    ``ru_maxrss``, which is a peak, so the payload says which of the two it is
    rather than letting a reader assume the number went down when the process
    freed memory.
    """

    payload: dict[str, Any] = {
        "resident_bytes": None,
        "total_bytes": None,
        "utilization": None,
        "source": None,
        "peak": False,
    }
    try:
        with open("/proc/self/statm", encoding="ascii") as stream:
            resident_pages = int(stream.read().split()[1])
        payload["resident_bytes"] = resident_pages * os.sysconf("SC_PAGE_SIZE")
        payload["source"] = "/proc/self/statm"
    except (OSError, ValueError, IndexError, AttributeError):
        try:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            payload["resident_bytes"] = int(peak if sys.platform == "darwin" else peak * 1024)
            payload["source"] = "getrusage.ru_maxrss"
            payload["peak"] = True
        except (ImportError, OSError, ValueError):
            return payload

    try:
        with open("/proc/meminfo", encoding="ascii") as stream:
            for line in stream:
                if line.startswith("MemTotal:"):
                    payload["total_bytes"] = int(line.split()[1]) * 1024
                    break
    except (OSError, ValueError, IndexError):
        payload["total_bytes"] = None

    payload["utilization"] = _ratio(
        payload["resident_bytes"] or 0, payload["total_bytes"] or 0
    )
    return payload


def read_training(directory: str | None) -> dict[str, Any]:
    """Training progress for the metrics endpoint.

    ``jevkit train`` runs in its own process and writes progress beside its
    checkpoints; the API reads that file when it has been told where to look.
    Without a directory the answer is "not configured" rather than "0%", because
    those are different facts.
    """

    if not directory:
        return {
            "available": False,
            "progress": None,
            "reason": (
                "no training directory is configured for this process; training runs in "
                "`jevkit train` and records progress beside its checkpoints"
            ),
        }
    from ..training.progress import ProgressError, read_training_progress

    try:
        progress = read_training_progress(directory)
    except ProgressError as exc:
        return {"available": True, "progress": None, "reason": str(exc)}
    if progress is None:
        return {
            "available": True,
            "progress": None,
            "reason": f"no training run has recorded progress in {directory}",
        }
    return {"available": True, "progress": progress, "reason": None}


def _gauge(name: str, help_text: str, value: float | None) -> list[str]:
    if value is None:
        return []
    return [f"# HELP {name} {help_text}", f"# TYPE {name} gauge", f"{name} {value}"]


def _ratio(numerator: float, denominator: float) -> float | None:
    if not denominator:
        return None
    return round(numerator / denominator, 6)


def count_requests(requests: dict[tuple[str, str], int]) -> int:
    """Number of responses recorded, however they were classified."""

    return sum(requests.values())


def _cumulative(counts: list[int]) -> list[int]:
    running = 0
    out: list[int] = []
    for value in counts:
        running += value
        out.append(running)
    return out


def _bucket_index(seconds: float) -> int | None:
    for index, edge in enumerate(LATENCY_BUCKETS):
        if seconds <= edge:
            return index
    return None


def _status_class(status: int) -> str:
    return f"{status // 100}xx"


def _escape(value: str) -> str:
    """Prometheus label values allow no raw quotes, backslashes or newlines."""

    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
