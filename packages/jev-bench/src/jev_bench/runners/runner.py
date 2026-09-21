"""Running a benchmark: repeats, uncertainty and the metadata a report needs.

Three decisions that make the numbers usable:

* **Repeats are real.** ``repeat_runs`` (SPECS.md §10.2) reruns the whole
  evaluation and reports the spread. A deterministic adapter produces identical
  repeats and the spread is zero - which is information, not a bug: it says the
  variation between this model and another is not noise from the harness.
* **Uncertainty is bootstrapped over examples, not assumed.** Accuracy on 500
  examples has a visible interval; reporting ``94.1%`` without it invites a
  comparison between two models that differ by less than the data's own noise.
  Intervals are percentile bootstrap over per-example outcomes, seeded.
* **Comparisons are paired.** Two models scored on the same examples are compared
  by resampling the *differences*, which removes the shared difficulty of the
  example from the interval. Independent intervals overlapping is not evidence of
  no difference, and the report never implies it is.
"""

from __future__ import annotations

import math
import os
import platform
import random
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any

from jev_contracts.decision import DecisionRequest
from jev_contracts.records import DecisionExample

from ..adapters.base import ModelAdapter, Prediction, validate_predictions
from ..datasets.manifest import split_digest
from ..metrics.operational import percentile
from ..metrics.probabilistic import brier_score, expected_calibration_error
from ..metrics.quality import classification_metrics

__all__ = [
    "RunConfig",
    "aggregate_runs",
    "bootstrap_interval",
    "build_requests",
    "compare_adapters",
    "evaluate_once",
    "hardware_profile",
    "paired_difference",
    "run_benchmark",
]

MAX_FAILURE_EXAMPLES = 10


@dataclass(frozen=True, slots=True)
class RunConfig:
    split: str = "test"
    repeats: int = 3
    seed: int = 42
    bootstrap_samples: int = 1_000
    confidence: float = 0.95
    max_examples: int | None = None
    critical_labels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.repeats < 1:
            raise ValueError("repeats must be at least 1")
        if self.bootstrap_samples < 1:
            raise ValueError("bootstrap_samples must be at least 1")
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("confidence must be in (0, 1)")

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "repeats": self.repeats,
            "seed": self.seed,
            "bootstrap_samples": self.bootstrap_samples,
            "confidence": self.confidence,
            "max_examples": self.max_examples,
            "critical_labels": list(self.critical_labels),
        }


def build_requests(examples: Sequence[DecisionExample], *, labels: Sequence[str]) -> list[DecisionRequest]:
    """One request per example, using the example's candidates or the closed label set."""

    requests: list[DecisionRequest] = []
    for example in examples:
        choices = tuple(example.choices) if example.choices else tuple(labels)
        if len(choices) < 2:
            raise ValueError(
                f"example {example.id!r} has {len(choices)} candidate(s); a decision needs at least 2"
            )
        requests.append(
            DecisionRequest(
                question=example.question,
                context=example.context,
                choices=choices,
                decision_type=example.decision_type,
                request_id=example.id,
            )
        )
    return requests


def evaluate_once(
    predictions: Sequence[Prediction],
    examples: Sequence[DecisionExample],
    *,
    run: int,
    critical_labels: Sequence[str] = (),
) -> dict[str, Any]:
    """Score one pass over the dataset.

    Abstentions are folded into one outcome bucket called ``__abstained__`` for the
    headline metrics, so accuracy counts them as incorrect, and every selective
    number is recomputed over answered requests only.
    """

    truths = [example.labels[0] if example.labels else "" for example in examples]
    correct = [
        1 if prediction.label == truth else 0
        for truth, prediction in zip(truths, predictions, strict=True)
    ]
    predicted = [
        prediction.label if prediction.answered else "__abstained__" for prediction in predictions
    ]
    quality = classification_metrics(
        truths, predicted, critical_labels=critical_labels
    )
    answered = [
        (truth, prediction, request)
        for truth, prediction, request in zip(truths, predictions, examples, strict=True)
        if prediction.answered
    ]
    selective = (
        classification_metrics(
            [truth for truth, _, _ in answered],
            [str(prediction.label) for _, prediction, _ in answered],
        )
        if answered
        else None
    )

    probability_rows = [
        _probability_row(prediction, truth)
        for truth, prediction, _ in answered
    ]
    answered_truths = [truth for truth, _, _ in answered]
    calibration = (
        {
            "ece": expected_calibration_error(probability_rows, answered_truths),
            "brier": brier_score(probability_rows, answered_truths),
        }
        if answered
        else {"ece": None, "brier": None}
    )

    latencies = [float(prediction.latency_ms) for prediction in predictions]
    failures = [
        {
            "example_id": example.id,
            "question": example.question[:160],
            "truth": truth,
            "prediction": prediction.label,
            "confidence": round(float(prediction.confidence), 6),
            "abstained": prediction.abstained,
        }
        for truth, prediction, example in zip(truths, predictions, examples, strict=True)
        if prediction.label != truth
    ][:MAX_FAILURE_EXAMPLES]

    return {
        "run": run,
        "n": len(predictions),
        "answered": len(answered),
        "abstained": len(predictions) - len(answered),
        "coverage": round(len(answered) / len(predictions), 6) if predictions else 0.0,
        "accuracy": quality.accuracy,
        "macro_f1": quality.macro_f1,
        "micro_f1": quality.micro_f1,
        "weighted_f1": quality.weighted_f1,
        "selective_accuracy": selective.accuracy if selective else None,
        "selective_macro_f1": selective.macro_f1 if selective else None,
        "per_class": {
            label: metrics.to_dict() for label, metrics in quality.per_class.items()
        },
        "confusion": {label: dict(row) for label, row in quality.confusion.items()},
        "calibration": calibration,
        "critical_recall": dict(quality.critical_recall),
        "latency_ms": _latency_summary(latencies),
        "throughput_per_second": _throughput(latencies),
        "failures": failures,
        "correctness": correct,
    }


def _probability_row(prediction: Prediction, truth: str) -> dict[str, float]:
    """A full distribution over the candidate set, so calibration is comparable."""

    row = {label: float(value) for label, value in prediction.probabilities.items()}
    row.setdefault(truth, 0.0)
    if prediction.label is not None:
        row.setdefault(prediction.label, 0.0)
    total = sum(row.values())
    if total <= 0:
        labels = sorted(row) or [truth]
        return {label: 1.0 / len(labels) for label in labels}
    return {label: value / total for label, value in sorted(row.items())}


def _latency_summary(latencies: Sequence[float]) -> dict[str, float | None]:
    if not latencies:
        return {"p50": None, "p95": None, "p99": None, "mean": None, "max": None}
    return {
        "p50": _round(percentile(latencies, 0.5)),
        "p95": _round(percentile(latencies, 0.95)),
        "p99": _round(percentile(latencies, 0.99)),
        "mean": _round(statistics.fmean(latencies)),
        "max": _round(max(latencies)),
    }


def aggregate_runs(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Mean and spread across repeats, plus intervals over the pooled outcomes."""

    if not runs:
        raise ValueError("cannot aggregate zero runs")
    accuracies = [float(run["accuracy"]) for run in runs]
    f1s = [float(run["macro_f1"]) for run in runs]
    pooled = [value for run in runs for value in run["correctness"]]
    return {
        "runs": len(runs),
        "accuracy": {
            "mean": round(statistics.fmean(accuracies), 6),
            "stdev": round(statistics.pstdev(accuracies), 6) if len(accuracies) > 1 else 0.0,
            "min": round(min(accuracies), 6),
            "max": round(max(accuracies), 6),
        },
        "macro_f1": {
            "mean": round(statistics.fmean(f1s), 6),
            "stdev": round(statistics.pstdev(f1s), 6) if len(f1s) > 1 else 0.0,
        },
        "pooled_examples": len(pooled),
        "identical_repeats": len(set(accuracies)) == 1,
    }


def bootstrap_interval(
    values: Sequence[int], *, samples: int, confidence: float, seed: int
) -> dict[str, float]:
    """Percentile bootstrap interval for the mean of per-example outcomes."""

    if not values:
        raise ValueError("cannot bootstrap an empty sample")
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(samples):
        total = 0
        for _ in range(n):
            total += values[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    tail = (1.0 - confidence) / 2.0
    return {
        "estimate": round(sum(values) / n, 6),
        "low": round(means[int(tail * (samples - 1))], 6),
        "high": round(means[int((1 - tail) * (samples - 1))], 6),
        "confidence": confidence,
        "samples": samples,
    }


def paired_difference(
    baseline: Sequence[int],
    candidate: Sequence[int],
    *,
    samples: int,
    confidence: float,
    seed: int,
) -> dict[str, float | bool]:
    """Paired percentile bootstrap over per-example differences."""

    if len(baseline) != len(candidate):
        raise ValueError("paired comparison needs the same examples for both models")
    if not baseline:
        raise ValueError("cannot compare zero examples")
    differences = [b - a for a, b in zip(baseline, candidate, strict=True)]
    rng = random.Random(seed)
    n = len(differences)
    means = []
    for _ in range(samples):
        total = 0
        for _ in range(n):
            total += differences[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    tail = (1.0 - confidence) / 2.0
    low = means[int(tail * (samples - 1))]
    high = means[int((1 - tail) * (samples - 1))]
    return {
        "difference": round(sum(differences) / n, 6),
        "low": round(low, 6),
        "high": round(high, 6),
        "confidence": confidence,
        "samples": samples,
        "significant": bool(low > 0.0 or high < 0.0),
        "candidate_better": bool(low > 0.0),
    }


def hardware_profile() -> dict[str, Any]:
    """What this run ran on, because a latency number without it means nothing."""

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "gpu": _gpu_note(),
        "energy_joules_per_decision": None,
        "energy_note": (
            "not reported: there is no portable, unprivileged way to measure joules per "
            "decision, and an invented figure in a benchmark report is worse than a gap"
        ),
    }


def run_benchmark(
    adapter: ModelAdapter,
    examples: Sequence[DecisionExample],
    *,
    config: RunConfig | None = None,
    train_examples: Sequence[DecisionExample] | None = None,
    dataset_id: str | None = None,
) -> dict[str, Any]:
    """Fit (if the adapter trains), evaluate, repeat, and package the result."""

    config = config or RunConfig()
    if not examples:
        raise ValueError("cannot benchmark zero examples")
    if config.max_examples is not None:
        examples = list(examples)[: config.max_examples]

    fitted = None
    if train_examples is not None:
        fit = getattr(adapter, "fit", None)
        if fit is None:
            fitted = "adapter does not train; evaluated as supplied"
        else:
            started = time.perf_counter()
            fit(train_examples)
            fitted = f"fitted on {len(train_examples)} examples in {time.perf_counter() - started:.3f}s"

    labels = sorted({label for example in examples for label in example.labels})
    requests = build_requests(examples, labels=labels)

    runs: list[dict[str, Any]] = []
    for run_index in range(1, config.repeats + 1):
        started = time.perf_counter()
        predictions = list(adapter.predict(requests))
        wall_ms = (time.perf_counter() - started) * 1000.0
        predictions = _attribute_latency(predictions, wall_ms)
        validate_predictions(requests, predictions)
        runs.append(
            evaluate_once(
                predictions, examples, run=run_index, critical_labels=config.critical_labels
            )
        )

    pooled = [value for run in runs for value in run["correctness"]]
    interval = bootstrap_interval(
        pooled,
        samples=config.bootstrap_samples,
        confidence=config.confidence,
        seed=config.seed,
    )
    first = runs[0]
    return {
        "schema_version": "1.0",
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "dataset": {
            "id": dataset_id or "local",
            "split": config.split,
            "examples": len(examples),
            "labels": labels,
            "sha256": split_digest(examples),
            "training_examples": len(train_examples) if train_examples else 0,
        },
        "model": {"name": adapter.name, "version": adapter.version, **dict(adapter.describe())},
        "fitting": fitted,
        "config": config.to_dict(),
        "aggregate": aggregate_runs(runs),
        "accuracy_interval": interval,
        "runs": [_strip(run) for run in runs],
        "outcomes": [run["correctness"] for run in runs],
        "headline": {
            "accuracy": first["accuracy"],
            "macro_f1": first["macro_f1"],
            "coverage": first["coverage"],
            "selective_accuracy": first["selective_accuracy"],
            "latency_p50_ms": first["latency_ms"]["p50"],
            "latency_p95_ms": first["latency_ms"]["p95"],
            "abstention_rate": round(1.0 - float(first["coverage"]), 6),
            "ece": first["calibration"]["ece"],
        },
        "hardware": hardware_profile(),
        "runtime": {"python": sys.version.split()[0], "jev_bench": _version()},
    }


def compare_adapters(
    adapters: Mapping[str, ModelAdapter],
    examples: Sequence[DecisionExample],
    *,
    config: RunConfig | None = None,
    train_examples: Sequence[DecisionExample] | None = None,
    baseline: str | None = None,
    dataset_id: str | None = None,
) -> dict[str, Any]:
    """Score several adapters on the same examples and compare them pairwise."""

    if len(adapters) < 2:
        raise ValueError("a comparison needs at least two models")
    config = config or RunConfig()
    results = {
        name: run_benchmark(
            adapter,
            examples,
            config=config,
            train_examples=train_examples,
            dataset_id=dataset_id,
        )
        for name, adapter in adapters.items()
    }
    baseline_name = baseline or next(iter(adapters))
    if baseline_name not in results:
        raise ValueError(f"baseline {baseline_name!r} is not one of the compared models")
    base_correctness = results[baseline_name]["outcomes"][0]
    comparisons = {}
    for name, result in results.items():
        if name == baseline_name:
            continue
        comparisons[name] = paired_difference(
            base_correctness,
            result["outcomes"][0],
            samples=config.bootstrap_samples,
            confidence=config.confidence,
            seed=config.seed,
        )
    return {
        "schema_version": "1.0",
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "baseline": baseline_name,
        "models": list(adapters),
        "config": config.to_dict(),
        "hardware": hardware_profile(),
        "results": results,
        "comparisons": comparisons,
    }


def _attribute_latency(predictions: Sequence[Prediction], wall_ms: float) -> list[Prediction]:
    """Give local adapters a real latency number.

    An adapter that does not measure itself (every in-process baseline) reports
    zero. Zero is not "infinitely fast", it is "unmeasured", so the runner's own
    wall-clock time for the batch is shared out and the report says which it was.
    """

    if not predictions:
        return list(predictions)
    if any(prediction.latency_ms > 0 for prediction in predictions):
        return list(predictions)
    share = wall_ms / len(predictions)
    return [replace(prediction, latency_ms=share) for prediction in predictions]


def _strip(run: Mapping[str, Any]) -> dict[str, Any]:
    """Per-example outcomes stay in the aggregate, not in every report row."""

    return {key: value for key, value in run.items() if key != "correctness"}


def _throughput(latencies: Sequence[float]) -> float | None:
    if not latencies:
        return None
    total = sum(latencies) / 1000.0
    return round(len(latencies) / total, 3) if total > 0 else None


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(float(value), digits)


def _ram_gb() -> float | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and size > 0:
            return round(pages * size / 1e9, 1)
    except (AttributeError, ValueError, OSError):
        pass
    return None


def _gpu_note() -> str:
    import importlib.util

    if importlib.util.find_spec("torch") is None:
        return "none detected (torch not installed)"
    try:  # pragma: no cover - only where torch exists
        import torch

        if torch.cuda.is_available():
            return f"CUDA: {torch.cuda.get_device_name(0)}"
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        if mps is not None and mps.is_available():
            return "Apple MPS"
        return "none usable"
    except Exception:  # pragma: no cover
        return "unknown (torch probe failed)"


def _version() -> str:
    from .. import __version__

    return __version__
