"""Drift between the data a model was validated on and the data it now sees.

SPECS.md §33.1 asks for monitoring of input distribution, predicted classes,
confidence, abstention and confirmed errors, and for a *recommendation* to retrain
when the evidence supports one - not an automatic retrain.

That "recommendation, not action" is the whole design. Retraining on whatever
arrived this week replaces a measured model with an unmeasured one, and the
decision to do that belongs to the person who can run the release gate afterwards.

Two other refusals shape the module:

* **No text.** The report contains distributions and counts, never the questions
  that produced them (§32: customer content is not logged by default). A drift tool
  that ships a sample of customer traffic to a dashboard has traded one problem for
  a worse one.
* **No verdict on small samples.** Twelve requests move every distribution, so a
  comparison below :data:`MINIMUM_SAMPLE` returns ``insufficient_evidence`` rather
  than a confident colour. A monitor that cries wolf on Monday is turned off by
  Friday.

Every threshold here is a stated policy default (:data:`DEFAULT_THRESHOLDS`) rather
than a hidden constant, because "the model drifted" is a sentence that has to be
arguable: the report says which signal moved, by how much, across how many requests.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DEFAULT_THRESHOLDS",
    "MINIMUM_SAMPLE",
    "DriftReport",
    "Observation",
    "Signal",
    "Thresholds",
    "class_distribution",
    "compare_windows",
    "jensen_shannon",
    "observe",
]

MINIMUM_SAMPLE = 30

#: Policy, not physics. A distribution shift of 0.10 in Jensen-Shannon bits is a
#: visible change in what the model is being asked, not noise from a small sample.
DEFAULT_THRESHOLDS: dict[str, float] = {
    "class_distribution_js": 0.10,
    "confidence_mean_shift": 0.05,
    "abstention_rate_shift": 0.05,
    "accuracy_drop": 0.05,
    "length_median_relative_shift": 0.30,
}

RETRAIN = "retrain"
INVESTIGATE = "investigate"
NO_ACTION = "no_action"
INSUFFICIENT = "insufficient_evidence"


@dataclass(frozen=True, slots=True)
class Thresholds:
    """Named limits for each signal, with defaults that can be argued with."""

    class_distribution_js: float = DEFAULT_THRESHOLDS["class_distribution_js"]
    confidence_mean_shift: float = DEFAULT_THRESHOLDS["confidence_mean_shift"]
    abstention_rate_shift: float = DEFAULT_THRESHOLDS["abstention_rate_shift"]
    accuracy_drop: float = DEFAULT_THRESHOLDS["accuracy_drop"]
    length_median_relative_shift: float = DEFAULT_THRESHOLDS["length_median_relative_shift"]

    def to_dict(self) -> dict[str, float]:
        return {
            "class_distribution_js": self.class_distribution_js,
            "confidence_mean_shift": self.confidence_mean_shift,
            "abstention_rate_shift": self.abstention_rate_shift,
            "accuracy_drop": self.accuracy_drop,
            "length_median_relative_shift": self.length_median_relative_shift,
        }


@dataclass(frozen=True, slots=True)
class Observation:
    """What one decision looks like to a monitor. No text, on purpose."""

    decision: str | None
    confidence: float
    abstained: bool
    text_chars: int
    truth: str | None = None


@dataclass(frozen=True, slots=True)
class Signal:
    name: str
    reference: float
    current: float
    shift: float
    threshold: float
    breached: bool
    group: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "group": self.group,
            "reference": round(self.reference, 6),
            "current": round(self.current, 6),
            "shift": round(self.shift, 6),
            "threshold": self.threshold,
            "breached": self.breached,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class DriftReport:
    reference_n: int
    current_n: int
    recommendation: str
    signals: tuple[Signal, ...]
    thresholds: Thresholds
    reference_classes: dict[str, float] = field(default_factory=dict)
    current_classes: dict[str, float] = field(default_factory=dict)
    notes: tuple[str, ...] = field(default=())

    @property
    def breached(self) -> list[Signal]:
        return [signal for signal in self.signals if signal.breached]

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_n": self.reference_n,
            "current_n": self.current_n,
            "recommendation": self.recommendation,
            "breached": [signal.name for signal in self.breached],
            "classes": {
                "reference": {label: round(share, 6) for label, share in sorted(self.reference_classes.items())},
                "current": {label: round(share, 6) for label, share in sorted(self.current_classes.items())},
            },
            "signals": [signal.to_dict() for signal in self.signals],
            "thresholds": self.thresholds.to_dict(),
            "notes": list(self.notes),
            "contains_request_text": False,
        }

    def render(self) -> str:
        lines = [
            f"Drift: {self.reference_n} reference decisions vs {self.current_n} current",
            "",
            "| Signal | Reference | Current | Shift | Threshold | Status |",
            "| ------ | --------- | ------- | ----- | --------- | ------ |",
        ]
        for signal in self.signals:
            lines.append(
                f"| {signal.name} | {signal.reference:.4f} | {signal.current:.4f} | "
                f"{signal.shift:+.4f} | {signal.threshold:.4f} | "
                f"{'MOVED' if signal.breached else 'within'} |"
            )
        lines.append("")
        lines.append(f"Recommendation: {self.recommendation.replace('_', ' ')}")
        for signal in self.breached:
            if signal.detail:
                lines.append(f"  - {signal.detail}")
        if self.notes:
            lines.append("")
            lines.extend(f"  - {note}" for note in self.notes)
        return "\n".join(lines)


def observe(
    decisions: Sequence[str | None],
    confidences: Sequence[float],
    abstained: Sequence[bool],
    text_lengths: Sequence[int],
    truths: Sequence[str | None] | None = None,
) -> list[Observation]:
    if not (len(decisions) == len(confidences) == len(abstained) == len(text_lengths)):
        raise ValueError("decisions, confidences, abstentions and lengths must be aligned")
    if truths is not None and len(truths) != len(decisions):
        raise ValueError("truths must be aligned with decisions")
    rows = truths if truths is not None else [None] * len(decisions)
    return [
        Observation(
            decision=decision,
            confidence=float(confidence),
            abstained=bool(abstention),
            text_chars=int(length),
            truth=truth,
        )
        for decision, confidence, abstention, length, truth in zip(
            decisions, confidences, abstained, text_lengths, rows, strict=True
        )
    ]


def jensen_shannon(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    """Jensen-Shannon divergence in bits, in [0, 1].

    Chosen over a chi-square test because it is symmetric, bounded, and defined
    when a label disappears entirely - which is exactly the drift worth noticing.
    """

    labels = sorted(set(left) | set(right))
    if not labels:
        return 0.0

    def normalise(distribution: Mapping[str, float]) -> dict[str, float]:
        total = sum(distribution.values())
        if total <= 0:
            return {label: 0.0 for label in labels}
        return {label: max(0.0, distribution.get(label, 0.0) / total) for label in labels}

    p = normalise(left)
    q = normalise(right)
    divergence = 0.0
    for label in labels:
        mean = (p[label] + q[label]) / 2.0
        for distribution_value in (p[label], q[label]):
            if distribution_value > 0 and mean > 0:
                divergence += 0.5 * distribution_value * math.log2(distribution_value / mean)
    return max(0.0, divergence)


def class_distribution(rows: Iterable[Observation]) -> dict[str, float]:
    """Share of decisions per class, with abstentions as their own bucket.

    Class names are not customer content, so they may appear in a report; the
    questions behind them do not.
    """

    counts: dict[str, int] = {}
    for row in rows:
        key = row.decision if row.decision is not None else "(abstained)"
        counts[key] = counts.get(key, 0) + 1
    total = sum(counts.values())
    if not total:
        return {}
    return {label: count / total for label, count in counts.items()}


_distribution = class_distribution


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _accuracy(rows: Sequence[Observation]) -> float | None:
    labelled = [row for row in rows if row.truth is not None]
    if not labelled:
        return None
    return sum(1 for row in labelled if row.decision == row.truth) / len(labelled)


def compare_windows(
    reference: Sequence[Observation],
    current: Sequence[Observation],
    *,
    thresholds: Thresholds | None = None,
    minimum_sample: int = MINIMUM_SAMPLE,
) -> DriftReport:
    """Compare two windows of decisions and say what, if anything, moved."""

    thresholds = thresholds or Thresholds()
    if not reference:
        raise ValueError("the reference window is empty; there is nothing to compare against")

    notes: list[str] = []
    small = len(reference) < minimum_sample or len(current) < minimum_sample

    js = jensen_shannon(_distribution(reference), _distribution(current))
    signals: list[Signal] = [
        Signal(
            name="class_distribution_js",
            reference=0.0,
            current=js,
            shift=js,
            threshold=thresholds.class_distribution_js,
            breached=js > thresholds.class_distribution_js,
            group="distribution",
            detail="the mix of predicted classes changed",
        )
    ]

    reference_confidence = sum(row.confidence for row in reference) / len(reference)
    current_confidence = (
        sum(row.confidence for row in current) / len(current) if current else 0.0
    )
    confidence_shift = abs(current_confidence - reference_confidence)
    signals.append(
        Signal(
            name="confidence_mean",
            reference=reference_confidence,
            current=current_confidence,
            shift=current_confidence - reference_confidence,
            threshold=thresholds.confidence_mean_shift,
            breached=confidence_shift > thresholds.confidence_mean_shift,
            group="behaviour",
            detail="the model is less sure of itself on the current window"
            if current_confidence < reference_confidence
            else "the model is more sure of itself on the current window",
        )
    )

    reference_abstention = sum(1 for row in reference if row.abstained) / len(reference)
    current_abstention = (
        sum(1 for row in current if row.abstained) / len(current) if current else 0.0
    )
    abstention_shift = abs(current_abstention - reference_abstention)
    signals.append(
        Signal(
            name="abstention_rate",
            reference=reference_abstention,
            current=current_abstention,
            shift=current_abstention - reference_abstention,
            threshold=thresholds.abstention_rate_shift,
            breached=abstention_shift > thresholds.abstention_rate_shift,
            group="behaviour",
            detail="the model is asking for human review more often"
            if current_abstention > reference_abstention
            else "the model is asking for human review less often",
        )
    )

    reference_length = _median([float(row.text_chars) for row in reference])
    current_length = _median([float(row.text_chars) for row in current])
    length_shift = (
        abs(current_length - reference_length) / reference_length if reference_length else 0.0
    )
    signals.append(
        Signal(
            name="length_median",
            reference=reference_length,
            current=current_length,
            shift=current_length - reference_length,
            threshold=thresholds.length_median_relative_shift,
            breached=length_shift > thresholds.length_median_relative_shift,
            group="distribution",
            detail="requests are being phrased differently in length",
        )
    )

    reference_accuracy = _accuracy(reference)
    current_accuracy = _accuracy(current)
    if reference_accuracy is not None and current_accuracy is not None:
        drop = reference_accuracy - current_accuracy
        signals.append(
            Signal(
                name="accuracy",
                reference=reference_accuracy,
                current=current_accuracy,
                shift=current_accuracy - reference_accuracy,
                threshold=thresholds.accuracy_drop,
                breached=drop > thresholds.accuracy_drop,
                group="quality",
                detail=f"confirmed accuracy fell from {reference_accuracy:.4f} to {current_accuracy:.4f}",
            )
        )
    else:
        notes.append(
            "the current window has no confirmed labels, so accuracy was not compared; only "
            "distribution and behaviour signals are available"
        )

    if small:
        notes.append(
            f"fewer than {minimum_sample} decisions in one window: every signal moves with small "
            "samples, so no recommendation is made"
        )
        return DriftReport(
            reference_n=len(reference),
            current_n=len(current),
            recommendation=INSUFFICIENT,
            signals=tuple(signals),
            thresholds=thresholds,
            reference_classes=class_distribution(reference),
            current_classes=class_distribution(current),
            notes=tuple(notes),
        )

    recommendation = _recommend(signals)
    notes.append(
        "this is a recommendation, not an action: retraining replaces a measured model with an "
        "unmeasured one until the release gate runs again (SPECS.md §33.1)"
    )
    return DriftReport(
        reference_n=len(reference),
        current_n=len(current),
        recommendation=recommendation,
        signals=tuple(signals),
        thresholds=thresholds,
        reference_classes=class_distribution(reference),
        current_classes=class_distribution(current),
        notes=tuple(notes),
    )


def _recommend(signals: Sequence[Signal]) -> str:
    """Two independent signals, not one, before a retrain is suggested.

    A confidence dip on its own is often a harder slice of traffic; a class shift on
    its own can be a marketing campaign. Both together, or a confirmed accuracy
    drop, is the case worth spending a fortnight on.
    """

    by_group: dict[str, list[Signal]] = {}
    for signal in signals:
        if signal.breached:
            by_group.setdefault(signal.group, []).append(signal)

    quality = by_group.get("quality", [])
    distribution = by_group.get("distribution", [])
    behaviour = by_group.get("behaviour", [])

    if quality and (distribution or behaviour):
        return RETRAIN
    if distribution and behaviour:
        return RETRAIN
    if quality:
        return INVESTIGATE
    if distribution or behaviour:
        return INVESTIGATE
    return NO_ACTION
