"""Diagnostics that make a failing model fail loudly (JEV-037).

The failure this module exists for is specific and was observed. A deployment
trained on 56 examples scored 52.4% accuracy and predicted one of its three
classes **zero times in 21 held-out examples**, while its training loss fell to
0.015 and its mean confidence stayed at 0.984. Every individual number was
reported. None of them said "class collapse" out loud, so nothing stopped the run.

So the checks here are not metrics. They are findings with severities, and the
report they feed has a verdict. Three of them can fail a run:

* ``SILENT_CLASS`` - a class with enough evaluation support received no
  predictions at all. "Enough support" is a threshold, not a guess: with fewer
  than ``min_support`` examples a zero could be small-sample luck, and a check
  that fires on luck gets switched off, which is worse than not having it.
* ``CRITICAL_RECALL`` - a class the operator designated as expensive to miss
  fell below its recall floor. This is the only check whose threshold is a
  business decision, so it is supplied by the caller and never defaulted to a
  number that looks authoritative.
* ``VALIDATION_DIVERGENCE`` - training loss improved while validation quality
  fell, which is memorisation. The remedy is already in the harness (it keeps the
  best-validation weights); the finding makes sure a reader knows the final epoch
  was not the model that shipped.

The rest are warnings: a predicted-class distribution that is nearly one class,
and a run whose best epoch was not its last.

Every finding carries the numbers that produced it. A diagnostic that says
"class collapse detected" without saying which class, how many examples and what
was predicted instead is a message nobody can act on.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..training.trainer import TrainingHistory

FAIL = "fail"
WARN = "warn"

__all__ = [
    "FAIL",
    "WARN",
    "DiagnosticThresholds",
    "Finding",
    "diagnose_classes",
    "diagnose_training",
    "failing",
    "render_findings",
]


@dataclass(frozen=True, slots=True)
class DiagnosticThresholds:
    min_support: int = 5
    """Evaluation examples a class needs before a zero prediction is a failure."""

    min_predicted_share: float = 0.8
    """Share of predictions one class may take before the run is called lop-sided."""

    min_classes_for_share: int = 3
    """Two-class problems are legitimately lop-sided; three-class ones are not."""

    critical_classes: tuple[str, ...] = ()
    min_critical_recall: float = 0.5

    max_validation_drop: float = 0.02
    """A validation macro-F1 fall larger than this counts as deterioration."""


@dataclass(frozen=True, slots=True)
class Finding:
    code: str
    severity: str
    message: str
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "evidence": dict(self.evidence),
        }


def diagnose_classes(
    truths: Sequence[str],
    predictions: Sequence[str],
    *,
    thresholds: DiagnosticThresholds | None = None,
) -> tuple[Finding, ...]:
    """Findings about what the model predicted, class by class.

    ``predictions`` must be one entry per truth, with abstentions already
    represented by whatever token the caller uses (``<abstained>`` in Kit). An
    abstention is not a prediction of any class, so it cannot mask a silent
    class - and it cannot fill one either.
    """

    if len(truths) != len(predictions):
        raise ValueError("truths and predictions have different lengths")
    thresholds = thresholds or DiagnosticThresholds()
    if not truths:
        return ()

    support = Counter(truths)
    predicted = Counter(predictions)
    findings: list[Finding] = []

    for label, count in sorted(support.items()):
        if count < thresholds.min_support:
            continue
        if predicted.get(label, 0) == 0:
            # Which class absorbed the examples is the useful part: "0 of 7" is a
            # symptom, "0 of 7, 5 of them sent to PAYMENTS" is a diagnosis.
            mistaken = Counter(
                prediction
                for truth, prediction in zip(truths, predictions, strict=True)
                if truth == label
            )
            findings.append(
                Finding(
                    code="SILENT_CLASS",
                    severity=FAIL,
                    message=(
                        f"{label} has {count} evaluation examples and received no predictions; "
                        f"its examples were predicted as {dict(mistaken.most_common(3))}"
                    ),
                    evidence={
                        "label": label,
                        "support": count,
                        "predicted": 0,
                        "predicted_as": dict(mistaken.most_common(3)),
                    },
                )
            )

    total_predicted = sum(predicted.values())
    if total_predicted and len(support) >= thresholds.min_classes_for_share:
        top_label, top_count = predicted.most_common(1)[0]
        share = top_count / total_predicted
        if share >= thresholds.min_predicted_share:
            findings.append(
                Finding(
                    code="LOP_SIDED_PREDICTIONS",
                    severity=WARN,
                    message=(
                        f"{top_count} of {total_predicted} predictions "
                        f"({share:.0%}) are {top_label}"
                    ),
                    evidence={
                        "label": top_label,
                        "predicted": top_count,
                        "total": total_predicted,
                        "share": round(share, 6),
                        "distribution": dict(predicted.most_common()),
                    },
                )
            )

    for label in thresholds.critical_classes:
        count = support.get(label, 0)
        if count == 0:
            findings.append(
                Finding(
                    code="CRITICAL_CLASS_NOT_EVALUATED",
                    severity=WARN,
                    message=(
                        f"{label} was designated critical but no evaluation example has it as "
                        "the truth, so its recall cannot be measured"
                    ),
                    evidence={"label": label, "support": 0},
                )
            )
            continue
        hits = sum(
            1
            for truth, prediction in zip(truths, predictions, strict=True)
            if truth == label and prediction == label
        )
        recall = hits / count
        if recall < thresholds.min_critical_recall:
            findings.append(
                Finding(
                    code="CRITICAL_RECALL",
                    severity=FAIL,
                    message=(
                        f"{label} recall is {recall:.0%} on {count} examples, below the "
                        f"{thresholds.min_critical_recall:.0%} floor for a class where a miss "
                        "is the expensive error"
                    ),
                    evidence={
                        "label": label,
                        "recall": round(recall, 6),
                        "support": count,
                        "threshold": thresholds.min_critical_recall,
                    },
                )
            )

    return tuple(findings)


def diagnose_training(
    history: TrainingHistory,
    *,
    thresholds: DiagnosticThresholds | None = None,
) -> tuple[Finding, ...]:
    """Findings about the training curve, not the model."""

    thresholds = thresholds or DiagnosticThresholds()
    epochs = [epoch for epoch in history.epochs if epoch.validation_macro_f1 is not None]
    if len(epochs) < 2:
        return ()

    best = max(epochs, key=lambda epoch: epoch.validation_macro_f1 or 0.0)
    last = epochs[-1]
    findings: list[Finding] = []

    best_f1 = best.validation_macro_f1 or 0.0
    last_f1 = last.validation_macro_f1 or 0.0
    if last_f1 < best_f1 - thresholds.max_validation_drop and last.train_loss < best.train_loss:
        findings.append(
            Finding(
                code="VALIDATION_DIVERGENCE",
                severity=FAIL,
                message=(
                    f"training loss fell from {best.train_loss:.4f} at epoch {best.epoch} to "
                    f"{last.train_loss:.4f} at epoch {last.epoch} while validation macro-F1 fell "
                    f"from {best_f1:.4f} to {last_f1:.4f}: the later epochs memorised"
                ),
                evidence={
                    "best_epoch": best.epoch,
                    "last_epoch": last.epoch,
                    "best_macro_f1": best_f1,
                    "last_macro_f1": last_f1,
                    "best_train_loss": best.train_loss,
                    "last_train_loss": last.train_loss,
                },
            )
        )

    if history.best_epoch and last.epoch != history.best_epoch:
        # The harness picks the weights by validation score, so this is not a
        # fault; it is the fact a reader needs before quoting the final epoch.
        findings.append(
            Finding(
                code="BEST_EPOCH_NOT_LAST",
                severity=WARN,
                message=(
                    f"the shipped weights are epoch {history.best_epoch}'s, not epoch "
                    f"{last.epoch}'s; quote the best-epoch numbers"
                ),
                evidence={"best_epoch": history.best_epoch, "last_epoch": last.epoch},
            )
        )

    return tuple(findings)


def failing(findings: Sequence[Finding]) -> bool:
    return any(finding.severity == FAIL for finding in findings)


def render_findings(findings: Sequence[Finding]) -> str:
    if not findings:
        return "no class-collapse or divergence findings"
    lines = []
    for finding in findings:
        lines.append(f"[{finding.severity}] {finding.code}: {finding.message}")
    return "\n".join(lines)
