"""Compiler promotion criteria (SPECS.md §17.2).

The compiler stays experimental until it beats the neural baseline by a measured
margin. This module turns that sentence into a report: macro-F1 with and without
knowledge, footprint, per-update latency and gradient steps for a fact edit.

It deliberately reports *failure* as clearly as success. A compiler that cannot show
a gain must be disabled in the configuration, and the report is the evidence for
that decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..training.metrics import macro_f1


@dataclass(frozen=True, slots=True)
class PromotionCriteria:
    min_macro_f1_gain_points: float = 3.0
    min_label_efficiency: float = 0.5
    max_footprint_mb: float = 512.0
    max_update_latency_ms: float = 100.0
    max_inference_overhead: float = 0.20
    required_gradient_steps: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_macro_f1_gain_points": self.min_macro_f1_gain_points,
            "min_label_efficiency": self.min_label_efficiency,
            "max_footprint_mb": self.max_footprint_mb,
            "max_update_latency_ms": self.max_update_latency_ms,
            "max_inference_overhead": self.max_inference_overhead,
            "required_gradient_steps": self.required_gradient_steps,
        }


@dataclass(frozen=True, slots=True)
class PromotionReport:
    macro_f1_baseline: float
    macro_f1_knowledge: float
    footprint_mb: float
    update_latency_ms: float
    inference_overhead: float
    gradient_steps_for_edit: int
    labelled_examples_baseline: int
    labelled_examples_knowledge: int
    criteria: PromotionCriteria
    n: int

    @property
    def gain_points(self) -> float:
        return round((self.macro_f1_knowledge - self.macro_f1_baseline) * 100, 3)

    @property
    def label_efficiency(self) -> float:
        if self.labelled_examples_baseline <= 0:
            return 0.0
        return round(1 - self.labelled_examples_knowledge / self.labelled_examples_baseline, 6)

    def failures(self) -> list[str]:
        problems: list[str] = []
        if self.gain_points < self.criteria.min_macro_f1_gain_points:
            problems.append(
                f"macro-F1 gain {self.gain_points:+.2f}pp is below "
                f"{self.criteria.min_macro_f1_gain_points:+.2f}pp"
            )
        if self.label_efficiency < self.criteria.min_label_efficiency:
            problems.append(
                f"label efficiency {self.label_efficiency:.0%} is below "
                f"{self.criteria.min_label_efficiency:.0%}"
            )
        if self.footprint_mb > self.criteria.max_footprint_mb:
            problems.append(
                f"footprint {self.footprint_mb:.1f} MB exceeds {self.criteria.max_footprint_mb:.0f} MB"
            )
        if self.update_latency_ms > self.criteria.max_update_latency_ms:
            problems.append(
                f"fact update latency {self.update_latency_ms:.1f} ms exceeds "
                f"{self.criteria.max_update_latency_ms:.0f} ms"
            )
        if self.inference_overhead > self.criteria.max_inference_overhead:
            problems.append(
                f"inference overhead {self.inference_overhead:.0%} exceeds "
                f"{self.criteria.max_inference_overhead:.0%}"
            )
        if self.gradient_steps_for_edit > self.criteria.required_gradient_steps:
            problems.append(
                f"an explicit fact edit required {self.gradient_steps_for_edit} gradient steps"
            )
        return problems

    @property
    def promoted(self) -> bool:
        return not self.failures()

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": self.promoted,
            "n": self.n,
            "macro_f1_baseline": round(self.macro_f1_baseline, 6),
            "macro_f1_knowledge": round(self.macro_f1_knowledge, 6),
            "gain_points": self.gain_points,
            "label_efficiency": self.label_efficiency,
            "footprint_mb": self.footprint_mb,
            "update_latency_ms": self.update_latency_ms,
            "inference_overhead": self.inference_overhead,
            "gradient_steps_for_edit": self.gradient_steps_for_edit,
            "failures": self.failures(),
            "criteria": self.criteria.to_dict(),
        }


def evaluate_promotion(
    *,
    baseline_predictions: list[str],
    knowledge_predictions: list[str],
    truths: list[str],
    footprint_mb: float,
    update_latency_ms: float,
    baseline_latency_ms: float,
    knowledge_latency_ms: float,
    labelled_examples_baseline: int,
    labelled_examples_knowledge: int,
    gradient_steps_for_edit: int = 0,
    criteria: PromotionCriteria | None = None,
) -> PromotionReport:
    """Compute the promotion report from measured predictions and timings."""

    if not (len(baseline_predictions) == len(knowledge_predictions) == len(truths)):
        raise ValueError("predictions and truths must be aligned")
    overhead = 0.0
    if baseline_latency_ms > 0:
        overhead = round(knowledge_latency_ms / baseline_latency_ms - 1.0, 6)
    return PromotionReport(
        macro_f1_baseline=round(macro_f1(truths, baseline_predictions), 6),
        macro_f1_knowledge=round(macro_f1(truths, knowledge_predictions), 6),
        footprint_mb=round(footprint_mb, 4),
        update_latency_ms=round(update_latency_ms, 3),
        inference_overhead=max(overhead, 0.0),
        gradient_steps_for_edit=gradient_steps_for_edit,
        labelled_examples_baseline=labelled_examples_baseline,
        labelled_examples_knowledge=labelled_examples_knowledge,
        criteria=criteria or PromotionCriteria(),
        n=len(truths),
    )


__all__ = ["PromotionCriteria", "PromotionReport", "evaluate_promotion"]
