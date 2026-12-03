"""Int8 weight quantisation for an exported bundle (JEV-025, SPECS.md §29).

The decision head is a linear model over a sparse feature space, and its weights
are stored as JSON decimals. Int8 symmetric quantisation stores each weight as an
integer in ``[-127, 127]`` against a single per-tensor scale, which shrinks the
weight *values* by roughly a factor of four. It does not shrink the feature
indices, it does not make the dot product faster, and this module never claims it
does: on a CPU, a sparse dot product over int8 weights is exactly as fast as one
over floats unless the kernel is written for it, and there is no such kernel here.

What is measured is what is reported: the scale, the largest and mean absolute
weight error, the encoded file size before and after, and - when a validation
split is available - how often the quantised model and the full-precision model
returned the same decision. A quantisation artefact without that last number is a
claim about accuracy that nobody checked.

Symmetric (zero-point 0) because the weights are signed and roughly centred, and
because a per-tensor zero point would add a term to every score for no measured
gain on data this repository has.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

QUANTIZATION_FORMAT = "jevkit-quantization/1"
SCHEMES = ("int8-symmetric",)
QMAX = 127


class QuantizationError(ValueError):
    """A head cannot be quantised, or a quantised head cannot be read."""


@dataclass(frozen=True, slots=True)
class QuantizationReport:
    scheme: str
    scale: float
    zero_point: int
    parameters: int
    max_abs_weight: float
    max_abs_error: float
    mean_abs_error: float
    bytes_before: int
    bytes_after: int

    @property
    def ratio(self) -> float:
        if not self.bytes_before:
            return 1.0
        return round(self.bytes_after / self.bytes_before, 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": QUANTIZATION_FORMAT,
            "scheme": self.scheme,
            "zero_point": self.zero_point,
            "scale": self.scale,
            "parameters": self.parameters,
            "max_abs_weight": self.max_abs_weight,
            "max_abs_error": self.max_abs_error,
            "mean_abs_error": self.mean_abs_error,
            "bytes_before": self.bytes_before,
            "bytes_after": self.bytes_after,
            "size_ratio": self.ratio,
            "faster_inference": False,
            "note": (
                "int8 storage shrinks the weight values; it does not make inference faster in "
                "this build, which has no int8 kernel. Decisions are compared against the "
                "full-precision model on a held-out split rather than assumed equal"
            ),
        }


def quantize_weights(
    weights: Mapping[int, float], *, scheme: str = "int8-symmetric"
) -> tuple[dict[int, int], float, dict[str, float]]:
    """Quantise one weight tensor. Returns (integers, scale, error statistics)."""

    if scheme not in SCHEMES:
        raise QuantizationError(
            f"unknown quantisation scheme {scheme!r}; this build supports "
            f"{', '.join(SCHEMES)} (ONNX export is JEV-025 and not implemented)"
        )
    if not weights:
        raise QuantizationError("cannot quantise an empty weight tensor")
    for index, value in weights.items():
        if not math.isfinite(value):
            # An infinite or NaN weight would make the scale meaningless and the
            # whole tensor zero after clamping, which looks like a successful run.
            raise QuantizationError(f"weight {index} is not finite ({value!r})")

    max_abs = max(abs(value) for value in weights.values())
    if max_abs == 0.0:
        raise QuantizationError("every weight is zero; there is nothing to quantise")
    # One scale per tensor. Rounding the scale to a decimal keeps the encoded
    # value readable and the dequantised weights reproducible from the file alone.
    scale = round(max_abs / QMAX, 12)
    if scale <= 0.0:  # pragma: no cover - guarded by max_abs > 0
        raise QuantizationError("computed scale is not positive")

    quantized: dict[int, int] = {}
    errors: list[float] = []
    for index, value in sorted(weights.items()):
        raw = int(round(value / scale))
        code = max(-QMAX, min(QMAX, raw))
        quantized[index] = code
        errors.append(abs(value - code * scale))
    return quantized, scale, {
        "max_abs_weight": round(max_abs, 12),
        "max_abs_error": round(max(errors, default=0.0), 12),
        "mean_abs_error": round(sum(errors) / len(errors), 12),
    }


def dequantize_weights(quantized: Mapping[int, int], scale: float) -> dict[int, float]:
    if not math.isfinite(scale) or scale <= 0.0:
        raise QuantizationError(f"quantisation scale must be positive, got {scale!r}")
    weights: dict[int, float] = {}
    for index, code in quantized.items():
        if not isinstance(code, int) or not -QMAX <= code <= QMAX:
            raise QuantizationError(
                f"weight {index} is {code!r}, outside the int8 range -{QMAX}..{QMAX}"
            )
        weights[int(index)] = round(code * scale, 8)
    return weights


def decision_agreement(
    source, quantized, examples: Iterable[Any], *, known_labels: Sequence[str]
) -> dict[str, Any]:
    """Compare the decisions of two engines on labelled examples.

    The interesting number is not only how often they agree but how many *correct*
    decisions the quantised model loses: two models can agree on a wrong answer.
    """

    total = 0
    agreed = 0
    source_correct = 0
    quantized_correct = 0
    lost: list[str] = []
    for example in examples:
        candidates = tuple(example.choices) if example.choices else tuple(known_labels)
        if len(candidates) < 2 or len(example.labels) != 1:
            continue
        request = example.as_request(choices=candidates)
        first = source.decide(request)
        second = quantized.decide(request)
        truth = example.labels[0]
        total += 1
        agreed += int(first.decision == second.decision)
        source_correct += int(first.decision == truth)
        quantized_correct += int(second.decision == truth)
        if first.decision != second.decision and len(lost) < 5:
            lost.append(f"{example.id}: {first.decision} -> {second.decision} (truth {truth})")
    if not total:
        return {
            "examples": 0,
            "note": "no example had at least two candidates and exactly one label",
        }
    return {
        "examples": total,
        "agreement": round(agreed / total, 6),
        "source_correct": source_correct,
        "quantized_correct": quantized_correct,
        "accuracy_delta": round((quantized_correct - source_correct) / total, 6),
        "disagreements": lost,
    }


__all__ = [
    "QUANTIZATION_FORMAT",
    "QMAX",
    "SCHEMES",
    "QuantizationError",
    "QuantizationReport",
    "decision_agreement",
    "dequantize_weights",
    "quantize_weights",
]
