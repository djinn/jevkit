"""Int8 weight quantisation of an exported bundle (JEV-025).

What is being tested is mostly the *negative* space: a quantiser that reports a
shrunken file and nothing else is a quantiser that has not measured what it cost.
So every test here is about a number that was checked - the quantisation error,
the decision agreement, the digests after a lossy rewrite - or about a case that is
refused rather than half-handled.
"""

from __future__ import annotations

import json

import pytest

from jev_kit.decision_head.model import DecisionHead, HeadError
from jev_kit.export.quantize import (
    QuantizationError,
    dequantize_weights,
    quantize_weights,
)
from jev_kit.export.quantize import decision_agreement


def _weights() -> dict[int, float]:
    return {1: 0.5, 2: -0.25, 3: 0.0, 4: 1.0, 5: -1.0, 6: 0.0125}


# -- the arithmetic -------------------------------------------------------
def test_quantisation_error_is_bounded_by_half_a_step():
    codes, scale, stats = quantize_weights(_weights())
    back = dequantize_weights(codes, scale)
    assert set(back) == set(_weights())
    # half a step is the largest error rounding can produce; the extra tolerance
    # covers the scale being stored at 12 decimals and the weights at 8
    for index, value in _weights().items():
        assert abs(back[index] - value) <= scale / 2 + 1e-8
    assert stats["max_abs_error"] <= scale / 2 + 1e-8


def test_the_largest_weight_survives_exactly():
    # symmetric scaling puts the largest magnitude at +-127, so it round-trips
    codes, scale, _ = quantize_weights(_weights())
    back = dequantize_weights(codes, scale)
    assert abs(back[4] - 1.0) < 1e-9
    assert abs(back[5] + 1.0) < 1e-9
    assert codes[4] == 127 and codes[5] == -127


def test_zero_weights_stay_zero():
    codes, scale, _ = quantize_weights(_weights())
    assert codes[3] == 0
    assert dequantize_weights(codes, scale)[3] == 0.0


def test_an_unknown_scheme_names_the_ticket():
    with pytest.raises(QuantizationError, match="JEV-025"):
        quantize_weights(_weights(), scheme="onnx")


def test_an_empty_or_all_zero_tensor_is_refused():
    with pytest.raises(QuantizationError, match="empty"):
        quantize_weights({})
    with pytest.raises(QuantizationError, match="every weight is zero"):
        quantize_weights({1: 0.0, 2: 0.0})


def test_a_non_finite_weight_is_refused():
    with pytest.raises(QuantizationError, match="not finite"):
        quantize_weights({1: float("nan")})
    with pytest.raises(QuantizationError, match="not finite"):
        quantize_weights({1: float("inf")})


def test_a_corrupt_quantised_tensor_is_refused_not_clamped():
    with pytest.raises(QuantizationError, match="outside the int8 range"):
        dequantize_weights({1: 5000}, 0.01)
    with pytest.raises(QuantizationError, match="scale must be positive"):
        dequantize_weights({1: 1}, 0.0)


# -- the head file --------------------------------------------------------
def test_a_quantised_head_round_trips_through_its_file(tmp_path):
    codes, scale, _ = quantize_weights(_weights())
    from jev_kit.decision_head.features import CandidateFeatureSpace, FeatureSpaceConfig

    head = DecisionHead(
        feature_space=CandidateFeatureSpace(config=FeatureSpaceConfig(text_dim=64)),
        weights=dequantize_weights(codes, scale),
        quantization={"scheme": "int8-symmetric", "scale": scale, "zero_point": 0},
    )
    path = head.save(str(tmp_path / "head.json"))
    payload = json.loads(open(path, encoding="utf-8").read())
    assert payload["quantization"]["scheme"] == "int8-symmetric"
    assert all(isinstance(value, int) for _, value in payload["weights"])

    reloaded = DecisionHead.load(path)
    assert reloaded.quantization["scale"] == scale
    assert reloaded.weights == head.weights


def test_a_quantised_head_in_an_unknown_scheme_is_refused(tmp_path):
    from jev_kit.decision_head.features import CandidateFeatureSpace, FeatureSpaceConfig

    head = DecisionHead(
        feature_space=CandidateFeatureSpace(config=FeatureSpaceConfig(text_dim=64)), weights={1: 0.5}
    )
    payload = head.to_dict()
    payload["quantization"] = {"scheme": "fp4", "scale": 0.1}
    payload["weights"] = [[1, 5]]
    path = tmp_path / "head.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(HeadError, match="int8-symmetric"):
        DecisionHead.load(str(path))


# -- the agreement measurement -------------------------------------------
class _StubEngine:
    def __init__(self, answers):
        self.answers = answers
        self.index = 0

    def decide(self, request):
        decision = self.answers[self.index % len(self.answers)]
        self.index += 1

        class Response:
            pass

        response = Response()
        response.decision = decision
        return response


def _examples():
    from jev_contracts.records import DecisionExample

    return [
        DecisionExample(id="1", question="a", labels=("YES",), choices=("YES", "NO")),
        DecisionExample(id="2", question="b", labels=("YES",), choices=("YES", "NO")),
        # two labels: multi-label, and the comparison scores single decisions only
        DecisionExample(
            id="3",
            question="c",
            labels=("NO", "YES"),
            choices=("YES", "NO"),
            decision_type="multi_label",
        ),
    ]


def test_agreement_counts_disagreements_and_lost_correct_answers():
    source = _StubEngine(["YES", "YES"])
    quantized = _StubEngine(["YES", "NO"])
    report = decision_agreement(source, quantized, _examples(), known_labels=("YES", "NO"))
    # the third example has one candidate and is skipped
    assert report["examples"] == 2
    assert report["agreement"] == 0.5
    assert report["source_correct"] == 2
    assert report["quantized_correct"] == 1
    assert report["accuracy_delta"] == -0.5
    assert report["disagreements"] and "YES -> NO" in report["disagreements"][0]


def test_agreement_says_so_when_nothing_could_be_compared():
    report = decision_agreement(_StubEngine(["YES"]), _StubEngine(["YES"]), [], known_labels=())
    assert report["examples"] == 0
    assert "no example" in report["note"]
