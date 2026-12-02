"""Int8 weight quantisation of an exported bundle (JEV-025).

What is being tested is mostly the *negative* space: a quantiser that reports a
shrunken file and nothing else is a quantiser that has not measured what it cost.
So every test here is about a number that was checked - the quantisation error,
the decision agreement, the digests after a lossy rewrite - or about a case that is
refused rather than half-handled.
"""

from __future__ import annotations

import json
import os

import pytest

from jev_kit.cli.main import main
from jev_kit.cli.paths import ProjectPaths
from jev_kit.decision_head.model import DecisionHead, HeadError
from jev_kit.export import (
    QuantizationError,
    dequantize_weights,
    quantize_bundle,
    quantize_weights,
    verify_bundle,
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


# -- the bundle -----------------------------------------------------------
@pytest.fixture()
def exported(tmp_path, monkeypatch):
    """A real project, trained and exported by the CLI."""

    monkeypatch.chdir(tmp_path)
    assert main(["init", "claims"]) == 0
    rows = []
    phrases = {
        "FRAUD": ["my card was stolen", "unrecognised transaction", "card used overseas"],
        "PAYMENTS": ["payment declined", "transfer not arrived", "refund missing"],
        "SUPPORT": ["reset my password", "app crashes on login", "statements missing"],
    }
    for label, items in phrases.items():
        for index in range(20):
            rows.append({"question": f"{items[index % 3]} (ref {index})", "label": label})
    dataset = tmp_path / "claims.csv"
    with open(dataset, "w", newline="", encoding="utf-8") as handle:
        import csv as _csv

        writer = _csv.DictWriter(handle, fieldnames=["question", "label"])
        writer.writeheader()
        writer.writerows(rows)
    paths = ProjectPaths(str(tmp_path / "claims"))
    assert main(["-C", paths.root, "data", "import", str(dataset)]) == 0
    assert main(["-C", paths.root, "data", "split"]) == 0
    assert main(["-C", paths.root, "train", "--epochs", "2"]) == 0
    assert main(["-C", paths.root, "export", "--output", "dist"]) == 0
    return paths


def test_quantising_a_bundle_keeps_it_verifiable(exported):
    directory = os.path.join(exported.root, "dist")
    before = verify_bundle(directory)
    assert before.ok

    report = quantize_bundle(directory)
    after = verify_bundle(directory)
    assert after.ok and after.manifest_hash_ok
    assert report["scheme"] == "int8-symmetric"
    assert report["parameters"] > 0
    assert report["bytes_after"] < report["bytes_before"]
    assert report["faster_inference"] is False


def test_the_quantised_bundle_is_a_different_artefact(exported):
    directory = os.path.join(exported.root, "dist")
    report = quantize_bundle(directory)
    manifest = json.loads(
        open(os.path.join(directory, "model_manifest.json"), encoding="utf-8").read()
    )
    assert report["model_version"] == manifest["model_version"]
    assert manifest["model_version"].endswith("-int8")
    assert manifest["quantization"]["scheme"] == "int8-symmetric"
    assert "quantization.json" in manifest["artifacts"]


def test_quantising_twice_is_refused(exported):
    directory = os.path.join(exported.root, "dist")
    quantize_bundle(directory)
    with pytest.raises(Exception, match="already quantised"):
        quantize_bundle(directory)


def test_a_tampered_bundle_is_not_quantised(exported):
    directory = os.path.join(exported.root, "dist")
    head = os.path.join(directory, "head.json")
    with open(head, "a", encoding="utf-8") as handle:
        handle.write(" ")
    with pytest.raises(Exception, match="does not verify"):
        quantize_bundle(directory)


def test_the_cli_reports_what_the_quantisation_cost(exported, capsys):
    capsys.readouterr()
    assert main(["-C", exported.root, "export", "--output", "dist8", "--quantize", "int8"]) == 0
    out = capsys.readouterr().out
    assert "int8-symmetric" in out
    assert "inference is not faster" in out
    assert "validation examples" in out


def test_the_cli_export_report_carries_the_measurements(exported):
    destination = os.path.join(exported.root, "dist8")
    assert main(["-C", exported.root, "export", "--output", "dist8", "--quantize", "int8"]) == 0
    report = json.loads(open(os.path.join(destination, "export_report.json"), encoding="utf-8").read())
    assert report["quantization"]["scheme"] == "int8-symmetric"
    assert report["quantization"]["bytes_after"] < report["quantization"]["bytes_before"]
    agreement = report["agreement"]
    assert agreement["examples"] > 0
    assert 0.0 <= agreement["agreement"] <= 1.0
    # on separable synthetic data, quantisation must not change a decision
    assert agreement["agreement"] == 1.0


def test_a_plain_export_reports_no_quantisation(exported):
    destination = os.path.join(exported.root, "plain")
    assert main(["-C", exported.root, "export", "--output", "plain"]) == 0
    report = json.loads(open(os.path.join(destination, "export_report.json"), encoding="utf-8").read())
    assert report["quantization"] is None
    assert report["agreement"] is None


def test_serving_a_quantised_bundle_says_so(exported):
    from jev_kit.api import DecisionApi

    assert main(["-C", exported.root, "export", "--output", "dist8", "--quantize", "int8"]) == 0
    api = DecisionApi.from_bundle(os.path.join(exported.root, "dist8"))
    payload = json.loads(api.handle("GET", "/v1/models").body())
    assert payload["model_version"].endswith("-int8")
    assert payload["head"]["quantization"]["scheme"] == "int8-symmetric"
    assert any("no int8 kernel" in note for note in payload["limitations"])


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
