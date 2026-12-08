from __future__ import annotations

import json
import os

import pytest

from jevkit.backbone import ReferenceEncoder, ReferenceEncoderConfig
from jevkit.calibration import Calibration
from jevkit.decision_head import CandidateFeatureSpace, DecisionHead
from jevkit.decision_head.features import FeatureSpaceConfig
from jevkit.export import (
    BundleError,
    BundleIntegrityError,
    load_bundle,
    make_model_version,
    verify_bundle,
    write_bundle,
)

LABELS = ("APPROVE", "REJECT", "ESCALATE")


def _trained(tmp_path):
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=2048, truncate_tokens=48))
    space = CandidateFeatureSpace(
        config=FeatureSpaceConfig(text_dim=encoder.dim, choice_dim=512, cross_dim=1 << 12)
    )
    head = DecisionHead(
        feature_space=space, encoder_name=encoder.name, encoder_version=encoder.version
    )
    head.weights = {index: 0.1 for index in range(1, 5)}
    head.trained_examples = 24
    head.version = "trained-3ep-seed42"
    calibration = Calibration(temperature=1.25, abstention_threshold=0.55, fitted=True, n=30)
    directory = tmp_path / "dist"
    manifest = write_bundle(
        str(directory),
        head=head,
        calibration=calibration,
        encoder=encoder,
        model_version="jevkit-1.0-test",
        known_labels=LABELS,
    )
    return encoder, head, calibration, str(directory), manifest


def test_bundle_contains_the_documented_artefacts(tmp_path) -> None:
    _, _, _, directory, manifest = _trained(tmp_path)
    files = sorted(os.listdir(directory))
    assert files == [
        "calibration.json",
        "decision_schema.json",
        "encoder.json",
        "head.json",
        "model_manifest.json",
    ]
    assert manifest["model_version"] == "jevkit-1.0-test"
    assert manifest["response_schema_version"] == "1.0"
    assert manifest["encoder"]["truncated"] is True
    assert manifest["calibration"]["temperature"] == 1.25
    assert manifest["manifest_hash"]


def test_bundle_round_trips_head_and_calibration(tmp_path) -> None:
    _, head, calibration, directory, _ = _trained(tmp_path)
    contents = load_bundle(directory)
    assert contents.head.weights == head.weights
    assert contents.calibration == calibration
    assert contents.model_version == "jevkit-1.0-test"


def test_encoder_state_is_persisted_including_idf(tmp_path) -> None:
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=1024))
    fitted = encoder.fit_idf(["card declined", "loan approved", "card stolen"])
    head = DecisionHead(
        feature_space=CandidateFeatureSpace(
            config=FeatureSpaceConfig(text_dim=1024, choice_dim=64, cross_dim=1024)
        ),
        encoder_name=fitted.name,
        encoder_version=fitted.version,
    )
    directory = str(tmp_path / "dist")
    write_bundle(directory, head=head, calibration=Calibration(), encoder=fitted)
    contents = load_bundle(directory)
    from jevkit.export import build_encoder

    rebuilt = build_encoder(directory, contents.manifest)
    assert rebuilt.idf == fitted.idf
    assert rebuilt.encode_one("card declined") == fitted.encode_one("card declined")


def test_verification_passes_for_an_untouched_bundle(tmp_path) -> None:
    _, _, _, directory, _ = _trained(tmp_path)
    report = verify_bundle(directory)
    assert report.ok is True
    assert report.manifest_hash_ok is True
    assert len(report.artifacts) == 4


def test_tampered_weights_are_detected_on_load(tmp_path) -> None:
    _, _, _, directory, _ = _trained(tmp_path)
    path = os.path.join(directory, "head.json")
    payload = json.load(open(path, encoding="utf-8"))
    payload["weights"] = [[1, 999.0]]
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)

    report = verify_bundle(directory)
    assert report.ok is False
    assert any("sha256 mismatch" in artifact.problem for artifact in report.artifacts)
    with pytest.raises(BundleIntegrityError, match="head.json"):
        load_bundle(directory)


def test_missing_artefact_is_detected(tmp_path) -> None:
    _, _, _, directory, _ = _trained(tmp_path)
    os.remove(os.path.join(directory, "calibration.json"))
    report = verify_bundle(directory)
    assert report.ok is False
    assert any(artifact.problem == "missing" for artifact in report.artifacts)


def test_edited_manifest_is_detected(tmp_path) -> None:
    _, _, _, directory, _ = _trained(tmp_path)
    path = os.path.join(directory, "model_manifest.json")
    payload = json.load(open(path, encoding="utf-8"))
    payload["model_version"] = "jevkit-9.9-forged"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    report = verify_bundle(directory)
    assert report.manifest_hash_ok is False
    assert report.ok is False


def test_verification_can_be_skipped_only_explicitly(tmp_path) -> None:
    _, _, _, directory, _ = _trained(tmp_path)
    # a loadable but altered artefact: the hash check is the only thing that notices
    path = os.path.join(directory, "calibration.json")
    payload = json.load(open(path, encoding="utf-8"))
    payload["temperature"] = 0.01
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)

    loaded = load_bundle(directory, verify=False)
    assert loaded.calibration.temperature == 0.01
    with pytest.raises(BundleIntegrityError):
        load_bundle(directory)


def test_directory_without_manifest_says_how_to_create_one(tmp_path) -> None:
    with pytest.raises(BundleError, match="jevkit export --format bundle"):
        load_bundle(str(tmp_path))


def test_audit_report_is_optional_but_hashed_when_present(tmp_path) -> None:
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=1024))
    head = DecisionHead(
        feature_space=CandidateFeatureSpace(
            config=FeatureSpaceConfig(text_dim=1024, choice_dim=64, cross_dim=1024)
        ),
        encoder_name=encoder.name,
    )
    directory = str(tmp_path / "dist")
    write_bundle(
        directory,
        head=head,
        calibration=Calibration(),
        encoder=encoder,
        audit_report={"training": {"examples": 500}, "acceptance": {"passed": False}},
    )
    contents = load_bundle(directory)
    assert contents.audit_report() == {
        "training": {"examples": 500},
        "acceptance": {"passed": False},
    }
    assert "audit_report.json" in contents.manifest["artifacts"]


def test_model_version_is_timestamped() -> None:
    from datetime import datetime, timezone

    version = make_model_version(when=datetime(2026, 8, 18, 12, 0, tzinfo=timezone.utc))
    assert version == "jevkit-1.0-20260818120000"


def test_export_is_reproducible_for_the_same_inputs(tmp_path) -> None:
    _, head, calibration, _, _ = _trained(tmp_path)
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=2048, truncate_tokens=48))
    first = write_bundle(
        str(tmp_path / "a"), head=head, calibration=calibration, encoder=encoder,
        model_version="jevkit-1.0-fixed",
    )
    second = write_bundle(
        str(tmp_path / "b"), head=head, calibration=calibration, encoder=encoder,
        model_version="jevkit-1.0-fixed",
    )
    assert first["artifacts"] == second["artifacts"]


@pytest.mark.parametrize("backbone", ["ultrabert-150m", "qwen3-embedding-0.6b"])
def test_a_neural_bundle_refuses_to_load_without_its_checkpoint(tmp_path, backbone) -> None:
    from jevkit.backbone import BackboneNotAvailable
    from jevkit.export import build_encoder

    manifest = {"encoder": {"name": backbone, "dim": 768}}

    with pytest.raises(BackboneNotAvailable, match="--checkpoint"):
        build_encoder(str(tmp_path), manifest)


@pytest.mark.parametrize("backbone", ["ultrabert-150m", "qwen3-embedding-0.6b"])
def test_a_neural_bundle_hands_the_checkpoint_to_the_backbone_loader(
    tmp_path, monkeypatch, backbone
) -> None:
    """The bundle records *which* checkpoint; the operator supplies the bytes."""

    import jevkit.backbone as backbone_module
    from jevkit.export import build_encoder

    captured: dict[str, object] = {}

    def fake_load(spec, **kwargs):
        captured["spec"] = spec
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(backbone_module, "load_backbone", fake_load)
    build_encoder(str(tmp_path), {"encoder": {"name": backbone, "dim": 768}}, checkpoint="/ckpt")

    assert captured["spec"] == backbone
    assert captured["checkpoint_path"] == "/ckpt"
    assert captured["dim"] == 768
