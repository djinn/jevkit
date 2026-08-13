from __future__ import annotations

import hashlib
import os

import pytest

from jev_kit.backbone import (
    BackboneNotAvailable,
    CheckpointNotAvailable,
    CheckpointVerificationError,
    REFERENCE_BACKBONE,
    ReferenceEncoder,
    ReferenceEncoderConfig,
    SparseVector,
    ULTRA_BACKBONE,
    backbone_inventory,
    load_backbone,
    verification_status,
)
from jev_kit.backbone.verification import (
    PINNED_CHECKPOINTS,
    CheckpointPin,
    register_pin,
    verify_checkpoint,
)


@pytest.fixture(autouse=True)
def _clean_pins():
    saved = dict(PINNED_CHECKPOINTS)
    PINNED_CHECKPOINTS.clear()
    yield
    PINNED_CHECKPOINTS.clear()
    PINNED_CHECKPOINTS.update(saved)


def test_reference_encoder_is_deterministic_across_instances() -> None:
    first = ReferenceEncoder(config=ReferenceEncoderConfig(dim=2048))
    second = ReferenceEncoder(config=ReferenceEncoderConfig(dim=2048))
    vector_a = first.encode_one("My card was declined at the terminal")
    vector_b = second.encode_one("My card was declined at the terminal")
    assert vector_a == vector_b


def test_reference_encoder_output_is_l2_normalised() -> None:
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=2048))
    vector = encoder.encode_one("lost card and declined payment")
    norm = sum(value * value for value in vector.values) ** 0.5
    assert norm == pytest.approx(1.0, abs=1e-3)
    assert list(vector.indices) == sorted(vector.indices)


def test_empty_text_yields_empty_vector() -> None:
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=2048))
    assert encoder.encode_one("   ") == SparseVector((), ())


def test_tokens_are_truncated_to_the_context_budget() -> None:
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=2048, truncate_tokens=8))
    long_text = " ".join(f"token{index}" for index in range(500))
    short_text = " ".join(f"token{index}" for index in range(8))
    assert encoder.encode_one(long_text) == encoder.encode_one(short_text)


def test_camel_case_and_punctuation_are_handled() -> None:
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=2048))
    assert "lost" in encoder.tokenize("LOST_CARD")
    assert encoder.tokenize("CardDeclined!") == ["card", "declined"]


def test_idf_changes_the_representation_without_mutating() -> None:
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=2048))
    fitted = encoder.fit_idf(["card declined", "card stolen", "loan application"])
    assert encoder.idf == {}
    assert fitted.idf != {}
    assert fitted.encode_one("card declined card") != encoder.encode_one("card declined card")


def test_describe_is_honest_about_being_a_stand_in() -> None:
    description = ReferenceEncoder().describe()
    assert description["truncated"] is True
    assert "not UltraBERT" in str(description["note"])


def test_dim_must_be_power_of_two() -> None:
    with pytest.raises(ValueError):
        ReferenceEncoder(config=ReferenceEncoderConfig(dim=2000))


def test_ultrabert_refuses_to_load_without_a_pin(tmp_path) -> None:
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"weights")
    with pytest.raises(CheckpointNotAvailable, match="no verified checkpoint pin"):
        load_backbone(ULTRA_BACKBONE, checkpoint_path=str(checkpoint))


def test_ultrabert_without_checkpoint_path_does_not_fall_back(tmp_path) -> None:
    with pytest.raises(CheckpointNotAvailable, match="refusing to fall back"):
        load_backbone(ULTRA_BACKBONE)


def test_pin_mismatch_refuses_to_load(tmp_path) -> None:
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"weights")
    register_pin(
        CheckpointPin(
            backbone=ULTRA_BACKBONE,
            revision="rev-1",
            sha256="0" * 64,
            license="apache-2.0",
            parameter_count=150_000_000,
            context_tokens=512,
            verified_by="release-engineering",
            verification_date="2026-08-20",
        )
    )
    with pytest.raises(CheckpointVerificationError, match="digest mismatch"):
        load_backbone(ULTRA_BACKBONE, checkpoint_path=str(checkpoint))


def test_matching_pin_but_no_torch_fails_with_install_hint(tmp_path) -> None:
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"weights")
    digest = hashlib.sha256(b"weights").hexdigest()
    register_pin(
        CheckpointPin(
            backbone=ULTRA_BACKBONE,
            revision="rev-1",
            sha256=digest,
            license="apache-2.0",
            parameter_count=150_000_000,
            context_tokens=512,
            verified_by="release-engineering",
            verification_date="2026-08-20",
        )
    )
    with pytest.raises(BackboneNotAvailable, match="jev-kit\\[ultrabert\\]"):
        load_backbone(ULTRA_BACKBONE, checkpoint_path=str(checkpoint))


def test_verify_checkpoint_accepts_an_out_of_band_digest(tmp_path) -> None:
    checkpoint = tmp_path / "model.bin"
    checkpoint.write_bytes(b"payload")
    digest = hashlib.sha256(b"payload").hexdigest()
    verification = verify_checkpoint(str(checkpoint), expected_sha256=digest)
    assert verification.sha256 == digest
    assert verification.bytes == len(b"payload")
    assert verification.pin.verified_by == "out-of-band-hash"


def test_missing_checkpoint_is_reported_as_such(tmp_path) -> None:
    with pytest.raises(CheckpointNotAvailable, match="not found"):
        verify_checkpoint(str(tmp_path / "nope.bin"), expected_sha256="0" * 64)


def test_register_pin_rejects_placeholders() -> None:
    with pytest.raises(ValueError, match="licence"):
        register_pin(
            CheckpointPin(
                backbone=ULTRA_BACKBONE,
                revision="r",
                sha256="a" * 64,
                license=" ",
                parameter_count=1,
                context_tokens=1,
                verified_by="someone",
                verification_date="2026-08-20",
            )
        )
    with pytest.raises(ValueError, match="verified it"):
        register_pin(
            CheckpointPin(
                backbone=ULTRA_BACKBONE,
                revision="r",
                sha256="a" * 64,
                license="mit",
                parameter_count=1,
                context_tokens=1,
                verified_by="",
                verification_date="2026-08-20",
            )
        )
    with pytest.raises(ValueError, match="64-character"):
        register_pin(
            CheckpointPin(
                backbone=ULTRA_BACKBONE,
                revision="r",
                sha256="abc",
                license="mit",
                parameter_count=1,
                context_tokens=1,
                verified_by="someone",
                verification_date="2026-08-20",
            )
        )


def test_status_reports_the_open_blocker() -> None:
    status = verification_status()
    assert status["pinned"] == []
    assert status["unpinned"] == [ULTRA_BACKBONE]
    assert "JEV-002" in str(status["blocker"])


def test_inventory_marks_certification_state() -> None:
    inventory = {entry["name"]: entry for entry in backbone_inventory()}
    assert inventory[REFERENCE_BACKBONE]["available"] is True
    assert inventory[REFERENCE_BACKBONE]["certified"] is False
    assert inventory[ULTRA_BACKBONE]["available"] is False


def test_unknown_backbone_lists_supported_names() -> None:
    with pytest.raises(BackboneNotAvailable, match="reference-hashing"):
        load_backbone("megabert-9b")


def test_encoder_protocol_is_satisfied(tmp_path) -> None:
    encoder = load_backbone(REFERENCE_BACKBONE, dim=1024)
    assert encoder.dim == 1024
    assert encoder.truncated is True
    assert os.path.exists(str(tmp_path))
