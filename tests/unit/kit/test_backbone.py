from __future__ import annotations

import hashlib
import os

import pytest

from jevkit.backbone import (
    BackboneNotAvailable,
    CheckpointNotAvailable,
    CheckpointVerificationError,
    REFERENCE_BACKBONE,
    ReferenceEncoder,
    ReferenceEncoderConfig,
    QWEN3_BACKBONE,
    SparseVector,
    ULTRA_BACKBONE,
    backbone_inventory,
    load_backbone,
    verification_status,
)
from jevkit.backbone.verification import (
    PINNED_CHECKPOINTS,
    QWEN3_EMBEDDING_06B,
    ULTRA_BERT_150M,
    ArtifactPin,
    CheckpointPin,
    register_pin,
    verify_checkpoint,
    verify_checkpoint_directory,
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


def _pinned_directory(tmp_path, files: dict[str, bytes] | None = None) -> str:
    """A directory of stand-in files with a pin that matches them.

    The point is to reach the code *after* verification without a 760 MB download:
    what the loader does with a verified directory and a missing runtime is a real
    failure mode, and it is the one an operator hits first.
    """

    files = files or {"model.safetensors": b"weights", "config.json": b"{}"}
    for name, payload in files.items():
        (tmp_path / name).write_bytes(payload)
    register_pin(
        CheckpointPin(
            backbone=ULTRA_BACKBONE,
            revision="rev-1",
            sha256=hashlib.sha256(b"weights").hexdigest(),
            license="apache-2.0",
            parameter_count=150_000_000,
            context_tokens=512,
            verified_by="release-engineering",
            verification_date="2026-08-20",
            artifacts=tuple(
                ArtifactPin(
                    name=name,
                    sha256=hashlib.sha256(payload).hexdigest(),
                    bytes=len(payload),
                )
                for name, payload in files.items()
            ),
        )
    )
    return str(tmp_path)


def test_matching_pin_but_no_torch_fails_with_install_hint(tmp_path) -> None:
    directory = _pinned_directory(tmp_path)
    with pytest.raises(BackboneNotAvailable, match="jevkit\\[ultrabert\\]"):
        load_backbone(ULTRA_BACKBONE, checkpoint_path=directory)


def test_a_lone_weights_file_is_refused_before_it_is_loaded(tmp_path) -> None:
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"weights")
    _pinned_directory(tmp_path)
    with pytest.raises(BackboneNotAvailable, match="not a checkpoint directory"):
        load_backbone(ULTRA_BACKBONE, checkpoint_path=str(checkpoint))


def test_one_wrong_file_in_the_directory_refuses_the_whole_directory(tmp_path) -> None:
    directory = _pinned_directory(tmp_path)
    (tmp_path / "config.json").write_bytes(b'{"tampered": true}')
    with pytest.raises(CheckpointVerificationError, match="config.json"):
        load_backbone(ULTRA_BACKBONE, checkpoint_path=directory)


def test_verify_checkpoint_directory_reports_every_file(tmp_path) -> None:
    directory = _pinned_directory(tmp_path)
    report = verify_checkpoint_directory(directory)
    assert report.ok is True
    assert report.missing == () and report.mismatched == ()
    assert {item.name for item in report.artifacts} == {"model.safetensors", "config.json"}
    assert report.to_dict()["ok"] is True


def test_verify_checkpoint_directory_names_missing_and_mismatched_files(tmp_path) -> None:
    directory = _pinned_directory(tmp_path)
    os.remove(str(tmp_path / "config.json"))
    (tmp_path / "model.safetensors").write_bytes(b"not the weights")
    report = verify_checkpoint_directory(directory)
    assert report.ok is False
    problems = {item.name: item.problem for item in report.artifacts}
    assert problems["model.safetensors"].startswith("sha256 mismatch: expected ")
    assert problems["config.json"] == "missing"
    assert set(report.missing) == {"config.json"}
    assert set(report.mismatched) == {"model.safetensors"}


def test_verify_checkpoint_directory_refuses_a_single_file(tmp_path) -> None:
    _pinned_directory(tmp_path)
    with pytest.raises(CheckpointNotAvailable, match="not a directory"):
        verify_checkpoint_directory(str(tmp_path / "model.safetensors"))


def test_the_real_pin_describes_four_files_and_names_what_is_unverified() -> None:
    pin = ULTRA_BERT_150M
    assert pin.repository == "dmis-lab/UltraBERT-150M"
    assert len(pin.revision) == 40
    assert {artifact.name for artifact in pin.artifacts} == {
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    }
    assert pin.weights is not None and pin.weights.name == "model.safetensors"
    # Every digest is a full sha256, not a truncated display form.
    assert all(len(artifact.sha256) == 64 for artifact in pin.artifacts)
    # The pin states its own limits rather than letting a reader infer none.
    assert "MPS and CUDA" in pin.notes and "unverified" in pin.notes.lower()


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


def test_status_reports_the_open_blocker_when_nothing_is_pinned() -> None:
    status = verification_status()
    assert status["pinned"] == []
    assert status["unpinned"] == [ULTRA_BACKBONE, QWEN3_BACKBONE]
    assert "JEV-002" in str(status["blocker"])


def test_status_reports_the_pin_and_what_it_does_not_prove() -> None:
    register_pin(ULTRA_BERT_150M)
    status = verification_status()
    assert status["pinned"] == [ULTRA_BACKBONE]
    assert status["unpinned"] == [QWEN3_BACKBONE]
    assert "JEV-030" in str(status["blocker"])
    # A pin says what the bytes are; it does not say how good the model is.
    assert "fine-tuned comparison" in str(status["blocker"])
    assert status["pins"][0]["repository"] == "dmis-lab/UltraBERT-150M"
    assert len(status["pins"][0]["artifacts"]) == 4


def test_both_pins_are_real_and_distinct() -> None:
    """Two pins, two artefacts: a copy-paste that reused a digest would fail here."""

    pins = [ULTRA_BERT_150M, QWEN3_EMBEDDING_06B]
    assert [pin.backbone for pin in pins] == [ULTRA_BACKBONE, QWEN3_BACKBONE]
    assert len({pin.sha256 for pin in pins}) == 2
    assert len({pin.revision for pin in pins}) == 2
    assert all(pin.license == "apache-2.0" for pin in pins)
    assert QWEN3_EMBEDDING_06B.parameter_count == 595_776_512
    assert QWEN3_EMBEDDING_06B.context_tokens == 32_768


def test_the_qwen3_pin_lists_every_file_the_loader_reads() -> None:
    names = {artifact.name for artifact in QWEN3_EMBEDDING_06B.artifacts}
    assert names == {"model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"}
    weights = QWEN3_EMBEDDING_06B.weights
    assert weights is not None and weights.bytes == 1_191_586_416


def test_the_qwen3_loader_refuses_a_directory_that_is_not_the_pin(tmp_path) -> None:
    """A stand-in directory under the qwen3 name reaches the same gate as UltraBERT."""

    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "config.json").write_bytes(b"{}")
    register_pin(
        CheckpointPin(
            backbone=QWEN3_BACKBONE,
            revision="rev-qwen3",
            sha256=hashlib.sha256(b"weights").hexdigest(),
            license="apache-2.0",
            parameter_count=595_776_512,
            context_tokens=32_768,
            verified_by="release-engineering",
            verification_date="2026-12-08",
            artifacts=(
                ArtifactPin("model.safetensors", hashlib.sha256(b"weights").hexdigest(), 7),
                ArtifactPin("config.json", hashlib.sha256(b"{}").hexdigest(), 2),
            ),
        )
    )
    with pytest.raises(BackboneNotAvailable):
        load_backbone(QWEN3_BACKBONE, checkpoint_path=str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_bytes(b'{"tampered": true}')
    with pytest.raises(CheckpointVerificationError, match="config.json"):
        load_backbone(QWEN3_BACKBONE, checkpoint_path=str(tmp_path))


def test_a_qwen3_backbone_without_a_checkpoint_does_not_fall_back() -> None:
    with pytest.raises(CheckpointNotAvailable, match="qwen3-embedding-0.6b"):
        load_backbone(QWEN3_BACKBONE)


def test_a_pinned_backbone_is_not_reported_available_without_the_runtime() -> None:
    register_pin(ULTRA_BERT_150M)
    entry = {item["name"]: item for item in backbone_inventory()}[ULTRA_BACKBONE]
    assert entry["available"] is False
    assert "JEV-030" in entry["note"]
    assert "torch" in entry["note"]


def test_inventory_marks_certification_state() -> None:
    inventory = {entry["name"]: entry for entry in backbone_inventory()}
    assert inventory[REFERENCE_BACKBONE]["available"] is True
    assert inventory[REFERENCE_BACKBONE]["certified"] is False
    assert inventory[ULTRA_BACKBONE]["available"] is False
    assert inventory[QWEN3_BACKBONE]["available"] is False
    # Nothing here is certified: a pin is not a quality claim.
    assert {entry["certified"] for entry in inventory.values()} == {False}


def test_unknown_backbone_lists_supported_names() -> None:
    with pytest.raises(BackboneNotAvailable, match="reference-hashing"):
        load_backbone("megabert-9b")


def test_encoder_protocol_is_satisfied(tmp_path) -> None:
    encoder = load_backbone(REFERENCE_BACKBONE, dim=1024)
    assert encoder.dim == 1024
    assert encoder.truncated is True
    assert os.path.exists(str(tmp_path))


def test_the_protocol_requires_the_single_text_method_the_engine_calls() -> None:
    """A backbone that only implements ``encode`` trains fine and then 500s.

    That is exactly what happened when Qwen3 was wired in: training used the
    batch method, and the first served request raised ``AttributeError`` on
    ``encode_one``. The protocol now names it, so ``isinstance`` catches it.
    """

    from jevkit.backbone.base import Encoder

    class _BatchOnly:
        name = "batch-only"
        version = "1"
        dim = 16
        truncated = True

        def encode(self, texts):
            return [SparseVector((0,), (1.0,)) for _ in texts]

        def describe(self):
            return {}

    assert not isinstance(_BatchOnly(), Encoder)
    assert isinstance(ReferenceEncoder(), Encoder)


def test_every_neural_encoder_has_encode_one() -> None:
    from jevkit.backbone.qwen3_embedding import Qwen3EmbeddingEncoder
    from jevkit.backbone.ultrabert import UltraBertEncoder

    for cls in (Qwen3EmbeddingEncoder, UltraBertEncoder):
        assert callable(getattr(cls, "encode_one", None)), cls.__name__
