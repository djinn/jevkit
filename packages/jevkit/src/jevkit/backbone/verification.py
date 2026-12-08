"""Checkpoint verification gate for the UltraBERT backbone (JEV-002, JEV-030).

SPECS.md §12.1 says the exact checkpoint, licence, context limit and published
advantages "must be independently verified before implementation is locked", and
§48 lists checkpoint verification as an open blocker. This module is that gate: a
backbone cannot be loaded unless a pin exists *and* the bytes on disk match it.

The pin is not a claim, it is a record. One entry, for
``dmis-lab/UltraBERT-150M`` at one commit, with the digest of every file the
loader reads. It was produced by downloading that commit, hashing each file,
counting the parameters of the loaded model and running a forward and backward
pass on a CPU; the evidence and the numbers are in
``docs/backbones/ultrabert-150m.md``. What it does not say is that MPS or CUDA
have been exercised - they have not, on the machine that wrote this - and the pin
does not make those claims.

Adding a second entry is a research task, not a code change: a wrong pin is worse
than no pin, because it lets an unverified artefact pass the check that exists to
stop exactly that.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

from .base import BackboneNotAvailable


class CheckpointNotAvailable(BackboneNotAvailable):
    """No verified pin exists for the requested backbone."""


class CheckpointVerificationError(BackboneNotAvailable):
    """A pin exists but the artefact on disk does not match it."""


@dataclass(frozen=True, slots=True)
class ArtifactPin:
    """One file the loader reads, and the digest that file must have."""

    name: str
    sha256: str
    bytes: int

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "sha256": self.sha256, "bytes": self.bytes}


@dataclass(frozen=True, slots=True)
class CheckpointPin:
    backbone: str
    revision: str
    sha256: str
    license: str
    parameter_count: int
    context_tokens: int
    verified_by: str
    verification_date: str
    notes: str = ""
    repository: str = ""
    artifacts: tuple[ArtifactPin, ...] = ()

    @property
    def weights(self) -> ArtifactPin | None:
        for artifact in self.artifacts:
            if artifact.name.endswith(".safetensors"):
                return artifact
        return None

    def to_dict(self) -> dict[str, object]:
        return {
            "backbone": self.backbone,
            "repository": self.repository,
            "revision": self.revision,
            "sha256": self.sha256,
            "license": self.license,
            "parameter_count": self.parameter_count,
            "context_tokens": self.context_tokens,
            "verified_by": self.verified_by,
            "verification_date": self.verification_date,
            "notes": self.notes,
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
        }


ULTRA_BERT_150M = CheckpointPin(
    backbone="ultrabert-150m",
    repository="dmis-lab/UltraBERT-150M",
    revision="545ac9d9c7aece444f014ada5a1e9818132b4d35",
    sha256="cade6bc9f5a0e7430a323fa2a0065a7d851b1751fa55b3df5a56212b6e084f44",
    license="apache-2.0",
    parameter_count=151_032_576,
    context_tokens=32_768,
    verified_by="jevkit JEV-030 verification run (CPU, torch 2.15.0+cpu, transformers 5.25.1)",
    verification_date="2026-12-04",
    notes=(
        "151M-parameter English bidirectional encoder, 24 layers, hidden 768, vocab 49152, "
        "native 32K context, Apache-2.0. Loads through transformers 5.25.1 without remote "
        "code: the repository's modeling_ultrabert.py is not executed. Weights are a "
        "separate 760 MB download and are not in this repository. MPS and CUDA were not "
        "available on the verifying machine and remain unverified (JEV-030 030.7, 030.8)."
    ),
    artifacts=(
        ArtifactPin(
            name="model.safetensors",
            sha256="cade6bc9f5a0e7430a323fa2a0065a7d851b1751fa55b3df5a56212b6e084f44",
            bytes=759_869_312,
        ),
        ArtifactPin(
            name="config.json",
            sha256="fa964fef36aad5866bcbb9393a26644a9ab9403aeec8a76b8cf0803be93c59dc",
            bytes=1_717,
        ),
        ArtifactPin(
            name="tokenizer.json",
            sha256="38734bb17ef19f84c67b5eb5692bea19801ffd02cb5c5ffc11429e76b0242e08",
            bytes=3_523_470,
        ),
        ArtifactPin(
            name="tokenizer_config.json",
            sha256="3a612a73deb56eb875a917534a2436ee1934e0c6b9458e28b326cb3bfb4661a9",
            bytes=765,
        ),
    ),
)

QWEN3_EMBEDDING_06B = CheckpointPin(
    backbone="qwen3-embedding-0.6b",
    repository="Qwen/Qwen3-Embedding-0.6B",
    revision="97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    sha256="0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd",
    license="apache-2.0",
    parameter_count=595_776_512,
    context_tokens=32_768,
    verified_by="jevkit Qwen3-Embedding verification run (CPU, torch 2.15.0+cpu, transformers 5.25.1)",
    verification_date="2026-12-08",
    notes=(
        "595M-parameter decoder used as an encoder: 28 layers, hidden 1024, 16 heads with 8 "
        "KV heads, head_dim 128, intermediate 3072, tied embeddings, vocab 151669, native 32K "
        "context, Apache-2.0. Pooling is last-token with left padding, then L2 normalisation; "
        "weights ship as bfloat16 and are materialised as float32 for CPU. Loads through "
        "transformers 5.25.1 without remote code. The 1.19 GB of weights are a separate "
        "download and are not in this repository. MPS and CUDA were not exercised."
    ),
    artifacts=(
        ArtifactPin(
            name="model.safetensors",
            sha256="0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd",
            bytes=1_191_586_416,
        ),
        ArtifactPin(
            name="config.json",
            sha256="b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9",
            bytes=727,
        ),
        ArtifactPin(
            name="tokenizer.json",
            sha256="def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
            bytes=11_423_705,
        ),
        ArtifactPin(
            name="tokenizer_config.json",
            sha256="253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
            bytes=9_706,
        ),
    ),
)

PINNED_CHECKPOINTS: dict[str, CheckpointPin] = {
    "ultrabert-150m": ULTRA_BERT_150M,
    "qwen3-embedding-0.6b": QWEN3_EMBEDDING_06B,
}
"""Verified pins, and the evidence for each is in docs/backbones/."""


@dataclass(frozen=True, slots=True)
class CheckpointVerification:
    backbone: str
    path: str
    sha256: str
    bytes: int
    pin: CheckpointPin

    def to_dict(self) -> dict[str, object]:
        return {
            "backbone": self.backbone,
            "path": self.path,
            "sha256": self.sha256,
            "bytes": self.bytes,
            "pin": self.pin.to_dict(),
        }


def register_pin(pin: CheckpointPin) -> None:
    """Record a completed verification.

    Refuses pins that could never pass: a pin with no licence, no digest or an
    unstated verifier is a placeholder, and placeholders are how unverified
    artefacts get shipped.
    """

    if len(pin.sha256) != 64:
        raise ValueError("pin.sha256 must be a 64-character hex digest")
    if not pin.license.strip():
        raise ValueError("a pin must state the artefact licence")
    if not pin.verified_by.strip():
        raise ValueError("a pin must record who verified it")
    if len({artifact.name for artifact in pin.artifacts}) != len(pin.artifacts):
        raise ValueError("a pin lists the same file twice")
    for artifact in pin.artifacts:
        if len(artifact.sha256) != 64:
            raise ValueError(f"artifact {artifact.name!r} needs a 64-character digest")
        if artifact.bytes <= 0:
            raise ValueError(f"artifact {artifact.name!r} must record a size")
    PINNED_CHECKPOINTS[pin.backbone] = pin


def pinned_backbones() -> tuple[str, ...]:
    return tuple(sorted(PINNED_CHECKPOINTS))


def verify_checkpoint(
    path: str, *, backbone: str = "ultrabert-150m", expected_sha256: str | None = None
) -> CheckpointVerification:
    """Verify ``path`` against the registered pin for ``backbone``.

    ``expected_sha256`` allows a caller to verify against a hash delivered out of
    band (a signed bundle header) when no local pin exists yet.
    """

    pin = PINNED_CHECKPOINTS.get(backbone)
    expected = expected_sha256 or (pin.sha256 if pin else None)
    if expected is None:
        raise CheckpointNotAvailable(
            f"no verified checkpoint pin for {backbone!r}. Run the verification task "
            "(licence review, revision pin, sha256, parameter count, context limit) and "
            "register it with jevkit.backbone.verification.register_pin before loading. "
            "Until then use --backbone reference-hashing for development runs."
        )
    if not os.path.exists(path):
        raise CheckpointNotAvailable(
            f"checkpoint for {backbone!r} not found at {path!r}. Air-gapped installs must "
            "ship the artefact inside the offline bundle (SPECS.md §27)."
        )

    digest = _sha256_file(path)
    if digest != expected:
        raise CheckpointVerificationError(
            f"checkpoint digest mismatch for {backbone!r}: expected {expected}, got {digest}. "
            "Refusing to load a model whose bytes do not match the verified pin."
        )
    if pin is None:  # pragma: no cover - only reachable with an out-of-band hash
        pin = CheckpointPin(
            backbone=backbone,
            revision="unpinned",
            sha256=digest,
            license="unverified",
            parameter_count=0,
            context_tokens=0,
            verified_by="out-of-band-hash",
            verification_date="",
            notes="verified against a caller-supplied digest only",
        )
    return CheckpointVerification(
        backbone=backbone,
        path=path,
        sha256=digest,
        bytes=os.path.getsize(path),
        pin=pin,
    )


@dataclass(frozen=True, slots=True)
class PinnedArtifactStatus:
    """What one pinned file looks like on this machine."""

    name: str
    expected_sha256: str
    actual_sha256: str | None
    bytes: int | None
    ok: bool
    problem: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "expected_sha256": self.expected_sha256,
            "actual_sha256": self.actual_sha256,
            "bytes": self.bytes,
            "ok": self.ok,
            "problem": self.problem,
        }


@dataclass(frozen=True, slots=True)
class CheckpointDirectoryVerification:
    backbone: str
    directory: str
    pin: CheckpointPin
    artifacts: tuple[PinnedArtifactStatus, ...]

    @property
    def ok(self) -> bool:
        return bool(self.artifacts) and all(item.ok for item in self.artifacts)

    @property
    def missing(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.artifacts if item.actual_sha256 is None)

    @property
    def mismatched(self) -> tuple[str, ...]:
        return tuple(
            item.name for item in self.artifacts if item.actual_sha256 is not None and not item.ok
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "backbone": self.backbone,
            "directory": self.directory,
            "ok": self.ok,
            "missing": list(self.missing),
            "mismatched": list(self.mismatched),
            "pin": self.pin.to_dict(),
            "artifacts": [item.to_dict() for item in self.artifacts],
        }


def verify_checkpoint_directory(
    directory: str, *, backbone: str = "ultrabert-150m"
) -> CheckpointDirectoryVerification:
    """Check every pinned file inside ``directory``.

    All of them or none: a checkpoint directory whose weights match but whose
    tokenizer does not is not the artefact the pin describes, and loading it would
    produce numbers nobody can reproduce. Every file is checked before the report
    is returned, so an operator fixing a copy sees every problem at once rather
    than one per run.
    """

    pin = PINNED_CHECKPOINTS.get(backbone)
    if pin is None:
        raise CheckpointNotAvailable(
            f"no verified checkpoint pin for {backbone!r}; see SPECS.md Appendix A (JEV-030)"
        )
    if not os.path.isdir(directory):
        raise CheckpointNotAvailable(
            f"{directory!r} is not a directory. A checkpoint directory holds the weights, "
            "config and tokenizer together; pass the directory, not one file."
        )
    if not pin.artifacts:
        raise CheckpointNotAvailable(
            f"the pin for {backbone!r} lists no files, so there is nothing to verify"
        )

    statuses: list[PinnedArtifactStatus] = []
    for artifact in pin.artifacts:
        path = os.path.join(directory, artifact.name)
        if not os.path.exists(path):
            statuses.append(
                PinnedArtifactStatus(
                    name=artifact.name,
                    expected_sha256=artifact.sha256,
                    actual_sha256=None,
                    bytes=None,
                    ok=False,
                    problem="missing",
                )
            )
            continue
        digest = _sha256_file(path)
        size = os.path.getsize(path)
        ok = digest == artifact.sha256
        statuses.append(
            PinnedArtifactStatus(
                name=artifact.name,
                expected_sha256=artifact.sha256,
                actual_sha256=digest,
                bytes=size,
                ok=ok,
                problem="" if ok else f"sha256 mismatch: expected {artifact.sha256}, got {digest}",
            )
        )
    return CheckpointDirectoryVerification(
        backbone=backbone, directory=directory, pin=pin, artifacts=tuple(statuses)
    )


def verification_status() -> dict[str, object]:
    """Machine-readable status for `jevkit doctor` and the release checklist."""

    known = ("ultrabert-150m", "qwen3-embedding-0.6b")
    pinned = list(pinned_backbones())
    if pinned:
        detail = (
            "Two encoders are pinned: dmis-lab/UltraBERT-150M at 545ac9d9 and "
            "Qwen/Qwen3-Embedding-0.6B at 97b0c614, every file hashed before it is loaded. "
            "Their weights are separate downloads and are not in this repository. Quality is "
            "measured for neither on a frozen suite - the Qwen3 zero-shot run is one local "
            "number, not a certification - and MPS and CUDA are unverified (JEV-030). The "
            "reference encoder remains the development stand-in and must never be reported as "
            "an UltraBERT or Qwen3 measurement."
        )
        blocker = (
            "JEV-030 artefact distribution, fine-tuned comparison over a frozen suite, and "
            "MPS/CUDA verification"
        )
    else:
        detail = (
            "No verified pin is registered. The reference encoder is used for development "
            "and CI only; it must never be reported as an UltraBERT measurement."
        )
        blocker = "JEV-002 UltraBERT checkpoint and license verification"
    return {
        "pinned": pinned,
        "unpinned": [name for name in known if name not in PINNED_CHECKPOINTS],
        "blocker": blocker,
        "detail": detail,
        "pins": [PINNED_CHECKPOINTS[name].to_dict() for name in pinned],
    }


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "ArtifactPin",
    "CheckpointDirectoryVerification",
    "CheckpointNotAvailable",
    "CheckpointPin",
    "CheckpointVerification",
    "CheckpointVerificationError",
    "PINNED_CHECKPOINTS",
    "PinnedArtifactStatus",
    "QWEN3_EMBEDDING_06B",
    "ULTRA_BERT_150M",
    "pinned_backbones",
    "register_pin",
    "verification_status",
    "verify_checkpoint",
    "verify_checkpoint_directory",
]
