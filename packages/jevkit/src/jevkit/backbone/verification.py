"""Checkpoint verification gate for the UltraBERT backbone (JEV-002).

SPECS.md §12.1 says the exact checkpoint, licence, context limit and published
advantages "must be independently verified before implementation is locked", and
§48 lists checkpoint verification as an open blocker. This module is that gate: a
backbone cannot be loaded unless a pin exists *and* the bytes on disk match it.

The pin table is deliberately empty. Filling it in is a research task, not a code
change, and a wrong entry would be worse than no entry - it would let an
unverified artefact pass the check that exists to stop exactly that.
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

    def to_dict(self) -> dict[str, object]:
        return {
            "backbone": self.backbone,
            "revision": self.revision,
            "sha256": self.sha256,
            "license": self.license,
            "parameter_count": self.parameter_count,
            "context_tokens": self.context_tokens,
            "verified_by": self.verified_by,
            "verification_date": self.verification_date,
            "notes": self.notes,
        }


PINNED_CHECKPOINTS: dict[str, CheckpointPin] = {}
"""Empty on purpose. See the module docstring and SPECS.md §48."""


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


def verification_status() -> dict[str, object]:
    """Machine-readable status for `jevkit doctor` and the release checklist."""

    known = ("ultrabert-150m",)
    return {
        "pinned": list(pinned_backbones()),
        "unpinned": [name for name in known if name not in PINNED_CHECKPOINTS],
        "blocker": "JEV-002 UltraBERT checkpoint and license verification",
        "detail": (
            "No verified pin is registered. The reference encoder is used for development "
            "and CI only; it must never be reported as an UltraBERT measurement."
        ),
    }


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "CheckpointNotAvailable",
    "CheckpointPin",
    "CheckpointVerification",
    "CheckpointVerificationError",
    "PINNED_CHECKPOINTS",
    "pinned_backbones",
    "register_pin",
    "verification_status",
    "verify_checkpoint",
]
