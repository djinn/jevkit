"""Backbone loading.

Three backbones exist in version 1:

* ``reference-hashing`` - the dependency-free encoder used for development, CI and
  the acceptance harness. Not UltraBERT; reports label it as a stand-in.
* ``ultrabert-150m`` - a verified encoder, behind the ``ultrabert`` extra, gated by
  :mod:`jevkit.backbone.verification`.
* ``qwen3-embedding-0.6b`` - a verified contrastive sentence encoder, same gate.
  It is the starting point for semantic decisions; nothing here claims it is better
  than UltraBERT for them, because only a zero-shot comparison has been run.

Every neural option is gated the same way: no pin, no load. There is no fourth
option by design - SPECS.md §2.1 rules out model optionality.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from .base import BackboneNotAvailable, Encoder, SparseVector
from .reference import ReferenceEncoder, ReferenceEncoderConfig
from .verification import (
    CheckpointNotAvailable,
    CheckpointVerification,
    CheckpointVerificationError,
    pinned_backbones,
    verification_status,
    verify_checkpoint,
    verify_checkpoint_directory,
)
from .ultrabert import runtime_available

REFERENCE_BACKBONE = "reference-hashing"
ULTRA_BACKBONE = "ultrabert-150m"
QWEN3_BACKBONE = "qwen3-embedding-0.6b"
SUPPORTED_BACKBONES = (REFERENCE_BACKBONE, ULTRA_BACKBONE, QWEN3_BACKBONE)


def load_backbone(
    spec: str = REFERENCE_BACKBONE,
    *,
    checkpoint_path: str | None = None,
    dim: int | None = None,
    expected_sha256: str | None = None,
) -> Encoder:
    """Load a backbone by name.

    ``checkpoint_path`` is mandatory for the certified backbone and ignored for
    the reference encoder, so a run that *looks* like the real thing cannot
    silently fall back to hashing features.
    """

    if spec == REFERENCE_BACKBONE:
        config = ReferenceEncoderConfig(dim=dim) if dim else ReferenceEncoderConfig()
        return ReferenceEncoder(config=config)

    if spec in (ULTRA_BACKBONE, QWEN3_BACKBONE):
        if checkpoint_path is None:
            raise CheckpointNotAvailable(
                f"the {spec} backbone needs --checkpoint pointing at a verified artefact; "
                "refusing to fall back to the reference encoder silently"
            )
        if os.path.isdir(checkpoint_path):
            # Every pinned file or none: a directory whose weights match but whose
            # tokenizer does not is not the artefact the pin describes.
            report = verify_checkpoint_directory(checkpoint_path, backbone=spec)
            if not report.ok:
                raise CheckpointVerificationError(_directory_problem(report))
            weights = report.pin.weights
            verification = CheckpointVerification(
                backbone=spec,
                path=os.path.abspath(checkpoint_path),
                sha256=weights.sha256 if weights else report.pin.sha256,
                bytes=weights.bytes if weights else 0,
                pin=report.pin,
            )
        else:
            # A single file still verifies against the pin, so an operator who has
            # only the weights can see the digest match; loading needs the directory
            # and the encoder says so.
            verification = verify_checkpoint(
                checkpoint_path, backbone=spec, expected_sha256=expected_sha256
            )
        if spec == ULTRA_BACKBONE:
            from .ultrabert import UltraBertEncoder

            return UltraBertEncoder(checkpoint_path=checkpoint_path, verification=verification)
        from .qwen3_embedding import Qwen3EmbeddingEncoder

        return Qwen3EmbeddingEncoder(checkpoint_path=checkpoint_path, verification=verification)

    raise BackboneNotAvailable(
        f"unsupported backbone {spec!r}; version 1 ships {', '.join(SUPPORTED_BACKBONES)}"
    )


def _directory_problem(report: Any) -> str:
    parts: list[str] = []
    if report.missing:
        parts.append("missing " + ", ".join(report.missing))
    if report.mismatched:
        parts.append("digest mismatch on " + ", ".join(report.mismatched))
    return (
        f"{report.directory} does not match the verified pin for {report.backbone!r}: "
        + "; ".join(parts)
        + ". Refusing to load a checkpoint whose bytes are not the verified artefact."
    )


def backbone_inventory() -> Sequence[dict[str, Any]]:
    """What is available here and now, for `jevkit doctor`."""

    inventory: list[dict[str, Any]] = [
        {
            "name": REFERENCE_BACKBONE,
            "available": True,
            "certified": False,
            "note": "development and CI stand-in; not UltraBERT",
        }
    ]
    status = verification_status()
    pinned_names = pinned_backbones()
    # "available" means this interpreter could load it now. A pin without torch is
    # not availability, and doctor's job is to send the operator to the right fix.
    for name in (ULTRA_BACKBONE, QWEN3_BACKBONE):
        pinned = name in pinned_names
        if not pinned:
            note = str(status["detail"])
        elif not runtime_available():
            note = (
                f"a checkpoint is pinned for {name} (JEV-030) but this interpreter has no "
                "torch or transformers: install the 'ultrabert' extra, then point --checkpoint "
                "at a directory that 'jevkit backbone verify' accepts"
            )
        else:
            note = str(status["detail"])
        inventory.append(
            {
                "name": name,
                "available": pinned and runtime_available(),
                "certified": False,
                "note": note,
            }
        )
    return inventory


__all__ = [
    "BackboneNotAvailable",
    "CheckpointNotAvailable",
    "CheckpointVerificationError",
    "Encoder",
    "QWEN3_BACKBONE",
    "REFERENCE_BACKBONE",
    "ReferenceEncoder",
    "ReferenceEncoderConfig",
    "SparseVector",
    "SUPPORTED_BACKBONES",
    "ULTRA_BACKBONE",
    "backbone_inventory",
    "load_backbone",
    "verification_status",
]
