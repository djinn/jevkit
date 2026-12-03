"""Backbone loading.

Two backbones exist in version 1:

* ``reference-hashing`` - the dependency-free encoder used for development, CI and
  the acceptance harness. Not UltraBERT; reports label it as a stand-in.
* ``ultrabert-150m`` - the certified path, behind the ``ultrabert`` extra, gated
  by :mod:`jevkit.backbone.verification`.

There is no third option by design: SPECS.md §2.1 rules out model optionality.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .base import BackboneNotAvailable, Encoder, SparseVector
from .reference import ReferenceEncoder, ReferenceEncoderConfig
from .verification import (
    CheckpointNotAvailable,
    CheckpointVerificationError,
    pinned_backbones,
    verification_status,
    verify_checkpoint,
)

REFERENCE_BACKBONE = "reference-hashing"
ULTRA_BACKBONE = "ultrabert-150m"
SUPPORTED_BACKBONES = (REFERENCE_BACKBONE, ULTRA_BACKBONE)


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

    if spec == ULTRA_BACKBONE:
        if checkpoint_path is None:
            raise CheckpointNotAvailable(
                "the ultrabert-150m backbone needs --checkpoint pointing at a verified "
                "artefact; refusing to fall back to the reference encoder silently"
            )
        verification = verify_checkpoint(
            checkpoint_path, backbone=ULTRA_BACKBONE, expected_sha256=expected_sha256
        )
        from .ultrabert import UltraBertEncoder

        return UltraBertEncoder(checkpoint_path=checkpoint_path, verification=verification)

    raise BackboneNotAvailable(
        f"unsupported backbone {spec!r}; version 1 ships {', '.join(SUPPORTED_BACKBONES)}"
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
    inventory.append(
        {
            "name": ULTRA_BACKBONE,
            "available": ULTRA_BACKBONE in pinned_backbones(),
            "certified": False,
            "note": status["detail"],
        }
    )
    return inventory


__all__ = [
    "BackboneNotAvailable",
    "CheckpointNotAvailable",
    "CheckpointVerificationError",
    "Encoder",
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
