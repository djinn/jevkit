"""UltraBERT encoder (certified path).

Kept deliberately thin. The encoder's job here is to produce a representation; the
decision head, calibration and governance layers above it are already written
against the :class:`~jevkit.backbone.base.Encoder` protocol, so wiring in the
verified checkpoint is a configuration change, not a rewrite.

It is not exercised in CI because the weights are a 760 MB download that is not in
this repository: JEV-030 pinned every file and proved this path loads, but the
artefact is distributed separately and torch is an optional extra. What *is* tested
on every run is the failure path - loading without torch, without a verified pin, or
from a directory whose bytes do not match the pin must fail loudly rather than
quietly degrade to the reference encoder - plus the success path against a directory
of stand-in files whose digests are pinned for the duration of the test.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .base import BackboneNotAvailable, SparseVector
from .verification import CheckpointVerification

DEFAULT_MAX_TOKENS = 256
"""Quickstart workload limit (SPECS.md §35). Raising it costs quadratic attention."""


def runtime_available() -> bool:
    """Whether this interpreter can construct the encoder at all.

    Separate from "is a checkpoint pinned", because the two answers differ: a
    machine can have the pin and no torch, and reporting that as "available"
    would send an operator looking for a checkpoint they already have.
    """

    for module in ("torch", "transformers"):
        try:
            importlib.import_module(module)
        except ImportError:
            return False
    return True


@dataclass
class UltraBertEncoder:
    checkpoint_path: str
    verification: CheckpointVerification
    max_tokens: int = DEFAULT_MAX_TOKENS
    device: str = "cpu"
    name: str = "ultrabert-150m"
    version: str = "pending-verification"
    truncated: bool = False
    _model: Any = field(default=None, repr=False)
    _tokenizer: Any = field(default=None, repr=False)
    _torch: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.verification.backbone != "ultrabert-150m":
            raise BackboneNotAvailable(
                f"verification is for {self.verification.backbone!r}, not ultrabert-150m"
            )
        if not os.path.isdir(self.checkpoint_path):
            raise BackboneNotAvailable(
                f"{self.checkpoint_path!r} is a file, not a checkpoint directory. The loader "
                "needs the weights, config and tokenizer together; verify the directory with "
                "'jevkit backbone verify --checkpoint-dir'."
            )
        self._load()

    @property
    def dim(self) -> int:
        if self._model is None:  # pragma: no cover - defensive
            raise BackboneNotAvailable("model is not loaded")
        return int(self._model.config.hidden_size)

    def encode(self, texts: Sequence[str]) -> list[SparseVector]:
        return [self._encode_one(text) for text in texts]

    def encode_one(self, text: str) -> SparseVector:
        return self._encode_one(text)

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "version": self.version,
            "dim": self.dim if self._model is not None else 0,
            "truncated": False,
            "max_tokens": self.max_tokens,
            "device": self.device,
            "checkpoint_sha256": self.verification.sha256,
            "checkpoint_revision": self.verification.pin.revision,
            "note": "verified UltraBERT encoder",
        }

    # -- internals -------------------------------------------------------
    def _load(self) -> None:
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import AutoModel, AutoTokenizer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise BackboneNotAvailable(
                "the ultrabert-150m backbone requires the 'ultrabert' extra: "
                "pip install jevkit[ultrabert] (inside the offline bundle)"
            ) from exc

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.checkpoint_path, local_files_only=True
        )
        self._model = AutoModel.from_pretrained(self.checkpoint_path, local_files_only=True)
        self._model.to(self.device)
        self._model.eval()
        self.version = f"{self.verification.pin.revision}+{self.verification.sha256[:12]}"

    def _encode_one(self, text: str) -> SparseVector:
        assert self._torch is not None and self._model is not None and self._tokenizer is not None
        torch = self._torch
        batch = self._tokenizer(
            text,
            truncation=True,
            max_length=self.max_tokens,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            output = self._model(**batch)
        hidden = output.last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        values = pooled[0].tolist()
        norm = sum(value * value for value in values) ** 0.5 or 1.0
        return SparseVector(
            indices=tuple(range(len(values))),
            values=tuple(round(value / norm, 6) for value in values),
        )


__all__ = ["DEFAULT_MAX_TOKENS", "UltraBertEncoder", "runtime_available"]
