"""Qwen3-Embedding-0.6B encoder.

Chosen as the starting point for a semantic backbone in place of the reference
hashing encoder: Apache-2.0, 595,776,512 parameters, 1024 dimensions, 32K context,
and a representation trained contrastively for sentence similarity rather than a
masked-LM base whose space the head has to discover.

Three things about this model are not obvious and are the reason this module is
more than a one-liner:

* it is a **decoder** (``Qwen3ForCausalLM``) used as an encoder. Pooling is the
  last token, not a mean, and ``AutoModel`` gives the backbone without the LM head;
* last-token pooling needs **left** padding, so every row's final position is a
  real token. With right padding the last position of a short sequence in a batch
  is a pad vector, and the similarity it produces is noise;
* the weights ship as bfloat16. CPU matmul in bf16 is slow or emulated on most
  x86 boxes, so the loader materialises float32 by default: twice the RAM
  (~2.4 GB) and a representation that matches what the published card evaluates.

The card also suggests an instruction prefix for *queries*
(``Instruct: Given a web search query, retrieve relevant passages``). It is not
applied here. It is a retrieval instruction, decision scoring is not retrieval, and
whether it helps is a measurement nobody has made - so the encoder stays
instruction-free and the limitation is written down rather than guessed at.

What this module does not claim: that the model is better than the pinned UltraBERT
for decisions. The pin says which bytes load; the evidence page says what was
measured, and there is a zero-shot number and no fine-tuned one.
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
"""Quickstart workload limit (SPECS.md §35). Attention costs grow with the square."""

DEFAULT_BATCH_SIZE = 16
"""Texts per forward pass.

A decision offers a question and every candidate, so encoding one text at a time
turns a 77-way decision into 78 forwards. Batching is not an optimisation here, it
is the difference between 2.5 s and 9 s per decision on the machine that measured
it; the cap keeps peak memory bounded because attention is quadratic in the longest
row of the batch.
"""


def runtime_available() -> bool:
    for module in ("torch", "transformers"):
        try:
            importlib.import_module(module)
        except ImportError:
            return False
    return True


@dataclass
class Qwen3EmbeddingEncoder:
    checkpoint_path: str
    verification: CheckpointVerification
    max_tokens: int = DEFAULT_MAX_TOKENS
    batch_size: int = DEFAULT_BATCH_SIZE
    device: str = "cpu"
    dtype: str = "float32"
    name: str = "qwen3-embedding-0.6b"
    version: str = "pending-verification"
    truncated: bool = False
    _model: Any = field(default=None, repr=False)
    _tokenizer: Any = field(default=None, repr=False)
    _torch: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.verification.backbone != self.name:
            raise BackboneNotAvailable(
                f"verification is for {self.verification.backbone!r}, not {self.name!r}"
            )
        if not os.path.isdir(self.checkpoint_path):
            raise BackboneNotAvailable(
                f"{self.checkpoint_path!r} is a file, not a checkpoint directory. The loader "
                "needs the weights, config and tokenizer together; verify the directory with "
                "'jevkit backbone verify --checkpoint-dir'."
            )
        if self.batch_size < 1:
            raise BackboneNotAvailable("batch_size must be at least 1")
        self._load()

    @property
    def dim(self) -> int:
        if self._model is None:  # pragma: no cover - defensive
            raise BackboneNotAvailable("model is not loaded")
        return int(self._model.config.hidden_size)

    def encode_one(self, text: str) -> SparseVector:
        return self.encode([text])[0]

    def encode(self, texts: Sequence[str]) -> list[SparseVector]:
        """Embed every text, in batches, with last-token pooling.

        The output is dense but returned as :class:`SparseVector` because that is
        the encoder protocol every layer above (head, calibration, storage) already
        speaks. ``indices`` is ``range(dim)``; the values are L2 normalised.
        """

        items = list(texts)
        if not items:
            return []
        return [self._vector(values) for values in self._encode_many(items)]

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
            "pooling": "last-token (left padding), L2 normalised",
            "note": (
                "verified Qwen3-Embedding-0.6B encoder; a contrastive sentence encoder, "
                "not UltraBERT, and no fine-tuned decision quality has been measured for it"
            ),
        }

    # -- internals -------------------------------------------------------
    def _load(self) -> None:
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import AutoModel, AutoTokenizer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise BackboneNotAvailable(
                f"the {self.name} backbone requires the 'ultrabert' extra (torch and "
                "transformers, shared by both neural backbones): pip install "
                "jevkit[ultrabert] (inside the offline bundle)"
            ) from exc

        self._torch = torch
        tokenizer = AutoTokenizer.from_pretrained(self.checkpoint_path, local_files_only=True)
        # Left padding: with right padding the last position of a short row in a
        # batch is padding, and last-token pooling would return a pad vector.
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        self._tokenizer = tokenizer

        model = AutoModel.from_pretrained(
            self.checkpoint_path, local_files_only=True, dtype=self._resolve_dtype(torch)
        )
        model.to(self.device)
        # The KV cache is a generation feature; during encoding it only costs RAM.
        if getattr(model.config, "use_cache", False):
            model.config.use_cache = False
        model.eval()
        self._model = model
        self.version = f"{self.verification.pin.revision}+{self.verification.sha256[:12]}"

    def _resolve_dtype(self, torch: Any) -> Any:
        if self.dtype == "float32":
            return torch.float32
        if self.dtype == "bfloat16":
            return torch.bfloat16
        if self.dtype == "float16":
            return torch.float16
        raise BackboneNotAvailable(
            f"unsupported dtype {self.dtype!r}; use float32, bfloat16 or float16"
        )

    def _encode_many(self, texts: list[str]) -> list[list[float]]:
        assert self._torch is not None and self._model is not None and self._tokenizer is not None
        torch = self._torch
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start : start + self.batch_size]
            batch = self._tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=self.max_tokens,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                hidden = self._model(**batch).last_hidden_state
            # Left padding, so the final position of every row is a real token and
            # the pooled vector needs no per-row index arithmetic.
            pooled = hidden[:, -1]
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            vectors.extend(pooled.tolist())
        return vectors

    @staticmethod
    def _vector(values: Sequence[float]) -> SparseVector:
        return SparseVector(
            indices=tuple(range(len(values))),
            values=tuple(round(float(value), 6) for value in values),
        )


__all__ = ["DEFAULT_BATCH_SIZE", "DEFAULT_MAX_TOKENS", "Qwen3EmbeddingEncoder", "runtime_available"]
