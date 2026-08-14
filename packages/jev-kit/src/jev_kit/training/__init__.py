"""Training: dataset encoding, head-only SGD, inspection and active learning."""

from __future__ import annotations

from .dataset import (
    EncodedExample,
    EncodingError,
    closed_label_set,
    encode_examples,
    encode_request,
)
from .metrics import accuracy, class_counts, inverse_frequency_weights, macro_f1
from .trainer import (
    EpochStats,
    TrainConfig,
    TrainingError,
    TrainingHistory,
    latest_checkpoint,
    load_checkpoint,
    resume,
    train_head,
)

__all__ = [
    "EncodedExample",
    "EncodingError",
    "EpochStats",
    "TrainConfig",
    "TrainingError",
    "TrainingHistory",
    "accuracy",
    "class_counts",
    "closed_label_set",
    "encode_examples",
    "encode_request",
    "inverse_frequency_weights",
    "latest_checkpoint",
    "load_checkpoint",
    "macro_f1",
    "resume",
    "train_head",
]
