"""Head-only training with resumable checkpoints.

The default training strategy in SPECS.md §14.4 is "freeze most backbone
parameters and train a lightweight decision head". This module implements exactly
that: stochastic gradient descent over the sparse candidate features, with class
weighting, gradient accumulation, early stopping and checkpoint recovery.

Three properties are treated as requirements rather than nice-to-haves:

* **Determinism.** Same seed, same data, same weights. A benchmark run that cannot
  be reproduced is not evidence.
* **Resumability.** A power cut at minute 29 of a 60-minute promise must not cost
  the customer the run (§36 "interrupted training resumes from checkpoint").
* **A hard time budget.** ``max_seconds`` stops training between epochs so the
  acceptance harness can keep the whole workflow inside its allocation.
"""

from __future__ import annotations

import glob
import json
import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from ..decision_head.model import DecisionHead, sigmoid, softmax
from .dataset import EncodedExample
from .metrics import accuracy, inverse_frequency_weights, macro_f1
from .progress import write_training_progress

CHECKPOINT_GLOB = "checkpoint-epoch*.json"


class TrainingError(RuntimeError):
    """Raised when training cannot proceed or cannot be resumed."""


@dataclass(frozen=True, slots=True)
class TrainConfig:
    epochs: int = 3
    learning_rate: float = 0.75
    l2: float = 1e-6
    class_weighting: bool = True
    class_weight_power: float = 0.5
    gradient_accumulation: int = 1
    early_stopping_patience: int = 2
    seed: int = 42
    mode: str = "single_label"
    max_seconds: float | None = None
    checkpoint_dir: str | None = None

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise TrainingError("epochs must be >= 1")
        if self.learning_rate <= 0:
            raise TrainingError("learning_rate must be positive")
        if self.gradient_accumulation < 1:
            raise TrainingError("gradient_accumulation must be >= 1")
        if self.mode not in {"single_label", "multi_label"}:
            raise TrainingError(f"unsupported training mode {self.mode!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EpochStats:
    epoch: int
    train_loss: float
    validation_macro_f1: float | None
    validation_accuracy: float | None
    seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "validation_macro_f1": self.validation_macro_f1,
            "validation_accuracy": self.validation_accuracy,
            "seconds": self.seconds,
        }


@dataclass(slots=True)
class TrainingHistory:
    epochs: list[EpochStats] = field(default_factory=list)
    best_epoch: int = 0
    best_validation_macro_f1: float = 0.0
    stopped_early: bool = False
    duration_seconds: float = 0.0
    resumed_from_epoch: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "epochs": [epoch.to_dict() for epoch in self.epochs],
            "best_epoch": self.best_epoch,
            "best_validation_macro_f1": self.best_validation_macro_f1,
            "stopped_early": self.stopped_early,
            "duration_seconds": round(self.duration_seconds, 3),
            "resumed_from_epoch": self.resumed_from_epoch,
        }


def train_head(
    head: DecisionHead,
    train: Sequence[EncodedExample],
    validation: Sequence[EncodedExample],
    config: TrainConfig,
    *,
    on_epoch: Callable[[EpochStats], None] | None = None,
) -> TrainingHistory:
    if not train:
        raise TrainingError("no training examples")
    if config.mode != head.mode:
        raise TrainingError(
            f"config mode {config.mode!r} does not match head mode {head.mode!r}"
        )

    weights = dict(head.weights)
    # AdaGrad accumulators. Sparse hashed features arrive with very different
    # magnitudes (a shared n-gram is ~0.1, a cross feature is ~0.01), so a single
    # global learning rate either crawls or diverges. Per-feature scaling fixes
    # that without needing a second serialised artefact: the accumulators are
    # training-time only and never enter a bundle.
    squared_gradients: dict[int, float] = {}
    class_weights = (
        inverse_frequency_weights(
            [example.target for example in train], power=config.class_weight_power
        )
        if config.class_weighting
        else {}
    )

    history = TrainingHistory()
    best_weights = dict(weights)
    best_f1 = -1.0
    best_epoch = 0
    patience_counter = 0
    started = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        epoch_started = time.perf_counter()
        loss = _run_epoch(weights, squared_gradients, train, class_weights, config, epoch)

        predictions, truths = _predict_all(head, weights, validation) if validation else ([], [])
        validation_f1 = round(macro_f1(truths, predictions), 6) if truths else None
        validation_accuracy = round(accuracy(truths, predictions), 6) if truths else None

        stats = EpochStats(
            epoch=epoch,
            train_loss=round(loss, 6),
            validation_macro_f1=validation_f1,
            validation_accuracy=validation_accuracy,
            seconds=round(time.perf_counter() - epoch_started, 3),
        )
        history.epochs.append(stats)
        if config.checkpoint_dir:
            # Progress is recorded before the checkpoint and before the callback:
            # a scrape triggered from on_epoch should see the epoch that just
            # finished, and the checkpoint is the expensive write of the two.
            write_training_progress(
                config.checkpoint_dir,
                epoch=epoch,
                epochs=config.epochs,
                train_loss=stats.train_loss,
                validation_macro_f1=stats.validation_macro_f1,
                seconds=stats.seconds,
            )
        if on_epoch is not None:
            on_epoch(stats)

        if config.checkpoint_dir:
            _write_checkpoint(config.checkpoint_dir, epoch, weights, history, config)

        score = validation_f1 if validation_f1 is not None else -stats.train_loss
        if score > best_f1:
            best_f1 = score
            best_epoch = epoch
            best_weights = dict(weights)
            patience_counter = 0
        else:
            patience_counter += 1
            if validation and patience_counter >= config.early_stopping_patience:
                history.stopped_early = True
                break

        if config.max_seconds is not None and time.perf_counter() - started >= config.max_seconds:
            history.stopped_early = True
            history.epochs[-1] = EpochStats(
                epoch=stats.epoch,
                train_loss=stats.train_loss,
                validation_macro_f1=stats.validation_macro_f1,
                validation_accuracy=stats.validation_accuracy,
                seconds=stats.seconds,
            )
            break

    head.weights = best_weights
    head.trained_examples = len(train)
    history.best_epoch = best_epoch or len(history.epochs)
    history.best_validation_macro_f1 = round(max(best_f1, 0.0), 6) if best_f1 >= 0 else 0.0
    history.duration_seconds = time.perf_counter() - started
    head.version = f"trained-{config.epochs}ep-seed{config.seed}"
    if config.checkpoint_dir and history.epochs:
        # The last line a finished run writes: a progress file still saying
        # "epoch 2 of 3" after training returned would be a stale signal, and
        # the age of the file is what tells the two apart.
        write_training_progress(
            config.checkpoint_dir,
            epoch=history.epochs[-1].epoch,
            epochs=config.epochs,
            complete=True,
            train_loss=history.epochs[-1].train_loss,
            validation_macro_f1=history.best_validation_macro_f1,
            seconds=history.duration_seconds,
        )
    return history


def _run_epoch(
    weights: dict[int, float],
    squared_gradients: dict[int, float],
    examples: Sequence[EncodedExample],
    class_weights: Mapping[str, float],
    config: TrainConfig,
    epoch: int,
) -> float:
    rng = random.Random(f"{config.seed}:{epoch}")
    order = list(range(len(examples)))
    rng.shuffle(order)

    total_loss = 0.0
    pending: dict[int, float] = {}
    pending_count = 0
    learning_rate = config.learning_rate / (1.0 + 0.1 * (epoch - 1))

    for position in order:
        example = examples[position]
        probabilities = _probabilities(weights, example, config.mode)
        targets = _target_vector(example, config.mode)

        loss = 0.0
        gradients: list[float] = []
        for probability, target in zip(probabilities, targets, strict=True):
            if config.mode == "multi_label":
                loss -= target * _log(probability) + (1 - target) * _log(1 - probability)
                gradients.append(probability - target)
            else:
                if target == 1.0:
                    loss -= _log(probability)
                gradients.append(probability - target)

        weight = class_weights.get(example.target, 1.0) if class_weights else 1.0
        total_loss += loss * weight

        for candidate, gradient in zip(example.candidates, gradients, strict=True):
            scaled = gradient * weight
            if scaled == 0.0:
                continue
            for index, value in zip(candidate.indices, candidate.values, strict=True):
                pending[index] = pending.get(index, 0.0) + scaled * value

        pending_count += 1
        if pending_count >= config.gradient_accumulation:
            _apply(weights, squared_gradients, pending, learning_rate, config.l2, pending_count)
            pending = {}
            pending_count = 0

    if pending:
        _apply(weights, squared_gradients, pending, learning_rate, config.l2, pending_count)

    return total_loss / len(examples)


def _apply(
    weights: dict[int, float],
    squared_gradients: dict[int, float],
    updates: Mapping[int, float],
    learning_rate: float,
    l2: float,
    scale: int,
) -> None:
    divisor = max(scale, 1)
    for index, update in updates.items():
        current = weights.get(index, 0.0)
        gradient = update / divisor + l2 * current
        accumulator = squared_gradients.get(index, 0.0) + gradient * gradient
        squared_gradients[index] = accumulator
        step = learning_rate * gradient / (accumulator**0.5 + 1e-8)
        updated = current - step
        if abs(updated) < 1e-9:
            weights.pop(index, None)
        else:
            weights[index] = updated


def _probabilities(
    weights: Mapping[int, float], example: EncodedExample, mode: str
) -> list[float]:
    scores = [
        sum(
            weights.get(index, 0.0) * value
            for index, value in zip(candidate.indices, candidate.values, strict=True)
        )
        for candidate in example.candidates
    ]
    return [sigmoid(score) for score in scores] if mode == "multi_label" else softmax(scores)


def _target_vector(example: EncodedExample, mode: str) -> list[float]:
    if mode == "multi_label":
        return [1.0 if label in example.targets else 0.0 for label in example.labels]
    return [1.0 if label == example.target else 0.0 for label in example.labels]


def _predict_all(
    head: DecisionHead, weights: Mapping[int, float], examples: Sequence[EncodedExample]
) -> tuple[list[str], list[str]]:
    predictions: list[str] = []
    truths: list[str] = []
    for example in examples:
        probabilities = _probabilities(weights, example, head.mode)
        pairs = list(zip(example.labels, probabilities, strict=True))
        winner = sorted(pairs, key=lambda pair: (-pair[1], pair[0]))[0][0]
        predictions.append(winner)
        truths.append(example.target)
    return predictions, truths


def _log(value: float) -> float:
    import math

    return math.log(max(value, 1e-12))


# -- checkpoints ---------------------------------------------------------
def _write_checkpoint(
    directory: str, epoch: int, weights: Mapping[int, float], history: TrainingHistory,
    config: TrainConfig,
) -> str:
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"checkpoint-epoch{epoch:03d}.json")
    payload = {
        "epoch": epoch,
        "config": config.to_dict(),
        "history": history.to_dict(),
        "weights": [[index, round(value, 8)] for index, value in sorted(weights.items())],
    }
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
    os.replace(tmp, path)  # atomic: a crash mid-write must not corrupt the last good state
    return path


def latest_checkpoint(directory: str) -> str | None:
    candidates = sorted(glob.glob(os.path.join(directory, CHECKPOINT_GLOB)))
    return candidates[-1] if candidates else None


def load_checkpoint(path: str) -> tuple[int, dict[int, float], TrainingHistory]:
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    epoch = int(payload.get("epoch", 0))
    weights = {int(index): float(value) for index, value in payload.get("weights", [])}
    raw_history = payload.get("history", {"epochs": []})
    history = TrainingHistory(
        epochs=[
            EpochStats(
                epoch=item["epoch"],
                train_loss=float(item["train_loss"]),
                validation_macro_f1=item.get("validation_macro_f1"),
                validation_accuracy=item.get("validation_accuracy"),
                seconds=float(item.get("seconds", 0.0)),
            )
            for item in raw_history.get("epochs", [])
        ],
        best_epoch=int(raw_history.get("best_epoch", 0)),
        best_validation_macro_f1=float(raw_history.get("best_validation_macro_f1", 0.0)),
        stopped_early=bool(raw_history.get("stopped_early", False)),
        duration_seconds=float(raw_history.get("duration_seconds", 0.0)),
    )
    return epoch, weights, history


def resume(
    head: DecisionHead, train: Sequence[EncodedExample], validation: Sequence[EncodedExample],
    config: TrainConfig,
    *,
    on_epoch: Callable[[EpochStats], None] | None = None,
) -> TrainingHistory:
    """Continue from the newest checkpoint in ``config.checkpoint_dir``."""

    if not config.checkpoint_dir:
        raise TrainingError("resume needs a checkpoint_dir")
    path = latest_checkpoint(config.checkpoint_dir)
    if path is None:
        raise TrainingError(f"no checkpoint found in {config.checkpoint_dir!r}")
    epoch, weights, history = load_checkpoint(path)
    if epoch >= config.epochs:
        raise TrainingError(
            f"checkpoint {os.path.basename(path)} already completed epoch {epoch} of {config.epochs}"
        )
    head.weights = weights
    remaining = TrainConfig(
        **{**config.to_dict(), "epochs": config.epochs - epoch}
    )
    resumed = train_head(head, train, validation, remaining, on_epoch=(
        None
        if on_epoch is None
        else lambda stats: on_epoch(
            EpochStats(
                epoch=stats.epoch + epoch,
                train_loss=stats.train_loss,
                validation_macro_f1=stats.validation_macro_f1,
                validation_accuracy=stats.validation_accuracy,
                seconds=stats.seconds,
            )
        )
    ))
    resumed.epochs = history.epochs + [
        EpochStats(
            epoch=stats.epoch + epoch,
            train_loss=stats.train_loss,
            validation_macro_f1=stats.validation_macro_f1,
            validation_accuracy=stats.validation_accuracy,
            seconds=stats.seconds,
        )
        for stats in resumed.epochs
    ]
    resumed.resumed_from_epoch = epoch
    resumed.duration_seconds += history.duration_seconds
    return resumed


__all__ = [
    "CHECKPOINT_GLOB",
    "EpochStats",
    "TrainConfig",
    "TrainingError",
    "TrainingHistory",
    "latest_checkpoint",
    "load_checkpoint",
    "resume",
    "train_head",
]
