"""Training progress as a small file, so a serving process can report it.

Training runs in ``jevkit train``, not in the API process, and a checkpoint carries
the full weight vector - reading one to answer "which epoch is this on?" would
mean parsing megabytes on every metrics scrape. So the trainer writes a few
hundred bytes of progress beside the checkpoints, and the metrics endpoint reads
that.

What the file says is what training last *recorded*, which is not the same as
"training is running now": a finished run leaves its last progress line behind.
The reader therefore also reports the age of the file, and a caller that needs a
liveness signal should look at that age rather than at the ratio.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from typing import Any

PROGRESS_FORMAT = "jevkit-training-progress/1"
PROGRESS_FILENAME = "progress.json"

__all__ = [
    "PROGRESS_FILENAME",
    "PROGRESS_FORMAT",
    "ProgressError",
    "read_training_progress",
    "write_training_progress",
]


class ProgressError(RuntimeError):
    """A progress file exists but cannot be used."""


def write_training_progress(
    directory: str,
    *,
    epoch: int,
    epochs: int,
    complete: bool = False,
    train_loss: float | None = None,
    validation_macro_f1: float | None = None,
    seconds: float | None = None,
) -> str:
    """Record the epoch a run has finished. Returns the path written."""

    if epochs < 1:
        raise ProgressError("epochs must be at least 1")
    payload: dict[str, Any] = {
        "format": PROGRESS_FORMAT,
        "epoch": epoch,
        "epochs": epochs,
        "complete": complete,
        "train_loss": None if train_loss is None else round(train_loss, 6),
        "validation_macro_f1": (
            None if validation_macro_f1 is None else round(validation_macro_f1, 6)
        ),
        "epoch_seconds": None if seconds is None else round(seconds, 3),
        "updated_at": round(time.time(), 3),
    }
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, PROGRESS_FILENAME)
    handle, tmp = tempfile.mkstemp(dir=directory, prefix=".progress-", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True)
            stream.write("\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


def read_training_progress(directory: str) -> dict[str, Any] | None:
    """Read the last recorded progress, or ``None`` when there is none.

    A malformed file raises rather than being treated as absent: "training wrote
    something I cannot read" is a different situation from "no training has run
    here", and silently reporting the second hides the first.
    """

    path = os.path.join(directory, PROGRESS_FILENAME)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, ValueError) as exc:
        raise ProgressError(f"{path} could not be read ({exc})") from exc
    if not isinstance(payload, dict) or payload.get("format") != PROGRESS_FORMAT:
        raise ProgressError(f"{path} is not a {PROGRESS_FORMAT} document")
    epoch = payload.get("epoch")
    epochs = payload.get("epochs")
    if not isinstance(epoch, int) or not isinstance(epochs, int) or epochs < 1:
        raise ProgressError(f"{path} does not record a usable epoch and total")
    updated = payload.get("updated_at")
    return {
        "epoch": epoch,
        "epochs": epochs,
        "complete": bool(payload.get("complete", False)),
        "ratio": round(min(epoch, epochs) / epochs, 6),
        "train_loss": payload.get("train_loss"),
        "validation_macro_f1": payload.get("validation_macro_f1"),
        "epoch_seconds": payload.get("epoch_seconds"),
        "updated_at": updated,
        "age_seconds": (
            None if not isinstance(updated, (int, float)) else round(time.time() - updated, 3)
        ),
        "path": path,
    }
