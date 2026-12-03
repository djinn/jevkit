"""A window of requests supplied by an operator.

Both ``jevkit monitor drift`` and ``jevkit data review`` read a JSONL file of requests the
operator exported from wherever decisions are being made. The format is one small
documented shape rather than two nearly-identical ones::

    {"question": "my card was declined", "label": "PAYMENTS"}
    {"question": "unrecognised transaction", "choices": ["FRAUD", "PAYMENTS"]}

``label`` is optional - an unlabelled window is still useful for drift and is the
normal input for a labelling queue. Unknown fields are refused: a window that
silently ignores a mistyped key is a window that answers a different question than
the operator asked.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

__all__ = ["Request", "WINDOW_KEYS", "WindowError", "read_window"]

WINDOW_KEYS = frozenset({"id", "question", "context", "label", "labels", "choices"})


class WindowError(RuntimeError):
    """The window cannot be read; the message names the file and line."""


@dataclass(frozen=True, slots=True)
class Request:
    request_id: str
    question: str
    context: str
    choices: tuple[str, ...] | None
    truth: str | None


def read_window(path: str) -> list[Request]:
    if not os.path.exists(path):
        raise WindowError(f"no current window at {path}; it must be a JSONL file of requests")
    rows: list[Request] = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise WindowError(f"{path}:{number}: not valid JSON ({exc})") from exc
            if not isinstance(payload, dict):
                raise WindowError(f"{path}:{number}: expected a JSON object")
            unknown = sorted(set(payload) - WINDOW_KEYS)
            if unknown:
                raise WindowError(
                    f"{path}:{number}: unknown field(s) {', '.join(unknown)}; allowed fields are "
                    + ", ".join(sorted(WINDOW_KEYS))
                )
            question = payload.get("question")
            if not isinstance(question, str) or not question.strip():
                raise WindowError(f"{path}:{number}: 'question' must be a non-empty string")

            labels = payload.get("labels")
            label = payload.get("label")
            if labels is not None and label is not None:
                raise WindowError(f"{path}:{number}: give one of 'label' or 'labels', not both")
            truth: str | None = None
            if label is not None:
                if not isinstance(label, str) or not label.strip():
                    raise WindowError(f"{path}:{number}: 'label' must be a non-empty string")
                truth = label
            elif labels is not None:
                if not isinstance(labels, list) or len(labels) != 1:
                    raise WindowError(
                        f"{path}:{number}: these tools compare single-label decisions, so 'labels' "
                        "must hold exactly one label"
                    )
                truth = str(labels[0])

            choices = payload.get("choices")
            if choices is not None and (
                not isinstance(choices, list) or not all(isinstance(item, str) for item in choices)
            ):
                raise WindowError(f"{path}:{number}: 'choices' must be a list of strings")

            rows.append(
                Request(
                    request_id=str(payload.get("id") or f"window-{number}"),
                    question=question,
                    context=str(payload.get("context") or ""),
                    choices=tuple(choices) if choices else None,
                    truth=truth,
                )
            )
    if not rows:
        raise WindowError(f"{path} holds no requests, so there is nothing to compare")
    return rows
