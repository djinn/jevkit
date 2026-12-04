"""The SystemOne adapter: benchmark a Jev, Clef or Jevkit endpoint (JEV-029).

TypeSafe's Jev, Cloudflare's Clef and `jevkit serve --systemone` answer the same
wire contract, which makes them comparable by construction: the same request
document goes to each, and the answer comes back in the same shape. This adapter
turns a :class:`DecisionRequest` into one ``choice`` question and the answer back
into a :class:`Prediction`, so a hosted System One model and a local Jevkit
deployment land in the same report with the same metrics.

Three choices are worth recording, because each one changes a number:

* **One request per call.** The contract can carry many questions in one body and
  a batched call would be cheaper and faster per item. It would also make
  per-item latency unmeasurable - a batch mean is not any single request's
  latency - and one refused question would fail its neighbours. Benchmarks that
  report latency pay for their own calls.
* **The question text is the state when there is no context.** A bench example
  carries one piece of text called ``question``; SystemOne calls the text
  ``state`` and asks a question *about* it. With no separate context the text
  becomes the state and ``instructions`` is the adapter's task sentence, which is
  configurable. Passing the text as its own instruction would ask the model to
  answer "a charge appeared on my card" about "a charge appeared on my card".
* **Criteria descriptions are sent when the caller supplies them.** Jev uses them
  and Jevkit's implementation ignores them: the decided label is the criterion's
  *name*, and a description is context. Sending none would handicap the model
  that reads them; the report records whether any were sent.

An error answer is an :class:`AdapterError`, not a prediction: a model that
refused the question produced no label, and scoring that as "wrong" would confuse
"could not answer" with "answered incorrectly" (the runner's abstention handling
is for the second kind of no-answer, the model's own).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from jevkit_contracts.decision import DecisionRequest

from .base import AdapterError, Prediction

__all__ = ["QUESTION_NAME", "SystemOneAdapter"]

QUESTION_NAME = "decision"


@dataclass
class SystemOneAdapter:
    base_url: str
    model: str = "jev-latest"
    api_key: str | None = field(default=None, repr=False)
    instructions: str = "Which label best describes this text?"
    descriptions: Mapping[str, str] = field(default_factory=dict)
    timeout: float = 60.0
    name: str = "systemone"
    version: str = "1"

    def __post_init__(self) -> None:
        if not self.base_url.startswith(("http://", "https://")):
            raise AdapterError(
                f"base_url must start with http:// or https://, got {self.base_url!r}"
            )
        if not self.model:
            raise AdapterError("model must name the model to ask, e.g. jev-latest")
        self.base_url = self.base_url.rstrip("/")

    def describe(self) -> Mapping[str, Any]:
        return {
            "adapter": self.name,
            "version": self.version,
            "kind": "remote",
            "protocol": "systemone",
            "endpoint": self.base_url,
            "model": self.model,
            "authenticated": self.api_key is not None,
            "instructions": self.instructions,
            "criteria_descriptions": sorted(self.descriptions),
            "batch_size": 1,
            "note": (
                "one choice question per request; latency includes the network round trip "
                "and the provider's queueing, so it measures the endpoint, not the machine "
                "running this benchmark. Nothing is fitted here: a remote deployment was "
                "trained wherever it was trained, and this run cannot see that data"
            ),
        }

    def predict(self, requests: Sequence[DecisionRequest]) -> list[Prediction]:
        return [self._predict_one(request) for request in requests]

    # -- internals -------------------------------------------------------
    def _predict_one(self, request: DecisionRequest) -> Prediction:
        choices = tuple(request.choices or ())
        if not choices:
            raise AdapterError(
                f"request {request.request_id!r} has no choices; a SystemOne choice question "
                "needs the labels to choose between"
            )
        body = {
            "model": self.model,
            "state": request.context or request.question,
            "questions": {
                QUESTION_NAME: {
                    "type": "choice",
                    "instructions": request.question if request.context else self.instructions,
                    "criteria": {
                        label: self.descriptions.get(label, label) for label in choices
                    },
                }
            },
        }

        started = time.perf_counter()
        status, text = self._post(body)
        latency_ms = (time.perf_counter() - started) * 1000.0
        if status != 200:
            raise AdapterError(
                f"{self.name} returned HTTP {status} for {request.request_id!r}: "
                f"{_detail(text)}"
            )
        try:
            document = json.loads(text)
            answer = document["answers"][QUESTION_NAME]
        except (ValueError, KeyError, TypeError) as exc:
            raise AdapterError(
                f"{self.name} returned a body that is not a SystemOne answer: {_shorten(text)}"
            ) from exc

        label = answer.get("choice")
        if not isinstance(label, str):
            raise AdapterError(
                f"{self.name} answered {request.request_id!r} with {label!r}; a choice answer "
                "must name one of the choices"
            )
        probabilities = answer.get("probabilities") or {}
        if not isinstance(probabilities, Mapping):
            raise AdapterError(
                f"{self.name} answered {request.request_id!r} with probabilities that are not "
                "an object"
            )
        confidence = answer.get("confidence")
        if confidence is None:
            # A choice answer always carries confidence; if a deployment omits it,
            # the probability of the chosen label is the honest stand-in and the
            # report still has a number to calibrate.
            confidence = float(probabilities.get(label, 0.0))
        return Prediction(
            label=label,
            confidence=float(confidence),
            probabilities={str(k): float(v) for k, v in probabilities.items()},
            latency_ms=latency_ms,
        )

    def _post(self, payload: Mapping[str, Any]) -> tuple[int, str]:
        request = urllib.request.Request(
            self.base_url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
        )
        request.add_header("Content-Type", "application/json")
        if self.api_key:
            request.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.status, response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8", "replace")
        except urllib.error.URLError as exc:
            raise AdapterError(f"{self.name} could not be reached at {self.base_url}: {exc}") from exc
        except TimeoutError as exc:
            raise AdapterError(
                f"{self.name} did not answer within {self.timeout}s at {self.base_url}"
            ) from exc


def _detail(text: str) -> str:
    """The contract's error body, shortened.

    Both the 400 (string) and 422 (list of issues) shapes are worth keeping: the
    422 is where a SystemOne endpoint says which labels it could not use, and that
    sentence is the difference between "the model was wrong" and "the model was
    never asked the question you thought".
    """

    try:
        payload = json.loads(text)
    except ValueError:
        return _shorten(text)
    detail = payload.get("detail") if isinstance(payload, dict) else None
    if isinstance(detail, str):
        return _shorten(detail)
    if isinstance(detail, list) and detail:
        messages = [
            str(item.get("msg", "")) for item in detail if isinstance(item, dict)
        ]
        return _shorten("; ".join(message for message in messages if message))
    return _shorten(text)


def _shorten(text: str, limit: int = 240) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."
