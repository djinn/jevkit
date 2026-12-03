"""The HTTP adapter: how any model, in any language, gets benchmarked.

Jevkit is scored through this adapter, not through an import. That is deliberate:
if the benchmark linked against the model's internals it could not be trusted to
measure a competitor's endpoint, and it could not run in an air-gapped site next to
a service someone else operates. The protocol is the public decision contract
(SPECS.md §13), so anything that speaks it is measurable.

Latency is measured per request around the HTTP call and includes the network
round trip, because that is what a deployment costs. Batching totals are divided
across the batch and the report says so rather than pretending per-item cost is
knowable from one batched call.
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

__all__ = ["HttpAdapter"]


@dataclass
class HttpAdapter:
    base_url: str
    api_key: str | None = field(default=None, repr=False)
    timeout: float = 30.0
    batch_size: int = 1
    name: str = "remote-http"
    version: str = "1"

    def __post_init__(self) -> None:
        if not self.base_url.startswith(("http://", "https://")):
            raise AdapterError(
                f"base_url must start with http:// or https://, got {self.base_url!r}"
            )
        if self.batch_size < 1:
            raise AdapterError("batch_size must be at least 1")
        self.base_url = self.base_url.rstrip("/")

    def describe(self) -> Mapping[str, Any]:
        return {
            "adapter": self.name,
            "version": self.version,
            "kind": "remote",
            "endpoint": self.base_url,
            "authenticated": self.api_key is not None,
            "batch_size": self.batch_size,
            "note": (
                "measured over HTTP; latency includes the network round trip"
                if self.batch_size == 1
                else "measured over HTTP batch calls; per-request latency is the batch mean"
            ),
        }

    def predict(self, requests: Sequence[DecisionRequest]) -> list[Prediction]:
        predictions: list[Prediction] = []
        for start in range(0, len(requests), self.batch_size):
            chunk = list(requests[start : start + self.batch_size])
            predictions.extend(self._predict_chunk(chunk))
        return predictions

    # -- internals -------------------------------------------------------
    def _predict_chunk(self, requests: Sequence[DecisionRequest]) -> list[Prediction]:
        if len(requests) == 1:
            payload = requests[0].to_dict()
            path = "/v1/decide"
        else:
            payload = {"requests": [request.to_dict() for request in requests]}
            path = "/v1/decide/batch"

        started = time.perf_counter()
        status, body = self._post(path, payload)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if status != 200:
            raise AdapterError(
                f"{self.name} returned HTTP {status} for {path}: {_shorten(body)}"
            )
        try:
            decoded = json.loads(body)
        except ValueError as exc:
            raise AdapterError(f"{self.name} returned non-JSON: {_shorten(body)}") from exc

        if len(requests) == 1:
            return [self._prediction(decoded, requests[0], elapsed_ms)]
        responses = decoded.get("responses")
        if not isinstance(responses, list) or len(responses) != len(requests):
            raise AdapterError(
                f"{self.name} batch response did not contain {len(requests)} responses"
            )
        share = elapsed_ms / len(requests)
        return [
            self._prediction(item, request, share)
            for item, request in zip(responses, requests, strict=True)
        ]

    def _prediction(
        self, payload: Any, request: DecisionRequest, latency_ms: float
    ) -> Prediction:
        if not isinstance(payload, Mapping):
            raise AdapterError(f"{self.name} returned a non-object prediction")
        probabilities = payload.get("probabilities") or {}
        if not isinstance(probabilities, Mapping):
            raise AdapterError(f"{self.name} returned a non-object probabilities field")
        try:
            clean = {str(label): float(value) for label, value in probabilities.items()}
        except (TypeError, ValueError) as exc:
            raise AdapterError(
                f"{self.name} returned non-numeric probabilities: {probabilities!r}"
            ) from exc
        label = payload.get("decision", payload.get("label"))
        if label is not None and not isinstance(label, str):
            raise AdapterError(f"{self.name} returned a non-string decision {label!r}")
        confidence = payload.get("confidence")
        if confidence is None:
            confidence = clean.get(label, 0.0) if label else 0.0
        try:
            confidence = float(confidence)
        except (TypeError, ValueError) as exc:
            raise AdapterError(
                f"{self.name} returned a non-numeric confidence {confidence!r}"
            ) from exc
        return Prediction(
            label=label,
            confidence=confidence,
            probabilities=clean,
            latency_ms=latency_ms,
            abstained=bool(payload.get("abstained", False)) or label is None,
        )

    def _post(self, path: str, payload: Mapping[str, Any]) -> tuple[int, str]:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(self.base_url + path, data=data, method="POST")
        request.add_header("Content-Type", "application/json")
        if self.api_key:
            request.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.status, response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8", "replace")
        except urllib.error.URLError as exc:
            raise AdapterError(
                f"cannot reach {self.base_url}: {exc.reason}"
            ) from exc


def _shorten(text: str, limit: int = 200) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[:limit] + "..."
