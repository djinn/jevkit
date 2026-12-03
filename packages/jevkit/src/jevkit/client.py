"""Batching and async wrappers around the synchronous engine."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Sequence
from typing import Any

from jevkit_contracts.decision import DecisionRequest
from jevkit_contracts.response import DecisionResponse

from jevkit.inference.engine import DecisionEngine

__all__ = ["AsyncDecisionEngine", "BatchDecisionEngine"]


class BatchDecisionEngine:
    """Group requests so the encoder sees a batch, not one question at a time.

    ``decide_batch`` already does the right thing per call; this wrapper exists so
    a caller with 10,000 questions does not accidentally write a loop. Results are
    returned in input order, and the chunk size is bounded because a batch that
    exceeds the deployment's limit would be refused by the API for the same reason.
    """

    def __init__(self, engine: DecisionEngine, *, batch_size: int = 32) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.engine = engine
        self.batch_size = int(batch_size)

    @classmethod
    def from_bundle(cls, directory: str, *, batch_size: int = 32, **kwargs: Any) -> BatchDecisionEngine:
        return cls(DecisionEngine.from_bundle(directory, **kwargs), batch_size=batch_size)

    @property
    def model_version(self) -> str:
        return self.engine.model_version

    def decide_many(self, requests: Sequence[DecisionRequest]) -> list[DecisionResponse]:
        """Score every request, in chunks, preserving order."""

        responses: list[DecisionResponse] = []
        for start in range(0, len(requests), self.batch_size):
            chunk = requests[start : start + self.batch_size]
            responses.extend(self.engine.decide_batch(chunk))
        return responses

    def decide_texts(
        self,
        questions: Iterable[tuple[str, Sequence[str]]],
        *,
        context: str = "",
    ) -> list[DecisionResponse]:
        requests = [
            DecisionRequest(
                request_id=f"batch-{index}",
                question=question,
                choices=tuple(choices),
                context=context,
            )
            for index, (question, choices) in enumerate(questions)
        ]
        return self.decide_many(requests)


class AsyncDecisionEngine:
    """Run the synchronous engine from async code without blocking the loop.

    The engine is thread-safe but not parallel: decisions serialise on its lock so
    that counters and calibration stay consistent. This wrapper therefore buys
    responsiveness, not throughput, and the docstring says so rather than leaving a
    caller to discover it under load.
    """

    def __init__(self, engine: DecisionEngine, *, max_concurrency: int = 4) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        self.engine = engine
        self.max_concurrency = int(max_concurrency)
        self._semaphore: asyncio.Semaphore | None = None
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None

    @classmethod
    def from_bundle(
        cls, directory: str, *, max_concurrency: int = 4, **kwargs: Any
    ) -> AsyncDecisionEngine:
        return cls(DecisionEngine.from_bundle(directory, **kwargs), max_concurrency=max_concurrency)

    @property
    def model_version(self) -> str:
        return self.engine.model_version

    def _limit(self) -> asyncio.Semaphore:
        # A Semaphore is bound to the running loop; creating it lazily and per loop
        # keeps `asyncio.run(...)` twice in one process from raising.
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._semaphore_loop is not loop:
            self._semaphore = asyncio.Semaphore(self.max_concurrency)
            self._semaphore_loop = loop
        return self._semaphore

    async def decide(self, request: DecisionRequest) -> DecisionResponse:
        async with self._limit():
            return await asyncio.to_thread(self.engine.decide, request)

    async def decide_text(
        self,
        question: str,
        choices: Sequence[str],
        *,
        context: str = "",
        request_id: str | None = None,
    ) -> DecisionResponse:
        return await self.decide(
            DecisionRequest(
                request_id=request_id,
                question=question,
                choices=tuple(choices),
                context=context,
            )
        )

    async def decide_many(
        self, requests: Sequence[DecisionRequest]
    ) -> list[DecisionResponse]:
        return list(await asyncio.gather(*(self.decide(request) for request in requests)))
