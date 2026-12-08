"""Memoising the encodings of candidate decisions.

Scoring a decision means encoding the question *and every candidate*. With the
reference hashing encoder that is free enough to do per request. With a neural
backbone it is not: 77 candidates at ~81 ms each is ~2.4 s per decision on CPU,
while the same decision with the vectors already in hand is ~82 ms. The
candidates are the stable half of that work - a deployment scores the same
closed label set thousands of times, and each label's text does not change.

This is a memo of a deterministic function, so it cannot change a decision. It
is bounded and evicts least-recently-used entries, because the alternative - an
unbounded dictionary keyed by request-supplied text - is a memory leak with an
attacker-friendly size knob.

A cache belongs to one encoder instance. Reusing it after the encoder changed
would serve vectors from a model that is no longer loaded, so the encoder is a
constructor argument and the cache keeps a reference to it.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Sequence

from ..backbone.base import Encoder, SparseVector

DEFAULT_CAPACITY = 512
"""Candidate texts kept. At 1024 dimensions one entry is ~70 KB, so this is
~36 MB resident at full occupancy - a serving process cost, not a training one."""


class CandidateCache:
    """A bounded, least-recently-used cache of ``text -> vector``."""

    def __init__(self, encoder: Encoder, *, capacity: int = DEFAULT_CAPACITY) -> None:
        if capacity < 0:
            raise ValueError("capacity cannot be negative")
        self.encoder = encoder
        self.capacity = capacity
        self._entries: OrderedDict[str, SparseVector] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def encode(self, texts: Sequence[str]) -> list[SparseVector]:
        """Encode ``texts``, encoding only the ones not already cached."""

        if not texts:
            return []

        resolved: dict[str, SparseVector] = {}
        missing: list[str] = []
        with self._lock:
            for text in texts:
                if text in resolved or text in missing:
                    continue
                cached = self._entries.get(text)
                if cached is None:
                    missing.append(text)
                else:
                    # A hit is a use: move it to the recent end so the eviction
                    # order reflects traffic rather than first-arrival order.
                    self._entries.move_to_end(text)
                    self.hits += 1
                    resolved[text] = cached

        if missing:
            # Encoded outside the lock: two threads may encode the same missing
            # text at once, which wastes work but cannot serve a wrong vector.
            fresh = self.encoder.encode(missing)
            with self._lock:
                for text, vector in zip(missing, fresh, strict=True):
                    resolved[text] = vector
                    self.misses += 1
                    if self.capacity == 0:
                        continue
                    self._entries[text] = vector
                    self._entries.move_to_end(text)
                while len(self._entries) > self.capacity:
                    self._entries.popitem(last=False)

        return [resolved[text] for text in texts]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "capacity": self.capacity,
                "hits": self.hits,
                "misses": self.misses,
            }

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


__all__ = ["DEFAULT_CAPACITY", "CandidateCache"]
