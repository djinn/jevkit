"""Text normalisation and near-duplicate detection.

Duplicate and near-duplicate detection is a dataset-governance requirement
(SPECS.md §6.3), not a nicety: a test example that is a paraphrase of a training
example measures memorisation, not decision quality.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable

_WHITESPACE = re.compile(r"\s+")
_NON_WORD = re.compile(r"[^\w\s]+", re.UNICODE)


def normalize_text(text: str) -> str:
    """Lowercase, NFKC-normalise, strip punctuation and collapse whitespace.

    Aggressive on purpose: two records that normalise to the same string are
    treated as the same example, which is the conservative choice for leakage
    control.
    """

    decomposed = unicodedata.normalize("NFKC", text).casefold()
    stripped = _NON_WORD.sub(" ", decomposed)
    return _WHITESPACE.sub(" ", stripped).strip()


def fingerprint(text: str) -> str:
    """Stable identity of an example's text after normalisation."""

    return hashlib.sha1(normalize_text(text).encode("utf-8")).hexdigest()


def shingles(text: str, size: int = 3) -> frozenset[str]:
    """Word n-grams used for near-duplicate similarity."""

    tokens = normalize_text(text).split()
    if len(tokens) < size:
        return frozenset(tokens)
    return frozenset(" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1))


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


def find_near_duplicates(
    texts: Iterable[str], *, threshold: float = 0.85, size: int = 3
) -> list[tuple[int, int, float]]:
    """Return ``(i, j, similarity)`` for pairs at or above ``threshold``.

    Quadratic in the worst case. Suites in this repository are small enough that
    an exact comparison is cheaper than the false negatives of an approximate
    index, and duplicate detection runs offline at manifest-build time.
    """

    signatures = [shingles(text, size=size) for text in texts]
    matches: list[tuple[int, int, float]] = []
    for i in range(len(signatures)):
        for j in range(i + 1, len(signatures)):
            score = jaccard(signatures[i], signatures[j])
            if score >= threshold:
                matches.append((i, j, round(score, 4)))
    return matches
