"""Tokenisation and sliding windows.

The context engine needs token counts, not embeddings: it decides where windows
end, how much overlap carries facts forward and when to stop considering older
text. Using a cheap deterministic tokenizer keeps window boundaries reproducible
across machines, which matters because window boundaries decide what the engine
could have known at each decision.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

_TOKEN = re.compile(r"\S+")
_CLAUSE_END = re.compile(r"[.!?;]\s")


@dataclass(frozen=True, slots=True)
class Token:
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Window:
    index: int
    start_token: int
    end_token: int
    text: str
    overlap_tokens: int

    @property
    def token_count(self) -> int:
        return self.end_token - self.start_token

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "start_token": self.start_token,
            "end_token": self.end_token,
            "token_count": self.token_count,
            "overlap_tokens": self.overlap_tokens,
        }


def tokenize(text: str) -> list[Token]:
    return [Token(match.group(0), match.start(), match.end()) for match in _TOKEN.finditer(text)]


def count_tokens(text: str) -> int:
    return sum(1 for _ in _TOKEN.finditer(text))


def sliding_windows(text: str, *, window_tokens: int, overlap_tokens: int) -> Iterator[Window]:
    """Yield overlapping word windows over ``text``.

    Window boundaries snap to clause boundaries where one is close, so a sentence
    is rarely split across two windows. Facts live in sentences; splitting them
    reduces extraction quality for no benefit.
    """

    if window_tokens <= 0:
        raise ValueError("window_tokens must be positive")
    if overlap_tokens < 0 or overlap_tokens >= window_tokens:
        raise ValueError("overlap_tokens must be >= 0 and smaller than window_tokens")

    tokens = tokenize(text)
    if not tokens:
        return

    step = window_tokens - overlap_tokens
    start = 0
    index = 0
    while start < len(tokens):
        end = min(start + window_tokens, len(tokens))
        if end < len(tokens):
            end = _snap_end(tokens, start, end, window_tokens)
        snippet_start = tokens[start].start
        snippet_end = tokens[end - 1].end
        yield Window(
            index=index,
            start_token=start,
            end_token=end,
            text=text[snippet_start:snippet_end],
            overlap_tokens=overlap_tokens if index else 0,
        )
        if end >= len(tokens):
            break
        start = end - overlap_tokens
        index += 1


def _snap_end(tokens: Sequence[Token], start: int, end: int, window_tokens: int) -> int:
    """Move the window end back to the nearest clause boundary, within 25%."""

    horizon = max(start + int(window_tokens * 0.75), start + 1)
    for position in range(end - 1, horizon - 1, -1):
        if _CLAUSE_END.search(tokens[position].text):
            return position + 1
    return end


__all__ = ["Token", "Window", "count_tokens", "sliding_windows", "tokenize"]
