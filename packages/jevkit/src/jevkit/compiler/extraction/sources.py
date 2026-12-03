"""Reading approved knowledge sources and extracting typed facts.

Compilation starts from a directory of approved material - policy documents,
warranty terms, escalation matrices - and produces typed facts with provenance.
Each fact records the file, the byte span and the extraction pattern, which is the
only way a claim like "ESCALATE because policy_limit_42 says 15000" can be checked.
"""

from __future__ import annotations

import hashlib
import os
import unicodedata
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from ...context.extraction import ExtractedFact, extract_facts

SUPPORTED_SUFFIXES = (".txt", ".md", ".text")


class SourceError(ValueError):
    """Raised when a knowledge source cannot be read or is not approved."""


@dataclass(frozen=True, slots=True)
class SourceDocument:
    source_id: str
    path: str
    sha256: str
    bytes: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "path": self.path,
            "sha256": self.sha256,
            "bytes": self.bytes,
            "chars": len(self.text),
        }


@dataclass(frozen=True, slots=True)
class SourcedFact:
    fact: ExtractedFact
    source_id: str
    source_version: int

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.fact.to_dict(),
            "source_id": self.source_id,
            "source_version": self.source_version,
        }


def read_source_file(path: str) -> SourceDocument:
    """Read one approved document, recording the hash that provenance cites."""

    name = os.path.basename(path)
    suffix = os.path.splitext(name)[1].lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise SourceError(
            f"unsupported knowledge source {name!r}; approved formats are "
            + ", ".join(SUPPORTED_SUFFIXES)
        )
    if not os.path.isfile(path):
        raise SourceError(f"knowledge source {path!r} does not exist")
    with open(path, "rb") as handle:
        raw = handle.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SourceError(f"{name!r} is not valid UTF-8: {exc}") from exc
    return SourceDocument(
        source_id=os.path.splitext(name)[0],
        path=path,
        sha256=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),
        text=text,
    )


def read_source_files(paths: Sequence[str]) -> list[SourceDocument]:
    """Read an explicit list of documents, refusing duplicates of a source id.

    Two files with the same stem would both claim the same ``source_id``, and a
    citation that names one of them would be ambiguous. Refusing is cheaper than
    discovering it during an audit.
    """

    documents: list[SourceDocument] = []
    seen: dict[str, str] = {}
    for path in paths:
        document = read_source_file(path)
        if document.source_id in seen:
            raise SourceError(
                f"two knowledge sources share the id {document.source_id!r} "
                f"({seen[document.source_id]!r} and {path!r}); rename one of them"
            )
        seen[document.source_id] = path
        documents.append(document)
    if not documents:
        raise SourceError("no knowledge sources were supplied")
    return documents


def read_sources(directory: str, *, version: int = 0) -> list[SourceDocument]:
    if not os.path.isdir(directory):
        raise SourceError(f"knowledge source directory {directory!r} does not exist")

    paths = [
        os.path.join(directory, name)
        for name in sorted(os.listdir(directory))
        if not os.path.isdir(os.path.join(directory, name))
    ]
    if not paths:
        raise SourceError(f"no knowledge sources found in {directory!r}")
    # Every file in the directory must be readable: skipping an unsupported
    # format silently would mean compiling a corpus that is not the corpus.
    return read_source_files(paths)


def extract_sourced_facts(documents: Sequence[SourceDocument]) -> list[SourcedFact]:
    facts: list[SourcedFact] = []
    for document in documents:
        for extracted in extract_facts(document.text):
            facts.append(
                SourcedFact(fact=extracted, source_id=document.source_id, source_version=0)
            )
    return facts


def canonicalize(text: str) -> str:
    """Fold case, accents and whitespace so equivalent names resolve to one key."""

    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(stripped.casefold().split())


def terminology_mappings(documents: Sequence[SourceDocument]) -> dict[str, str]:
    """Mine ``X is also known as Y`` style terminology from the corpus.

    Enterprise corpora are full of synonyms ("excess" / "deductible"). Mapping them
    is exactly the sort of knowledge that should not require gradient descent.
    """

    import re

    # A term is one to three words. Allowing spaces inside the character class
    # made the pattern swallow the rest of the sentence: "a deductible is also
    # called an excess and applies to every claim" produced a mapping from a
    # sentence to a sentence.
    word = r"[A-Za-z][A-Za-z\-]*"
    term = rf"{word}(?:\s+{word}){{0,2}}"
    pattern = re.compile(
        rf"(?P<canonical>{term})\s+(?:is also known as|also called|a\.k\.a\.)\s+(?P<alias>{term})",
        re.IGNORECASE,
    )
    articles = ("a ", "an ", "the ")
    mappings: dict[str, str] = {}
    for document in documents:
        for match in pattern.finditer(document.text):
            canonical = canonicalize(match.group("canonical"))
            alias = canonicalize(match.group("alias"))
            for article in articles:
                if canonical.startswith(article):
                    canonical = canonical[len(article) :]
                if alias.startswith(article):
                    alias = alias[len(article) :]
            canonical = _drop_trailing_stopwords(canonical)
            alias = _drop_trailing_stopwords(alias)
            if canonical and alias and canonical != alias:
                mappings[alias] = canonical
    return dict(sorted(mappings.items()))


_TRAILING_STOPWORDS = frozenset({"is", "and", "or", "the", "of", "to", "for", "with", "that", "which"})


def _drop_trailing_stopwords(term: str) -> str:
    words = term.split()
    while words and words[-1] in _TRAILING_STOPWORDS:
        words.pop()
    return " ".join(words)


def iter_chunks(text: str, *, max_chars: int = 2_000) -> Iterator[str]:
    """Split a document on paragraph boundaries, bounded for extraction."""

    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    buffer: list[str] = []
    length = 0
    for paragraph in text.split("\n\n"):
        if length + len(paragraph) > max_chars and buffer:
            yield "\n\n".join(buffer)
            buffer, length = [], 0
        buffer.append(paragraph)
        length += len(paragraph)
    if buffer:
        yield "\n\n".join(buffer)


__all__ = [
    "SUPPORTED_SUFFIXES",
    "SourcedFact",
    "SourceDocument",
    "SourceError",
    "canonicalize",
    "extract_sourced_facts",
    "iter_chunks",
    "read_source_file",
    "read_source_files",
    "read_sources",
    "terminology_mappings",
]
