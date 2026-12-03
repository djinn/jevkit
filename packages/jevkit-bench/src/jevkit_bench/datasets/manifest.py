"""Building dataset manifests from loaded examples.

Split hashes are computed over canonical JSONL bytes: keys sorted, records sorted
by id, UTF-8, one record per line. The same examples therefore always produce the
same hash, on any machine, without depending on how the file was written.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone

from jevkit_contracts.manifest import DatasetManifest, SplitManifest
from jevkit_contracts.records import DecisionExample

from .text import find_near_duplicates, fingerprint


def canonical_manifest_sequence(examples: Sequence[DecisionExample]) -> bytes:
    lines = [
        json.dumps(example.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
        for example in sorted(examples, key=lambda item: item.id)
    ]
    return b"".join(line + b"\n" for line in lines)


def split_digest(examples: Sequence[DecisionExample]) -> str:
    return hashlib.sha256(canonical_manifest_sequence(examples)).hexdigest()


def label_distribution(examples: Sequence[DecisionExample]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for example in examples:
        counts.update(example.labels)
    return dict(sorted(counts.items()))


def label_imbalance_ratio(examples: Sequence[DecisionExample]) -> float:
    """Size of the largest class over the median class.

    Reported instead of a bare "imbalanced" flag because the number is what tells
    a customer whether their data can support the task at all.
    """

    counts = sorted(label_distribution(examples).values())
    if not counts:
        return 0.0
    median = statistics.median(counts)
    return round(counts[-1] / median, 3) if median else float("inf")


def conflicting_examples(
    examples: Sequence[DecisionExample],
) -> list[tuple[DecisionExample, DecisionExample]]:
    """Same normalised text, different label: label noise or genuine ambiguity."""

    by_text: dict[str, list[DecisionExample]] = defaultdict(list)
    for example in examples:
        by_text[fingerprint(example.text)].append(example)
    conflicts: list[tuple[DecisionExample, DecisionExample]] = []
    for members in by_text.values():
        if len(members) < 2:
            continue
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                if set(members[i].labels) != set(members[j].labels):
                    conflicts.append((members[i], members[j]))
    return conflicts


def near_duplicate_pairs(
    examples: Sequence[DecisionExample], threshold: float = 0.85
) -> list[tuple[str, str, float]]:
    pairs = find_near_duplicates([example.text for example in examples], threshold=threshold)
    return [(examples[i].id, examples[j].id, score) for i, j, score in pairs]


def build_manifest(
    *,
    dataset_id: str,
    version: str,
    revision: str,
    source: str,
    license: str,
    licence_reviewed: bool,
    task: str,
    splits: Mapping[str, Sequence[DecisionExample]],
    capability: str = "",
    priority: str = "P1",
    transformation: str = "",
    split_strategy: str = "group_aware_stratified",
    group_key: str | None = None,
    notes: str = "",
    created_at: str | None = None,
) -> DatasetManifest:
    split_manifests: dict[str, SplitManifest] = {}
    for name, examples in splits.items():
        split_manifests[name] = SplitManifest(
            name=name,
            count=len(examples),
            sha256=split_digest(examples),
            labels=tuple(labels_of(examples)),
            knowledge_eligible=name in {"train", "validation"},
        )
    return DatasetManifest(
        dataset_id=dataset_id,
        version=version,
        revision=revision,
        source=source,
        license=license,
        licence_reviewed=licence_reviewed,
        task=task,
        splits=split_manifests,
        capability=capability,
        priority=priority,
        transformation=transformation,
        split_strategy=split_strategy,
        group_key=group_key,
        created_at=created_at or datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        notes=notes,
    )


def labels_of(examples: Sequence[DecisionExample]) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for example in examples:
        for label in example.labels:
            seen.setdefault(label, None)
    return tuple(sorted(seen))


__all__ = [
    "build_manifest",
    "canonical_manifest_sequence",
    "conflicting_examples",
    "label_distribution",
    "label_imbalance_ratio",
    "labels_of",
    "near_duplicate_pairs",
    "split_digest",
]
