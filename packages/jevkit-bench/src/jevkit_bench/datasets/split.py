"""Leakage-safe dataset splitting.

The default splitter groups records before splitting. A group is whatever the
source says makes two records the same real-world thing - a customer, a
conversation, a document - or, when the source says nothing, the normalised text
itself so that exact duplicates can never straddle a boundary.

Cross-split near-duplicates are detected afterwards and reported; the splitter
refuses to emit a split that contains them unless the caller explicitly
acknowledges them.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from jevkit_contracts.records import DecisionExample

from .text import find_near_duplicates, fingerprint


class LeakageError(ValueError):
    """Raised when a proposed split would leak evaluation data into training."""


@dataclass(frozen=True, slots=True)
class SplitResult:
    splits: Mapping[str, tuple[DecisionExample, ...]]
    strategy: str
    group_key: str | None
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def __getitem__(self, name: str) -> tuple[DecisionExample, ...]:
        return self.splits[name]

    @property
    def labels(self) -> tuple[str, ...]:
        seen: dict[str, None] = {}
        for examples in self.splits.values():
            for example in examples:
                for label in example.labels:
                    seen.setdefault(label, None)
        return tuple(sorted(seen))

    def counts(self) -> dict[str, int]:
        return {name: len(examples) for name, examples in self.splits.items()}

    def group_ids(self) -> dict[str, set[str]]:
        return {
            name: {_group_of(example, self.group_key) for example in examples}
            for name, examples in self.splits.items()
        }


DEFAULT_RATIOS = {"train": 0.7, "validation": 0.1, "test": 0.2}


def split_examples(
    examples: Sequence[DecisionExample],
    *,
    ratios: Mapping[str, float] | None = None,
    seed: int = 42,
    group_key: str | None = None,
    stratify: bool = True,
    near_duplicate_threshold: float = 0.85,
    allow_cross_split_near_duplicates: bool = False,
) -> SplitResult:
    """Split examples into train/validation/test without leaking groups.

    ``group_key`` selects a metadata field used as the grouping identity; when it
    is ``None`` the leakage-control key falls back to ``example.group`` and then
    to the normalised question text.
    """

    ratios = dict(ratios or DEFAULT_RATIOS)
    _check_ratios(ratios)
    if not examples:
        raise ValueError("cannot split an empty dataset")

    buckets: dict[str, list[DecisionExample]] = defaultdict(list)
    for example in examples:
        buckets[_group_of(example, group_key)].append(example)

    rng = random.Random(seed)
    assignment: dict[str, str] = {}
    if stratify:
        assignment.update(_stratified_assignment(buckets, ratios, rng))
    else:
        keys = sorted(buckets)
        rng.shuffle(keys)
        assignment.update(_allocate(keys, buckets, ratios))

    splits: dict[str, list[DecisionExample]] = {name: [] for name in ratios}
    for group, members in buckets.items():
        splits[assignment[group]].extend(members)

    for name in splits:
        splits[name].sort(key=lambda example: example.id)
        if not splits[name]:
            raise LeakageError(
                f"split {name!r} is empty with seed {seed}; the dataset is too small or too "
                "imbalanced to honour these ratios - supply more data or change the ratios"
            )

    warnings = _check_isolation(splits, group_key, near_duplicate_threshold)
    if warnings and not allow_cross_split_near_duplicates:
        raise LeakageError(
            "cross-split near-duplicates detected:\n  " + "\n  ".join(warnings)
        )

    return SplitResult(
        splits={name: tuple(items) for name, items in splits.items()},
        strategy="group_aware_stratified" if stratify else "group_aware_random",
        group_key=group_key,
        warnings=tuple(warnings),
    )


def _check_ratios(ratios: Mapping[str, float]) -> None:
    if set(ratios) != {"train", "validation", "test"}:
        raise ValueError("ratios must define exactly train, validation and test")
    if any(value <= 0 for value in ratios.values()):
        raise ValueError("every split ratio must be positive")
    total = sum(ratios.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"split ratios must sum to 1.0, got {total:.4f}")


def _group_of(example: DecisionExample, group_key: str | None) -> str:
    if group_key is not None:
        value = example.metadata.get(group_key)
        if value:
            return f"{group_key}:{value}"
    if example.group:
        return f"group:{example.group}"
    return f"text:{fingerprint(example.text)}"


def _allocate(
    ordered_groups: Sequence[str],
    buckets: Mapping[str, Sequence[DecisionExample]],
    ratios: Mapping[str, float],
) -> dict[str, str]:
    """Assign groups to splits by size, keeping each split near its target share."""

    total = sum(len(members) for members in buckets.values())
    targets = {name: ratio * total for name, ratio in ratios.items()}
    filled = {name: 0 for name in ratios}
    assignment: dict[str, str] = {}
    for group in ordered_groups:
        size = len(buckets[group])
        # choose the split furthest below its target; ties resolved by ratio order
        name = max(ratios, key=lambda candidate: (targets[candidate] - filled[candidate]) / ratios[candidate])
        assignment[group] = name
        filled[name] += size
    return assignment


def _stratified_assignment(
    buckets: Mapping[str, Sequence[DecisionExample]],
    ratios: Mapping[str, float],
    rng: random.Random,
) -> dict[str, str]:
    """Assign groups per dominant label so every split sees every label."""

    by_label: dict[str, list[str]] = defaultdict(list)
    for group, members in buckets.items():
        by_label[_dominant_label(members)].append(group)

    assignment: dict[str, str] = {}
    for label in sorted(by_label):
        groups = sorted(by_label[label])
        rng.shuffle(groups)
        sub_buckets = {group: buckets[group] for group in groups}
        assignment.update(_allocate(groups, sub_buckets, ratios))

    # labels with too few groups can starve a split; rebalance from the largest
    return _ensure_non_empty(assignment, buckets, ratios)


def _ensure_non_empty(
    assignment: dict[str, str], buckets: Mapping[str, Sequence[DecisionExample]], ratios: Mapping[str, float]
) -> dict[str, str]:
    for name in ratios:
        if not any(split == name for split in assignment.values()):
            donor_split = max(ratios, key=lambda candidate: sum(
                1 for split in assignment.values() if split == candidate
            ))
            donors = sorted(
                (group for group, split in assignment.items() if split == donor_split),
                key=lambda group: len(buckets[group]),
            )
            if len(donors) > 1:
                assignment[donors[-1]] = name
    return assignment


def _dominant_label(members: Sequence[DecisionExample]) -> str:
    counts: dict[str, int] = defaultdict(int)
    for example in members:
        for label in example.labels:
            counts[label] += 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _check_isolation(
    splits: Mapping[str, Sequence[DecisionExample]],
    group_key: str | None,
    threshold: float,
) -> list[str]:
    warnings: list[str] = []
    group_sets = {
        name: {_group_of(example, group_key) for example in examples}
        for name, examples in splits.items()
    }
    names = sorted(group_sets)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            shared = group_sets[left] & group_sets[right]
            if shared:
                warnings.append(
                    f"{left} and {right} share {len(shared)} leakage group(s), e.g. {sorted(shared)[0]}"
                )
            duplicates = _cross_split_near_duplicates(splits[left], splits[right], threshold)
            warnings.extend(duplicates)
    return warnings


def _cross_split_near_duplicates(
    left: Sequence[DecisionExample], right: Sequence[DecisionExample], threshold: float
) -> list[str]:
    texts = [example.text for example in left] + [example.text for example in right]
    pairs = find_near_duplicates(texts, threshold=threshold)
    out: list[str] = []
    for i, j, score in pairs:
        if i < len(left) <= j:
            out.append(
                f"near-duplicate ({score:.2f}) between {left[i].id!r} and {right[j - len(left)].id!r}"
            )
    return out[:10]


__all__ = ["DEFAULT_RATIOS", "LeakageError", "SplitResult", "split_examples"]
