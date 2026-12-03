from __future__ import annotations

import pytest

from jevkit_bench.datasets.split import LeakageError, split_examples
from jevkit_contracts.records import DecisionExample


def _dataset(size_per_label: int = 20, labels: tuple[str, ...] = ("A", "B", "C")) -> list[DecisionExample]:
    examples: list[DecisionExample] = []
    for label in labels:
        for index in range(size_per_label):
            examples.append(
                DecisionExample(
                    id=f"{label.lower()}{index:03d}",
                    question=f"{label} question number {index}",
                    context=f"context for {label} {index}",
                    labels=(label,),
                    group=f"g_{label}_{index}",
                )
            )
    return examples


def test_split_is_reproducible_for_a_seed() -> None:
    examples = _dataset()
    first = split_examples(examples, seed=7)
    second = split_examples(list(reversed(examples)), seed=7)
    assert {name: [e.id for e in items] for name, items in first.splits.items()} == {
        name: [e.id for e in items] for name, items in second.splits.items()
    }


def test_every_split_contains_every_label() -> None:
    result = split_examples(_dataset(), seed=1)
    for name, examples in result.splits.items():
        assert {example.label for example in examples} == {"A", "B", "C"}, name


def test_split_ratios_are_approximately_honoured() -> None:
    result = split_examples(_dataset(size_per_label=50), seed=3)
    counts = result.counts()
    total = sum(counts.values())
    assert total == 150
    assert 0.6 <= counts["train"] / total <= 0.8
    assert 0.05 <= counts["validation"] / total <= 0.2
    assert 0.1 <= counts["test"] / total <= 0.3


def test_groups_never_straddle_splits() -> None:
    grouped = [
        DecisionExample(id="a1", question="one", labels=("A",), group="customer_1"),
        DecisionExample(id="a2", question="two", labels=("A",), group="customer_1"),
        DecisionExample(id="a3", question="three", labels=("A",), group="customer_1"),
    ] + _dataset(size_per_label=10, labels=("B", "C"))
    result = split_examples(grouped, seed=5)
    seen: dict[str, str] = {}
    for name, examples in result.splits.items():
        for example in examples:
            if example.group == "customer_1":
                assert seen.setdefault("customer_1", name) == name


def test_identical_texts_cannot_be_split_across_splits() -> None:
    examples = [
        DecisionExample(id=f"x{i}", question="identical question", labels=("A",)) for i in range(4)
    ] + _dataset(size_per_label=10, labels=("B", "C"))
    result = split_examples(examples, seed=2)
    holders = {name for name, items in result.splits.items() if any(e.id.startswith("x") for e in items)}
    assert len(holders) == 1


SENTENCE = "the customer reported that their card payment was declined at the store yesterday"


def _long_dataset(per_label: int = 12) -> list[DecisionExample]:
    examples: list[DecisionExample] = []
    for label in ("A", "B", "C"):
        for index in range(per_label):
            examples.append(
                DecisionExample(
                    id=f"{label.lower()}{index:03d}",
                    question=f"{SENTENCE} case {label} {index}",
                    labels=(label,),
                    group=f"g_{label}_{index}",
                )
            )
    return examples


def _paraphrase() -> DecisionExample:
    """A one-word edit of ``a000``: different group, so only the similarity check can catch it."""

    return DecisionExample(
        id="leak_1",
        question=f"{SENTENCE} cases A 0",
        labels=("A",),
        group="distinct_group",
    )


def test_paraphrase_fixture_is_actually_similar() -> None:
    from jevkit_bench.datasets.text import jaccard, shingles

    original = _long_dataset()[0]
    score = jaccard(shingles(original.text), shingles(_paraphrase().text))
    assert score >= 0.6, score


def test_cross_split_near_duplicates_raise_by_default() -> None:
    with pytest.raises(LeakageError, match="near-duplicate"):
        split_examples(
            _long_dataset() + [_paraphrase()], seed=11, near_duplicate_threshold=0.6
        )


def test_explicit_acknowledgement_records_warnings() -> None:
    result = split_examples(
        _long_dataset() + [_paraphrase()],
        seed=11,
        near_duplicate_threshold=0.6,
        allow_cross_split_near_duplicates=True,
    )
    assert result.warnings
    assert "near-duplicate" in result.warnings[0]


def test_invalid_ratios_rejected() -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        split_examples(_dataset(), ratios={"train": 0.5, "validation": 0.1, "test": 0.1})
    with pytest.raises(ValueError, match="exactly train"):
        split_examples(_dataset(), ratios={"train": 0.8, "test": 0.2})


def test_empty_dataset_rejected() -> None:
    with pytest.raises(ValueError):
        split_examples([])


def test_split_result_reports_labels_and_counts() -> None:
    result = split_examples(_dataset(size_per_label=10), seed=4)
    assert result.labels == ("A", "B", "C")
    assert sum(result.counts().values()) == 30
    assert result.strategy == "group_aware_stratified"
