from __future__ import annotations

import pytest

from jevkit_bench.datasets.manifest import (
    build_manifest,
    conflicting_examples,
    label_distribution,
    label_imbalance_ratio,
    near_duplicate_pairs,
    split_digest,
)
from jevkit_bench.datasets.registry import SuiteNotAvailable, all_suites, get_suite, require_available
from jevkit_contracts.records import DecisionExample


def _examples() -> list[DecisionExample]:
    return [
        DecisionExample(id="1", question="card declined", labels=("CARD_PAYMENT",)),
        DecisionExample(id="2", question="lost card", labels=("LOST_CARD",)),
        DecisionExample(id="3", question="another lost card", labels=("LOST_CARD",)),
    ]


def test_manifest_carries_split_hashes_and_counts() -> None:
    examples = _examples()
    manifest = build_manifest(
        dataset_id="quickstart",
        version="0.1.0",
        revision="local",
        source="benchmarks/public/quickstart",
        license="MIT",
        licence_reviewed=True,
        task="single_label_intent",
        priority="P0",
        splits={"train": examples[:2], "test": examples[2:]},
    )
    assert manifest.splits["train"].count == 2
    assert manifest.splits["train"].sha256 == split_digest(examples[:2])
    assert manifest.splits["train"].labels == ("CARD_PAYMENT", "LOST_CARD")
    assert manifest.splits["test"].knowledge_eligible is False
    assert manifest.total_examples == 3
    assert len(manifest.digest) == 64


def test_manifest_hash_is_independent_of_input_order() -> None:
    examples = _examples()
    kwargs = dict(
        dataset_id="quickstart",
        version="0.1.0",
        revision="local",
        source="local",
        license="MIT",
        licence_reviewed=True,
        task="single_label_intent",
        created_at="2026-08-10T00:00:00+00:00",
    )
    first = build_manifest(splits={"test": examples}, **kwargs)
    second = build_manifest(splits={"test": list(reversed(examples))}, **kwargs)
    assert first.digest == second.digest


def test_label_distribution_and_imbalance() -> None:
    examples = _examples()
    assert label_distribution(examples) == {"CARD_PAYMENT": 1, "LOST_CARD": 2}
    assert label_imbalance_ratio(examples) == 1.333
    assert label_imbalance_ratio([]) == 0.0


def test_conflicting_labels_detected() -> None:
    examples = [
        DecisionExample(id="1", question="Is this fraud?", labels=("YES",)),
        DecisionExample(id="2", question="is this FRAUD?", labels=("NO",)),
        DecisionExample(id="3", question="unrelated", labels=("YES",)),
    ]
    conflicts = conflicting_examples(examples)
    assert len(conflicts) == 1
    assert {conflicts[0][0].id, conflicts[0][1].id} == {"1", "2"}


def test_same_label_is_not_a_conflict() -> None:
    examples = [
        DecisionExample(id="1", question="Is this fraud?", labels=("YES",)),
        DecisionExample(id="2", question="is this fraud", labels=("YES",)),
    ]
    assert conflicting_examples(examples) == []


def test_near_duplicate_pairs_report_ids() -> None:
    examples = [
        DecisionExample(id="1", question="my card was declined today", labels=("A",)),
        DecisionExample(id="2", question="my card was declined today!", labels=("A",)),
        DecisionExample(id="3", question="something entirely different", labels=("A",)),
    ]
    pairs = near_duplicate_pairs(examples, threshold=0.8)
    assert ("1", "2", 1.0) in pairs


def test_registry_is_explicit_about_verification() -> None:
    banking77 = get_suite("banking77")
    assert banking77.priority == "P0"
    assert banking77.available is False
    with pytest.raises(SuiteNotAvailable, match="licence review"):
        require_available("banking77")


def test_registry_covers_every_public_suite_in_the_spec() -> None:
    ids = {suite.suite_id for suite in all_suites()}
    expected = {
        "banking77",
        "clinc150",
        "mnli",
        "boolq",
        "contractnli",
        "goemotions",
        "massive",
        "bfcl",
        "longbench",
        "ruler",
        "gsm8k",
        "harmbench",
    }
    assert expected <= ids
    for name in ("jevkit_decision", "jevkit_stream", "jevkit_abstain", "jevkit_hardware"):
        assert name in ids


def test_unknown_suite_lists_the_known_ones() -> None:
    with pytest.raises(KeyError, match="banking77"):
        get_suite("banking-77")
