"""Dataset loading, manifests, leakage-safe splitting and the suite registry."""

from __future__ import annotations

from .io import (
    DatasetFormatError,
    dedupe,
    load_examples,
    read_csv,
    read_json,
    read_jsonl,
    write_csv,
    write_jsonl,
)
from .manifest import (
    build_manifest,
    canonical_manifest_sequence,
    conflicting_examples,
    label_distribution,
    label_imbalance_ratio,
    labels_of,
    near_duplicate_pairs,
    split_digest,
)
from .registry import (
    SuiteDefinition,
    SuiteNotAvailable,
    all_suites,
    get_suite,
    require_available,
    suites_by_priority,
)
from .split import DEFAULT_RATIOS, LeakageError, SplitResult, split_examples

__all__ = [
    "DEFAULT_RATIOS",
    "DatasetFormatError",
    "LeakageError",
    "SplitResult",
    "SuiteDefinition",
    "SuiteNotAvailable",
    "all_suites",
    "build_manifest",
    "canonical_manifest_sequence",
    "conflicting_examples",
    "dedupe",
    "get_suite",
    "label_distribution",
    "label_imbalance_ratio",
    "labels_of",
    "load_examples",
    "near_duplicate_pairs",
    "read_csv",
    "read_json",
    "read_jsonl",
    "require_available",
    "split_digest",
    "split_examples",
    "suites_by_priority",
    "write_csv",
    "write_jsonl",
]
