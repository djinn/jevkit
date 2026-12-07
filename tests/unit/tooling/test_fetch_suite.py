"""The suite fetcher's decisions, tested without a network.

``scripts/fetch_suite.py`` is the seam where somebody else's corpus becomes a file
this repository can score. Two things there are worth testing rather than
trusting:

* the validation carve never touches the official test split, and the same corpus
  and seed produce the same held-out examples on any machine - a split that drifts
  makes two published numbers incomparable while looking like two runs of one
  benchmark;
* the fetcher refuses an unreviewed licence or an unwritten transformation
  *before* it downloads anything, so a run that should not happen costs nothing.
"""

from __future__ import annotations

import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SCRIPT = os.path.join(ROOT, "scripts", "fetch_suite.py")


def _load():
    spec = importlib.util.spec_from_file_location("jevkit_fetch_suite", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def fetcher():
    return _load()


def _examples(count: int) -> list[dict]:
    return [{"id": f"e{index:05d}", "context": f"message {index}"} for index in range(count)]


def test_the_carve_is_deterministic_for_a_seed(fetcher):
    examples = _examples(400)
    first = fetcher.carve_validation(examples, 50, seed=42)
    second = fetcher.carve_validation(_examples(400), 50, seed=42)
    assert [example["id"] for example in first[1]] == [example["id"] for example in second[1]]
    assert first[2] == second[2]


def test_a_different_seed_holds_out_different_examples(fetcher):
    _, _, first = fetcher.carve_validation(_examples(400), 50, seed=42)
    _, _, second = fetcher.carve_validation(_examples(400), 50, seed=7)
    assert first != second


def test_the_carve_partitions_train_without_losing_or_duplicating_an_example(fetcher):
    examples = _examples(400)
    train, validation, indices = fetcher.carve_validation(examples, 50, seed=42)
    assert len(train) == 350
    assert len(validation) == 50
    assert len(set(indices)) == 50
    assert sorted(indices) == indices
    ids = {example["id"] for example in train} | {example["id"] for example in validation}
    assert ids == {example["id"] for example in examples}


def test_the_held_out_indices_reconstruct_the_validation_split(fetcher):
    examples = _examples(120)
    _, validation, indices = fetcher.carve_validation(examples, 20, seed=42)
    assert [examples[index]["id"] for index in indices] == [item["id"] for item in validation]


def test_validation_holds_out_the_examples_the_manifest_points_at(fetcher):
    """The manifest records indices, so they must address the same corpus."""

    examples = _examples(60)
    train, validation, indices = fetcher.carve_validation(examples, 10, seed=1)
    train_ids = {example["id"] for example in train}
    for index in indices:
        assert examples[index]["id"] not in train_ids
        assert examples[index] in validation


def test_carving_everything_is_refused(fetcher):
    with pytest.raises(fetcher.FetchError, match="no training examples"):
        fetcher.carve_validation(_examples(20), 20, seed=42)


def test_a_negative_carve_is_refused(fetcher):
    with pytest.raises(fetcher.FetchError, match="zero or more"):
        fetcher.carve_validation(_examples(20), -1, seed=42)


def test_an_untransformed_suite_is_refused_before_any_download(fetcher, tmp_path):
    """CLINC150 has a reviewed licence but no reviewed transformation.

    The refused call makes no network request: the transform check sits ahead of
    the revision check and the fetch loop.
    """

    with pytest.raises(fetcher.FetchError, match="no reviewed task transformation"):
        fetcher.fetch("clinc150", str(tmp_path), splits=("train",), limit=5, allow_restricted=False)


def test_an_unreviewed_suite_is_refused_before_any_download(fetcher, tmp_path):
    with pytest.raises(fetcher.FetchError, match="unreviewed licence"):
        fetcher.fetch("not_a_suite", str(tmp_path), splits=("train",), limit=5, allow_restricted=False)


def test_a_restricted_suite_needs_an_explicit_override(fetcher, tmp_path):
    """MNLI is four grants at once, so a plain fetch is a licence error."""

    with pytest.raises(fetcher.FetchError, match="allow-restricted"):
        fetcher.fetch("mnli", str(tmp_path), splits=("train",), limit=5, allow_restricted=False)
