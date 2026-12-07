"""The licence review of the public suites (JEV-038, SPECS.md §6.1).

These tests defend two things: that a review record cannot be empty or
self-contradictory, and that the registry's blocker text is derived from the
review instead of restated beside it. The second is the one that matters over
time - a hand-written blocker drifts from the review the moment either changes.
"""

from __future__ import annotations

import json
import re

import pytest

from jevkit_bench.cli import main
from jevkit_bench.datasets.licences import (
    PERMITTED,
    RESTRICTED,
    REVIEWS,
    SHARE_ALIKE,
    LicenceReview,
    get_review,
    review_summary,
)
from jevkit_bench.datasets.registry import all_suites, get_suite, require_available

# SPDX identifiers and refs this repository is willing to name. Adding one is a
# deliberate act, which is the point: a typo'd licence id is worse than none
# because it looks verified.
KNOWN_LICENCES = {
    "CC-BY-3.0",
    "CC-BY-4.0",
    "CC-BY-SA-3.0",
    "MIT",
    "Apache-2.0",
    "LicenseRef-OANC",
}

P0_PUBLIC = ("banking77", "clinc150", "mnli", "boolq", "contractnli")


def _review(**overrides) -> LicenceReview:
    fields = {
        "suite_id": "example",
        "spdx": ("CC-BY-4.0",),
        "source": "somewhere",
        "revision": "a" * 40,
        "revision_kind": "huggingface-commit",
        "reviewed_on": "2026-12-04",
        "reviewed_by": "someone",
        "redistribution": PERMITTED,
        "evidence": ("https://example.invalid/card",),
    }
    fields.update(overrides)
    return LicenceReview(**fields)  # type: ignore[arg-type]


# -- coverage and shape -------------------------------------------------------
def test_every_p0_public_suite_has_a_review() -> None:
    missing = [suite_id for suite_id in P0_PUBLIC if get_review(suite_id) is None]
    assert missing == [], f"unreviewed P0 suites: {missing}"


def test_every_review_names_a_known_licence() -> None:
    for review in REVIEWS.values():
        unknown = [item for item in review.spdx if item not in KNOWN_LICENCES]
        assert unknown == [], f"{review.suite_id}: unvetted licence id(s) {unknown}"


def test_every_review_pins_a_full_revision_and_cites_evidence() -> None:
    for review in REVIEWS.values():
        assert re.fullmatch(r"[0-9a-f]{40}", review.revision), review.suite_id
        assert review.evidence and all(url.startswith("https://") for url in review.evidence)
        assert review.reviewed_by and review.reviewed_on


def test_the_summary_matches_the_records() -> None:
    summary = review_summary()
    assert summary["reviewed"] == len(REVIEWS)
    assert summary["redistributable"] + summary["restricted"] == summary["reviewed"]
    assert summary["restricted"] == sum(1 for item in REVIEWS.values() if not item.redistributable)


# -- the verdicts that were reached -------------------------------------------
def test_a_single_creative_commons_corpus_is_redistributable_with_attribution() -> None:
    banking = REVIEWS["banking77"]
    assert banking.spdx == ("CC-BY-4.0",)
    assert banking.redistribution == PERMITTED


def test_a_share_alike_corpus_is_not_relicensed() -> None:
    boolq = REVIEWS["boolq"]
    assert boolq.redistribution == SHARE_ALIKE
    assert "CC-BY-SA-3.0" in boolq.spdx


def test_mnli_is_restricted_because_it_is_four_licences_at_once() -> None:
    mnli = REVIEWS["mnli"]
    assert mnli.redistribution == RESTRICTED
    assert len(mnli.spdx) == 4
    assert "LicenseRef-OANC" in mnli.spdx
    assert "public domain" in mnli.notes.lower()


def test_contractnli_is_pinned_to_the_project_repository_not_a_mirror() -> None:
    contract = REVIEWS["contractnli"]
    assert contract.revision_kind == "git-commit"
    assert "mirror" in contract.notes.lower()


# -- records that would be lies ----------------------------------------------
def test_a_restricted_verdict_on_one_licence_is_rejected() -> None:
    with pytest.raises(ValueError, match="single-licence corpus"):
        _review(redistribution=RESTRICTED)


def test_a_share_alike_verdict_needs_a_share_alike_licence() -> None:
    with pytest.raises(ValueError, match="share-alike"):
        _review(redistribution=SHARE_ALIKE)


def test_a_truncated_revision_is_not_a_pin() -> None:
    with pytest.raises(ValueError, match="40-character"):
        _review(revision="deadbeef")


def test_a_review_without_evidence_is_an_opinion() -> None:
    with pytest.raises(ValueError, match="evidence"):
        _review(evidence=())


def test_an_unknown_verdict_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown redistribution verdict"):
        _review(redistribution="probably-fine")


# -- the registry reads the review, it does not repeat it ---------------------
def test_no_suite_is_available_even_though_the_licences_are_reviewed() -> None:
    assert all(not suite.verified for suite in all_suites())
    assert all(not suite.available for suite in all_suites())


def test_a_reviewed_suite_names_its_licence_and_the_missing_transformation() -> None:
    blocker = get_suite("banking77").blocker
    assert "CC-BY-4.0" in blocker
    assert "2026-12-04" in blocker
    assert "transformation" in blocker


def test_a_restricted_suite_says_so_instead_of_quoting_one_licence() -> None:
    blocker = get_suite("mnli").blocker
    assert "no single grant can be quoted" in blocker
    assert "local evaluation only" in blocker


def test_an_unreviewed_public_suite_still_names_the_whole_list() -> None:
    blocker = get_suite("goemotions").blocker
    assert "licence review" in blocker


def test_an_internal_suite_is_blocked_on_authoring_not_on_a_licence() -> None:
    suite = get_suite("jevkit_enterprise")
    assert suite.licence is None
    assert "have not been authored" in suite.blocker
    assert "licence" not in suite.blocker.lower()


def test_refusing_to_run_a_suite_quotes_the_computed_blocker() -> None:
    with pytest.raises(Exception, match="CC-BY-4.0"):
        require_available("banking77")


# -- the command --------------------------------------------------------------
def test_suites_prints_the_licence_and_revision(capsys) -> None:
    assert main(["suites"]) == 0
    out = capsys.readouterr().out
    assert "CC-BY-4.0" in out
    assert "1846984189f2" in out
    assert "| internal |" in out


def test_suites_json_carries_the_review(capsys) -> None:
    assert main(["suites", "--json"]) == 0
    payload = {item["suite_id"]: item for item in json.loads(capsys.readouterr().out)}
    banking = payload["banking77"]
    assert banking["licence"]["spdx"] == ["CC-BY-4.0"]
    assert banking["licence"]["revision"] == REVIEWS["banking77"].revision
    assert banking["verified"] is False
    assert "transformation" in banking["blocker"]
    assert payload["mnli"]["licence"]["redistributable"] is False
    assert payload["jevkit_decision"]["internal"] is True
