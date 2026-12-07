"""Licence and revision review of the public benchmark suites (JEV-038, §6.1).

Every entry here is a **record of reading a licence**, not a guess about one. The
rule the registry follows is: a suite can only be marked verified when a named
person read the grant, pinned a revision and produced a reviewed transformation.
This module covers the first two. The third — a transformation with a leakage
check — does not exist yet, so nothing here makes a suite runnable.

Three findings from doing it are worth more than the table:

* **BANKING77 and CLINC150 are single-licence corpora.** One Creative Commons
  Attribution grant each, read in both the hub metadata and the upstream
  repository's LICENSE file. Attribution is the obligation.
* **BoolQ is share-alike.** CC BY-SA 3.0 means a derived suite carries the same
  licence; it cannot be relicensed as something more permissive just because it
  arrived inside this repository.
* **MNLI is not one corpus with one licence.** The hub declares four identifiers
  at once (cc-by-3.0, cc-by-sa-3.0, mit, other) and the dataset card explains
  why: most of the premise text is the Open Portion of the American National
  Corpus, the fiction section carries two different Creative Commons grants, and
  some of it is public domain in the United States only. A single SPDX string
  would be a false statement, so MNLI is marked restricted: usable locally under
  the operator's own agreement, not shippable from here.

That last one is the reason this review is worth doing before any code. The
temptation is to write `"license": "cc-by-4.0"` for all five and move on; the
first three would have been right and the fourth would have been a claim this
repository cannot support.
"""

from __future__ import annotations

from dataclasses import dataclass

PERMITTED = "permitted-with-attribution"
SHARE_ALIKE = "permitted-share-alike"
RESTRICTED = "restricted"
"""Verdicts, in the order they constrain what a caller may do.

``restricted`` does not mean "unusable": it means the terms differ per source
within one corpus, so no single grant can be quoted and redistribution from this
repository is not defensible without a per-source legal reading.
"""

REDISTRIBUTABLE = (PERMITTED, SHARE_ALIKE)

__all__ = [
    "PERMITTED",
    "REDISTRIBUTABLE",
    "RESTRICTED",
    "SHARE_ALIKE",
    "LicenceReview",
    "REVIEWS",
    "get_review",
    "review_summary",
]


@dataclass(frozen=True, slots=True)
class LicenceReview:
    """One suite's licence, as read on one date, with the evidence for it."""

    suite_id: str
    spdx: tuple[str, ...]
    """SPDX identifiers. More than one means the corpus is mixed, not that the
    reviewer was unsure: MNLI really is four licences at once."""

    source: str
    revision: str
    revision_kind: str
    reviewed_on: str
    reviewed_by: str
    redistribution: str
    evidence: tuple[str, ...]
    notes: str = ""

    def __post_init__(self) -> None:
        if self.redistribution not in (PERMITTED, SHARE_ALIKE, RESTRICTED):
            raise ValueError(f"unknown redistribution verdict {self.redistribution!r}")
        if len(self.revision) != 40:
            # A short revision is a display form; a pin that is not the full hash
            # is not a pin, because two commits can share a prefix.
            raise ValueError(f"{self.suite_id}: revision must be a full 40-character hash")
        if not self.evidence:
            # A verdict without a citation is an opinion.
            raise ValueError(f"{self.suite_id}: a review needs at least one evidence URL")
        if self.redistribution == RESTRICTED and len(self.spdx) == 1:
            raise ValueError(
                f"{self.suite_id}: a single-licence corpus should not be restricted; "
                "either the licence was misread or the verdict is wrong"
            )
        if self.redistribution == SHARE_ALIKE and "sa" not in " ".join(self.spdx).lower():
            raise ValueError(
                f"{self.suite_id}: share-alike verdict but no share-alike identifier in {self.spdx}"
            )

    @property
    def redistributable(self) -> bool:
        return self.redistribution in REDISTRIBUTABLE

    def to_dict(self) -> dict[str, object]:
        return {
            "suite_id": self.suite_id,
            "spdx": list(self.spdx),
            "source": self.source,
            "revision": self.revision,
            "revision_kind": self.revision_kind,
            "reviewed_on": self.reviewed_on,
            "reviewed_by": self.reviewed_by,
            "redistribution": self.redistribution,
            "redistributable": self.redistributable,
            "evidence": list(self.evidence),
            "notes": self.notes,
        }


_REVIEWS: tuple[LicenceReview, ...] = (
    LicenceReview(
        suite_id="banking77",
        spdx=("CC-BY-4.0",),
        source="PolyAI/banking77 (Hugging Face), cross-checked against the upstream LICENSE",
        revision="1846984189f2bc0ac51c6fc3a600fa9e1714e0c6",
        revision_kind="huggingface-commit",
        reviewed_on="2026-12-04",
        reviewed_by="Supreet Sethi",
        redistribution=PERMITTED,
        evidence=(
            "https://huggingface.co/api/datasets/PolyAI/banking77",
            "https://github.com/PolyAI-LDN/task-specific-datasets/blob/master/LICENSE",
        ),
        notes=(
            "Both the hub metadata (license: cc-by-4.0) and the upstream repository's LICENSE "
            "file name Creative Commons Attribution 4.0. Attribution is the obligation; the "
            "corpus is 13,083 short customer-service queries over 77 intents, professionally "
            "annotated, and contains no personal data by construction."
        ),
    ),
    LicenceReview(
        suite_id="clinc150",
        spdx=("CC-BY-3.0",),
        source="clinc/clinc_oos (Hugging Face), cross-checked against the upstream LICENSE text",
        revision="155b9c710419136e17307b80d0a13e68cd46b4ec",
        revision_kind="huggingface-commit",
        reviewed_on="2026-12-04",
        reviewed_by="Supreet Sethi",
        redistribution=PERMITTED,
        evidence=(
            "https://huggingface.co/api/datasets/clinc/clinc_oos",
            "https://github.com/clinc/oos-eval/blob/master/LICENSE",
        ),
        notes=(
            "The hub declares cc-by-3.0; the dataset card's Licensing Information section is "
            "empty, so the grant was read in the upstream LICENSE file instead, which is the "
            "verbatim Creative Commons Attribution 3.0 Unported text. GitHub's licence detector "
            "answers NOASSERTION because the file is not in its template set - the text is the "
            "licence, the detector is a convenience."
        ),
    ),
    LicenceReview(
        suite_id="boolq",
        spdx=("CC-BY-SA-3.0",),
        source="google/boolq (Hugging Face) dataset card",
        revision="35b264d03638db9f4ce671b711558bf7ff0f80d5",
        revision_kind="huggingface-commit",
        reviewed_on="2026-12-04",
        reviewed_by="Supreet Sethi",
        redistribution=SHARE_ALIKE,
        evidence=(
            "https://huggingface.co/api/datasets/google/boolq",
            "https://huggingface.co/datasets/google/boolq/raw/main/README.md",
        ),
        notes=(
            "The card states it directly: 'BoolQ is released under the Creative Commons "
            "Share-Alike 3.0 license'. Passages come from Wikipedia, which is itself CC BY-SA, "
            "so share-alike is coherent rather than incidental. A derived suite is CC BY-SA 3.0 "
            "and cannot be relicensed; this repository therefore ships none of it."
        ),
    ),
    LicenceReview(
        suite_id="mnli",
        spdx=("CC-BY-3.0", "CC-BY-SA-3.0", "MIT", "LicenseRef-OANC"),
        source="nyu-mll/multi_nli (Hugging Face) dataset card, Licensing Information",
        revision="da70db2af9d09693783c3320c4249840212ee221",
        revision_kind="huggingface-commit",
        reviewed_on="2026-12-04",
        reviewed_by="Supreet Sethi",
        redistribution=RESTRICTED,
        evidence=(
            "https://huggingface.co/api/datasets/nyu-mll/multi_nli",
            "https://huggingface.co/datasets/nyu-mll/multi_nli/raw/main/README.md",
            "https://www.nyu.edu/projects/bowman/multinli/",
        ),
        notes=(
            "Four identifiers are declared at once because the premise text has four sources: "
            "the majority is the Open Portion of the American National Corpus; Seven Swords is "
            "CC BY-SA 3.0 Unported; Living History and Password Incorrect are CC BY 3.0 Unported "
            "by explicit permission of the author; the remaining fiction is public domain in the "
            "United States but may be licensed differently elsewhere. 'Public domain in the US' "
            "is a jurisdictional statement, not a global grant. Local evaluation under the "
            "operator's own agreement is fine; nothing from MNLI is redistributed from here."
        ),
    ),
    LicenceReview(
        suite_id="contractnli",
        spdx=("CC-BY-4.0",),
        source="stanfordnlp/contract-nli project site and repository LICENSE",
        revision="eced6528dd3c1d14d73f9a87df8f7bdbc03126f9",
        revision_kind="git-commit",
        reviewed_on="2026-12-04",
        reviewed_by="Supreet Sethi",
        redistribution=PERMITTED,
        evidence=(
            "https://stanfordnlp.github.io/contract-nli/",
            "https://github.com/stanfordnlp/contract-nli/blob/gh-pages/LICENSE",
        ),
        notes=(
            "The project page says 'Our dataset is released under CC BY 4.0' and the repository "
            "carries the licence text. It is not the canonical source on the model hub - there is "
            "no stanfordnlp/contract_nli dataset there, only third-party mirrors whose provenance "
            "would have to be traced - so the pin is the git commit of the project repository "
            "rather than a hub revision. 607 non-disclosure agreements, 17 hypotheses; the "
            "documents are public filings, but a licence covers the annotations and the curated "
            "compilation, which is what a suite uses."
        ),
    ),
)

REVIEWS: dict[str, LicenceReview] = {review.suite_id: review for review in _REVIEWS}


def get_review(suite_id: str) -> LicenceReview | None:
    return REVIEWS.get(suite_id)


def review_summary() -> dict[str, int]:
    """Counts for the status page, so a claim there can be checked here."""

    return {
        "reviewed": len(REVIEWS),
        "redistributable": sum(1 for review in REVIEWS.values() if review.redistributable),
        "restricted": sum(1 for review in REVIEWS.values() if not review.redistributable),
    }
