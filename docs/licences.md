# Licence review of the public suites (2026-12-04)

Five P0 suites, one reviewer, one date, and the grant read in the places the grant
actually lives: the hub's dataset metadata, the dataset card's Licensing section,
and the upstream repository's `LICENSE` file. The machine-readable register is
`packages/jevkit-bench/src/jevkit_bench/datasets/licences.py`; `jevkit-bench
suites` prints it.

**This is a reading of published terms, not legal advice.** Where the terms differ
inside one corpus, the verdict below says so instead of picking the friendliest
one.

| Suite | Licence | Pinned revision | Redistribution | Verdict |
| ----- | ------- | -------------- | -------------- | ------- |
| BANKING77 | CC-BY-4.0 | `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6` | allowed with attribution | clean |
| CLINC150 | CC-BY-3.0 | `155b9c710419136e17307b80d0a13e68cd46b4ec` | allowed with attribution | clean |
| BoolQ | CC-BY-SA-3.0 | `35b264d03638db9f4ce671b711558bf7ff0f80d5` | allowed, share-alike | derived suite keeps CC BY-SA 3.0 |
| ContractNLI | CC-BY-4.0 | `eced6528dd3c1d14d73f9a87df8f7bdbc03126f9` (git) | allowed with attribution | pinned to the project repo, not a mirror |
| MNLI | CC-BY-3.0 + CC-BY-SA-3.0 + MIT + OANC | `da70db2af9d09693783c3320c4249840212ee221` | **not from here** | four grants at once; local evaluation only |

## What was read, and where

**BANKING77.** The hub metadata declares `license: cc-by-4.0` and the upstream
repository (`PolyAI-LDN/task-specific-datasets`) carries the Creative Commons
Attribution 4.0 text as its `LICENSE`. Two independent statements, no conflict.

**CLINC150.** The hub declares `cc-by-3.0`, but the dataset card's *Licensing
Information* section is empty — it says "[More Information Needed]". The grant was
therefore read in `clinc/oos-eval`'s `LICENSE`, which is the verbatim Creative
Commons Attribution 3.0 Unported text. GitHub's licence detector reports
`NOASSERTION` for that file because it is not in the detector's template set; that
is a property of the detector, not of the licence.

**BoolQ.** The card states it in one sentence: "BoolQ is released under the
Creative Commons Share-Alike 3.0 license". The passages come from Wikipedia, which
is itself CC BY-SA, so share-alike is coherent rather than incidental. A derived
suite is CC BY-SA 3.0 and cannot be relicensed.

**ContractNLI.** There is no canonical `stanfordnlp/contract_nli` on the hub —
only third-party mirrors whose provenance would have to be traced. The project
site says "Our dataset is released under CC BY 4.0" and the repository carries the
licence text, so the pin is the git commit rather than a hub revision. This is a
weaker pin than a hub commit in one respect (no dataset-card metadata to diff) and
a stronger one in another (it is the authors' own repository).

**MNLI — the one that does not fit a table cell.** The hub declares four
identifiers at once, and the card explains why: the majority of the premise text
is the Open Portion of the American National Corpus; *Seven Swords* is CC BY-SA
3.0 Unported; *Living History* and *Password Incorrect* are CC BY 3.0 Unported by
explicit permission of the author; the remaining fiction is public domain **in the
United States** but may be licensed differently elsewhere. "Public domain in the
US" is a jurisdictional statement, not a global grant, and a single SPDX string
for the corpus would be false. Local evaluation under the operator's own agreement
is fine; nothing from MNLI is redistributed from this repository.

## What the review changes, and what it does not

Changes: `jevkit-bench suites` now prints each suite's licence and pinned
revision, and each suite's blocker names the one thing still missing — a reviewed
task transformation — instead of the previous list of three. The task definition
`benchmarks/public/p0-suites.json` no longer asks for a licence review; it asks
for transformations and leakage-safe splits.

Does not change: **no suite is runnable**, because a suite becomes verified only
when licence, revision *and* transformation have all been reviewed. Writing the
transformations is JEV-038 work:

* BANKING77 → closed-label intent classification, candidate set = the 77 labels;
* CLINC150 → the 150 in-scope intents plus out-of-scope examples as abstention
  targets, not as a 151st class;
* BoolQ → binary yes/no with the passage as `state`;
* ContractNLI → three-way entailment over 17 hypotheses, per-contract grouping to
  keep evidence spans inside one split;
* MNLI → three-way entailment, with the licence caveat above attached to every
  report that uses it.

Each transformation needs a near-duplicate and leakage check before its suite can
be called verified — a suite whose test split shares passages with its training
split measures memorisation, and `jevkit data split` already refuses that shape.

## What is not reviewed

* **The P1 and P2 suites** (GoEmotions, MASSIVE, BFCL, LongBench, RULER, GSM8K,
  HarmBench) are unreviewed, and `jevkit-bench suites` says so.
* **The internal suites** (`jevkit_*`) have no third-party grant because their
  data does not exist yet; their blocker says authoring, not licensing.
* **Redistribution mechanics**, such as how an attribution notice would appear in
  a derived suite's manifest, are not designed yet. Until they are, this
  repository ships no third-party examples at all — which is also why the
  fixtures for a benchmark run are built locally by the operator.
