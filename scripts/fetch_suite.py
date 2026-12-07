#!/usr/bin/env python3
"""Fetch a pinned benchmark suite and write it in the documented local format.

A suite only becomes runnable when three things exist: a licence review, a pinned
revision and a reviewed transformation. This script is the third one for the
suites it supports, and it refuses to do anything for a suite it has no
transformation for - an unreviewed transformation is how a benchmark starts
measuring the transformation instead of the model.

Two rules it enforces rather than documents:

* **The revision check is not advisory.** The hub's current commit must equal the
  pinned commit in the review register. If upstream moved, the fetch stops: a
  number produced on a different copy of the corpus is a number nobody can
  reproduce, and quietly accepting the new revision is how a benchmark rots.
* **A restricted suite needs saying so.** MNLI's grants differ per source, so it is
  fetched only with ``--allow-restricted``, and the manifest it writes says exactly
  what was agreed and what was not.

Usage::

    python3 scripts/fetch_suite.py --suite banking77 --out data/banking77
    python3 scripts/fetch_suite.py --suite banking77 --out data/banking77 --max-rows 200

The directory it writes holds ``train.jsonl``, ``test.jsonl``, ``manifest.json``
and ``NOTICE.txt``. Pass ``test.jsonl`` to ``jevkit-bench run --data``; the report
then carries the licence because the manifest sits beside the data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "packages", "jevkit-contracts", "src"))
sys.path.insert(0, os.path.join(ROOT, "packages", "jevkit-bench", "src"))

from jevkit_bench.datasets.licences import REVIEWS, get_review  # noqa: E402
from jevkit_bench.datasets.registry import get_suite  # noqa: E402

HUB = "https://huggingface.co"
ROWS = "https://datasets-server.huggingface.co/rows"
PAGE = 100
TIMEOUT = 60


class FetchError(RuntimeError):
    """The suite cannot be fetched, and the message says why."""


def _get_json(url: str, *, attempts: int = 6) -> dict:
    """GET a JSON document, backing off when the free rows endpoint rate-limits.

    The rows API answers 429 for a paginated walk of a 10k-row split, which is not
    an error condition so much as an invitation to slow down. Retrying with a
    doubling delay turns a half-finished local copy into a finished one; giving up
    on the first 429 turns it into a bug report.
    """

    request = urllib.request.Request(url, headers={"User-Agent": "jevkit-bench-fetch/1"})
    delay = 2.0
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code in {429, 503} and attempt < attempts:
                print(f"  {exc.code} from the rows endpoint; waiting {delay:.0f}s", file=sys.stderr)
                time.sleep(delay)
                delay *= 2
                continue
            raise FetchError(f"{url} answered HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            if attempt < attempts:
                time.sleep(delay)
                delay *= 2
                continue
            raise FetchError(f"{url} is unreachable: {exc.reason}") from exc
    raise FetchError(f"{url}: gave up after {attempts} attempts")


def check_revision(suite_id: str) -> dict:
    """The hub's current commit must be the pinned one."""

    review = get_review(suite_id)
    if review is None:
        raise FetchError(
            f"{suite_id}: no licence review is recorded, so there is nothing to pin the fetch to. "
            "Review the licence first (docs/licences.md)"
        )
    suite = get_suite(suite_id)
    if review.revision_kind == "huggingface-commit":
        info = _get_json(f"{HUB}/api/datasets/{suite.source}")
        live = str(info.get("sha") or "")
        if live != review.revision:
            raise FetchError(
                f"{suite.source}: the hub serves {live or 'an unknown revision'} but "
                f"{review.revision} is the reviewed one. Re-review the licence and the data "
                "before fetching; a suite that silently follows upstream is not a benchmark"
            )
    return {"revision": review.revision, "kind": review.revision_kind}


def _parquet_files(source: str, revision: str, split: str) -> list[str]:
    listing = _get_json(f"{HUB}/api/datasets/{source}/tree/{revision}?recursive=true")
    paths = [
        item["path"]
        for item in listing
        if item.get("type") == "file"
        and item["path"].endswith(".parquet")
        and item["path"].startswith(f"data/{split}")
    ]
    if not paths:
        raise FetchError(
            f"{source}@{revision[:12]}: no parquet shards under data/{split}. The suite layout "
            "changed upstream; the transformation has to be re-reviewed against it"
        )
    return sorted(paths)


def fetch_split_parquet(source: str, revision: str, split: str, *, limit: int | None = None) -> tuple[list[dict], list[str]]:
    """Download the pinned shards and read them.

    Preferred over the rows API because it is one request per shard at an
    explicit revision: the bytes are the pinned artefact, not whatever the
    server's cache happens to hold, and a 10k-row walk does not trip a rate limit.
    """

    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - operator environment
        raise FetchError(
            "reading parquet needs pyarrow: python3 -m pip install pyarrow "
            "(or use --source rows to page through the dataset server instead)"
        ) from exc

    rows: list[dict] = []
    names: list[str] = []
    for path in _parquet_files(source, revision, split):
        url = f"{HUB}/datasets/{source}/resolve/{revision}/{path}"
        handle = tempfile.NamedTemporaryFile(suffix=".parquet", delete=False)
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT) as response:
                shutil.copyfileobj(response, handle)
            handle.close()
            table = pq.read_table(handle.name)
            if not names:
                names = _label_names(table.schema)
            rows.extend(table.to_pylist())
        finally:
            if not handle.closed:
                handle.close()
            os.unlink(handle.name)
        if limit is not None and len(rows) >= limit:
            rows = rows[:limit]
            break
    return rows, names


def _label_names(schema: object) -> list[str]:
    """The class-label vocabulary, from the arrow schema's HF metadata.

    Reading it from the schema rather than from the dataset card means the names
    and the rows are pinned by the same commit.
    """

    metadata = getattr(schema, "metadata", None) or {}
    raw = metadata.get(b"huggingface")
    if not raw:
        return []
    payload = json.loads(raw.decode("utf-8"))
    # The hub writes {"info": {"features": {...}}}; older builds wrote the feature
    # list at the top level, so both shapes are read rather than one being assumed.
    features = (payload.get("info") or {}).get("features") or payload.get("features") or {}
    entries = features.values() if isinstance(features, dict) else features
    for feature in entries:
        if not isinstance(feature, dict):
            continue
        kind = feature.get("type") or {}
        names = feature.get("names") or (kind.get("names") if isinstance(kind, dict) else None)
        if names:
            return list(names)
    return []


def fetch_rows(source: str, split: str, *, limit: int | None = None) -> tuple[list[dict], list[str]]:
    """Page through the dataset rows API and return (rows, feature names).

    The fallback path when parquet is unavailable. It has no revision parameter,
    so ``check_revision`` runs first and refuses if upstream moved.
    """

    rows: list[dict] = []
    names: list[str] = []
    offset = 0
    total = None
    while True:
        url = f"{ROWS}?dataset={source}&config=default&split={split}&offset={offset}&length={PAGE}"
        payload = _get_json(url)
        if total is None:
            total = int(payload.get("num_rows_total") or 0)
            label_feature = payload["features"][1]
            names = list((label_feature.get("type") or {}).get("names") or [])
            if not names:
                raise FetchError(
                    f"{source}:{split}: the label column is not a class label, so no candidate "
                    "set can be derived from it"
                )
        batch = [item["row"] for item in payload.get("rows") or []]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if limit is not None and len(rows) >= limit:
            rows = rows[:limit]
            break
        if offset >= total:
            break
        time.sleep(0.2)  # be a good citizen on a free endpoint
    return rows, names


# -- transformations ----------------------------------------------------------
def banking77(rows: list[dict], labels: list[str], split: str) -> list[dict]:
    """Closed-label intent classification over the full 77-label candidate set.

    Every example offers all 77 candidates, not a sampled subset, because a
    benchmark that samples candidates publishes a different task on every run.
    The question is constant by design: the task is "which intent", and varying it
    per example would make the scores incomparable between examples.
    """

    question = "Which banking intent does this customer message describe?"
    return [
        {
            "id": f"banking77_{split}_{index:05d}",
            "question": question,
            "context": str(row["text"]),
            "labels": [labels[int(row["label"])]],
            "choices": list(labels),
            "metadata": {"source": "banking77", "split": split},
        }
        for index, row in enumerate(rows)
    ]


TRANSFORMS = {"banking77": banking77}
"""Suite id -> transformation. A suite without an entry cannot be fetched.

CLINC150, BoolQ, ContractNLI and MNLI are still pending: each needs its own
reviewed transformation (out-of-scope abstention, yes/no with a passage, three-way
entailment grouped per contract, and three-way entailment with the licence caveat
attached). Writing one is a small change here, and it lands with tests rather than
as an unreviewed script.
"""


def carve_validation(
    examples: list[dict], count: int, *, seed: int = 42
) -> tuple[list[dict], list[dict], list[int]]:
    """Split the train examples into (train, validation, held-out indices).

    The official test split is the only thing that makes a published number
    comparable, so a validation carve comes out of train and nowhere else. The
    sample is drawn from indices with a fixed seed, so the same corpus and the same
    seed produce the same split on any machine - and the indices are returned, so
    the manifest can record exactly which examples were held out instead of asking
    a reader to trust "seed 42".
    """

    if count < 0:
        raise FetchError("--validation must be zero or more examples")
    if count >= len(examples):
        raise FetchError(
            f"--validation {count} would leave no training examples out of {len(examples)}"
        )
    chosen = sorted(random.Random(seed).sample(range(len(examples)), count))
    held = set(chosen)
    validation = [examples[index] for index in chosen]
    train = [example for index, example in enumerate(examples) if index not in held]
    return train, validation, chosen


def write_split(directory: str, split: str, examples: list[dict]) -> dict:
    path = os.path.join(directory, f"{split}.jsonl")
    with open(path, "w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, sort_keys=True) + "\n")
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return {
        "path": os.path.basename(path),
        "examples": len(examples),
        "sha256": digest.hexdigest(),
        "bytes": os.path.getsize(path),
    }


ATTRIBUTION = {
    "banking77": (
        "BANKING77 (Casanueva et al., 2020) is distributed by PolyAI under the Creative "
        "Commons Attribution 4.0 International licence (CC BY 4.0). This file contains "
        "examples derived from it; keep this notice with any copy."
    ),
}


def notice_for(suite_id: str) -> str:
    review = REVIEWS[suite_id]
    body = ATTRIBUTION.get(suite_id, f"{get_suite(suite_id).display_name} is used under {', '.join(review.spdx)}.")
    lines = [body, "", f"Source: {review.source}", f"Revision: {review.revision}"]
    if review.evidence:
        lines.append("Evidence: " + ", ".join(review.evidence))
    if review.redistribution == "restricted":
        lines.append(
            "This corpus carries per-source terms; it is for local evaluation only and must "
            "not be redistributed from a Jevkit artefact."
        )
    elif review.redistribution == "permitted-share-alike":
        lines.append(
            "Share-alike: a derived suite keeps this licence and cannot be relicensed."
        )
    return "\n".join(lines) + "\n"


def fetch(
    suite_id: str,
    out: str,
    *,
    splits: tuple[str, ...],
    limit: int | None,
    allow_restricted: bool,
    mode: str = "parquet",
    validation: int | None = None,
    seed: int = 42,
) -> dict:
    review = get_review(suite_id)
    if review is None:
        raise FetchError(f"{suite_id}: unreviewed licence; see docs/licences.md")
    if review.redistribution == "restricted" and not allow_restricted:
        raise FetchError(
            f"{suite_id}: the licence review marked this suite restricted "
            f"({', '.join(review.spdx)} with per-source terms). Pass --allow-restricted if you "
            "have your own agreement for local use; the manifest will record the override"
        )
    transform = TRANSFORMS.get(suite_id)
    if transform is None:
        raise FetchError(
            f"{suite_id}: no reviewed task transformation exists yet, so there is nothing to "
            f"fetch. Supported today: {', '.join(sorted(TRANSFORMS))}"
        )

    suite = get_suite(suite_id)
    pin = check_revision(suite_id)
    os.makedirs(out, exist_ok=True)
    written: dict[str, dict] = {}
    label_names: list[str] = []
    transformed: dict[str, list[dict]] = {}
    for split in splits:
        if mode == "parquet":
            rows, names = fetch_split_parquet(suite.source, pin["revision"], split, limit=limit)
        else:
            rows, names = fetch_rows(suite.source, split, limit=limit)
        if not rows:
            raise FetchError(f"{suite.source}:{split} returned no rows")
        label_names = names
        transformed[split] = transform(rows, names, split)

    held_out: list[int] = []
    if validation:
        if "train" not in transformed:
            raise FetchError(
                "--validation carves examples out of the train split, which was not fetched"
            )
        transformed["train"], transformed["validation"], held_out = carve_validation(
            transformed["train"], validation, seed=seed
        )

    for split, examples in transformed.items():
        written[split] = write_split(out, split, examples)
        print(f"{split}: {written[split]['examples']} examples -> {written[split]['path']}")

    manifest = {
        "format": "jevkit-suite/1",
        "suite_id": suite_id,
        "display_name": suite.display_name,
        "source": suite.source,
        "revision": pin["revision"],
        "revision_kind": pin["kind"],
        "licence": review.to_dict(),
        "transformation": suite.transformation or "closed-label decision over candidate names",
        "fetched_on": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fetched_by": "scripts/fetch_suite.py",
        "splits": written,
        "candidates": len(label_names),
        "validation": (
            {
                "examples": len(transformed["validation"]),
                "carved_from": "train",
                "seed": seed,
                "held_out_indices": held_out,
            }
            if validation
            else None
        ),
        "restricted_override": bool(review.redistribution == "restricted" and allow_restricted),
        "note": (
            "Local copy for evaluation. This directory is not distributed with Jevkit: the "
            "licence review decides whether a copy may be redistributed, and for a restricted "
            "corpus the answer is no."
        ),
    }
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with open(os.path.join(out, "NOTICE.txt"), "w", encoding="utf-8") as handle:
        handle.write(notice_for(suite_id))
    print("")
    print(notice_for(suite_id))
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", required=True, help=f"one of: {', '.join(sorted(TRANSFORMS))}")
    parser.add_argument("--out", required=True, help="directory to write the local copy into")
    parser.add_argument("--splits", default="train,test")
    parser.add_argument("--max-rows", type=int, default=None, help="cap rows per split (smoke runs)")
    parser.add_argument(
        "--validation",
        type=int,
        default=None,
        metavar="N",
        help="carve N validation examples out of the train split (official test stays untouched)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="seed for the validation carve (recorded in the manifest)"
    )
    parser.add_argument(
        "--source",
        default="parquet",
        choices=("parquet", "rows"),
        help="parquet downloads the pinned shards (needs pyarrow); rows pages the dataset server",
    )
    parser.add_argument(
        "--allow-restricted",
        action="store_true",
        help="fetch a suite the licence review marked restricted (records the override)",
    )
    args = parser.parse_args(argv)
    try:
        fetch(
            args.suite,
            args.out,
            splits=tuple(item.strip() for item in args.splits.split(",") if item.strip()),
            limit=args.max_rows,
            allow_restricted=args.allow_restricted,
            mode=args.source,
            validation=args.validation,
            seed=args.seed,
        )
    except FetchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
