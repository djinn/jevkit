"""``jevkit data import|inspect|split`` (SPECS.md §20.3).

The dataset tooling - readers, leakage-safe splitting and manifest construction -
lives in Jevkit Bench (§40 puts ``datasets/`` there). Kit's runtime must not depend
on Bench, so these commands import it lazily and say exactly what to install if
it is missing. Duplicating the splitter inside Kit would mean two implementations
of the one component whose correctness decides whether a benchmark result is
believable.

Import is deliberately boring: read, dedupe identical normalised text, sort by
id, write canonical JSONL, record the source hash. Nothing is inferred about the
data and nothing is silently dropped except exact paraphrase duplicates, which
are counted and reported.
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from typing import Any

from jevkit_contracts.manifest import sha256_file

from .paths import SPLIT_NAMES, ProjectPaths

__all__ = [
    "ReviewCommandError",
    "import_data",
    "inspect_data",
    "load_splits",
    "recommend_labels",
    "require_bench",
    "split_data",
]

BENCH_HINT = (
    "jevkit data commands use the Jevkit Bench dataset tooling, which is a separate distribution. "
    "Install it with 'pip install jevkit-bench' (or 'pip install jevkit[bench]' from the suite) "
    "and re-run."
)


class DatasetCommandError(RuntimeError):
    """A data command cannot proceed; the message says what to do instead."""


def require_bench() -> Any:
    try:
        import jevkit_bench.datasets.io as io  # noqa: PLC0415 - optional dependency
        import jevkit_bench.datasets.manifest as manifest  # noqa: PLC0415
        import jevkit_bench.datasets.split as split  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - present in the suite checkout
        raise DatasetCommandError(BENCH_HINT) from exc
    return io, split, manifest


def load_splits(paths: ProjectPaths, names: tuple[str, ...] = SPLIT_NAMES) -> dict[str, list[Any]]:
    io, _, _ = require_bench()
    splits: dict[str, list[Any]] = {}
    for name in names:
        path = paths.split(name)
        if not os.path.exists(path):
            raise DatasetCommandError(
                f"no {name} split at {path}; run 'jevkit data split' first"
            )
        splits[name] = io.read_jsonl(path)
    return splits


def import_data(
    paths: ProjectPaths,
    source: str,
    *,
    fmt: str | None = None,
) -> dict[str, Any]:
    io, _, _ = require_bench()
    if not os.path.exists(source):
        raise DatasetCommandError(f"no such file: {source}")
    if os.path.isdir(source):
        raise DatasetCommandError(
            f"{source} is a directory; import one file at a time so the source hash means something"
        )

    loaded = io.load_examples(source, fmt=fmt)
    deduped = io.dedupe(loaded)
    paths.ensure()
    digest = io.write_jsonl(paths.examples, deduped)

    labels: dict[str, int] = {}
    for example in deduped:
        for label in example.labels:
            labels[label] = labels.get(label, 0) + 1

    report = {
        "source": os.path.abspath(source),
        "source_sha256": sha256_file(source),
        "format": fmt or os.path.splitext(source)[1].lstrip(".").lower(),
        "imported_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "examples_loaded": len(loaded),
        "examples_kept": len(deduped),
        "duplicates_removed": len(loaded) - len(deduped),
        "labels": dict(sorted(labels.items())),
        "examples_sha256": digest,
    }
    with open(paths.import_report, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return report


def inspect_data(paths: ProjectPaths, *, threshold: float = 0.85) -> dict[str, Any]:
    io, _, manifest = require_bench()
    if not os.path.exists(paths.examples):
        raise DatasetCommandError(
            f"no imported data at {paths.examples}; run 'jevkit data import <file>' first"
        )
    examples = io.read_jsonl(paths.examples)
    labels = dict(sorted(manifest.label_distribution(examples).items()))
    conflicts = manifest.conflicting_examples(examples)
    duplicates = manifest.near_duplicate_pairs(examples, threshold=threshold)

    split_status: dict[str, Any] = {}
    for name in SPLIT_NAMES:
        path = paths.split(name)
        if os.path.exists(path):
            members = io.read_jsonl(path)
            split_status[name] = {"count": len(members), "sha256": sha256_file(path)}

    report: dict[str, Any] = {
        "path": paths.examples,
        "sha256": sha256_file(paths.examples),
        "examples": len(examples),
        "labels": labels,
        "label_imbalance_ratio": manifest.label_imbalance_ratio(examples),
        "conflicting_texts": len(conflicts),
        "near_duplicate_pairs": len(duplicates),
        "with_context": sum(1 for example in examples if example.context),
        "with_candidates": sum(1 for example in examples if example.choices),
        "with_group": sum(1 for example in examples if example.group),
        "multi_label_examples": sum(1 for example in examples if len(example.labels) > 1),
        "splits": split_status,
        "notes": [],
    }
    if report["label_imbalance_ratio"] >= 10:
        report["notes"].append(
            f"label imbalance ratio {report['label_imbalance_ratio']:.1f}: class weighting is "
            "on, but the rarest class will have very few examples to learn from"
        )
    if conflicts:
        report["notes"].append(
            f"{len(conflicts)} identical questions carry different labels; the model cannot fit "
            "both, and the ceiling is visible in the training report"
        )
    if duplicates:
        report["notes"].append(
            f"{len(duplicates)} near-duplicate pairs within the imported file at threshold "
            f"{threshold}; splitting will refuse to place them across splits"
        )
    if len(examples) < 50:
        report["notes"].append(
            f"{len(examples)} examples is below the quickstart profile's 50-example floor"
        )
    return report


def split_data(
    paths: ProjectPaths,
    *,
    seed: int = 42,
    group_key: str | None = None,
    threshold: float = 0.85,
    ratios: dict[str, float] | None = None,
    allow_cross_split_near_duplicates: bool = False,
    dataset_id: str | None = None,
    revision: str = "unpinned",
    source: str | None = None,
    license: str = "unreviewed",
    licence_reviewed: bool = False,
    task: str = "single_label_classification",
) -> dict[str, Any]:
    io, split_module, manifest_module = require_bench()
    if not os.path.exists(paths.examples):
        raise DatasetCommandError(
            f"no imported data at {paths.examples}; run 'jevkit data import <file>' first"
        )
    examples = io.read_jsonl(paths.examples)
    result = split_module.split_examples(
        examples,
        ratios=ratios,
        seed=seed,
        group_key=group_key,
        near_duplicate_threshold=threshold,
        allow_cross_split_near_duplicates=allow_cross_split_near_duplicates,
    )

    paths.ensure()
    digests: dict[str, str] = {}
    for name in SPLIT_NAMES:
        digests[name] = io.write_jsonl(paths.split(name), result[name])

    dataset_manifest = manifest_module.build_manifest(
        dataset_id=dataset_id or os.path.basename(paths.root),
        version="1.0.0",
        revision=revision,
        source=source or paths.examples,
        license=license,
        licence_reviewed=licence_reviewed,
        task=task,
        splits={name: result[name] for name in SPLIT_NAMES},
        split_strategy=result.strategy,
        group_key=group_key,
        notes=(
            "split produced by jevkit data split; licence review is recorded, not assumed"
            if not licence_reviewed
            else "split produced by jevkit data split"
        ),
    )
    with open(paths.dataset_manifest, "w", encoding="utf-8") as handle:
        json.dump(dataset_manifest.to_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")

    return {
        "seed": seed,
        "strategy": result.strategy,
        "group_key": group_key,
        "counts": result.counts(),
        "labels": list(result.labels),
        "sha256": digests,
        "warnings": list(result.warnings),
        "manifest": paths.dataset_manifest,
        "manifest_digest": dataset_manifest.digest,
        "licence_reviewed": licence_reviewed,
        "knowledge_eligible": list(dataset_manifest.knowledge_split_names()),
    }


# -- what to label next ----------------------------------------------------
class ReviewCommandError(RuntimeError):
    """The labelling queue cannot be built; the message says what is missing."""


def recommend_labels(
    paths: ProjectPaths,
    *,
    pool: str,
    count: int = 50,
    out: str | None = None,
    write: bool = True,
) -> dict[str, Any]:
    """Score a pool of unlabelled requests and rank the ones worth labelling.

    The pool is read with the same window format as ``jevkit monitor drift``: questions
    with optional candidates. Nothing is trained here - the deployed model scores the
    pool and :mod:`jevkit.active_learning` decides the order.
    """

    from jevkit_contracts.decision import DecisionRequest

    from ..active_learning import recommend
    from ..inference.engine import DecisionEngine
    from .window import WindowError, read_window

    if not os.path.isdir(paths.model_dir):
        raise ReviewCommandError(
            f"no model at {paths.model_dir}; a labelling queue is built from what the deployed "
            "model is unsure about, so run 'jevkit train' first"
        )

    try:
        requests = read_window(pool)
    except WindowError as exc:
        raise ReviewCommandError(str(exc)) from exc

    engine = DecisionEngine.from_bundle(paths.model_dir)
    known = _known_labels(paths.model_dir)
    rows: list[tuple[str, str, str | None, float | None]] = []
    skipped = 0
    for request in requests:
        choices = request.choices or known
        if len(choices) < 2:
            skipped += 1
            continue
        response = engine.decide(
            DecisionRequest(
                request_id=request.request_id,
                question=request.question,
                context=request.context,
                choices=tuple(choices),
            )
        )
        rows.append((request.request_id, request.question, response.decision, float(response.confidence)))

    support = _training_support(paths)
    confusions = _confusions(paths)
    queue = recommend(rows, count=count, support=support, confusions=confusions)
    payload = queue.to_dict()
    payload.update(
        {
            "model_version": engine.model_version,
            "pool": os.path.abspath(pool),
            "skipped_examples": skipped,
            "training_labels": len(support),
            "queue_path": None,
        }
    )
    notes = list(payload["notes"])
    if skipped:
        notes.insert(
            0,
            f"{skipped} pool example(s) had no usable candidate set and were left out",
        )
    payload["notes"] = notes

    if write:
        os.makedirs(paths.artifacts_dir, exist_ok=True)
        destination = out or os.path.join(paths.artifacts_dir, "labelling_queue.csv")
        os.makedirs(os.path.dirname(os.path.abspath(destination)) or ".", exist_ok=True)
        # A CSV because the next step is a human in a spreadsheet, not a program.
        with open(destination, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["rank", "id", "question", "predicted", "confidence", "score", "reasons"],
            )
            writer.writeheader()
            for row in payload["candidates"]:
                writer.writerow(
                    {
                        "rank": row["rank"],
                        "id": row["id"],
                        "question": row["question"],
                        "predicted": row["predicted"] or "",
                        "confidence": row["confidence"],
                        "score": row["score"],
                        "reasons": "; ".join(row["reasons"]),
                    }
                )
        payload["queue_path"] = os.path.abspath(destination)
    return payload


def _known_labels(directory: str) -> tuple[str, ...]:
    path = os.path.join(directory, "decision_schema.json")
    if not os.path.exists(path):
        return ()
    with open(path, encoding="utf-8") as handle:
        return tuple(json.load(handle).get("known_labels", ()))


def _training_support(paths: ProjectPaths) -> dict[str, int]:
    support: dict[str, int] = {}
    if not os.path.exists(paths.split("train")):
        return support
    io, _, _ = require_bench()
    for example in io.read_jsonl(paths.split("train")):
        for label in example.labels:
            support[label] = support.get(label, 0) + 1
    return support


def _confusions(paths: ProjectPaths):
    from ..active_learning import known_confusions  # noqa: PLC0415 - keeps the import graph small

    if not os.path.exists(paths.evaluation_report):
        return {}
    try:
        with open(paths.evaluation_report, encoding="utf-8") as handle:
            report = json.load(handle)
    except (OSError, ValueError):
        return {}
    return known_confusions(report.get("confusion") or {})
