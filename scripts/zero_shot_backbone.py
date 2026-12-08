#!/usr/bin/env python3
"""Zero-shot candidate scoring with a pinned backbone.

The cheapest honest question about an encoder is: with no training at all, does it
put the right candidate nearest the text? This script answers it on a JSONL suite
of the shape ``jevkit-bench`` reads (``question``, ``context``, ``choices``,
``labels``), and reports accuracy and Macro-F1 over every example.

Three decisions worth stating, because each one changes the number:

* **Candidate vectors are cached.** A 77-way decision is one query encode plus 77
  candidate encodes; the candidate set is constant for a whole suite, so it is
  encoded once. That is the deployment trick the latency budget depends on, and
  pretending otherwise would report a per-decision cost nobody would pay.
* **Text to classify is ``context``**, not ``question``: in BANKING77 the question
  is a constant instruction, and encoding it would score the instructions against
  the labels.
* **Label style is a flag.** ``card_arrival`` is a token the encoder has rarely
  seen; ``card arrival`` is words it has. Both are measured rather than one being
  chosen by taste, and the report says which one produced the number.

Nothing here fits a head, calibrates, or abstains. It is an encoder measurement, so
it is comparable with other encoders and not with a trained Jevkit deployment.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "packages", "jevkit", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "packages", "jevkit-contracts", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "packages", "jevkit-bench", "src"))

from jevkit.backbone import load_backbone  # noqa: E402
from jevkit_bench.metrics import classification_metrics  # noqa: E402


def read_examples(path: str) -> list[dict]:
    examples = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def label_text(label: str, style: str) -> str:
    if style == "words":
        return label.replace("_", " ").replace("-", " ").strip()
    return label


def dot(left, right) -> float:
    return sum(a * b for a, b in zip(left.values, right.values))


def nearest(vector, candidates: dict) -> tuple[str, float]:
    """The candidate with the highest cosine, ties broken by candidate order.

    Ties are not hypothetical - an unrelated text scores near zero everywhere - so
    the rule is fixed and documented rather than left to dict iteration luck:
    strictly greater wins, so the first candidate in the suite's order holds a tie.
    """

    best_label, best_score = "", float("-inf")
    for label, candidate in candidates.items():
        value = dot(vector, candidate)
        if value > best_score:
            best_label, best_score = label, value
    return best_label, best_score


def score(backbone: str, checkpoint: str, data: str, *, style: str, limit: int | None) -> dict:
    encoder = load_backbone(backbone, checkpoint_path=checkpoint)
    examples = read_examples(data)
    if limit:
        examples = examples[:limit]

    labels = sorted({example["labels"][0] for example in examples})
    offered = examples[0]["choices"]
    # Candidates that never appear as a truth are fine (an out-of-scope option is a
    # candidate, not a class). A truth that was never offered is not: it cannot be
    # predicted, so the suite and the transformation disagree.
    missing = sorted(set(labels) - set(offered))
    if missing:
        raise SystemExit(
            f"labels never offered as candidates: {missing[:5]!r}. This scorer ranks "
            "candidates, so such a label cannot be predicted and the number would be wrong"
        )

    started = time.perf_counter()
    candidate_texts = [label_text(label, style) for label in offered]
    candidate_vectors = dict(zip(offered, encoder.encode(candidate_texts), strict=True))
    encode_seconds = time.perf_counter() - started

    truths, predictions = [], []
    latencies: list[float] = []
    texts = []
    for example in examples:
        text = example.get("context") or example.get("question") or ""
        texts.append(text)

    batch = getattr(encoder, "batch_size", 16)
    vectors = []
    for start in range(0, len(texts), batch):
        chunk = texts[start : start + batch]
        tick = time.perf_counter()
        vectors.extend(encoder.encode(chunk))
        elapsed = (time.perf_counter() - tick) * 1000
        latencies.extend([elapsed / len(chunk)] * len(chunk))

    for example, vector in zip(examples, vectors, strict=True):
        best_label, _ = nearest(vector, candidate_vectors)
        truths.append(example["labels"][0])
        predictions.append(best_label)

    metrics = classification_metrics(truths, predictions, labels=labels)
    return {
        "backbone": backbone,
        "checkpoint": os.path.abspath(checkpoint),
        "encoder": encoder.describe(),
        "data": os.path.abspath(data),
        "examples": len(examples),
        "candidates": len(offered),
        "label_style": style,
        "accuracy": metrics.accuracy,
        "macro_f1": metrics.macro_f1,
        "weighted_f1": metrics.weighted_f1,
        "candidate_encode_seconds": round(encode_seconds, 3),
        "query_encode_ms_median": round(statistics.median(latencies), 1),
        "query_encode_ms_p95": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 1),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--backbone", required=True, help="pinned backbone name")
    parser.add_argument("--checkpoint", required=True, help="verified checkpoint directory")
    parser.add_argument("--data", required=True, help="JSONL with question/context/choices/labels")
    parser.add_argument("--label-style", default="words", choices=("raw", "words"))
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    result = score(
        args.backbone,
        args.checkpoint,
        args.data,
        style=args.label_style,
        limit=args.max_examples,
    )
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    print(f"{result['backbone']} on {result['examples']} examples, "
          f"{result['candidates']} candidates, labels as {result['label_style']}")
    print(f"  accuracy  {result['accuracy']:.4f}")
    print(f"  macro-F1  {result['macro_f1']:.4f}")
    print(f"  query encode: {result['query_encode_ms_median']:.0f} ms median, "
          f"{result['query_encode_ms_p95']:.0f} ms p95 (candidate vectors cached)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
