"""Loading and writing decision datasets.

Supported formats are exactly the ones SPECS.md §14.1 promises: CSV, JSONL,
Parquet (via the optional ``pyarrow`` extra) and Hugging Face datasets (via the
optional ``datasets`` extra). Everything else fails loudly with an actionable
message instead of guessing.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections.abc import Iterable, Sequence
from typing import Any

from jevkit_contracts.records import DecisionExample

CSV_FIELDS = ("id", "question", "context", "label", "labels", "group", "occurred_at")
SUPPORTED_SUFFIXES = (".csv", ".jsonl", ".json", ".ndjson", ".parquet")


class DatasetFormatError(ValueError):
    """Raised when a file cannot be interpreted as a decision dataset."""


def load_examples(path: str, *, fmt: str | None = None) -> list[DecisionExample]:
    suffix = (fmt or os.path.splitext(path)[1]).lower()
    if suffix == ".csv":
        return read_csv(path)
    if suffix in {".jsonl", ".ndjson"}:
        return read_jsonl(path)
    if suffix == ".json":
        return read_json(path)
    if suffix == ".parquet":
        return read_parquet(path)
    raise DatasetFormatError(
        f"unsupported dataset format {suffix!r} for {path!r}; "
        f"expected one of {', '.join(SUPPORTED_SUFFIXES)}"
    )


def read_jsonl(path: str) -> list[DecisionExample]:
    examples: list[DecisionExample] = []
    with open(path, encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetFormatError(f"{path}:{lineno}: invalid JSON ({exc.msg})") from exc
            examples.append(_example_from_payload(payload, path=path, index=lineno))
    return examples


def read_json(path: str) -> list[DecisionExample]:
    with open(path, encoding="utf-8") as handle:
        try:
            payload = json.load(handle)
        except json.JSONDecodeError as exc:
            raise DatasetFormatError(f"{path}: invalid JSON ({exc.msg})") from exc
    if isinstance(payload, dict):
        payload = payload.get("examples") or payload.get("records")
    if not isinstance(payload, list):
        raise DatasetFormatError(f"{path}: expected a list of examples or an object with 'examples'")
    return [
        _example_from_payload(item, path=path, index=index)
        for index, item in enumerate(payload, start=1)
    ]


def read_csv(path: str) -> list[DecisionExample]:
    examples: list[DecisionExample] = []
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise DatasetFormatError(f"{path}: empty CSV")
        missing = {"question", "label"} - set(reader.fieldnames)
        if missing:
            raise DatasetFormatError(
                f"{path}: CSV is missing required column(s) {sorted(missing)}; "
                f"optional columns are {['context', 'id', 'group', 'occurred_at']}"
            )
        for index, row in enumerate(reader, start=2):
            try:
                examples.append(DecisionExample.from_csv_row(row))
            except Exception as exc:  # noqa: BLE001 - re-raised with location
                raise DatasetFormatError(f"{path}:{index}: {exc}") from exc
    return examples


def read_parquet(path: str) -> list[DecisionExample]:
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - optional extra
        raise DatasetFormatError(
            "parquet support requires the 'parquet' extra: pip install jevkit-bench[parquet]"
        ) from exc
    table = pq.read_table(path)  # pragma: no cover - optional extra
    return [
        _example_from_payload(row, path=path, index=index)  # pragma: no cover
        for index, row in enumerate(table.to_pylist(), start=1)
    ]


def write_jsonl(path: str, examples: Sequence[DecisionExample]) -> str:
    """Write examples deterministically and return the sha256 of the file.

    Sorted by ``id`` and serialised with sorted keys so that the hash is a
    function of the data, not of dictionary insertion order.
    """

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    digest = hashlib.sha256()
    ordered = sorted(examples, key=lambda example: example.id)
    with open(path, "wb") as handle:
        for example in ordered:
            line = json.dumps(example.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
            handle.write(line + b"\n")
            digest.update(line + b"\n")
    return digest.hexdigest()


def write_csv(path: str, examples: Sequence[DecisionExample]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_FIELDS))
        writer.writeheader()
        for example in sorted(examples, key=lambda item: item.id):
            writer.writerow(
                {
                    "id": example.id,
                    "question": example.question,
                    "context": example.context,
                    "label": example.label,
                    "labels": "|".join(example.labels),
                    "group": example.group or "",
                    "occurred_at": example.occurred_at or "",
                }
            )


def dedupe(examples: Iterable[DecisionExample]) -> list[DecisionExample]:
    """Drop exact repeats, keep contradictory labels visible.

    Two records with the same normalised text *and* the same labels are a
    duplicate. The same text with different labels is a labelling conflict, not a
    duplicate: folding it away would delete the one piece of evidence that
    explains a ceiling in the model's accuracy, so it is kept and reported by
    ``jevkit data inspect`` and by ``conflicting_examples``.
    """

    from .text import fingerprint

    seen: set[tuple[str, tuple[str, ...]]] = set()
    out: list[DecisionExample] = []
    for example in examples:
        key = (fingerprint(example.text), tuple(sorted(example.labels)))
        if key in seen:
            continue
        seen.add(key)
        out.append(example)
    return out


def _example_from_payload(payload: Any, *, path: str, index: int) -> DecisionExample:
    if not isinstance(payload, dict):
        raise DatasetFormatError(f"{path}:{index}: expected an object")
    try:
        return DecisionExample.from_dict(payload)
    except Exception as exc:
        raise DatasetFormatError(f"{path}:{index}: {exc}") from exc


__all__ = [
    "CSV_FIELDS",
    "DatasetFormatError",
    "SUPPORTED_SUFFIXES",
    "dedupe",
    "load_examples",
    "read_csv",
    "read_json",
    "read_jsonl",
    "read_parquet",
    "write_csv",
    "write_jsonl",
]
