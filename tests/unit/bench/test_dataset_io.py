from __future__ import annotations

import json

import pytest

from jevkit_bench.datasets import io as dataset_io
from jevkit_bench.datasets.io import DatasetFormatError, load_examples, read_csv, read_jsonl, write_jsonl


def test_csv_import_matches_spec_example(tmp_path) -> None:
    path = tmp_path / "claims.csv"
    path.write_text(
        "question,context,label\n"
        '"Route this request","My card was declined",CARD_PAYMENT\n'
        '"Route this request","I lost my bank card",LOST_CARD\n'
        '"Is this claim eligible?","Policy expired",REJECT\n',
        encoding="utf-8",
    )
    examples = read_csv(str(path))
    assert [example.label for example in examples] == ["CARD_PAYMENT", "LOST_CARD", "REJECT"]
    assert examples[0].context == "My card was declined"
    assert len({example.id for example in examples}) == 3


def test_csv_missing_required_column_names_the_column(tmp_path) -> None:
    path = tmp_path / "broken.csv"
    path.write_text("question,answer\nq,a\n", encoding="utf-8")
    with pytest.raises(DatasetFormatError, match="label"):
        read_csv(str(path))


def test_jsonl_reports_line_number_on_bad_row(tmp_path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text('{"id": "1", "question": "q", "labels": ["A"]}\n{not json}\n', encoding="utf-8")
    with pytest.raises(DatasetFormatError, match=":2:"):
        read_jsonl(str(path))


def test_unsupported_format_is_explicit(tmp_path) -> None:
    path = tmp_path / "data.xlsx"
    path.write_bytes(b"PK\x03\x04")
    with pytest.raises(DatasetFormatError, match="unsupported dataset format"):
        load_examples(str(path))


def test_parquet_without_extra_says_how_to_install(tmp_path, monkeypatch) -> None:
    path = tmp_path / "data.parquet"
    path.write_bytes(b"PAR1")
    monkeypatch.setitem(__import__("sys").modules, "pyarrow", None)
    monkeypatch.setitem(__import__("sys").modules, "pyarrow.parquet", None)
    with pytest.raises(DatasetFormatError, match="jevkit-bench\\[parquet\\]"):
        load_examples(str(path))


def test_write_jsonl_is_deterministic_and_hashes_content(tmp_path) -> None:
    examples = read_csv(_write_csv(tmp_path))
    first = write_jsonl(str(tmp_path / "a.jsonl"), examples)
    second = write_jsonl(str(tmp_path / "b.jsonl"), list(reversed(examples)))
    assert first == second
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    # sorting is by id, so line order does not depend on input order
    ids = [json.loads(line)["id"] for line in (tmp_path / "a.jsonl").read_text().splitlines()]
    assert ids == sorted(ids)


def test_dedupe_drops_paraphrased_spacing_and_case(tmp_path) -> None:
    examples = read_csv(_write_csv(tmp_path))
    duplicated = list(examples) + list(examples[:1])
    # same text, different id: still a duplicate for leakage purposes
    from jevkit_contracts.records import DecisionExample

    duplicated.append(DecisionExample(id="zz", question="ROUTE THIS request", context="my card was declined", labels=("CARD_PAYMENT",)))
    assert len(dataset_io.dedupe(duplicated)) == len(examples)


def _write_csv(tmp_path) -> str:
    path = tmp_path / "claims.csv"
    path.write_text(
        "question,context,label\n"
        '"Route this request","My card was declined",CARD_PAYMENT\n'
        '"Route this request","I lost my bank card",LOST_CARD\n'
        '"Is this claim eligible?","Policy expired",REJECT\n',
        encoding="utf-8",
    )
    return str(path)
