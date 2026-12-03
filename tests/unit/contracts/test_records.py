from __future__ import annotations

import pytest

from jevkit_contracts import SchemaError
from jevkit_contracts.records import DecisionExample


def test_csv_row_import_matches_spec_example() -> None:
    example = DecisionExample.from_csv_row(
        {"question": "Route this request", "context": "My card was declined", "label": "CARD_PAYMENT"}
    )
    assert example.question == "Route this request"
    assert example.context == "My card was declined"
    assert example.labels == ("CARD_PAYMENT",)


def test_generated_ids_are_stable_across_processes() -> None:
    row = {"question": "Is this claim eligible?", "context": "Policy expired", "label": "REJECT"}
    assert DecisionExample.from_csv_row(row).id == DecisionExample.from_csv_row(row).id
    assert DecisionExample.from_csv_row(row).id.startswith("ex_")


def test_multi_label_csv_uses_pipe_separator() -> None:
    example = DecisionExample.from_csv_row(
        {"question": "Which policies were broken?", "context": "", "label": "PII|RATE_LIMIT"}
    )
    assert example.labels == ("PII", "RATE_LIMIT")
    assert example.label == "PII"


def test_labels_outside_choices_are_rejected() -> None:
    with pytest.raises(SchemaError) as excinfo:
        DecisionExample(
            id="e1", question="q", labels=("REFUND",), choices=("APPROVE", "REJECT")
        )
    assert "not present in choices" in str(excinfo.value)


def test_unknown_field_rejected_on_import() -> None:
    with pytest.raises(SchemaError):
        DecisionExample.from_dict({"id": "e1", "question": "q", "labels": ["A"], "langauge": "en"})


def test_request_requires_candidates() -> None:
    example = DecisionExample(id="e1", question="q", labels=("A",))
    with pytest.raises(ValueError):
        example.as_request()
    request = example.as_request(choices=("A", "B"))
    assert request.choices == ("A", "B")


def test_round_trip() -> None:
    example = DecisionExample(
        id="e1",
        question="Route this",
        context="card stolen",
        labels=("FRAUD",),
        group="cust_7",
        occurred_at="2026-08-01T00:00:00Z",
    )
    assert DecisionExample.from_dict(example.to_dict()) == example
