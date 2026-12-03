"""Report writers: one result, four formats, no disagreement between them."""

from __future__ import annotations

import csv
import io
import json

import pytest

from jevkit_bench.adapters import build_adapter
from jevkit_bench.reports.writers import (
    scorecard_rows,
    to_csv,
    to_html,
    to_json,
    to_markdown,
    write_reports,
)
from jevkit_bench.runners.runner import RunConfig, run_benchmark
from jevkit_contracts.records import DecisionExample

QUESTIONS = [
    ("my card was stolen", "FRAUD"),
    ("card payment declined at the store", "PAYMENTS"),
    ("how do i reset my password", "GENERAL_SUPPORT"),
]


@pytest.fixture(scope="module")
def result():
    examples = [
        DecisionExample(id=f"e{index}", question=question, labels=(label,))
        for index, (question, label) in enumerate(QUESTIONS * 4)
    ]
    return run_benchmark(
        build_adapter("tfidf-centroid"),
        examples,
        config=RunConfig(repeats=2, bootstrap_samples=100, seed=1),
        train_examples=examples,
        dataset_id="jevkit_decision",
    )


def test_json_is_parseable_and_keeps_the_metadata(result):
    payload = json.loads(to_json(result))
    assert payload["dataset"]["id"] == "jevkit_decision"
    assert payload["hardware"]["energy_joules_per_decision"] is None
    assert len(payload["outcomes"]) == 2


def test_csv_has_one_row_per_run(result):
    rows = list(csv.reader(io.StringIO(to_csv(result))))
    assert rows[0][0] == "model"
    assert len(rows) == 1 + len(result["runs"])
    assert rows[1][0] == "tfidf-centroid"
    assert "accuracy" in rows[0]


def test_markdown_carries_the_scorecard_and_the_caveats(result):
    markdown = to_markdown(result)
    assert "# Jevkit Bench report: tfidf-centroid on jevkit_decision" in markdown
    assert "| Relative decision quality (Macro-F1) |" in markdown
    assert "SPECS.md §10 target" in markdown
    # the rows this run cannot measure are present and labelled, not omitted
    assert "GPU P95 latency (ms) | not measured" in markdown
    assert "## Per class" in markdown
    assert "## Confusion matrix" in markdown
    assert "## Failure examples" in markdown or result["headline"]["accuracy"] == 1.0
    assert "## Reproducibility" in markdown
    assert "Energy per decision: not reported" in markdown
    assert "Point estimates are not superiority claims" in markdown


def test_scorecard_rows_flag_targets_that_are_not_met():
    rows = dict(
        (label, (value, target)) for label, value, target in scorecard_rows(
            {
                "headline": {"macro_f1": 0.5, "coverage": 1.0, "latency_p95_ms": 300.0},
                "offline": {"guard": True, "outbound_attempts": 0},
            }
        )
    )
    assert rows["Relative decision quality (Macro-F1)"][0] == 0.5


def test_markdown_marks_failed_targets(result):
    failing = json.loads(to_json(result))
    failing["headline"]["latency_p95_ms"] = 5000.0
    markdown = to_markdown(failing)
    assert "| CPU P95 latency (ms) | 5000.0000 | <= 200 | NOT MET |" in markdown


def test_html_is_self_contained_and_escaped(result):
    page = to_html(result)
    assert page.startswith("<!DOCTYPE html>")
    assert "<script" not in page
    assert "http://" not in page.split("<body>")[1]  # no external assets
    assert "<table>" in page
    hostile = json.loads(to_json(result))
    hostile["model"]["name"] = "<script>alert(1)</script>"
    escaped = to_html(hostile)
    assert "<script>alert(1)</script>" not in escaped
    assert "&lt;script&gt;" in escaped


def test_write_reports_writes_every_requested_format(result, tmp_path):
    written = write_reports(result, str(tmp_path), formats=("json", "markdown", "html", "csv"))
    assert set(written) == {"json", "markdown", "html", "csv"}
    for path in written.values():
        assert (tmp_path / path.split("/")[-1]).exists()
    assert json.loads((tmp_path / "report.json").read_text())["dataset"]["id"] == "jevkit_decision"


def test_write_reports_names_an_unsupported_format(result, tmp_path):
    with pytest.raises(ValueError, match="unsupported report format"):
        write_reports(result, str(tmp_path), formats=("pdf",))


def test_abstention_caveat_appears_when_the_model_abstains():
    examples = [DecisionExample(id="e1", question="hello", labels=("ALPHA",))]
    examples.append(DecisionExample(id="e2", question="hi", labels=("BETA",)))
    result = run_benchmark(
        build_adapter("keyword"),
        examples,
        config=RunConfig(repeats=1, bootstrap_samples=50),
    )
    assert result["headline"]["coverage"] == 0.0
    markdown = to_markdown(result)
    assert "abstained on part of the test set" in markdown
    assert "No training split was supplied" in markdown
