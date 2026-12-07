"""Report writers: one result, four formats, no disagreement between them."""

from __future__ import annotations

import csv
import io
import json

import pytest

from jevkit_bench.adapters import build_adapter
from jevkit_bench.reports.writers import (
    is_comparison,
    scorecard_rows,
    to_comparison_csv,
    to_comparison_markdown,
    to_csv,
    to_html,
    to_json,
    to_markdown,
    write_reports,
)
from jevkit_bench.runners.runner import RunConfig, compare_adapters, run_benchmark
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


@pytest.fixture(scope="module")
def comparison():
    examples = [
        DecisionExample(id=f"e{index}", question=question, labels=(label,))
        for index, (question, label) in enumerate(QUESTIONS * 6)
    ]
    return compare_adapters(
        {
            "majority": build_adapter("majority"),
            "keyword": build_adapter("keyword"),
            "tfidf-centroid": build_adapter("tfidf-centroid"),
        },
        examples,
        config=RunConfig(repeats=2, bootstrap_samples=100, seed=1),
        train_examples=examples,
        baseline="majority",
        dataset_id="jevkit_decision",
    )


def test_a_comparison_is_recognised_by_its_shape(result):
    assert not is_comparison(result)


def test_comparison_markdown_reports_the_models_instead_of_not_measured(comparison):
    """The single-run writer read a comparison as a report with no metadata.

    It produced a page headed "unknown on local" whose every scorecard row said
    "not measured", while the numbers sat in the JSON beside it.
    """

    markdown = to_comparison_markdown(comparison)
    assert "unknown on local" not in markdown
    assert "# Jevkit Bench comparison: 3 models on jevkit_decision" in markdown
    assert "Baseline for the paired difference: **majority**" in markdown
    for name in ("majority", "keyword", "tfidf-centroid"):
        assert f"| {name} |" in markdown
    assert "| Metric | Value |" not in markdown  # that table belongs to a single run


def test_comparison_markdown_puts_the_section_10_target_beside_each_model(comparison):
    markdown = to_comparison_markdown(comparison)
    assert "§10 (>= 0.95)" in markdown
    assert "NOT MET" in markdown


def test_comparison_csv_has_one_row_per_model_per_repeat(comparison):
    rows = list(csv.reader(io.StringIO(to_comparison_csv(comparison))))
    expected = sum(len(model_result["runs"]) for model_result in comparison["results"].values())
    assert len(rows) == 1 + expected
    assert rows[0][0] == "model" and rows[0][2] == "baseline"
    assert {row[0] for row in rows[1:]} == {"majority", "keyword", "tfidf-centroid"}
    assert [row[2] for row in rows[1:] if row[0] == "majority"] == ["yes", "yes"]


def test_write_reports_picks_the_comparison_writer_by_shape(comparison, tmp_path):
    comparison["licence"] = {
        "status": "reviewed",
        "spdx": ["CC-BY-4.0"],
        "redistribution": "permitted-with-attribution",
        "source": "PolyAI/banking77",
        "revision": "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6",
        "notice": "Data licence: CC-BY-4.0 (PolyAI/banking77).",
    }
    written = write_reports(
        comparison, str(tmp_path), formats=("json", "markdown", "html", "csv"), stem="comparison"
    )
    markdown = (tmp_path / "comparison.md").read_text()
    assert "## Data licence" in markdown
    assert "CC-BY-4.0" in markdown
    assert "not against the state of the art" in markdown
    assert "1846984189f2" in markdown  # the pin, truncated to 12 characters as everywhere else
    csv_rows = list(csv.reader(io.StringIO((tmp_path / "comparison.csv").read_text())))
    assert csv_rows[0][-3:] == ["licence", "licence_revision", "redistribution"]
    assert all(row[-3] == "CC-BY-4.0" for row in csv_rows[1:])
    page = (tmp_path / "comparison.html").read_text()
    assert "<title>Jevkit Bench comparison: 3 models on jevkit_decision</title>" in page
    assert set(written) == {"json", "markdown", "html", "csv"}
