"""The ``jevkit-bench`` command line."""

from __future__ import annotations

import json

import pytest

from jevkit_bench.cli import main
from jevkit_bench.datasets.registry import all_suites

QUESTIONS = [
    ("my card was stolen", "FRAUD"),
    ("unrecognised transaction", "FRAUD"),
    ("card payment declined at the store", "PAYMENTS"),
    ("refund not showing", "PAYMENTS"),
    ("reset my password", "GENERAL_SUPPORT"),
    ("app crashes when i log in", "GENERAL_SUPPORT"),
]


@pytest.fixture()
def dataset(tmp_path):
    rows = [
        {"id": f"e{index}", "question": question, "labels": [label]}
        for index, (question, label) in enumerate(QUESTIONS * 6)
    ]
    test = tmp_path / "test.jsonl"
    train = tmp_path / "train.jsonl"
    for path in (test, train):
        with open(path, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    return str(test), str(train)


def test_suites_lists_every_registered_suite_and_says_none_are_verified(capsys):
    assert main(["suites"]) == 0
    out = capsys.readouterr().out
    assert f"{len(all_suites())} suites in the registry" in out
    assert "banking77" in out
    assert "| NO |" in out
    assert "5 of 21 suites have a completed licence review" in out
    assert "a suite is only verified when its licence, revision and transformation" in out


def test_suites_json_is_machine_readable(capsys):
    assert main(["suites", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(item["suite_id"] == "banking77" for item in payload)
    assert all(item["verified"] is False for item in payload)


def test_run_needs_a_model(dataset, capsys):
    test, _ = dataset
    assert main(["run", "--data", test]) == 1
    assert "--model is required" in capsys.readouterr().err


def test_run_needs_data(dataset, capsys):
    assert main(["run", "--model", "majority"]) == 1
    message = capsys.readouterr().err
    assert "pass --data" in message
    assert "jevkit-bench suites" in message


def test_run_refuses_an_unverified_suite_with_its_blocked_reason(capsys):
    assert main(["run", "--model", "majority", "--suite", "banking77"]) == 1
    message = capsys.readouterr().err
    assert "registered but not verified" in message
    assert "licence review" in message


def test_run_against_local_data_writes_reports(dataset, tmp_path, capsys):
    test, train = dataset
    out = tmp_path / "reports"
    assert main(
        [
            "run",
            "--model",
            "tfidf-centroid",
            "--data",
            test,
            "--train-data",
            train,
            "--repeats",
            "2",
            "--bootstrap-samples",
            "100",
            "--out",
            str(out),
            "--offline",
        ]
    ) == 0
    printed = capsys.readouterr().out
    assert "# Jevkit Bench report: tfidf-centroid" in printed
    assert "Reports written:" in printed
    for name in ("report.json", "report.md", "report.html", "report.csv"):
        assert (out / name).exists()
    payload = json.loads((out / "report.json").read_text())
    assert payload["dataset"]["id"] == "test.jsonl"
    assert payload["offline"] == {"guard": True, "outbound_attempts": 0}


def test_run_json_output_is_the_report(dataset, tmp_path, capsys):
    test, train = dataset
    assert main(
        [
            "run",
            "--model",
            "majority",
            "--data",
            test,
            "--train-data",
            train,
            "--repeats",
            "1",
            "--bootstrap-samples",
            "50",
            "--out",
            str(tmp_path),
            "--json",
        ]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["model"]["name"] == "majority"
    assert payload["headline"]["accuracy"] > 0


def test_run_reports_a_dataset_that_does_not_exist(capsys):
    assert main(["run", "--model", "majority", "--data", "missing.jsonl"]) == 1
    assert "No such file" in capsys.readouterr().err or "missing.jsonl" in capsys.readouterr().err


def test_compare_needs_two_models(dataset, capsys):
    test, train = dataset
    assert main(["compare", "--model", "majority", "--data", test, "--train-data", train]) == 1
    assert "at least two" in capsys.readouterr().err


def test_compare_prints_a_paired_table(dataset, tmp_path, capsys):
    test, train = dataset
    assert main(
        [
            "compare",
            "--model",
            "majority",
            "--model",
            "tfidf-centroid",
            "--data",
            test,
            "--train-data",
            train,
            "--repeats",
            "1",
            "--bootstrap-samples",
            "100",
            "--out",
            str(tmp_path),
        ]
    ) == 0
    out = capsys.readouterr().out
    assert "Comparison against majority" in out
    assert "| majority |" in out
    assert "| tfidf-centroid |" in out
    assert "paired percentile bootstrap" in out
    assert (tmp_path / "comparison.md").exists()


def test_adapters_command_lists_the_contract(capsys):
    assert main(["adapters"]) == 0
    out = capsys.readouterr().out
    assert "tfidf-centroid" in out
    assert "python:module:factory" in out


def test_unknown_format_is_named(dataset, tmp_path, capsys):
    test, train = dataset
    assert main(
        [
            "run",
            "--model",
            "majority",
            "--data",
            test,
            "--train-data",
            train,
            "--out",
            str(tmp_path),
            "--format",
            "pdf",
        ]
    ) == 1
    assert "unsupported report format" in capsys.readouterr().err


def test_no_command_prints_help(capsys):
    assert main([]) == 2
    assert "COMMAND" in capsys.readouterr().out


def test_two_deployments_of_the_same_adapter_get_distinct_labels() -> None:
    """Comparing model A with model B over HTTP is the ordinary case.

    The label used to be the adapter name, so two `local-jev` specs collapsed into
    one entry and the run failed with "a comparison needs at least two models".
    """

    from jevkit_bench.cli import _model_specs

    resolved = _model_specs(
        ["local-jev=http://127.0.0.1:8103", "local-jev=http://127.0.0.1:8104"], None
    )

    assert [label for label, _, _ in resolved] == [
        "local-jev",
        "local-jev@127.0.0.1:8104",
    ]
    assert [endpoint for _, _, endpoint in resolved] == [
        "http://127.0.0.1:8103",
        "http://127.0.0.1:8104",
    ]


def test_distinct_adapters_keep_their_own_names() -> None:
    from jevkit_bench.cli import _model_specs

    assert [label for label, _, _ in _model_specs(["majority", "keyword"], None)] == [
        "majority",
        "keyword",
    ]


def test_a_repeated_endpoint_and_name_still_produces_unique_labels() -> None:
    from jevkit_bench.cli import _model_specs

    labels = [
        label
        for label, _, _ in _model_specs(
            ["local-jev=http://a:1", "local-jev=http://a:1", "local-jev"], None
        )
    ]

    assert len(set(labels)) == 3
