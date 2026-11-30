"""Drift detection (SPECS.md §33.1).

Two layers: the arithmetic (divergence, signals, the recommendation rule) and the
command (a real model, a real window, a report on disk). The second layer is what
catches the failures that matter in use - a report that leaks customer text, or one
that reports "no change" because it had no labels to compare.
"""

from __future__ import annotations

import csv
import json
import os

import pytest

from jev_kit.cli.main import main
from jev_kit.cli.paths import ProjectPaths
from jev_kit.monitoring import (
    DEFAULT_THRESHOLDS,
    MINIMUM_SAMPLE,
    Observation,
    Thresholds,
    compare_windows,
    jensen_shannon,
    observe,
)

PHRASES = {
    "FRAUD": ("my credit card was stolen", "unrecognised transaction on my account"),
    "PAYMENTS": ("my card payment was declined", "the transfer has not arrived"),
}


def _observations(labels, *, confidence=0.8, abstained=False, length=40, truths=None):
    return observe(
        labels,
        [confidence] * len(labels),
        [abstained] * len(labels),
        [length] * len(labels),
        truths,
    )


# -- the arithmetic --------------------------------------------------------
def test_jensen_shannon_is_zero_for_identical_distributions() -> None:
    distribution = {"A": 0.5, "B": 0.5}
    assert jensen_shannon(distribution, distribution) == 0.0


def test_jensen_shannon_is_one_for_disjoint_distributions() -> None:
    assert jensen_shannon({"A": 1.0}, {"B": 1.0}) == pytest.approx(1.0)


def test_jensen_shannon_is_symmetric_and_ignores_counts_versus_shares() -> None:
    left = {"A": 3, "B": 1}
    right = {"A": 1, "B": 3}
    assert jensen_shannon(left, right) == pytest.approx(jensen_shannon(right, left))
    assert jensen_shannon(left, right) == pytest.approx(jensen_shannon({"A": 0.75, "B": 0.25}, {"A": 0.25, "B": 0.75}))


def test_a_label_appearing_only_in_the_current_window_is_divergence() -> None:
    assert jensen_shannon({"A": 10}, {"A": 3, "C": 7}) > 0.45


def test_observe_refuses_misaligned_columns() -> None:
    with pytest.raises(ValueError, match="aligned"):
        observe(["A"], [0.5], [], [10])


def test_an_unchanged_window_produces_no_recommendation() -> None:
    rows = _observations(["A", "B"] * 20)
    report = compare_windows(rows, _observations(["A", "B"] * 20))

    assert report.recommendation == "no_action"
    assert report.breached == []


def test_a_class_shift_alone_is_worth_investigating_not_retraining() -> None:
    reference = _observations(["A"] * 25 + ["B"] * 25)
    current = _observations(["A"] * 50)

    report = compare_windows(reference, current)

    assert report.recommendation == "investigate"
    assert [signal.name for signal in report.breached] == ["class_distribution_js"]


def test_a_quality_drop_with_a_class_shift_recommends_retraining() -> None:
    reference = _observations(["A"] * 25 + ["B"] * 25, truths=["A"] * 25 + ["B"] * 25)
    current = _observations(["A"] * 50, truths=["B"] * 50)

    report = compare_windows(reference, current)

    assert report.recommendation == "retrain"
    assert {"class_distribution_js", "accuracy"} <= {signal.name for signal in report.breached}


def test_a_confirmed_accuracy_drop_alone_is_investigated() -> None:
    reference = _observations(["A"] * 50, truths=["A"] * 50)
    current = _observations(["A"] * 50, truths=["B"] * 50)

    report = compare_windows(reference, current)

    assert report.recommendation == "investigate"
    assert [signal.name for signal in report.breached] == ["accuracy"]


def test_small_windows_make_no_recommendation() -> None:
    reference = _observations(["A"] * (MINIMUM_SAMPLE - 1))
    current = _observations(["B"] * (MINIMUM_SAMPLE - 1))

    report = compare_windows(reference, current)

    assert report.recommendation == "insufficient_evidence"
    assert any("fewer than" in note for note in report.notes)
    assert report.signals, "the measurements are still reported, only the verdict is withheld"


def test_without_labels_accuracy_is_not_compared_and_the_report_says_so() -> None:
    report = compare_windows(_observations(["A"] * 40), _observations(["A"] * 40))

    assert "accuracy" not in {signal.name for signal in report.signals}
    assert any("no confirmed labels" in note for note in report.notes)


def test_thresholds_are_named_and_can_be_tightened() -> None:
    reference = _observations(["A"] * 30 + ["B"] * 20)
    current = _observations(["A"] * 40 + ["B"] * 10)

    relaxed = compare_windows(reference, current)
    assert relaxed.breached == []

    strict = compare_windows(reference, current, thresholds=Thresholds(class_distribution_js=0.0001))
    assert [signal.name for signal in strict.breached] == ["class_distribution_js"]


def test_the_report_carries_no_request_text() -> None:
    report = compare_windows(_observations(["A"] * 40), _observations(["A"] * 40))
    payload = report.to_dict()
    assert payload["contains_request_text"] is False
    assert "text" not in json.dumps(payload["signals"]).lower()


def test_the_report_renders_the_table_and_the_recommendation() -> None:
    report = compare_windows(_observations(["A"] * 40), _observations(["B"] * 40))
    text = report.render()
    assert "| Signal |" in text
    assert "Recommendation:" in text


def test_an_empty_reference_window_is_refused() -> None:
    with pytest.raises(ValueError, match="nothing to compare against"):
        compare_windows([], _observations(["A"] * 40))


def test_the_default_thresholds_are_stated_not_hidden() -> None:
    assert set(DEFAULT_THRESHOLDS) == set(Thresholds().to_dict())


# -- the command -----------------------------------------------------------
def _dataset(path, per_label: int = 200) -> str:
    rows = [
        {"question": f"{PHRASES[label][index % 2]} (ref {index})", "label": label}
        for label in PHRASES
        for index in range(per_label)
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question", "label"])
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


@pytest.fixture(scope="module")
def project(tmp_path_factory) -> ProjectPaths:
    root = tmp_path_factory.mktemp("drift")
    project = root / "claims"
    assert main(["init", "claims", "--directory", str(project)]) == 0
    assert main(["-C", str(project), "data", "import", _dataset(root / "claims.csv")]) == 0
    assert main(["-C", str(project), "data", "split", "--licence-reviewed"]) == 0
    assert main(["-C", str(project), "train"]) == 0
    return ProjectPaths(str(project))


def _window(path, count: int, label: str) -> str:
    with open(path, "w", encoding="utf-8") as handle:
        for index in range(count):
            payload: dict = {"question": f"{PHRASES[label][index % 2]} (live {index})"}
            if index % 2 == 0:
                payload["label"] = label
            handle.write(json.dumps(payload) + "\n")
    return str(path)


def _json(project: ProjectPaths, *args: str) -> dict:
    import contextlib
    import io

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = main(["-C", project.root, *args, "--json"])
    assert code == 0, buffer.getvalue()
    return json.loads(buffer.getvalue())


def test_the_command_reports_a_shifted_window(project, tmp_path) -> None:
    window = _window(tmp_path / "live.jsonl", 40, "FRAUD")

    report = _json(project, "monitor", "drift", "--current", window)

    assert report["reference_n"] > 0
    assert report["current_n"] == 40
    assert report["reference_split"] == "validation"
    assert "class_distribution_js" in report["breached"]
    assert report["recommendation"] in {"investigate", "retrain"}
    assert report["contains_request_text"] is False


def test_the_command_writes_the_report_and_never_the_requests(project, tmp_path) -> None:
    window = _window(tmp_path / "live.jsonl", 40, "FRAUD")

    report = _json(project, "monitor", "drift", "--current", window)

    path = report["report_path"]
    assert path and os.path.exists(path)
    stored = open(path, encoding="utf-8").read()
    assert "card was stolen" not in stored
    assert "FRAUD" in stored  # a class name is not customer content
    assert json.loads(stored)["contains_request_text"] is False


def test_an_unlabelled_window_limits_the_comparison_and_says_so(project, tmp_path) -> None:
    path = tmp_path / "unlabelled.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        for index in range(40):
            handle.write(json.dumps({"question": f"my card was stolen (live {index})"}) + "\n")

    report = _json(project, "monitor", "drift", "--current", str(path))

    assert "accuracy" not in {signal["name"] for signal in report["signals"]}
    assert any("no confirmed labels" in note for note in report["notes"])


def test_a_missing_window_names_the_file(project, tmp_path, capsys) -> None:
    assert main(["-C", project.root, "monitor", "drift", "--current", str(tmp_path / "nope.jsonl")]) == 1
    assert "no current window" in capsys.readouterr().err


def test_an_unknown_field_in_the_window_is_refused(project, tmp_path, capsys) -> None:
    path = tmp_path / "odd.jsonl"
    path.write_text(json.dumps({"question": "hi", "ssn": "123"}) + "\n", encoding="utf-8")

    assert main(["-C", project.root, "monitor", "drift", "--current", str(path)]) == 1
    err = capsys.readouterr().err
    assert "unknown field" in err and "ssn" in err


def test_two_labels_for_a_single_label_model_are_refused(project, tmp_path, capsys) -> None:
    path = tmp_path / "multi.jsonl"
    path.write_text(json.dumps({"question": "hi", "labels": ["A", "B"]}) + "\n", encoding="utf-8")

    assert main(["-C", project.root, "monitor", "drift", "--current", str(path)]) == 1
    assert "exactly one label" in capsys.readouterr().err


def test_an_empty_window_is_refused(project, tmp_path, capsys) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("\n", encoding="utf-8")

    assert main(["-C", project.root, "monitor", "drift", "--current", str(path)]) == 1
    assert "no requests" in capsys.readouterr().err


def test_the_thresholds_file_can_tighten_a_signal(project, tmp_path) -> None:
    window = _window(tmp_path / "live.jsonl", 40, "PAYMENTS")
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text(json.dumps({"confidence_mean_shift": 0.000001}), encoding="utf-8")

    report = _json(project, "monitor", "drift", "--current", window, "--thresholds", str(thresholds))

    assert report["thresholds"]["confidence_mean_shift"] == 0.000001


def test_an_unknown_threshold_name_is_refused(project, tmp_path, capsys) -> None:
    window = _window(tmp_path / "live.jsonl", 40, "FRAUD")
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text(json.dumps({"confidence": 0.2}), encoding="utf-8")

    assert (
        main(["-C", project.root, "monitor", "drift", "--current", window, "--thresholds", str(thresholds)])
        == 1
    )
    assert "unknown threshold" in capsys.readouterr().err


def test_the_command_does_not_write_when_asked_not_to(project, tmp_path) -> None:
    window = _window(tmp_path / "live.jsonl", 40, "FRAUD")
    before = os.path.exists(os.path.join(project.artifacts_dir, "drift.json"))

    report = _json(project, "monitor", "drift", "--current", window, "--no-write")

    assert report["report_path"] is None
    assert os.path.exists(os.path.join(project.artifacts_dir, "drift.json")) == before


def test_the_text_report_says_no_text_is_stored(project, tmp_path, capsys) -> None:
    window = _window(tmp_path / "live.jsonl", 40, "FRAUD")
    assert main(["-C", project.root, "monitor", "drift", "--current", window]) == 0
    out = capsys.readouterr().out
    assert "No request text is stored" in out
    assert "Recommendation:" in out


def test_status_shows_the_last_drift_verdict(project, tmp_path, capsys) -> None:
    window = _window(tmp_path / "live.jsonl", 40, "FRAUD")
    _json(project, "monitor", "drift", "--current", window)

    status = _json(project, "status")

    assert status["drift"]["recommendation"] in {"investigate", "retrain"}
    assert main(["-C", project.root, "status"]) == 0
    out = capsys.readouterr().out
    assert "Drift:" in out
    assert "reference vs" in out
