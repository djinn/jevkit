"""JEV-037: the checks that stop a collapsed model being reported as a good one.

The scenario in these tests is the one that happened: three balanced classes,
21 held-out examples, and a model that never predicted one of them while its
training loss fell. The diagnostics exist so that run fails instead of producing
a table somebody quotes.
"""

from __future__ import annotations

import importlib
import json

import pytest

from jevkit.calibration.diagnostics import (
    FAIL,
    WARN,
    DiagnosticThresholds,
    Finding,
    diagnose_classes,
    diagnose_training,
    failing,
    render_findings,
)
from jevkit.cli.main import main as cli_main

cli_module = importlib.import_module("jevkit.cli.main")
"""The submodule, not ``jevkit.cli.main``: the package re-exports the *function*
under that name, so monkeypatching the dotted string hits the function."""
from jevkit.training.trainer import EpochStats, TrainingHistory

# The observed failure, verbatim in shape: 7 examples per class, none predicted
# as GENERAL_SUPPORT, 14 of 21 sent to PAYMENTS.
TRUTHS = ["GENERAL_SUPPORT"] * 7 + ["PAYMENTS"] * 7 + ["FRAUD"] * 7
COLLAPSED = ["PAYMENTS"] * 14 + ["FRAUD"] * 7


def test_a_silent_class_fails_the_run() -> None:
    findings = diagnose_classes(TRUTHS, COLLAPSED)
    silent = [finding for finding in findings if finding.code == "SILENT_CLASS"]
    assert len(silent) == 1
    assert silent[0].severity == FAIL
    assert "GENERAL_SUPPORT" in silent[0].message
    assert "7 evaluation examples" in silent[0].message
    assert silent[0].evidence["predicted_as"] == {"PAYMENTS": 7}
    assert failing(findings) is True


def test_a_small_class_is_not_accused_of_collapsing() -> None:
    # Three examples of a class are not enough to distinguish collapse from luck,
    # and a check that fires on luck gets switched off.
    truths = ["A"] * 20 + ["B"] * 20 + ["C"] * 3
    predictions = ["A"] * 20 + ["B"] * 20 + ["A"] * 3
    codes = [finding.code for finding in diagnose_classes(truths, predictions)]
    assert "SILENT_CLASS" not in codes


def test_a_balanced_run_produces_no_findings() -> None:
    assert diagnose_classes(TRUTHS, TRUTHS) == ()
    assert render_findings(()) == "no class-collapse or divergence findings"


def test_lopsided_predictions_are_a_warning_not_a_failure() -> None:
    truths = ["A"] * 10 + ["B"] * 10 + ["C"] * 10
    predictions = ["A"] * 26 + ["B"] * 2 + ["C"] * 2
    findings = diagnose_classes(truths, predictions)
    lopsided = [finding for finding in findings if finding.code == "LOP_SIDED_PREDICTIONS"]
    assert len(lopsided) == 1
    assert lopsided[0].severity == WARN
    assert lopsided[0].evidence["share"] == pytest.approx(26 / 30)
    assert failing(findings) is False


def test_a_two_class_problem_may_legitimately_favour_one_answer() -> None:
    truths = ["YES"] * 50 + ["NO"] * 50
    predictions = ["YES"] * 90 + ["NO"] * 10
    codes = [finding.code for finding in diagnose_classes(truths, predictions)]
    assert "LOP_SIDED_PREDICTIONS" not in codes


def test_a_critical_class_below_its_floor_fails() -> None:
    truths = ["FRAUD"] * 10 + ["PAYMENTS"] * 10
    predictions = ["FRAUD"] * 6 + ["PAYMENTS"] * 14
    thresholds = DiagnosticThresholds(critical_classes=("FRAUD",), min_critical_recall=0.9)
    findings = diagnose_classes(truths, predictions, thresholds=thresholds)
    critical = [finding for finding in findings if finding.code == "CRITICAL_RECALL"]
    assert len(critical) == 1
    assert critical[0].severity == FAIL
    assert "60%" in critical[0].message
    assert critical[0].evidence["threshold"] == 0.9


def test_a_critical_class_with_no_examples_is_reported_not_passed() -> None:
    thresholds = DiagnosticThresholds(critical_classes=("FRAUD",))
    findings = diagnose_classes(["A"] * 10, ["A"] * 10, thresholds=thresholds)
    codes = {finding.code: finding.severity for finding in findings}
    assert codes["CRITICAL_CLASS_NOT_EVALUATED"] == WARN


def test_an_abstention_cannot_fill_a_silent_class() -> None:
    truths = ["A"] * 7 + ["B"] * 7
    predictions = ["<abstained>"] * 14
    findings = diagnose_classes(truths, predictions)
    assert len([finding for finding in findings if finding.code == "SILENT_CLASS"]) == 2


def test_findings_carry_numbers_a_reader_can_check() -> None:
    for finding in diagnose_classes(TRUTHS, COLLAPSED):
        payload = finding.to_dict()
        assert payload["code"] and payload["message"]
        assert isinstance(payload["evidence"], dict)
        assert payload["evidence"], "a finding without evidence is a claim"


# -- the training curve -------------------------------------------------------
def _history(rows: list[tuple[int, float, float]]) -> TrainingHistory:
    return TrainingHistory(
        epochs=[
            EpochStats(
                epoch=epoch,
                train_loss=loss,
                validation_macro_f1=f1,
                validation_accuracy=f1,
                seconds=0.1,
            )
            for epoch, loss, f1 in rows
        ],
        best_epoch=2,
        best_validation_macro_f1=max(row[2] for row in rows),
    )


def test_memorisation_fails_as_validation_divergence() -> None:
    history = _history([(1, 0.9, 0.55), (2, 0.4, 0.72), (3, 0.015, 0.52)])
    findings = diagnose_training(history)
    divergence = [finding for finding in findings if finding.code == "VALIDATION_DIVERGENCE"]
    assert len(divergence) == 1
    assert divergence[0].severity == FAIL
    assert divergence[0].evidence["best_epoch"] == 2
    assert divergence[0].evidence["last_epoch"] == 3
    assert failing(findings) is True


def test_a_curve_that_improves_throughout_is_quiet() -> None:
    history = _history([(1, 0.9, 0.55), (2, 0.5, 0.7), (3, 0.3, 0.8)])
    history.best_epoch = 3
    assert diagnose_training(history) == ()


def test_falling_loss_with_flat_validation_is_not_called_divergence() -> None:
    history = _history([(1, 0.9, 0.7), (2, 0.4, 0.71), (3, 0.2, 0.705)])
    codes = {finding.code for finding in diagnose_training(history)}
    assert "VALIDATION_DIVERGENCE" not in codes


def test_the_shipped_epoch_is_named_when_it_is_not_the_last() -> None:
    history = _history([(1, 0.9, 0.6), (2, 0.4, 0.8), (3, 0.3, 0.7)])
    history.best_epoch = 2
    findings = diagnose_training(history)
    best = [finding for finding in findings if finding.code == "BEST_EPOCH_NOT_LAST"]
    assert best and best[0].severity == WARN
    assert "epoch 2" in best[0].message


def test_a_single_epoch_has_no_curve_to_diagnose() -> None:
    assert diagnose_training(_history([(1, 0.5, 0.6)])) == ()


# -- the wiring ---------------------------------------------------------------
def test_evaluate_exits_non_zero_when_a_class_collapsed(monkeypatch, tmp_path, capsys) -> None:
    collapsed_report = {
        "split": "test",
        "n": 21,
        "skipped_examples": 0,
        "answered": 21,
        "abstained": 0,
        "coverage": 1.0,
        "accuracy": 0.66,
        "selective_accuracy": 0.66,
        "selective_risk": 0.33,
        "macro_f1": 0.44,
        "ece": 0.2,
        "brier": 0.3,
        "per_class": {},
        "confusion": {},
        "latency_p50_ms": 1.0,
        "latency_p95_ms": 2.0,
        "latency_p99_ms": 3.0,
        "reason_codes": {},
        "notes": [],
        "warnings": [],
        "findings": [
            Finding(
                code="SILENT_CLASS",
                severity=FAIL,
                message="GENERAL_SUPPORT has 7 evaluation examples and received no predictions",
            ).to_dict()
        ],
        "verdict": "fail",
        "dataset": str(tmp_path),
        "model_version": "jevkit-test",
        "encoder": {},
        "calibration": {},
    }
    monkeypatch.setattr(cli_module, "evaluate_split", lambda *a, **k: dict(collapsed_report))
    assert cli_main(["evaluate"]) == 1
    out = capsys.readouterr().out
    assert "Diagnostics (JEV-037)" in out
    assert "SILENT_CLASS" in out
    assert "Verdict: fail" in out


def test_allow_findings_changes_the_exit_code_not_the_report(monkeypatch, tmp_path, capsys) -> None:
    report = {
        "split": "test", "n": 1, "skipped_examples": 0, "answered": 1, "abstained": 0,
        "coverage": 1.0, "accuracy": 1.0, "selective_accuracy": 1.0, "selective_risk": 0.0,
        "macro_f1": 1.0, "ece": 0.0, "brier": 0.0, "per_class": {}, "confusion": {},
        "latency_p50_ms": None, "latency_p95_ms": None, "latency_p99_ms": None,
        "reason_codes": {}, "notes": [], "warnings": [],
        "findings": [Finding(code="X", severity=FAIL, message="boom").to_dict()],
        "verdict": "fail", "dataset": str(tmp_path), "model_version": "v",
        "encoder": {}, "calibration": {},
    }
    monkeypatch.setattr(cli_module, "evaluate_split", lambda *a, **k: dict(report))
    assert cli_main(["evaluate", "--allow-findings"]) == 0


def test_evaluate_json_carries_the_verdict(monkeypatch, tmp_path, capsys) -> None:
    report = {
        "split": "test", "n": 1, "skipped_examples": 0, "answered": 1, "abstained": 0,
        "coverage": 1.0, "accuracy": 1.0, "selective_accuracy": 1.0, "selective_risk": 0.0,
        "macro_f1": 1.0, "ece": 0.0, "brier": 0.0, "per_class": {}, "confusion": {},
        "latency_p50_ms": None, "latency_p95_ms": None, "latency_p99_ms": None,
        "reason_codes": {}, "notes": [], "warnings": [], "findings": [],
        "verdict": "pass", "dataset": str(tmp_path), "model_version": "v",
        "encoder": {}, "calibration": {},
    }
    monkeypatch.setattr(cli_module, "evaluate_split", lambda *a, **k: dict(report))
    assert cli_main(["evaluate", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "pass"
    assert payload["findings"] == []
