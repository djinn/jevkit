"""``jevkit quickstart``: one command, one honest report (SPECS.md §21).

The point of these tests is the report, not the model. A synthetic dataset that
the reference encoder can separate only proves the pipeline runs end to end; the
numbers are not interesting. What is interesting, and what a customer reads:

* the "before" figure is measured on this dataset, not quoted from a datasheet;
* the report says the run used the reference encoder, not UltraBERT;
* a run that fails to beat the baseline says so, and does not quietly drop the
  comparison;
* a deployment collision is reported without discarding a valid training result.
"""

from __future__ import annotations

import csv
import json
import os
import socket

import pytest

from jevkit_contracts.records import DecisionExample
from jevkit.cli.main import main
from jevkit.cli.paths import ProjectPaths
from jevkit.cli.quickstart import (
    QuickstartError,
    QuickstartResult,
    majority_baseline,
    render_report,
    run_quickstart,
)
from jevkit.training.metrics import accuracy, macro_f1

LABELS = ("FRAUD", "PAYMENTS", "GENERAL_SUPPORT")
PHRASES = {
    "FRAUD": ("my credit card was stolen", "unrecognised transaction on my account"),
    "PAYMENTS": ("my card payment was declined at the store", "the transfer has not arrived"),
    "GENERAL_SUPPORT": ("how do i reset my password", "the app crashes when i log in"),
}


def _write_csv(path, per_label: int = 20, labels=LABELS) -> str:
    rows = []
    for label in labels:
        phrases = PHRASES[label]
        for index in range(per_label):
            rows.append(
                {"question": f"{phrases[index % len(phrases)]} (ref {index})", "label": label}
            )
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question", "label"])
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


def _example(question: str, *labels: str) -> DecisionExample:
    return DecisionExample(id=f"ex-{question}", question=question, labels=labels)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _set_deployment_port(project: ProjectPaths, port: int) -> None:
    """Rewrite jevkit.yaml with the port under test, through the config API."""

    from dataclasses import replace

    from jevkit.config import DeploymentSection, load_config, save_config

    config = load_config(project.config)
    save_config(replace(config, deployment=DeploymentSection(port=port)), project.config)


# -- the measured baseline -------------------------------------------------
def test_the_baseline_is_the_most_frequent_training_label():
    train = [
        _example("a", "FRAUD"),
        _example("b", "FRAUD"),
        _example("c", "PAYMENTS"),
    ]
    validation = [
        _example("a", "FRAUD"),
        _example("b", "PAYMENTS"),
        _example("c", "PAYMENTS"),
        _example("d", "GENERAL_SUPPORT"),
    ]

    baseline = majority_baseline(train, validation)

    assert baseline["strategy"] == "majority_class"
    assert baseline["label"] == "FRAUD"
    assert baseline["n"] == 4
    truths = ["FRAUD", "PAYMENTS", "PAYMENTS", "GENERAL_SUPPORT"]
    predictions = ["FRAUD"] * 4
    assert baseline["accuracy"] == round(accuracy(truths, predictions), 6)
    assert baseline["macro_f1"] == round(macro_f1(truths, predictions), 6)


def test_a_tie_picks_the_alphabetically_first_label():
    # Deterministic rather than dependent on dict insertion order: two runs over
    # the same file must print the same "before" number.
    train = [_example("a", "ZEBRA"), _example("b", "ALPHA")]
    baseline = majority_baseline(train, [_example("c", "ZEBRA")])
    assert baseline["label"] == "ALPHA"


def test_the_baseline_refuses_splits_it_cannot_score():
    # A DecisionExample always carries a label, but a split loaded from a file
    # is not obliged to, so the guard is tested against the shape it protects.
    class Unlabelled:
        question = "a"
        labels: tuple[str, ...] = ()

    with pytest.raises(QuickstartError, match="no labels"):
        majority_baseline([Unlabelled()], [_example("b", "FRAUD")])
    with pytest.raises(QuickstartError, match="no labelled examples"):
        majority_baseline([_example("a", "FRAUD")], [Unlabelled()])


# -- the whole journey -----------------------------------------------------
def test_quickstart_runs_from_a_data_file_to_a_verified_bundle(tmp_path, capsys):
    source = _write_csv(tmp_path / "claims.csv")
    project = tmp_path / "proj"

    assert main(["quickstart", "--data", source, "--directory", str(project)]) == 0

    out = capsys.readouterr().out
    assert "# Training results" in out
    assert "## Before training" in out
    assert "## After training" in out
    assert "Macro-F1, majority-class baseline on validation" in out
    assert "bundle verified: yes" in out
    assert "External data transfer: **0 bytes**" in out

    paths = ProjectPaths(str(project))
    assert os.path.exists(paths.config)
    assert os.path.exists(paths.dataset_manifest)
    assert os.path.exists(os.path.join(project, "dist", "model_manifest.json"))

    with open(os.path.join(paths.artifacts_dir, "quickstart.json"), encoding="utf-8") as handle:
        stored = json.load(handle)

    assert stored["success"] is True
    steps = {step["step"]: step["status"] for step in stored["steps"]}
    assert steps["doctor"] in {"READY", "LIMITED"}
    assert steps["baseline"] == "measured"
    assert steps["train"] == "trained"
    assert steps["evaluate"] == "evaluated"
    assert steps["export"] == "exported"

    report = stored["report"]
    assert report["improved"] is True
    assert report["bundle_verified"] is True
    # One digit of rounding is not a claim: the report stores what was measured.
    assert 0.0 <= report["baseline"]["macro_f1"] <= 1.0
    assert 0.0 <= report["validation"]["macro_f1"] <= 1.0
    assert report["improvement_points"] == round(
        (report["validation"]["macro_f1"] - report["baseline"]["macro_f1"]) * 100, 2
    )
    assert report["external_data_transfer_bytes"] == 0
    assert report["test_examples"] > 0


def test_the_report_does_not_claim_a_measurement_it_did_not_make(tmp_path, capsys):
    source = _write_csv(tmp_path / "claims.csv")
    project = tmp_path / "proj"

    assert main(["quickstart", "--data", source, "--directory", str(project)]) == 0
    out = capsys.readouterr().out

    assert "not UltraBERT" in out
    assert "Every number above was measured on this machine and this dataset" in out
    assert "## What this report does not say" in out
    # The compiler is experimental, so there is no knowledge row rather than a
    # row that silently does nothing.
    assert "no knowledge-augmented row is reported" in out

    with open(ProjectPaths(str(project)).artifacts_dir + "/quickstart.json", encoding="utf-8") as h:
        report = json.load(h)["report"]
    assert report["knowledge"]["included"] is False
    assert "§17.2" in report["knowledge"]["reason"]
    assert any("not UltraBERT" in warning for warning in report["warnings"])


def test_a_small_dataset_is_below_the_profile_floor_and_says_so(tmp_path, capsys):
    # 36 examples is below the quickstart profile's 50-example floor. The run
    # still completes - refusing would leave a customer with no pipeline at all -
    # but the numbers are labelled unstable.
    source = _write_csv(tmp_path / "small.csv", per_label=12)
    project = tmp_path / "proj"

    assert main(["quickstart", "--data", source, "--directory", str(project)]) == 0
    out = capsys.readouterr().out
    assert "below the quickstart profile's 50-example floor" in out


def test_conflicting_labels_are_surfaced_before_they_cap_accuracy(tmp_path, capsys):
    path = tmp_path / "conflicted.csv"
    rows = []
    for label in LABELS:
        for index in range(20):
            rows.append({"question": f"{PHRASES[label][0]} (ref {index})", "label": label})
    # One question, filed under two labels. Import keeps both rows on purpose:
    # deleting one would hide the ceiling this puts on accuracy.
    rows.append({"question": "my card was stolen", "label": "FRAUD"})
    rows.append({"question": "my card was stolen", "label": "PAYMENTS"})
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question", "label"])
        writer.writeheader()
        writer.writerows(rows)

    assert main(["quickstart", "--data", str(path), "--directory", str(tmp_path / "proj")]) == 0
    out = capsys.readouterr().out
    assert "identical questions carry different labels" in out


def test_a_run_that_does_not_beat_the_baseline_is_reported_not_hidden(tmp_path, monkeypatch):
    """The comparison is the product. If the model cannot clear the floor, say so."""

    from jevkit.cli import quickstart

    perfect_floor = {
        "strategy": "majority_class",
        "label": "FRAUD",
        "accuracy": 1.0,
        "macro_f1": 1.0,
        "n": 6,
    }
    monkeypatch.setattr(quickstart, "majority_baseline", lambda train, validation: perfect_floor)

    source = _write_csv(tmp_path / "claims.csv")
    project = str(tmp_path / "proj")
    result = run_quickstart(project, data=source)

    assert result.success is True
    report = result.report
    assert report["improved"] is False
    assert report["improvement_points"] <= 0
    assert any("did not beat the majority-class baseline" in warning for warning in report["warnings"])

    text = render_report(result)
    assert "did not beat the majority-class baseline" in text
    assert "not more epochs" in text
    # A complete report, not a partial one: the customer still gets the split table.
    assert "| Test |" in text


def test_json_output_and_the_text_report_describe_one_run(tmp_path, capsys):
    source = _write_csv(tmp_path / "claims.csv")
    project = tmp_path / "proj"

    assert main(["quickstart", "--data", source, "--directory", str(project), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["success"] is True
    with open(ProjectPaths(str(project)).artifacts_dir + "/quickstart.json", encoding="utf-8") as h:
        stored = json.load(h)
    assert payload["report"] == stored["report"]

    assert main(["-C", str(project), "quickstart", "--data", source]) == 0
    text = capsys.readouterr().out
    reported = payload["report"]["validation"]["macro_f1"]
    assert f"{reported:.4f}" in text


def test_quickstart_without_a_readable_data_file_fails_with_a_direction(tmp_path, capsys):
    assert main(["quickstart", "--data", str(tmp_path / "nope.csv"), "--directory", str(tmp_path / "p")]) == 1
    captured = capsys.readouterr()
    assert "no such file" in captured.err
    assert not os.path.exists(tmp_path / "p" / "dist")


def test_an_existing_project_is_reused_rather_than_overwritten(tmp_path, capsys):
    project = tmp_path / "claims"
    assert main(["init", "claims", "--directory", str(project)]) == 0
    capsys.readouterr()

    source = _write_csv(tmp_path / "claims.csv")
    assert main(["quickstart", "--data", source, "--directory", str(project)]) == 0
    out = capsys.readouterr().out
    assert "using existing project" in out

    with open(ProjectPaths(str(project)).config, encoding="utf-8") as handle:
        config = handle.read()
    assert 'name: "claims"' in config


def test_the_project_root_flag_is_honoured(tmp_path, monkeypatch, capsys):
    """`-C proj quickstart` must write into proj, not into the shell's cwd."""

    workdir = tmp_path / "shell"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    source = _write_csv(tmp_path / "claims.csv")
    project = tmp_path / "elsewhere"

    assert main(["-C", str(project), "quickstart", "--data", source]) == 0

    assert os.path.exists(project / "jevkit.yaml")
    assert os.path.exists(project / "artifacts" / "quickstart.json")
    assert not (workdir / "jevkit.yaml").exists()
    assert not (workdir / "model").exists()
    assert "Training results" in capsys.readouterr().out


# -- deployment ------------------------------------------------------------
def test_deploy_starts_the_api_and_proves_it_answers(tmp_path):
    port = _free_port()
    project = tmp_path / "proj"
    source = _write_csv(tmp_path / "claims.csv")
    assert main(["init", "claims", "--directory", str(project)]) == 0
    _set_deployment_port(ProjectPaths(str(project)), port)

    result = run_quickstart(
        str(project), data=source, deploy=True, serve_seconds=0.2
    )

    assert result.success is True
    deployment = result.report["deployment"]
    assert "error" not in deployment
    assert deployment["url"] == f"http://127.0.0.1:{port}"
    assert deployment["health_status"] == 200
    assert deployment["smoke_decision_status"] == 200
    # No token on loopback; the string says so rather than implying protection.
    assert deployment["auth"].startswith("disabled")


def test_a_port_collision_does_not_discard_the_training_result(tmp_path):
    """The most likely failure is the last step, and it must not erase the first nine."""

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        port = occupied.getsockname()[1]

        project = tmp_path / "proj"
        source = _write_csv(tmp_path / "claims.csv")
        assert main(["init", "claims", "--directory", str(project)]) == 0
        _set_deployment_port(ProjectPaths(str(project)), port)

        result = run_quickstart(str(project), data=source, deploy=True, serve_seconds=0.2)

    assert result.success is True
    assert result.report["bundle_verified"] is True
    deployment = result.report["deployment"]
    assert deployment["url"] is None
    assert "Address already in use" in deployment["error"]

    text = render_report(result)
    assert "The model was exported but the API could not start" in text
    # The training numbers survive the deployment failure.
    assert "## After training" in text


# -- the run that cannot start ---------------------------------------------
def test_a_blocked_machine_reports_why_instead_of_measuring_anyway(tmp_path, monkeypatch):
    from jevkit.cli import quickstart

    class Blocked:
        status = "NOT_READY"
        accelerator = "CPU"
        ram_gb = 4
        notes = ("4 GB RAM is below the 16 GB reference workload",)

    monkeypatch.setattr(quickstart, "collect_diagnostics", lambda **kwargs: Blocked())

    result = run_quickstart(str(tmp_path / "proj"), data=str(tmp_path / "unused.csv"))

    assert result.success is False
    assert result.to_dict()["report"]["blocked"] == list(Blocked.notes)
    text = render_report(result)
    assert "did not complete" in text
    assert "below the 16 GB reference workload" in text


def test_a_successful_result_serialises_to_plain_types(tmp_path):
    from jevkit.cli import quickstart

    result = QuickstartResult(project=str(tmp_path))
    result.step("doctor", "READY", "CPU")
    payload = result.to_dict()
    assert payload == {
        "project": str(tmp_path),
        "success": False,
        "steps": [{"step": "doctor", "status": "READY", "detail": "CPU"}],
        "report": {},
    }
    assert json.loads(json.dumps(payload)) == payload
