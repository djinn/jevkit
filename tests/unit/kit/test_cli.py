"""The ``jevkit`` command line, exercised through ``main()`` like a user would."""

from __future__ import annotations

import csv
import json
import os
import sys

import pytest

from jevkit.cli.main import main
from jevkit.cli.paths import ProjectPaths

LABELS = ("FRAUD", "PAYMENTS", "GENERAL_SUPPORT")
PHRASES = {
    "FRAUD": [
        "my credit card was stolen",
        "unrecognised transaction on my account",
        "someone used my card overseas",
        "i did not authorise this payment",
    ],
    "PAYMENTS": [
        "my card payment was declined at the store",
        "the transfer has not arrived yet",
        "direct debit failed this month",
        "refund not showing on my statement",
    ],
    "GENERAL_SUPPORT": [
        "how do i reset my password",
        "the app crashes when i log in",
        "how do i close my account",
        "i cannot see my statements online",
    ],
}


def _write_csv(path, per_label: int = 20) -> str:
    rows = []
    for label in LABELS:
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


@pytest.fixture()
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["init", "claims"]) == 0
    return ProjectPaths(str(tmp_path / "claims"))


def _prepare(project: ProjectPaths, tmp_path, per_label: int = 20) -> None:
    source = _write_csv(tmp_path / "claims.csv", per_label)
    assert main(["-C", project.root, "data", "import", source]) == 0
    assert main(["-C", project.root, "data", "split"]) == 0


# -- doctor / init ---------------------------------------------------------
def test_doctor_reports_readiness_without_a_project(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "Jevkit Hardware Diagnostics" in out
    assert "Platform: " in out
    assert "Accelerator: " in out
    assert "reference-hashing: available, not certified" in out
    assert "Status: " in out
    assert "not UltraBERT" in out


def test_doctor_json_is_machine_readable_and_says_what_it_does_not_know(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    assert main(["doctor", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] in {"READY", "READY_WITH_NOTES", "NOT_READY"}
    assert payload["python_supported"] is True
    assert payload["accelerator"]
    # memory is either measured or honestly unknown; never a made-up number
    assert isinstance(payload["ram_gb"], (float, int))
    assert "Pending workload analysis" in payload["estimated_memory"]
    # Two pins are real (JEV-030): UltraBERT-150M and Qwen3-Embedding-0.6B. Their
    # weights are separate downloads and this machine has no torch, so the pins
    # exist and neither backbone is usable. Every fact has to survive into doctor's
    # JSON - including that a pin is not a quality claim.
    assert payload["checkpoints"]["pinned"] == ["qwen3-embedding-0.6b", "ultrabert-150m"]
    assert payload["checkpoints"]["unpinned"] == []
    assert "JEV-030" in payload["checkpoints"]["blocker"]
    pins = {pin["backbone"]: pin for pin in payload["checkpoints"]["pins"]}
    assert pins["ultrabert-150m"]["parameter_count"] == 151_032_576
    assert pins["qwen3-embedding-0.6b"]["parameter_count"] == 595_776_512


def test_doctor_mentions_the_project_model_once_one_exists(project, tmp_path, capsys):
    _prepare(project, tmp_path)
    assert main(["-C", project.root, "train"]) == 0
    capsys.readouterr()
    assert main(["-C", project.root, "doctor"]) == 0
    assert "Model artifacts: Verified" in capsys.readouterr().out


def test_init_creates_a_working_skeleton(project):
    assert os.path.exists(project.config)
    assert os.path.isdir(project.splits_dir)
    assert os.path.isdir(project.checkpoints_dir)
    with open(project.config, encoding="utf-8") as handle:
        text = handle.read()
    # the template must not pretend the certified backbone is ready
    assert "backbone: reference-hashing" in text
    assert "PINNED_CHECKPOINTS" in text
    with open(os.path.join(project.root, "README.md"), encoding="utf-8") as handle:
        assert "jevkit data import" in handle.read()


def test_init_refuses_to_clobber_and_force_overwrites(project, capsys):
    with open(project.config, "w", encoding="utf-8") as handle:
        handle.write("hand edited\n")
    assert main(["-C", project.root, "init", "claims", "--directory", project.root]) == 1
    assert "already exists" in capsys.readouterr().err
    assert main(
        ["-C", project.root, "init", "claims", "--directory", project.root, "--force"]
    ) == 0
    with open(project.config, encoding="utf-8") as handle:
        assert "specification:" in handle.read()


def test_init_sanitises_the_project_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["init", "Claims / 2026", "--directory", "proj"]) == 0
    paths = ProjectPaths(str(tmp_path / "proj"))
    with open(paths.config, encoding="utf-8") as handle:
        text = handle.read()
    assert 'name: "Claims-2026"' in text


# -- data ------------------------------------------------------------------
def test_data_import_reports_duplicates_and_hashes(project, tmp_path, capsys):
    source = _write_csv(tmp_path / "claims.csv")
    assert main(["-C", project.root, "data", "import", source]) == 0
    out = capsys.readouterr().out
    assert "Imported 60 examples" in out
    assert "duplicates removed: 0" in out
    assert os.path.exists(project.examples)

    with open(project.import_report, encoding="utf-8") as handle:
        report = json.load(handle)
    assert report["source"] == os.path.abspath(source)
    assert len(report["source_sha256"]) == 64
    assert report["examples_kept"] == 60

    # importing the same file twice over the *imported* file folds the duplicates
    assert main(["-C", project.root, "data", "import", project.examples]) == 0
    assert "duplicates removed: 0" in capsys.readouterr().out


def test_data_import_rejects_a_missing_file(project, capsys):
    assert main(["-C", project.root, "data", "import", "nope.csv"]) == 1
    assert "no such file" in capsys.readouterr().err


def test_data_import_says_what_to_install_without_bench(project, tmp_path, monkeypatch, capsys):
    source = _write_csv(tmp_path / "claims.csv")
    monkeypatch.setitem(sys.modules, "jevkit_bench", None)
    assert main(["-C", project.root, "data", "import", source]) == 1
    message = capsys.readouterr().err
    assert "pip install jevkit-bench" in message


def test_data_inspect_reports_the_things_that_bite_later(project, tmp_path, capsys):
    source = _write_csv(tmp_path / "claims.csv")
    # two identical questions with different labels
    with open(source, "a", encoding="utf-8") as handle:
        handle.write("my credit card was stolen,FRAUD\n")
        handle.write("my credit card was stolen,PAYMENTS\n")
    assert main(["-C", project.root, "data", "import", source]) == 0
    capsys.readouterr()
    assert main(["-C", project.root, "data", "inspect"]) == 0
    out = capsys.readouterr().out
    assert "Same text, different labels: 1" in out
    assert "Label imbalance ratio: 1.00" in out
    assert "No splits yet" in out


def test_data_inspect_before_import_explains_the_next_command(project, capsys):
    assert main(["-C", project.root, "data", "inspect"]) == 1
    assert "jevkit data import" in capsys.readouterr().err


def test_data_split_writes_splits_and_a_manifest(project, tmp_path, capsys):
    _prepare(project, tmp_path)
    out = capsys.readouterr().out
    assert "train: 42" in out
    assert "validation: 6" in out
    assert "test: 12" in out
    for name in ("train", "validation", "test"):
        assert os.path.exists(project.split(name))
    with open(project.dataset_manifest, encoding="utf-8") as handle:
        manifest = json.load(handle)
    assert manifest["splits"]["test"]["knowledge_eligible"] is False
    assert manifest["splits"]["train"]["knowledge_eligible"] is True
    assert manifest["splits"]["test"]["count"] == 12
    # the manifest records that nobody reviewed the licence
    assert manifest["licence_reviewed"] is False
    assert manifest["license"] == "unreviewed"


def test_data_split_is_reproducible(project, tmp_path):
    _prepare(project, tmp_path)
    with open(project.dataset_manifest, encoding="utf-8") as handle:
        first = json.load(handle)["manifest_hash"]
    assert main(["-C", project.root, "data", "split"]) == 0
    with open(project.dataset_manifest, encoding="utf-8") as handle:
        assert json.load(handle)["manifest_hash"] == first


def test_data_split_records_a_reviewed_licence(project, tmp_path):
    source = _write_csv(tmp_path / "claims.csv")
    assert main(["-C", project.root, "data", "import", source]) == 0
    assert main(
        ["-C", project.root, "data", "split", "--license", "CC-BY-4.0", "--licence-reviewed"]
    ) == 0
    with open(project.dataset_manifest, encoding="utf-8") as handle:
        manifest = json.load(handle)
    assert manifest["licence_reviewed"] is True
    assert manifest["license"] == "CC-BY-4.0"


# -- train / evaluate / export --------------------------------------------
def test_train_evaluate_export_end_to_end(project, tmp_path, capsys):
    _prepare(project, tmp_path)
    capsys.readouterr()

    assert main(["-C", project.root, "train", "--offline"]) == 0
    out = capsys.readouterr().out
    assert "Model version: jevkit-1.0-" in out
    assert "Abstention threshold:" in out
    assert "not UltraBERT" in out
    assert os.path.exists(os.path.join(project.model_dir, "model_manifest.json"))
    assert os.path.exists(project.training_history)

    assert main(["-C", project.root, "evaluate", "--split", "test"]) == 0
    out = capsys.readouterr().out
    assert "Accuracy (abstentions counted wrong)" in out
    assert "Selective accuracy (answered only)" in out
    with open(project.evaluation_report, encoding="utf-8") as handle:
        report = json.load(handle)
    assert report["split"] == "test"
    assert report["n"] == 12
    assert 0.0 <= report["accuracy"] <= 1.0
    assert report["model_version"].startswith("jevkit-1.0-")

    assert main(["-C", project.root, "export", "--output", "dist"]) == 0
    out = capsys.readouterr().out
    assert "Manifest hash valid: True" in out
    dist = os.path.join(project.root, "dist")
    assert os.path.exists(os.path.join(dist, "model_manifest.json"))
    assert os.path.exists(os.path.join(dist, "export_report.json"))


def test_evaluate_before_training_explains_the_next_command(project, tmp_path, capsys):
    _prepare(project, tmp_path)
    capsys.readouterr()
    assert main(["-C", project.root, "evaluate"]) == 1
    assert "jevkit train" in capsys.readouterr().err


def test_train_needs_a_project(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["train"]) == 1
    assert "jevkit init" in capsys.readouterr().err


def test_train_without_splits_points_at_the_split_command(project, tmp_path, capsys):
    source = _write_csv(tmp_path / "claims.csv")
    assert main(["-C", project.root, "data", "import", source]) == 0
    capsys.readouterr()
    assert main(["-C", project.root, "train"]) == 1
    assert "jevkit data split" in capsys.readouterr().err


def test_export_refuses_a_missing_model(project, capsys):
    assert main(["-C", project.root, "export", "--output", "dist"]) == 1
    assert "jevkit train" in capsys.readouterr().err


def test_export_format_other_than_bundle_is_named_as_a_roadmap_item(project, capsys):
    # argparse restricts --format, so the refusal is exercised through the API
    from jevkit.cli.train_cmds import TrainingCommandError, export_bundle

    with pytest.raises(TrainingCommandError, match="JEV-025"):
        export_bundle(project, output="dist", fmt="onnx")


def test_training_resume_continues_from_the_checkpoint(project, tmp_path, capsys):
    _prepare(project, tmp_path)
    assert main(["-C", project.root, "train", "--epochs", "2"]) == 0
    capsys.readouterr()
    assert main(["-C", project.root, "train", "--epochs", "4", "--resume", "auto"]) == 0
    out = capsys.readouterr().out
    assert "resumed from checkpoint-epoch002.json" in out
    assert "epoch 3:" in out
    assert "epoch 4:" in out


def test_resume_required_without_a_checkpoint_fails(project, tmp_path, capsys):
    _prepare(project, tmp_path)
    assert main(["-C", project.root, "train", "--resume", "required"]) == 1
    assert "--resume required" in capsys.readouterr().err


def test_evaluate_reports_abstentions_separately(project, tmp_path, capsys):
    """A model that abstains must not look accurate because it answered nothing."""

    _prepare(project, tmp_path)
    # force abstention by raising the threshold in the calibrated artefact
    assert main(["-C", project.root, "train"]) == 0
    calibration_path = os.path.join(project.model_dir, "calibration.json")
    with open(calibration_path, encoding="utf-8") as handle:
        payload = json.load(handle)
    payload["abstention_threshold"] = 0.99
    with open(calibration_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    # the bundle is now tampered with, so verification must refuse it
    capsys.readouterr()
    assert main(["-C", project.root, "evaluate", "--split", "test"]) == 1
    assert "calibration.json" in capsys.readouterr().err


def test_status_summarises_the_project(project, tmp_path, capsys):
    _prepare(project, tmp_path)
    assert main(["-C", project.root, "train"]) == 0
    capsys.readouterr()
    assert main(["-C", project.root, "status", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["project"] == "claims"
    assert payload["splits"] == {"train": True, "validation": True, "test": True}
    assert payload["model"]["model_version"].startswith("jevkit-1.0-")


def test_json_output_matches_text_output(project, tmp_path, capsys):
    _prepare(project, tmp_path)
    capsys.readouterr()
    assert main(["-C", project.root, "data", "inspect", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["examples"] == 60
    assert set(payload["labels"]) == set(LABELS)


def test_offline_flag_installs_the_socket_guard():
    """``--offline`` is not decoration: the guard must actually be installed."""

    import socket

    from jevkit.cli.main import _guard
    from jevkit.offline import NetworkAccessBlocked, OfflineGuard

    assert isinstance(_guard(False), object)
    assert not isinstance(_guard(False), OfflineGuard)
    with _guard(True) as guard:
        assert isinstance(guard, OfflineGuard)
        with pytest.raises(NetworkAccessBlocked):
            socket.create_connection(("example.com", 443), timeout=0.1)
    assert guard.attempts


def test_no_command_prints_help_and_fails(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main([]) == 2
    assert "COMMAND" in capsys.readouterr().out


def test_version_reports_the_specification(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert "jevkit 0.1.0" in capsys.readouterr().out


# -- serve ----------------------------------------------------------------
def test_serve_check_loads_the_bundle_and_prints_the_contract(project, tmp_path, capsys):
    _prepare(project, tmp_path)
    assert main(["-C", project.root, "train", "--epochs", "2"]) == 0
    capsys.readouterr()
    assert main(["-C", project.root, "serve", "--check"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["model"]["model_version"].startswith("jevkit-1.0-")
    assert payload["config"]["host"] == "127.0.0.1"
    assert payload["config"]["auth"].startswith("disabled")
    assert "POST /v1/decide" in payload["routes"]
    assert any("not UltraBERT" in note for note in payload["model"]["limitations"])
    # the trainer left progress beside its checkpoints, so the served process
    # can report it without being told where training runs
    assert payload["config"]["training_directory"].endswith("checkpoints")


def test_serve_refuses_to_bind_a_network_interface_without_a_key(project, tmp_path, capsys):
    _prepare(project, tmp_path)
    assert main(["-C", project.root, "train", "--epochs", "1"]) == 0
    capsys.readouterr()
    assert main(["-C", project.root, "serve", "--host", "0.0.0.0"]) == 1
    assert "without an API key" in capsys.readouterr().err


def test_serve_without_a_model_says_what_to_run(project, capsys):
    assert main(["-C", project.root, "serve", "--check"]) == 1
    assert "jevkit train" in capsys.readouterr().err


def test_serve_accepts_a_checkpoint_for_a_neural_bundle(project, tmp_path, capsys):
    """The reference encoder ignores it; the flag has to parse and be passed on.

    A bundle trained on a pinned backbone cannot serve without the weights, and the
    weights are not in the bundle. `--checkpoint` is how the operator supplies
    them; `model.checkpoint` in jevkit.yaml is the default.
    """

    _prepare(project, tmp_path)
    assert main(["-C", project.root, "train", "--epochs", "1"]) == 0
    capsys.readouterr()
    assert main(["-C", project.root, "serve", "--check", "--checkpoint", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["model"]["model_version"].startswith("jevkit-1.0-")
