"""``jevkit backbone status`` and ``jevkit backbone verify`` (JEV-030).

The gate inside :mod:`jevkit.backbone.verification` is tested next door in
``test_backbone.py``. What is tested here is the part an operator touches: the
report, the exit code a download job branches on, and the promise that the text
output and the ``--json`` output are one dictionary.
"""

from __future__ import annotations

import hashlib
import json
import os

import pytest

from jevkit.cli.backbone_cmds import (
    BackboneCommandError,
    render_status,
    render_verification,
    run_verify,
    status_report,
)
from jevkit.cli.main import main
from jevkit.backbone.verification import (
    PINNED_CHECKPOINTS,
    ULTRA_BERT_150M,
    ArtifactPin,
    CheckpointPin,
    register_pin,
)


@pytest.fixture(autouse=True)
def _clean_pins():
    saved = dict(PINNED_CHECKPOINTS)
    PINNED_CHECKPOINTS.clear()
    yield
    PINNED_CHECKPOINTS.clear()
    PINNED_CHECKPOINTS.update(saved)


@pytest.fixture()
def pinned(tmp_path) -> str:
    files = {
        "model.safetensors": b"weights",
        "config.json": b"{}",
        "tokenizer.json": b"{}",
    }
    for name, payload in files.items():
        (tmp_path / name).write_bytes(payload)
    register_pin(
        CheckpointPin(
            backbone="ultrabert-150m",
            repository="example/checkpoint",
            revision="a" * 40,
            sha256=hashlib.sha256(b"weights").hexdigest(),
            license="apache-2.0",
            parameter_count=1_000,
            context_tokens=512,
            verified_by="test",
            verification_date="2026-12-04",
            notes="a stand-in pin, not a model",
            artifacts=tuple(
                ArtifactPin(
                    name=name,
                    sha256=hashlib.sha256(payload).hexdigest(),
                    bytes=len(payload),
                )
                for name, payload in files.items()
            ),
        )
    )
    return str(tmp_path)


# -- status -------------------------------------------------------------------
def test_status_with_no_pin_says_only_the_reference_encoder_can_load(capsys) -> None:
    assert main(["backbone", "status"]) == 0
    out = capsys.readouterr().out
    assert "no checkpoint is pinned" in out
    assert "reference-hashing" in out


def test_status_names_the_three_things_a_pin_does_not_prove(pinned, capsys) -> None:
    assert main(["backbone", "status"]) == 0
    out = capsys.readouterr().out
    assert "example/checkpoint@" in out
    assert "unverified: MPS" in out
    assert "unverified: CUDA and ROCm" in out
    assert "unverified: a fine-tuned comparison" in out
    assert "does not record a benchmark result" in out


def test_status_json_is_the_same_report(pinned, capsys) -> None:
    assert main(["backbone", "status", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["pinned"] == ["ultrabert-150m"]
    assert payload["pins"][0]["revision"] == "a" * 40
    assert payload["unverified"]
    # The text renderer is a view over this dictionary, not a second source.
    assert payload["pins"][0]["artifacts"][0]["name"] in render_status(payload)


def test_status_reports_the_real_pin_when_it_is_registered(capsys) -> None:
    register_pin(ULTRA_BERT_150M)
    assert main(["backbone", "status", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    pin = payload["pins"][0]
    assert pin["repository"] == "dmis-lab/UltraBERT-150M"
    assert pin["parameter_count"] == 151_032_576
    assert len(pin["artifacts"]) == 4


def test_the_report_never_claims_a_quality_number() -> None:
    report = status_report()
    assert "benchmark" in report["notes"]
    assert not any("F1" in item or "accuracy" in item for item in report["unverified"])


# -- verify -------------------------------------------------------------------
def test_verify_accepts_a_directory_that_matches_the_pin(pinned, capsys) -> None:
    assert main(["backbone", "verify", "--backbone", "ultrabert-150m", "--checkpoint-dir", pinned]) == 0
    out = capsys.readouterr().out
    assert "verdict: this directory is the pinned artefact" in out
    assert out.count(" ok ") == 3


def test_verify_exits_non_zero_when_one_file_is_wrong(pinned, capsys) -> None:
    with open(os.path.join(pinned, "tokenizer.json"), "wb") as handle:
        handle.write(b'{"tampered": true}')
    assert main(["backbone", "verify", "--backbone", "ultrabert-150m", "--checkpoint-dir", pinned]) == 1
    out = capsys.readouterr().out
    assert "tokenizer.json" in out and "MISMATCH" in out
    assert "not the pinned artefact (1 of 3 files differ)" in out
    assert "do not load it" in out


def test_verify_exits_non_zero_when_a_file_is_missing(pinned, capsys) -> None:
    os.remove(os.path.join(pinned, "config.json"))
    assert main(["backbone", "verify", "--backbone", "ultrabert-150m", "--checkpoint-dir", pinned]) == 1
    out = capsys.readouterr().out
    assert "config.json" in out and "missing" in out


def test_verify_reports_every_problem_in_one_run(pinned) -> None:
    os.remove(os.path.join(pinned, "config.json"))
    with open(os.path.join(pinned, "model.safetensors"), "wb") as handle:
        handle.write(b"different")
    report = run_verify(pinned, backbone="ultrabert-150m")
    assert report["ok"] is False
    assert report["missing"] == ["config.json"]
    assert report["mismatched"] == ["model.safetensors"]
    assert len(report["artifacts"]) == 3


def test_verify_json_carries_the_expected_and_actual_digests(pinned, capsys) -> None:
    assert main(["backbone", "verify", "--backbone", "ultrabert-150m", "--checkpoint-dir", pinned, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    for artifact in payload["artifacts"]:
        assert len(artifact["expected_sha256"]) == 64
        assert artifact["actual_sha256"] == artifact["expected_sha256"]


def test_verify_names_the_pin_it_compared_against(pinned) -> None:
    report = run_verify(pinned, backbone="ultrabert-150m")
    text = render_verification(report)
    assert "example/checkpoint@aaaaaaaaaaaa" in text
    assert pinned in text


def test_verify_refuses_an_unpinned_backbone(tmp_path) -> None:
    with pytest.raises(BackboneCommandError, match="no verified checkpoint pin"):
        run_verify(str(tmp_path), backbone="megabert-9b")


def test_verify_refuses_a_file_instead_of_a_directory(pinned) -> None:
    with pytest.raises(BackboneCommandError, match="not a directory"):
        run_verify(os.path.join(pinned, "model.safetensors"), backbone="ultrabert-150m")


def test_a_missing_directory_is_a_command_error_not_a_traceback(pinned, capsys) -> None:
    missing = os.path.join(pinned, "not-downloaded-yet")
    assert main(["backbone", "verify", "--backbone", "ultrabert-150m", "--checkpoint-dir", missing]) == 1
    assert "not a directory" in capsys.readouterr().err


def test_the_command_needs_a_directory_argument(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["backbone", "verify"])
    assert excinfo.value.code == 2
