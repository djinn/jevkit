"""Frozen expectations: numbers and payload shapes that must not drift silently.

A regression suite is a statement that some outputs are part of the product. These
are: the decision payload's field set, the serialisation of a response, the scores
one seeded training run produces on one fixed dataset, and the configuration
template that every project starts from.

The goldens were produced by the code and are asserted exactly. When one of these
tests fails, the question is not "is the new number plausible?" but "did we mean to
change what a customer's saved responses mean?" - and if the answer is yes, the
golden is updated in the same commit that explains why.

Timestamps, latency and absolute paths are excluded: they differ between machines
by design, and freezing them would make the suite fail for reasons that are not
regressions.
"""

from __future__ import annotations

import csv
import json
import os

import pytest

from jevkit.cli.main import main
from jevkit.config import CONFIG_TEMPLATE, dump_yaml, load_config, parse_yaml
from jevkit.inference.engine import DecisionEngine

FROZEN_QUESTION = "my card payment was declined at the store"
FROZEN_CHOICES = ("FRAUD", "PAYMENTS", "SUPPORT")

# The exact payload this pipeline produces for FROZEN_QUESTION. Every field here
# is part of the contract a caller reads.
FROZEN_DECISION = {
    "abstained": False,
    "calculations": {},
    "confidence": 1.0,
    "decision": "PAYMENTS",
    "decision_type": "single_label",
    "evidence": [],
    "probabilities": {"FRAUD": 0.0, "PAYMENTS": 1.0, "SUPPORT": 0.0},
    "reason_codes": [],
    "request_id": "req_frozen",
    "schema_version": "1.0",
}

FROZEN_METRICS = {
    "n": 15,
    "accuracy": 1.0,
    "macro_f1": 1.0,
    "coverage": 1.0,
    "selective_accuracy": 1.0,
}

# Training is seeded, feature hashing is crc32-based and the IDF table is fitted
# on the train split only, so this is reproducible across processes and machines.
FROZEN_TEMPERATURE = 0.234985


def _write_dataset(path) -> str:
    rows = []
    for label, phrase in (
        ("PAYMENTS", "my card payment was declined"),
        ("FRAUD", "my credit card was stolen"),
        ("SUPPORT", "how do i reset my password"),
    ):
        rows += [
            {"question": f"{phrase} (ref {index})", "label": label} for index in range(25)
        ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question", "label"])
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


@pytest.fixture(scope="module")
def project(tmp_path_factory) -> str:
    root = tmp_path_factory.mktemp("regression")
    project_dir = root / "proj"
    assert main(["init", "reg", "--directory", str(project_dir)]) == 0
    source = _write_dataset(root / "data.csv")
    assert main(["-C", str(project_dir), "data", "import", source]) == 0
    assert main(["-C", str(project_dir), "data", "split"]) == 0
    assert main(["-C", str(project_dir), "train"]) == 0
    return str(project_dir)


@pytest.fixture(scope="module")
def engine(project) -> DecisionEngine:
    return DecisionEngine.from_bundle(os.path.join(project, "model"))


def test_the_decision_payload_is_what_the_contract_says(engine):
    response = engine.decide_text(FROZEN_QUESTION, FROZEN_CHOICES, request_id="req_frozen")
    payload = response.to_dict()
    # model_version carries a training timestamp and latency_ms is this machine;
    # both are excluded from the golden for the same reason: they are not
    # properties of the decision.
    payload.pop("model_version")
    payload.pop("latency_ms")

    assert payload == FROZEN_DECISION


def test_serialisation_is_stable_down_to_the_key_order(engine):
    response = engine.decide_text(FROZEN_QUESTION, FROZEN_CHOICES, request_id="req_frozen")
    first = json.dumps(response.to_dict()["probabilities"], sort_keys=True)
    second = json.dumps(
        engine.decide_text(FROZEN_QUESTION, FROZEN_CHOICES, request_id="req_frozen").to_dict()[
            "probabilities"
        ],
        sort_keys=True,
    )
    assert first == second
    # The wire format the API emits is compact, sorted and ASCII-safe.
    assert '"PAYMENTS":1.0' in first.replace(" ", "")


def test_a_response_round_trips_through_the_contract_without_changing(engine):
    from jevkit_contracts.response import DecisionResponse

    original = engine.decide_text(FROZEN_QUESTION, FROZEN_CHOICES, request_id="req_frozen")
    payload = original.to_dict()
    again = DecisionResponse.from_dict(payload)
    assert again.to_dict() == payload


def test_the_headline_metrics_of_a_seeded_run_are_frozen(project):
    from jevkit.cli.train_cmds import evaluate_split
    from jevkit.cli.paths import ProjectPaths

    report = evaluate_split(ProjectPaths(project), split="test", write=False)
    for key, expected in FROZEN_METRICS.items():
        assert report[key] == expected, f"{key}: {report[key]!r} != {expected!r}"


def test_the_calibrated_temperature_is_frozen(project, engine):
    assert round(engine.calibration.temperature, 6) == FROZEN_TEMPERATURE


def test_the_per_class_breakdown_keeps_every_class(project):
    from jevkit.cli.train_cmds import evaluate_split
    from jevkit.cli.paths import ProjectPaths

    report = evaluate_split(ProjectPaths(project), split="test", write=False)
    assert set(report["per_class"]) == set(FROZEN_CHOICES)
    assert sum(entry["support"] for entry in report["per_class"].values()) == FROZEN_METRICS["n"]


def _write(directory, text: str) -> str:
    path = os.path.join(str(directory), "jevkit.yaml")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


def test_the_configuration_template_round_trips_without_drift(tmp_path):
    """Every project starts from this template; a change to it is a change to
    every project's default behaviour and must fail this test on purpose."""

    path = tmp_path / "jevkit.yaml"
    path.write_text(CONFIG_TEMPLATE("frozen"), encoding="utf-8")

    config = load_config(str(path))
    assert config.project.name == "frozen"
    assert config.model.backbone == "reference-hashing"
    assert config.knowledge.enabled is False
    assert config.decision.calibration is True
    assert config.decision.abstention is True

    # Dump -> parse -> dump is stable, and reloading the dump produces the same
    # configuration. The dump is not byte-identical to the template: writing a
    # config spells out the defaults the template leaves implicit, which is what
    # makes a rewritten file self-describing.
    first = config.to_yaml()
    again = parse_yaml(first)
    assert dump_yaml(again) + "\n" == first
    reloaded = load_config(str(_write(tmp_path, first)))
    assert reloaded == config


def test_the_error_payload_shape_is_frozen():
    from jevkit_contracts.errors import ErrorCode, ErrorResponse
    from jevkit_contracts.validation import Issue

    response = ErrorResponse(
        code=ErrorCode.SCHEMA_VALIDATION_FAILED,
        message="request failed schema validation",
        issues=(Issue("choices", "at least two candidates are required"),),
    )
    payload = response.to_dict()
    assert payload["error"]["code"] == "SCHEMA_VALIDATION_FAILED"
    assert payload["error"]["issues"][0]["field"] == "choices"
    assert set(payload) == {"error", "schema_version"}
    assert set(payload["error"]) >= {"code", "message", "issues"}
