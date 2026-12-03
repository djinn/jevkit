"""The §32 metrics, and the things this build refuses to put in them.

Every assertion here is about a *measurement*: a count of something that
happened, or the absence of a number that this deployment cannot measure. The
distinction matters, because a metrics endpoint that reports zero for an unknown
makes an outage look like a quiet afternoon.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import replace

import pytest

from jevkit.api import ApiConfig, DecisionApi
from jevkit.api.metrics import LATENCY_BUCKETS, MetricsRegistry, read_memory, read_training
from jevkit.training.progress import (
    PROGRESS_FILENAME,
    ProgressError,
    read_training_progress,
    write_training_progress,
)

LABELS = ["FRAUD", "PAYMENTS", "GENERAL_SUPPORT"]


@pytest.fixture
def api(bundle_directory) -> DecisionApi:
    return DecisionApi.from_bundle(bundle_directory)


def _text(api: DecisionApi) -> str:
    return api.handle("GET", "/v1/metrics").text or ""


def _value(text: str, name: str) -> str | None:
    for line in text.splitlines():
        if line.startswith(name + " ") or line.startswith(name + "{"):
            return line
    return None


# -- request volume and error rates ---------------------------------------
def test_request_volume_is_counted_per_endpoint_and_status_class():
    registry = MetricsRegistry()
    registry.record("/v1/decide", 200, 0.01)
    registry.record("/v1/decide", 200, 0.02)
    registry.record("/v1/decide", 500, 0.03)
    text = registry.render()
    assert 'jevkit_http_requests_total{endpoint="/v1/decide",status="2xx"} 2' in text
    assert 'jevkit_http_requests_total{endpoint="/v1/decide",status="5xx"} 1' in text
    assert "jevkit_http_errors_total{status=\"5xx\"} 1" in text
    assert "jevkit_http_error_ratio 0.333333" in text


def test_no_error_ratio_before_anything_has_been_served():
    # 0 errors out of 0 requests is not "no errors"; it is no denominator.
    text = MetricsRegistry().render()
    assert "jevkit_http_error_ratio" not in text
    assert "jevkit_http_errors_total" in text


# -- latency --------------------------------------------------------------
def test_latency_is_a_histogram_of_measured_requests():
    registry = MetricsRegistry()
    for seconds in (0.001, 0.02, 0.02, 0.4, 30.0):
        registry.record("/v1/decide", 200, seconds)
    text = registry.render()
    buckets = {
        line.split('le="')[1].split('"')[0]: int(line.rsplit(" ", 1)[1])
        for line in text.splitlines()
        if line.startswith("jevkit_http_request_duration_seconds_bucket")
    }
    counts = [buckets[str(edge)] for edge in LATENCY_BUCKETS]
    # cumulative: a request slower than 25 ms is also slower than 50 ms
    assert counts == sorted(counts)
    assert buckets["+Inf"] == 5
    assert buckets["0.005"] == 1
    assert buckets["0.025"] == 3
    # the 30 s request is outside every edge, so it lands in +Inf only
    assert buckets[str(LATENCY_BUCKETS[-1])] == 4
    assert "jevkit_http_request_duration_seconds_count 5" in text
    assert "jevkit_http_request_duration_seconds_max 30.0" in text


def test_a_summary_is_not_turned_into_quantiles():
    registry = MetricsRegistry()
    registry.record("/v1/decide", 200, 0.012)
    text = registry.render()
    assert "quantile=" not in text
    assert "p95" not in text and "p99" not in text


def test_the_mean_duration_is_what_was_measured():
    registry = MetricsRegistry()
    registry.record("/v1/decide", 200, 0.010)
    registry.record("/v1/decide", 200, 0.030)
    snapshot = registry.snapshot()
    assert snapshot["request_duration_seconds"]["mean"] == 0.02
    assert math.isclose(
        snapshot["request_duration_seconds"]["mean"], 0.02, rel_tol=0, abs_tol=1e-9
    )


# -- abstention, classes, versions ---------------------------------------
def test_abstention_rate_and_class_distribution_come_from_the_engine(api):
    api.handle(
        "POST",
        "/v1/decide",
        json.dumps({"question": "my card was stolen", "choices": LABELS}).encode(),
    )
    text = _text(api)
    assert "jevkit_abstention_ratio" in text
    assert "jevkit_decisions_by_class_total{" in text
    assert "jevkit_model_version_total{version=" in text
    stats = api.engine.stats
    assert sum(stats.classes.values()) == stats.decisions
    assert sum(stats.versions.values()) == stats.decisions


def test_an_abstention_is_counted_as_its_own_class(api):
    engine = api.engine
    engine.calibration = replace(engine.calibration, abstention_threshold=1.01)
    response = engine.decide_text("my card was stolen", LABELS)
    assert response.abstained is True
    assert engine.stats.classes["<abstained>"] == 1
    text = _text(api)
    assert 'jevkit_decisions_by_class_total{class="<abstained>") ' not in text
    assert 'jevkit_decisions_by_class_total{class="<abstained>"} 1' in text


# -- confidence drift -----------------------------------------------------
def test_confidence_drift_is_withheld_until_two_windows_exist(api):
    engine = api.engine
    for _ in range(10):
        engine.decide_text("my card was stolen", LABELS)
    text = _text(api)
    assert "jevkit_decision_confidence_mean" in text
    assert "jevkit_decision_confidence_drift" not in text
    confidence = engine.stats.confidence_summary()
    assert confidence["drift"] is None
    assert "needs 64 decisions" in confidence["note"]


def test_confidence_drift_appears_once_both_windows_are_full(api):
    engine = api.engine
    for _ in range(64):
        engine.decide_text("my card was stolen", LABELS)
    confidence = engine.stats.confidence_summary()
    assert confidence["drift"] is not None
    assert confidence["samples"] == 64
    assert "jevkit_decision_confidence_drift" in _text(api)


def test_confidence_drift_is_a_difference_of_two_window_means(api):
    engine = api.engine
    engine.stats._recent_confidence.clear()
    engine.stats._recent_confidence.extend([0.2] * 32 + [0.4] * 32)
    confidence = engine.stats.confidence_summary()
    assert confidence["mean_previous"] == 0.2
    assert confidence["mean_recent"] == 0.4
    assert confidence["drift"] == 0.2


# -- knowledge ------------------------------------------------------------
def test_a_knowledge_lookup_that_raises_is_counted(api):
    class Exploding:
        version = 1

        def effect(self, request, scores, *, labels):  # noqa: ARG002
            raise RuntimeError("the index is unreachable")

    api.engine.knowledge = Exploding()
    with pytest.raises(RuntimeError, match="unreachable"):
        api.engine.decide_text("my card was stolen", LABELS)
    assert api.engine.stats.knowledge_lookups == 1
    assert api.engine.stats.knowledge_failures == 1
    text = _text(api)
    assert "jevkit_knowledge_lookups_total 1" in text
    assert "jevkit_knowledge_lookup_failures_total 1" in text


def test_a_successful_knowledge_lookup_is_not_a_failure(api):
    api.engine.decide_text("my card was stolen", LABELS)
    assert api.engine.stats.knowledge_failures == 0


# -- memory ---------------------------------------------------------------
def test_memory_is_reported_with_the_source_of_the_number():
    memory = read_memory()
    assert memory["source"] in {"/proc/self/statm", "getrusage.ru_maxrss"}
    assert memory["resident_bytes"] and memory["resident_bytes"] > 0
    if memory["source"] == "getrusage.ru_maxrss":
        # only a peak is available off Linux; the payload has to say so
        assert memory["peak"] is True
    text = MetricsRegistry().render()
    assert "jevkit_process_resident_memory_bytes" in text
    if memory["total_bytes"]:
        assert memory["utilization"] is not None


# -- training progress ----------------------------------------------------
def test_training_progress_is_absent_when_no_directory_is_configured():
    training = read_training(None)
    assert training["available"] is False
    assert training["progress"] is None
    assert "jevkit train" in training["reason"]
    text = MetricsRegistry().render()
    assert "jevkit_training_progress_ratio" not in text


def test_the_trainer_records_progress_beside_its_checkpoints(trained_project):
    directory = os.path.join(trained_project, "artifacts", "checkpoints")
    progress = read_training_progress(directory)
    assert progress is not None
    assert progress["epoch"] == progress["epochs"] == 2
    assert progress["complete"] is True
    assert progress["ratio"] == 1.0
    assert progress["age_seconds"] >= 0


def test_serving_reports_the_recorded_training_run(trained_project, bundle_directory):
    directory = os.path.join(trained_project, "artifacts", "checkpoints")
    api = DecisionApi.from_bundle(bundle_directory, config=ApiConfig(training_directory=directory))
    text = _text(api)
    assert "jevkit_training_progress_ratio 1.0" in text
    assert "jevkit_training_complete 1" in text
    assert "jevkit_training_progress_age_seconds" in text
    snapshot = api.metrics.snapshot(engine=api.engine, training_directory=directory)
    assert snapshot["training"]["progress"]["epochs"] == 2


def test_an_unfinished_run_reports_partial_progress(tmp_path):
    write_training_progress(str(tmp_path), epoch=1, epochs=4, train_loss=0.5)
    training = read_training(str(tmp_path))
    assert training["progress"]["ratio"] == 0.25
    assert training["progress"]["complete"] is False
    text = MetricsRegistry().render(training_directory=str(tmp_path))
    assert "jevkit_training_progress_ratio 0.25" in text
    assert "jevkit_training_complete 0" in text


def test_a_corrupt_progress_file_is_reported_rather_than_ignored(tmp_path):
    (tmp_path / PROGRESS_FILENAME).write_text("{not json", encoding="utf-8")
    training = read_training(str(tmp_path))
    assert training["available"] is True
    assert training["progress"] is None
    assert "could not be read" in training["reason"]
    # and no ratio is invented in its place
    assert "jevkit_training_progress_ratio" not in MetricsRegistry().render(
        training_directory=str(tmp_path)
    )


def test_a_progress_file_for_another_format_is_refused(tmp_path):
    (tmp_path / PROGRESS_FILENAME).write_text('{"format": "jevkit-other/9"}', encoding="utf-8")
    with pytest.raises(ProgressError, match="jevkit-training-progress/1"):
        read_training_progress(str(tmp_path))


# -- hygiene --------------------------------------------------------------
def test_label_values_are_escaped():
    registry = MetricsRegistry()
    registry.record('/v1/odd"path', 200, 0.001)
    text = registry.render()
    assert 'endpoint="/v1/odd\\"path"' in text


def test_the_metrics_text_contains_no_request_text(api):
    api.handle(
        "POST",
        "/v1/decide",
        json.dumps({"question": "my card was stolen in Lisbon", "choices": LABELS}).encode(),
    )
    text = _text(api)
    assert "Lisbon" not in text
    assert "stolen" not in text


def test_the_snapshot_is_json_serialisable_and_says_what_is_not_measured(api):
    snapshot = api.metrics.snapshot(engine=api.engine)
    json.dumps(snapshot)
    assert snapshot["contains_request_text"] is False
    assert "memory" in snapshot and "training" in snapshot
    assert snapshot["training"]["available"] is False
