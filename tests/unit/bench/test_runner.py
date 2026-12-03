"""Repeated runs, bootstrap intervals and paired comparisons."""

from __future__ import annotations

import pytest

from jevkit_bench.adapters import MajorityAdapter, Prediction, build_adapter
from jevkit_bench.runners.runner import (
    RunConfig,
    aggregate_runs,
    bootstrap_interval,
    build_requests,
    compare_adapters,
    hardware_profile,
    paired_difference,
    run_benchmark,
)
from jevkit_contracts.records import DecisionExample

QUESTIONS = [
    ("my card was stolen", "FRAUD"),
    ("unrecognised transaction on my account", "FRAUD"),
    ("card payment declined at the store", "PAYMENTS"),
    ("refund not showing on my statement", "PAYMENTS"),
    ("how do i reset my password", "GENERAL_SUPPORT"),
    ("the app crashes when i log in", "GENERAL_SUPPORT"),
]


def _examples(repeats: int = 6) -> list[DecisionExample]:
    rows = QUESTIONS * repeats
    return [
        DecisionExample(id=f"e{index}", question=question, labels=(label,))
        for index, (question, label) in enumerate(rows)
    ]


def _config(**overrides) -> RunConfig:
    defaults = {"repeats": 2, "bootstrap_samples": 200, "seed": 7}
    defaults.update(overrides)
    return RunConfig(**defaults)


def test_run_benchmark_packages_the_metadata_a_report_needs():
    examples = _examples()
    result = run_benchmark(
        build_adapter("tfidf-centroid"),
        examples,
        config=_config(),
        train_examples=examples,
        dataset_id="jevkit_decision",
    )
    assert result["schema_version"] == "1.0"
    assert result["dataset"]["id"] == "jevkit_decision"
    assert result["dataset"]["examples"] == len(examples)
    assert len(result["dataset"]["sha256"]) == 64
    assert result["model"]["name"] == "tfidf-centroid"
    assert result["fitting"].startswith("fitted on")
    assert result["aggregate"]["runs"] == 2
    assert result["hardware"]["energy_joules_per_decision"] is None
    assert "no portable" in result["hardware"]["energy_note"]
    assert len(result["outcomes"]) == 2
    assert "correctness" not in result["runs"][0]


def test_abstentions_are_counted_in_accuracy_and_excluded_from_selective_numbers():
    examples = _examples()
    result = run_benchmark(build_adapter("keyword"), examples, config=_config(repeats=1))
    headline = result["headline"]
    first = result["runs"][0]
    assert first["abstained"] == first["n"]
    assert headline["accuracy"] == 0.0
    assert headline["coverage"] == 0.0
    assert headline["selective_accuracy"] is None
    assert first["calibration"]["ece"] is None


def test_deterministic_adapters_produce_identical_repeats():
    result = run_benchmark(
        build_adapter("majority"), _examples(), config=_config(repeats=3), train_examples=_examples()
    )
    assert result["aggregate"]["identical_repeats"] is True
    assert result["aggregate"]["accuracy"]["stdev"] == 0.0


def test_seed_decides_the_interval_not_the_clock():
    examples = _examples()
    first = run_benchmark(build_adapter("majority"), examples, config=_config(), train_examples=examples)
    second = run_benchmark(build_adapter("majority"), examples, config=_config(), train_examples=examples)
    assert first["accuracy_interval"] == second["accuracy_interval"]


def test_interval_brackets_the_estimate_and_shrinks_with_data():
    small = bootstrap_interval([1, 0, 1, 0], samples=500, confidence=0.95, seed=1)
    large = bootstrap_interval([1, 0] * 500, samples=500, confidence=0.95, seed=1)
    assert small["low"] <= small["estimate"] <= small["high"]
    assert (large["high"] - large["low"]) < (small["high"] - small["low"])
    with pytest.raises(ValueError, match="empty"):
        bootstrap_interval([], samples=10, confidence=0.95, seed=1)


def test_paired_difference_finds_a_clear_winner_and_calls_ties_ties():
    better = paired_difference([0] * 50, [1] * 50, samples=200, confidence=0.95, seed=3)
    assert better["difference"] == 1.0
    assert better["significant"] is True
    assert better["candidate_better"] is True

    identical = paired_difference([1, 0] * 20, [1, 0] * 20, samples=200, confidence=0.95, seed=3)
    assert identical["difference"] == 0.0
    assert identical["significant"] is False


def test_paired_difference_needs_the_same_examples():
    with pytest.raises(ValueError, match="same examples"):
        paired_difference([1, 0], [1], samples=10, confidence=0.95, seed=1)
    with pytest.raises(ValueError, match="zero examples"):
        paired_difference([], [], samples=10, confidence=0.95, seed=1)


def test_compare_adapters_pairs_against_the_baseline():
    examples = _examples()
    comparison = compare_adapters(
        {"majority": build_adapter("majority"), "centroid": build_adapter("tfidf-centroid")},
        examples,
        config=_config(repeats=1),
        train_examples=examples,
        baseline="majority",
    )
    assert comparison["baseline"] == "majority"
    assert set(comparison["comparisons"]) == {"centroid"}
    assert comparison["comparisons"]["centroid"]["difference"] > 0
    assert comparison["comparisons"]["centroid"]["significant"] is True
    assert comparison["results"]["majority"]["headline"]["accuracy"] < 1.0


def test_compare_needs_two_models_and_a_known_baseline():
    examples = _examples()
    with pytest.raises(ValueError, match="at least two"):
        compare_adapters({"only": build_adapter("majority")}, examples, train_examples=examples)
    with pytest.raises(ValueError, match="not one of the compared"):
        compare_adapters(
            {"a": build_adapter("majority"), "b": build_adapter("keyword")},
            examples,
            train_examples=examples,
            baseline="c",
        )


def test_run_configuration_is_validated():
    with pytest.raises(ValueError, match="repeats"):
        RunConfig(repeats=0)
    with pytest.raises(ValueError, match="bootstrap_samples"):
        RunConfig(bootstrap_samples=0)
    with pytest.raises(ValueError, match="confidence"):
        RunConfig(confidence=1.0)


def test_max_examples_truncates_instead_of_silently_using_everything():
    examples = _examples()
    result = run_benchmark(
        build_adapter("majority"),
        examples,
        config=_config(repeats=1, max_examples=6),
        train_examples=examples,
    )
    assert result["dataset"]["examples"] == 6


def test_requests_need_two_candidates():
    examples = [DecisionExample(id="e1", question="q", labels=("ONLY",))]
    with pytest.raises(ValueError, match="at least 2"):
        build_requests(examples, labels=("ONLY",))


def test_requests_use_the_example_candidates_when_present():
    example = DecisionExample(
        id="e1", question="q", labels=("A",), choices=("A", "B"), context="ctx"
    )
    requests = build_requests([example], labels=("A", "B", "C"))
    assert requests[0].choices == ("A", "B")
    assert requests[0].context == "ctx"
    assert requests[0].request_id == "e1"


def test_runner_measures_local_adapters_rather_than_reporting_zero():
    result = run_benchmark(
        build_adapter("majority"), _examples(), config=_config(repeats=1), train_examples=_examples()
    )
    latency = result["runs"][0]["latency_ms"]
    assert latency["p50"] is not None
    assert result["runs"][0]["throughput_per_second"] is not None


def test_aggregate_requires_runs():
    with pytest.raises(ValueError, match="zero runs"):
        aggregate_runs([])


def test_hardware_profile_is_honest_about_energy():
    profile = hardware_profile()
    assert profile["energy_joules_per_decision"] is None
    assert profile["machine"]
    assert "not reported" in profile["energy_note"]


def test_a_raising_adapter_fails_the_run():
    class Broken(MajorityAdapter):
        def predict(self, requests):
            return [
                Prediction(label="NOT_A_CHOICE", confidence=0.9,
                           probabilities={"NOT_A_CHOICE": 0.9})
                for _ in requests
            ]

    with pytest.raises(Exception, match="not one of the supplied choices"):
        run_benchmark(Broken(), _examples(), config=_config(repeats=1), train_examples=_examples())
