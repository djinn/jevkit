from __future__ import annotations

import pytest

from jevkit_bench.metrics.operational import (
    CostModel,
    LatencySummary,
    MetricError,
    directory_footprint_mb,
    peak_rss_mb,
    percentile,
    time_calls,
)


def test_percentile_matches_linear_interpolation() -> None:
    values = [float(i) for i in range(1, 101)]
    assert percentile(values, 0.50) == pytest.approx(50.5)
    assert percentile(values, 0.95) == pytest.approx(95.05)
    assert percentile([7.0], 0.99) == 7.0


def test_percentile_rejects_bad_input() -> None:
    with pytest.raises(MetricError):
        percentile([], 0.5)
    with pytest.raises(MetricError):
        percentile([1.0], 1.5)


def test_latency_summary_reports_tail_behaviour() -> None:
    samples = [10.0] * 95 + [500.0] * 5
    summary = LatencySummary.from_samples(samples, wall_seconds=0.1)
    assert summary.count == 100
    assert summary.p50_ms == 10.0
    assert summary.p95_ms >= 10.0
    assert summary.p99_ms == pytest.approx(500.0)
    assert summary.throughput_per_second == 1000.0


def test_latency_summary_rejects_empty_series() -> None:
    with pytest.raises(MetricError):
        LatencySummary.from_samples([])


def test_time_calls_returns_one_sample_per_repeat() -> None:
    samples = time_calls(lambda: sum(range(1000)), repeats=3)
    assert len(samples) == 3
    assert all(sample >= 0 for sample in samples)
    with pytest.raises(MetricError):
        time_calls(lambda: None, repeats=0)


def test_peak_rss_is_plausible() -> None:
    assert peak_rss_mb() > 1.0


def test_directory_footprint(tmp_path) -> None:
    (tmp_path / "a.bin").write_bytes(b"x" * (512 * 1024))
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "b.bin").write_bytes(b"x" * (512 * 1024))
    assert directory_footprint_mb(str(tmp_path)) == pytest.approx(1.0, abs=1e-3)


def test_cost_model_reproduces_the_spec_economics_example() -> None:
    # SPECS.md §38 illustrative example: 1,000,000 decisions/month, $1.00 per
    # 1,000 decisions, 50 decisions/second, $0.50 per hour, 50% utilisation =
    # 11.1 hours of local compute.
    model = CostModel(
        monthly_decisions=1_000_000,
        api_price_per_1k_usd=1.0,
        local_decisions_per_second=50,
        local_hourly_cost_usd=0.50,
        utilisation=0.5,
    )
    assert model.api_monthly_usd == 1000.0
    assert model.local_monthly_usd == pytest.approx(5.56, abs=0.01)
    assert model.monthly_difference_usd == pytest.approx(994.44, abs=0.01)
    assert model.to_dict()["energy_joules_per_decision"] is None


def test_cost_model_validates_assumptions() -> None:
    with pytest.raises(MetricError):
        CostModel(
            monthly_decisions=0,
            api_price_per_1k_usd=1.0,
            local_decisions_per_second=10,
            local_hourly_cost_usd=0.1,
        ).to_dict()
    with pytest.raises(MetricError):
        CostModel(
            monthly_decisions=1000,
            api_price_per_1k_usd=1.0,
            local_decisions_per_second=10,
            local_hourly_cost_usd=0.1,
            utilisation=1.5,
        ).api_monthly_usd
