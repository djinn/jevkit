"""Leaderboards and Pareto fronts (SPECS.md §10.1).

The tests are mostly about what the board refuses to do: mix evaluation modes,
rank an under-measured run as official, place a front across two machines, or hide
an unofficial entry so the board looks complete.
"""

from __future__ import annotations

import json

import pytest

from jevkit_bench.cli import main
from jevkit_bench.leaderboard import (
    OBJECTIVES,
    TRACKS,
    TRACK_GUIDANCE,
    Leaderboard,
    LeaderboardEntry,
    LeaderboardError,
    entry_from_result,
)


def _result(
    *,
    name: str = "jevkit",
    version: str = "1.0",
    macro_f1: float = 0.8,
    p95: float = 20.0,
    repeats: int = 3,
    seed: int | None = 42,
    digest: str = "abc123",
    interval: tuple[float, float] | None = (0.7, 0.9),
    hardware: dict | None = None,
) -> dict:
    return {
        "dataset": {"id": "local", "sha256": digest, "split": "test", "examples": 100},
        "model": {"name": name, "version": version},
        "config": {"repeats": repeats, "seed": seed},
        "headline": {"macro_f1": macro_f1, "latency_p95_ms": p95},
        "aggregate": {"accuracy": macro_f1},
        "accuracy_interval": {"low": interval[0], "high": interval[1]} if interval else {},
        "hardware": hardware
        or {"platform": "linux", "cpu_count": 8, "ram_gb": 16.0, "gpu": None},
    }


def _entry(name: str, quality: float, **kwargs) -> LeaderboardEntry:
    defaults = dict(
        model=name,
        version=kwargs.pop("version", "1.0"),
        track=kwargs.pop("track", "supervised"),
        quality=quality,
        quality_metric="macro_f1",
        dataset_id="local",
        dataset_sha256=kwargs.pop("digest", "abc123"),
        seed=42,
        repeats=3,
        quality_interval=(quality - 0.05, quality + 0.05),
        latency_p95_ms=kwargs.pop("p95", 10.0),
        memory_mb=kwargs.pop("memory_mb", 100.0),
        cost_per_1k=kwargs.pop("cost", None),
        currency=kwargs.pop("currency", None),
        hardware=kwargs.pop("hardware", "linux / 8 / 16.0 / none"),
        source=kwargs.pop("source", ""),
        unofficial_reason=kwargs.pop("unofficial_reason", None),
    )
    return LeaderboardEntry(**{**defaults, **kwargs})


# -- the boards ------------------------------------------------------------
def test_the_five_tracks_are_separate_and_described() -> None:
    assert TRACKS == ("zero_shot", "supervised", "knowledge_augmented", "streaming", "hardware_efficiency")
    assert set(TRACK_GUIDANCE) == set(TRACKS)
    assert all(TRACK_GUIDANCE[track] for track in TRACKS)


def test_a_zero_shot_result_cannot_be_filed_as_supervised() -> None:
    """The track is a claim about how the model was produced, so it is explicit."""

    with pytest.raises(LeaderboardError, match="unknown track"):
        entry_from_result(_result(), track="fine_tuned")


def test_a_result_without_a_dataset_digest_is_refused() -> None:
    payload = _result()
    payload["dataset"].pop("sha256")

    with pytest.raises(LeaderboardError, match="sha256"):
        entry_from_result(payload, track="supervised")


def test_the_board_keeps_tracks_apart() -> None:
    board = Leaderboard()
    board.add(entry_from_result(_result(macro_f1=0.91), track="supervised"))
    board.add(entry_from_result(_result(macro_f1=0.55), track="zero_shot"))

    assert [entry.model for entry in board.board("supervised")] == ["jevkit"]
    assert [entry.track for entry in board.board("zero_shot")] == ["zero_shot"]
    assert board.tracks() == ["zero_shot", "supervised"]


def test_a_board_is_ordered_by_quality_then_latency() -> None:
    board = Leaderboard()
    board.add(_entry("slow", 0.8, p95=90.0))
    board.add(_entry("fast", 0.8, p95=10.0))
    board.add(_entry("best", 0.9, p95=50.0))

    assert [entry.model for entry in board.board("supervised")] == ["best", "fast", "slow"]


# -- §10.2 official runs ---------------------------------------------------
def test_one_repeat_is_listed_as_unofficial_with_the_reason() -> None:
    entry = entry_from_result(_result(repeats=1), track="supervised")
    assert entry.official is False
    assert "1 repeat" in entry.unofficial_reason
    assert "§10.2" in entry.unofficial_reason


def test_a_missing_interval_or_seed_is_unofficial_too() -> None:
    no_interval = entry_from_result(_result(interval=None), track="supervised")
    no_seed = entry_from_result(_result(seed=None), track="supervised")
    assert "confidence interval" in no_interval.unofficial_reason
    assert "seed" in no_seed.unofficial_reason


def test_official_only_hides_rather_than_drops_silently() -> None:
    board = Leaderboard()
    board.add(entry_from_result(_result(name="solid"), track="supervised"))
    board.add(entry_from_result(_result(name="hasty", repeats=1), track="supervised"))

    assert len(board.board("supervised")) == 2
    assert [entry.model for entry in board.board("supervised", official_only=True)] == ["solid"]

    text = board.render()
    assert "hasty" in text
    assert "unofficial" in text


# -- Pareto fronts ---------------------------------------------------------
def test_a_dominated_entry_is_not_on_the_front() -> None:
    board = Leaderboard()
    board.add(_entry("dominated", 0.70, p95=50.0))
    board.add(_entry("better", 0.80, p95=20.0))

    front = board.pareto_front("supervised")
    assert [entry.model for entry in front] == ["better"]


def test_a_trade_off_keeps_both_entries() -> None:
    board = Leaderboard()
    board.add(_entry("accurate-slow", 0.90, p95=80.0))
    board.add(_entry("quick-cheap", 0.80, p95=10.0))

    front = board.pareto_front("supervised")
    assert [entry.model for entry in front] == ["accurate-slow", "quick-cheap"]


def test_equal_entries_do_not_dominate_each_other() -> None:
    board = Leaderboard()
    board.add(_entry("twin-a", 0.8, p95=10.0))
    board.add(_entry("twin-b", 0.8, p95=10.0))

    assert len(board.pareto_front("supervised")) == 2


def test_a_front_across_two_machines_is_refused() -> None:
    board = Leaderboard()
    board.add(_entry("laptop", 0.9, p95=10.0, hardware="darwin / 8 / 16.0 / none"))
    board.add(_entry("server", 0.8, p95=5.0, hardware="linux / 64 / 256.0 / none"))

    with pytest.raises(LeaderboardError) as excinfo:
        board.pareto_front("supervised")
    message = str(excinfo.value)
    assert "mixes hardware signatures" in message
    assert "measurements of the machines" in message


def test_a_quality_only_front_across_machines_is_allowed() -> None:
    """Quality is a property of the model; latency is a property of the machine."""

    board = Leaderboard()
    board.add(_entry("laptop", 0.9, p95=10.0, hardware="darwin"))
    board.add(_entry("server", 0.8, p95=5.0, hardware="linux"))

    front = board.pareto_front("supervised", objectives=("quality",))
    assert [entry.model for entry in front] == ["laptop"]


def test_an_unknown_objective_is_named_in_the_error() -> None:
    board = Leaderboard()
    board.add(_entry("a", 0.9))
    with pytest.raises(LeaderboardError, match="unknown objective"):
        board.pareto_front("supervised", objectives=("accuracy",))
    assert "accuracy" not in OBJECTIVES


def test_an_entry_missing_an_objective_cannot_be_on_the_front() -> None:
    board = Leaderboard()
    board.add(_entry("measured", 0.8, p95=10.0))
    board.add(_entry("unmeasured", 0.95, p95=None))

    front = board.pareto_front("supervised")
    assert [entry.model for entry in front] == ["measured"]


def test_a_front_can_be_limited_to_one_dataset() -> None:
    board = Leaderboard()
    board.add(_entry("on-a", 0.9, digest="aaa"))
    board.add(_entry("on-b", 0.95, digest="bbb"))

    front = board.pareto_front("supervised", dataset_sha256="aaa")
    assert [entry.model for entry in front] == ["on-a"]


def test_a_cost_objective_needs_a_currency() -> None:
    board = Leaderboard()
    board.add(_entry("a", 0.9, cost=0.5))
    with pytest.raises(LeaderboardError, match="currency"):
        entry_from_result(_result(), track="supervised", cost_per_1k=0.5)


def test_cost_and_latency_trade_off_is_a_front() -> None:
    board = Leaderboard()
    board.add(_entry("premium", 0.92, p95=40.0, cost=9.0, currency="AUD", track="hardware_efficiency"))
    board.add(_entry("budget", 0.88, p95=25.0, cost=1.0, currency="AUD", track="hardware_efficiency"))

    front = board.pareto_front(
        "hardware_efficiency", objectives=("quality", "latency_p95_ms", "cost_per_1k")
    )
    assert {entry.model for entry in front} == {"premium", "budget"}


# -- rendering -------------------------------------------------------------
def test_rendering_names_the_track_and_the_caveat() -> None:
    board = Leaderboard()
    board.add(entry_from_result(_result(), track="zero_shot"))
    text = board.render()
    assert "zero_shot:" in text
    assert "not folded" in text
    assert "| Model |" in text


def test_an_empty_board_says_so() -> None:
    assert "No results" in Leaderboard().render()


def test_the_json_summary_omits_a_front_it_cannot_support() -> None:
    board = Leaderboard()
    board.add(_entry("laptop", 0.9, p95=10.0, hardware="darwin"))
    board.add(_entry("server", 0.8, p95=5.0, hardware="linux"))

    summary = board.to_dict()
    assert summary["tracks"]["supervised"]["pareto"] == []
    assert summary["tracks"]["supervised"]["datasets"] == ["abc123"]


def test_the_json_summary_lists_a_supported_front() -> None:
    board = Leaderboard()
    board.add(_entry("a", 0.9, p95=10.0))
    board.add(_entry("b", 0.8, p95=5.0))
    summary = board.to_dict()
    assert summary["tracks"]["supervised"]["pareto"] == [["a", "1.0"], ["b", "1.0"]]


# -- the command -----------------------------------------------------------
def _write_report(tmp_path, name: str, **kwargs) -> str:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(_result(name=name, **kwargs)), encoding="utf-8")
    return str(path)


def test_the_command_builds_one_board_per_track(tmp_path, capsys):
    supervised = _write_report(tmp_path, "jevkit", macro_f1=0.9)
    zero_shot = _write_report(tmp_path, "keyword", macro_f1=0.6)

    assert main(["leaderboard", "--report", supervised, "--report", f"{zero_shot}=zero_shot"]) == 0
    out = capsys.readouterr().out
    assert "supervised:" in out and "zero_shot:" in out
    assert "keyword" in out and "jevkit" in out


def test_the_command_writes_a_json_board(tmp_path, capsys):
    report = _write_report(tmp_path, "jevkit")
    out = tmp_path / "board.json"

    assert main(["leaderboard", "--report", report, "--out", str(out)]) == 0
    board = json.loads(out.read_text(encoding="utf-8"))
    assert board["tracks"]["supervised"]["official"] == 1
    assert board["objectives"] == ["quality", "latency_p95_ms"]
    assert board["tracks"]["supervised"]["entries"][0]["model"] == "jevkit"


def test_the_command_names_a_missing_report(tmp_path):
    assert main(["leaderboard", "--report", str(tmp_path / "nope.json")]) == 1


def test_the_command_refuses_an_unknown_track(tmp_path):
    report = _write_report(tmp_path, "jevkit")
    assert main(["leaderboard", "--report", report, "--track", "fine_tuned"]) == 1


def test_the_command_prints_the_hardware_clash_and_keeps_the_board(tmp_path, capsys):
    one = _write_report(tmp_path, "one", hardware={"platform": "darwin", "cpu_count": 8, "ram_gb": 16.0, "gpu": None})
    two = _write_report(tmp_path, "two", hardware={"platform": "linux", "cpu_count": 64, "ram_gb": 256.0, "gpu": None})

    assert main(["leaderboard", "--report", one, "--report", two]) == 0
    streams = capsys.readouterr()
    assert "mixes hardware signatures" in streams.err
    assert "| Model |" in streams.out


def test_the_command_reports_hidden_unofficial_entries(tmp_path, capsys):
    solid = _write_report(tmp_path, "solid")
    hasty = _write_report(tmp_path, "hasty", repeats=1)

    assert main(["leaderboard", "--report", solid, "--report", hasty, "--official-only"]) == 0
    streams = capsys.readouterr()
    assert "1 unofficial entry hidden" in streams.err
    assert "hasty" not in streams.out
