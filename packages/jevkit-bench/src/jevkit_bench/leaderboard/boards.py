"""Leaderboards and Pareto fronts (SPECS.md §10.1).

Two things the specification asks for, and one thing it implies:

* **Separate boards per evaluation mode.** A zero-shot number and a fine-tuned
  number are answers to different questions; putting them in one sorted list
  invites a reader to compare them, and the model with the most training data wins
  every time in a way that says nothing about the product.
* **No single aggregate.** ``quality`` is reported as macro-F1 with its interval,
  and latency, memory and cost sit beside it rather than inside a weighted score.
  A composite index would hide exactly the trade-off a buyer needs to see.
* **Pareto efficiency, not a champion.** The front is the set of entries nothing
  else beats on every objective at once. It is usually more than one entry, which
  is the honest answer for a decision system: the cheapest model is rarely the most
  accurate, and the most accurate is rarely the cheapest.

Two refusals carry most of the value here.

An entry is *official* only when the run behind it followed §10.2: at least two
repeats, a recorded seed, and a confidence interval. An unofficial entry is listed
with the reason it is unofficial instead of being dropped, because hiding it makes
the board look complete when it is not.

Objectives measured on different hardware are not comparable, so a Pareto front
that includes latency, memory or cost refuses a mixed-hardware set. Throughput on
this laptop and throughput on that server are measurements of two machines. A
board that ranks them together is a board that ranks the hardware.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "TRACKS",
    "Leaderboard",
    "LeaderboardEntry",
    "LeaderboardError",
    "OBJECTIVES",
    "TRACK_GUIDANCE",
    "entry_from_result",
]

# §10.1 names five boards. They are not interchangeable: knowledge-augmented runs
# cite compiled facts, streaming runs are scored on a conversation, and the
# hardware board exists precisely because its numbers are not comparable with the
# others.
TRACKS: tuple[str, ...] = (
    "zero_shot",
    "supervised",
    "knowledge_augmented",
    "streaming",
    "hardware_efficiency",
)

TRACK_GUIDANCE: dict[str, str] = {
    "zero_shot": "no task-specific training; candidates supplied at call time",
    "supervised": "fitted on a labelled training split of the same task",
    "knowledge_augmented": "compiled knowledge attached; evidence cited per decision",
    "streaming": "scored over a conversation, where earlier turns are context",
    "hardware_efficiency": "latency, memory and cost per decision on named hardware",
}

# quality is maximised; the rest are minimised. cost is per 1,000 decisions in the
# currency the run declares, which is why an entry without a currency is refused a
# place on a cost-aware front.
OBJECTIVES: dict[str, str] = {
    "quality": "max",
    "latency_p95_ms": "min",
    "memory_mb": "min",
    "cost_per_1k": "min",
}

MEASURED_ON_HARDWARE = ("latency_p95_ms", "memory_mb", "cost_per_1k")

MINIMUM_OFFICIAL_REPEATS = 2


class LeaderboardError(ValueError):
    """The board cannot be built as asked; the message says what to change."""


@dataclass(frozen=True, slots=True)
class LeaderboardEntry:
    """One model's result, with the provenance that makes it comparable."""

    model: str
    version: str
    track: str
    quality: float
    quality_metric: str
    dataset_id: str
    dataset_sha256: str
    seed: int | None
    repeats: int
    quality_interval: tuple[float, float] | None
    latency_p95_ms: float | None
    memory_mb: float | None
    cost_per_1k: float | None
    currency: str | None
    hardware: str
    source: str
    unofficial_reason: str | None = None

    @property
    def official(self) -> bool:
        return self.unofficial_reason is None

    def objective(self, name: str) -> float | None:
        if name == "quality":
            return self.quality
        return getattr(self, name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "version": self.version,
            "track": self.track,
            "quality": round(self.quality, 6),
            "quality_metric": self.quality_metric,
            "quality_interval": [round(value, 6) for value in self.quality_interval]
            if self.quality_interval
            else None,
            "dataset": {"id": self.dataset_id, "sha256": self.dataset_sha256},
            "seed": self.seed,
            "repeats": self.repeats,
            "latency_p95_ms": self.latency_p95_ms,
            "memory_mb": self.memory_mb,
            "cost_per_1k": self.cost_per_1k,
            "currency": self.currency,
            "hardware": self.hardware,
            "official": self.official,
            "unofficial_reason": self.unofficial_reason,
            "source": self.source,
        }


def _hardware_signature(result: Mapping[str, Any]) -> str:
    hardware = result.get("hardware") or {}
    parts = [
        str(hardware.get("platform") or "unknown-platform"),
        str(hardware.get("cpu_count") or "?"),
        str(hardware.get("ram_gb") or "?"),
        str(hardware.get("gpu") or "none"),
    ]
    return " / ".join(parts)


def entry_from_result(
    result: Mapping[str, Any],
    *,
    track: str,
    source: str = "",
    cost_per_1k: float | None = None,
    currency: str | None = None,
) -> LeaderboardEntry:
    """Build an entry from a Bench result dict.

    The dataset digest travels with the entry because a leaderboard that silently
    mixes two versions of a test set is ranking the test sets.
    """

    if track not in TRACKS:
        raise LeaderboardError(
            f"unknown track {track!r}; choose from {', '.join(TRACKS)}. "
            "A zero-shot result and a fine-tuned result belong on different boards."
        )
    dataset = result.get("dataset") or {}
    digest = str(dataset.get("sha256") or "")
    if not digest:
        raise LeaderboardError(
            "the result has no dataset sha256, so two entries could be scoring different data "
            "under one name; re-run with a report written by jevkit-bench"
        )
    headline = result.get("headline") or {}
    aggregate = result.get("aggregate") or {}
    config = result.get("config") or {}
    model = result.get("model") or {}
    interval = result.get("accuracy_interval") or {}

    quality = float(headline.get("macro_f1") or 0.0)
    repeats = int(config.get("repeats") or 0)
    seed = config.get("seed")
    low = interval.get("low")
    high = interval.get("high")
    quality_interval = (float(low), float(high)) if low is not None and high is not None else None

    reasons: list[str] = []
    if repeats < MINIMUM_OFFICIAL_REPEATS:
        reasons.append(f"{repeats} repeat(s); §10.2 requires at least {MINIMUM_OFFICIAL_REPEATS}")
    if seed is None:
        reasons.append("no recorded seed")
    if quality_interval is None:
        reasons.append("no confidence interval")

    if cost_per_1k is not None and not currency:
        raise LeaderboardError(
            "a cost objective needs a currency: a number without one cannot be compared with "
            "another provider's number"
        )

    return LeaderboardEntry(
        model=str(model.get("name") or "unknown"),
        version=str(model.get("version") or ""),
        track=track,
        quality=quality,
        quality_metric="macro_f1",
        dataset_id=str(dataset.get("id") or "local"),
        dataset_sha256=digest,
        seed=int(seed) if seed is not None else None,
        repeats=repeats,
        quality_interval=quality_interval,
        latency_p95_ms=headline.get("latency_p95_ms"),
        memory_mb=aggregate.get("memory_mb") if "memory_mb" in aggregate else None,
        cost_per_1k=cost_per_1k,
        currency=currency,
        hardware=_hardware_signature(result),
        source=source,
        unofficial_reason="; ".join(reasons) if reasons else None,
    )


@dataclass
class Leaderboard:
    """The boards, one per track, with Pareto fronts per dataset."""

    entries: list[LeaderboardEntry] = field(default_factory=list)

    def add(self, entry: LeaderboardEntry) -> None:
        self.entries.append(entry)

    def extend(self, entries: Iterable[LeaderboardEntry]) -> None:
        self.entries.extend(entries)

    # -- boards ---------------------------------------------------------
    def tracks(self) -> list[str]:
        present = {entry.track for entry in self.entries}
        return [track for track in TRACKS if track in present]

    def board(self, track: str, *, official_only: bool = False) -> list[LeaderboardEntry]:
        if track not in TRACKS:
            raise LeaderboardError(f"unknown track {track!r}; choose from {', '.join(TRACKS)}")
        entries = [entry for entry in self.entries if entry.track == track]
        if official_only:
            entries = [entry for entry in entries if entry.official]
        # Quality descending, then the cheap tie-breakers, then the name so the
        # order is deterministic when two entries are genuinely equal.
        return sorted(
            entries,
            key=lambda entry: (
                -entry.quality,
                entry.latency_p95_ms if entry.latency_p95_ms is not None else float("inf"),
                entry.model,
                entry.version,
            ),
        )

    # -- Pareto ---------------------------------------------------------
    def pareto_front(
        self,
        track: str,
        *,
        objectives: Sequence[str] = ("quality", "latency_p95_ms"),
        dataset_sha256: str | None = None,
        official_only: bool = True,
    ) -> list[LeaderboardEntry]:
        """The entries nothing else beats on every objective at once.

        ``quality`` is the only maximised objective; latency, memory and cost are
        minimised. An entry missing one of the requested objectives cannot be
        placed on a front, so it is left off and the caller can see it on the
        board itself.
        """

        unknown = [name for name in objectives if name not in OBJECTIVES]
        if unknown:
            raise LeaderboardError(
                f"unknown objective(s): {', '.join(unknown)}; choose from {', '.join(OBJECTIVES)}"
            )
        candidates = self.board(track, official_only=official_only)
        if dataset_sha256 is not None:
            candidates = [entry for entry in candidates if entry.dataset_sha256 == dataset_sha256]
        candidates = [
            entry for entry in candidates if all(entry.objective(name) is not None for name in objectives)
        ]
        if not candidates:
            return []

        uses_hardware = [name for name in objectives if name in MEASURED_ON_HARDWARE]
        if uses_hardware:
            machines = {entry.hardware for entry in candidates}
            if len(machines) > 1:
                raise LeaderboardError(
                    "a Pareto front over "
                    + ", ".join(uses_hardware)
                    + " mixes hardware signatures ("
                    + "; ".join(sorted(machines))
                    + "). Latency and memory measured on different machines are measurements of "
                    "the machines; filter to one hardware signature or compare quality only."
                )

        front: list[LeaderboardEntry] = []
        for candidate in candidates:
            if not any(
                _dominates(other, candidate, objectives)
                for other in candidates
                if other is not candidate
            ):
                front.append(candidate)
        return sorted(front, key=lambda entry: (-entry.quality, entry.model))

    def dataset_hashes(self, track: str) -> list[str]:
        return sorted({entry.dataset_sha256 for entry in self.entries if entry.track == track})

    # -- rendering ------------------------------------------------------
    def to_dict(
        self, *, objectives: Sequence[str] = ("quality", "latency_p95_ms")
    ) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "tracks": {
                track: {
                    "guidance": TRACK_GUIDANCE[track],
                    "entries": [entry.to_dict() for entry in self.board(track)],
                    "official": sum(1 for entry in self.board(track) if entry.official),
                    "datasets": self.dataset_hashes(track),
                    "pareto": [
                        [entry.model, entry.version]
                        for entry in self._safe_front(track, objectives)
                    ],
                }
                for track in self.tracks()
            },
        }

    def _safe_front(
        self, track: str, objectives: Sequence[str] = ("quality", "latency_p95_ms")
    ) -> list[LeaderboardEntry]:
        """A front for the summary, or nothing when hardware is mixed.

        A JSON summary is not the place to raise: the refusal belongs to an
        explicit ``pareto_front`` call, and the summary just omits a claim it
        cannot support.
        """

        try:
            return self.pareto_front(track, objectives=objectives)
        except LeaderboardError:
            return []

    def render(self) -> str:
        if not self.entries:
            return "No results: pass at least one --report from jevkit-bench run or compare."
        lines: list[str] = []
        for track in self.tracks():
            lines.append(f"{track}: {TRACK_GUIDANCE[track]}")
            lines.append("")
            lines.append("| Model | Version | Macro-F1 | 95% interval | p95 ms | Repeats | Status |")
            lines.append("| ----- | ------- | -------- | ------------ | ------ | ------- | ------ |")
            for entry in self.board(track):
                interval = (
                    f"{entry.quality_interval[0]:.4f}-{entry.quality_interval[1]:.4f}"
                    if entry.quality_interval
                    else "-"
                )
                status = "official" if entry.official else f"unofficial ({entry.unofficial_reason})"
                latency = f"{entry.latency_p95_ms:.1f}" if entry.latency_p95_ms is not None else "-"
                lines.append(
                    f"| {entry.model} | {entry.version} | {entry.quality:.4f} | {interval} | "
                    f"{latency} | {entry.repeats} | {status} |"
                )
            front = self._safe_front(track)
            if front:
                lines.append("")
                lines.append(
                    "Pareto front (quality vs p95 latency): "
                    + ", ".join(f"{entry.model} {entry.version}".strip() for entry in front)
                )
            elif len(self.dataset_hashes(track)) > 1:
                lines.append("")
                lines.append(
                    "Pareto front: not computed, the board mixes "
                    f"{len(self.dataset_hashes(track))} dataset digests"
                )
            lines.append("")
        lines.append(
            "Quality is macro-F1 on the reported split; latency, memory and cost are not folded "
            "into it. An unofficial entry has fewer than two repeats, no seed or no interval "
            "(§10.2), and is listed rather than hidden."
        )
        return "\n".join(lines).rstrip()


def _dominates(
    a: LeaderboardEntry, b: LeaderboardEntry, objectives: Sequence[str]
) -> bool:
    """Pareto domination: at least as good everywhere and better somewhere."""

    strictly_better = False
    for name in objectives:
        left = a.objective(name)
        right = b.objective(name)
        if left is None or right is None:
            return False
        if OBJECTIVES[name] == "max":
            if left < right:
                return False
            if left > right:
                strictly_better = True
        else:
            if left > right:
                return False
            if left < right:
                strictly_better = True
    return strictly_better
