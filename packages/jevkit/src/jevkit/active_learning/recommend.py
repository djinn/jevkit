"""What to label next (SPECS.md §14.5).

The specification asks the product to identify examples where a human label would
be worth more than the next hundred unlabelled ones, and lists five things to
consider: uncertainty, class imbalance, diversity, disagreement with deterministic
rules and historical failure patterns.

Four of the five are computable here. The fifth is not, and saying so is part of the
feature: the policy engine evaluates a request against configured rules but does not
record per-candidate rule verdicts, so "disagrees with a rule" has no measurement
behind it in this build. The report lists it as unavailable rather than scoring it
zero, because a zero would read as "no disagreement found".

The weights below are a heuristic, not a fitted model. They are named, documented
and visible in the report so a reviewer can disagree with them: an active-learning
score that looks like a probability is worse than one that admits it is a ranking
rule.

Selection is greedy and diversity-aware. Ranking by uncertainty alone returns forty
paraphrases of one question, which is a labelling budget spent on one example;
after each pick, remaining candidates are penalised for lexical overlap with what is
already in the batch. That is a crude diversity measure, and the cheaper alternative
- random sampling from the top decile - is worse at the job it is meant to do.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "WEIGHTS",
    "Candidate",
    "LabelQueue",
    "known_confusions",
    "recommend",
    "tokens",
]

#: Ranking weights. They sum to 1.0 so the score reads as a share of a perfect
#: candidate, but it is a ranking rule, not a calibrated probability.
WEIGHTS: dict[str, float] = {
    "uncertainty": 0.5,
    "imbalance": 0.2,
    "failure_pattern": 0.2,
    "diversity": 0.1,
}

DEFAULT_COUNT = 50

_TOKEN = re.compile(r"[a-z0-9_]{3,}")


def tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


@dataclass(frozen=True, slots=True)
class Candidate:
    request_id: str
    question: str
    predicted: str | None
    confidence: float
    score: float
    contributions: Mapping[str, float]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": None,
            "id": self.request_id,
            "question": self.question,
            "predicted": self.predicted,
            "confidence": round(self.confidence, 6),
            "score": round(self.score, 6),
            "contributions": {name: round(value, 6) for name, value in self.contributions.items()},
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True, slots=True)
class LabelQueue:
    candidates: tuple[Candidate, ...]
    pool_size: int
    scored: int
    skipped: int
    weights: Mapping[str, float]
    notes: tuple[str, ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        rows = []
        for rank, candidate in enumerate(self.candidates, start=1):
            row = candidate.to_dict()
            row["rank"] = rank
            rows.append(row)
        return {
            "pool_size": self.pool_size,
            "scored": self.scored,
            "skipped": self.skipped,
            "requested": len(self.candidates),
            "weights": dict(self.weights),
            "candidates": rows,
            "notes": list(self.notes),
            "unavailable_signals": ["rule_disagreement"],
        }

    def render(self) -> str:
        lines = [
            f"Labelling queue: {len(self.candidates)} of {self.scored} scored examples "
            f"(pool of {self.pool_size}, {self.skipped} skipped)",
            "",
            "| # | Predicted | Confidence | Score | Why | Question |",
            "| - | --------- | ---------- | ----- | --- | -------- |",
        ]
        for rank, candidate in enumerate(self.candidates, start=1):
            question = candidate.question.replace("|", "\\|")
            if len(question) > 60:
                question = question[:57] + "..."
            lines.append(
                f"| {rank} | {candidate.predicted or '(abstained)'} | "
                f"{candidate.confidence:.3f} | {candidate.score:.3f} | "
                f"{', '.join(candidate.reasons)} | {question} |"
            )
        if self.notes:
            lines.append("")
            lines.extend(f"  - {note}" for note in self.notes)
        return "\n".join(lines)


def known_confusions(
    confusion: Mapping[str, Mapping[str, int]] | None,
    *,
    limit: int = 3,
) -> dict[str, set[str]]:
    """Classes the model confuses, read off an evaluation report.

    ``confusion[truth][predicted]`` is the layout Kit writes; a class that is
    mistaken for another is worth labelling more of, because more examples of it is
    the cheapest fix there is.
    """

    confusions: dict[str, set[str]] = {}
    if not confusion:
        return confusions
    for truth, row in confusion.items():
        for predicted, count in row.items():
            if truth == predicted or not count:
                continue
            confusions.setdefault(truth, set()).add(predicted)
            confusions.setdefault(predicted, set()).add(truth)
    ranked = sorted(confusions.items(), key=lambda item: (-len(item[1]), item[0]))
    return dict(ranked[:limit]) if limit else dict(ranked)


def _label_support(labels: Sequence[str]) -> dict[str, int]:
    support: dict[str, int] = {}
    for label in labels:
        support[label] = support.get(label, 0) + 1
    return support


def recommend(
    rows: Sequence[Any],
    *,
    count: int = DEFAULT_COUNT,
    support: Mapping[str, int] | None = None,
    confusions: Mapping[str, set[str]] | None = None,
) -> LabelQueue:
    """Rank a pool of scored examples for labelling.

    ``rows`` are ``(request_id, question, predicted, confidence)`` tuples already
    scored through the deployed model. Scoring happens in the caller because that is
    where the engine lives; this function is the ranking rule and nothing else.
    """

    if count < 1:
        raise ValueError("count must be at least 1")
    support = dict(support or {})
    confusions = dict(confusions or {})

    pool_size = len(rows)
    scored = [row for row in rows if row[3] is not None]
    skipped = pool_size - len(scored)

    notes: list[str] = []
    if not scored:
        return LabelQueue((), pool_size, 0, skipped, WEIGHTS, ("the pool held no scorable example",))
    if support:
        rarest = min(support.values())
        if rarest < 10:
            notes.append(
                "the training split has a class with fewer than 10 examples; imbalance is doing "
                "real work in this ranking"
            )
    else:
        notes.append("no training label counts were available, so imbalance was not considered")
    if confusions:
        notes.append(
            "confusion pairs from the last evaluation: "
            + ", ".join(f"{label}~{other}" for label, others in sorted(confusions.items()) for other in sorted(others))
        )
    else:
        notes.append(
            "no evaluation report was found, so historical failure patterns were not considered; "
            "run 'jevkit evaluate' first to include them"
        )
    notes.append(
        "rule disagreement is not measured in this build: the policy engine does not record "
        "per-candidate rule verdicts, so the signal is unavailable rather than zero"
    )
    notes.append(
        "the weights are a heuristic ranking rule, not a fitted model; they are printed so they "
        "can be argued with"
    )

    max_support = max(support.values()) if support else 0
    token_cache = {row[0]: tokens(row[1]) for row in scored}

    def base_contributions(row) -> tuple[dict[str, float], list[str]]:
        request_id, _question, predicted, confidence = row
        uncertainty = max(0.0, 1.0 - float(confidence))
        if predicted is None:
            imbalance = 1.0
        elif support and max_support:
            imbalance = 1.0 - (support.get(predicted, 0) / max_support)
        else:
            imbalance = 0.0
        failure = 1.0 if predicted is not None and confusions.get(predicted) else 0.0

        contributions = {
            "uncertainty": WEIGHTS["uncertainty"] * uncertainty,
            "imbalance": WEIGHTS["imbalance"] * imbalance,
            "failure_pattern": WEIGHTS["failure_pattern"] * failure,
        }
        reasons: list[str] = []
        if uncertainty >= 0.4:
            reasons.append("low confidence")
        if predicted is None:
            reasons.append("abstained")
        if imbalance >= 0.5:
            reasons.append("rare class")
        if failure:
            reasons.append("class the model confuses")
        if not reasons:
            reasons.append("ranks highly on the remaining signals")
        return contributions, reasons

    prepared = [(row, *base_contributions(row)) for row in scored]
    selected: list[Candidate] = []
    remaining = list(prepared)

    while remaining and len(selected) < count:
        best_index = -1
        best_score = -1.0
        best_contributions: dict[str, float] = {}
        best_reasons: list[str] = []
        for index, (row, contributions, reasons) in enumerate(remaining):
            request_id = row[0]
            if selected:
                similarity = max(
                    jaccard(token_cache[request_id], token_cache[chosen.request_id])
                    for chosen in selected
                )
            else:
                similarity = 0.0
            diversity = WEIGHTS["diversity"] * (1.0 - similarity)
            score = sum(contributions.values()) + diversity
            if score > best_score:
                best_index = index
                best_score = score
                best_contributions = {**contributions, "diversity": diversity}
                # "adds new vocabulary" describes a pick that is unlike what is
                # already in the batch; the first pick has nothing to be unlike.
                adds_vocabulary = bool(selected) and similarity < 0.5
                best_reasons = [*reasons, "adds new vocabulary"] if adds_vocabulary else list(reasons)
        row, _contributions, _reasons = remaining.pop(best_index)
        selected.append(
            Candidate(
                request_id=row[0],
                question=row[1],
                predicted=row[2],
                confidence=float(row[3]),
                score=best_score,
                contributions=best_contributions,
                reasons=tuple(best_reasons),
            )
        )

    return LabelQueue(
        tuple(selected), pool_size, len(scored), skipped, WEIGHTS, tuple(notes)
    )
