"""``jevkit shadow`` - decide the same window with two models and compare them.

SPECS.md §33 names shadow evaluation and champion-challenger testing as lifecycle
operations. This is the offline half of both: a champion bundle, a challenger
bundle, and a window of requests the operator exported from whatever is in front
of them::

    {"question": "my card was declined", "choices": ["FRAUD", "PAYMENTS"], "label": "PAYMENTS"}

Both models answer every request. Nothing is served from the challenger, nothing
is written back to the deployment, and no customer sees a different decision as a
result of this command. That is what "shadow" means here: a measurement, not a
traffic split.

What the report contains is comparisons, never requests: agreement, per-class
transitions, how many decisions the challenger changed, and - when the window
carries labels - how many of those changes were right. A shadow run that reports
only an agreement rate is a run that cannot tell "the challenger is better" from
"the challenger is different".

Latency is deliberately absent. Both models run sequentially in one process, so a
difference between the two timings would measure the order of execution and the
state of the caches; a p95 from this command is not a latency measurement. `jevkit
evaluate` and the leaderboard are where latency is measured, and they say which
hardware they measured it on.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from jevkit_contracts.decision import DecisionRequest
from jevkit_contracts.manifest import sha256_file

from ..inference.engine import DecisionEngine
from .paths import ProjectPaths
from .window import Request, WindowError, read_window

__all__ = [
    "MINIMUM_LABELLED",
    "ShadowCommandError",
    "ShadowReport",
    "compare_models",
    "render_shadow",
    "shadow_report",
]

MINIMUM_LABELLED = 30
"""Labelled decisions needed before a promotion recommendation is offered.

The same floor the drift module uses, for the same reason: twelve examples move
every proportion, and a shadow run that recommends promoting on twelve has
measured the window, not the models.
"""

CONSIDER_PROMOTION = "consider_promotion"
INVESTIGATE = "investigate"
INSUFFICIENT = "insufficient_evidence"
NO_ACTION = "no_action"


class ShadowCommandError(RuntimeError):
    """The comparison cannot run; the message says what to supply."""


@dataclass
class ShadowReport:
    champion_version: str
    challenger_version: str
    requests: int
    skipped: int
    agreement: float
    transitions: dict[str, dict[str, int]] = field(default_factory=dict)
    changed: int = 0
    labelled: int = 0
    champion_correct: int = 0
    challenger_correct: int = 0
    challenger_wins: int = 0
    champion_wins: int = 0
    abstention_change: int = 0
    recommendation: str = NO_ACTION
    notes: list[str] = field(default_factory=list)

    @property
    def accuracy_delta(self) -> float | None:
        if not self.labelled:
            return None
        return round((self.challenger_correct - self.champion_correct) / self.labelled, 6)

    def to_dict(self) -> dict[str, Any]:
        return {
            "champion_version": self.champion_version,
            "challenger_version": self.challenger_version,
            "requests": self.requests,
            "skipped": self.skipped,
            "agreement": self.agreement,
            "changed": self.changed,
            "transitions": self.transitions,
            "labelled": self.labelled,
            "champion_correct": self.champion_correct,
            "challenger_correct": self.challenger_correct,
            "challenger_wins": self.challenger_wins,
            "champion_wins": self.champion_wins,
            "accuracy_delta": self.accuracy_delta,
            "abstention_change": self.abstention_change,
            "recommendation": self.recommendation,
            "minimum_labelled": MINIMUM_LABELLED,
            "contains_request_text": False,
            "notes": list(self.notes),
        }


def compare_models(
    champion: DecisionEngine,
    challenger: DecisionEngine,
    requests: list[Request],
    *,
    champion_labels: tuple[str, ...] = (),
    challenger_labels: tuple[str, ...] = (),
) -> ShadowReport:
    """Decide every request with both models and compare the results."""

    transitions: Counter[tuple[str, str]] = Counter()
    report = ShadowReport(
        champion_version=champion.model_version,
        challenger_version=challenger.model_version,
        requests=0,
        skipped=0,
        agreement=0.0,
    )
    for request in requests:
        # Each model answers with its own candidate set when the window does not
        # name one: a challenger trained on four labels cannot be asked for a
        # decision among three, and forcing the champion's set would score it on
        # a task it was not trained for.
        first_choices = request.choices or champion_labels
        second_choices = request.choices or challenger_labels
        if len(first_choices) < 2 or len(second_choices) < 2:
            report.skipped += 1
            continue
        first = champion.decide(
            DecisionRequest(
                request_id=request.request_id,
                question=request.question,
                context=request.context,
                choices=tuple(first_choices),
            )
        )
        second = challenger.decide(
            DecisionRequest(
                request_id=request.request_id,
                question=request.question,
                context=request.context,
                choices=tuple(second_choices),
            )
        )
        report.requests += 1
        key = (first.decision or "<abstained>", second.decision or "<abstained>")
        transitions[key] += 1
        if first.decision != second.decision:
            report.changed += 1
        if first.abstained != second.abstained:
            report.abstention_change += 1
        if request.truth is not None:
            report.labelled += 1
            champion_right = first.decision == request.truth
            challenger_right = second.decision == request.truth
            report.champion_correct += int(champion_right)
            report.challenger_correct += int(challenger_right)
            if challenger_right and not champion_right:
                report.challenger_wins += 1
            elif champion_right and not challenger_right:
                report.champion_wins += 1

    report.agreement = (
        round(1.0 - report.changed / report.requests, 6) if report.requests else 0.0
    )
    report.transitions = {
        source: dict(sorted(targets.items()))
        for source, targets in sorted(_group(transitions).items())
    }
    _recommend(report)
    return report


def _group(transitions: Counter[tuple[str, str]]) -> dict[str, dict[str, int]]:
    grouped: dict[str, dict[str, int]] = {}
    for (source, target), count in transitions.items():
        grouped.setdefault(source, {})[target] = count
    return grouped


def _recommend(report: ShadowReport) -> None:
    """The rule, written down, so it can be argued with.

    A challenger is a candidate, not a replacement: this command never promotes
    anything, and the wording of the recommendation stays on the measurement side
    of that line.
    """

    if report.requests == 0:
        report.recommendation = INSUFFICIENT
        report.notes.append("no request in the window could be decided by both models")
        return
    if report.labelled < MINIMUM_LABELLED:
        report.recommendation = INSUFFICIENT
        report.notes.append(
            f"{report.labelled} labelled request(s): a promotion decision needs {MINIMUM_LABELLED}, "
            "because proportions over a handful of examples move with every one of them. The "
            "agreement and transition counts are still reported"
        )
        return
    delta = report.accuracy_delta or 0.0
    if report.challenger_wins and report.champion_wins == 0 and delta > 0:
        report.recommendation = CONSIDER_PROMOTION
        report.notes.append(
            f"the challenger fixed {report.challenger_wins} decision(s) the champion got wrong and "
            f"broke none, over {report.labelled} labelled requests"
        )
        return
    if delta < 0 or report.champion_wins > report.challenger_wins:
        report.recommendation = NO_ACTION
        report.notes.append(
            f"the challenger lost more decisions than it won on this window "
            f"({report.challenger_wins} won, {report.champion_wins} lost); keep the champion"
        )
        return
    report.recommendation = INVESTIGATE
    report.notes.append(
        "the two models traded decisions without a clear winner on this window; a larger window or "
        "a shadow run against live traffic would say more than this one does"
    )


def shadow_report(
    paths: ProjectPaths,
    *,
    champion: str | None = None,
    challenger: str,
    window: str,
    write: bool = True,
) -> dict[str, Any]:
    champion_dir = champion or paths.model_dir
    if not os.path.isdir(champion_dir):
        raise ShadowCommandError(f"no champion bundle at {champion_dir}")
    if not os.path.isdir(challenger):
        raise ShadowCommandError(f"no challenger bundle at {challenger}")
    if os.path.abspath(champion_dir) == os.path.abspath(challenger):
        raise ShadowCommandError(
            "the champion and the challenger are the same directory; there is nothing to compare"
        )

    same = _identical_weights(champion_dir, challenger)
    if same:
        raise ShadowCommandError(same)

    left = DecisionEngine.from_bundle(champion_dir)
    right = DecisionEngine.from_bundle(challenger)
    try:
        requests = read_window(window)
    except WindowError as exc:
        raise ShadowCommandError(str(exc)) from exc

    report = compare_models(
        left,
        right,
        requests,
        champion_labels=_known_labels(champion_dir),
        challenger_labels=_known_labels(challenger),
    )
    payload = report.to_dict()
    payload.update(
        {
            "champion_directory": os.path.abspath(champion_dir),
            "challenger_directory": os.path.abspath(challenger),
            "window": os.path.abspath(window),
            "encoder": left.encoder.describe(),
            "report_path": None,
        }
    )
    if left.encoder.name != right.encoder.name:
        payload["notes"].append(
            "the two models use different encoders "
            f"({left.encoder.name} and {right.encoder.name}); a decision difference may be the "
            "encoder's, not the training's"
        )
    if write:
        os.makedirs(paths.artifacts_dir, exist_ok=True)
        path = os.path.join(paths.artifacts_dir, "shadow.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        payload["report_path"] = path
    return payload


def render_shadow(payload: dict[str, Any]) -> str:
    lines = [
        f"Shadow: {payload['champion_version']} vs {payload['challenger_version']}",
        f"{payload['requests']} requests compared ({payload['skipped']} skipped, "
        f"{payload['labelled']} labelled)",
        "",
        f"Agreement: {payload['agreement']:.1%}   decisions changed: {payload['changed']}",
    ]
    if payload["labelled"]:
        lines.append(
            f"Accuracy: champion {payload['champion_correct']}/{payload['labelled']}, "
            f"challenger {payload['challenger_correct']}/{payload['labelled']} "
            f"({payload['accuracy_delta']:+.3f})"
        )
        lines.append(
            f"Decisions won by the challenger: {payload['challenger_wins']}, "
            f"lost: {payload['champion_wins']}"
        )
    else:
        lines.append(
            "Accuracy: not measured - the window carries no labels, so the comparison is "
            "agreement and class movement only"
        )
    if payload["abstention_change"]:
        lines.append(f"Abstention changed on {payload['abstention_change']} request(s)")

    rows = [
        f"| {source} | {target} | {count} |"
        for source, targets in payload["transitions"].items()
        for target, count in targets.items()
        if source != target
    ]
    if rows:
        lines.extend(
            [
                "",
                "| Champion said | Challenger said | Requests |",
                "| ------------- | --------------- | -------- |",
                *rows,
            ]
        )
    lines.append("")
    lines.append(f"Recommendation: {payload['recommendation'].replace('_', ' ')}")
    lines.extend(f"  - {note}" for note in payload.get("notes", []))
    lines.append("")
    lines.append(
        "Nothing was served from the challenger and nothing was promoted. No request text is "
        "stored in this report; latency is not reported because both models ran sequentially in "
        "one process and the difference would measure the order, not the models."
    )
    if payload.get("report_path"):
        lines.append(f"Written to {payload['report_path']}")
    return "\n".join(lines)


def _identical_weights(left: str, right: str) -> str | None:
    """Why the two bundles are the same artefact, or ``None`` when they differ.

    A shadow run against a copy of the champion reports 100% agreement, perfect
    parity and no changed decisions - every number true and none of them about a
    model. Refusing is the only report that cannot be quoted out of context.
    """

    for name in ("head.json", "calibration.json", "encoder.json"):
        left_path = os.path.join(left, name)
        right_path = os.path.join(right, name)
        if os.path.exists(left_path) != os.path.exists(right_path):
            return None
        if os.path.exists(left_path) and sha256_file(left_path) != sha256_file(right_path):
            return None
    return (
        "the two bundles have identical head weights, calibration and encoder; a shadow run "
        "between them would report 100% agreement, which is a fact about the copy rather than "
        "about either model"
    )


def _known_labels(directory: str) -> tuple[str, ...]:
    path = os.path.join(directory, "decision_schema.json")
    if not os.path.exists(path):
        return ()
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    return tuple(payload.get("known_labels", ()))
