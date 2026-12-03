"""Task definitions on disk (SPECS.md §40, ``benchmarks/``).

The registry in :mod:`jevkit_bench.datasets.registry` records public suites that *would*
be benchmarked if they were licensed, pinned and transformed. This module reads the
``benchmarks/`` tree, which is where a family of tasks is described: what it
measures, which track its results belong to, and what it is waiting for.

The descriptors are deliberately separate from results. A file in ``benchmarks/``
says "this is the task"; a report says "this model scored this on it". Mixing the
two is how a repository ends up with a tasks directory full of numbers nobody can
reproduce.

A task whose ``status`` is ``blocked`` must say what it waits for. A task whose
``status`` is ``ready`` must not name a suite the registry still blocks, because
"ready" and "blocked" in two places is worse than either alone.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..leaderboard import TRACKS
from .registry import SuiteNotAvailable, get_suite

__all__ = ["TASK_FORMAT", "TaskDefinition", "TaskError", "load_task", "load_tasks"]

TASK_FORMAT = "jevkit-task/1"
STATUSES = ("blocked", "template", "ready")
MULTILINGUAL_FAMILY = "multilingual"
LANGUAGE_TAG = re.compile(r"^[a-z]{2,3}(-[A-Za-z0-9]{2,8})*$")
"""BCP-47-shaped, and only the shape.

This is not a language tag validator and does not pretend to be one: it stops
``english`` and ``EN_US`` from arriving as language codes, which is enough for a
task descriptor. Registering a language subtag properly belongs to whoever
imports the data, not to a JSON file in ``benchmarks/``."""


class TaskError(ValueError):
    """A task descriptor is missing something a reader needs."""


@dataclass(frozen=True, slots=True)
class TaskDefinition:
    family: str
    task_id: str
    title: str
    track: str
    measures: tuple[str, ...]
    requires: tuple[str, ...]
    status: str
    blocked_reason: str
    suites: tuple[str, ...]
    path: str
    languages: tuple[str, ...] = ()

    @property
    def runnable(self) -> bool:
        return self.status == "ready"

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "task_id": self.task_id,
            "title": self.title,
            "track": self.track,
            "measures": list(self.measures),
            "requires": list(self.requires),
            "status": self.status,
            "blocked_reason": self.blocked_reason,
            "suites": list(self.suites),
            "languages": list(self.languages),
            "runnable": self.runnable,
            "path": self.path,
        }


def load_task(path: str) -> TaskDefinition:
    with open(path, encoding="utf-8") as handle:
        try:
            payload = json.load(handle)
        except json.JSONDecodeError as exc:
            raise TaskError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise TaskError(f"{path} must contain a JSON object")

    if payload.get("format") != TASK_FORMAT:
        raise TaskError(f"{path} is not a {TASK_FORMAT} file")
    unknown = sorted(
        set(payload)
        - {
            "format",
            "family",
            "task_id",
            "title",
            "track",
            "measures",
            "requires",
            "status",
            "blocked_reason",
            "suites",
            "languages",
        }
    )
    if unknown:
        raise TaskError(f"{path} has unknown field(s): {', '.join(unknown)}")

    family = str(payload.get("family") or "")
    directory_family = os.path.basename(os.path.dirname(os.path.abspath(path)))
    if family and family != directory_family:
        raise TaskError(
            f"{path} declares family {family!r} but lives in benchmarks/{directory_family}/"
        )

    track = str(payload.get("track") or "")
    if track not in TRACKS:
        raise TaskError(
            f"{path}: track {track!r} is not one of {', '.join(TRACKS)}; a result filed on the "
            "wrong board is a claim about how the model was produced"
        )

    status = str(payload.get("status") or "")
    if status not in STATUSES:
        raise TaskError(f"{path}: status {status!r} is not one of {', '.join(STATUSES)}")
    blocked_reason = str(payload.get("blocked_reason") or "")
    if status == "blocked" and not blocked_reason:
        raise TaskError(f"{path}: a blocked task must say what it is waiting for")

    suites = tuple(str(name) for name in payload.get("suites") or ())
    for suite_id in suites:
        try:
            suite = get_suite(suite_id)
        except (KeyError, SuiteNotAvailable) as exc:
            raise TaskError(f"{path}: {exc}") from exc
        if status == "ready" and not suite.verified:
            raise TaskError(
                f"{path}: the task is 'ready' but suite {suite_id!r} is still blocked "
                f"({suite.blocked_reason}); a task cannot be runnable on an unverified suite"
            )

    measures = tuple(str(item) for item in payload.get("measures") or ())
    if not measures:
        raise TaskError(f"{path}: a task must name at least one measure")

    languages = tuple(str(item) for item in payload.get("languages") or ())
    for tag in languages:
        if not LANGUAGE_TAG.match(tag):
            raise TaskError(
                f"{path}: language {tag!r} is not a language tag; use a BCP-47-shaped lower-case "
                "code such as 'en', 'de' or 'zh-Hans'"
            )
    if len(set(languages)) != len(languages):
        raise TaskError(f"{path}: a language is listed twice")
    if (family or directory_family) == MULTILINGUAL_FAMILY and not languages:
        # The whole point of this family is which languages a result covers; a
        # multilingual task that does not say leaves the number uninterpretable.
        raise TaskError(
            f"{path}: a {MULTILINGUAL_FAMILY} task must list the languages it covers"
        )

    return TaskDefinition(
        family=family or directory_family,
        task_id=str(payload.get("task_id") or os.path.splitext(os.path.basename(path))[0]),
        title=str(payload.get("title") or ""),
        track=track,
        measures=measures,
        requires=tuple(str(item) for item in payload.get("requires") or ()),
        status=status,
        blocked_reason=blocked_reason,
        suites=suites,
        path=os.path.abspath(path),
        languages=languages,
    )


def load_tasks(directory: str) -> list[TaskDefinition]:
    """Every ``task.json`` under ``benchmarks/``, one per family directory."""

    if not os.path.isdir(directory):
        raise TaskError(f"no benchmark task tree at {directory}")
    tasks: list[TaskDefinition] = []
    for family in sorted(os.listdir(directory)):
        family_directory = os.path.join(directory, family)
        if not os.path.isdir(family_directory):
            continue
        for name in sorted(os.listdir(family_directory)):
            if name.endswith(".json"):
                tasks.append(load_task(os.path.join(family_directory, name)))
    return tasks


def summarise(tasks: Sequence[TaskDefinition]) -> dict[str, Any]:
    return {
        "tasks": [task.to_dict() for task in tasks],
        "families": sorted({task.family for task in tasks}),
        "languages": sorted({tag for task in tasks for tag in task.languages}),
        "runnable": sum(1 for task in tasks if task.runnable),
    }

