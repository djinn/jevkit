"""The ``benchmarks/`` task tree (SPECS.md §40).

The tree is documentation with a validator: each file says what a family of tasks
measures and what it waits for, and the loader refuses a file that contradicts the
suite registry or names a track that does not exist. These tests keep the tree and
the ledger honest as the repository grows.
"""

from __future__ import annotations

import json
import os

import pytest

from jev_bench.cli import main
from jev_bench.datasets.tasks import TASK_FORMAT, TaskError, load_task, load_tasks
from jev_bench.leaderboard import TRACKS

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TREE = os.path.join(ROOT, "benchmarks")


def _task(**overrides) -> dict:
    payload = {
        "format": TASK_FORMAT,
        "family": "public",
        "task_id": "example",
        "title": "Example task",
        "track": "zero_shot",
        "measures": ["macro_f1"],
        "requires": [],
        "status": "blocked",
        "blocked_reason": "waiting for a licensed copy",
    }
    payload.update(overrides)
    return payload


def _write(tmp_path, payload: dict, family: str = "public") -> str:
    directory = tmp_path / family
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "task.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


# -- the tree in this repository -------------------------------------------
def test_every_spec_family_has_a_directory() -> None:
    for family in ("public", "enterprise", "streaming", "knowledge_editing", "hardware"):
        assert os.path.isdir(os.path.join(TREE, family)), family


def test_the_tree_loads_and_nothing_in_it_pretends_to_be_runnable() -> None:
    tasks = load_tasks(TREE)

    assert len(tasks) == 5
    assert {task.family for task in tasks} == {
        "public",
        "enterprise",
        "streaming",
        "knowledge_editing",
        "hardware",
    }
    assert all(not task.runnable for task in tasks)
    for task in tasks:
        assert task.measures
        if task.status == "blocked":
            assert task.blocked_reason, f"{task.task_id} must name its blocker"


def test_every_task_files_its_results_on_a_real_track() -> None:
    for task in load_tasks(TREE):
        assert task.track in TRACKS


def test_the_hardware_task_does_not_promise_an_energy_measurement() -> None:
    """Energy per decision is null everywhere else; the task must say so too."""

    tasks = {task.family: task for task in load_tasks(TREE)}
    hardware = tasks["hardware"]
    assert "energy_joules_per_decision" in hardware.measures
    assert "null" in hardware.blocked_reason


# -- the validator ---------------------------------------------------------
def test_a_task_naming_an_unverified_suite_cannot_be_ready(tmp_path) -> None:
    path = _write(tmp_path, _task(status="ready", suites=["banking77"]))
    with pytest.raises(TaskError, match="still blocked"):
        load_task(path)


def test_a_blocked_task_must_say_what_it_waits_for(tmp_path) -> None:
    path = _write(tmp_path, _task(blocked_reason=""))
    with pytest.raises(TaskError, match="waiting for"):
        load_task(path)


def test_an_unknown_track_is_refused(tmp_path) -> None:
    path = _write(tmp_path, _task(track="fine_tuned"))
    with pytest.raises(TaskError, match="not one of"):
        load_task(path)


def test_a_task_in_the_wrong_family_directory_is_refused(tmp_path) -> None:
    path = _write(tmp_path, _task(family="public"), family="enterprise")
    with pytest.raises(TaskError, match="lives in benchmarks/enterprise"):
        load_task(path)


def test_an_unknown_suite_is_refused(tmp_path) -> None:
    path = _write(tmp_path, _task(suites=["not-a-suite"]))
    with pytest.raises(TaskError, match="not-a-suite"):
        load_task(path)


def test_unknown_fields_are_refused(tmp_path) -> None:
    path = _write(tmp_path, _task(score=0.94))
    with pytest.raises(TaskError, match="unknown field"):
        load_task(path)


def test_a_task_must_name_a_measure(tmp_path) -> None:
    path = _write(tmp_path, _task(measures=[]))
    with pytest.raises(TaskError, match="at least one measure"):
        load_task(path)


def test_a_wrong_format_is_refused(tmp_path) -> None:
    path = _write(tmp_path, _task(format="jev-task/2"))
    with pytest.raises(TaskError, match="is not a jev-task/1"):
        load_task(path)


def test_a_template_task_needs_no_blocker(tmp_path) -> None:
    path = _write(tmp_path, _task(status="template", blocked_reason=""))
    assert load_task(path).runnable is False


# -- the command -----------------------------------------------------------
def test_the_command_lists_the_tree(capsys) -> None:
    assert main(["tasks", "--directory", TREE]) == 0
    out = capsys.readouterr().out
    assert "5 tasks across 5 families" in out
    assert "0 runnable" in out
    assert "policy-updates" in out


def test_the_command_prints_json(capsys) -> None:
    assert main(["tasks", "--directory", TREE, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["runnable"] == 0
    assert len(payload["tasks"]) == 5


def test_the_command_names_a_missing_tree(capsys) -> None:
    assert main(["tasks", "--directory", "/nonexistent-benchmarks"]) == 1
    assert "no benchmark task tree" in capsys.readouterr().err
