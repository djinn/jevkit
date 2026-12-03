"""``jevkit shadow`` - champion versus challenger on one window of requests.

The counting is tested against stubs, because a stub can be made to disagree on
purpose. The command path is tested against real bundles, because that is where an
identical copy, an unreadable window or a written report becomes a fact about the
tool rather than about the arithmetic.
"""

from __future__ import annotations

import json
import os
import shutil
from types import SimpleNamespace

import pytest

from jevkit.cli.main import main
from jevkit.cli.paths import ProjectPaths
from jevkit.cli.shadow_cmds import (
    MINIMUM_LABELLED,
    ShadowCommandError,
    compare_models,
    render_shadow,
    shadow_report,
)
from jevkit.cli.window import Request


class _Stub:
    """An engine that answers from a script."""

    def __init__(self, answers, *, version="jevkit-stub"):
        self.answers = answers
        self.model_version = version
        self.index = 0

    def decide(self, request):  # noqa: ARG002 - the script decides
        decision, abstained = self.answers[self.index % len(self.answers)]
        self.index += 1
        return SimpleNamespace(decision=decision, abstained=abstained)


def _requests(count: int, *, truth: str | None = None, choices=("A", "B")) -> list[Request]:
    return [
        Request(
            request_id=f"r{index}",
            question="q",
            context="",
            choices=choices,
            truth=truth,
        )
        for index in range(count)
    ]


def _right(n: int) -> list[tuple[str, bool]]:
    return [("A", False)] * n


def _wrong(n: int) -> list[tuple[str, bool]]:
    return [("B", False)] * n


# -- the counting ---------------------------------------------------------
def test_disagreement_is_counted_as_changed_decisions():
    report = compare_models(_Stub(_right(5)), _Stub(_wrong(5)), _requests(5))
    assert report.requests == 5
    assert report.changed == 5
    assert report.agreement == 0.0
    assert report.transitions == {"A": {"B": 5}}


def test_agreement_is_the_share_that_did_not_move():
    challenger = _Stub([("A", False)] + [("B", False)] * 3)
    report = compare_models(_Stub(_right(4)), challenger, _requests(4))
    assert report.agreement == 0.25
    assert report.changed == 3
    assert report.transitions == {"A": {"A": 1, "B": 3}}


def test_a_label_changes_agreement_into_accuracy():
    report = compare_models(
        _Stub(_right(10)), _Stub(_wrong(10)), _requests(10, truth="A"), )
    assert report.labelled == 10
    assert report.champion_correct == 10
    assert report.challenger_correct == 0
    assert report.accuracy_delta == -1.0
    assert report.champion_wins == 10
    assert report.challenger_wins == 0


def test_an_unlabelled_window_reports_no_accuracy_rather_than_zero():
    report = compare_models(_Stub(_right(10)), _Stub(_wrong(10)), _requests(10))
    assert report.labelled == 0
    assert report.accuracy_delta is None
    payload = report.to_dict()
    assert payload["accuracy_delta"] is None
    assert "no labels" in render_shadow(payload).replace("carries no labels, so", "no labels")


def test_abstention_changes_are_counted_separately():
    champion = _Stub([("A", False)] * 3)
    challenger = _Stub([(None, True)] * 3)
    report = compare_models(champion, challenger, _requests(3))
    assert report.abstention_change == 3
    assert report.transitions == {"A": {"<abstained>": 3}}


def test_a_request_without_candidates_for_both_models_is_skipped():
    report = compare_models(
        _Stub(_right(2)), _Stub(_right(2)), _requests(2, choices=()), champion_labels=()
    )
    assert report.requests == 0
    assert report.skipped == 2


# -- the rule -------------------------------------------------------------
def test_a_promotion_needs_the_minimum_number_of_labelled_requests():
    champion = _Stub(_wrong(MINIMUM_LABELLED - 1))
    challenger = _Stub(_right(MINIMUM_LABELLED - 1))
    report = compare_models(
        champion, challenger, _requests(MINIMUM_LABELLED - 1, truth="A")
    )
    assert report.recommendation == "insufficient_evidence"
    assert any("needs 30" in note for note in report.notes)


def test_a_challenger_that_fixes_decisions_without_breaking_any_is_a_candidate():
    report = compare_models(
        _Stub(_right(1) + _wrong(1)), _Stub(_right(2)), _requests(2, truth="A")
    )
    assert report.recommendation == "insufficient_evidence"  # two examples is not evidence


def test_the_promotion_rule_fires_only_on_a_clean_record():
    champion = _Stub(_right(1) + _wrong(MINIMUM_LABELLED - 1))
    challenger = _Stub([("A", False)] * MINIMUM_LABELLED)
    report = compare_models(champion, challenger, _requests(MINIMUM_LABELLED, truth="A"))
    assert report.challenger_wins == MINIMUM_LABELLED - 1
    assert report.champion_wins == 0
    assert report.recommendation == "consider_promotion"
    assert "broke none" in " ".join(report.notes)


def test_a_challenger_that_loses_more_than_it_wins_is_rejected():
    champion = _Stub(_right(5) + _wrong(5))
    challenger = _Stub([("A", False)] * 5 + [("B", False)] * 5)
    report = compare_models(champion, challenger, _requests(10, truth="A"))
    assert report.recommendation == "insufficient_evidence"
    report = compare_models(
        _Stub(_right(MINIMUM_LABELLED + 3)),
        _Stub([("B", False)] * 3 + [("A", False)] * MINIMUM_LABELLED),
        _requests(MINIMUM_LABELLED + 3, truth="A"),
    )
    assert report.champion_wins == 3
    assert report.challenger_wins == 0
    assert report.accuracy_delta < 0
    assert report.recommendation == "no_action"


def test_a_trade_without_a_winner_is_an_invitation_to_look_longer():
    champion = _Stub([("A", False), ("B", False)] * MINIMUM_LABELLED)
    challenger = _Stub([("B", False), ("A", False)] * MINIMUM_LABELLED)
    report = compare_models(champion, challenger, _requests(MINIMUM_LABELLED * 2, truth="A"))
    assert report.challenger_wins == report.champion_wins
    assert report.recommendation == "investigate"


# -- the command ----------------------------------------------------------
@pytest.fixture()
def champion(bundle_directory) -> str:
    return bundle_directory


@pytest.fixture()
def challenger(tmp_path, bundle_directory) -> str:
    """A real second bundle: the same weights at int8, so the head differs."""

    destination = str(tmp_path / "challenger")
    shutil.copytree(bundle_directory, destination)
    from jevkit.export import quantize_bundle

    quantize_bundle(destination)
    return destination


def _window(path, *, count: int = 40, label: str | None = "PAYMENTS") -> str:
    with open(path, "w", encoding="utf-8") as handle:
        for index in range(count):
            payload: dict = {
                "question": "my card payment was declined at the store" if index % 2 else
                "someone used my card overseas",
                "choices": ["FRAUD", "PAYMENTS", "GENERAL_SUPPORT"],
            }
            if label is not None:
                payload["label"] = label
            handle.write(json.dumps(payload) + "\n")
    return str(path)


def test_shadowing_a_copy_of_the_champion_is_refused(tmp_path, champion):
    copy = str(tmp_path / "copy")
    shutil.copytree(champion, copy)
    with pytest.raises(ShadowCommandError, match="identical head weights"):
        shadow_report(
            ProjectPaths(tmp_path),
            champion=champion,
            challenger=copy,
            window=_window(tmp_path / "w.jsonl"),
            write=False,
        )


def test_the_same_directory_twice_is_refused_by_name(tmp_path, champion):
    with pytest.raises(ShadowCommandError, match="same directory"):
        shadow_report(
            ProjectPaths(tmp_path),
            champion=champion,
            challenger=champion + "/",
            window=_window(tmp_path / "w.jsonl"),
            write=False,
        )


def test_a_missing_bundle_names_the_directory(tmp_path, champion):
    with pytest.raises(ShadowCommandError, match="no challenger bundle"):
        shadow_report(
            ProjectPaths(tmp_path),
            champion=champion,
            challenger=str(tmp_path / "nope"),
            window=_window(tmp_path / "w.jsonl"),
            write=False,
        )


def test_a_window_with_an_unknown_field_is_refused(tmp_path, champion, challenger):
    path = tmp_path / "w.jsonl"
    path.write_text('{"question": "x", "lable": "PAYMENTS"}\n', encoding="utf-8")
    with pytest.raises(ShadowCommandError, match="unknown field"):
        shadow_report(
            ProjectPaths(tmp_path), champion=champion, challenger=challenger, window=str(path),
            write=False,
        )


def test_the_report_is_written_without_request_text(tmp_path, champion, challenger):
    paths = ProjectPaths(str(tmp_path / "claims"))
    os.makedirs(paths.artifacts_dir, exist_ok=True)
    payload = shadow_report(
        paths,
        champion=champion,
        challenger=challenger,
        window=_window(tmp_path / "w.jsonl"),
    )
    assert payload["report_path"].endswith("shadow.json")
    stored = open(payload["report_path"], encoding="utf-8").read()
    assert "contains_request_text" in stored
    assert "declined at the store" not in stored
    assert payload["contains_request_text"] is False
    assert payload["challenger_version"].endswith("-int8")


def test_no_write_leaves_no_report(tmp_path, champion, challenger):
    paths = ProjectPaths(str(tmp_path / "claims"))
    payload = shadow_report(
        paths,
        champion=champion,
        challenger=challenger,
        window=_window(tmp_path / "w.jsonl"),
        write=False,
    )
    assert payload["report_path"] is None
    assert not os.path.exists(os.path.join(paths.artifacts_dir, "shadow.json"))


def test_the_command_prints_a_text_report(tmp_path, champion, challenger, capsys):
    window = _window(tmp_path / "w.jsonl")
    assert main(["shadow", "--champion", champion, "--challenger", challenger, "--window", window,
                 "--no-write"]) == 0
    out = capsys.readouterr().out
    assert "Agreement:" in out
    assert "Recommendation:" in out
    assert "latency is not reported" in out


def test_the_command_prints_json(tmp_path, champion, challenger, capsys):
    window = _window(tmp_path / "w.jsonl")
    assert main(["shadow", "--champion", champion, "--challenger", challenger, "--window", window,
                 "--no-write", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["requests"] == 40
    assert payload["recommendation"] in {
        "consider_promotion",
        "investigate",
        "no_action",
        "insufficient_evidence",
    }


def test_an_unlabelled_window_is_compared_on_agreement_alone(tmp_path, champion, challenger, capsys):
    window = _window(tmp_path / "w.jsonl", label=None)
    assert main(["shadow", "--champion", champion, "--challenger", challenger, "--window", window,
                 "--no-write"]) == 0
    out = capsys.readouterr().out
    assert "Accuracy: not measured" in out


def test_status_reports_the_last_shadow_run(tmp_path, champion, challenger, capsys):
    root = str(tmp_path / "claims")
    os.makedirs(os.path.join(root, "artifacts"), exist_ok=True)
    window = _window(tmp_path / "w.jsonl")
    assert main(["-C", root, "shadow", "--champion", champion, "--challenger", challenger,
                 "--window", window]) == 0
    capsys.readouterr()
    assert main(["-C", root, "status"]) == 0
    out = capsys.readouterr().out
    assert "Shadow:" in out
    assert "agreement" in out
