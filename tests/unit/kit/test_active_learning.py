"""What to label next (SPECS.md §14.5).

The ranking rule is tested directly, then the command against a real model. The
properties worth protecting are the ones a naive implementation gets wrong: a queue
full of near-duplicates, a rare class that never appears because every example is
confident, and a signal that is quietly reported as zero when it was never measured.
"""

from __future__ import annotations

import csv
import json

import pytest

from jevkit.active_learning import known_confusions, recommend, tokens
from jevkit.cli.main import main

PHRASES = {
    "FRAUD": ("my credit card was stolen", "unrecognised transaction on my account"),
    "PAYMENTS": ("my card payment was declined", "the transfer has not arrived"),
}


def _rows(*items):
    return list(items)


# -- the ranking rule ------------------------------------------------------
def test_an_uncertain_example_outranks_a_confident_one() -> None:
    queue = recommend(
        _rows(
            ("confident", "my card was stolen", "FRAUD", 0.99),
            ("unsure", "something odd happened", "FRAUD", 0.52),
        ),
        count=1,
    )
    assert [candidate.request_id for candidate in queue.candidates] == ["unsure"]
    assert "low confidence" in queue.candidates[0].reasons


def test_a_rare_class_is_preferred_over_its_frequency() -> None:
    queue = recommend(
        _rows(
            ("common", "my card was stolen", "FRAUD", 0.60),
            ("rare", "refund not arrived", "PAYMENTS", 0.60),
        ),
        count=1,
        support={"FRAUD": 1000, "PAYMENTS": 5},
    )
    assert queue.candidates[0].request_id == "rare"
    assert "rare class" in queue.candidates[0].reasons


def test_an_abstention_is_always_first() -> None:
    queue = recommend(
        _rows(
            ("confident", "my card was stolen", "FRAUD", 1.0),
            ("abstained", "unclear complaint", None, 0.2),
        ),
        count=1,
    )
    candidate = queue.candidates[0]
    assert candidate.request_id == "abstained"
    assert "abstained" in candidate.reasons


def test_the_queue_does_not_spend_itself_on_near_duplicates() -> None:
    """Uncertainty alone returns ten paraphrases of one question."""

    queue = recommend(
        _rows(
            ("first", "my credit card was stolen yesterday", "FRAUD", 0.50),
            ("duplicate", "my credit card was stolen yesterday evening", "FRAUD", 0.50),
            ("different", "the transfer has not arrived", "PAYMENTS", 0.60),
        ),
        count=2,
    )
    picked = [candidate.request_id for candidate in queue.candidates]
    assert "first" in picked
    assert "different" in picked, "a near-duplicate must not take the second slot"
    assert any("adds new vocabulary" in candidate.reasons for candidate in queue.candidates)


def test_a_class_the_model_confuses_gets_a_boost() -> None:
    without = recommend(_rows(("a", "my card was stolen", "FRAUD", 0.6)), count=1)
    with_confusions = recommend(
        _rows(("a", "my card was stolen", "FRAUD", 0.6)),
        count=1,
        confusions={"FRAUD": {"PAYMENTS"}},
    )
    assert with_confusions.candidates[0].score > without.candidates[0].score
    assert "class the model confuses" in with_confusions.candidates[0].reasons


def test_the_report_says_rule_disagreement_was_never_measured() -> None:
    queue = recommend(_rows(("a", "my card was stolen", "FRAUD", 0.6)))
    payload = queue.to_dict()
    assert payload["unavailable_signals"] == ["rule_disagreement"]
    assert any("rule disagreement is not measured" in note for note in payload["notes"])


def test_the_report_names_the_missing_evaluation_and_the_weights() -> None:
    queue = recommend(_rows(("a", "my card was stolen", "FRAUD", 0.6)))
    notes = "\n".join(queue.to_dict()["notes"])
    assert "jevkit evaluate" in notes
    assert queue.to_dict()["weights"]["uncertainty"] == 0.5


def test_counts_and_skips_are_reported() -> None:
    queue = recommend(
        _rows(
            ("scored", "my card was stolen", "FRAUD", 0.6),
            ("unscored", "no candidates", None, None),
        )
    )
    assert queue.pool_size == 2
    assert queue.scored == 1
    assert queue.skipped == 1


def test_an_empty_pool_says_so_instead_of_returning_nothing() -> None:
    queue = recommend([])
    assert queue.candidates == ()
    assert "no scorable example" in queue.notes[0]


def test_a_bad_count_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        recommend(_rows(("a", "x", "A", 0.5)), count=0)


def test_ranks_are_assigned_in_output_order() -> None:
    queue = recommend(_rows(("a", "one two three", "A", 0.6), ("b", "four five six", "B", 0.7)), count=2)
    payload = queue.to_dict()
    assert [row["rank"] for row in payload["candidates"]] == [1, 2]


def test_tokens_ignore_short_words_and_case() -> None:
    assert tokens("My card was STOLEN by an agent") == {"card", "stolen", "was", "agent"}


def test_confusions_come_from_the_evaluation_matrix() -> None:
    confusion = {"FRAUD": {"FRAUD": 10, "PAYMENTS": 3}, "PAYMENTS": {"PAYMENTS": 8, "FRAUD": 1}}
    assert known_confusions(confusion) == {"FRAUD": {"PAYMENTS"}, "PAYMENTS": {"FRAUD"}}


def test_no_evaluation_report_means_no_confusions() -> None:
    assert known_confusions({}) == {}
    assert known_confusions(None) == {}


# -- the command -----------------------------------------------------------
def _dataset(path, per_label: int = 40) -> str:
    rows = [
        {"question": f"{PHRASES[label][index % 2]} (ref {index})", "label": label}
        for label in PHRASES
        for index in range(per_label)
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question", "label"])
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    from jevkit.cli.paths import ProjectPaths

    root = tmp_path_factory.mktemp("review")
    project = root / "claims"
    assert main(["init", "claims", "--directory", str(project)]) == 0
    assert main(["-C", str(project), "data", "import", _dataset(root / "claims.csv")]) == 0
    assert main(["-C", str(project), "data", "split", "--licence-reviewed"]) == 0
    assert main(["-C", str(project), "train"]) == 0
    return ProjectPaths(str(project))


def _pool(path, prompts) -> str:
    with open(path, "w", encoding="utf-8") as handle:
        for index, prompt in enumerate(prompts):
            handle.write(json.dumps({"id": f"pool-{index}", "question": prompt}) + "\n")
    return str(path)


def _json(project, *args):
    import contextlib
    import io

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = main(["-C", project.root, *args, "--json"])
    assert code == 0, buffer.getvalue()
    return json.loads(buffer.getvalue())


def test_the_command_ranks_a_pool_and_writes_a_csv(project, tmp_path) -> None:
    pool = _pool(
        tmp_path / "pool.jsonl",
        [
            "my card was stolen",
            "there is a strange charge I do not recognise",
            "what is the weather",
            "my payment was declined",
        ],
    )

    report = _json(project, "data", "review", "--pool", pool, "--count", "3")

    assert report["requested"] == 3
    assert report["scored"] == 4
    assert report["queue_path"] and report["queue_path"].endswith("labelling_queue.csv")
    with open(report["queue_path"], newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert rows[0]["rank"] == "1"
    assert rows[0]["question"]
    assert rows[0]["predicted"] in {"FRAUD", "PAYMENTS"}


def test_the_command_writes_the_queue_where_asked(project, tmp_path) -> None:
    pool = _pool(tmp_path / "pool.jsonl", ["my card was stolen", "payment declined"])

    report = _json(project, "data", "review", "--pool", pool, "--out", "artifacts/queue-1.csv")

    assert report["queue_path"].endswith("queue-1.csv")


def test_the_command_prints_without_writing_on_request(project, tmp_path) -> None:
    pool = _pool(tmp_path / "pool.jsonl", ["my card was stolen"])
    report = _json(project, "data", "review", "--pool", pool, "--no-write")
    assert report["queue_path"] is None


def test_the_command_needs_a_trained_model(tmp_path, capsys) -> None:
    project = tmp_path / "empty"
    assert main(["init", "empty", "--directory", str(project)]) == 0
    pool = _pool(tmp_path / "pool.jsonl", ["my card was stolen"])

    assert main(["-C", str(project), "data", "review", "--pool", pool]) == 1
    assert "run 'jevkit train' first" in capsys.readouterr().err


def test_the_command_refuses_an_unknown_pool_field(project, tmp_path, capsys) -> None:
    path = tmp_path / "odd.jsonl"
    path.write_text(json.dumps({"question": "hi", "answer": "A"}) + "\n", encoding="utf-8")

    assert main(["-C", project.root, "data", "review", "--pool", str(path)]) == 1
    assert "unknown field" in capsys.readouterr().err


def test_the_text_output_explains_the_signals(project, tmp_path, capsys) -> None:
    pool = _pool(tmp_path / "pool.jsonl", ["my card was stolen", "unknown charge appeared"])
    assert main(["-C", project.root, "data", "review", "--pool", pool]) == 0
    out = capsys.readouterr().out
    assert "Labelling queue:" in out
    assert "heuristic ranking rule" in out
    assert "Queue written to" in out
