"""The zero-shot scorer: label handling, caching and the arithmetic around it.

The scoring itself is three lines of cosine similarity; what can go wrong is the
bookkeeping around it - encoding the candidate set per example, predicting a label
that was never offered, or reporting a Macro-F1 that does not match the predictions
it was given. Those are testable without a 1.2 GB download by standing in for the
encoder.
"""

from __future__ import annotations

import importlib.util
import json
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SCRIPT = os.path.join(ROOT, "scripts", "zero_shot_backbone.py")


def _load():
    spec = importlib.util.spec_from_file_location("jevkit_zero_shot", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


class _Vector:
    def __init__(self, values):
        self.values = tuple(values)


class _StubEncoder:
    """Deterministic toy encoder: one dimension per known word."""

    batch_size = 2

    def __init__(self):
        self.calls: list[list[str]] = []

    def encode(self, texts):
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            lower = text.lower()
            vectors.append(
                _Vector(
                    (
                        1.0 if "alpha" in lower else 0.0,
                        1.0 if "beta" in lower else 0.0,
                        0.0,
                    )
                )
            )
        return vectors

    def describe(self):
        return {"name": "stub", "dim": 3}


@pytest.fixture()
def scorer(monkeypatch):
    module = _load()
    encoder = _StubEncoder()
    monkeypatch.setattr(module, "load_backbone", lambda *a, **k: encoder)
    return module, encoder


def _write(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _example(question, context, labels, choices=("ALPHA", "BETA", "GAMMA")):
    return {
        "id": question,
        "question": question,
        "context": context,
        "choices": list(choices),
        "labels": [labels],
    }


def test_label_style_changes_the_text_that_is_embedded(scorer):
    module, _ = scorer
    assert module.label_text("card_arrival", "raw") == "card_arrival"
    assert module.label_text("card_arrival", "words") == "card arrival"
    assert module.label_text("wrong_exchange_rate_for_cash-withdrawal", "words") == (
        "wrong exchange rate for cash withdrawal"
    )


def test_candidates_are_encoded_once_and_queries_in_batches(scorer, tmp_path):
    module, encoder = scorer
    data = tmp_path / "suite.jsonl"
    _write(
        data,
        [
            _example("q1", "alpha text", "ALPHA"),
            _example("q2", "beta text", "BETA"),
            _example("q3", "alpha again", "ALPHA"),
        ],
    )
    result = module.score(
        "qwen3-embedding-0.6b", str(tmp_path), str(data), style="raw", limit=None
    )
    # First call is the candidate set; the rest are query batches of at most 2.
    assert encoder.calls[0] == ["ALPHA", "BETA", "GAMMA"]
    assert [len(call) for call in encoder.calls[1:]] == [2, 1]
    assert result["candidates"] == 3
    assert result["examples"] == 3


def test_the_scorer_uses_context_not_the_constant_question(scorer, tmp_path):
    module, encoder = scorer
    data = tmp_path / "suite.jsonl"
    _write(data, [_example("Which intent?", "beta text", "BETA")])
    result = module.score("qwen3-embedding-0.6b", str(tmp_path), str(data), style="raw", limit=None)
    assert result["accuracy"] == 1.0
    assert encoder.calls[1] == ["beta text"]


def test_the_nearest_candidate_wins_and_a_tie_goes_to_the_first_offered(scorer):
    module, _ = scorer
    candidates = {
        "ALPHA": _Vector((1.0, 0.0, 0.0)),
        "BETA": _Vector((0.0, 1.0, 0.0)),
        "GAMMA": _Vector((0.0, 0.0, 1.0)),
    }
    assert module.nearest(_Vector((0.2, 0.9, 0.0)), candidates)[0] == "BETA"
    # An unrelated vector scores zero everywhere: the answer is still one of the
    # candidates, and the same one on every run.
    assert module.nearest(_Vector((0.0, 0.0, 0.0)), candidates)[0] == "ALPHA"
    # Anti-correlated is not nearest: ALPHA scores -1, so a zero-scoring candidate
    # beats it. Cosine is not a distance, and the choice of that matters.
    assert module.nearest(_Vector((-1.0, 0.0, 0.0)), candidates)[0] == "BETA"


def test_a_prediction_is_always_one_of_the_offered_candidates(scorer, tmp_path):
    module, _ = scorer
    data = tmp_path / "suite.jsonl"
    _write(
        data,
        [
            _example("q1", "nothing relevant", "ALPHA"),
            _example("q2", "beta words", "BETA"),
        ],
    )
    result = module.score("qwen3-embedding-0.6b", str(tmp_path), str(data), style="raw", limit=None)
    assert result["candidates"] == 3
    # 'nothing relevant' scores zero everywhere, so it lands on the first offered
    # candidate and the metric counts the example on its merits.
    assert result["accuracy"] == 1.0


def test_a_label_that_was_never_offered_is_refused(scorer, tmp_path):
    module, _ = scorer
    data = tmp_path / "suite.jsonl"
    _write(data, [_example("q1", "alpha", "DELTA", choices=("ALPHA", "BETA"))])
    with pytest.raises(SystemExit, match="never offered as candidates"):
        module.score("qwen3-embedding-0.6b", str(tmp_path), str(data), style="raw", limit=None)


def test_the_limit_applies_before_scoring(scorer, tmp_path):
    module, encoder = scorer
    data = tmp_path / "suite.jsonl"
    _write(data, [_example(f"q{i}", "alpha text", "ALPHA") for i in range(5)])
    result = module.score("qwen3-embedding-0.6b", str(tmp_path), str(data), style="raw", limit=2)
    assert result["examples"] == 2
    assert sum(len(call) for call in encoder.calls[1:]) == 2


def test_the_report_names_the_encoder_and_the_label_style(scorer, tmp_path):
    module, _ = scorer
    data = tmp_path / "suite.jsonl"
    _write(data, [_example("q1", "alpha text", "ALPHA")])
    result = module.score("qwen3-embedding-0.6b", str(tmp_path), str(data), style="words", limit=None)
    assert result["backbone"] == "qwen3-embedding-0.6b"
    assert result["encoder"]["name"] == "stub"
    assert result["label_style"] == "words"
    assert result["query_encode_ms_median"] >= 0.0
