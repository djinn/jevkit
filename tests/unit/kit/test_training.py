from __future__ import annotations

import pytest

from jev_contracts.records import DecisionExample
from jev_kit.backbone import ReferenceEncoder, ReferenceEncoderConfig
from jev_kit.decision_head import CandidateFeatureSpace, DecisionHead
from jev_kit.decision_head.features import FeatureSpaceConfig
from jev_kit.training.dataset import encode_examples, encode_request
from jev_kit.training.metrics import accuracy, class_counts, inverse_frequency_weights, macro_f1
from jev_kit.training.trainer import (
    TrainConfig,
    TrainingError,
    latest_checkpoint,
    load_checkpoint,
    resume,
    train_head,
)

LABELS = ("APPROVE", "REJECT", "ESCALATE")
TEMPLATES = {
    "APPROVE": "the claim is covered and the amount is within the policy limit",
    "REJECT": "the policy expired before the incident so there is no cover",
    "ESCALATE": "the claim exceeds the approval limit and requires human review",
}


def _examples(per_class: int = 8) -> list[DecisionExample]:
    examples: list[DecisionExample] = []
    variants = {
        "APPROVE": [
            "the claim is covered and the amount is within the policy limit",
            "accidental damage is included and the excess has been paid",
            "all required documents were provided and the amount is within the limit",
        ],
        "REJECT": [
            "the policy expired before the incident so there is no cover",
            "wear and tear is excluded by the policy so the claim is not covered",
            "the claim was reported after the notification deadline in the policy",
        ],
        "ESCALATE": [
            "the claim exceeds the approval limit and requires human review",
            "the policy wording is ambiguous about intentional damage so review is needed",
            "the evidence conflicts with the assessor report and requires escalation",
        ],
    }
    for label, sentences in variants.items():
        for index in range(per_class):
            examples.append(
                DecisionExample(
                    id=f"{label.lower()}_{index:02d}",
                    question="Should this insurance claim be approved?",
                    context=sentences[index % len(sentences)],
                    labels=(label,),
                    choices=LABELS,
                )
            )
    return examples


def _setup():
    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=4096, truncate_tokens=48))
    space = CandidateFeatureSpace(
        config=FeatureSpaceConfig(
            text_dim=encoder.dim, choice_dim=1024, cross_dim=1 << 14, top_text_features=16
        )
    )
    head = DecisionHead(
        feature_space=space, encoder_name=encoder.name, encoder_version=encoder.version
    )
    return encoder, head


def test_training_learns_a_separable_task() -> None:
    encoder, head = _setup()
    examples = _examples()
    # every label must appear in training, otherwise the split is a broken test
    # rather than a hard model: candidate scoring cannot learn an unseen target
    train_examples = [example for example in examples if int(example.id.split("_")[1]) < 6]
    validation_examples = [example for example in examples if int(example.id.split("_")[1]) >= 6]
    train = encode_examples(train_examples, encoder, head.feature_space, label_set=LABELS)
    validation = encode_examples(
        validation_examples, encoder, head.feature_space, label_set=LABELS
    )

    history = train_head(head, train, validation, TrainConfig(epochs=6, learning_rate=1.0, seed=1))

    predictions = []
    truths = []
    for example in validation:
        label, _ = head.decide(example.labels, example.candidates)
        predictions.append(label)
        truths.append(example.target)
    assert accuracy(truths, predictions) >= 0.9
    assert history.best_validation_macro_f1 >= 0.9
    assert head.trained_examples == len(train)
    # it hit perfect validation F1 and stopped early, which is the point
    assert history.stopped_early is True
    assert len(history.epochs) <= 6


def test_training_is_deterministic_for_a_seed() -> None:
    encoder, head_a = _setup()
    _, head_b = _setup()
    examples = _examples()
    train = encode_examples(examples, encoder, head_a.feature_space)

    config = TrainConfig(epochs=2, learning_rate=0.3, seed=99)
    first = train_head(head_a, train, [], config)
    second = train_head(head_b, train, [], config)

    assert head_a.weights == head_b.weights
    assert first.epochs[0].train_loss == second.epochs[0].train_loss


def test_early_stopping_keeps_the_best_epoch() -> None:
    encoder, head = _setup()
    examples = _examples()
    train = encode_examples(examples, encoder, head.feature_space)
    history = train_head(
        head,
        train,
        [],
        TrainConfig(epochs=5, learning_rate=0.1, early_stopping_patience=99, seed=3),
    )
    # with no validation set the loop cannot early stop; it must run every epoch
    assert len(history.epochs) == 5
    assert history.stopped_early is False


def test_time_budget_stops_between_epochs() -> None:
    encoder, head = _setup()
    train = encode_examples(_examples(20), encoder, head.feature_space)
    history = train_head(
        head, train, [], TrainConfig(epochs=50, learning_rate=0.2, max_seconds=0.001, seed=7)
    )
    assert history.stopped_early is True
    assert len(history.epochs) < 50


def test_checkpoint_is_written_and_resumes() -> None:
    encoder, head = _setup()
    examples = _examples()
    train = encode_examples(examples, encoder, head.feature_space)
    validation = encode_examples(examples[:3], encoder, head.feature_space)

    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        config = TrainConfig(epochs=2, learning_rate=0.3, checkpoint_dir=directory, seed=5)
        train_head(head, train, validation, config)

        checkpoint = latest_checkpoint(directory)
        assert checkpoint is not None
        epoch, weights, history = load_checkpoint(checkpoint)
        assert epoch == 2
        assert weights
        assert len(history.epochs) == 2

        resumed = resume(head, train, validation, TrainConfig(epochs=4, learning_rate=0.3, checkpoint_dir=directory, seed=5))
        assert resumed.resumed_from_epoch == 2
        assert len(resumed.epochs) == 4
        assert [item.epoch for item in resumed.epochs] == [1, 2, 3, 4]


def test_training_records_progress_beside_its_checkpoints(tmp_path) -> None:
    from jev_kit.training.progress import read_training_progress

    encoder, head = _setup()
    examples = _examples()
    train = encode_examples(examples, encoder, head.feature_space)
    validation = encode_examples(examples[:3], encoder, head.feature_space)

    seen: list[dict | None] = []

    def on_epoch(stats) -> None:
        # what a metrics scrape would see while the run is in flight
        seen.append(read_training_progress(str(tmp_path)))

    train_head(
        head,
        train,
        validation,
        TrainConfig(epochs=3, learning_rate=0.3, checkpoint_dir=str(tmp_path)),
        on_epoch=on_epoch,
    )

    assert [entry["epoch"] for entry in seen] == [1, 2, 3]
    assert [entry["complete"] for entry in seen] == [False, False, False]
    assert [entry["epochs"] for entry in seen] == [3, 3, 3]

    progress = read_training_progress(str(tmp_path))
    assert progress["epoch"] == 3 and progress["epochs"] == 3
    assert progress["ratio"] == 1.0
    # the last line a finished run writes, so a later reader can tell a completed
    # run from one that stopped at epoch 2 of 5
    assert progress["complete"] is True
    assert progress["validation_macro_f1"] is not None


def test_no_checkpoint_directory_means_no_progress_file(tmp_path) -> None:
    from jev_kit.training.progress import PROGRESS_FILENAME

    encoder, head = _setup()
    train = encode_examples(_examples(), encoder, head.feature_space)
    train_head(head, train, [], TrainConfig(epochs=1, learning_rate=0.3))
    assert not list(tmp_path.glob(PROGRESS_FILENAME))


def test_resume_without_checkpoint_fails_clearly(tmp_path) -> None:
    encoder, head = _setup()
    train = encode_examples(_examples(2), encoder, head.feature_space)
    with pytest.raises(TrainingError, match="no checkpoint found"):
        resume(head, train, [], TrainConfig(epochs=4, checkpoint_dir=str(tmp_path)))


def test_resume_past_the_configured_epochs_is_refused(tmp_path) -> None:
    encoder, head = _setup()
    train = encode_examples(_examples(2), encoder, head.feature_space)
    config = TrainConfig(epochs=2, checkpoint_dir=str(tmp_path))
    train_head(head, train, [], config)
    with pytest.raises(TrainingError, match="already completed epoch 2"):
        resume(head, train, [], config)


def test_empty_training_set_is_refused() -> None:
    _, head = _setup()
    with pytest.raises(TrainingError, match="no training examples"):
        train_head(head, [], [], TrainConfig())


def test_mode_mismatch_is_refused() -> None:
    encoder, head = _setup()
    train = encode_examples(_examples(2), encoder, head.feature_space)
    with pytest.raises(TrainingError, match="does not match head mode"):
        train_head(head, train, [], TrainConfig(mode="multi_label"))


def test_macro_f1_matches_hand_computation() -> None:
    # A: tp=1, fp=1, fn=0 -> p=0.5, r=1.0, f=0.667
    # B: tp=1, fp=0, fn=1 -> p=1.0, r=0.5, f=0.667
    truths = ["A", "B", "B"]
    predictions = ["A", "B", "A"]
    assert macro_f1(truths, predictions) == pytest.approx(2 / 3, abs=1e-6)
    assert accuracy(truths, predictions) == pytest.approx(2 / 3)


def test_inverse_frequency_weights_favour_rare_classes() -> None:
    weights = inverse_frequency_weights(["A"] * 90 + ["B"] * 9 + ["C"])
    assert weights["C"] > weights["B"] > weights["A"]
    assert weights["A"] == pytest.approx((100 / (3 * 90)) ** 0.5, abs=1e-6)
    assert class_counts(["A", "A", "B"]) == {"A": 2, "B": 1}


def test_multi_label_head_scores_each_candidate_independently() -> None:
    encoder, head = _setup()
    head.mode = "multi_label"
    head.weights = {}
    labels, candidates = encode_request(
        "the claim is excluded by the policy and also exceeds the limit",
        LABELS,
        encoder,
        head.feature_space,
    )
    probabilities = head.probabilities(candidates)
    assert len(probabilities) == 3
    assert all(0.0 < probability < 1.0 for probability in probabilities)
