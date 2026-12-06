"""The SystemOne wire contract, served by Jevkit (JEV-029).

Two things are being checked here and they are different:

* **the wire format** - the request and answer documents, the error bodies, the
  model list, the status codes. A client written for TypeSafe's Jev or
  Cloudflare's Clef has to be able to send what it always sent and read what it
  always read;
* **the honesty of the answers** - the numbers come from the classifier in the
  bundle, so a question about labels the model was never trained on is refused
  rather than answered with noise dressed as a probability, and ``usage`` is not
  a bill.

Every test below is one of those two. There is no test asserting that the answers
are *good*: the reference encoder is a hashing encoder and this fixture is
fifteen sentences long, so a quality number here would measure the fixture.
"""

from __future__ import annotations

import json

import pytest

from jevkit.api import ApiConfig, ApiConfigError, DecisionApi
from jevkit.backbone import ReferenceEncoder, ReferenceEncoderConfig
from jevkit.calibration import Calibration
from jevkit.compat import SYSTEMONE_PATH
from jevkit.decision_head import CandidateFeatureSpace, DecisionHead
from jevkit.decision_head.features import FeatureSpaceConfig
from jevkit.export import write_bundle

TONE = ("angry", "calm", "excited")
URGENCY = ("Can wait", "Needs attention this week", "Needs attention today")
BINARY = ("no", "yes")

CONTEXTS = {
    "angry": "I was charged twice and nobody has answered me for a week. This is unacceptable.",
    "calm": "I was charged twice for my subscription this month. Could you refund the extra charge?",
    "excited": "Thank you, the new dashboard is great and I cannot wait to show the team!",
    "Can wait": "No rush at all, whenever someone has a moment.",
    "Needs attention this week": "Please look at this some time this week.",
    "Needs attention today": "This is blocking the whole team right now, please help today.",
    "no": "How do I change my password on the account page?",
    "yes": "Please refund the duplicate charge on my card this month.",
}


@pytest.fixture(scope="module")
def tone_api(tmp_path_factory) -> DecisionApi:
    return _api(tmp_path_factory.mktemp("tone"), TONE, "what is the tone of this message?")


@pytest.fixture(scope="module")
def urgency_api(tmp_path_factory) -> DecisionApi:
    return _api(tmp_path_factory.mktemp("urgency"), URGENCY, "how urgent is this message?")


@pytest.fixture(scope="module")
def binary_api(tmp_path_factory) -> DecisionApi:
    return _api(tmp_path_factory.mktemp("binary"), BINARY, "is this message about billing?")


def _api(root, labels, question: str) -> DecisionApi:
    directory = str(root / "dist")
    _write_bundle(directory, labels, question)
    return DecisionApi.from_bundle(directory, config=ApiConfig(systemone=True))


def _write_bundle(directory: str, labels: tuple[str, ...], question: str) -> None:
    from jevkit_contracts.records import DecisionExample
    from jevkit.training.dataset import encode_examples
    from jevkit.training.trainer import TrainConfig, train_head

    encoder = ReferenceEncoder(config=ReferenceEncoderConfig(dim=2048, truncate_tokens=48))
    space = CandidateFeatureSpace(
        config=FeatureSpaceConfig(text_dim=encoder.dim, choice_dim=1024, cross_dim=1 << 13)
    )
    head = DecisionHead(
        feature_space=space, encoder_name=encoder.name, encoder_version=encoder.version
    )
    examples = [
        DecisionExample(
            id=f"{label.lower().replace(' ', '_')}_{index:02d}",
            question=question,
            context=f"{CONTEXTS[label]} reference {index}",
            labels=(label,),
            choices=labels,
        )
        for label in labels
        for index in range(8)
    ]
    encoded = encode_examples(examples, encoder, space, label_set=labels)
    by_label: dict[str, list] = {}
    for item in encoded:
        by_label.setdefault(item.target, []).append(item)
    train, validation = [], []
    for items in by_label.values():
        train.extend(items[:6])
        validation.extend(items[6:])
    train_head(head, train, validation, TrainConfig(epochs=6, learning_rate=1.0, seed=5))
    write_bundle(
        directory,
        head=head,
        calibration=Calibration(),
        encoder=encoder,
        model_version="jevkit-1.0-systemone",
        known_labels=labels,
    )


def _post(api: DecisionApi, payload, *, headers=None):
    return api.handle(
        "POST",
        SYSTEMONE_PATH,
        json.dumps(payload).encode("utf-8"),
        headers=headers,
    )


def _decode(result) -> dict:
    return json.loads(result.body())


def _choice(instructions: str, criteria: tuple[str, ...]) -> dict:
    return {
        "type": "choice",
        "instructions": instructions,
        "criteria": {name: f"a {name} message" for name in criteria},
    }


# -- the wire format ------------------------------------------------------
def test_a_choice_question_is_answered_in_the_documented_shape(tone_api):
    result = _post(
        tone_api,
        {
            "model": "jevkit-latest",
            "state": "I was charged twice this month. Please refund the extra charge.",
            "questions": {"tone": _choice("What is the tone of this message?", TONE)},
        },
    )
    assert result.status == 200
    payload = _decode(result)
    answer = payload["answers"]["tone"]
    assert payload["model"] == "jevkit-1.0-systemone"
    assert set(payload) == {"model", "answers", "usage"}
    assert answer["type"] == "choice"
    assert answer["choice"] in TONE
    assert 0.0 <= answer["confidence"] <= 1.0
    assert set(answer["probabilities"]) == set(TONE)
    assert sum(answer["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)


def test_several_questions_share_one_request_and_are_answered_by_name(tone_api):
    result = _post(
        tone_api,
        {
            "model": "jevkit-latest",
            "state": "Please refund the duplicate charge.",
            "questions": {
                "tone": _choice("What is the tone?", TONE),
                "again": _choice("What is the tone, really?", TONE),
            },
        },
    )
    assert result.status == 200
    assert set(_decode(result)["answers"]) == {"tone", "again"}


def test_a_noul_question_is_the_probability_of_yes(binary_api):
    result = _post(
        binary_api,
        {
            "model": "jevkit-latest",
            "state": "Please refund the duplicate charge on my card this month.",
            "questions": {"billing": {"type": "noul", "instructions": "Is this about billing?"}},
        },
    )
    assert result.status == 200
    answer = _decode(result)["answers"]["billing"]
    assert answer["type"] == "noul"
    assert 0.0 <= answer["noul"] <= 1.0
    # the contract's NoulAnswer has two required keys and no confidence: a
    # probability of yes does not come with a separate certainty about it
    assert set(answer) == {"type", "noul"}


def test_a_score_is_the_probability_weighted_mean_of_the_level_indices(urgency_api):
    state = "This is blocking the whole team right now, please help today."
    instructions = "How urgent is this message?"
    score = _post(
        urgency_api,
        {
            "model": "jevkit-latest",
            "state": state,
            "questions": {
                "urgency": {"type": "score", "instructions": instructions, "criteria": list(URGENCY)}
            },
        },
    )
    # A score question's criteria *are* its levels, so the equivalent choice
    # question has to describe each level with its own text. Sending "a LOW
    # message" would be a different question, and since JEV-031 the description
    # is scored, so the two would no longer agree - correctly.
    choice = _post(
        urgency_api,
        {
            "model": "jevkit-latest",
            "state": state,
            "questions": {
                "urgency": {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": {level: level for level in URGENCY},
                }
            },
        },
    )
    answer = _decode(score)["answers"]["urgency"]
    probabilities = _decode(choice)["answers"]["urgency"]["probabilities"]
    assert answer["type"] == "score"
    assert answer["legend"] == {"0": URGENCY[0], "1": URGENCY[1], "2": URGENCY[2]}
    assert set(answer["probabilities"]) == {"0", "1", "2"}
    expected = sum(index * probabilities[level] for index, level in enumerate(URGENCY))
    assert answer["score"] == pytest.approx(expected, abs=1e-5)
    assert 0.0 <= answer["score"] <= len(URGENCY) - 1


def test_structured_state_and_instructions_are_accepted(binary_api):
    result = _post(
        binary_api,
        {
            "model": "jevkit-latest",
            "state": {"subject": "Duplicate charge", "message": "Please refund it."},
            "questions": {
                "billing": {
                    "type": "noul",
                    "instructions": {"task": "Identify billing questions."},
                }
            },
        },
    )
    assert result.status == 200
    assert "noul" in _decode(result)["answers"]["billing"]


def test_usage_is_a_word_count_and_says_nothing_about_output(binary_api):
    result = _post(
        binary_api,
        {
            "model": "jevkit-latest",
            "state": "one two three",
            "questions": {"billing": {"type": "noul", "instructions": "is this spam"}},
        },
    )
    usage = _decode(result)["usage"]
    assert usage == {"input_tokens": 6, "output_tokens": 0}


def test_identical_requests_produce_identical_bytes(tone_api):
    payload = {
        "model": "jevkit-latest",
        "state": "I was charged twice this month.",
        "questions": {"tone": _choice("What is the tone?", TONE)},
    }
    assert _post(tone_api, payload).body() == _post(tone_api, payload).body()


# -- the model list -------------------------------------------------------
def test_the_model_list_is_what_a_jev_client_reads(binary_api):
    payload = _decode(binary_api.handle("GET", "/v1/models"))
    assert payload["models"] == [
        {
            "name": "jevkit-1.0-systemone",
            "description": payload["models"][0]["description"],
            "release_date": payload["models"][0]["release_date"],
        }
    ]
    assert "no, yes" in payload["models"][0]["description"]
    assert "not from Jev or Clef" in payload["models"][0]["description"]
    assert len(payload["models"][0]["release_date"]) == 10
    # the Jevkit description is still there, so the limitations are not lost
    assert payload["limitations"]
    assert payload["model_version"] == "jevkit-1.0-systemone"


def test_the_model_list_is_not_advertised_without_the_flag(bundle_directory):
    api = DecisionApi.from_bundle(bundle_directory)
    assert "models" not in _decode(api.handle("GET", "/v1/models"))


# -- capability, not protocol --------------------------------------------
def test_a_choice_among_untrained_labels_names_the_trained_ones(binary_api):
    result = _post(
        binary_api,
        {
            "model": "jevkit-latest",
            "state": "Please refund the charge.",
            "questions": {"tone": _choice("What is the tone?", TONE)},
        },
    )
    assert result.status == 422
    detail = _decode(result)["detail"]
    assert detail[0]["loc"] == ["body", "questions", "tone", "criteria"]
    assert detail[0]["type"] == "value_error"
    assert "no, yes" in detail[0]["msg"]
    assert "angry" in detail[0]["msg"]


def test_a_noul_question_needs_a_binary_deployment(tone_api):
    result = _post(
        tone_api,
        {
            "model": "jevkit-latest",
            "state": "Please refund the charge.",
            "questions": {"billing": {"type": "noul", "instructions": "Is this billing?"}},
        },
    )
    assert result.status == 422
    message = _decode(result)["detail"][0]["msg"]
    assert "probability of yes" in message
    assert "angry, calm, excited" in message


def test_a_box_question_is_a_400_not_a_guess(tone_api):
    result = _post(
        tone_api,
        {
            "model": "jevkit-latest",
            "state": "photo",
            "questions": {"where": {"type": "box", "instructions": "Find the logo."}},
        },
    )
    assert result.status == 400
    detail = _decode(result)["detail"]
    assert isinstance(detail, str)
    assert "vision model" in detail


def test_image_assets_are_refused_before_any_answer_is_produced(tone_api):
    result = _post(
        tone_api,
        {
            "model": "jevkit-latest",
            "state": "photo-uuid",
            "questions": {"tone": _choice("What is the tone?", TONE)},
            "assets": {"photo-uuid": {"type": "image", "format": "png", "data_base64": "AAAA"}},
        },
    )
    assert result.status == 400
    assert "image" in _decode(result)["detail"]


# -- request validation ---------------------------------------------------
def test_missing_required_fields_are_422_issues_not_a_400(binary_api):
    result = _post(binary_api, {"questions": {"billing": {"type": "noul"}}})
    assert result.status == 422
    detail = _decode(result)["detail"]
    assert [issue["loc"] for issue in detail] == [["body", "model"], ["body", "state"]]
    assert detail[0]["type"] == "missing"


def test_an_unknown_question_type_lists_the_supported_ones(binary_api):
    result = _post(
        binary_api,
        {
            "model": "jevkit-latest",
            "state": "x",
            "questions": {"odd": {"type": "rank", "criteria": ["a", "b"]}},
        },
    )
    assert result.status == 422
    issue = _decode(result)["detail"][0]
    assert issue["loc"] == ["body", "questions", "odd", "type"]
    assert "choice, score, noul" in issue["msg"]


def test_a_choice_needs_criteria_and_a_score_needs_ordered_levels(binary_api):
    result = _post(
        binary_api,
        {
            "model": "jevkit-latest",
            "state": "x",
            "questions": {
                "tone": {"type": "choice", "instructions": "tone?"},
                "urgency": {"type": "score", "instructions": "urgency?", "criteria": {}},
            },
        },
    )
    assert result.status == 422
    locations = [issue["loc"] for issue in _decode(result)["detail"]]
    assert locations == [
        ["body", "questions", "tone", "criteria"],
        ["body", "questions", "urgency", "criteria"],
    ]


def test_a_score_with_too_many_levels_is_refused(binary_api):
    result = _post(
        binary_api,
        {
            "model": "jevkit-latest",
            "state": "x",
            "questions": {
                "urgency": {
                    "type": "score",
                    "instructions": "urgency?",
                    "criteria": [f"level {index}" for index in range(11)],
                }
            },
        },
    )
    assert result.status == 422
    assert "at most 10" in _decode(result)["detail"][0]["msg"]


def test_a_body_that_nests_deeper_than_the_contract_allows_is_a_400(binary_api):
    nested: object = "leaf"
    for _ in range(70):
        nested = {"level": nested}
    result = _post(
        binary_api,
        {
            "model": "jevkit-latest",
            "state": nested,
            "questions": {"billing": {"type": "noul", "instructions": "billing?"}},
        },
    )
    assert result.status == 400
    assert "64 levels" in _decode(result)["detail"]


def test_the_nesting_limit_accepts_exactly_the_documented_depth(binary_api):
    nested: object = "leaf"
    for _ in range(64):
        nested = {"level": nested}
    result = _post(
        binary_api,
        {
            "model": "jevkit-latest",
            "state": nested,
            "questions": {"billing": {"type": "noul", "instructions": "billing?"}},
        },
    )
    assert result.status == 200


def test_a_non_object_body_is_a_validation_error_not_a_500(binary_api):
    result = binary_api.handle("POST", SYSTEMONE_PATH, b"[1, 2, 3]")
    assert result.status == 422
    assert _decode(result)["detail"][0]["loc"] == ["body"]


def test_a_body_that_is_not_json_is_a_400_with_a_string_detail(binary_api):
    result = binary_api.handle("POST", SYSTEMONE_PATH, b"{not json")
    assert result.status == 400
    assert isinstance(_decode(result)["detail"], str)


def test_an_empty_body_is_a_400(binary_api):
    result = binary_api.handle("POST", SYSTEMONE_PATH, b"")
    assert result.status == 400
    assert "empty" in _decode(result)["detail"]


def test_infinity_is_refused_because_json_does_not_have_it(binary_api):
    # Python's json accepts NaN and Infinity; a client's parser does not.
    result = binary_api.handle(
        "POST", SYSTEMONE_PATH, b'{"model": "x", "state": NaN, "questions": {}}'
    )
    assert result.status == 400
    assert "finite" in _decode(result)["detail"]


def test_a_byte_order_mark_is_refused(binary_api):
    body = "\ufeff".encode("utf-8") + b'{"model": "x", "state": "y", "questions": {}}'
    result = binary_api.handle("POST", SYSTEMONE_PATH, body)
    assert result.status == 400
    assert "byte order mark" in _decode(result)["detail"]


# -- start-up and surface -------------------------------------------------
def test_the_mode_refuses_to_start_without_the_labels_it_would_need(tmp_path):
    _write_bundle(str(tmp_path / "dist"), BINARY, "is this about billing?")
    engine = DecisionApi.from_bundle(str(tmp_path / "dist")).engine
    with pytest.raises(ApiConfigError, match="labels it was trained on"):
        DecisionApi(engine=engine, config=ApiConfig(systemone=True))


def test_the_mode_refuses_to_start_without_a_release_date(tmp_path):
    _write_bundle(str(tmp_path / "dist"), BINARY, "is this about billing?")
    engine = DecisionApi.from_bundle(str(tmp_path / "dist")).engine
    with pytest.raises(ApiConfigError, match="release date"):
        DecisionApi(
            engine=engine,
            config=ApiConfig(systemone=True),
            known_labels=BINARY,
        )


def test_the_route_is_listed_only_when_it_is_served(binary_api):
    assert "POST /v1/systemone" in binary_api.routes()
    assert "POST /v1/decide" in binary_api.routes()


def test_the_contract_uses_the_bearer_token_the_rest_of_the_api_uses(tmp_path):
    _write_bundle(str(tmp_path / "dist"), BINARY, "is this about billing?")
    api = DecisionApi.from_bundle(
        str(tmp_path / "dist"),
        config=ApiConfig(systemone=True, api_key="a-sufficiently-long-key"),
    )
    body = json.dumps(
        {
            "model": "jevkit-latest",
            "state": "x",
            "questions": {"billing": {"type": "noul", "instructions": "billing?"}},
        }
    ).encode("utf-8")
    assert api.handle("POST", SYSTEMONE_PATH, body).status == 401
    assert (
        api.handle(
            "POST",
            SYSTEMONE_PATH,
            body,
            headers={"Authorization": "Bearer a-sufficiently-long-key"},
        ).status
        == 200
    )


def test_the_request_is_counted_under_the_contract_path(binary_api):
    _post(
        binary_api,
        {
            "model": "jevkit-latest",
            "state": "x",
            "questions": {"billing": {"type": "noul", "instructions": "billing?"}},
        },
    )
    text = binary_api.handle("GET", "/v1/metrics").text
    assert 'endpoint="/v1/systemone"' in text


def test_no_answer_or_error_carries_the_request_text(binary_api):
    state = "my card ending 4242 was charged twice"
    result = _post(
        binary_api,
        {
            "model": "jevkit-latest",
            "state": state,
            "questions": {"billing": {"type": "noul", "instructions": "billing?"}},
        },
    )
    assert result.status == 200
    assert "4242" not in result.body().decode("utf-8")
    refused = _post(
        binary_api,
        {
            "model": "jevkit-latest",
            "state": state,
            "questions": {"tone": _choice("What is the tone?", TONE)},
        },
    )
    assert refused.status == 422
    assert "4242" not in refused.body().decode("utf-8")
