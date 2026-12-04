"""The SystemOne adapter: benchmarking Jev, Clef or a Jevkit deployment (JEV-029).

The adapter is tested against a stub HTTP server rather than against TypeSafe:
a unit test that needs an API key and a network is a test nobody can run, and
what is being tested here is the translation - request out, answer back, error
surfaced - not somebody else's uptime.

The measurement itself lives in ``docs/interop.md``; this file only checks that
both sides of the wire are mapped correctly, because a wrong mapping would
produce a number that looks like a quality difference.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from jevkit_contracts.decision import DecisionRequest

from jevkit_bench.adapters import AdapterError, Prediction, build_adapter, validate_predictions
from jevkit_bench.adapters.systemone import SystemOneAdapter

LABELS = ("FRAUD", "PAYMENTS", "GENERAL_SUPPORT")


class _Stub:
    """A one-endpoint HTTP server that answers with whatever the test queued."""

    def __init__(self) -> None:
        self.status = 200
        self.reply: dict = {}
        self.seen: list[dict] = []
        self.headers: list[dict] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # noqa: N802 - http.server naming
                length = int(self.headers.get("Content-Length") or 0)
                stub.seen.append(json.loads(self.rfile.read(length) or b"{}"))
                stub.headers.append(dict(self.headers))
                body = json.dumps(stub.reply).encode("utf-8")
                self.send_response(stub.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:  # keep the test output quiet
                return None

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        # a tight poll interval keeps teardown off the critical path: the default
        # half-second poll would add 0.5 s per test to a suite that opens a port
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )

    def __enter__(self) -> "_Stub":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()

    @property
    def url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}/v1/systemone"

    def answer(self, label: str = "FRAUD", confidence: float = 0.8) -> None:
        self.status = 200
        self.reply = {
            "model": "jev-1.14",
            "answers": {
                "decision": {
                    "type": "choice",
                    "choice": label,
                    "confidence": confidence,
                    "probabilities": {LABELS[0]: 0.8, LABELS[1]: 0.15, LABELS[2]: 0.05},
                }
            },
            "usage": {"input_tokens": 30, "output_tokens": 2},
        }


@pytest.fixture()
def stub():
    with _Stub() as server:
        yield server


def _request(question: str = "my card was stolen", context: str = "") -> DecisionRequest:
    return DecisionRequest(question=question, context=context, choices=LABELS)


# -- the translation ------------------------------------------------------
def test_a_choice_answer_becomes_a_prediction(stub):
    stub.answer("FRAUD", 0.8)
    adapter = SystemOneAdapter(base_url=stub.url, model="jev-latest")
    predictions = adapter.predict([_request()])
    assert len(predictions) == 1
    prediction = predictions[0]
    assert isinstance(prediction, Prediction)
    assert prediction.label == "FRAUD"
    assert prediction.confidence == pytest.approx(0.8)
    assert prediction.probabilities["PAYMENTS"] == pytest.approx(0.15)
    assert prediction.latency_ms > 0.0
    validate_predictions([_request()], predictions)


def test_the_request_carries_one_choice_question_with_the_labels(stub):
    stub.answer()
    adapter = SystemOneAdapter(base_url=stub.url, model="~typesafe/jev-latest")
    adapter.predict([_request("my card was stolen", "the card was used abroad")])
    body = stub.seen[0]
    assert body["model"] == "~typesafe/jev-latest"
    assert body["state"] == "the card was used abroad"
    question = body["questions"]["decision"]
    assert question["type"] == "choice"
    assert question["instructions"] == "my card was stolen"
    assert list(question["criteria"]) == list(LABELS)


def test_without_context_the_text_is_the_state_and_the_instruction_is_the_task(stub):
    stub.answer()
    adapter = SystemOneAdapter(base_url=stub.url, instructions="Route this message.")
    adapter.predict([_request("my card was stolen")])
    body = stub.seen[0]
    assert body["state"] == "my card was stolen"
    assert body["questions"]["decision"]["instructions"] == "Route this message."


def test_criteria_descriptions_are_sent_when_supplied(stub):
    stub.answer()
    adapter = SystemOneAdapter(
        base_url=stub.url, descriptions={"FRAUD": "a card used by someone else"}
    )
    adapter.predict([_request()])
    criteria = stub.seen[0]["questions"]["decision"]["criteria"]
    assert criteria["FRAUD"] == "a card used by someone else"
    # a label with no description is sent as itself rather than omitted: the key
    # is what the answer names, so dropping it would remove a choice
    assert criteria["PAYMENTS"] == "PAYMENTS"


def test_the_bearer_token_is_sent_and_never_described(stub):
    stub.answer()
    secret = "sk-or-v1-not-a-real-key-000000000000"
    adapter = SystemOneAdapter(base_url=stub.url, api_key=secret)
    adapter.predict([_request()])
    assert stub.headers[0]["Authorization"] == f"Bearer {secret}"
    assert secret not in json.dumps(adapter.describe())
    assert secret not in repr(adapter)


def test_one_call_per_request_is_what_makes_latency_measurable(stub):
    stub.answer()
    adapter = SystemOneAdapter(base_url=stub.url)
    adapter.predict([_request("first"), _request("second")])
    assert len(stub.seen) == 2


# -- refusals are errors, not wrong answers -------------------------------
def test_a_422_naming_the_labels_becomes_an_adapter_error_with_that_sentence(stub):
    stub.status = 422
    stub.reply = {
        "detail": [
            {
                "loc": ["body", "questions", "decision", "criteria"],
                "msg": "this deployment was trained on FRAUD, PAYMENTS; 'GENERAL_SUPPORT' is not "
                "among them",
                "type": "value_error",
            }
        ]
    }
    adapter = SystemOneAdapter(base_url=stub.url)
    with pytest.raises(AdapterError, match="trained on FRAUD, PAYMENTS"):
        adapter.predict([_request()])


def test_a_400_string_detail_is_reported(stub):
    stub.status = 400
    stub.reply = {"detail": "image assets are not supported by this deployment"}
    adapter = SystemOneAdapter(base_url=stub.url)
    with pytest.raises(AdapterError, match="image assets"):
        adapter.predict([_request()])


def test_a_body_that_is_not_an_answer_is_reported_not_scored(stub):
    stub.status = 200
    stub.reply = {"hello": "world"}
    adapter = SystemOneAdapter(base_url=stub.url)
    with pytest.raises(AdapterError, match="not a SystemOne answer"):
        adapter.predict([_request()])


def test_a_request_without_choices_never_reaches_the_wire(stub):
    # DecisionRequest itself refuses fewer than two choices, so this stands in for
    # a task loader that hands the adapter something duck-typed and empty: the
    # adapter says what is missing instead of asking the endpoint to guess.
    from types import SimpleNamespace

    adapter = SystemOneAdapter(base_url=stub.url)
    with pytest.raises(AdapterError, match="no choices"):
        adapter.predict([SimpleNamespace(question="x", context="y", choices=None, request_id="r1")])
    assert stub.seen == []


def test_a_label_outside_the_choices_is_refused_by_the_contract(stub):
    stub.answer("REFUNDS")
    adapter = SystemOneAdapter(base_url=stub.url)
    with pytest.raises(AdapterError, match="chosen label 'REFUNDS' is not in the probability"):
        adapter.predict([_request()])


def test_a_missing_confidence_falls_back_to_the_chosen_probability(stub):
    stub.reply = {
        "model": "jev",
        "answers": {
            "decision": {
                "type": "choice",
                "choice": "PAYMENTS",
                "probabilities": {"FRAUD": 0.1, "PAYMENTS": 0.7, "GENERAL_SUPPORT": 0.2},
            }
        },
    }
    adapter = SystemOneAdapter(base_url=stub.url)
    assert adapter.predict([_request()])[0].confidence == pytest.approx(0.7)


def test_an_unreachable_endpoint_names_the_url():
    adapter = SystemOneAdapter(base_url="http://127.0.0.1:9/v1/systemone", timeout=1.0)
    with pytest.raises(AdapterError, match="could not be reached"):
        adapter.predict([_request()])


# -- construction ---------------------------------------------------------
def test_the_adapter_is_reachable_from_the_cli_spec():
    for spec in ("systemone", "jev", "clef"):
        adapter = build_adapter(
            spec, endpoint="http://127.0.0.1:8080/v1/systemone", remote_model="jev-latest"
        )
        assert isinstance(adapter, SystemOneAdapter)
        assert adapter.model == "jev-latest"


def test_a_spec_without_an_endpoint_says_what_to_point_it_at():
    with pytest.raises(AdapterError, match="jevkit serve --systemone"):
        build_adapter("jev")


def test_a_bad_url_is_refused_at_construction():
    with pytest.raises(AdapterError, match="http://"):
        SystemOneAdapter(base_url="api.typesafe.ai/v1/systemone")
    with pytest.raises(AdapterError, match="model"):
        SystemOneAdapter(base_url="https://api.typesafe.ai/v1/systemone", model="")
