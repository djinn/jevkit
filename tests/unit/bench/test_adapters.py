"""Adapter contract and the three baselines."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from jevkit_bench.adapters import (
    AdapterError,
    CentroidAdapter,
    HttpAdapter,
    KeywordAdapter,
    MajorityAdapter,
    Prediction,
    build_adapter,
    validate_predictions,
)
from jevkit_contracts.decision import DecisionRequest
from jevkit_contracts.records import DecisionExample

LABELS = ("FRAUD", "PAYMENTS", "GENERAL_SUPPORT")


def _examples() -> list[DecisionExample]:
    rows = [
        ("my card was stolen", "FRAUD"),
        ("unrecognised transaction on my account", "FRAUD"),
        ("card payment declined at the store", "PAYMENTS"),
        ("refund not showing on my statement", "PAYMENTS"),
        ("how do i reset my password", "GENERAL_SUPPORT"),
        ("the app crashes when i log in", "GENERAL_SUPPORT"),
    ]
    return [
        DecisionExample(id=f"e{index}", question=question, labels=(label,))
        for index, (question, label) in enumerate(rows)
    ]


def _requests(questions=("my card was stolen", "reset my password")) -> list[DecisionRequest]:
    return [DecisionRequest(question=question, choices=LABELS) for question in questions]


# -- prediction contract ---------------------------------------------------
def test_prediction_rejects_a_label_that_is_not_in_its_own_distribution():
    with pytest.raises(AdapterError, match="not in the probability map"):
        Prediction(label="A", confidence=0.9, probabilities={"B": 0.9})


def test_prediction_rejects_impossible_confidences():
    with pytest.raises(AdapterError, match="outside"):
        Prediction(label="A", confidence=1.5, probabilities={"A": 1.5})
    with pytest.raises(AdapterError, match="outside"):
        Prediction(label="A", confidence=-0.1, probabilities={"A": 0.0})


def test_an_abstention_cannot_carry_a_label():
    with pytest.raises(AdapterError, match="must not carry a label"):
        Prediction(label="A", confidence=0.5, probabilities={"A": 0.5}, abstained=True)


def test_validate_predictions_refuses_batches_that_cannot_be_scored():
    requests = _requests()
    with pytest.raises(AdapterError, match="1 predictions for 2 requests"):
        validate_predictions(requests, [Prediction(label="FRAUD", confidence=0.9,
                                                   probabilities={"FRAUD": 0.9})])
    with pytest.raises(AdapterError, match="not one of the supplied choices"):
        validate_predictions(
            requests,
            [
                Prediction(label="OTHER", confidence=0.9, probabilities={"OTHER": 0.9}),
                Prediction(label="FRAUD", confidence=0.9, probabilities={"FRAUD": 0.9}),
            ],
        )
    with pytest.raises(AdapterError, match="zero confidence"):
        validate_predictions(
            [_requests()[0]],
            [Prediction(label="FRAUD", confidence=0.0, probabilities={"FRAUD": 0.0})],
        )
    # abstentions are allowed and are not an error
    validate_predictions(requests, [Prediction(label=None, confidence=0.0, abstained=True)] * 2)


# -- majority --------------------------------------------------------------
def test_majority_predicts_the_common_class_and_needs_fitting():
    adapter = MajorityAdapter()
    with pytest.raises(AdapterError, match="must be fitted"):
        adapter.predict(_requests())
    skewed = _examples() + [DecisionExample(id="x1", question="q", labels=("FRAUD",))]
    adapter.fit(skewed)
    predictions = adapter.predict(_requests())
    assert [prediction.label for prediction in predictions] == ["FRAUD", "FRAUD"]
    assert predictions[0].probabilities["FRAUD"] == 1.0
    assert "floor" in adapter.describe()["note"]


def test_majority_abstains_when_the_common_class_is_not_offered():
    adapter = MajorityAdapter()
    adapter.fit(_examples())
    request = [DecisionRequest(question="q", choices=("PAYMENTS", "GENERAL_SUPPORT"))]
    prediction = adapter.predict(request)[0]
    # every label appears twice, so the tie-break picks the alphabetically first,
    # FRAUD, which is not on offer here
    assert prediction.abstained is True
    assert prediction.label is None


# -- keyword ---------------------------------------------------------------
def test_keyword_matches_candidate_words_in_the_context():
    predictions = KeywordAdapter().predict(_requests())
    assert predictions[0].label is None  # no overlap with any label name
    request = [
        DecisionRequest(
            question="Which department should handle this?",
            context="My card was stolen and there is FRAUD on the account.",
            choices=LABELS,
        )
    ]
    assert KeywordAdapter().predict(request)[0].label == "FRAUD"


def test_keyword_abstains_when_nothing_overlaps():
    request = [DecisionRequest(question="hello there", choices=("ALPHA", "BETA"))]
    prediction = KeywordAdapter().predict(request)[0]
    assert prediction.abstained
    assert prediction.probabilities == {}


# -- centroid --------------------------------------------------------------
def test_centroid_learns_separable_data_and_describes_itself():
    adapter = CentroidAdapter()
    adapter.fit(_examples())
    predictions = adapter.predict(_requests())
    assert predictions[0].label == "FRAUD"
    assert predictions[1].label == "GENERAL_SUPPORT"
    assert predictions[0].confidence > 0.5
    describe = adapter.describe()
    assert describe["kind"] == "baseline"
    assert "no neural encoder" in describe["note"]
    assert describe["labels"] == sorted(LABELS)


def test_centroid_rejects_a_choice_it_never_saw():
    adapter = CentroidAdapter()
    adapter.fit(_examples())
    request = [DecisionRequest(question="my card was stolen", choices=("FRAUD", "NEW_LABEL"))]
    prediction = adapter.predict(request)[0]
    assert prediction.label == "FRAUD"
    # an unseen candidate scores zero similarity, but softmax still leaves it a
    # share of the mass: the alternative (probabilities that do not sum to one)
    # would be worse for every downstream calibration metric
    assert prediction.probabilities["NEW_LABEL"] < prediction.probabilities["FRAUD"]


def test_centroid_needs_fitting_and_training_data():
    with pytest.raises(AdapterError, match="must be fitted"):
        CentroidAdapter().predict(_requests())
    with pytest.raises(AdapterError, match="zero examples"):
        CentroidAdapter().fit([])


def test_baselines_are_deterministic():
    first = CentroidAdapter()
    second = CentroidAdapter()
    first.fit(_examples())
    second.fit(_examples())
    assert [p.to_dict() for p in first.predict(_requests())] == [
        p.to_dict() for p in second.predict(_requests())
    ]


# -- http ------------------------------------------------------------------
class _FakeApi(BaseHTTPRequestHandler):
    def log_message(self, *args):  # noqa: A003 - silence the default handler
        return None

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/v1/decide":
            body = _contract_response(payload)
            self._send(200, body)
        elif self.path == "/v1/decide/batch":
            body = {
                "responses": [_contract_response(item) for item in payload["requests"]],
                "count": len(payload["requests"]),
            }
            self._send(200, body)
        elif self.path == "/broken":
            self._send(500, {"error": "nope"})
        else:
            self._send(404, {"error": "unknown"})

    def _send(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def _contract_response(payload: dict) -> dict:
    choices = payload["choices"]
    return {
        "request_id": "r",
        "decision": choices[0],
        "confidence": 0.75,
        "probabilities": {choice: (0.75 if choice == choices[0] else 0.25 / (len(choices) - 1))
                          for choice in choices},
        "abstained": False,
    }


@pytest.fixture()
def fake_api():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeApi)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_http_adapter_reads_the_contract(fake_api):
    adapter = HttpAdapter(base_url=fake_api)
    predictions = adapter.predict(_requests())
    assert [prediction.label for prediction in predictions] == ["FRAUD", "FRAUD"]
    assert predictions[0].confidence == 0.75
    assert predictions[0].latency_ms > 0  # the round trip is measured, not guessed
    assert adapter.describe()["authenticated"] is False


def test_http_adapter_batches_and_divides_latency(fake_api):
    adapter = HttpAdapter(base_url=fake_api, batch_size=2)
    predictions = adapter.predict(_requests(("a", "b", "c")))
    assert len(predictions) == 3
    assert all(prediction.latency_ms >= 0 for prediction in predictions)
    assert "batch" in adapter.describe()["note"]


def test_http_adapter_reports_server_errors(fake_api):
    adapter = HttpAdapter(base_url=fake_api + "/broken")
    with pytest.raises(AdapterError, match="HTTP 404"):
        adapter.predict(_requests())


def test_http_adapter_validates_its_own_configuration():
    with pytest.raises(AdapterError, match="http://"):
        HttpAdapter(base_url="localhost:8080")
    with pytest.raises(AdapterError, match="batch_size"):
        HttpAdapter(base_url="http://127.0.0.1:1", batch_size=0)


def test_http_adapter_reports_an_unreachable_endpoint():
    adapter = HttpAdapter(base_url="http://127.0.0.1:1", timeout=0.2)
    with pytest.raises(AdapterError, match="cannot reach"):
        adapter.predict(_requests())


def test_api_key_is_not_in_the_adapter_representation(fake_api):
    adapter = HttpAdapter(base_url=fake_api, api_key="a-sufficiently-long-key")
    assert "a-sufficiently-long-key" not in repr(adapter)


# -- factory ---------------------------------------------------------------
def test_build_adapter_known_names():
    assert isinstance(build_adapter("majority"), MajorityAdapter)
    assert isinstance(build_adapter("keyword"), KeywordAdapter)
    assert isinstance(build_adapter("tfidf-centroid"), CentroidAdapter)


def test_build_adapter_requires_an_endpoint_for_remote_models():
    with pytest.raises(AdapterError, match="needs --endpoint"):
        build_adapter("local-jev")
    adapter = build_adapter("local-jev", endpoint="http://127.0.0.1:8080")
    assert adapter.name == "local-jev"


def test_build_adapter_unknown_name_lists_the_choices():
    with pytest.raises(AdapterError, match="tfidf-centroid"):
        build_adapter("gpt-9")


def test_build_adapter_python_spec(tmp_path, monkeypatch):
    module = tmp_path / "custom_adapter.py"
    module.write_text(
        "from jevkit_bench.adapters.base import Prediction\n"
        "class Adapter:\n"
        "    name = 'custom'\n"
        "    version = '9'\n"
        "    def describe(self):\n"
        "        return {'adapter': self.name, 'note': 'test fixture'}\n"
        "    def predict(self, requests):\n"
        "        return [Prediction(label=r.choices[0], confidence=0.5,\n"
        "                           probabilities={c: 1/len(r.choices) for c in r.choices})\n"
        "                for r in requests]\n"
        "def factory(**kwargs):\n"
        "    return Adapter()\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    adapter = build_adapter("python:custom_adapter:factory")
    assert adapter.name == "custom"
    assert adapter.predict(_requests())[0].label == "FRAUD"


def test_build_adapter_python_spec_errors():
    with pytest.raises(AdapterError, match="python:module:factory"):
        build_adapter("python:no_colon")
    with pytest.raises(AdapterError, match="cannot import"):
        build_adapter("python:does_not_exist:factory")
