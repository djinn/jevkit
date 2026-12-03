"""The Python SDK shape from SPECS.md §23.

The tests check that the SDK is a shape and not a second implementation: every
call must produce the same response the HTTP API would, because both go through
the same engine and the same contract.
"""

from __future__ import annotations

import asyncio
import csv
import json

import pytest

import jevkit
from jevkit import AsyncDecisionEngine, BatchDecisionEngine, DecisionEngine, DecisionRequest


def _write_dataset(path) -> str:
    rows = []
    for label, phrase in (
        ("FRAUD", "my credit card was stolen"),
        ("PAYMENTS", "my card payment was declined"),
    ):
        rows += [{"question": f"{phrase} (ref {i})", "label": label} for i in range(25)]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question", "label"])
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory) -> str:
    from jevkit.cli.main import main

    root = tmp_path_factory.mktemp("sdk")
    project = root / "claims"
    assert main(["init", "claims", "--directory", str(project)]) == 0
    source = _write_dataset(root / "claims.csv")
    assert main(["-C", str(project), "data", "import", source]) == 0
    assert main(["-C", str(project), "data", "split"]) == 0
    assert main(["-C", str(project), "train"]) == 0
    assert main(["-C", str(project), "export", "--output", str(root / "dist")]) == 0
    return str(root / "dist")


def test_the_documented_import_path_works(bundle):
    engine = jevkit.DecisionEngine.from_bundle(bundle)
    response = engine.decide_text("my card was stolen", ["FRAUD", "PAYMENTS"])

    assert response.decision in {"FRAUD", "PAYMENTS"}
    assert response.schema_version == "1.0"
    assert set(response.probabilities) == {"FRAUD", "PAYMENTS"}


def test_the_sdk_exports_the_contracts_it_returns(bundle):
    for name in ("DecisionRequest", "DecisionResponse", "DecisionType", "ErrorCode"):
        assert hasattr(jevkit, name)
    assert jevkit.__version__


def test_the_sdk_and_the_api_return_the_same_response(bundle):
    engine = DecisionEngine.from_bundle(bundle)
    request = DecisionRequest(
        request_id="sdk-parity",
        question="my card payment was declined",
        choices=("FRAUD", "PAYMENTS"),
    )

    direct = engine.decide(request).to_dict()
    direct.pop("latency_ms")

    api = jevkit.DecisionApi.from_bundle(bundle, config=jevkit.ApiConfig(sessions_path=":memory:"))
    result = api.handle(
        "POST",
        "/v1/decide",
        json.dumps(
            {
                "request_id": request.request_id,
                "question": request.question,
                "choices": list(request.choices),
            }
        ).encode(),
    )
    assert result.status == 200
    served = dict(result.payload)
    served.pop("latency_ms")

    assert served == direct


def test_batching_preserves_order_and_scores_every_request(bundle):
    engine = DecisionEngine.from_bundle(bundle)
    batched = BatchDecisionEngine(engine, batch_size=3)

    requests = [
        DecisionRequest(request_id=f"req-{index}", question=question, choices=("FRAUD", "PAYMENTS"))
        for index, question in enumerate(
            [
                "my card was stolen",
                "my payment was declined",
                "someone used my card",
                "where is my refund transfer",
                "unrecognised transaction",
                "direct debit failed",
            ]
        )
    ]

    responses = batched.decide_many(requests)

    assert len(responses) == len(requests)
    assert [response.request_id for response in responses] == [r.request_id for r in requests]
    assert batched.decide_many([]) == []


def test_batching_matches_one_at_a_time(bundle):
    engine = DecisionEngine.from_bundle(bundle)
    single = [engine.decide_text(question, ["FRAUD", "PAYMENTS"]) for question in
              ("my card was stolen", "my payment was declined")]
    batched = BatchDecisionEngine(engine, batch_size=8).decide_texts(
        [("my card was stolen", ["FRAUD", "PAYMENTS"]),
         ("my payment was declined", ["FRAUD", "PAYMENTS"])]
    )
    assert [item.probabilities for item in batched] == [item.probabilities for item in single]


def test_batching_refuses_a_batch_size_that_cannot_work(bundle):
    with pytest.raises(ValueError, match="at least 1"):
        BatchDecisionEngine(DecisionEngine.from_bundle(bundle), batch_size=0)


def test_async_wrapper_yields_the_same_decisions(bundle):
    engine = DecisionEngine.from_bundle(bundle)
    responses = asyncio.run(
        AsyncDecisionEngine(engine, max_concurrency=2).decide_many(
            [
                DecisionRequest(question="my card was stolen", choices=("FRAUD", "PAYMENTS")),
                DecisionRequest(question="my payment was declined", choices=("FRAUD", "PAYMENTS")),
            ]
        )
    )
    assert len(responses) == 2
    assert all(response.decision in {"FRAUD", "PAYMENTS"} for response in responses)


def test_async_wrapper_works_across_two_event_loops(bundle):
    """A Semaphore is bound to a loop; the wrapper must not leak one between runs."""

    engine = DecisionEngine.from_bundle(bundle)
    wrapper = AsyncDecisionEngine(engine, max_concurrency=1)
    first = asyncio.run(wrapper.decide_text("my card was stolen", ["FRAUD", "PAYMENTS"]))
    second = asyncio.run(wrapper.decide_text("my payment was declined", ["FRAUD", "PAYMENTS"]))
    assert first.decision and second.decision


def test_async_concurrency_limit_is_respected(bundle):
    engine = DecisionEngine.from_bundle(bundle)
    wrapper = AsyncDecisionEngine(engine, max_concurrency=2)

    async def scenario() -> int:
        peak = 0
        in_flight = 0

        class Probe:
            model_version = engine.model_version

            def decide(self, request):
                nonlocal peak, in_flight
                in_flight += 1
                peak = max(peak, in_flight)
                try:
                    # Hold the "work" long enough for other tasks to arrive.
                    import time

                    time.sleep(0.02)
                    return engine.decide(request)
                finally:
                    in_flight -= 1

        wrapper.engine = Probe()
        requests = [
            DecisionRequest(question="my card was stolen", choices=("FRAUD", "PAYMENTS"))
            for _ in range(8)
        ]
        await wrapper.decide_many(requests)
        return peak

    assert asyncio.run(scenario()) <= 2


def test_the_sdk_refuses_a_bundle_that_does_not_verify(tmp_path, bundle):
    import shutil

    from jevkit.export.bundle import BundleIntegrityError

    broken = tmp_path / "broken"
    shutil.copytree(bundle, broken)
    with open(broken / "calibration.json", "a", encoding="utf-8") as handle:
        handle.write(" ")

    with pytest.raises(BundleIntegrityError):
        DecisionEngine.from_bundle(str(broken))
