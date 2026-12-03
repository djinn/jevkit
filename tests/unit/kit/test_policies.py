from __future__ import annotations

import pytest

from jevkit_contracts import DecisionRequest
from jevkit_contracts.response import DecisionResponse
from jevkit.policies import PRECEDENCE, PolicyEngine, PolicyError, Rule

CHOICES = ("APPROVE", "REJECT", "ESCALATE")


def _response(decision: str = "APPROVE") -> DecisionResponse:
    others = [choice for choice in CHOICES if choice != decision]
    probabilities = {decision: 0.9, others[0]: 0.06, others[1]: 0.04}
    return DecisionResponse(
        request_id="req_1",
        decision=decision,
        confidence=0.9,
        probabilities=probabilities,
        model_version="jevkit-1.0-test",
    )


def _expired_policy_engine() -> PolicyEngine:
    return PolicyEngine(
        rules=[
            Rule(
                rule_id="expired_policy",
                condition="policy_expired == True",
                decision="REJECT",
                description="an expired policy cannot be approved",
                priority=100,
                evidence_source="policy_42",
            )
        ]
    )


def _request(**facts: object) -> DecisionRequest:
    return DecisionRequest(
        question="Should this claim be approved?",
        context="The policy expired before the incident.",
        choices=CHOICES,
        metadata={"facts": facts},
    )


def test_rule_matching_overrides_a_confident_neural_decision() -> None:
    engine = _expired_policy_engine()
    override = engine.enforce(_request(policy_expired=True), _response("APPROVE"))
    assert override is not None
    assert override.decision == "REJECT"
    assert override.confidence == 1.0
    assert "MANDATORY_POLICY_BLOCKED" in override.reason_codes
    assert override.evidence[0].source_id == "policy_42"


def test_no_match_leaves_the_neural_decision_alone() -> None:
    engine = _expired_policy_engine()
    assert engine.enforce(_request(policy_expired=False), _response("APPROVE")) is None
    assert engine.enforce(DecisionRequest(question="q", choices=CHOICES), _response()) is None


def test_rules_use_calculated_thresholds() -> None:
    engine = PolicyEngine(
        rules=[
            Rule(
                rule_id="over_limit",
                condition="claim_amount > approval_limit",
                decision="ESCALATE",
                priority=50,
            )
        ]
    )
    request = _request(claim_amount=18500, approval_limit=15000)
    override = engine.enforce(request, _response("APPROVE"))
    assert override is not None
    assert override.decision == "ESCALATE"


def test_higher_priority_rule_wins() -> None:
    engine = PolicyEngine(
        rules=[
            Rule(rule_id="low", condition="True", decision="APPROVE", priority=1),
            Rule(rule_id="high", condition="True", decision="REJECT", priority=10),
        ]
    )
    override = engine.enforce(_request(), _response())
    assert override is not None
    assert override.decision == "REJECT"


def test_conflicting_equal_priority_rules_escalate_rather_than_guess() -> None:
    engine = PolicyEngine(
        rules=[
            Rule(rule_id="a", condition="True", decision="APPROVE", priority=5),
            Rule(rule_id="b", condition="True", decision="REJECT", priority=5),
        ]
    )
    override = engine.enforce(_request(), _response())
    assert override is not None
    assert override.decision == "ESCALATE"
    assert "CONFLICTING_EVIDENCE" in override.reason_codes
    assert "HUMAN_REVIEW_REQUIRED" in override.reason_codes


def test_conflict_without_an_escalation_candidate_abstains() -> None:
    engine = PolicyEngine(
        rules=[
            Rule(rule_id="a", condition="True", decision="APPROVE", priority=5),
            Rule(rule_id="b", condition="True", decision="REJECT", priority=5),
        ]
    )
    request = DecisionRequest(question="q", choices=("APPROVE", "REJECT"))
    override = engine.enforce(request, _response())
    assert override is not None
    assert override.abstain is True
    assert override.decision is None


def test_rule_for_a_decision_not_offered_is_reported_not_applied() -> None:
    engine = PolicyEngine(
        rules=[Rule(rule_id="refund", condition="True", decision="REFUND", priority=9)]
    )
    outcomes, matched = engine.evaluate(_request())
    assert matched == []
    assert "not offered" in outcomes[0].error


def test_broken_condition_is_rejected_at_registration() -> None:
    with pytest.raises(PolicyError, match="approved functions"):
        PolicyEngine(rules=[Rule(rule_id="bad", condition="__import__('os')", decision="REJECT")])


def test_duplicate_rule_ids_rejected() -> None:
    with pytest.raises(PolicyError, match="duplicate"):
        PolicyEngine(
            rules=[
                Rule(rule_id="dup", condition="True", decision="REJECT"),
                Rule(rule_id="dup", condition="True", decision="APPROVE"),
            ]
        )


def test_policies_round_trip_through_disk(tmp_path) -> None:
    engine = _expired_policy_engine()
    path = engine.save(str(tmp_path / "policies.json"))
    restored = PolicyEngine.load(path)
    assert restored.to_dict() == engine.to_dict()
    assert restored.rules[0].condition == "policy_expired == True"


def test_precedence_order_is_recorded() -> None:
    assert PRECEDENCE[0] == "mandatory_constraints"
    assert PRECEDENCE[-1] == "abstention_or_escalation"


def test_facts_must_be_an_object() -> None:
    engine = _expired_policy_engine()
    request = DecisionRequest(question="q", choices=CHOICES, metadata={"facts": [1, 2]})
    with pytest.raises(PolicyError, match="must be an object"):
        engine.evaluate(request)
