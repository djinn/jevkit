"""Mandatory policy enforcement: the top of the precedence stack.

SPECS.md §31.1 sets the order and it is not negotiable:

1. mandatory constraints (security, permissions, non-negotiable policy)
2. authoritative facts (verified knowledge, valid corrections)
3. deterministic calculations (validated formulas and thresholds)
4. neural classification
5. abstention or escalation

This module implements 1. It is wired into the engine as a governance hook, so a
rule is evaluated *after* the model has produced a decision and its override
replaces it. A confident prediction cannot outvote a mandatory constraint because
the constraint is never given the chance to lose.

Rules are data: an expression over request facts, a forced decision and a reason
code. They are validated at load time - a rule that can never match its candidate
list, or a decision that is not offered for the request, is a configuration bug
that should fail at startup rather than silently do nothing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping

from jevkit_contracts.decision import DecisionRequest, ReasonCode
from jevkit_contracts.response import DecisionResponse, Evidence

from ..calculations.engine import CalculationEngine, CalculationError
from ..inference.hooks import GovernanceOverride

POLICY_SCHEMA_VERSION = 1


class PolicyError(ValueError):
    """Raised when a policy set is malformed or cannot be applied."""


@dataclass(frozen=True, slots=True)
class Rule:
    rule_id: str
    condition: str
    decision: str
    description: str = ""
    priority: int = 0
    reason_code: str = ReasonCode.MANDATORY_POLICY_BLOCKED.value
    evidence_source: str | None = None

    def __post_init__(self) -> None:
        if not self.rule_id or not self.rule_id.replace("_", "").isalnum():
            raise PolicyError(f"invalid rule id {self.rule_id!r}")
        if not self.condition.strip():
            raise PolicyError(f"rule {self.rule_id!r} has an empty condition")
        if not self.decision.strip():
            raise PolicyError(f"rule {self.rule_id!r} does not name a decision")

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "condition": self.condition,
            "decision": self.decision,
            "description": self.description,
            "priority": self.priority,
            "reason_code": self.reason_code,
            "evidence_source": self.evidence_source,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Rule:
        return cls(
            rule_id=str(payload.get("rule_id", "")),
            condition=str(payload.get("condition", "")),
            decision=str(payload.get("decision", "")),
            description=str(payload.get("description", "")),
            priority=int(payload.get("priority", 0)),
            reason_code=str(payload.get("reason_code", ReasonCode.MANDATORY_POLICY_BLOCKED.value)),
            evidence_source=payload.get("evidence_source"),
        )


@dataclass(frozen=True, slots=True)
class RuleOutcome:
    rule_id: str
    matched: bool
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"rule_id": self.rule_id, "matched": self.matched, "error": self.error}


@dataclass
class PolicyEngine:
    """Evaluates mandatory rules against the facts supplied with a request."""

    rules: list[Rule] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._validate()

    # -- authoring -------------------------------------------------------
    def register(self, rule: Rule) -> None:
        if any(existing.rule_id == rule.rule_id for existing in self.rules):
            raise PolicyError(f"duplicate rule id {rule.rule_id!r}")
        self.rules.append(rule)
        self._validate()

    def _validate(self) -> None:
        seen: set[str] = set()
        for rule in self.rules:
            if rule.rule_id in seen:
                raise PolicyError(f"duplicate rule id {rule.rule_id!r}")
            seen.add(rule.rule_id)
            # parse the condition now: a rule with a syntax error must not sit in
            # a deployment waiting for the input that happens to touch it
            probe = CalculationEngine()
            try:
                probe.define("_condition", rule.condition)
            except CalculationError as exc:
                raise PolicyError(f"rule {rule.rule_id!r}: {exc}") from exc

    # -- evaluation ------------------------------------------------------
    def evaluate(
        self, request: DecisionRequest, *, label_noise: bool = False
    ) -> tuple[list[RuleOutcome], list[Rule]]:
        """Return every rule outcome and the rules that matched, in precedence order."""

        facts = self._facts_for(request)
        outcomes: list[RuleOutcome] = []
        matched: list[Rule] = []

        for rule in sorted(self.rules, key=lambda item: (-item.priority, item.rule_id)):
            if rule.decision not in request.choices:
                outcomes.append(
                    RuleOutcome(
                        rule_id=rule.rule_id,
                        matched=False,
                        error=f"decision {rule.decision!r} is not offered for this request",
                    )
                )
                continue
            engine = CalculationEngine()
            for name, value in facts.items():
                try:
                    engine.set(name, value)
                except (CalculationError, ValueError) as exc:
                    outcomes.append(
                        RuleOutcome(rule.rule_id, False, f"invalid fact {name!r}: {exc}")
                    )
                    break
            else:
                try:
                    engine.define("_condition", rule.condition)
                    hit = bool(engine.value("_condition"))
                except CalculationError as exc:
                    outcomes.append(RuleOutcome(rule.rule_id, False, str(exc)))
                    continue
                outcomes.append(RuleOutcome(rule.rule_id, matched=hit))
                if hit:
                    matched.append(rule)
        return outcomes, matched

    def enforce(
        self, request: DecisionRequest, response: DecisionResponse
    ) -> GovernanceOverride | None:
        """Governance provider entry point: first matching rule wins, ties escalate."""

        _, matched = self.evaluate(request)
        if not matched:
            return None

        top_priority = max(rule.priority for rule in matched)
        top_rules = [rule for rule in matched if rule.priority == top_priority]
        decisions = {rule.decision for rule in top_rules}

        if len(decisions) > 1:
            # Two mandatory rules of equal precedence disagree. Picking one would
            # invent a precedence rule that nobody authorised, so escalate.
            escalation = self._escalation_choice(request)
            return GovernanceOverride(
                decision=escalation,
                reason_codes=(
                    ReasonCode.CONFLICTING_EVIDENCE.value,
                    ReasonCode.HUMAN_REVIEW_REQUIRED.value,
                ),
                confidence=1.0 if escalation else max(response.confidence, 0.0),
                abstain=escalation is None,
                explanation=(
                    "conflicting mandatory rules at equal precedence: "
                    + ", ".join(sorted(rule.rule_id for rule in top_rules))
                ),
            )

        winner = top_rules[0]
        evidence: tuple[Evidence, ...] = ()
        if winner.evidence_source:
            evidence = (Evidence(source_id=winner.evidence_source),)
        return GovernanceOverride(
            decision=winner.decision,
            reason_codes=(winner.reason_code,),
            confidence=1.0,
            evidence=evidence,
            explanation=winner.description or winner.rule_id,
        )

    # -- serialisation ---------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": POLICY_SCHEMA_VERSION,
            "rules": [rule.to_dict() for rule in sorted(self.rules, key=lambda item: item.rule_id)],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PolicyEngine:
        version = payload.get("schema_version", POLICY_SCHEMA_VERSION)
        if version != POLICY_SCHEMA_VERSION:
            raise PolicyError(f"unsupported policy schema version {version!r}")
        raw_rules = payload.get("rules") or []
        if not isinstance(raw_rules, list):
            raise PolicyError("rules must be a list")
        return cls(rules=[Rule.from_dict(item) for item in raw_rules])

    def save(self, path: str) -> str:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=True)
            handle.write("\n")
        return path

    @classmethod
    def load(cls, path: str) -> PolicyEngine:
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    # -- internals -------------------------------------------------------
    def _facts_for(self, request: DecisionRequest) -> dict[str, Any]:
        facts = request.metadata.get("facts") if isinstance(request.metadata, Mapping) else None
        if facts is None:
            return {}
        if not isinstance(facts, Mapping):
            raise PolicyError("request metadata 'facts' must be an object")
        return {str(name): value for name, value in facts.items()}

    def _escalation_choice(self, request: DecisionRequest) -> str | None:
        for candidate in request.choices:
            if candidate.upper() in {"ESCALATE", "REVIEW", "HUMAN_REVIEW"}:
                return candidate
        return None


__all__ = ["POLICY_SCHEMA_VERSION", "PolicyEngine", "PolicyError", "Rule", "RuleOutcome"]
