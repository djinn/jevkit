"""Mandatory policy enforcement and decision precedence (SPECS.md §31)."""

from __future__ import annotations

from .engine import POLICY_SCHEMA_VERSION, PolicyEngine, PolicyError, Rule, RuleOutcome

PRECEDENCE = (
    "mandatory_constraints",
    "authoritative_facts",
    "deterministic_calculations",
    "neural_classification",
    "abstention_or_escalation",
)
"""The order from SPECS.md §31.1, in code so a report can cite it."""

__all__ = [
    "POLICY_SCHEMA_VERSION",
    "PRECEDENCE",
    "PolicyEngine",
    "PolicyError",
    "Rule",
    "RuleOutcome",
]
