from __future__ import annotations

from decimal import Decimal

import pytest

from jev_kit.calculations import (
    CalculationConflict,
    CalculationEngine,
    CalculationError,
    CurrencyMismatchError,
    ExpressionNotAllowed,
    Money,
)


def _claim_engine() -> CalculationEngine:
    engine = CalculationEngine()
    engine.set("claim_amount", Money(Decimal("12000")), source="claim_form", authority=1)
    engine.set("deductible", Money(Decimal("1000")), source="policy_42", authority=2)
    engine.set("approval_limit", Money(Decimal("15000")), source="policy_42", authority=2)
    engine.define("exposure", "claim_amount - deductible")
    engine.define("within_limit", "exposure <= approval_limit")
    return engine


def test_spec_recalculation_example() -> None:
    engine = _claim_engine()
    assert engine.value("exposure") == Money(Decimal("11000"))
    assert engine.value("within_limit") is True
    assert engine.compare("exposure", "approval_limit") == "WITHIN_LIMIT"


def test_correction_invalidates_and_recomputes_dependents() -> None:
    engine = _claim_engine()
    assert engine.value("within_limit") is True

    engine.set("claim_amount", Money(Decimal("18000")), source="assessor_report", authority=2)

    # invalidation is immediate; recomputation is explicit and ordered
    assert engine.stale_names() == ("exposure", "within_limit")
    assert engine.recalculate() == ("exposure", "within_limit")
    assert engine.stale_names() == ()
    assert engine.value("exposure") == Money(Decimal("17000"))
    assert engine.value("within_limit") is False
    assert engine.compare("exposure", "approval_limit") == "EXCEEDS_LIMIT"
    trace = engine.trace("exposure")
    assert trace.recomputed is True
    assert trace.dependencies == ("claim_amount", "deductible")


def test_unrelated_calculations_are_not_recomputed() -> None:
    engine = _claim_engine()
    engine.define("informational_margin", "approval_limit - deductible")
    engine.value("informational_margin")
    before = engine.derived["informational_margin"].recompute_count

    engine.set("claim_amount", Money(Decimal("13000")), source="assessor_report", authority=2)
    engine.value("exposure")
    assert engine.derived["informational_margin"].recompute_count == before


def test_lower_authority_correction_is_refused() -> None:
    engine = _claim_engine()
    with pytest.raises(CalculationConflict, match="refusing to overwrite"):
        engine.set("approval_limit", Money(Decimal("50000")), source="customer_email", authority=1)


def test_equal_authority_conflict_requires_explicit_resolution() -> None:
    engine = _claim_engine()
    with pytest.raises(CalculationConflict, match="equal authority"):
        engine.set("deductible", Money(Decimal("500")), source="other_policy", authority=2)
    engine.set(
        "deductible", Money(Decimal("500")), source="other_policy", authority=2, resolve_conflict=True
    )
    assert engine.value("deductible") == Money(Decimal("500"))


def test_history_preserves_superseded_values() -> None:
    engine = _claim_engine()
    engine.set("claim_amount", Money(Decimal("18000")), source="assessor_report", authority=2)
    entry = engine.history_entries()[-1]
    assert entry["name"] == "claim_amount"
    assert entry["previous"] == {"amount": "12000.00", "currency": "AUD"}
    assert entry["value"] == {"amount": "18000.00", "currency": "AUD"}
    assert entry["source"] == "assessor_report"


def test_money_arithmetic_is_exact() -> None:
    assert Money(Decimal("0.1")) + Money(Decimal("0.2")) == Money(Decimal("0.3"))
    assert (Money(Decimal("18500")) * 0.1).rounded() == Money(Decimal("1850.00"))


def test_currency_mismatch_is_an_error_not_a_sum() -> None:
    with pytest.raises(CurrencyMismatchError, match="conversion rate"):
        Money(Decimal("10"), "AUD") + Money(Decimal("10"), "USD")


def test_money_formats_for_reports() -> None:
    assert Money(Decimal("11000"), "AUD").format() == "A$11,000.00"
    assert Money(Decimal("-250.5"), "USD").format() == "-US$250.50"


def test_division_and_percentages() -> None:
    engine = CalculationEngine()
    engine.set("total", Money(Decimal("2000")))
    engine.define("gst_component", "total / 11")
    assert engine.value("gst_component").rounded() == Money(Decimal("181.82"))


def test_threshold_expression_with_plain_numbers() -> None:
    engine = CalculationEngine()
    engine.set("risk_score", 0.62)
    engine.set("threshold", 0.8)
    engine.define("flagged", "risk_score > threshold")
    assert engine.value("flagged") is False


def test_boolean_logic_and_conditional_expressions() -> None:
    engine = CalculationEngine()
    engine.set("amount", Money(Decimal("20000")))
    engine.set("limit", Money(Decimal("15000")))
    engine.define("escalate", "amount > limit and amount - limit > 1000")
    engine.define("tier", "'high' if escalate else 'standard'")
    assert engine.value("escalate") is True
    assert engine.value("tier") == "high"


def test_arbitrary_code_is_not_executable() -> None:
    engine = CalculationEngine()
    for expression in (
        "__import__('os').system('echo pwned')",
        "open('/etc/passwd').read()",
        "(lambda: 1)()",
        "amount.__class__",
        "[x for x in range(3)]",
    ):
        with pytest.raises((ExpressionNotAllowed, CalculationError)):
            engine.define(f"bad_{abs(hash(expression)) % 10000}", expression)


def test_dunder_access_is_blocked_even_through_names() -> None:
    engine = CalculationEngine()
    engine.set("amount", Money(Decimal("1")))
    with pytest.raises((ExpressionNotAllowed, CalculationError)):
        engine.define("leak", "amount.amount")


def test_unknown_name_is_reported() -> None:
    engine = CalculationEngine()
    engine.define("bad", "missing_value + 1")
    with pytest.raises(CalculationError, match="missing_value"):
        engine.value("bad")


def test_cycles_are_rejected() -> None:
    engine = CalculationEngine()
    engine.define("a", "b + 1")
    with pytest.raises(CalculationError, match="cyclic"):
        engine.define("b", "a + 1")


def test_derived_values_cannot_be_set_as_inputs() -> None:
    engine = _claim_engine()
    with pytest.raises(CalculationError, match="derived"):
        engine.set("exposure", Money(Decimal("1")))


def test_inputs_cannot_be_redefined_as_derived() -> None:
    engine = _claim_engine()
    with pytest.raises(CalculationError, match="input"):
        engine.define("claim_amount", "1 + 1")


def test_expression_length_and_depth_are_bounded() -> None:
    engine = CalculationEngine()
    with pytest.raises(CalculationError, match="longer than"):
        engine.define("long", "1 + " * 200 + "1")
    with pytest.raises(ExpressionNotAllowed, match="nests deeper"):
        engine.define("deep", "-" * 30 + "1")


def test_keyword_arguments_are_refused() -> None:
    engine = CalculationEngine()
    with pytest.raises(ExpressionNotAllowed, match="keyword"):
        engine.define("rounded", "round(1.2345, ndigits=2)")


def test_evaluate_all_returns_topological_values() -> None:
    engine = _claim_engine()
    values = engine.evaluate_all()
    assert values["exposure"] == Money(Decimal("11000"))
    assert values["within_limit"] is True


def test_dependencies_of_reports_transitive_dependents() -> None:
    engine = _claim_engine()
    assert engine.dependencies_of("claim_amount") == ("exposure", "within_limit")
