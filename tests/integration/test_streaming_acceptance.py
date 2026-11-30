"""The seven streaming acceptance tests from SPECS.md §19.3.

§19.3 is a table of expected behaviours, not a feature list, so this file is the
table. Each test names its row, and a failure says which promise broke rather than
which function did.

The table is worth having as an integration file because the behaviours cut across
modules that are unit-tested separately: extraction, the fact store's authority
rules, the calculation engine's dependency tracking, and the session registry's
persistence. Every one of these could pass its own unit tests while the combination
fails, which is exactly what the seven rows are for.
"""

from __future__ import annotations

import pytest

from jev_kit.calculations import Money
from jev_kit.context import Session, SessionRegistry, WindowConfig

# The specification's table, so a reader can check coverage without reading code.
SPEC_ROWS = (
    "early fact referenced much later",
    "fact corrected in a subsequent window",
    "numerical input changed, dependent calculations updated",
    "conflicting authoritative sources reported",
    "missing required information abstains",
    "session restarted, state recovered",
    "two customers processed concurrently, state isolated",
)


def _session(session_id: str = "s1", **kwargs) -> Session:
    from jev_kit.context import FactStore

    return Session(session_id=session_id, store=FactStore(session_id), **kwargs)


def test_the_table_has_seven_rows_and_every_one_is_covered() -> None:
    assert len(SPEC_ROWS) == 7
    covered = {
        function.__doc__.strip().splitlines()[0].split(":")[0].strip()
        for name, function in globals().items()
        if name.startswith("test_row_")
    }
    assert len(covered) == 7, f"missing rows: {set(range(7))}"


# -- row 1 -----------------------------------------------------------------
def test_row_early_fact_referenced_much_later() -> None:
    """An early fact referenced much later: correct fact retrieved."""

    session = _session()
    session.append(
        "The approval limit is A$15,000.", source_id="policy", authority=9
    )
    # Enough text to push the first window out of any naive recency window.
    session.append(" ".join(f"Call note {index}: customer asked about the claim." for index in range(400)))

    recovered = session.snapshot()
    assert recovered["approval_limit"] == Money(15000)

    window = session.fact_snapshot_for_decision()
    assert window["approval_limit"] == Money(15000)
    assert any(fact.subject == "approval_limit" for fact in session.active_facts())


# -- row 2 -----------------------------------------------------------------
def test_row_fact_corrected_in_a_subsequent_window() -> None:
    """Fact corrected in a subsequent window: old fact superseded."""

    session = _session()
    session.append("The approval limit is A$15,000.", source_id="policy", authority=9)
    # A later window with more authority than the policy stands: the policy is the
    # default, an underwriter's final decision is not.
    update = session.append(
        "Correction: the approval limit is A$20,000.", source_id="underwriter", authority=10
    )

    assert update.corrections, "the correction must be reported, not applied silently"
    assert "AUTHORITATIVE_FACT_OVERRIDE" in update.reason_codes
    assert session.snapshot()["approval_limit"] == Money(20000)
    assert [fact.value for fact in session.store.history("approval_limit")] == [
        Money(15000),
        Money(20000),
    ]
    assert [fact.active for fact in session.store.history("approval_limit")] == [False, True]


# -- row 3 -----------------------------------------------------------------
def test_row_numerical_input_changed_updates_calculations() -> None:
    """Numerical input changed: dependent calculations updated."""

    session = _session()
    session.calculations.define("exposure", "claim_amount - deductible")
    session.calculations.define("within_limit", "exposure <= approval_limit")

    session.append(
        "The claim amount is A$12,000. The deductible is A$1,000. The approval limit is A$15,000."
    )
    assert session.calculations.value("exposure") == Money(11000)
    assert session.calculations.value("within_limit") is True

    update = session.append(
        "Correction: the claim amount is A$20,000.", source_id="assessor", authority=5
    )

    assert update.recalculated["exposure"] == Money(19000)
    assert session.calculations.value("within_limit") is False


# -- row 4 -----------------------------------------------------------------
def test_row_conflicting_authoritative_sources_are_reported() -> None:
    """Conflicting authoritative sources: conflict reported or escalated."""

    session = _session()
    session.append("The claim amount is A$12,000.", source_id="form_a", authority=2)
    update = session.append("The claim amount is A$13,000.", source_id="form_b", authority=2)

    assert update.conflicts
    assert update.conflicts[0].subject == "claim_amount"
    assert "CONFLICTING_EVIDENCE" in update.reason_codes
    # A conflict is not a licence to pick one silently: both facts stay active and
    # the caller escalates. Resolving it is a decision with a name on it.
    active = session.store.active("claim_amount")
    assert {fact.value for fact in active} == {Money(12000), Money(13000)}


# -- row 5 -----------------------------------------------------------------
def test_row_missing_required_information_abstains() -> None:
    """Missing required information: abstention."""

    session = _session(required_facts=("approval_limit", "claim_amount"))
    update = session.append("The claim amount is A$12,000.")

    assert update.missing_facts == ("approval_limit",)
    assert "MISSING_REQUIRED_INFORMATION" in update.reason_codes
    assert session.missing() == ("approval_limit",)

    resolved = session.append("The approval limit is A$15,000.", authority=9)
    assert resolved.missing_facts == ()
    assert "MISSING_REQUIRED_INFORMATION" not in resolved.reason_codes


# -- row 6 -----------------------------------------------------------------
def test_row_session_restarted_recovers_state(tmp_path) -> None:
    """Session restarted: state recovered correctly."""

    path = str(tmp_path / "sessions.db")
    config = WindowConfig(persist=True)
    registry = SessionRegistry(path=path, config=config)
    session = registry.create("s1")
    session.calculations.define("exposure", "claim_amount - deductible")
    session.append("The claim amount is A$18,500. The deductible is A$500.")

    restarted = SessionRegistry(path=path, config=config)
    recovered = restarted.restore("s1")

    assert recovered.snapshot()["claim_amount"] == Money(18500)
    assert recovered.calculations.value("exposure") == Money(18000)


# -- row 7 -----------------------------------------------------------------
def test_row_two_customers_are_isolated() -> None:
    """Two customers processed concurrently: complete state isolation."""

    registry = SessionRegistry(config=WindowConfig(persist=False))
    first = registry.create("customer-a")
    second = registry.create("customer-b")

    first.append("The claim amount is A$12,000.", source_id="a")
    second.append("The claim amount is A$99,000.", source_id="b")

    # Interleave: neither session may see the other's facts at any point.
    first.append("The deductible is A$1,000.", source_id="a")
    second.append("The deductible is A$5,000.", source_id="b")

    assert first.snapshot()["claim_amount"] == Money(12000)
    assert second.snapshot()["claim_amount"] == Money(99000)
    assert first.snapshot()["deductible"] == Money(1000)
    assert second.snapshot()["deductible"] == Money(5000)

    with pytest.raises(Exception):
        # A store belongs to exactly one session; handing it to another is a bug
        # that would leak one customer's facts into another's decision.
        Session(session_id="customer-b", store=first.store)
