from __future__ import annotations


import pytest

from jev_kit.calculations import Money
from jev_kit.context import (
    FactStore,
    FactStoreError,
    Session,
    SessionRegistry,
    WindowConfig,
    count_tokens,
    extract_facts,
    sliding_windows,
)


def _store(session_id: str = "s1") -> FactStore:
    return FactStore(session_id)


# -- windows -------------------------------------------------------------
def test_windows_overlap_by_the_configured_amount() -> None:
    text = " ".join(f"token{index}" for index in range(30))
    windows = list(sliding_windows(text, window_tokens=10, overlap_tokens=3))
    assert len(windows) > 1
    assert windows[0].start_token == 0
    for previous, current in zip(windows, windows[1:], strict=False):
        assert current.start_token == previous.end_token - 3


def test_window_boundaries_prefer_clause_ends() -> None:
    text = "The policy expired. " * 20
    windows = list(sliding_windows(text, window_tokens=12, overlap_tokens=2))
    assert len(windows) >= 2
    assert windows[0].text.rstrip().endswith(".")


def test_windows_reject_impossible_overlap() -> None:
    with pytest.raises(ValueError):
        list(sliding_windows("text", window_tokens=4, overlap_tokens=4))


def test_empty_text_yields_no_windows() -> None:
    assert list(sliding_windows("   ", window_tokens=8, overlap_tokens=1)) == []
    assert count_tokens("") == 0


# -- extraction ----------------------------------------------------------
def test_money_dates_and_states_are_extracted_with_subjects() -> None:
    facts = extract_facts("The claim amount is A$18,500 and the policy limit is A$15,000. "
                          "The policy expired on 2026-11-30.")
    by_subject = {fact.subject: fact.value for fact in facts}
    assert by_subject["claim_amount"] == Money(18500, "AUD")
    assert by_subject["approval_limit"] == Money(15000, "AUD")
    # 'expired on' makes the date the expiry date, which is what a policy check needs
    assert by_subject["expiry_date"] == "2026-11-30"
    assert by_subject["policy_expired"] is True


def test_percentage_and_code_extraction() -> None:
    facts = {fact.kind: fact.value for fact in extract_facts("GST of 10% applies under CODE_ABC.")}
    assert facts["percentage"] == pytest.approx(0.1)
    assert facts["identifier"] == "CODE_ABC"


def test_written_dates_are_normalised() -> None:
    facts = [fact for fact in extract_facts("effective 1 December 2026") if fact.kind == "date"]
    assert facts[0].value == "2026-12-01"


def test_extraction_is_conservative() -> None:
    assert extract_facts("nothing numeric here at all") == []


# -- fact store ----------------------------------------------------------
def test_fact_store_supersedes_and_keeps_history() -> None:
    store = _store()
    first, _ = store.add(subject="claim_amount", kind="money", value=Money(12000), source_id="form", authority=1)
    second, correction = store.add(
        subject="claim_amount", kind="money", value=Money(18000), source_id="assessor", authority=2
    )
    assert correction is not None
    assert correction.previous.value == Money(12000)
    assert [fact.fact_id for fact in store.active()] == [second.fact_id]
    history = store.history("claim_amount")
    assert [fact.value for fact in history] == [Money(12000), Money(18000)]
    assert history[0].superseded_by == second.fact_id
    assert first.fact_id != second.fact_id


def test_agreeing_facts_do_not_create_corrections() -> None:
    store = _store()
    store.add(subject="claim_amount", kind="money", value=Money(12000), source_id="form", authority=1)
    _, correction = store.add(
        subject="claim_amount", kind="money", value=Money(12000), source_id="form", authority=1
    )
    assert correction is None
    assert len(store.active()) == 1


def test_lower_authority_correction_is_refused_and_logged() -> None:
    store = _store()
    store.add(subject="approval_limit", kind="money", value=Money(15000), source_id="policy", authority=5)
    with pytest.raises(FactStoreError, match="refusing to overwrite"):
        store.add(
            subject="approval_limit", kind="money", value=Money(50000), source_id="email", authority=1
        )
    assert store.active("approval_limit")[0].value == Money(15000)
    assert any(event["kind"] == "fact_rejected" for event in store.events())


def test_equal_authority_conflict_is_visible_not_resolved() -> None:
    store = _store()
    store.add(subject="claim_amount", kind="money", value=Money(12000), source_id="form_a", authority=2)
    _, outcome = store.add(
        subject="claim_amount", kind="money", value=Money(13000), source_id="form_b", authority=2
    )
    assert outcome is not None and outcome.reason == "conflict"
    conflicts = store.conflicts()
    assert len(conflicts) == 1
    assert conflicts[0].subject == "claim_amount"


def test_sessions_are_isolated_in_shared_storage(tmp_path) -> None:
    path = str(tmp_path / "state.db")
    first = FactStore("cust_a", path=path)
    second = FactStore("cust_b", path=path)
    first.add(subject="claim_amount", kind="money", value=Money(12000), source_id="a")
    second.add(subject="claim_amount", kind="money", value=Money(99000), source_id="b")
    assert first.snapshot()["claim_amount"] == Money(12000)
    assert second.snapshot()["claim_amount"] == Money(99000)
    first.close()
    second.close()


def test_persisted_facts_survive_reopening(tmp_path) -> None:
    path = str(tmp_path / "state.db")
    store = FactStore("s1", path=path)
    store.add(subject="claim_amount", kind="money", value=Money(12000), source_id="form")
    store.close()

    reopened = FactStore("s1", path=path)
    assert reopened.snapshot()["claim_amount"] == Money(12000)
    reopened.close()


# -- sessions ------------------------------------------------------------
def test_session_reports_facts_and_missing_requirements() -> None:
    session = Session(
        session_id="s1",
        store=_store(),
        required_facts=("claim_amount", "approval_limit"),
    )
    update = session.append("The claim amount is A$18,500.")
    assert update.facts_added[0].subject == "claim_amount"
    assert update.missing_facts == ("approval_limit",)
    assert "MISSING_REQUIRED_INFORMATION" in update.reason_codes


def test_early_fact_is_still_available_many_windows_later() -> None:
    session = Session(
        session_id="s1", store=_store(), config=WindowConfig(window_tokens=12, overlap_tokens=2)
    )
    session.append("The claim amount is A$18,500.", source_id="intake")
    for index in range(25):
        session.append(f"Window {index} contains unrelated narrative about the weather.")

    assert session.snapshot()["claim_amount"] == Money(18500)
    assert len(session.active_facts()) <= session.config.max_active_facts


def test_correction_in_subsequent_window_supersedes_old_fact() -> None:
    session = Session(session_id="s1", store=_store())
    session.append("The claim amount is A$12,000.", source_id="intake", authority=1)
    update = session.append("Correction: the claim amount is A$18,000.", source_id="assessor", authority=5)

    assert update.corrections
    assert session.snapshot()["claim_amount"] == Money(18000)
    assert [fact.value for fact in session.store.history("claim_amount")] == [
        Money(12000),
        Money(18000),
    ]


def test_numeric_change_updates_dependent_calculations() -> None:
    session = Session(session_id="s1", store=_store())
    session.calculations.define("exposure", "claim_amount - deductible")
    session.calculations.define("within_limit", "exposure <= approval_limit")

    session.append(
        "The claim amount is A$12,000. The deductible is A$1,000. The approval limit is A$15,000."
    )
    assert session.calculations.value("exposure") == Money(11000)
    assert session.calculations.value("within_limit") is True

    update = session.append("Correction: the claim amount is A$20,000.", source_id="assessor", authority=5)
    assert update.recalculated["exposure"] == Money(19000)
    assert session.calculations.value("within_limit") is False


def test_calculation_formulas_survive_a_restart(tmp_path) -> None:
    """A session that recovers facts but not formulas has recovered half its state."""

    path = str(tmp_path / "sessions.db")
    config = WindowConfig(persist=True)
    registry = SessionRegistry(path=path, config=config)
    session = registry.create("s1")
    session.define_calculation("exposure", "claim_amount - deductible")
    session.append("The claim amount is A$18,500. The deductible is A$500.")

    restarted = SessionRegistry(path=path, config=config).restore("s1")

    assert restarted.calculations.value("exposure") == Money(18000)
    assert restarted.calculations.definitions() == {"exposure": "claim_amount - deductible"}


def test_a_formula_is_persisted_when_it_is_defined_not_only_on_append(tmp_path) -> None:
    path = str(tmp_path / "sessions.db")
    config = WindowConfig(persist=True)
    session = SessionRegistry(path=path, config=config).create("s1")
    session.append("The claim amount is A$18,500.")
    session.define_calculation("exposure", "claim_amount - deductible")

    restored = SessionRegistry(path=path, config=config).restore("s1")

    assert restored.calculations.definitions()["exposure"] == "claim_amount - deductible"


def test_conflicting_authoritative_sources_are_reported() -> None:
    session = Session(session_id="s1", store=_store())
    session.append("The claim amount is A$12,000.", source_id="form_a", authority=2)
    update = session.append("The claim amount is A$13,000.", source_id="form_b", authority=2)
    assert update.conflicts
    assert "CONFLICTING_EVIDENCE" in update.reason_codes


def test_critical_facts_are_never_evicted_from_the_retrieval_cap() -> None:
    session = Session(
        session_id="s1", store=_store(), config=WindowConfig(max_active_facts=2)
    )
    session.append("The policy limit is A$15,000.", source_id="policy", authority=10)
    for index in range(5):
        session.append(f"Claim amount note {index}: A${1000 + index}.", source_id="note", authority=1)
    subjects = [fact.subject for fact in session.active_facts(limit=2)]
    assert "approval_limit" in subjects


def test_session_state_survives_a_restart(tmp_path) -> None:
    path = str(tmp_path / "session.db")
    config = WindowConfig(persist=True)
    registry = SessionRegistry(path=path, config=config)
    session = registry.create("s1")
    session.append("The claim amount is A$18,500.", source_id="intake")

    restarted = SessionRegistry(path=path, config=config)
    restored = restarted.restore("s1")
    assert restored.snapshot()["claim_amount"] == Money(18500)


def test_concurrent_customers_are_completely_isolated(tmp_path) -> None:
    registry = SessionRegistry(path=str(tmp_path / "sessions.db"))
    toml = registry.create("cust_tom")
    amara = registry.create("cust_amara")

    toml.append("The claim amount is A$12,000.")
    amara.append("The claim amount is A$88,000.")

    assert toml.snapshot()["claim_amount"] == Money(12000)
    assert amara.snapshot()["claim_amount"] == Money(88000)
    assert registry.list_sessions() == ("cust_amara", "cust_tom")
    assert registry.delete("cust_tom") is True
    assert registry.delete("cust_tom") is False


def test_decision_metadata_exposes_only_active_facts() -> None:
    session = Session(session_id="s1", store=_store())
    session.append("The claim amount is A$12,000.", source_id="form", authority=1)
    session.append("Correction: the claim amount is A$14,000.", source_id="assessor", authority=5)
    facts = session.fact_snapshot_for_decision()
    assert facts["claim_amount"] == Money(14000)


def test_update_is_serialisable_for_audit() -> None:
    session = Session(session_id="s1", store=_store())
    update = session.append("The claim amount is A$12,000.")
    payload = update.to_dict()
    assert payload["facts_added"][0]["value"] == {"amount": "12000.00", "currency": "AUD"}
    assert update.evidence[0].source_id == "document"
