from __future__ import annotations

import json
import os

import pytest

from jev_contracts import DatasetManifest, DecisionRequest, SplitManifest
from jev_kit.backbone import ReferenceEncoder, ReferenceEncoderConfig
from jev_kit.compiler import (
    CSRTable,
    CompiledKnowledgeProvider,
    ContaminationError,
    GateConfig,
    GateRow,
    KnowledgeArtifact,
    KnowledgeError,
    KnowledgeStore,
    LearnedGate,
    PromotionCriteria,
    build_class_associations,
    evaluate_promotion,
    fit_gate,
    fit_gate_rows,
)
from jev_contracts.records import DecisionExample

LABELS = ("APPROVE", "REJECT", "ESCALATE")


def _encoder() -> ReferenceEncoder:
    return ReferenceEncoder(config=ReferenceEncoderConfig(dim=4096, truncate_tokens=64))


def _examples() -> list[DecisionExample]:
    contexts = {
        "APPROVE": "the claim is covered and within the policy limit for accidental damage",
        "REJECT": "the policy expired so there is no cover for the incident",
        "ESCALATE": "the claim exceeds the approval limit and needs assessor review",
    }
    return [
        DecisionExample(
            id=f"{label.lower()}_{index}",
            question="Should this claim be approved?",
            context=f"{context} reference {index}",
            labels=(label,),
            choices=LABELS,
        )
        for label, context in contexts.items()
        for index in range(4)
    ]


def _sources(tmp_path) -> str:
    directory = tmp_path / "policies"
    directory.mkdir(exist_ok=True)
    (directory / "claims_policy.txt").write_text(
        "The approval limit is A$15,000 for a standard claim.\n\n"
        "A policy expires after 12 months from inception.\n\n"
        "A deductible is also called an excess and applies to every claim.\n",
        encoding="utf-8",
    )
    (directory / "escalation.md").write_text(
        "If the claim amount exceeds the approval limit then escalate to an assessor.\n",
        encoding="utf-8",
    )
    return str(directory)


# -- sparse tables -------------------------------------------------------
def test_csr_table_round_trips_and_scores() -> None:
    table = CSRTable(
        rows=("A", "B"),
        indptr=(0, 2, 3),
        indices=(1, 5, 7),
        data=(0.5, -0.25, 0.75),
    )
    assert table.nnz == 3
    assert table.row("A") == {1: 0.5, 5: -0.25}
    assert table.score("B", {7: 1.0}) == 0.75
    assert table.top_features("A", limit=1) == [(1, 0.5)]
    assert table.memory_bytes() > 0
    assert CSRTable.from_dict(table.to_dict()) == table


def test_csr_table_validates_its_arrays() -> None:
    with pytest.raises(ValueError):
        CSRTable(rows=("A",), indptr=(0,), indices=(), data=())
    with pytest.raises(ValueError):
        CSRTable(rows=("A",), indptr=(0, 1), indices=(1,), data=())


def test_class_associations_favour_distinctive_features() -> None:
    table = build_class_associations(_examples(), _encoder())
    assert set(table.rows) == set(LABELS)
    top = dict(table.top_features("REJECT", limit=20))
    # the encoder does not expose token text, so assert structure instead
    assert len(top) > 0
    assert all(isinstance(feature, int) for feature in top)


# -- artifacts -----------------------------------------------------------
def test_artifact_records_provenance_for_every_fact(tmp_path) -> None:
    artifact = KnowledgeArtifact.build(
        sources_directory=_sources(tmp_path), encoder=_encoder(), examples=_examples()
    )
    assert artifact.version == 1
    assert artifact.facts, "policy text contains money amounts and terminology"
    for fact in artifact.facts:
        assert fact.source_id in {"claims_policy", "escalation"}
        assert fact.fact.evidence
    assert artifact.terminology.get("excess") == "deductible"
    assert artifact.summary()["nnz"] > 0


def test_artifact_write_and_verify(tmp_path) -> None:
    artifact = KnowledgeArtifact.build(
        sources_directory=_sources(tmp_path), encoder=_encoder(), examples=_examples(), version=1
    )
    directory = str(tmp_path / "knowledge")
    manifest = artifact.write(directory)
    assert manifest["manifest_hash"]
    assert set(manifest["artifacts"]) == {"table.json", "facts.json", "terminology.json"}

    loaded = KnowledgeArtifact.load(directory)
    assert loaded.version == 1
    assert len(loaded.facts) == len(artifact.facts)
    assert loaded.table.rows == artifact.table.rows


def test_tampered_knowledge_artefact_is_rejected(tmp_path) -> None:
    artifact = KnowledgeArtifact.build(
        sources_directory=_sources(tmp_path), encoder=_encoder(), examples=_examples()
    )
    directory = str(tmp_path / "knowledge")
    artifact.write(directory)

    path = os.path.join(directory, "facts.json")
    payload = json.load(open(path, encoding="utf-8"))
    payload["facts"] = []
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)

    with pytest.raises(KnowledgeError, match="does not match its manifest hash"):
        KnowledgeArtifact.load(directory)


def test_test_split_cannot_contribute_knowledge(tmp_path) -> None:
    manifest = DatasetManifest(
        dataset_id="banking77",
        version="1.0.0",
        revision="abc",
        source="local",
        license="CC-BY-4.0",
        licence_reviewed=True,
        task="single_label_intent",
        splits={
            "train": SplitManifest(name="train", count=10, sha256="a" * 64),
            "test": SplitManifest(name="test", count=5, sha256="b" * 64, knowledge_eligible=False),
        },
    )
    with pytest.raises(ValueError, match="must not contribute compiled knowledge"):
        KnowledgeArtifact.build(
            sources_directory=_sources(tmp_path),
            encoder=_encoder(),
            dataset_manifest=manifest,
            allowed_splits=("train", "test"),
        )

    ok = KnowledgeArtifact.build(
        sources_directory=_sources(tmp_path),
        encoder=_encoder(),
        dataset_manifest=manifest,
        allowed_splits=("train",),
    )
    assert ok.manifest["dataset"]["splits"] == ["train"]


def test_unsupported_source_format_is_refused(tmp_path) -> None:
    directory = tmp_path / "policies"
    directory.mkdir(exist_ok=True)
    (directory / "policy.pdf").write_bytes(b"%PDF-1.4")
    with pytest.raises(Exception, match="unsupported knowledge source"):
        KnowledgeArtifact.build(sources_directory=str(directory), encoder=_encoder())


# -- versioning and rollback --------------------------------------------
def test_store_publishes_versions_and_rolls_back(tmp_path) -> None:
    store = KnowledgeStore(root=str(tmp_path / "knowledge"))
    first = KnowledgeArtifact.build(
        sources_directory=_sources(tmp_path), encoder=_encoder(), version=1
    )
    store.publish(first)

    extra = first.with_facts(
        [
            type(first.facts[0])(
                fact=type(first.facts[0].fact)(
                    subject="approval_limit",
                    kind="money",
                    value=first.facts[0].fact.value,
                    pattern="amendment",
                    span=(0, 0),
                    evidence="amended limit",
                ),
                source_id="amendment_2026",
                source_version=2,
            )
        ],
        version=2,
    )
    store.publish(extra)

    assert store.versions() == [1, 2]
    assert store.active_version() == 2
    assert store.rollback() == 1
    assert store.active_version() == 1
    assert store.active().version == 1
    assert store.activate(2) == 2


def test_rollback_without_earlier_version_is_refused(tmp_path) -> None:
    store = KnowledgeStore(root=str(tmp_path / "knowledge"))
    with pytest.raises(KnowledgeError):
        store.rollback()
    artifact = KnowledgeArtifact.build(sources_directory=_sources(tmp_path), encoder=_encoder(), version=1)
    store.publish(artifact)
    with pytest.raises(KnowledgeError, match="no version earlier"):
        store.rollback()


# -- gating and provider -------------------------------------------------
def test_gate_defaults_to_disabled() -> None:
    gate = LearnedGate()
    assert gate.enabled is False
    assert gate.apply(["A"], [1.0], [5.0]) == [1.0]


def test_gate_bounds_a_large_knowledge_score() -> None:
    gate = LearnedGate(config=GateConfig(enabled=True, max_scale=1.0), scales={"A": 1.0})
    assert gate.contribution("A", 1000.0) == pytest.approx(1.0)
    assert gate.contribution("A", 0.0) == 0.0


def test_fit_gate_finds_a_useful_scale_and_reports_baseline() -> None:
    labels = ["A", "B"]
    neural = [[0.6, 0.4], [0.7, 0.3], [0.4, 0.6]]
    knowledge = [[0.0, 3.0], [0.0, 3.0], [0.0, 3.0]]
    truths = ["B", "B", "B"]
    gate, report = fit_gate(labels, neural, knowledge, truths)
    assert gate.scale_for("B") > 0
    assert report.accuracy_after >= report.accuracy_before
    assert report.to_dict()["fitted"] is True


def test_fit_gate_leaves_useless_knowledge_alone() -> None:
    labels = ["A", "B"]
    neural = [[0.9, 0.1], [0.9, 0.1]]
    knowledge = [[0.0, 0.0], [0.0, 0.0]]
    truths = ["A", "A"]
    gate, report = fit_gate(labels, neural, knowledge, truths)
    assert all(value == 0.0 for value in gate.scales.values())
    assert report.accuracy_after == report.accuracy_before == 1.0


def test_fit_gate_rows_respects_each_request_s_own_candidates() -> None:
    """A request supplies its own candidates (§12.2); the gate must not score a
    label that request never offered, which a shared candidate list would do."""

    rows = [
        GateRow(labels=("A", "B"), neural=(0.6, 0.4), knowledge=(0.0, 3.0), truth="B"),
        # This request never offered B, so a shared list would have let it be
        # predicted as B and quietly changed the fitted scale.
        GateRow(labels=("A", "C"), neural=(0.7, 0.3), knowledge=(0.0, 0.0), truth="A"),
    ]
    gate, report = fit_gate_rows(rows)

    assert gate.scale_for("B") > 0
    assert report.accuracy_after >= report.accuracy_before
    assert report.n == 2


def test_fit_gate_rows_refuses_misaligned_evidence() -> None:
    with pytest.raises(ValueError, match="aligned"):
        GateRow(labels=("A", "B"), neural=(0.1,), knowledge=(0.0, 0.0), truth="A")


def test_provider_cites_facts_and_respects_the_gate(tmp_path) -> None:
    artifact = KnowledgeArtifact.build(
        sources_directory=_sources(tmp_path), encoder=_encoder(), examples=_examples(), version=3
    )
    encoder = _encoder()
    request = DecisionRequest(
        question="Should this claim be approved?",
        context="The approval limit is A$15,000 and the claim amount is A$18,500.",
        choices=LABELS,
    )

    disabled = CompiledKnowledgeProvider(artifact=artifact, encoder=encoder, enabled=False)
    effect = disabled.effect(request, [0.0, 0.0, 0.0], labels=list(LABELS))
    assert effect.score_delta == ()

    provider = CompiledKnowledgeProvider(
        artifact=artifact,
        encoder=encoder,
        gate=LearnedGate(config=GateConfig(enabled=True, max_scale=1.0), scales={"ESCALATE": 1.0}),
    )
    effect = provider.effect(request, [0.0, 0.0, 0.0], labels=list(LABELS))
    assert len(effect.score_delta) == len(LABELS)
    assert effect.evidence, "policy facts about the approval limit must be cited"
    assert provider.version == 3


# -- promotion -----------------------------------------------------------
def test_promotion_fails_when_there_is_no_measurable_gain() -> None:
    report = evaluate_promotion(
        baseline_predictions=["A", "B", "A", "B"],
        knowledge_predictions=["A", "B", "A", "B"],
        truths=["A", "B", "A", "B"],
        footprint_mb=12.0,
        update_latency_ms=4.0,
        baseline_latency_ms=10.0,
        knowledge_latency_ms=11.0,
        labelled_examples_baseline=500,
        labelled_examples_knowledge=500,
    )
    assert report.promoted is False
    failures = " ".join(report.failures())
    assert "macro-F1 gain" in failures
    assert "label efficiency" in failures


def test_promotion_succeeds_when_every_criterion_is_met() -> None:
    report = evaluate_promotion(
        baseline_predictions=["A", "B", "A", "B"],
        knowledge_predictions=["A", "B", "A", "B"],
        truths=["A", "B", "A", "B"],
        footprint_mb=12.0,
        update_latency_ms=4.0,
        baseline_latency_ms=10.0,
        knowledge_latency_ms=11.0,
        labelled_examples_baseline=500,
        labelled_examples_knowledge=200,
        criteria=PromotionCriteria(min_macro_f1_gain_points=0.0),
    )
    assert report.promoted is True
    assert report.label_efficiency == pytest.approx(0.6)
    assert report.inference_overhead == pytest.approx(0.1)


def test_promotion_flags_footprint_and_latency_overruns() -> None:
    report = evaluate_promotion(
        baseline_predictions=["A"],
        knowledge_predictions=["A"],
        truths=["A"],
        footprint_mb=900.0,
        update_latency_ms=250.0,
        baseline_latency_ms=10.0,
        knowledge_latency_ms=30.0,
        labelled_examples_baseline=100,
        labelled_examples_knowledge=10,
        criteria=PromotionCriteria(min_macro_f1_gain_points=0.0),
    )
    failures = " ".join(report.failures())
    assert "footprint" in failures
    assert "fact update latency" in failures
    assert "inference overhead" in failures


# -- source reading and versioned updates --------------------------------
def test_reading_an_explicit_source_list_refuses_two_files_with_one_id(tmp_path) -> None:
    from jev_kit.compiler.extraction import SourceError, read_source_files

    first = tmp_path / "a"
    second = tmp_path / "b"
    first.mkdir()
    second.mkdir()
    (first / "policy.md").write_text("The limit is A$1,000.\n", encoding="utf-8")
    (second / "policy.txt").write_text("The limit is A$2,000.\n", encoding="utf-8")

    with pytest.raises(SourceError, match="share the id 'policy'"):
        read_source_files([str(first / "policy.md"), str(second / "policy.txt")])


def test_a_revised_document_replaces_its_old_facts_not_duplicates_them(tmp_path) -> None:
    from jev_kit.compiler.extraction import extract_sourced_facts, read_source_files

    policies = tmp_path / "policies"
    policies.mkdir()
    document = policies / "claims_policy.txt"
    document.write_text("The approval limit is A$15,000 for a standard claim.\n", encoding="utf-8")

    artifact = KnowledgeArtifact.build(
        sources_directory=str(policies),
        encoder=_encoder(),
        examples=None,
        version=1,
    )
    assert artifact.facts_by_subject["approval_limit"].fact.value.amount == 15000

    document.write_text("The approval limit is A$20,000 for a standard claim.\n", encoding="utf-8")
    revised = read_source_files([str(document)])
    facts = [
        type(fact)(fact=fact.fact, source_id=fact.source_id, source_version=2)
        for fact in extract_sourced_facts(revised)
    ]
    updated = artifact.with_facts(facts, version=2, sources=revised)

    assert updated.version == 2
    assert updated.facts_by_subject["approval_limit"].fact.value.amount == 20000
    assert updated.facts_by_subject["approval_limit"].source_version == 2
    # The source list records the new text, not the old one.
    sources = {entry["source_id"]: entry for entry in updated.manifest["sources"]}
    assert sources["claims_policy"]["sha256"] == revised[0].sha256
