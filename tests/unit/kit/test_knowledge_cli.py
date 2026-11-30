"""``jev knowledge compile|status|diff|update|rollback`` (SPECS.md §20.5, §20.10).

What these tests protect:

* the compiler is opt-in, because §17.2 has not been met. A command that quietly
  compiles knowledge would make the "experimental" label decorative;
* an artifact is a file an operator can inspect: versioned, hashed, and refusing
  to be overwritten or loaded when a hash does not match;
* an update takes documents, not facts, so every cited fact has text behind it;
* a diff reports what actually changed, including a changed number in a revised
  policy - which is the whole reason an insurer would run this.
"""

from __future__ import annotations

import csv
import json
import os

import pytest

from jev_kit.cli.main import main
from jev_kit.cli.paths import ProjectPaths
from jev_kit.compiler import KnowledgeArtifact, KnowledgeError

POLICY = (
    "The approval limit is A$15,000 for a standard claim.\n\n"
    "A policy expires after 12 months from inception.\n\n"
    "A deductible is also called an excess and applies to every claim.\n"
)
ESCALATION = "If the claim amount exceeds the approval limit then escalate to an assessor.\n"


def _sources(directory) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "claims_policy.txt").write_text(POLICY, encoding="utf-8")
    (directory / "escalation.md").write_text(ESCALATION, encoding="utf-8")
    return str(directory)


def _project(tmp_path) -> ProjectPaths:
    project = tmp_path / "claims"
    assert main(["init", "claims", "--directory", str(project)]) == 0
    return ProjectPaths(str(project))


def _compile(project: ProjectPaths, source: str, *extra: str) -> None:
    assert (
        main(
            [
                "-C",
                project.root,
                "knowledge",
                "compile",
                "--source",
                source,
                "--experimental",
                *extra,
            ]
        )
        == 0
    )


def _json(project: ProjectPaths, *args: str) -> dict:
    import contextlib
    import io

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = main(["-C", project.root, *args, "--json"])
    assert code == 0, buffer.getvalue()
    return json.loads(buffer.getvalue())


def _text(project: ProjectPaths, *args: str) -> str:
    import contextlib
    import io

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = main(["-C", project.root, *args])
    assert code == 0, buffer.getvalue()
    return buffer.getvalue()


def _update_file(tmp_path, payload: dict, name: str = "update.json") -> str:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


# -- the opt-in gate -------------------------------------------------------
def test_compiling_without_an_explicit_decision_is_refused(tmp_path, capsys):
    project = _project(tmp_path)
    source = _sources(tmp_path / "policies")

    assert main(["-C", project.root, "knowledge", "compile", "--source", source]) == 1
    err = capsys.readouterr().err
    assert "§17.2" in err
    assert "knowledge.enabled: true" in err
    assert not os.path.exists(os.path.join(project.knowledge_dir, "versions"))


def test_enabling_knowledge_in_the_configuration_removes_the_flag(tmp_path):
    project = _project(tmp_path)
    source = _sources(tmp_path / "policies")

    from jev_kit.config import load_config, save_config
    from dataclasses import replace
    from jev_kit.config import KnowledgeSection

    config = load_config(project.config)
    save_config(replace(config, knowledge=KnowledgeSection(enabled=True)), project.config)

    assert main(["-C", project.root, "knowledge", "compile", "--source", source]) == 0
    assert os.path.isdir(os.path.join(project.knowledge_dir, "versions", "v1"))


# -- compile ---------------------------------------------------------------
def test_compile_publishes_a_verifiable_artifact(tmp_path):
    project = _project(tmp_path)
    source = _sources(tmp_path / "policies")

    _compile(project, source)
    report = _json(project, "knowledge", "status")

    assert report["active"] == 1
    assert [entry["version"] for entry in report["versions"]] == [1]
    entry = report["versions"][0]
    assert entry["facts"] >= 2
    assert entry["terminology"] == 1
    assert sorted(entry["sources"]) == ["claims_policy", "escalation"]
    assert entry["rows"] == 0  # no labelled examples, so no association table

    # The manifest hash is what an operator or an auditor checks; loading with
    # verification is the only way to know the files match it.
    artifact = KnowledgeArtifact.load(os.path.join(project.knowledge_dir, "versions", "v1"))
    assert artifact.version == 1
    assert artifact.manifest["manifest_hash"] == entry["digest"]


def test_a_tampered_artifact_is_not_reported_as_healthy(tmp_path):
    project = _project(tmp_path)
    _compile(project, _sources(tmp_path / "policies"))

    facts_path = os.path.join(project.knowledge_dir, "versions", "v1", "facts.json")
    with open(facts_path, "a", encoding="utf-8") as handle:
        handle.write("\n")

    report = _json(project, "knowledge", "status")
    assert report["versions"] == []
    assert any("does not match its manifest hash" in problem for problem in report["problems"])


def test_a_published_version_is_immutable(tmp_path, capsys):
    project = _project(tmp_path)
    source = _sources(tmp_path / "policies")
    _compile(project, source)

    assert (
        main(
            [
                "-C",
                project.root,
                "knowledge",
                "compile",
                "--source",
                source,
                "--experimental",
                "--version",
                "1",
            ]
        )
        == 1
    )
    assert "already exists" in capsys.readouterr().err


def test_an_unsupported_source_format_is_named_not_skipped(tmp_path, capsys):
    project = _project(tmp_path)
    directory = tmp_path / "policies"
    _sources(directory)
    (directory / "policy.pdf").write_bytes(b"%PDF-1.4 not text")

    assert (
        main(
            ["-C", project.root, "knowledge", "compile", "--source", str(directory), "--experimental"]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "policy.pdf" in err
    assert ".txt" in err


def test_without_a_manifest_the_report_says_the_table_is_missing(tmp_path):
    project = _project(tmp_path)
    source = _sources(tmp_path / "policies")
    _compile(project, source)

    text = _text(
        project,
        "knowledge",
        "compile",
        "--source",
        source,
        "--experimental",
        "--version",
        "2",
    )
    assert "association table: not built" in text
    assert "with no class-association table" in text


def _labelled_csv(path, per_label: int = 30) -> str:
    phrases = {
        "FRAUD": ("my credit card was stolen", "unrecognised transaction on my account"),
        "PAYMENTS": ("my card payment was declined", "the transfer has not arrived"),
    }
    rows = [
        {"question": f"{phrases[label][index % 2]} (ref {index})", "label": label}
        for label in phrases
        for index in range(per_label)
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question", "label"])
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


def test_the_association_table_uses_the_model_encoder_and_eligible_splits(tmp_path):
    project = _project(tmp_path)
    dataset = _labelled_csv(tmp_path / "claims.csv")
    assert main(["-C", project.root, "data", "import", dataset]) == 0
    assert (
        main(["-C", project.root, "data", "split", "--licence-reviewed"]) == 0
    )
    assert main(["-C", project.root, "train"]) == 0

    report = _json(
        project, "knowledge", "compile", "--source", _sources(tmp_path / "policies"), "--experimental"
    )

    assert report["table"]["built"] is True
    assert report["table"]["rows"] == 2
    assert report["table"]["nnz"] > 0
    assert report["encoder"]["source"] == "model"
    assert sorted(report["splits"]) == ["train", "validation"]
    assert not any("test" in split for split in report["splits"])


def test_a_manifest_that_offers_test_data_to_knowledge_is_refused(tmp_path, capsys):
    """§6.3 stops contamination at the contract, before the compiler sees it."""

    project = _project(tmp_path)
    dataset = _labelled_csv(tmp_path / "claims.csv")
    assert main(["-C", project.root, "data", "import", dataset]) == 0
    assert main(["-C", project.root, "data", "split", "--licence-reviewed"]) == 0

    manifest_path = project.dataset_manifest
    with open(manifest_path, encoding="utf-8") as handle:
        payload = json.load(handle)
    payload["splits"]["test"]["knowledge_eligible"] = True
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)

    assert (
        main(
            [
                "-C",
                project.root,
                "knowledge",
                "compile",
                "--source",
                _sources(tmp_path / "policies"),
                "--experimental",
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "not usable" in err
    assert "test and hidden splits must not be eligible" in err


# -- update ----------------------------------------------------------------
def test_update_publishes_a_new_version_from_revised_documents(tmp_path):
    project = _project(tmp_path)
    directory = tmp_path / "policies"
    _compile(project, _sources(directory))

    (directory / "claims_policy.txt").write_text(
        POLICY.replace("A$15,000", "A$20,000"), encoding="utf-8"
    )
    update = _update_file(
        tmp_path, {"sources": ["policies/claims_policy.txt"], "note": "limit raised"}
    )

    assert (
        main(["-C", project.root, "knowledge", "update", "--file", update, "--experimental"]) == 0
    )

    status = _json(project, "knowledge", "status")
    assert status["active"] == 2
    assert [entry["version"] for entry in status["versions"]] == [1, 2]


def test_update_refuses_facts_because_they_have_no_provenance(tmp_path, capsys):
    project = _project(tmp_path)
    _compile(project, _sources(tmp_path / "policies"))
    update = _update_file(
        tmp_path,
        {"facts": [{"subject": "approval_limit", "value": 1_000_000}]},
    )

    assert (
        main(["-C", project.root, "knowledge", "update", "--file", update, "--experimental"]) == 1
    )
    err = capsys.readouterr().err
    assert "no source document behind it" in err
    # Nothing was published by the refused attempt.
    assert _json(project, "knowledge", "status")["active"] == 1


def test_update_refuses_an_update_file_it_does_not_understand(tmp_path, capsys):
    project = _project(tmp_path)
    _compile(project, _sources(tmp_path / "policies"))
    update = _update_file(tmp_path, {"sources": ["policies/escalation.md"], "approve": True})

    assert (
        main(["-C", project.root, "knowledge", "update", "--file", update, "--experimental"]) == 1
    )
    assert "unknown field(s)" in capsys.readouterr().err


def test_update_requires_a_compiled_version_first(tmp_path, capsys):
    project = _project(tmp_path)
    update = _update_file(tmp_path, {"sources": ["policies/escalation.md"]})

    assert (
        main(["-C", project.root, "knowledge", "update", "--file", update, "--experimental"]) == 1
    )
    assert "jev knowledge compile" in capsys.readouterr().err


# -- diff ------------------------------------------------------------------
def test_diff_reports_a_changed_number_with_its_source(tmp_path):
    project = _project(tmp_path)
    directory = tmp_path / "policies"
    _compile(project, _sources(directory))

    (directory / "claims_policy.txt").write_text(
        POLICY.replace("A$15,000", "A$20,000"), encoding="utf-8"
    )
    (directory / "travel.md").write_text(
        "The travel excess is A$250 per claim.\n", encoding="utf-8"
    )
    update = _update_file(
        tmp_path,
        {"sources": ["policies/claims_policy.txt", "policies/travel.md"], "note": "raise"},
    )
    assert main(["-C", project.root, "knowledge", "update", "--file", update, "--experimental"]) == 0

    diff = _json(project, "knowledge", "diff")
    assert diff["from_version"] == 1
    assert diff["to_version"] == 2

    changed = {item["subject"]: item for item in diff["facts"]["changed"]}
    assert "approval_limit" in changed
    assert changed["approval_limit"]["before"]["value"]["amount"] == "15000.00"
    assert changed["approval_limit"]["after"]["value"]["amount"] == "20000.00"
    assert changed["approval_limit"]["after"]["source_id"] == "claims_policy"

    assert "travel" in diff["sources"]["added"]
    assert "claims_policy" in diff["sources"]["changed"]
    # An update adds documents; it does not silently drop the ones it was not
    # given, so escalation is present in both versions and unchanged.
    assert diff["sources"]["unchanged"] == ["escalation"]
    assert diff["sources"]["removed"] == []


def test_diff_needs_two_versions(tmp_path, capsys):
    project = _project(tmp_path)
    _compile(project, _sources(tmp_path / "policies"))

    assert main(["-C", project.root, "knowledge", "diff"]) == 1
    assert "nothing earlier" in capsys.readouterr().err


def test_diff_is_rendered_with_a_sign_per_change(tmp_path, capsys):
    project = _project(tmp_path)
    directory = tmp_path / "policies"
    _compile(project, _sources(directory))
    (directory / "travel.md").write_text("The travel excess is A$250 per claim.\n", encoding="utf-8")
    update = _update_file(tmp_path, {"sources": ["policies/travel.md"]})
    assert main(["-C", project.root, "knowledge", "update", "--file", update, "--experimental"]) == 0
    capsys.readouterr()

    assert main(["-C", project.root, "knowledge", "diff"]) == 0
    text = capsys.readouterr().out
    assert "Knowledge diff v1 -> v2" in text
    assert "  + travel_excess" in text or "  + deductible" in text
    assert "source added: travel" in text


# -- rollback --------------------------------------------------------------
def test_rollback_activates_the_previous_version(tmp_path):
    project = _project(tmp_path)
    _compile(project, _sources(tmp_path / "policies"))
    update = _update_file(tmp_path, {"sources": ["policies/escalation.md"]})
    assert main(["-C", project.root, "knowledge", "update", "--file", update, "--experimental"]) == 0

    report = _json(project, "knowledge", "rollback")
    assert report["from_version"] == 2
    assert report["active"] == 1
    assert _json(project, "knowledge", "status")["active"] == 1


def test_rollback_to_an_unpublished_version_is_refused(tmp_path, capsys):
    project = _project(tmp_path)
    _compile(project, _sources(tmp_path / "policies"))

    assert main(["-C", project.root, "knowledge", "rollback", "--version", "7"]) == 1
    assert "has not been published" in capsys.readouterr().err


# -- status ----------------------------------------------------------------
def test_status_before_anything_is_compiled_says_so(tmp_path):
    project = _project(tmp_path)
    report = _json(project, "knowledge", "status")
    assert report["active"] is None
    assert report["versions"] == []
    assert "no knowledge has been compiled" in report["warnings"][0]


def test_status_marks_the_active_version_in_text_output(tmp_path):
    project = _project(tmp_path)
    _compile(project, _sources(tmp_path / "policies"))
    update = _update_file(tmp_path, {"sources": ["policies/escalation.md"]})
    assert main(["-C", project.root, "knowledge", "update", "--file", update, "--experimental"]) == 0

    text = _text(project, "knowledge", "status")
    assert "* v2" in text
    assert "active: v2" in text


def test_the_group_command_without_an_action_prints_its_help(capsys):
    assert main(["knowledge"]) == 2
    out = capsys.readouterr().out
    assert "compile" in out and "rollback" in out


# -- gate fitting ----------------------------------------------------------
def _ready(tmp_path) -> ProjectPaths:
    """A project with a trained model and a compiled artifact whose table has rows."""

    project = _project(tmp_path)
    dataset = _labelled_csv(tmp_path / "claims.csv")
    assert main(["-C", project.root, "data", "import", dataset]) == 0
    assert main(["-C", project.root, "data", "split", "--licence-reviewed"]) == 0
    assert main(["-C", project.root, "train"]) == 0
    _compile(project, _sources(tmp_path / "policies"))
    return project


def test_fitting_a_gate_is_refused_without_an_explicit_decision(tmp_path, capsys):
    """The gate is part of the experimental compiler, so it inherits the opt-in."""

    project = _ready(tmp_path)

    assert main(["-C", project.root, "knowledge", "gate"]) == 1
    err = capsys.readouterr().err
    assert "§17.2" in err
    assert "knowledge.enabled: true" in err


def test_the_gate_needs_a_compiled_artifact(tmp_path, capsys):
    project = _project(tmp_path)
    dataset = _labelled_csv(tmp_path / "claims.csv")
    assert main(["-C", project.root, "data", "import", dataset]) == 0
    assert main(["-C", project.root, "data", "split", "--licence-reviewed"]) == 0
    assert main(["-C", project.root, "train"]) == 0

    assert main(["-C", project.root, "knowledge", "gate", "--experimental"]) == 1
    assert "no knowledge version is active" in capsys.readouterr().err


def test_the_gate_needs_a_trained_model(tmp_path, capsys):
    project = _project(tmp_path)
    _compile(project, _sources(tmp_path / "policies"))

    assert main(["-C", project.root, "knowledge", "gate", "--experimental"]) == 1
    err = capsys.readouterr().err
    assert "no model at" in err
    assert "jev train" in err


def test_fitting_the_gate_records_scales_against_the_artifact_version(tmp_path):
    project = _ready(tmp_path)

    report = _json(project, "knowledge", "gate", "--experimental")

    assert report["version"] == 1
    assert report["split"] == "validation"
    assert report["n"] > 0
    assert os.path.exists(report["gate_file"])
    with open(report["gate_file"], encoding="utf-8") as handle:
        stored = json.load(handle)
    assert stored["format"] == "jev-knowledge-gate/1"
    assert stored["artifact_version"] == 1
    assert stored["split"] == "validation"
    assert set(stored["scales"]) == set(report["scales"])


def test_fitting_cannot_make_the_split_worse_than_the_model_alone(tmp_path):
    """The search starts at all-zero scales and only accepts improvements."""

    project = _ready(tmp_path)

    report = _json(project, "knowledge", "gate", "--experimental")

    assert report["macro_f1_after"] >= report["macro_f1_before"]
    assert report["accuracy_after"] >= report["accuracy_before"]


def test_the_fitted_gate_is_what_serving_loads(tmp_path):
    from jev_kit.compiler import CompiledKnowledgeProvider, KnowledgeStore

    project = _ready(tmp_path)
    report = _json(project, "knowledge", "gate", "--experimental")

    store = KnowledgeStore(project.knowledge_dir)
    stored = store.gate()

    assert stored.fitted is True
    assert stored.gate.enabled is True
    assert {
        label: round(value, 6) for label, value in stored.gate.scales.items()
    } == report["scales"]

    provider = CompiledKnowledgeProvider(
        artifact=store.active(), encoder=None, gate=stored.gate
    )
    assert provider.gate.scale_for("FRAUD") == stored.gate.scale_for("FRAUD")


def test_serving_attaches_the_fitted_gate_not_just_the_artifact(tmp_path):
    """The gate is only worth fitting if the server reads it back."""

    from jev_kit.api.app import _knowledge_provider
    from jev_kit.api.config import ApiConfig
    from jev_kit.inference.engine import DecisionEngine

    project = _ready(tmp_path)
    report = _json(project, "knowledge", "gate", "--experimental")

    engine = DecisionEngine.from_bundle(project.model_dir)
    config = ApiConfig(
        knowledge_directory=project.knowledge_dir, sessions_path=":memory:"
    )
    provider = _knowledge_provider(config, engine.encoder)

    assert provider is not None
    assert provider.gate.enabled is True
    assert {
        label: round(value, 6) for label, value in provider.gate.scales.items()
    } == report["scales"]


def test_a_gate_fitted_for_an_earlier_version_is_not_applied(tmp_path):
    """Scales describe one table; carrying them to another would be a silent lie."""

    from jev_kit.compiler import KnowledgeStore

    project = _ready(tmp_path)
    _json(project, "knowledge", "gate", "--experimental")

    update = _update_file(
        tmp_path, {"sources": ["policies/claims_policy.txt"], "note": "republished"}
    )
    assert main(["-C", project.root, "knowledge", "update", "--file", update, "--experimental"]) == 0

    stored = KnowledgeStore(project.knowledge_dir).gate()
    assert stored.fitted is False
    assert "version 1" in stored.note and "version 2" in stored.note


def test_a_corrupt_gate_is_reported_and_not_applied(tmp_path):
    from jev_kit.compiler import KnowledgeStore

    project = _ready(tmp_path)
    _json(project, "knowledge", "gate", "--experimental")

    store = KnowledgeStore(project.knowledge_dir)
    with open(store.gate_path, "w", encoding="utf-8") as handle:
        handle.write('{"format": "something-else"}')

    stored = store.gate()
    assert stored.fitted is False
    assert "could not be read" in stored.note

    status = _json(project, "knowledge", "status")
    assert status["gate"]["fitted"] is False


def test_status_reports_the_gate_and_its_scaled_labels(tmp_path):
    project = _ready(tmp_path)
    report = _json(project, "knowledge", "gate", "--experimental")

    status = _json(project, "knowledge", "status")
    assert status["gate"]["fitted"] is True
    assert status["gate"]["artifact_version"] == 1
    assert status["gate"]["labels_scaled"] == report["labels_scaled"]

    text = _text(project, "knowledge", "status")
    assert "gate: fitted for v1" in text


def test_fitting_on_a_missing_split_names_the_fix(tmp_path, capsys):
    project = _ready(tmp_path)

    assert main(["-C", project.root, "knowledge", "gate", "--experimental", "--split", "hidden"]) == 1
    assert "no hidden split" in capsys.readouterr().err


def test_fitting_on_the_test_split_is_flagged_as_spending_the_number(tmp_path):
    project = _ready(tmp_path)

    report = _json(project, "knowledge", "gate", "--experimental", "--split", "test")

    assert report["split"] == "test"
    assert any("optimistic" in note for note in report["warnings"])


def test_the_gate_report_repeats_that_the_compiler_is_experimental(tmp_path):
    project = _ready(tmp_path)

    report = _json(project, "knowledge", "gate", "--experimental")

    assert any("§17.2" in note for note in report["warnings"])


def test_the_gate_report_renders_the_before_and_after(tmp_path):
    project = _ready(tmp_path)
    report = _json(project, "knowledge", "gate", "--experimental")

    text = _text(project, "knowledge", "gate", "--experimental")

    assert "validation" in text
    assert f"{report['macro_f1_before']:.4f}" in text
    assert f"{report['macro_f1_after']:.4f}" in text
