"""``jevkit knowledge compile|status|diff|update|rollback`` (SPECS.md §20.5, §20.10).

The compiler has been in the package since the sparse-table work; this is the part
that makes it reachable, and the part that has to stay honest about what it is.
The controlling fact is §17.2: the compiler has not met the promotion criteria, so
it is off in ``jevkit.yaml`` and every command here refuses to run without an
explicit ``knowledge.enabled: true`` (plus ``experimental: true``) or a one-off
``--experimental``.

Three decisions worth writing down:

* **Updates take documents, not facts.** §20.10 shows ``update --file
  policy-update.json``. The file lists source documents, it does not contain
  facts. A fact typed into a JSON file has no document behind it, so its citation
  would point at nothing - the same reason the API refuses hand-authored facts.
* **Contamination is checked, not assumed.** Association tables are built only
  from splits the dataset manifest marks knowledge-eligible. Evaluation data must
  not reach a knowledge artifact any more than it may reach training.
* **An artifact with an unfitted gate changes no decision.** The report says so.
  Compiled facts are cited as evidence; the gate starts at zero scale, so the
  score is unchanged until a gate is fitted.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Sequence

from jevkit_contracts.manifest import DatasetManifest
from jevkit_contracts.validation import SchemaError

from ..backbone import ReferenceEncoder
from ..compiler import (
    CompiledKnowledgeProvider,
    KnowledgeArtifact,
    KnowledgeError,
    KnowledgeStore,
    SparseTableError,
    build_class_associations,
)
from ..compiler.extraction import (
    SourcedFact,
    SourceError,
    extract_sourced_facts,
    read_source_files,
)
from ..config import ProjectConfig
from ..export.bundle import MODEL_MANIFEST, build_encoder
from .paths import SPLIT_NAMES, ProjectPaths

__all__ = [
    "KnowledgeCommandError",
    "compile_knowledge",
    "diff_versions",
    "fit_knowledge_gate",
    "knowledge_status",
    "render_compile",
    "render_diff",
    "render_gate",
    "render_status",
    "rollback_knowledge",
    "update_knowledge",
]

UPDATE_KEYS = frozenset({"sources", "note"})

EXPERIMENTAL_NOTE = (
    "the compiler is experimental and has not met the SPECS.md §17.2 promotion criteria"
)

EXPERIMENTAL_HINT = (
    EXPERIMENTAL_NOTE
    + ", so it is disabled in jevkit.yaml by default. Set 'knowledge.enabled: true' "
    "(which also requires 'experimental: true') to use it, or pass --experimental "
    "for a one-off trial run."
)


class KnowledgeCommandError(RuntimeError):
    """A knowledge command cannot proceed; the message says what to do instead."""


# -- shared helpers --------------------------------------------------------
def _require_experimental(config: ProjectConfig | None, allow: bool) -> None:
    enabled = bool(config is not None and config.knowledge.enabled)
    if not (enabled or allow):
        raise KnowledgeCommandError(EXPERIMENTAL_HINT)


def _encoder_for(paths: ProjectPaths) -> tuple[Any, dict[str, Any]]:
    """Use the deployed model's encoder when there is one.

    A sparse table is only meaningful in the feature space it was built in. If a
    fitted IDF table exists in ``model/``, that is the space inference will use,
    so compiling against a default encoder would produce associations that never
    line up with the request it claims to explain.
    """

    manifest_path = os.path.join(paths.model_dir, MODEL_MANIFEST)
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        encoder = build_encoder(paths.model_dir, manifest)
        return encoder, {
            "source": "model",
            "encoder": manifest.get("encoder", {}).get("name", "unknown"),
            "note": "feature space and IDF table taken from the trained model",
        }
    return ReferenceEncoder(), {
        "source": "default",
        "encoder": "reference-hashing",
        "note": (
            "no trained model found, so the table was built with the default reference "
            "encoder; compile again after training if the deployed model fits its IDF "
            "table differently"
        ),
    }


def _association_examples(
    paths: ProjectPaths, *, examples_file: str | None
) -> tuple[list[Any], DatasetManifest | None, list[str], list[str]]:
    """Load the labelled corpus for the association table, honouring §6.3.

    Returns (examples, manifest, splits used, warnings).
    """

    from .data_cmds import load_splits

    if examples_file is not None:
        from .data_cmds import require_bench

        io, _, _ = require_bench()
        try:
            examples = list(io.read_jsonl(examples_file))
        except FileNotFoundError as exc:
            raise KnowledgeCommandError(f"no such examples file: {examples_file}") from exc
        return examples, None, [examples_file], [
            f"associations were built from {examples_file} without a dataset manifest, so no "
            "recorded split eligibility covers it; the artifact says so"
        ]

    if not os.path.exists(paths.dataset_manifest):
        return [], None, [], [
            "no dataset manifest found; compiled facts and terminology only, with no "
            "class-association table"
        ]

    with open(paths.dataset_manifest, encoding="utf-8") as handle:
        payload = json.load(handle)
    try:
        manifest = DatasetManifest.from_dict(payload)
    except SchemaError as exc:
        # The contract already forbids a test split being knowledge-eligible. Say
        # that in the compiler's words rather than letting a schema traceback out.
        raise KnowledgeCommandError(
            f"the dataset manifest at {paths.dataset_manifest} is not usable: {exc}"
        ) from exc
    eligible = manifest.knowledge_split_names()
    if not eligible:
        return [], manifest, [], [
            "the dataset manifest marks no split knowledge-eligible; compiled facts and "
            "terminology only. Re-run 'jevkit data split --licence-reviewed' to record a review"
        ]

    splits = load_splits(paths, tuple(eligible))
    examples = [example for name in eligible for example in splits[name]]
    # A test split cannot appear here: DatasetManifest refuses to parse a manifest
    # that marks one eligible, so contamination is stopped before this point.
    return examples, manifest, list(eligible), []


@dataclass(frozen=True, slots=True)
class _Associable:
    """What the CSR builder needs: the text that gets encoded and its labels."""

    text: str
    labels: tuple[str, ...]


def _associable(examples: Sequence[Any]) -> list[_Associable]:
    return [
        _Associable(
            text=f"{getattr(example, 'question', '')} {getattr(example, 'context', '')}".strip(),
            labels=tuple(getattr(example, "labels", ())),
        )
        for example in examples
        if getattr(example, "labels", ())
    ]


def _next_version(store: KnowledgeStore) -> int:
    versions = store.versions()
    return (versions[-1] + 1) if versions else 1


def _summary(artifact: KnowledgeArtifact) -> dict[str, Any]:
    return artifact.summary()


# -- compile ---------------------------------------------------------------
def compile_knowledge(
    paths: ProjectPaths,
    config: ProjectConfig | None,
    *,
    source: str,
    version: int | None = None,
    knowledge_id: str | None = None,
    examples_file: str | None = None,
    allow_experimental: bool = False,
) -> dict[str, Any]:
    """Compile a source directory into a versioned knowledge artifact."""

    _require_experimental(config, allow_experimental)
    store = KnowledgeStore(paths.knowledge_dir)
    target = int(version) if version is not None else _next_version(store)
    versions = store.versions()
    if target in versions:
        raise KnowledgeCommandError(
            f"knowledge version {target} already exists; versions are immutable, so compile "
            f"a new one (the next free version is {_next_version(store)})"
        )

    examples, manifest, splits, warnings = _association_examples(paths, examples_file=examples_file)
    usable = _associable(examples)
    encoder, encoder_report = _encoder_for(paths)
    table = None
    if usable:
        try:
            table = build_class_associations(usable, encoder)
        except SparseTableError as exc:  # pragma: no cover - guarded by _associable
            raise KnowledgeCommandError(str(exc)) from exc
    else:
        encoder_report = {
            **encoder_report,
            "note": "no labelled examples contributed, so there is no association table",
        }

    try:
        artifact = KnowledgeArtifact.build(
            sources_directory=source,
            encoder=encoder,
            examples=usable or None,
            version=target,
            dataset_manifest=manifest,
            allowed_splits=tuple(splits) if manifest is not None else ("train",),
            knowledge_id=knowledge_id or (config.project.name if config else "enterprise"),
        )
    except (SourceError, KnowledgeError) as exc:
        raise KnowledgeCommandError(str(exc)) from exc

    limit_mb = config.knowledge.max_artifact_size_mb if config is not None else 512
    if artifact.footprint_mb() > limit_mb:
        raise KnowledgeCommandError(
            f"the compiled artifact is {artifact.footprint_mb():.1f} MB, above "
            f"knowledge.max_artifact_size_mb ({limit_mb}); reduce the corpus or raise the limit"
        )

    try:
        published = store.publish(artifact)
    except (KnowledgeError, OSError) as exc:
        raise KnowledgeCommandError(f"could not publish knowledge version {target}: {exc}") from exc

    report = {
        **_summary(artifact),
        "knowledge_id": artifact.manifest.get("knowledge_id"),
        "directory": store.version_directory(published),
        "digest": artifact.manifest.get("manifest_hash"),
        "splits": splits,
        "encoder": encoder_report,
        "table": {
            # 'table' is None only when no examples contributed; saying so is
            # clearer than reporting rows: 0, which looks like a fitted table
            "built": table is not None,
            "rows": len(artifact.table.rows),
            "nnz": artifact.table.nnz,
        },
        "warnings": _compile_warnings(artifact, encoder_report, warnings, manifest),
    }
    return report


def _compile_warnings(
    artifact: KnowledgeArtifact,
    encoder_report: dict[str, Any],
    warnings: Sequence[str],
    manifest: DatasetManifest | None,
) -> list[str]:
    notes = list(warnings)
    notes.append(EXPERIMENTAL_NOTE)
    if encoder_report.get("source") == "default" and artifact.table.rows:
        notes.append(encoder_report["note"])
    if manifest is not None:
        used = artifact.manifest["dataset"]["splits"]
        notes.append(
            ("association table built from split(s) " + ", ".join(used) if used else
             "no split contributed to the association table")
            + f"; dataset manifest {manifest.digest[:12]}"
        )
    notes.append(
        "the learned gate starts at zero scale, so these facts are cited as evidence but do "
        "not change a decision score until a gate is fitted"
    )
    return notes


# -- status ----------------------------------------------------------------
def knowledge_status(paths: ProjectPaths) -> dict[str, Any]:
    store = KnowledgeStore(paths.knowledge_dir)
    versions = store.versions()
    entries = []
    problems = []
    for version in versions:
        directory = store.version_directory(version)
        try:
            artifact = KnowledgeArtifact.load(directory)
        except (KnowledgeError, OSError) as exc:
            # A corrupt version is reported, not skipped: silently listing three
            # of four versions is how an operator activates one that is broken.
            problems.append(f"version {version}: {exc}")
            continue
        entries.append(
            {
                "version": version,
                **_summary(artifact),
                "created_at": artifact.manifest.get("created_at"),
                "updated_at": artifact.manifest.get("updated_at"),
                "digest": artifact.manifest.get("manifest_hash"),
            }
        )

    active = store.active_version()
    notes = []
    if not versions:
        notes.append("no knowledge has been compiled in this project")
    elif active is None:
        notes.append("no version is active; compile or 'jevkit knowledge rollback' activates one")

    stored = store.gate()
    gate = {
        "fitted": stored.fitted,
        "artifact_version": stored.artifact_version,
        "applied": stored.fitted,
        "labels_scaled": sorted(
            label for label, value in stored.gate.scales.items() if value != 0.0
        ),
        "path": store.gate_path if os.path.exists(store.gate_path) else None,
        "note": stored.note,
    }
    if versions and not stored.fitted:
        notes.append(stored.note)
    return {
        "directory": paths.knowledge_dir,
        "active": active,
        "versions": entries,
        "gate": gate,
        "problems": problems,
        "warnings": notes,
    }


# -- diff ------------------------------------------------------------------
def _fact_view(fact: SourcedFact) -> dict[str, Any]:
    payload = fact.to_dict()
    return {
        "subject": payload["subject"],
        "kind": payload["kind"],
        "value": payload["value"],
        "source_id": payload["source_id"],
    }


def diff_versions(
    paths: ProjectPaths,
    *,
    from_version: int | None = None,
    to_version: int | None = None,
) -> dict[str, Any]:
    """What changed between two published versions, fact by fact."""

    store = KnowledgeStore(paths.knowledge_dir)
    versions = store.versions()
    if not versions:
        raise KnowledgeCommandError("no knowledge versions have been published")

    target = to_version if to_version is not None else (store.active_version() or versions[-1])
    if from_version is None:
        earlier = [version for version in versions if version < int(target)]
        if not earlier:
            raise KnowledgeCommandError(
                f"version {target} has nothing earlier to compare against; pass --from"
            )
        source = earlier[-1]
    else:
        source = int(from_version)

    for version in (source, int(target)):
        if version not in versions:
            raise KnowledgeCommandError(
                f"knowledge version {version} has not been published (available: "
                + ", ".join(str(item) for item in versions)
                + ")"
            )

    before = KnowledgeArtifact.load(store.version_directory(source))
    after = KnowledgeArtifact.load(store.version_directory(int(target)))

    old = {fact.fact.subject: _fact_view(fact) for fact in before.facts}
    new = {fact.fact.subject: _fact_view(fact) for fact in after.facts}

    added = [new[subject] for subject in sorted(new) if subject not in old]
    removed = [old[subject] for subject in sorted(old) if subject not in new]
    changed = [
        {"subject": subject, "before": old[subject], "after": new[subject]}
        for subject in sorted(set(old) & set(new))
        if old[subject] != new[subject]
    ]

    old_sources = {
        str(entry["source_id"]): str(entry["sha256"])
        for entry in before.manifest.get("sources") or []
    }
    new_sources = {
        str(entry["source_id"]): str(entry["sha256"])
        for entry in after.manifest.get("sources") or []
    }
    old_terms = dict(before.terminology)
    new_terms = dict(after.terminology)

    return {
        "from_version": source,
        "to_version": int(target),
        "facts": {
            "added": added,
            "removed": removed,
            "changed": changed,
            "unchanged": len(set(old) & set(new)) - len(changed),
        },
        "sources": {
            "added": sorted(set(new_sources) - set(old_sources)),
            "removed": sorted(set(old_sources) - set(new_sources)),
            "changed": sorted(
                source_id
                for source_id in set(old_sources) & set(new_sources)
                if old_sources[source_id] != new_sources[source_id]
            ),
            "unchanged": sorted(
                source_id
                for source_id in set(old_sources) & set(new_sources)
                if old_sources[source_id] == new_sources[source_id]
            ),
        },
        "terminology": {
            "added": sorted(set(new_terms) - set(old_terms)),
            "removed": sorted(set(old_terms) - set(new_terms)),
            "changed": sorted(
                key for key in set(old_terms) & set(new_terms) if old_terms[key] != new_terms[key]
            ),
        },
        "table": {
            "before": {"rows": len(before.table.rows), "nnz": before.table.nnz},
            "after": {"rows": len(after.table.rows), "nnz": after.table.nnz},
        },
        "digests": {
            "before": before.manifest.get("manifest_hash"),
            "after": after.manifest.get("manifest_hash"),
        },
    }


# -- update ----------------------------------------------------------------
def _read_update_file(path: str) -> dict[str, Any]:
    if not os.path.exists(path):
        raise KnowledgeCommandError(f"no such update file: {path}")
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise KnowledgeCommandError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise KnowledgeCommandError(f"{path} must contain a JSON object")

    if "facts" in payload:
        raise KnowledgeCommandError(
            "this command activates documents, not facts: a fact typed into an update file has "
            "no source document behind it, so its citation would point at nothing. Put the "
            "changed wording in a source document and list it under 'sources'."
        )
    unknown = sorted(set(payload) - UPDATE_KEYS)
    if unknown:
        raise KnowledgeCommandError(
            f"unknown field(s) in the update file: {', '.join(unknown)}; allowed fields are "
            + ", ".join(sorted(UPDATE_KEYS))
        )
    sources = payload.get("sources")
    if not isinstance(sources, list) or not sources or not all(
        isinstance(item, str) for item in sources
    ):
        raise KnowledgeCommandError(
            "the update file needs a non-empty 'sources' list of document paths"
        )
    note = payload.get("note", "")
    if not isinstance(note, str):
        raise KnowledgeCommandError("the update file's 'note' must be a string")
    return {"sources": sources, "note": note}


def update_knowledge(
    paths: ProjectPaths,
    config: ProjectConfig | None,
    *,
    file: str,
    version: int | None = None,
    allow_experimental: bool = False,
) -> dict[str, Any]:
    """Publish a new version from revised source documents."""

    _require_experimental(config, allow_experimental)
    store = KnowledgeStore(paths.knowledge_dir)
    try:
        active = store.active()
    except KnowledgeError as exc:
        raise KnowledgeCommandError(
            f"{exc}; run 'jevkit knowledge compile' before updating"
        ) from exc

    payload = _read_update_file(file)
    target = int(version) if version is not None else _next_version(store)
    if target in store.versions():
        raise KnowledgeCommandError(f"knowledge version {target} already exists")
    if target <= active.version:
        raise KnowledgeCommandError(
            f"version {target} is not newer than the active version {active.version}; "
            "a knowledge update publishes forward"
        )

    try:
        documents = read_source_files(
            [os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(file)), item))
             if not os.path.isabs(item) else item
             for item in payload["sources"]]
        )
    except SourceError as exc:
        raise KnowledgeCommandError(str(exc)) from exc

    facts = [
        SourcedFact(fact=sourced.fact, source_id=sourced.source_id, source_version=target)
        for sourced in extract_sourced_facts(documents)
    ]
    updated = active.with_facts(facts, version=target, sources=documents)
    # created_at belongs to the artifact family; updated_at says when this
    # version's text was published, which is what an operator reads off a version.
    updated.manifest["updated_at"] = _now()

    old_subjects = {fact.fact.subject for fact in active.facts}
    replaced_sources = sorted(
        {document.source_id for document in documents}
        & {str(entry["source_id"]) for entry in active.manifest.get("sources") or []}
    )
    try:
        published = store.publish(updated)
    except (KnowledgeError, OSError) as exc:
        raise KnowledgeCommandError(f"could not publish knowledge version {target}: {exc}") from exc

    return {
        **_summary(updated),
        "version": published,
        "previous_version": active.version,
        "directory": store.version_directory(published),
        "digest": updated.manifest.get("manifest_hash"),
        "note": payload["note"],
        "sources": [document.to_dict() for document in documents],
        "replaced_sources": replaced_sources,
        "facts_added": sorted({fact.fact.subject for fact in updated.facts} - old_subjects),
        "facts_extracted": len(facts),
        "warnings": [
            EXPERIMENTAL_NOTE,
            "the learned gate starts at zero scale, so the new facts are cited but do not "
            "change a decision score until a gate is fitted",
        ],
    }


def _now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# -- rollback --------------------------------------------------------------
def rollback_knowledge(paths: ProjectPaths, *, version: int | None = None) -> dict[str, Any]:
    store = KnowledgeStore(paths.knowledge_dir)
    before = store.active_version()
    try:
        activated = store.rollback(version)
    except KnowledgeError as exc:
        raise KnowledgeCommandError(str(exc)) from exc
    return {
        "from_version": before,
        "active": activated,
        "versions": store.versions(),
        "directory": store.version_directory(activated),
    }


# -- gate fitting ----------------------------------------------------------
def fit_knowledge_gate(
    paths: ProjectPaths,
    config: ProjectConfig | None,
    *,
    split: str = "validation",
    max_scale: float = 2.0,
    grid_steps: int = 21,
    allow_experimental: bool = False,
) -> dict[str, Any]:
    """Fit per-label gate scales so compiled knowledge can move a score.

    Until this runs, an artifact is evidence-only: the gate sits at zero scale and
    the decision is the model's. Fitting is a supervised step, so it happens on a
    held-out split - validation by default. Fitting on train would learn how much
    to trust a table against the very examples that trained the head, and fitting
    on test would spend the number the customer is going to be shown.
    """

    from ..compiler import GateConfig, GateRow, fit_gate_rows
    from ..export.bundle import read_known_labels
    from ..inference.engine import DecisionEngine
    from ..training.dataset import encode_request

    _require_experimental(config, allow_experimental)
    if split not in SPLIT_NAMES:
        raise KnowledgeCommandError(
            f"no {split} split: choosing from {', '.join(SPLIT_NAMES)} "
            "(the gate is fitted on held-out data)"
        )
    store = KnowledgeStore(paths.knowledge_dir)
    active_version = store.active_version()
    if active_version is None:
        raise KnowledgeCommandError(
            "no knowledge version is active; run 'jevkit knowledge compile' before fitting a gate"
        )
    if not os.path.isdir(paths.model_dir):
        raise KnowledgeCommandError(
            f"no model at {paths.model_dir}; the gate is fitted against the trained head, so "
            "run 'jevkit train' first"
        )

    from .data_cmds import require_bench  # noqa: PLC0415 - optional dependency

    io, _, _ = require_bench()
    example_path = paths.split(split)
    if not os.path.exists(example_path):
        raise KnowledgeCommandError(
            f"no {split} split at {example_path}; run 'jevkit data split' first"
        )

    engine = DecisionEngine.from_bundle(paths.model_dir)
    artifact = store.active()
    provider = CompiledKnowledgeProvider(artifact=artifact, encoder=engine.encoder)
    known = read_known_labels(paths.model_dir)

    rows: list[Any] = []
    skipped: list[str] = []
    for example in io.read_jsonl(example_path):
        candidates = tuple(example.choices) if example.choices else known
        if len(candidates) < 2:
            skipped.append("no candidate decisions")
            continue
        if len(example.labels) != 1:
            skipped.append("not a single-label example")
            continue
        request = example.as_request(choices=candidates)
        labels, features = encode_request(
            request.text, candidates, engine.encoder, engine.head.feature_space
        )
        neural = engine.head.scores(features)
        knowledge = provider.knowledge_scores(request.text, list(labels))
        rows.append(
            GateRow(
                labels=labels,
                neural=tuple(neural),
                knowledge=tuple(knowledge.get(label, 0.0) for label in labels),
                truth=example.labels[0],
            )
        )

    if not rows:
        raise KnowledgeCommandError(
            f"no {split} example could be scored; the gate needs single-label examples and at "
            "least two candidate decisions per example"
        )

    gate, report = fit_gate_rows(
        rows,
        config=GateConfig(enabled=True, max_scale=max_scale, grid_steps=grid_steps),
    )
    gate_file = store.save_gate(
        gate, artifact_version=active_version, split=split, report=report.to_dict()
    )

    warnings: list[str] = [EXPERIMENTAL_NOTE]
    moved = {label: value for label, value in report.scales.items() if value != 0.0}
    if not moved:
        warnings.append(
            "the search found no label whose score improved by admitting compiled knowledge, so "
            "every scale stayed at zero; this is a finding about the table, not a failed run"
        )
    if split == "test":
        warnings.append(
            "the gate was fitted on the test split, so this report's after-numbers are optimistic "
            "and the split can no longer measure the deployment"
        )
    warnings.append(
        "one split, one seed: these scales are fitted to this data, and a different validation "
        "sample may move them"
    )

    payload = report.to_dict()
    return {
        "version": active_version,
        "split": split,
        "n": report.n,
        "skipped_examples": len(skipped),
        "gate_file": gate_file,
        "scales": payload["scales"],
        "labels_scaled": sorted(moved),
        "accuracy_before": payload["accuracy_before"],
        "accuracy_after": payload["accuracy_after"],
        "macro_f1_before": payload["macro_f1_before"],
        "macro_f1_after": payload["macro_f1_after"],
        "max_scale": max_scale,
        "grid_steps": grid_steps,
        "warnings": warnings,
    }


# -- text renderers --------------------------------------------------------
def render_compile(report: dict[str, Any]) -> str:
    lines = [
        f"Compiled knowledge version {report['version']} ({report['knowledge_id']})",
        f"  facts: {report['facts']}  terminology: {report['terminology']}  "
        f"footprint: {report['footprint_mb']} MB",
        f"  sources: {', '.join(report['sources']) or 'none'}",
    ]
    if report["table"]["built"]:
        lines.append(
            f"  association table: {report['table']['rows']} labels, "
            f"{report['table']['nnz']} non-zero weights"
        )
    else:
        lines.append("  association table: not built (no labelled examples)")
    lines.append(f"  artifact: {report['directory']}")
    lines.append(f"  digest: {str(report['digest'])[:16]}")
    if report["warnings"]:
        lines.append("")
        lines.append("Notes")
        lines.extend(f"  - {note}" for note in report["warnings"])
    return "\n".join(lines)


def render_gate(report: dict[str, Any]) -> str:
    lines = [
        f"Fitted the knowledge gate for version {report['version']} on the {report['split']} "
        f"split ({report['n']} examples)",
        f"  macro-F1: {report['macro_f1_before']:.4f} -> {report['macro_f1_after']:.4f}   "
        f"accuracy: {report['accuracy_before']:.4f} -> {report['accuracy_after']:.4f}",
    ]
    if report["labels_scaled"]:
        for label in report["labels_scaled"]:
            lines.append(f"  {label}: scale {report['scales'][label]:.3f}")
    else:
        lines.append("  every scale stayed at zero: compiled knowledge did not improve this split")
    lines.append(f"  gate file: {report['gate_file']}")
    if report["skipped_examples"]:
        lines.append(f"  skipped: {report['skipped_examples']} examples without a usable label")
    lines.append("")
    lines.extend(f"  - {note}" for note in report["warnings"])
    return "\n".join(lines)


def render_status(report: dict[str, Any]) -> str:
    lines = [f"Knowledge: {report['directory']}"]
    if not report["versions"]:
        lines.append("  no versions published")
    for entry in report["versions"]:
        marker = "*" if entry["version"] == report["active"] else " "
        lines.append(
            f" {marker} v{entry['version']}: {entry['facts']} facts, "
            f"{len(entry['sources'])} sources, "
            f"{entry['footprint_mb']} MB, "
            f"{entry.get('updated_at') or entry.get('created_at') or 'unknown date'}"
        )
    if report["active"] is not None:
        lines.append(f"  active: v{report['active']}")
    gate = report.get("gate") or {}
    if gate:
        if gate.get("fitted"):
            scaled = ", ".join(gate.get("labels_scaled") or []) or "no non-zero scales"
            lines.append(f"  gate: fitted for v{gate['artifact_version']} ({scaled})")
        else:
            lines.append(f"  gate: not applied - {gate.get('note')}")
    if report["problems"]:
        lines.append("")
        lines.append("Problems")
        lines.extend(f"  ! {problem}" for problem in report["problems"])
    if report["warnings"]:
        lines.append("")
        lines.extend(f"  - {note}" for note in report["warnings"])
    return "\n".join(lines)


def render_diff(report: dict[str, Any]) -> str:
    facts = report["facts"]
    lines = [
        f"Knowledge diff v{report['from_version']} -> v{report['to_version']}",
        f"  facts: +{len(facts['added'])} -{len(facts['removed'])} "
        f"~{len(facts['changed'])} ({facts['unchanged']} unchanged)",
    ]
    for item in facts["added"]:
        lines.append(f"  + {item['subject']} = {item['value']} [{item['source_id']}]")
    for item in facts["removed"]:
        lines.append(f"  - {item['subject']} = {item['value']} [{item['source_id']}]")
    for item in facts["changed"]:
        lines.append(
            f"  ~ {item['subject']}: {item['before']['value']} -> {item['after']['value']} "
            f"[{item['after']['source_id']}]"
        )
    for label, values in (
        ("source added", report["sources"]["added"]),
        ("source removed", report["sources"]["removed"]),
        ("source changed", report["sources"]["changed"]),
        ("term added", report["terminology"]["added"]),
        ("term removed", report["terminology"]["removed"]),
        ("term changed", report["terminology"]["changed"]),
    ):
        for value in values:
            lines.append(f"  {label}: {value}")
    if not any(
        [
            facts["added"],
            facts["removed"],
            facts["changed"],
            report["sources"]["added"],
            report["sources"]["removed"],
            report["sources"]["changed"],
        ]
    ):
        lines.append("  no fact or source changed between these versions")
    return "\n".join(lines)


def render_update(report: dict[str, Any]) -> str:
    lines = [
        f"Published knowledge version {report['version']} "
        f"(was v{report['previous_version']})",
        f"  sources: {', '.join(str(item['source_id']) for item in report['sources'])}",
        f"  facts extracted: {report['facts_extracted']}, total facts: {report['facts']}",
        f"  artifact: {report['directory']}",
    ]
    if report["replaced_sources"]:
        lines.append(
            f"  replaced text in: {', '.join(report['replaced_sources'])} "
            "(facts from the previous text are gone)"
        )
    if report["note"]:
        lines.append(f"  note: {report['note']}")
    if report["warnings"]:
        lines.append("")
        lines.extend(f"  - {note}" for note in report["warnings"])
    return "\n".join(lines)


def render_rollback(report: dict[str, Any]) -> str:
    return (
        f"Activated knowledge version {report['active']} "
        f"(was {report['from_version'] if report['from_version'] is not None else 'none'})\n"
        f"  artifact: {report['directory']}"
    )
