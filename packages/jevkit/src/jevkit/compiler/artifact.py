"""Knowledge artifacts: the compiled output, with provenance and hashes.

An artifact is a directory:

```
knowledge/
├── manifest.json        # version, source hashes, table/fact hashes, counts
├── table.json           # sparse class-conditioned associations (CSR)
├── facts.json           # typed facts with source spans
└── terminology.json     # canonical term mappings
```

It is *not* a vector index and it does not require a database server
(SPECS.md §16.3). Everything is a file an operator can inspect, diff and carry into
an air-gapped site.

The compiler also enforces the contamination rule from §6.3: if a dataset manifest
is supplied, only splits marked knowledge-eligible may contribute, and the artifact
records which splits it was built from.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from jevkit_contracts.manifest import DatasetManifest, sha256_file

from ..backbone.base import Encoder
from .sparse_tables.csr import CSRTable, build_class_associations, merge_tables
from .extraction.sources import (
    SourcedFact,
    SourceDocument,
    canonicalize,
    extract_sourced_facts,
    read_sources,
    terminology_mappings,
)

KNOWLEDGE_SCHEMA_VERSION = 1
GATE_FORMAT = "jevkit-knowledge-gate/1"
MANIFEST = "manifest.json"
TABLE = "table.json"
FACTS = "facts.json"
TERMINOLOGY = "terminology.json"


class KnowledgeError(RuntimeError):
    """Raised when an artifact cannot be built, loaded or verified."""


class ContaminationError(KnowledgeError):
    """Raised when evaluation data would enter compiled knowledge (SPECS.md §6.3)."""


@dataclass
class KnowledgeArtifact:
    manifest: dict[str, Any]
    table: CSRTable
    facts: tuple[SourcedFact, ...]
    terminology: Mapping[str, str]
    directory: str = ""

    # -- properties ------------------------------------------------------
    @property
    def version(self) -> int:
        return int(self.manifest.get("version", 0))

    @property
    def facts_by_subject(self) -> dict[str, SourcedFact]:
        return {fact.fact.subject: fact for fact in self.facts}

    def footprint_bytes(self) -> int:
        table_bytes = self.table.memory_bytes()
        facts_bytes = sum(len(json.dumps(fact.to_dict())) for fact in self.facts)
        return table_bytes + facts_bytes

    def footprint_mb(self) -> float:
        return round(self.footprint_bytes() / (1024 * 1024), 4)

    def summary(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "rows": len(self.table.rows),
            "nnz": self.table.nnz,
            "facts": len(self.facts),
            "terminology": len(self.terminology),
            "footprint_mb": self.footprint_mb(),
            "sources": [source["source_id"] for source in self.manifest.get("sources", [])],
        }

    # -- building --------------------------------------------------------
    @classmethod
    def build(
        cls,
        *,
        sources_directory: str,
        encoder: Encoder,
        examples: Sequence[Any] | None = None,
        version: int = 1,
        dataset_manifest: DatasetManifest | None = None,
        allowed_splits: Sequence[str] = ("train",),
        knowledge_id: str = "enterprise",
    ) -> KnowledgeArtifact:
        if dataset_manifest is not None:
            for name in allowed_splits:
                # raises if the split is missing or not knowledge-eligible
                dataset_manifest.require_knowledge_eligible(name)

        documents: list[SourceDocument] = read_sources(sources_directory)
        facts = tuple(extract_sourced_facts(documents))
        terminology = terminology_mappings(documents)

        tables: list[CSRTable] = []
        if examples:
            tables.append(build_class_associations(examples, encoder))
        if not tables:
            # Facts alone are still useful (authoritative numbers, dates, rules);
            # an empty table keeps the artifact shape uniform.
            tables.append(CSRTable(rows=(), indptr=(0,), indices=(), data=()))
        table = tables[0] if len(tables) == 1 else merge_tables(tables)

        manifest = {
            "schema_version": KNOWLEDGE_SCHEMA_VERSION,
            "knowledge_id": knowledge_id,
            "version": version,
            "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "sources": [document.to_dict() for document in documents],
            "dataset": (
                {
                    "dataset_id": dataset_manifest.dataset_id,
                    "version": dataset_manifest.version,
                    "splits": list(allowed_splits),
                    "manifest_hash": dataset_manifest.digest,
                }
                if dataset_manifest is not None
                else None
            ),
            "table": {
                "rows": len(table.rows),
                "nnz": table.nnz,
                "bytes": table.memory_bytes(),
            },
            "facts": {
                "count": len(facts),
                "subjects": sorted({fact.fact.subject for fact in facts}),
            },
            "terminology": len(terminology),
            "provenance_required": True,
            "artifacts": {},
        }
        artifact = cls(
            manifest=manifest, table=table, facts=facts, terminology=dict(terminology)
        )
        return artifact

    # -- writing ---------------------------------------------------------
    def write(self, directory: str) -> dict[str, Any]:
        os.makedirs(directory, exist_ok=True)
        self.table.save(os.path.join(directory, TABLE))
        _write_json(
            os.path.join(directory, FACTS),
            {"facts": [fact.to_dict() for fact in self.facts]},
        )
        _write_json(
            os.path.join(directory, TERMINOLOGY),
            {"mappings": dict(sorted(self.terminology.items()))},
        )

        artifacts = {}
        for name in (TABLE, FACTS, TERMINOLOGY):
            path = os.path.join(directory, name)
            artifacts[name] = {"sha256": sha256_file(path), "bytes": os.path.getsize(path)}
        manifest = dict(self.manifest)
        manifest["artifacts"] = artifacts
        manifest["manifest_hash"] = _digest(manifest)
        _write_json(os.path.join(directory, MANIFEST), manifest)

        self.manifest = manifest
        self.directory = directory
        return manifest

    # -- loading ---------------------------------------------------------
    @classmethod
    def load(cls, directory: str, *, verify: bool = True) -> KnowledgeArtifact:
        manifest_path = os.path.join(directory, MANIFEST)
        if not os.path.exists(manifest_path):
            raise KnowledgeError(f"no {MANIFEST} in {directory!r}; is this a knowledge artifact?")
        manifest = _read_json(manifest_path)

        if verify:
            for name, entry in (manifest.get("artifacts") or {}).items():
                path = os.path.join(directory, name)
                if not os.path.exists(path):
                    raise KnowledgeError(f"knowledge artifact is missing {name!r}")
                actual = sha256_file(path)
                if actual != entry.get("sha256"):
                    raise KnowledgeError(
                        f"knowledge artefact {name!r} does not match its manifest hash"
                    )
            if _digest(manifest) != manifest.get("manifest_hash"):
                raise KnowledgeError("knowledge manifest hash does not match its contents")

        table = CSRTable.load(os.path.join(directory, TABLE))
        facts_payload = _read_json(os.path.join(directory, FACTS))
        facts = tuple(
            _fact_from_dict(item) for item in facts_payload.get("facts", [])
        )
        terminology = _read_json(os.path.join(directory, TERMINOLOGY)).get("mappings", {})
        return cls(
            manifest=manifest,
            table=table,
            facts=facts,
            terminology=dict(terminology),
            directory=directory,
        )

    # -- editing ---------------------------------------------------------
    def with_facts(
        self,
        extra: Sequence[SourcedFact],
        *,
        version: int,
        sources: Sequence[SourceDocument] = (),
    ) -> KnowledgeArtifact:
        """Return a new in-memory version with additional facts.

        A fact is keyed by subject, so a revised document replaces the fact it
        used to state rather than leaving both in the artifact. Facts whose source
        document is being replaced are dropped first: an old sentence that no
        longer exists in the source must not keep answering questions.

        ``sources`` are the documents this revision came from. A document with an
        existing ``source_id`` replaces the old entry, because the whole point of
        an update is that the citation now points at new text.
        """

        incoming_sources = {document.source_id: document for document in sources}
        kept = [fact for fact in self.facts if fact.source_id not in incoming_sources]
        merged = {fact.fact.subject: fact for fact in kept}
        for fact in extra:
            merged[fact.fact.subject] = fact

        manifest = dict(self.manifest)
        manifest["version"] = version
        manifest["facts"] = {
            "count": len(merged),
            "subjects": sorted(merged),
        }
        if incoming_sources:
            source_entries = {
                str(entry["source_id"]): dict(entry)
                for entry in manifest.get("sources") or []
            }
            for source_id, document in incoming_sources.items():
                source_entries[source_id] = document.to_dict()
            manifest["sources"] = [
                source_entries[source_id] for source_id in sorted(source_entries)
            ]
        return KnowledgeArtifact(
            manifest=manifest,
            table=self.table,
            facts=tuple(merged[subject] for subject in sorted(merged)),
            terminology=self.terminology,
            directory="",
        )


@dataclass(frozen=True, slots=True)
class StoredGate:
    """The gate on disk and whether it may be applied to the active artifact.

    A gate is a set of per-label scales over *one* association table. Its numbers
    mean nothing against a different table, so a gate fitted for v2 is not applied
    when v1 is active - it is reported as unfitted, with the reason.
    """

    gate: Any
    fitted: bool
    artifact_version: int | None
    note: str


@dataclass
class KnowledgeStore:
    """Versioned artifacts on disk with transactional activation and rollback."""

    root: str

    def version_directory(self, version: int) -> str:
        return os.path.join(self.root, "versions", f"v{int(version)}")

    def publish(self, artifact: KnowledgeArtifact) -> int:
        version = artifact.version
        directory = self.version_directory(version)
        artifact.write(directory)
        self._set_active(version)
        return version

    def activate(self, version: int) -> int:
        if not os.path.isdir(self.version_directory(version)):
            raise KnowledgeError(f"knowledge version {version} has not been published")
        self._set_active(version)
        return version

    def rollback(self, to_version: int | None = None) -> int:
        """Activate the previous version, or an explicit one, and report it."""

        if to_version is None:
            active = self.active_version()
            if active is None:
                raise KnowledgeError("no active knowledge version to roll back from")
            published = self.versions()
            earlier = [version for version in published if version < active]
            if not earlier:
                raise KnowledgeError(f"no version earlier than {active} to roll back to")
            to_version = earlier[-1]
        return self.activate(to_version)

    def versions(self) -> list[int]:
        base = os.path.join(self.root, "versions")
        if not os.path.isdir(base):
            return []
        versions = []
        for name in os.listdir(base):
            if name.startswith("v") and name[1:].isdigit():
                versions.append(int(name[1:]))
        return sorted(versions)

    def active_version(self) -> int | None:
        path = os.path.join(self.root, "active.json")
        if not os.path.exists(path):
            return None
        return int(_read_json(path).get("version", 0)) or None

    def active(self) -> KnowledgeArtifact:
        version = self.active_version()
        if version is None:
            raise KnowledgeError("no active knowledge artifact")
        return KnowledgeArtifact.load(self.version_directory(version))

    def _set_active(self, version: int) -> None:
        os.makedirs(self.root, exist_ok=True)
        _write_json(os.path.join(self.root, "active.json"), {"version": int(version)})

    # -- learned gate ----------------------------------------------------
    @property
    def gate_path(self) -> str:
        return os.path.join(self.root, "gate.json")

    def save_gate(
        self,
        gate: Any,
        *,
        artifact_version: int,
        split: str,
        report: Mapping[str, Any] | None = None,
    ) -> str:
        """Persist fitted scales next to the versions, not inside one.

        Versions are immutable: a published artifact is the evidence a decision
        cited, and rewriting it to add a gate would change what v3 meant after v3
        answered questions. The gate therefore sits beside them and records the
        version it was fitted against.
        """

        payload = {
            "format": GATE_FORMAT,
            "artifact_version": int(artifact_version),
            "split": split,
            "max_scale": gate.config.max_scale,
            "grid_steps": gate.config.grid_steps,
            "scales": {
                label: round(float(value), 6) for label, value in sorted(gate.scales.items())
            },
            "report": dict(report or {}),
        }
        os.makedirs(self.root, exist_ok=True)
        _write_json(self.gate_path, payload)
        return self.gate_path

    def gate(self) -> StoredGate:
        """Read the gate, and decide whether it applies to the active version."""

        from .fusion.gate import GateConfig, LearnedGate  # circular at import time

        unfitted = LearnedGate()
        if not os.path.exists(self.gate_path):
            return StoredGate(
                unfitted,
                False,
                None,
                "no gate has been fitted, so compiled knowledge is cited as evidence but "
                "changes no decision score",
            )
        try:
            payload = _read_json(self.gate_path)
            if payload.get("format") != GATE_FORMAT:
                raise KnowledgeError(
                    f"{self.gate_path!r} is not a {GATE_FORMAT} file; run 'jevkit knowledge gate' again"
                )
            scales = {
                str(label): float(value)
                for label, value in dict(payload.get("scales") or {}).items()
            }
            artifact_version = int(payload.get("artifact_version", 0))
            config = GateConfig(
                enabled=True,
                max_scale=float(payload.get("max_scale", 2.0)),
                grid_steps=max(2, int(payload.get("grid_steps", 21))),
            )
            gate = LearnedGate(config=config, scales=scales)
        except (OSError, ValueError, KnowledgeError) as exc:
            return StoredGate(
                unfitted,
                False,
                None,
                f"the gate at {self.gate_path} could not be read ({exc}); serving without it",
            )

        active = self.active_version()
        if active is None:
            return StoredGate(
                unfitted,
                False,
                artifact_version,
                "a gate is fitted but no knowledge version is active, so it is not applied",
            )
        if artifact_version != active:
            return StoredGate(
                unfitted,
                False,
                artifact_version,
                f"the gate was fitted for version {artifact_version} and version {active} is "
                "active; scales are per table, so it is not applied until it is refitted",
            )
        return StoredGate(
            gate,
            True,
            artifact_version,
            f"gate fitted on the {payload.get('split', 'validation')} split for version {active}",
        )


def measure_update_latency_micros(action: Any, repeats: int = 5) -> float:
    """Median wall time of a knowledge update, in microseconds."""

    samples: list[float] = []
    for _ in range(max(1, repeats)):
        started = time.perf_counter()
        action()
        samples.append((time.perf_counter() - started) * 1_000_000)
    samples.sort()
    return round(samples[len(samples) // 2], 3)


def _fact_from_dict(payload: Mapping[str, Any]) -> SourcedFact:
    from ..context.extraction import ExtractedFact

    value = payload.get("value")
    if isinstance(value, Mapping) and "currency" in value:
        from decimal import Decimal

        from ..calculations.quantity import Money

        value = Money(Decimal(str(value["amount"])), str(value["currency"]))
    span = tuple(payload.get("span", (0, 0)))
    return SourcedFact(
        fact=ExtractedFact(
            subject=str(payload.get("subject", "")),
            kind=str(payload.get("kind", "")),
            value=value,
            pattern=str(payload.get("pattern", "")),
            span=(int(span[0]), int(span[1])),
            evidence=str(payload.get("evidence", "")),
        ),
        source_id=str(payload.get("source_id", "")),
        source_version=int(payload.get("source_version", 0)),
    )


def _digest(manifest: Mapping[str, Any]) -> str:
    payload = {key: value for key, value in manifest.items() if key != "manifest_hash"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _write_json(path: str, payload: Mapping[str, Any]) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def _read_json(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise KnowledgeError(f"{path!r} does not contain a JSON object")
    return payload


__all__ = [
    "ContaminationError",
    "KNOWLEDGE_SCHEMA_VERSION",
    "KnowledgeArtifact",
    "KnowledgeError",
    "KnowledgeStore",
    "canonicalize",
    "measure_update_latency_micros",
]
