"""Dataset manifests.

Every benchmark dataset ships with a manifest that pins what it is, where it came
from, what the licence allows and the hash of every split (SPECS.md §6.3). The
manifest is the artefact an auditor reads instead of trusting a README.

It is also the enforcement point for two rules that are easy to get wrong:

* test data must not enter compiled knowledge, so test splits are marked
  ``knowledge_eligible=False`` by default;
* splitting must be leakage-safe, so a manifest records the split strategy that
  produced it alongside the group key that was used.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Mapping

from .validation import (
    Issue,
    SchemaError,
    reject_unknown_keys,
    require_bool,
    require_int,
    require_str,
    raise_if_issues,
)

SPLIT_NAMES = ("train", "validation", "test", "hidden")
"""``hidden`` is the release-certification subset (SPECS.md §6.3). It is
published as a hash only, never as data."""

HEX64 = "0123456789abcdef"


@dataclass(frozen=True, slots=True)
class SplitManifest:
    name: str
    count: int
    sha256: str
    labels: tuple[str, ...] = ()
    knowledge_eligible: bool = True
    notes: str = ""

    def __post_init__(self) -> None:
        issues: list[Issue] = []
        if self.name not in SPLIT_NAMES:
            issues.append(Issue("name", f"must be one of {SPLIT_NAMES}"))
        require_int(self.count, "count", issues, minimum=0)
        _check_sha256(self.sha256, "sha256", issues)
        require_bool(self.knowledge_eligible, "knowledge_eligible", issues)
        if self.name in {"test", "hidden"} and self.knowledge_eligible:
            issues.append(
                Issue(
                    "knowledge_eligible",
                    "test and hidden splits must not be eligible for compiled knowledge",
                )
            )
        raise_if_issues(issues)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "count": self.count,
            "sha256": self.sha256,
            "labels": list(self.labels),
            "knowledge_eligible": self.knowledge_eligible,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SplitManifest:
        if not isinstance(payload, Mapping):
            raise SchemaError(Issue("split", "expected an object"))
        issues: list[Issue] = []
        reject_unknown_keys(
            payload, {"name", "count", "sha256", "labels", "knowledge_eligible", "notes"}, "split", issues
        )
        raise_if_issues(issues)
        return cls(
            name=str(payload.get("name", "")),
            count=payload.get("count", 0),
            sha256=str(payload.get("sha256", "")),
            labels=tuple(str(label) for label in payload.get("labels", []) or ()),
            knowledge_eligible=payload.get(
                "knowledge_eligible", str(payload.get("name", "")) in {"train", "validation"}
            ),
            notes=str(payload.get("notes", "")),
        )


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    dataset_id: str
    version: str
    revision: str
    source: str
    license: str
    task: str
    splits: Mapping[str, SplitManifest]
    capability: str = ""
    priority: str = "P1"
    transformation: str = ""
    split_strategy: str = "group_aware_stratified"
    group_key: str | None = None
    licence_reviewed: bool = False
    created_at: str = ""
    notes: str = ""
    manifest_hash: str = ""

    def __post_init__(self) -> None:
        issues: list[Issue] = []
        require_str(self.dataset_id, "dataset_id", issues)
        require_str(self.version, "version", issues)
        require_str(self.revision, "revision", issues)
        require_str(self.source, "source", issues)
        require_str(self.license, "license", issues)
        require_str(self.task, "task", issues)
        if self.priority not in {"P0", "P1", "P2"}:
            issues.append(Issue("priority", "must be P0, P1 or P2"))
        if not isinstance(self.splits, Mapping) or not self.splits:
            issues.append(Issue("splits", "at least one split is required"))
        else:
            for key, split in self.splits.items():
                if key != split.name:
                    issues.append(Issue(f"splits.{key}", f"key does not match split name {split.name!r}"))
        if not isinstance(self.licence_reviewed, bool):
            issues.append(Issue("licence_reviewed", "expected a boolean"))
        raise_if_issues(issues)

    # -- derived ---------------------------------------------------------
    @property
    def digest(self) -> str:
        """Hash of the manifest with its own hash field blanked.

        This is what a run report cites, and what ``verify_artifacts`` compares
        against a signed bundle.
        """

        canonical = json.dumps(self._payload(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @property
    def total_examples(self) -> int:
        return sum(split.count for split in self.splits.values())

    def knowledge_split_names(self) -> tuple[str, ...]:
        return tuple(
            name for name, split in sorted(self.splits.items()) if split.knowledge_eligible
        )

    def require_knowledge_eligible(self, name: str) -> SplitManifest:
        split = self.splits.get(name)
        if split is None:
            raise KeyError(f"split {name!r} is not part of dataset {self.dataset_id!r}")
        if not split.knowledge_eligible:
            raise ValueError(
                f"split {name!r} of {self.dataset_id!r} must not contribute compiled knowledge "
                "(SPECS.md §6.3)"
            )
        return split

    # -- serialisation ---------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["manifest_hash"] = self.manifest_hash or self.digest
        return payload

    def _payload(self) -> dict[str, Any]:
        """Manifest contents without ``manifest_hash``.

        Kept separate from :meth:`to_dict` because the hash is computed over the
        payload, and a payload that contained its own hash would not terminate.
        """

        payload: dict[str, Any] = {
            "dataset_id": self.dataset_id,
            "version": self.version,
            "revision": self.revision,
            "source": self.source,
            "license": self.license,
            "licence_reviewed": self.licence_reviewed,
            "task": self.task,
            "capability": self.capability,
            "priority": self.priority,
            "transformation": self.transformation,
            "split_strategy": self.split_strategy,
            "splits": {name: split.to_dict() for name, split in sorted(self.splits.items())},
            "created_at": self.created_at,
            "notes": self.notes,
        }
        if self.group_key is not None:
            payload["group_key"] = self.group_key
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> DatasetManifest:
        if not isinstance(payload, Mapping):
            raise SchemaError(Issue("", "expected an object"))
        issues: list[Issue] = []
        reject_unknown_keys(
            payload,
            {
                "dataset_id",
                "version",
                "revision",
                "source",
                "license",
                "licence_reviewed",
                "task",
                "capability",
                "priority",
                "transformation",
                "split_strategy",
                "group_key",
                "splits",
                "created_at",
                "notes",
                "manifest_hash",
            },
            "",
            issues,
        )
        raise_if_issues(issues)
        raw_splits = payload.get("splits")
        if not isinstance(raw_splits, Mapping):
            raise SchemaError(Issue("splits", "expected an object"))
        return cls(
            dataset_id=str(payload.get("dataset_id", "")),
            version=str(payload.get("version", "")),
            revision=str(payload.get("revision", "")),
            source=str(payload.get("source", "")),
            license=str(payload.get("license", "")),
            licence_reviewed=bool(payload.get("licence_reviewed", False)),
            task=str(payload.get("task", "")),
            capability=str(payload.get("capability", "")),
            priority=str(payload.get("priority", "P1")),
            transformation=str(payload.get("transformation", "")),
            split_strategy=str(payload.get("split_strategy", "group_aware_stratified")),
            group_key=payload.get("group_key"),
            splits={
                str(name): SplitManifest.from_dict(split)
                for name, split in raw_splits.items()
                if isinstance(split, Mapping)
            },
            created_at=str(payload.get("created_at", "")),
            notes=str(payload.get("notes", "")),
            manifest_hash=str(payload.get("manifest_hash", "")),
        )


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_sha256(value: str, field_name: str, issues: list[Issue]) -> None:
    if not isinstance(value, str) or len(value) != 64 or any(c not in HEX64 for c in value.lower()):
        issues.append(Issue(field_name, "expected a 64-character hex sha256 digest"))


__all__ = ["DatasetManifest", "SplitManifest", "sha256_file", "SPLIT_NAMES"]
