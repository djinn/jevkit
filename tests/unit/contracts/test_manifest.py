from __future__ import annotations

import pytest

from jevkit_contracts import DatasetManifest, SchemaError, SplitManifest, sha256_file

HASH_A = "a" * 64
HASH_B = "b" * 64


def _manifest(**overrides: object) -> DatasetManifest:
    payload: dict[str, object] = {
        "dataset_id": "banking77",
        "version": "1.0.0",
        "revision": "abc123def456",
        "source": "https://huggingface.co/datasets/PolyAI/banking77",
        "license": "CC-BY-4.0",
        "licence_reviewed": True,
        "task": "single_label_intent",
        "priority": "P0",
        "splits": {
            "train": SplitManifest(name="train", count=8000, sha256=HASH_A),
            "test": SplitManifest(name="test", count=1000, sha256=HASH_B, knowledge_eligible=False),
        },
    }
    payload.update(overrides)
    return DatasetManifest(**payload)  # type: ignore[arg-type]


def test_manifest_round_trip_preserves_hash() -> None:
    manifest = _manifest()
    payload = manifest.to_dict()
    assert payload["manifest_hash"] == manifest.digest
    restored = DatasetManifest.from_dict(payload)
    assert restored.digest == manifest.digest


def test_digest_is_stable_and_content_sensitive() -> None:
    assert _manifest().digest == _manifest().digest
    changed = _manifest(version="1.0.1")
    assert changed.digest != _manifest().digest


def test_test_split_cannot_be_knowledge_eligible() -> None:
    with pytest.raises(SchemaError) as excinfo:
        SplitManifest(name="test", count=10, sha256=HASH_A, knowledge_eligible=True)
    assert excinfo.value.issues[0].field == "knowledge_eligible"


def test_require_knowledge_eligible_blocks_test_split() -> None:
    manifest = _manifest()
    assert manifest.require_knowledge_eligible("train").name == "train"
    with pytest.raises(ValueError, match="must not contribute compiled knowledge"):
        manifest.require_knowledge_eligible("test")


def test_knowledge_split_names_are_sorted() -> None:
    manifest = _manifest(
        splits={
            "test": SplitManifest(name="test", count=1, sha256=HASH_B, knowledge_eligible=False),
            "train": SplitManifest(name="train", count=1, sha256=HASH_A),
            "hidden": SplitManifest(name="hidden", count=1, sha256=HASH_B, knowledge_eligible=False),
        }
    )
    assert manifest.knowledge_split_names() == ("train",)


def test_total_examples_counts_every_split() -> None:
    assert _manifest().total_examples == 9000


def test_bad_hash_rejected() -> None:
    with pytest.raises(SchemaError):
        SplitManifest(name="train", count=1, sha256="not-a-hash")


def test_split_key_must_match_name() -> None:
    with pytest.raises(SchemaError) as excinfo:
        _manifest(splits={"train": SplitManifest(name="validation", count=1, sha256=HASH_A)})
    assert "does not match split name" in str(excinfo.value)


def test_unknown_field_rejected() -> None:
    payload = _manifest().to_dict()
    payload["download_url"] = "https://example.invalid"
    with pytest.raises(SchemaError):
        DatasetManifest.from_dict(payload)


def test_sha256_file(tmp_path) -> None:
    target = tmp_path / "split.jsonl"
    target.write_text('{"id": "1"}\n', encoding="utf-8")
    digest = sha256_file(str(target))
    assert len(digest) == 64
    assert digest == sha256_file(str(target))
