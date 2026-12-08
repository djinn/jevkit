"""Model bundles: export, verification and loading.

A bundle is a directory an operator can carry into an air-gapped site:

```
dist/
├── model_manifest.json     # hashes of everything below, model version, schema
├── head.json               # decision head weights
├── calibration.json        # temperature + abstention threshold
├── decision_schema.json    # response contract version and known labels
├── audit_report.json       # training evidence (optional)
└── knowledge/              # compiled knowledge artefact (optional)
```

The manifest is written last and covers every other file. Loading verifies the
hashes, so a truncated copy, a half-finished export or a hand-edited weight file
fails at load time instead of producing confidently wrong decisions at 3am.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from jevkit_contracts import SCHEMA_VERSION
from jevkit_contracts.manifest import sha256_file

from ..backbone.base import Encoder
from ..backbone.reference import ReferenceEncoder, ReferenceEncoderConfig
from ..calibration.calibrator import Calibration
from ..decision_head.model import DecisionHead

MODEL_MANIFEST = "model_manifest.json"
HEAD_ARTEFACT = "head.json"
ENCODER_ARTEFACT = "encoder.json"
CALIBRATION_ARTEFACT = "calibration.json"
SCHEMA_ARTEFACT = "decision_schema.json"
AUDIT_ARTEFACT = "audit_report.json"
QUANTIZATION_ARTEFACT = "quantization.json"
KNOWLEDGE_DIR = "knowledge"
BUNDLE_SCHEMA_VERSION = 1
QUANTIZED_SUFFIX = "-int8"


class BundleError(RuntimeError):
    """Raised when a bundle cannot be written or loaded."""


class BundleIntegrityError(BundleError):
    """Raised when a bundle's contents do not match its manifest."""


@dataclass(frozen=True, slots=True)
class BundleContents:
    directory: str
    head: DecisionHead
    calibration: Calibration
    manifest: dict[str, Any]

    @property
    def model_version(self) -> str:
        return str(self.manifest.get("model_version", "jevkit-unknown"))

    @property
    def knowledge_version(self) -> int | None:
        knowledge = self.manifest.get("knowledge") or {}
        value = knowledge.get("version")
        return int(value) if isinstance(value, int) else None

    @property
    def known_labels(self) -> tuple[str, ...]:
        """The labels this bundle was trained on, in the order it recorded them."""

        return read_known_labels(self.directory)

    @property
    def release_date(self) -> str:
        """The export date as ``YYYY-MM-DD``, or ``""`` when the manifest has none.

        The SystemOne model list wants a date, and an empty string is a better
        answer than today's date: a model's release date does not change because
        the process restarted.
        """

        created = str(self.manifest.get("created_at", ""))
        head = created[:10]
        if len(head) == 10 and head[4] == "-" and head[7] == "-":
            return head
        return ""

    def audit_report(self) -> dict[str, Any] | None:
        path = os.path.join(self.directory, AUDIT_ARTEFACT)
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)


@dataclass(frozen=True, slots=True)
class ArtifactStatus:
    name: str
    expected_sha256: str
    actual_sha256: str | None
    ok: bool
    problem: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "expected_sha256": self.expected_sha256,
            "actual_sha256": self.actual_sha256,
            "ok": self.ok,
            "problem": self.problem,
        }


@dataclass(frozen=True, slots=True)
class VerificationReport:
    directory: str
    ok: bool
    model_version: str
    artifacts: tuple[ArtifactStatus, ...]
    manifest_hash_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "directory": self.directory,
            "ok": self.ok,
            "model_version": self.model_version,
            "manifest_hash_ok": self.manifest_hash_ok,
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
        }


def read_known_labels(directory: str) -> tuple[str, ...]:
    """The labels a bundle says it was trained on.

    One reader for this list, because the shadow comparison, the quantisation
    agreement check and the SystemOne surface all have to agree about which
    labels exist, and three copies of ``json.load`` are three chances for them
    not to. An absent file returns ``()``: "no bundle here" and "a bundle that
    records no labels" are the same answer to this question - there are no
    labels - and the callers that need to tell those apart check for the file.
    """

    path = os.path.join(directory, SCHEMA_ARTEFACT)
    if not os.path.exists(path):
        return ()
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    return tuple(str(label) for label in payload.get("known_labels") or ())


def make_model_version(*, prefix: str = "jevkit", when: datetime | None = None) -> str:
    stamp = (when or datetime.now(timezone.utc)).strftime("%Y%m%d%H%M%S")
    return f"{prefix}-1.0-{stamp}"


def write_bundle(
    directory: str,
    *,
    head: DecisionHead,
    calibration: Calibration,
    model_version: str | None = None,
    known_labels: tuple[str, ...] | None = None,
    encoder: Encoder | None = None,
    audit_report: dict[str, Any] | None = None,
    knowledge_directory: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a bundle and return its manifest."""

    os.makedirs(directory, exist_ok=True)
    created_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    version = model_version or make_model_version()

    head.save(os.path.join(directory, HEAD_ARTEFACT))
    _write_json(os.path.join(directory, CALIBRATION_ARTEFACT), calibration.to_dict())
    _write_json(
        os.path.join(directory, SCHEMA_ARTEFACT),
        {
            "schema_version": SCHEMA_VERSION,
            "known_labels": list(known_labels or ()),
            "calibration_fitted": calibration.fitted,
            "abstention_enabled": calibration.abstention_threshold > 0.0,
        },
    )
    if encoder is not None:
        _write_json(os.path.join(directory, ENCODER_ARTEFACT), _encoder_payload(encoder))
    if audit_report is not None:
        _write_json(os.path.join(directory, AUDIT_ARTEFACT), audit_report)

    knowledge_meta: dict[str, Any] | None = None
    if knowledge_directory is not None:
        target = os.path.join(directory, KNOWLEDGE_DIR)
        if os.path.isdir(target):
            shutil.rmtree(target)
        shutil.copytree(knowledge_directory, target)
        knowledge_meta = {
            "path": KNOWLEDGE_DIR,
            "version": _read_json(os.path.join(target, "manifest.json")).get("version"),
            "sha256": _directory_digest(target),
        }

    artifacts: dict[str, Any] = {}
    for name in (
        HEAD_ARTEFACT,
        ENCODER_ARTEFACT,
        CALIBRATION_ARTEFACT,
        SCHEMA_ARTEFACT,
        AUDIT_ARTEFACT,
    ):
        path = os.path.join(directory, name)
        if os.path.exists(path):
            artifacts[name] = {"sha256": sha256_file(path), "bytes": os.path.getsize(path)}

    manifest: dict[str, Any] = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "model_version": version,
        "created_at": created_at,
        "response_schema_version": SCHEMA_VERSION,
        "encoder": {
            "name": head.encoder_name,
            "version": head.encoder_version,
            "dim": head.feature_space.config.text_dim,
            "truncated": head.encoder_name != "ultrabert-150m",
            "state_artefact": ENCODER_ARTEFACT if encoder is not None else None,
        },
        "head": {
            "mode": head.mode,
            "parameters": head.n_parameters,
            "trained_examples": head.trained_examples,
            "version": head.version,
        },
        "calibration": calibration.to_dict(),
        "artifacts": dict(sorted(artifacts.items())),
        "knowledge": knowledge_meta,
        "metadata": dict(extra_metadata or {}),
    }
    manifest["manifest_hash"] = _manifest_digest(manifest)
    # the manifest goes last: a partial export has no manifest and fails to load
    _write_json(os.path.join(directory, MODEL_MANIFEST), manifest)
    return manifest



def quantize_bundle(directory: str, *, scheme: str = "int8-symmetric") -> dict[str, Any]:
    """Re-encode a written bundle's head at int8 and return the quantisation report.

    Done as a second pass over a bundle that already verifies, rather than as an
    option inside :func:`write_bundle`, because it must be possible to say that
    the full-precision bundle was sound *before* the lossy step: the digests are
    checked first, then rewritten with the quantised head.

    The model version gains a suffix. Two artefacts of the same weights at
    different precisions are not the same artefact, and a leaderboard row that
    cannot say which one it measured is a row that cannot be compared.
    """

    from .quantize import QuantizationReport, dequantize_weights, quantize_weights

    manifest_path = os.path.join(directory, MODEL_MANIFEST)
    if not os.path.exists(manifest_path):
        raise BundleError(f"no {MODEL_MANIFEST} in {directory!r}")
    report = verify_bundle(directory)
    if not report.ok:
        raise BundleIntegrityError(
            "refusing to quantise a bundle that does not verify: "
            + "; ".join(
                f"{item.name}: {item.problem or 'ok'}" for item in report.artifacts if not item.ok
            )
        )

    manifest = _read_json(manifest_path)
    if manifest.get("quantization"):
        raise BundleError(
            f"{directory!r} is already quantised; quantising twice compounds the error and "
            "hides it inside a smaller file"
        )

    head_path = os.path.join(directory, HEAD_ARTEFACT)
    if not os.path.exists(head_path):
        raise BundleError(f"{directory!r} has no {HEAD_ARTEFACT} to quantise")
    bytes_before = os.path.getsize(head_path)
    head = DecisionHead.load(head_path)
    codes, scale, stats = quantize_weights(head.weights, scheme=scheme)

    head.weights = dequantize_weights(codes, scale)
    head.quantization = {"scheme": scheme, "scale": scale, "zero_point": 0}
    head.save(head_path)
    bytes_after = os.path.getsize(head_path)

    quantization = QuantizationReport(
        scheme=scheme,
        scale=scale,
        zero_point=0,
        parameters=len(codes),
        max_abs_weight=stats["max_abs_weight"],
        max_abs_error=stats["max_abs_error"],
        mean_abs_error=stats["mean_abs_error"],
        bytes_before=bytes_before,
        bytes_after=bytes_after,
    )
    _write_json(os.path.join(directory, QUANTIZATION_ARTEFACT), quantization.to_dict())

    previous_version = str(manifest.get("model_version", "jevkit-unknown"))
    if not previous_version.endswith(QUANTIZED_SUFFIX):
        manifest["model_version"] = previous_version + QUANTIZED_SUFFIX
    manifest["quantization"] = {
        "format": quantization.to_dict()["format"],
        "scheme": scheme,
        "scale": scale,
        "artefact": QUANTIZATION_ARTEFACT,
        "size_ratio": quantization.ratio,
        "faster_inference": False,
    }
    artifacts = dict(manifest.get("artifacts") or {})
    for name in (HEAD_ARTEFACT, QUANTIZATION_ARTEFACT):
        path = os.path.join(directory, name)
        artifacts[name] = {"sha256": sha256_file(path), "bytes": os.path.getsize(path)}
    manifest["artifacts"] = dict(sorted(artifacts.items()))
    manifest["manifest_hash"] = _manifest_digest(manifest)
    _write_json(manifest_path, manifest)

    verified = verify_bundle(directory)
    if not verified.ok:  # pragma: no cover - only reachable on a disk error
        raise BundleIntegrityError("the quantised bundle does not verify")
    return quantization.to_dict() | {
        "model_version": manifest["model_version"],
        "previous_model_version": previous_version,
    }


def build_encoder(
    directory: str, manifest: dict[str, Any], *, checkpoint: str | None = None
) -> Encoder:
    """Rebuild the encoder a bundle was trained with.

    A fitted IDF table is part of the model: reloading a head against an encoder
    with default settings would score different numbers from the same text.
    """

    from ..backbone import BackboneNotAvailable, load_backbone

    encoder_meta = manifest.get("encoder") or {}
    name = str(encoder_meta.get("name", "unknown"))
    dim = int(encoder_meta.get("dim", 0)) or None

    state_path = os.path.join(directory, ENCODER_ARTEFACT)
    if name == "reference-hashing" and os.path.exists(state_path):
        payload = _read_json(state_path)
        config_payload = payload.get("config") or {}
        config = ReferenceEncoderConfig(
            dim=int(config_payload.get("dim", dim or 1 << 18)),
            ngram_max=int(config_payload.get("ngram_max", 2)),
            min_token_length=int(config_payload.get("min_token_length", 2)),
            truncate_tokens=int(config_payload.get("truncate_tokens", 256)),
            sublinear_tf=bool(config_payload.get("sublinear_tf", True)),
            include_length_feature=bool(config_payload.get("include_length_feature", True)),
        )
        idf = {int(index): float(value) for index, value in payload.get("idf", [])}
        return ReferenceEncoder(config=config, idf=idf)

    if name in ("ultrabert-150m", "qwen3-embedding-0.6b"):
        # A neural backbone is a separate download that this repository does not
        # ship, so the bundle records *which* checkpoint it was trained against
        # and the operator supplies the bytes. Refusing here is deliberate: a
        # bundle silently served by a different encoder would answer with scores
        # the head was never trained for.
        if checkpoint is None:
            raise BackboneNotAvailable(
                f"this bundle was trained on {name}; supply the verified checkpoint "
                "with --checkpoint so the backbone can be loaded and verified (JEV-030)"
            )
        return load_backbone(name, checkpoint_path=checkpoint, dim=dim)
    return load_backbone(name if name != "unknown" else "reference-hashing", dim=dim)


def load_bundle(directory: str, *, verify: bool = True) -> BundleContents:
    manifest_path = os.path.join(directory, MODEL_MANIFEST)
    if not os.path.exists(manifest_path):
        raise BundleError(
            f"{directory!r} is not a Jevkit model bundle: no {MODEL_MANIFEST}. "
            "Export one with `jevkit export --format bundle`."
        )
    manifest = _read_json(manifest_path)
    if verify:
        report = verify_bundle(directory)
        if not report.ok:
            problems = "; ".join(
                f"{artifact.name}: {artifact.problem}"
                for artifact in report.artifacts
                if not artifact.ok
            )
            raise BundleIntegrityError(
                f"bundle {directory!r} failed verification ({problems})"
            )
    head = DecisionHead.load(os.path.join(directory, HEAD_ARTEFACT))
    calibration = Calibration.from_dict(_read_json(os.path.join(directory, CALIBRATION_ARTEFACT)))
    return BundleContents(
        directory=directory, head=head, calibration=calibration, manifest=manifest
    )


def verify_bundle(directory: str) -> VerificationReport:
    manifest_path = os.path.join(directory, MODEL_MANIFEST)
    if not os.path.exists(manifest_path):
        raise BundleError(f"no {MODEL_MANIFEST} in {directory!r}")
    manifest = _read_json(manifest_path)

    statuses: list[ArtifactStatus] = []
    for name, entry in sorted((manifest.get("artifacts") or {}).items()):
        path = os.path.join(directory, name)
        expected = str(entry.get("sha256", ""))
        if not os.path.exists(path):
            statuses.append(ArtifactStatus(name, expected, None, False, "missing"))
            continue
        actual = sha256_file(path)
        statuses.append(
            ArtifactStatus(
                name, expected, actual, actual == expected,
                "" if actual == expected else "sha256 mismatch",
            )
        )

    manifest_hash_ok = _manifest_digest(manifest) == manifest.get("manifest_hash")
    return VerificationReport(
        directory=directory,
        ok=all(status.ok for status in statuses) and manifest_hash_ok and bool(statuses),
        model_version=str(manifest.get("model_version", "jevkit-unknown")),
        artifacts=tuple(statuses),
        manifest_hash_ok=manifest_hash_ok,
    )


def _encoder_payload(encoder: Encoder) -> dict[str, Any]:
    if not isinstance(encoder, ReferenceEncoder):
        description = encoder.describe()
        return {"kind": str(description.get("name", "unknown")), "describe": description}
    return {
        "kind": "reference-hashing",
        "config": {
            "dim": encoder.config.dim,
            "ngram_max": encoder.config.ngram_max,
            "min_token_length": encoder.config.min_token_length,
            "truncate_tokens": encoder.config.truncate_tokens,
            "sublinear_tf": encoder.config.sublinear_tf,
            "include_length_feature": encoder.config.include_length_feature,
        },
        "idf": [[index, value] for index, value in sorted(encoder.idf.items())],
    }


def _manifest_digest(manifest: dict[str, Any]) -> str:
    payload = {key: value for key, value in manifest.items() if key != "manifest_hash"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _directory_digest(directory: str) -> str:
    digest = hashlib.sha256()
    for root, _dirs, files in sorted(os.walk(directory)):
        for name in sorted(files):
            path = os.path.join(root, name)
            digest.update(os.path.relpath(path, directory).encode("utf-8"))
            with open(path, "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: str, payload: dict[str, Any]) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def _read_json(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise BundleError(f"{path!r} does not contain a JSON object")
    return payload


__all__ = [
    "AUDIT_ARTEFACT",
    "ENCODER_ARTEFACT",
    "build_encoder",
    "ArtifactStatus",
    "BUNDLE_SCHEMA_VERSION",
    "BundleContents",
    "BundleError",
    "BundleIntegrityError",
    "CALIBRATION_ARTEFACT",
    "HEAD_ARTEFACT",
    "MODEL_MANIFEST",
    "SCHEMA_ARTEFACT",
    "VerificationReport",
    "load_bundle",
    "make_model_version",
    "verify_bundle",
    "write_bundle",
]
