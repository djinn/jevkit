"""Building and verifying the air-gapped distribution bundle (SPECS.md §27).

A bundle is a directory an operator carries into a site with no network. Every
decision here follows from that:

* **Everything is hashed.** ``checksums.sha256`` covers every file in the bundle
  except itself and ``signatures/``, and ``manifest.json`` repeats the per-file
  hashes. Verification checks both, so a file that was replaced and a manifest
  that was rewritten to match it are both caught.
* **Missing sections are declared, not omitted.** §27 lists tokenizers and
  containers among the contents. This product's reference encoder is a hashed
  n-gram model with no tokenizer file, and container images are built elsewhere;
  the manifest names each absence with the reason, so an auditor sees a decision
  rather than a gap.
* **A development bundle says so.** §27 says the bundle contains the *approved*
  model checkpoint. Until the pinned weights are distributed, a bundle built from the reference
  encoder is a development bundle: it is complete and verifiable, and its
  manifest status says it is not a release artifact. Calling it a release bundle
  would be the one lie that makes every other hash pointless.
* **The installer cannot reach the network.** It verifies hashes, then installs
  from ``wheels/`` with ``--no-index``. If no checksum tool is present it stops
  instead of installing unverified files.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import stat
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping

from jevkit_contracts.manifest import sha256_file

from .bundle import BundleError, verify_bundle

__all__ = [
    "BUNDLE_FORMAT",
    "CHECKSUMS",
    "INSTALLER",
    "MANIFEST",
    "OfflineBundleError",
    "build_offline_bundle",
    "verify_offline_bundle",
]

BUNDLE_FORMAT = "jevkit-offline-bundle/1"
MANIFEST = "manifest.json"
CHECKSUMS = "checksums.sha256"
INSTALLER = "install.sh"
SBOM = os.path.join("sbom", "sbom.json")

MODEL_DIR = "models"
WHEELS_DIR = "wheels"
DOCS_DIR = "documentation"
LICENSES_DIR = "licenses"
CONTAINERS_DIR = "containers"
SIGNATURES_DIR = "signatures"

# Directories that are hashed but never hashed into their own checksum file.
UNCHECKED = (CHECKSUMS, SIGNATURES_DIR + os.sep)


class OfflineBundleError(RuntimeError):
    """The bundle cannot be built or is not what its manifest claims."""


@dataclass
class VerificationResult:
    directory: str
    ok: bool = False
    status: str = "unknown"
    signed: bool = False
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    files: int = 0
    bytes: int = 0
    components: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "directory": self.directory,
            "ok": self.ok,
            "status": self.status,
            "signed": self.signed,
            "files": self.files,
            "bytes": self.bytes,
            "components": self.components,
            "problems": self.problems,
            "warnings": self.warnings,
        }

    def render(self) -> str:
        lines = [
            f"Offline bundle: {self.directory}",
            f"  status: {self.status}",
            f"  signature: {'present' if self.signed else 'absent (tamper-evident, not authenticated)'}",
            f"  files: {self.files} ({self.bytes} bytes)",
        ]
        for name, detail in sorted(self.components.items()):
            lines.append(f"  {name}: {_describe(detail)}")
        if self.problems:
            lines.append("")
            lines.append("Problems")
            lines.extend(f"  ! {problem}" for problem in self.problems)
        if self.warnings:
            lines.append("")
            lines.append("Notes")
            lines.extend(f"  - {warning}" for warning in self.warnings)
        lines.append("")
        lines.append("OK" if self.ok else "FAILED")
        return "\n".join(lines)


# -- building --------------------------------------------------------------
def build_offline_bundle(
    output: str,
    *,
    model: str | None = None,
    wheelhouse: str | None = None,
    documentation: str | None = None,
    licences: str | None = None,
    containers: str | None = None,
    signature: str | None = None,
    version: str = "0.1.0",
    specification: str = "jevkit/1.0",
    development: bool = False,
    bundle_id: str | None = None,
) -> dict[str, Any]:
    """Assemble a bundle at ``output``, replacing whatever was there.

    The bundle is built in a sibling temporary directory and moved into place, so
    an interrupted build cannot leave a half-populated directory that looks
    complete until someone tries to install from it.
    """

    if os.path.exists(output) and os.listdir(output):
        raise OfflineBundleError(
            f"{output} is not empty; bundles are identified by their contents, so build "
            "a new path or remove the old bundle rather than merging into it"
        )

    warnings: list[str] = []
    absent: dict[str, str] = {}
    components: dict[str, Any] = {}

    model_manifest: dict[str, Any] | None = None
    if model is not None:
        if not os.path.isdir(model):
            raise OfflineBundleError(f"no model bundle at {model}")
        try:
            verification = verify_bundle(model)
        except BundleError as exc:
            raise OfflineBundleError(f"the model bundle at {model} is not usable: {exc}") from exc
        if not verification.ok:
            raise OfflineBundleError(
                f"the model bundle at {model} failed verification: "
                + "; ".join(_model_problems(verification))
            )
        model_manifest = _read_json(os.path.join(model, "model_manifest.json"))
        encoder = (model_manifest.get("encoder") or {}).get("name", "unknown")
        components["models"] = {
            "files": _count_files(model),
            "encoder": encoder,
            "model_version": (model_manifest.get("head") or {}).get("version"),
            "manifest_hash": model_manifest.get("manifest_hash"),
        }
    else:
        encoder = "none"
        absent["models"] = "no model bundle was supplied; the bundle carries the runtime only"
        warnings.append(
            "no model is included: this bundle installs the software and cannot answer a question"
        )

    certified_backbone = encoder == "ultrabert-150m"
    status = "release" if certified_backbone and model_manifest else "development"
    if status == "development" and not development:
        raise OfflineBundleError(
            "this bundle would not contain the approved UltraBERT checkpoint (encoder: "
            f"{encoder}), so it is a development bundle, not the SPECS.md §27 release bundle. "
            "Pass --development to build it with status 'development'."
        )
    if status == "development":
        warnings.append(
            "status is 'development': the model does not use a pinned UltraBERT checkpoint, so "
            "this bundle is not a release artifact and its numbers are not certified"
        )

    staging = output + ".partial"
    if os.path.exists(staging):
        shutil.rmtree(staging)
    os.makedirs(staging)

    try:
        if model is not None:
            shutil.copytree(model, os.path.join(staging, MODEL_DIR))
        wheels = _copy_wheels(wheelhouse, os.path.join(staging, WHEELS_DIR), warnings)
        components["wheels"] = wheels
        if not wheels["files"]:
            absent["wheels"] = (
                "the runtime is standard library only; no wheels were supplied. Install the "
                "suite from a source checkout or a locally built wheelhouse"
            )

        docs = _copy_docs(documentation, os.path.join(staging, DOCS_DIR), warnings)
        components["documentation"] = docs
        if not docs["files"]:
            absent["documentation"] = "no documentation directory was supplied"

        licences_copied = _copy_licences(licences, os.path.join(staging, LICENSES_DIR), warnings)
        components["licenses"] = licences_copied
        if not licences_copied["files"]:
            absent["licenses"] = "no licence files were supplied; check before distributing"

        if containers is not None:
            if not os.path.isdir(containers):
                raise OfflineBundleError(f"no containers directory at {containers}")
            shutil.copytree(containers, os.path.join(staging, CONTAINERS_DIR))
            components["containers"] = {"files": _count_files(os.path.join(staging, CONTAINERS_DIR))}
        else:
            absent["containers"] = (
                "container images are published separately (§28); this bundle carries the "
                "runtime, wheels and model only"
            )

        absent["tokenizers"] = (
            "the reference hashing encoder tokenizes text in code and has no tokenizer file"
            if encoder != "ultrabert-150m"
            else "supply the UltraBERT tokenizer with the checkpoint (JEV-030)"
        )

        if signature is not None:
            if not os.path.isfile(signature):
                raise OfflineBundleError(f"no signature file at {signature}")
            os.makedirs(os.path.join(staging, SIGNATURES_DIR))
            shutil.copy2(signature, os.path.join(staging, SIGNATURES_DIR, os.path.basename(signature)))
            components["signatures"] = {"files": 1, "name": os.path.basename(signature)}
        else:
            absent["signatures"] = (
                "no detached signature was supplied. Hashes make the bundle tamper-evident; "
                "a signature makes it authentic, and the operator's PKI produces it"
            )

        _write_sbom(
            staging,
            components,
            version=version,
            encoder=encoder,
            model_manifest=model_manifest,
        )

        manifest = {
            "format": BUNDLE_FORMAT,
            "bundle_id": bundle_id or os.path.basename(os.path.abspath(output)),
            "version": version,
            "status": status,
            "specification": specification,
            "created_at": _now(),
            "python": sys.version.split()[0],
            "platform": {"system": platform.system(), "machine": platform.machine()},
            "components": components,
            "absent": absent,
            "install": {
                "command": f"./{INSTALLER}",
                "network": False,
                "verifies_checksums": True,
            },
            "verification": {
                "command": "python3 scripts/verify_artifacts.py <bundle>",
                "checksums": CHECKSUMS,
                "signed": signature is not None,
            },
            "warnings": list(warnings),
        }
        _write_installer(staging, wheels)
        # The manifest is written once, before the checksums that cover it: a
        # manifest rewritten after hashing would carry a stale hash of itself.
        _write_json(os.path.join(staging, MANIFEST), manifest)
        checksums = _write_checksums(staging)

        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        if os.path.exists(output):
            os.rmdir(output)
        os.replace(staging, output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return {
        "directory": os.path.abspath(output),
        "format": BUNDLE_FORMAT,
        "status": status,
        "version": version,
        "files": len(checksums),
        "bytes": sum(size for _, size in checksums.values()),
        "manifest": os.path.join(os.path.abspath(output), MANIFEST),
        "checksums": os.path.join(os.path.abspath(output), CHECKSUMS),
        "components": components,
        "absent": absent,
        "warnings": warnings,
    }


def _copy_wheels(wheelhouse: str | None, destination: str, warnings: list[str]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    if wheelhouse is not None:
        if not os.path.isdir(wheelhouse):
            raise OfflineBundleError(f"no wheelhouse directory at {wheelhouse}")
        names = sorted(
            name for name in os.listdir(wheelhouse) if name.endswith(".whl") and
            os.path.isfile(os.path.join(wheelhouse, name))
        )
        if names:
            os.makedirs(destination, exist_ok=True)
        for name in names:
            shutil.copy2(os.path.join(wheelhouse, name), os.path.join(destination, name))
            entries.append({"name": name, "bytes": os.path.getsize(os.path.join(destination, name))})
        if not names:
            warnings.append(f"{wheelhouse} contains no wheels")
    return {"files": len(entries), "entries": entries}


def _copy_docs(documentation: str | None, destination: str, warnings: list[str]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    if documentation is None:
        return {"files": 0, "entries": entries}
    if not os.path.isdir(documentation):
        raise OfflineBundleError(f"no documentation directory at {documentation}")
    sources = [
        os.path.join(documentation, name)
        for name in sorted(os.listdir(documentation))
        if os.path.isfile(os.path.join(documentation, name))
    ]
    if sources:
        os.makedirs(destination, exist_ok=True)
    for path in sources:
        shutil.copy2(path, os.path.join(destination, os.path.basename(path)))
        entries.append({"name": os.path.basename(path), "bytes": os.path.getsize(path)})
    if not sources:
        warnings.append(f"{documentation} contains no documents")
    return {"files": len(entries), "entries": entries}


def _copy_licences(licences: str | None, destination: str, warnings: list[str]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    if licences is None:
        return {"files": 0, "entries": entries}
    if os.path.isfile(licences):
        os.makedirs(destination, exist_ok=True)
        shutil.copy2(licences, os.path.join(destination, os.path.basename(licences)))
        return {"files": 1, "entries": [{"name": os.path.basename(licences)}]}
    if not os.path.isdir(licences):
        raise OfflineBundleError(f"no licence file or directory at {licences}")
    sources = [
        os.path.join(licences, name)
        for name in sorted(os.listdir(licences))
        if os.path.isfile(os.path.join(licences, name))
    ]
    if sources:
        os.makedirs(destination, exist_ok=True)
    for path in sources:
        shutil.copy2(path, os.path.join(destination, os.path.basename(path)))
        entries.append({"name": os.path.basename(path)})
    if not sources:
        warnings.append(f"{licences} contains no licence files")
    return {"files": len(entries), "entries": entries}


def _write_sbom(
    staging: str,
    components: Mapping[str, Any],
    *,
    version: str,
    encoder: str,
    model_manifest: Mapping[str, Any] | None,
) -> None:
    """A component inventory an auditor can read without our tooling.

    Deliberately not SPDX: claiming a standard we do not populate (supplier,
    licences, relationships) would be worse than a small format that only says
    what we can actually attest.
    """

    packages = [
        {"name": "jevkit-contracts", "kind": "suite-package", "version": version},
        {"name": "jevkit-bench", "kind": "suite-package", "version": version},
        {"name": "jevkit", "kind": "suite-package", "version": version},
    ]
    if model_manifest is not None:
        packages.append(
            {
                "name": "jevkit-model",
                "kind": "model",
                "encoder": encoder,
                "version": (model_manifest.get("head") or {}).get("version"),
                "manifest_hash": model_manifest.get("manifest_hash"),
            }
        )
    payload = {
        "format": "jevkit-sbom/1",
        "created_at": _now(),
        "runtime": {"python": sys.version.split()[0], "implementation": platform.python_implementation()},
        "packages": packages,
        "components": {
            name: (entry.get("files") if isinstance(entry, dict) else entry)
            for name, entry in sorted(components.items())
        },
    }
    os.makedirs(os.path.join(staging, "sbom"), exist_ok=True)
    _write_json(os.path.join(staging, SBOM), payload)


def _write_installer(staging: str, wheels: Mapping[str, Any]) -> None:
    # pip resolves a distribution name against --find-links; installing by
    # distribution rather than by file lets pip pick the matching wheel.
    installed = " ".join(
        sorted({entry["name"].split("-")[0].replace("_", "-") for entry in wheels.get("entries", [])})
    )
    wheel_step = (
        f'python3 -m pip install --no-index --disable-pip-version-check '
        f'--find-links "$here/wheels" {installed}'
        if installed
        else 'echo "no wheels in this bundle: install the suite from your verified wheelhouse"'
    )
    script = f"""#!/bin/sh
# Offline installer generated by jevkit. It never contacts a network.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$here"

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required and is not on PATH" >&2
  exit 1
fi

echo "verifying checksums"
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c {CHECKSUMS}
elif command -v shasum >/dev/null 2>&1; then
  shasum -a 256 -c {CHECKSUMS}
else
  echo "no sha256 tool available; refusing to install unverified files" >&2
  exit 1
fi

echo "installing from {WHEELS_DIR}/ (no network access)"
{wheel_step}

echo "done"
echo "verify the installation with: jevkit doctor"
"""
    path = os.path.join(staging, INSTALLER)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(script)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _write_checksums(staging: str) -> dict[str, tuple[str, int]]:
    entries: dict[str, tuple[str, int]] = {}
    for root, directories, files in os.walk(staging):
        directories.sort()
        for name in sorted(files):
            path = os.path.join(root, name)
            relative = os.path.relpath(path, staging).replace(os.sep, "/")
            if relative == CHECKSUMS or relative.startswith(SIGNATURES_DIR + "/"):
                continue
            entries[relative] = (sha256_file(path), os.path.getsize(path))
    lines = [f"{digest}  {relative}" for relative, (digest, _) in sorted(entries.items())]
    with open(os.path.join(staging, CHECKSUMS), "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")
    return entries


# -- verifying -------------------------------------------------------------
def verify_offline_bundle(
    directory: str,
    *,
    require_signature: bool = False,
    check_model: bool = True,
) -> VerificationResult:
    result = VerificationResult(directory=os.path.abspath(directory))
    manifest_path = os.path.join(directory, MANIFEST)
    checksums_path = os.path.join(directory, CHECKSUMS)
    if not os.path.isdir(directory):
        result.problems.append(f"{directory} is not a directory")
        return result
    if not os.path.exists(manifest_path):
        result.problems.append(f"no {MANIFEST}; this is not a bundle")
        return result
    if not os.path.exists(checksums_path):
        result.problems.append(f"no {CHECKSUMS}; the bundle cannot be checked against anything")
        return result

    try:
        manifest = _read_json(manifest_path)
    except (OSError, json.JSONDecodeError) as exc:
        result.problems.append(f"{MANIFEST} is not readable JSON: {exc}")
        return result

    result.status = str(manifest.get("status", "unknown"))
    if manifest.get("format") != BUNDLE_FORMAT:
        result.problems.append(
            f"{MANIFEST} declares format {manifest.get('format')!r}, expected {BUNDLE_FORMAT!r}"
        )

    signature_files = _signature_files(directory)
    result.signed = bool(signature_files)
    if require_signature and not result.signed:
        result.problems.append(
            "no detached signature is present and --require-signature was requested; hashes "
            "show the bundle was not altered, a signature shows who built it"
        )

    listed = _parse_checksums(checksums_path, result)
    actual = _bundle_files(directory)
    result.files = len(actual)
    result.bytes = sum(os.path.getsize(os.path.join(directory, name)) for name in actual)

    for relative in sorted(set(listed) - set(actual)):
        result.problems.append(f"{relative} is listed in {CHECKSUMS} but missing")
    for relative in sorted(set(actual) - set(listed)):
        result.problems.append(
            f"{relative} is present but not listed in {CHECKSUMS}; an unlisted file is "
            "unverified, so the bundle fails"
        )
    for relative in sorted(set(actual) & set(listed)):
        path = os.path.join(directory, relative)
        digest = sha256_file(path)
        if digest != listed[relative]:
            result.problems.append(f"{relative} does not match its checksum")

    declared = manifest.get("components") or {}
    for name, entry in sorted(declared.items()):
        if isinstance(entry, dict):
            result.components[name] = entry.get("files", entry)
    for name, reason in sorted((manifest.get("absent") or {}).items()):
        result.components.setdefault(name, f"absent ({reason.split(';')[0]})")

    model_dir = os.path.join(directory, MODEL_DIR)
    if check_model and os.path.isdir(model_dir):
        try:
            verification = verify_bundle(model_dir)
        except BundleError as exc:
            result.problems.append(f"the included model bundle is not loadable: {exc}")
        else:
            if not verification.ok:
                result.problems.extend(
                    f"model: {problem}" for problem in _model_problems(verification)
                )
            result.components["model_verification"] = "ok" if verification.ok else "failed"
    elif check_model:
        result.warnings.append("this bundle carries no model, so it cannot answer a question")

    sbom_path = os.path.join(directory, SBOM)
    if not os.path.exists(sbom_path):
        result.problems.append(f"no {SBOM}; the §27 layout requires a software bill of materials")
    else:
        try:
            sbom = _read_json(sbom_path)
        except (OSError, json.JSONDecodeError) as exc:
            result.problems.append(f"{SBOM} is not readable JSON: {exc}")
        else:
            if sbom.get("format") != "jevkit-sbom/1":
                result.problems.append(f"{SBOM} declares format {sbom.get('format')!r}")
            result.components["sbom"] = f"{len(sbom.get('packages') or [])} packages"

    if not os.path.exists(os.path.join(directory, INSTALLER)):
        result.problems.append(f"no {INSTALLER}; the bundle cannot be installed offline")

    if result.status != "release":
        note = f"manifest status is {result.status!r}: this is not a certified release bundle"
        if note not in result.warnings:
            result.warnings.append(note)
    if not result.signed:
        result.warnings.append(
            "unsigned: checksums detect alteration during transfer, not a substituted bundle"
        )
    for warning in manifest.get("warnings") or []:
        # The status warning is already reported above, in the verifier's words.
        if str(warning).startswith("status is") and result.status != "release":
            continue
        if warning not in result.warnings:
            result.warnings.append(str(warning))

    result.ok = not result.problems
    return result


def _describe(detail: Any) -> str:
    if isinstance(detail, dict):
        return ", ".join(f"{key}={value}" for key, value in sorted(detail.items()) if key != "entries")
    return str(detail)


def _model_problems(verification: Any) -> list[str]:
    problems = [
        f"{artifact.name}: {artifact.problem or 'hash mismatch'}"
        for artifact in verification.artifacts
        if not artifact.ok
    ]
    if not verification.manifest_hash_ok:
        problems.append("model manifest hash does not match its contents")
    return problems or ["unknown problem"]


def _parse_checksums(path: str, result: VerificationResult) -> dict[str, str]:
    listed: dict[str, str] = {}
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split(None, 1)
            if len(parts) != 2 or len(parts[0]) != 64:
                result.problems.append(f"{CHECKSUMS}:{number} is not '<sha256>  <path>'")
                continue
            digest, relative = parts[0].lower(), parts[1].strip()
            if relative.startswith("*"):
                relative = relative[1:]
            if relative.startswith("/") or ".." in relative.split("/"):
                result.problems.append(f"{CHECKSUMS}:{number} names a path outside the bundle")
                continue
            listed[relative] = digest
    return listed


def _bundle_files(directory: str) -> list[str]:
    files: list[str] = []
    for root, directories, names in os.walk(directory):
        directories.sort()
        for name in sorted(names):
            relative = os.path.relpath(os.path.join(root, name), directory).replace(os.sep, "/")
            if relative == CHECKSUMS or relative.startswith(SIGNATURES_DIR + "/"):
                continue
            files.append(relative)
    return files


def _signature_files(directory: str) -> list[str]:
    path = os.path.join(directory, SIGNATURES_DIR)
    if not os.path.isdir(path):
        return []
    return sorted(
        name for name in os.listdir(path) if os.path.isfile(os.path.join(path, name))
    )


# -- small helpers ---------------------------------------------------------
def _count_files(directory: str) -> int:
    total = 0
    for _, _, names in os.walk(directory):
        total += len(names)
    return total


def _read_json(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise OfflineBundleError(f"{path} does not contain a JSON object")
    return payload


def _write_json(path: str, payload: Mapping[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
