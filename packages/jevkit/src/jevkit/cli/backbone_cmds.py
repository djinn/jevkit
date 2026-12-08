"""``jevkit backbone`` - the checkpoint gate, visible from the outside (JEV-030).

The gate itself lives in :mod:`jevkit.backbone.verification`: a backbone loads
only when a pin exists *and* the bytes on disk match it. That gate is worth very
little if the only way to inspect it is to read the source, so this module gives
an operator two commands:

``jevkit backbone status``
    what is pinned, what the pin claims, and what is still unverified.

``jevkit backbone verify --checkpoint-dir DIR``
    hash every file the loader would read and say whether this directory is the
    pinned artefact. Exit code 1 when it is not, so it can gate a download job.

Both print the same dictionary in ``--json``, so the text and the machine output
cannot drift apart. Nothing here downloads anything: the command verifies a
directory the operator already has, because a verifier that fetches its own
evidence is verifying the network rather than the artefact.
"""

from __future__ import annotations

from typing import Any

from ..backbone.verification import (
    PINNED_CHECKPOINTS,
    CheckpointNotAvailable,
    verify_checkpoint_directory,
)

__all__ = [
    "BackboneCommandError",
    "render_status",
    "render_verification",
    "run_verify",
    "status_report",
]


class BackboneCommandError(RuntimeError):
    """The command cannot answer; the message says what is missing."""


def _short(digest: str) -> str:
    return digest[:12]


def status_report() -> dict[str, Any]:
    """Every pin, and the honesty column: what it does not prove."""

    pins = [PINNED_CHECKPOINTS[name].to_dict() for name in sorted(PINNED_CHECKPOINTS)]
    return {
        "pinned": [pin["backbone"] for pin in pins],
        "pins": pins,
        # Not "unverified" as a threat: the reference encoder is the development
        # stand-in and must never be reported as an UltraBERT measurement.
        "reference_encoder": "reference-hashing (development and CI only)",
        "unverified": [
            "MPS inference and training (JEV-030 030.7)",
            "CUDA and ROCm inference and training (JEV-030 030.8)",
            "a fine-tuned comparison on a frozen evaluation suite (JEV-038): Qwen3 has a "
            "zero-shot number, UltraBERT none",
        ],
        "notes": (
            "A pin records an artefact and its digests. It does not record a benchmark "
            "result, and this build has not measured one."
        ),
    }


def render_status(report: dict[str, Any]) -> str:
    lines: list[str] = []
    if not report["pins"]:
        lines.append("no checkpoint is pinned; only the reference encoder can be loaded")
    for pin in report["pins"]:
        lines.append(
            f"{pin['backbone']}: {pin['repository']}@{_short(str(pin['revision']))} "
            f"({pin['license']}, {int(pin['parameter_count']):,} parameters, "
            f"{int(pin['context_tokens']):,} context tokens)"
        )
        lines.append(f"  pinned {pin['verification_date']} by {pin['verified_by']}")
        for artifact in pin["artifacts"]:
            lines.append(
                f"  {artifact['name']:<22} {_short(str(artifact['sha256']))} "
                f"{int(artifact['bytes']):>12,} bytes"
            )
        if pin.get("notes"):
            lines.append(f"  note: {pin['notes']}")
    lines.append("")
    lines.append(f"reference encoder: {report['reference_encoder']}")
    for item in report["unverified"]:
        lines.append(f"unverified: {item}")
    lines.append(report["notes"])
    return "\n".join(lines)


def run_verify(directory: str, *, backbone: str = "qwen3-embedding-0.6b") -> dict[str, Any]:
    """Verify ``directory`` against the pin and return the report."""

    try:
        return verify_checkpoint_directory(directory, backbone=backbone).to_dict()
    except CheckpointNotAvailable as exc:
        raise BackboneCommandError(str(exc)) from exc


def render_verification(report: dict[str, Any]) -> str:
    pin = report["pin"]
    lines = [
        f"{report['backbone']}: {pin['repository']}@{_short(str(pin['revision']))}",
        f"directory: {report['directory']}",
    ]
    for artifact in report["artifacts"]:
        expected = _short(str(artifact["expected_sha256"]))
        if artifact["actual_sha256"] is None:
            lines.append(f"  {artifact['name']:<22} missing        expected {expected}")
        elif artifact["ok"]:
            lines.append(
                f"  {artifact['name']:<22} ok             {expected} "
                f"{int(artifact['bytes']):,} bytes"
            )
        else:
            lines.append(
                f"  {artifact['name']:<22} MISMATCH       expected {expected}, "
                f"got {_short(str(artifact['actual_sha256']))}"
            )
    if report["ok"]:
        lines.append("verdict: this directory is the pinned artefact")
    else:
        problems = len(report["missing"]) + len(report["mismatched"])
        lines.append(
            f"verdict: this directory is not the pinned artefact "
            f"({problems} of {len(report['artifacts'])} files differ); do not load it"
        )
    return "\n".join(lines)
