"""Hardware and readiness diagnostics (SPECS.md §20.1).

``jevkit doctor`` answers one question: can this machine run the thing the customer
is about to ask for? It reports what it can measure, says "unknown" for what it
cannot, and never upgrades an unknown into a comfortable default.

Two deliberate gaps, both visible in the output:

* accelerator probing imports torch only when torch is installed, so the report
  distinguishes "no GPU present" from "nobody installed a runtime that could use
  one". A CPU-only laptop is a supported configuration, not a failure.
* ``estimated memory`` stays "pending workload analysis". A plausible-sounding
  GB figure that was not measured is worse than an empty field, and the real
  number arrives from ``jevkit train`` (peak RSS) rather than from a guess here.
"""

from __future__ import annotations

import os
import platform
import shutil
import sys
from dataclasses import dataclass, field
from typing import Any

from ..backbone import backbone_inventory, verification_status

__all__ = ["Diagnostics", "collect_diagnostics"]

MINIMUM_PYTHON = (3, 11)
MINIMUM_RAM_GB = 8.0
MINIMUM_FREE_DISK_GB = 2.0


@dataclass(frozen=True, slots=True)
class Diagnostics:
    platform: str
    machine: str
    python_version: str
    ram_gb: float | None
    accelerator: str
    accelerator_detail: str
    offline_dependencies: str
    training_profile: str
    recommended_precision: str
    estimated_memory: str
    storage_free_gb: float | None
    storage_path: str
    backbones: tuple[dict[str, Any], ...]
    checkpoint_status: dict[str, Any]
    model_artifacts: str
    status: str
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "machine": self.machine,
            "python_version": self.python_version,
            "python_supported": sys.version_info[:2] >= MINIMUM_PYTHON,
            "ram_gb": self.ram_gb,
            "accelerator": self.accelerator,
            "accelerator_detail": self.accelerator_detail,
            "offline_dependencies": self.offline_dependencies,
            "training_profile": self.training_profile,
            "recommended_precision": self.recommended_precision,
            "estimated_memory": self.estimated_memory,
            "storage_free_gb": self.storage_free_gb,
            "storage_path": self.storage_path,
            "backbones": [dict(item) for item in self.backbones],
            "checkpoints": dict(self.checkpoint_status),
            "model_artifacts": self.model_artifacts,
            "status": self.status,
            "notes": list(self.notes),
        }


def collect_diagnostics(
    *, root: str | None = None, profile: str = "quickstart", reference_ram_gb: int = 16
) -> Diagnostics:
    notes: list[str] = []

    ram_gb = _total_ram_gb()
    accelerator, detail = _accelerator()
    precision = "FP16 (mixed precision)" if accelerator.startswith("CUDA") else "FP32"
    if accelerator == "CPU":
        detail = detail or "no GPU runtime installed; CPU inference and training are supported"

    storage_path = os.path.abspath(root or os.getcwd())
    try:
        free_gb = round(shutil.disk_usage(storage_path).free / 1e9, 1)
    except OSError:
        free_gb = None
        notes.append(f"could not measure free space at {storage_path}")

    blockers = 0
    if sys.version_info[:2] < MINIMUM_PYTHON:
        blockers += 1
        notes.append(
            f"Python {sys.version_info.major}.{sys.version_info.minor} is below the "
            f"required {MINIMUM_PYTHON[0]}.{MINIMUM_PYTHON[1]}"
        )
    if ram_gb is not None and ram_gb < MINIMUM_RAM_GB:
        blockers += 1
        notes.append(f"{ram_gb:.1f} GB RAM is below the {MINIMUM_RAM_GB:.0f} GB floor")
    if free_gb is not None and free_gb < MINIMUM_FREE_DISK_GB:
        blockers += 1
        notes.append(f"{free_gb:.1f} GB free is below the {MINIMUM_FREE_DISK_GB:.0f} GB floor")

    status = "NOT_READY" if blockers else "READY"
    if not blockers and ram_gb is not None and ram_gb < reference_ram_gb:
        status = "READY_WITH_NOTES"
        notes.append(
            f"{ram_gb:.1f} GB RAM is below the {reference_ram_gb} GB reference profile; "
            "smaller workloads only"
        )
    if not blockers and accelerator == "CPU":
        notes.append(
            "no accelerator: the CPU P95 latency target (<=200 ms) is the one this machine "
            "must meet, and it is the harder target"
        )

    checkpoint_status = dict(verification_status())
    if not checkpoint_status.get("pinned"):
        notes.append(f"ultrabert-150m checkpoint pin: {checkpoint_status.get('detail')}")

    return Diagnostics(
        platform=platform.system(),
        machine=platform.machine(),
        python_version=platform.python_version(),
        ram_gb=ram_gb,
        accelerator=accelerator,
        accelerator_detail=detail,
        offline_dependencies=_offline_dependencies(),
        training_profile=profile,
        recommended_precision=precision,
        estimated_memory="Pending workload analysis (jevkit train reports measured peak RSS)",
        storage_free_gb=free_gb,
        storage_path=storage_path,
        backbones=tuple(backbone_inventory()),
        checkpoint_status=checkpoint_status,
        model_artifacts=_model_artifacts(root),
        status=status,
        notes=tuple(notes),
    )


def _total_ram_gb() -> float | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return round(pages * page_size / 1e9, 1)
    except (AttributeError, ValueError, OSError):
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1e6, 1)
    except (OSError, ValueError, IndexError):
        pass
    return None


def _accelerator() -> tuple[str, str]:
    """Report the accelerator, without importing torch unless it is installed."""

    import importlib.util

    if importlib.util.find_spec("torch") is None:
        return "CPU", "torch is not installed"
    try:
        import torch  # noqa: PLC0415 - optional, imported only when present
    except Exception as exc:  # pragma: no cover - broken installs only
        return "CPU", f"torch is installed but failed to import: {exc}"
    try:
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0) if torch.cuda.device_count() else "CUDA device"
            hip = getattr(torch.version, "hip", None)
            backend = "ROCm" if hip else "CUDA"
            return f"{backend} ({name})", f"torch {torch.__version__}"
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        if mps is not None and mps.is_available():
            return "Apple MPS", f"torch {torch.__version__}"
        return "CPU", f"torch {torch.__version__} present, no usable device"
    except Exception as exc:  # pragma: no cover - driver-level failures only
        return "CPU", f"accelerator probe failed: {exc}"


def _offline_dependencies() -> str:
    """Whether the runtime can import with nothing installed.

    The Kit core has no third-party imports, so this is a property of the code
    rather than of the machine - but it is worth proving rather than asserting.
    """

    missing: list[str] = []
    for module in ("jevkit_contracts", "jevkit.backbone.reference", "jevkit.inference.engine"):
        try:
            __import__(module)
        except Exception:  # pragma: no cover - only on a broken install
            missing.append(module)
    if missing:
        return f"BROKEN ({', '.join(missing)} did not import)"
    return "Available (no third-party runtime dependencies)"


def _model_artifacts(root: str | None) -> str:
    if not root:
        return "No project selected"
    candidate = os.path.join(root, "model")
    if not os.path.isdir(candidate):
        return "None (no exported model in this project)"
    from ..export.bundle import BundleIntegrityError, verify_bundle

    try:
        report = verify_bundle(candidate)
    except BundleIntegrityError as exc:
        return f"INVALID ({exc})"
    return f"Verified ({report.model_version})"


def render(diagnostics: Diagnostics) -> str:
    """The §20.1 report, in the order the spec prints it."""

    ram = f"{diagnostics.ram_gb:.1f} GB" if diagnostics.ram_gb is not None else "unknown"
    storage = (
        f"{diagnostics.storage_free_gb:.1f} GB free at {diagnostics.storage_path}"
        if diagnostics.storage_free_gb is not None
        else "unknown"
    )
    lines = [
        "Jevkit Hardware Diagnostics",
        "",
        f"Platform: {diagnostics.platform} {diagnostics.machine}",
        f"Python: {diagnostics.python_version}",
        f"RAM: {ram}",
        f"Accelerator: {diagnostics.accelerator}",
        f"Accelerator detail: {diagnostics.accelerator_detail}",
        f"Offline dependencies: {diagnostics.offline_dependencies}",
        f"Training profile: {diagnostics.training_profile.capitalize()}",
        f"Recommended precision: {diagnostics.recommended_precision}",
        f"Estimated memory: {diagnostics.estimated_memory}",
        f"Storage: {storage}",
        f"Model artifacts: {diagnostics.model_artifacts}",
        "",
        "Backbones:",
    ]
    for item in diagnostics.backbones:
        state = "available" if item["available"] else "not available"
        certified = "certified" if item.get("certified") else "not certified"
        lines.append(f"  {item['name']}: {state}, {certified} - {item['note']}")
    lines.append("")
    lines.append(f"Status: {diagnostics.status}")
    if diagnostics.notes:
        lines.append("")
        lines.append("Notes:")
        lines.extend(f"  - {note}" for note in diagnostics.notes)
    return "\n".join(lines)
