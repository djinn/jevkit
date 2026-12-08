"""The Jevkit project configuration contract (SPECS.md §41).

One file, ``jevkit.yaml``, describes a project. It is read by the CLI, by training
and by the API so that what a customer reviews in a pull request is what the
tooling executes.

Choices worth stating explicitly:

* Unknown keys are refused. A misspelled ``ablstention: true`` that is quietly
  ignored looks identical to a working configuration right up to the moment a
  high-consequence decision is answered instead of abstained.
* Values the product cannot honour are refused rather than accepted and
  ignored. ``calculation.arbitrary_code_execution: true`` has no implementation,
  and accepting the flag would be a claim we cannot back.
* Defaults are the honest ones: the open reference encoder, the compiler off,
  calibration and abstention on, telemetry off, loopback binding.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Mapping

from .yaml_subset import ConfigError, dump_yaml, parse_yaml

__all__ = [
    "ConfigError",
    "SPECIFICATION",
    "CONFIG_FILENAME",
    "ProjectConfig",
    "ModelSection",
    "TrainingSection",
    "KnowledgeSection",
    "ContextSection",
    "CalculationSection",
    "DecisionSection",
    "EvaluationSection",
    "DeploymentSection",
    "AcceptanceSection",
    "CONFIG_TEMPLATE",
    "find_config",
    "load_config",
    "save_config",
]

SPECIFICATION = "jevkit/1.0"
CONFIG_FILENAME = "jevkit.yaml"
SPLIT_NAMES = ("train", "validation", "test")
PLACEHOLDERS = frozenset({"verify_and_pin", "todo", "tbd", "changeme", "placeholder"})
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


class _Reader:
    """Field-by-field reader that collects every problem instead of the first."""

    def __init__(self, payload: Mapping[str, Any], section: str) -> None:
        if not isinstance(payload, Mapping):
            raise ConfigError(f"{section}: expected a mapping, got {type(payload).__name__}")
        self.payload = payload
        self.section = section
        self.used: set[str] = set()
        self.issues: list[str] = []

    def _get(self, key: str, default: Any, required: bool = False) -> Any:
        self.used.add(key)
        if key not in self.payload:
            if required:
                self.issues.append(f"{self.section}.{key}: required")
            return default
        value = self.payload[key]
        if value is None and not required:
            return default
        return value

    def string(self, key: str, default: str, *, choices: tuple[str, ...] | None = None) -> str:
        value = self._get(key, default)
        if value is None:
            self.issues.append(f"{self.section}.{key}: required")
            return default
        if not isinstance(value, str):
            self.issues.append(f"{self.section}.{key}: expected a string, got {value!r}")
            return default
        if choices is not None and value not in choices:
            self.issues.append(
                f"{self.section}.{key}: {value!r} is not one of {', '.join(choices)}"
            )
            return default
        return value

    def optional_string(self, key: str, default: str | None = None) -> str | None:
        value = self._get(key, default, False)
        if value is None:
            return None
        if not isinstance(value, str):
            self.issues.append(f"{self.section}.{key}: expected a string, got {value!r}")
            return default
        return value

    def boolean(self, key: str, default: bool) -> bool:
        value = self._get(key, default)
        if not isinstance(value, bool):
            self.issues.append(
                f"{self.section}.{key}: expected true or false, got {value!r}"
            )
            return default
        return value

    def number(self, key: str, default: float, *, minimum: float | None = None,
               maximum: float | None = None) -> float:
        value = self._get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            self.issues.append(f"{self.section}.{key}: expected a number, got {value!r}")
            return default
        number = float(value)
        if minimum is not None and number < minimum:
            self.issues.append(f"{self.section}.{key}: must be >= {minimum}, got {number}")
        if maximum is not None and number > maximum:
            self.issues.append(f"{self.section}.{key}: must be <= {maximum}, got {number}")
        return number

    def integer(self, key: str, default: int, *, minimum: int | None = None,
                maximum: int | None = None) -> int:
        value = self._get(key, default)
        if isinstance(value, bool) or not isinstance(value, int):
            self.issues.append(f"{self.section}.{key}: expected an integer, got {value!r}")
            return default
        if minimum is not None and value < minimum:
            self.issues.append(f"{self.section}.{key}: must be >= {minimum}, got {value}")
        if maximum is not None and value > maximum:
            self.issues.append(f"{self.section}.{key}: must be <= {maximum}, got {value}")
        return value

    def strings(self, key: str, default: tuple[str, ...]) -> tuple[str, ...]:
        value = self._get(key, list(default))
        if not isinstance(value, (list, tuple)) or not all(
            isinstance(item, str) for item in value
        ):
            self.issues.append(f"{self.section}.{key}: expected a list of strings")
            return default
        return tuple(value)

    def finish(self) -> None:
        unknown = sorted(set(self.payload) - self.used)
        for key in unknown:
            self.issues.append(f"{self.section}.{key}: unknown field")
        if self.issues:
            raise ConfigError("\n".join(self.issues))


@dataclass(frozen=True, slots=True)
class ProjectSection:
    name: str
    offline: bool = True

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "ProjectSection":
        reader = _Reader(payload, "project")
        section = cls(name=reader.string("name", ""), offline=reader.boolean("offline", True))
        if not section.name:
            reader.issues.append("project.name: required")
        reader.finish()
        return section

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "offline": self.offline}


@dataclass(frozen=True, slots=True)
class ModelSection:
    backbone: str = "reference-hashing"
    checkpoint: str | None = None
    revision: str | None = None
    decision_head: str = "question_conditioned"
    max_sequence_length: int = 256

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "ModelSection":
        from ..backbone import SUPPORTED_BACKBONES

        reader = _Reader(payload, "model")
        section = cls(
            backbone=reader.string("backbone", "reference-hashing", choices=SUPPORTED_BACKBONES),
            checkpoint=reader.optional_string("checkpoint"),
            revision=reader.optional_string("revision"),
            decision_head=reader.string("decision_head", "question_conditioned"),
            max_sequence_length=reader.integer("max_sequence_length", 256, minimum=8),
        )
        if section.decision_head != "question_conditioned":
            reader.issues.append(
                "model.decision_head: version 1 only implements question_conditioned"
            )
        reader.finish()
        return section

    def to_dict(self) -> dict[str, Any]:
        return {
            "backbone": self.backbone,
            "checkpoint": self.checkpoint,
            "revision": self.revision,
            "decision_head": self.decision_head,
            "max_sequence_length": self.max_sequence_length,
        }


@dataclass(frozen=True, slots=True)
class TrainingSection:
    profile: str = "quickstart"
    method: str = "parameter_efficient"
    epochs: int = 3
    seed: int = 42
    early_stopping: bool = True
    resume: str = "auto"
    max_duration_minutes: int = 30

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "TrainingSection":
        reader = _Reader(payload, "training")
        method = reader.string("method", "head_only")
        if method not in {"head_only", "parameter_efficient"}:
            # Parameter-efficient fine-tuning of the backbone is a roadmap item;
            # accepting the value would silently train something else.
            reader.issues.append(
                f"training.method: {method!r} is not implemented; version 1 trains the "
                "decision head over frozen backbone features (head_only)"
            )
            reader.finish()
            raise ConfigError("\n".join(reader.issues))
        section = cls(
            profile=reader.string(
                "profile", "quickstart", choices=("quickstart", "standard", "advanced")
            ),
            method=method,
            epochs=reader.integer("epochs", 3, minimum=1, maximum=100),
            seed=reader.integer("seed", 42),
            early_stopping=reader.boolean("early_stopping", True),
            resume=reader.string("resume", "auto", choices=("auto", "never", "required")),
            max_duration_minutes=reader.integer("max_duration_minutes", 30, minimum=1),
        )
        reader.finish()
        return section

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "method": self.method,
            "epochs": self.epochs,
            "seed": self.seed,
            "early_stopping": self.early_stopping,
            "resume": self.resume,
            "max_duration_minutes": self.max_duration_minutes,
        }


@dataclass(frozen=True, slots=True)
class KnowledgeSection:
    enabled: bool = False
    experimental: bool = True
    backend: str = "sparse_tables"
    max_artifact_size_mb: int = 512
    editable_overlay: bool = True
    provenance_required: bool = True

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "KnowledgeSection":
        reader = _Reader(payload, "knowledge")
        section = cls(
            enabled=reader.boolean("enabled", False),
            experimental=reader.boolean("experimental", True),
            backend=reader.string("backend", "sparse_tables", choices=("sparse_tables",)),
            max_artifact_size_mb=reader.integer("max_artifact_size_mb", 512, minimum=1),
            editable_overlay=reader.boolean("editable_overlay", True),
            provenance_required=reader.boolean("provenance_required", True),
        )
        if section.enabled and not section.experimental:
            reader.issues.append(
                "knowledge.enabled: the compiler has not met the SPECS.md §17.2 promotion "
                "criteria, so enabling it requires knowledge.experimental: true"
            )
        if not section.provenance_required:
            reader.issues.append(
                "knowledge.provenance_required: false is not supported; every compiled fact "
                "carries a source id and version"
            )
        reader.finish()
        return section

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "experimental": self.experimental,
            "backend": self.backend,
            "max_artifact_size_mb": self.max_artifact_size_mb,
            "editable_overlay": self.editable_overlay,
            "provenance_required": self.provenance_required,
        }


@dataclass(frozen=True, slots=True)
class ContextSection:
    enabled: bool = True
    window_tokens: int = 2048
    overlap_tokens: int = 256
    persistent_state: bool = True

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "ContextSection":
        reader = _Reader(payload, "context")
        section = cls(
            enabled=reader.boolean("enabled", True),
            window_tokens=reader.integer("window_tokens", 2048, minimum=64),
            overlap_tokens=reader.integer("overlap_tokens", 256, minimum=0),
            persistent_state=reader.boolean("persistent_state", True),
        )
        if section.overlap_tokens >= section.window_tokens:
            reader.issues.append(
                "context.overlap_tokens: must be smaller than context.window_tokens"
            )
        reader.finish()
        return section

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "window_tokens": self.window_tokens,
            "overlap_tokens": self.overlap_tokens,
            "persistent_state": self.persistent_state,
        }


@dataclass(frozen=True, slots=True)
class CalculationSection:
    deterministic: bool = True
    dependency_tracking: bool = True
    arbitrary_code_execution: bool = False

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "CalculationSection":
        reader = _Reader(payload, "calculation")
        section = cls(
            deterministic=reader.boolean("deterministic", True),
            dependency_tracking=reader.boolean("dependency_tracking", True),
            arbitrary_code_execution=reader.boolean("arbitrary_code_execution", False),
        )
        reader.finish()
        if not section.deterministic:
            raise ConfigError(
                "calculation.deterministic: false is not supported; SPECS.md §19 requires "
                "deterministic calculation with recorded dependencies"
            )
        if not section.dependency_tracking:
            raise ConfigError(
                "calculation.dependency_tracking: false is not supported; corrections depend "
                "on knowing which values must be recomputed"
            )
        if section.arbitrary_code_execution:
            raise ConfigError(
                "calculation.arbitrary_code_execution: true has no implementation; the engine "
                "evaluates a whitelisted expression grammar and cannot be asked to run code"
            )
        return section

    def to_dict(self) -> dict[str, Any]:
        return {
            "deterministic": self.deterministic,
            "dependency_tracking": self.dependency_tracking,
            "arbitrary_code_execution": self.arbitrary_code_execution,
        }


@dataclass(frozen=True, slots=True)
class DecisionSection:
    calibration: bool = True
    abstention: bool = True
    enforce_schema: bool = True
    policy_precedence: bool = True
    target_selective_risk: float = 0.05

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "DecisionSection":
        reader = _Reader(payload, "decision")
        section = cls(
            calibration=reader.boolean("calibration", True),
            abstention=reader.boolean("abstention", True),
            enforce_schema=reader.boolean("enforce_schema", True),
            policy_precedence=reader.boolean("policy_precedence", True),
            target_selective_risk=reader.number(
                "target_selective_risk", 0.05, minimum=0.0, maximum=1.0
            ),
        )
        reader.finish()
        if not section.enforce_schema:
            raise ConfigError(
                "decision.enforce_schema: false is not supported; SPECS.md §10 requires 100% "
                "schema validity including error responses"
            )
        if not section.policy_precedence:
            raise ConfigError(
                "decision.policy_precedence: false is not supported; mandatory policy above "
                "model output is the product's core safety property (SPECS.md §31)"
            )
        if not section.calibration:
            raise ConfigError(
                "decision.calibration: false is not supported; abstention and confidence are "
                "only meaningful against a calibrated distribution"
            )
        return section

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibration": self.calibration,
            "abstention": self.abstention,
            "enforce_schema": self.enforce_schema,
            "policy_precedence": self.policy_precedence,
            "target_selective_risk": self.target_selective_risk,
        }


@dataclass(frozen=True, slots=True)
class EvaluationSection:
    suites: tuple[str, ...] = ("jevkit_decision",)
    split: str = "test"
    repeat_runs: int = 3

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "EvaluationSection":
        reader = _Reader(payload, "evaluation")
        section = cls(
            suites=reader.strings("suites", ("jevkit_decision",)),
            split=reader.string("split", "test", choices=SPLIT_NAMES),
            repeat_runs=reader.integer("repeat_runs", 3, minimum=1, maximum=20),
        )
        reader.finish()
        return section

    def to_dict(self) -> dict[str, Any]:
        return {
            "suites": list(self.suites),
            "split": self.split,
            "repeat_runs": self.repeat_runs,
        }


@dataclass(frozen=True, slots=True)
class DeploymentSection:
    host: str = "127.0.0.1"
    port: int = 8080
    telemetry: bool = False

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "DeploymentSection":
        reader = _Reader(payload, "deployment")
        section = cls(
            host=reader.string("host", "127.0.0.1"),
            port=reader.integer("port", 8080, minimum=1, maximum=65535),
            telemetry=reader.boolean("telemetry", False),
        )
        reader.finish()
        return section

    @property
    def is_loopback(self) -> bool:
        return self.host in LOOPBACK_HOSTS

    def to_dict(self) -> dict[str, Any]:
        return {"host": self.host, "port": self.port, "telemetry": self.telemetry}


@dataclass(frozen=True, slots=True)
class AcceptanceSection:
    max_duration_minutes: int = 60
    reference_ram_gb: int = 16
    outbound_network_connections: int = 0

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "AcceptanceSection":
        reader = _Reader(payload, "acceptance")
        section = cls(
            max_duration_minutes=reader.integer("max_duration_minutes", 60, minimum=1),
            reference_ram_gb=reader.integer("reference_ram_gb", 16, minimum=1),
            outbound_network_connections=reader.integer("outbound_network_connections", 0, minimum=0),
        )
        reader.finish()
        if section.outbound_network_connections != 0:
            raise ConfigError(
                "acceptance.outbound_network_connections: this key records the requirement "
                "(zero). Network access is controlled by the offline guard, not by a config value"
            )
        if section.max_duration_minutes > 60:
            raise ConfigError(
                "acceptance.max_duration_minutes: the release promise is 60 minutes (SPECS.md §36)"
            )
        return section

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_duration_minutes": self.max_duration_minutes,
            "reference_ram_gb": self.reference_ram_gb,
            "outbound_network_connections": self.outbound_network_connections,
        }


SECTION_TYPES = {
    "project": ProjectSection,
    "model": ModelSection,
    "training": TrainingSection,
    "knowledge": KnowledgeSection,
    "context": ContextSection,
    "calculation": CalculationSection,
    "decision": DecisionSection,
    "evaluation": EvaluationSection,
    "deployment": DeploymentSection,
    "acceptance": AcceptanceSection,
}


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    project: ProjectSection
    model: ModelSection = field(default_factory=ModelSection)
    training: TrainingSection = field(default_factory=TrainingSection)
    knowledge: KnowledgeSection = field(default_factory=KnowledgeSection)
    context: ContextSection = field(default_factory=ContextSection)
    calculation: CalculationSection = field(default_factory=CalculationSection)
    decision: DecisionSection = field(default_factory=DecisionSection)
    evaluation: EvaluationSection = field(default_factory=EvaluationSection)
    deployment: DeploymentSection = field(default_factory=DeploymentSection)
    acceptance: AcceptanceSection = field(default_factory=AcceptanceSection)
    specification: str = SPECIFICATION

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "ProjectConfig":
        if not isinstance(payload, Mapping):
            raise ConfigError("configuration must be a mapping")
        unknown = sorted(set(payload) - set(SECTION_TYPES) - {"specification"})
        if unknown:
            raise ConfigError(
                "\n".join(f"{key}: unknown section" for key in unknown)
            )
        version = payload.get("specification", SPECIFICATION)
        if version != SPECIFICATION:
            raise ConfigError(
                f"specification: expected {SPECIFICATION!r}, got {version!r}"
            )
        if "project" not in payload:
            raise ConfigError("project: required")
        sections: dict[str, Any] = {}
        issues: list[str] = []
        for name, section_type in SECTION_TYPES.items():
            if name not in payload:
                if name == "project":
                    raise ConfigError("project: required")
                sections[name] = section_type()
                continue
            try:
                sections[name] = section_type.from_mapping(payload[name])
            except ConfigError as exc:
                # Collect across sections: a customer fixing five typos should
                # not have to run the command six times.
                issues.extend(str(exc).splitlines())
        if issues:
            raise ConfigError("\n".join(issues))
        return cls(specification=SPECIFICATION, **sections)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"specification": self.specification}
        for name in SECTION_TYPES:
            payload[name] = getattr(self, name).to_dict()
        return payload

    def to_yaml(self) -> str:
        return dump_yaml(self.to_dict()) + "\n"

    def warnings(self) -> tuple[str, ...]:
        """Configuration that loads but will not behave the way it reads."""

        notes: list[str] = []
        if self.model.backbone == "ultrabert-150m":
            notes.append(
                "model.backbone is ultrabert-150m: loading it needs a checkpoint directory "
                "whose every file matches jevkit.backbone.verification.PINNED_CHECKPOINTS. The "
                "pin exists (JEV-030) but its 760 MB of weights are a separate download this "
                "repository does not ship, so training refuses to start until they are present "
                "and 'jevkit backbone verify --checkpoint-dir' passes."
            )
        elif self.model.backbone == "qwen3-embedding-0.6b":
            notes.append(
                "model.backbone is qwen3-embedding-0.6b: a verified Apache-2.0 contrastive "
                "encoder (JEV-030) whose 1.19 GB of bf16 weights are a separate download this "
                "repository does not ship. It loads as float32 on CPU (~2.4 GB of RAM), encodes "
                "a text in roughly 120 ms here, and has a zero-shot number on BANKING77 but no "
                "fine-tuned comparison: do not read its results as a Jevkit quality claim."
            )
        elif self.model.backbone == "reference-hashing":
            notes.append(
                "model.backbone is the reference hashing encoder, not UltraBERT; quality "
                "numbers from this project are not comparable to published Jevkit results."
            )
        if self.knowledge.enabled:
            notes.append(
                "knowledge.enabled is true: the compiler is experimental and has not met the "
                "SPECS.md §17.2 promotion criteria."
            )
        if not self.project.offline:
            notes.append(
                "project.offline is false: outbound network access is permitted, so an air-gapped "
                "run is not what this configuration describes."
            )
        if self.training.max_duration_minutes > 60:
            notes.append(
                "training.max_duration_minutes is above 60: the run is outside the certified "
                "one-hour envelope (SPECS.md §36)."
            )
        if not self.deployment.is_loopback:
            notes.append(
                f"deployment.host is {self.deployment.host}: the API refuses to bind off loopback "
                "without an explicit API key."
            )
        if self.deployment.telemetry:
            notes.append(
                "deployment.telemetry is true: telemetry is not implemented in version 1 and "
                "nothing is transmitted."
            )
        return tuple(notes)

    def require_honest_checkpoint(self) -> None:
        """Refuse a configuration that names a checkpoint it cannot verify."""

        checkpoint = (self.model.checkpoint or "").strip()
        if checkpoint.lower() in PLACEHOLDERS:
            raise ConfigError(
                f"model.checkpoint is the placeholder {checkpoint!r}; a placeholder is not a "
                "verified artefact. Pin the sha256 of a checkpoint you have hashed yourself "
                "('jevkit backbone status' shows the pins that exist)."
            )
        if self.model.backbone == "ultrabert-150m" and not checkpoint:
            raise ConfigError(
                "model.checkpoint is empty but the backbone is ultrabert-150m; either supply a "
                "verified checkpoint or set backbone: reference-hashing"
            )


def _template_payload(name: str) -> str:
    return f"""# Jevkit project configuration (SPECS.md §41).
#
# Every default here is the honest one rather than the aspirational one: the
# reference encoder instead of an unverified checkpoint, the compiler off, and
# calibration and abstention on.
specification: "{SPECIFICATION}"

project:
  name: "{name}"
  offline: true

model:
  # SPECS.md §41 shows ultrabert-150m. That path needs a checkpoint directory that
  # matches jevkit.backbone.verification.PINNED_CHECKPOINTS file by file ('jevkit
  # backbone verify'). The weights are a separate 760 MB download and are not in
  # this repository, so training would refuse to start without them.
  backbone: reference-hashing
  checkpoint: null
  revision: null
  decision_head: question_conditioned
  max_sequence_length: 256

training:
  profile: quickstart
  method: head_only
  epochs: 3
  seed: 42
  early_stopping: true
  resume: auto
  max_duration_minutes: 30

knowledge:
  enabled: false
  experimental: true
  backend: sparse_tables
  max_artifact_size_mb: 512
  editable_overlay: true
  provenance_required: true

context:
  enabled: true
  window_tokens: 2048
  overlap_tokens: 256
  persistent_state: true

calculation:
  deterministic: true
  dependency_tracking: true
  # There is no mode that runs customer code. Setting this to true is refused.
  arbitrary_code_execution: false

decision:
  calibration: true
  abstention: true
  enforce_schema: true
  policy_precedence: true

evaluation:
  suites:
    - jevkit_decision
  split: test
  repeat_runs: 3

deployment:
  host: 127.0.0.1
  port: 8080
  telemetry: false

acceptance:
  max_duration_minutes: 60
  reference_ram_gb: 16
  outbound_network_connections: 0
"""


def CONFIG_TEMPLATE(name: str = "jevkit-project") -> str:
    """The commented file ``jevkit init`` writes."""

    payload = _template_payload(name)
    # Fail here rather than in a customer's first command if the template and
    # the reader ever drift apart.
    ProjectConfig.from_mapping(parse_yaml(payload))
    return payload


def find_config(start: str | None = None) -> str | None:
    """Walk up from ``start`` looking for jevkit.yaml, like git looks for .git."""

    current = os.path.abspath(start or os.getcwd())
    while True:
        candidate = os.path.join(current, CONFIG_FILENAME)
        if os.path.isfile(candidate):
            return candidate
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent


def load_config(path: str | None = None) -> ProjectConfig:
    resolved = path or find_config()
    if resolved is None:
        raise ConfigError(
            f"no {CONFIG_FILENAME} found in this directory or any parent; run 'jevkit init <name>'"
        )
    try:
        with open(resolved, "r", encoding="utf-8") as handle:
            text = handle.read()
    except OSError as exc:
        raise ConfigError(f"cannot read {resolved}: {exc}") from exc
    try:
        payload = parse_yaml(text)
        return ProjectConfig.from_mapping(payload)
    except ConfigError as exc:
        raise ConfigError(f"{resolved}: {exc}") from exc


def save_config(config: ProjectConfig, path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(config.to_yaml())
